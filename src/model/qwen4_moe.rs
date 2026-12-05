// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-MoE sparse feed-forward block — the routed-expert MLP that replaces
//! the dense SwiGLU of the Qwen2/Qwen3/Llama families.
//!
//! A faithful port of `Qwen4MoeTextSparseMoeBlock` (+ its `TopKRouter`,
//! `Experts` and shared expert) from the HF `transformers` reference:
//!   * a router projects the hidden state to `num_experts` logits, softmaxes
//!     them in f32, keeps the top-`num_experts_per_tok`, and (when
//!     `norm_topk_prob`) renormalises those weights to sum to 1;
//!   * each routed expert is a SwiGLU MLP whose gate+up projections are fused
//!     into one `(num_experts, 2*moe_intermediate, hidden)` tensor and whose
//!     down projection is `(num_experts, hidden, moe_intermediate)`;
//!   * a single shared expert (SwiGLU over `shared_expert_intermediate_size`)
//!     runs for every token, scaled by `sigmoid(shared_expert_gate(x))`, and is
//!     added to the routed output.
//!
//! `hidden_act` is silu for Qwen4 (as for the dense families monk already
//! ablates), so the activation is hard-wired to silu like [`super::decoder`].
//!
//! This block is a building block of the not-yet-assembled Qwen4 decoder; it is
//! verified in isolation (routing + dispatch + shared-gate math) against a
//! plain-Rust reference, since the full 35B-A3B model cannot be run here.

use anyhow::Result;
use candle_core::{IndexOp, Tensor, D};
use candle_nn::{linear_no_bias, ops, Linear, Module, VarBuilder};

use super::qwen4::Qwen4TextConfig;

/// Qwen4 sparse MoE feed-forward block.
pub struct SparseMoe {
    /// Router projection, `(num_experts, hidden)`.
    router_w: Tensor,
    /// Fused gate+up expert weights, `(num_experts, 2*moe_inter, hidden)`.
    gate_up: Tensor,
    /// Expert down projection, `(num_experts, hidden, moe_inter)`.
    down: Tensor,
    /// Shared expert (runs for every token).
    shared_gate_proj: Linear,
    shared_up_proj: Linear,
    shared_down_proj: Linear,
    /// Per-token sigmoid gate on the shared expert, `(1, hidden)`.
    shared_gate: Linear,
    num_experts: usize,
    top_k: usize,
    moe_inter: usize,
    norm_topk_prob: bool,
}

impl SparseMoe {
    /// Load the block from weights rooted at a decoder layer's `mlp`.
    pub fn new(cfg: &Qwen4TextConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let e = cfg.num_experts;
        let im = cfg.moe_intermediate_size;
        let is = cfg.shared_expert_intermediate_size;
        Ok(Self {
            router_w: vb.get((e, h), "gate.weight")?,
            gate_up: vb.get((e, 2 * im, h), "experts.gate_up_proj")?,
            down: vb.get((e, h, im), "experts.down_proj")?,
            shared_gate_proj: linear_no_bias(h, is, vb.pp("shared_expert.gate_proj"))?,
            shared_up_proj: linear_no_bias(h, is, vb.pp("shared_expert.up_proj"))?,
            shared_down_proj: linear_no_bias(is, h, vb.pp("shared_expert.down_proj"))?,
            shared_gate: linear_no_bias(h, 1, vb.pp("shared_expert_gate"))?,
            num_experts: e,
            top_k: cfg.num_experts_per_tok,
            moe_inter: im,
            norm_topk_prob: cfg.norm_topk_prob,
        })
    }

    /// Forward a flattened `(tokens, hidden)` hidden state to `(tokens, hidden)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (t, h) = x.dims2()?;
        let dev = x.device();
        let dt = x.dtype();

        // Shared expert, gated per token by sigmoid(shared_expert_gate(x)).
        let shared = {
            let gate = ops::silu(&self.shared_gate_proj.forward(x)?)?;
            let up = self.shared_up_proj.forward(x)?;
            let s = self.shared_down_proj.forward(&(gate * up)?)?; // (T, H)
            let g = ops::sigmoid(&self.shared_gate.forward(x)?)?; // (T, 1)
            s.broadcast_mul(&g)?
        };

        // Router: softmax in f32, top-k, optional renormalisation.
        let logits = x.matmul(&self.router_w.t()?.contiguous()?)?; // (T, E)
        let probs = ops::softmax(&logits.to_dtype(candle_core::DType::F32)?, D::Minus1)?;
        let probs: Vec<Vec<f32>> = probs.to_vec2()?;

        // Bucket (token, weight) pairs by selected expert.
        let mut buckets: Vec<Vec<(u32, f32)>> = vec![Vec::new(); self.num_experts];
        for (ti, row) in probs.iter().enumerate() {
            let mut order: Vec<usize> = (0..row.len()).collect();
            // Descending by probability; stable so ties keep ascending index,
            // matching torch.topk's tie handling.
            order.sort_by(|&a, &b| {
                row[b]
                    .partial_cmp(&row[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let top = &order[..self.top_k];
            let sum: f32 = top.iter().map(|&i| row[i]).sum();
            for &ei in top {
                let w = if self.norm_topk_prob && sum != 0.0 {
                    row[ei] / sum
                } else {
                    row[ei]
                };
                buckets[ei].push((ti as u32, w));
            }
        }

        // Sparse dispatch: one matmul per hit expert over its routed tokens,
        // scaled by the routing weight, scattered back into the output.
        let mut out = Tensor::zeros((t, h), dt, dev)?;
        for (e, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let n = bucket.len();
            let toks: Vec<u32> = bucket.iter().map(|p| p.0).collect();
            let ws: Vec<f32> = bucket.iter().map(|p| p.1).collect();
            let idx = Tensor::from_vec(toks, n, dev)?;

            let cur = x.index_select(&idx, 0)?; // (n, H)
            let gu = cur.matmul(&self.gate_up.i(e)?.t()?.contiguous()?)?; // (n, 2*Im)
            let gate = gu.narrow(1, 0, self.moe_inter)?;
            let up = gu.narrow(1, self.moe_inter, self.moe_inter)?;
            let hidden = (ops::silu(&gate)? * up)?; // (n, Im)
            let eo = hidden.matmul(&self.down.i(e)?.t()?.contiguous()?)?; // (n, H)

            let w = Tensor::from_vec(ws, (n, 1), dev)?.to_dtype(dt)?;
            let eo = eo.broadcast_mul(&w)?;
            out = out.index_add(&idx, &eo, 0)?;
        }

        Ok((out + shared)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use std::collections::HashMap;

    // Tiny config: 3 experts, top-2, hidden 4, moe_inter 2, shared_inter 2.
    fn cfg() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{
              "vocab_size": 10, "hidden_size": 4, "num_hidden_layers": 1,
              "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 2,
              "num_experts": 3, "num_experts_per_tok": 2,
              "moe_intermediate_size": 2, "shared_expert_intermediate_size": 2,
              "full_attention_interval": 4,
              "linear_conv_kernel_dim": 4, "linear_key_head_dim": 2,
              "linear_value_head_dim": 2, "linear_num_key_heads": 1,
              "linear_num_value_heads": 1,
              "indexer_budget": 8, "indexer_head_dim": 2, "indexer_n_heads": 1
            }"#,
        )
        .unwrap()
    }

    // Deterministic pseudo-weights in [-0.5, 0.5).
    fn fill(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / u32::MAX as f32) - 0.5
            })
            .collect()
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Plain-Rust reference for one token, mirroring the Python forward.
    #[allow(clippy::too_many_arguments)]
    fn ref_token(
        x: &[f32],
        router: &[Vec<f32>],
        gate_up: &[Vec<Vec<f32>>],
        down: &[Vec<Vec<f32>>],
        sg: &[Vec<f32>],
        su: &[Vec<f32>],
        sd: &[Vec<f32>],
        sgate: &[f32],
        top_k: usize,
        im: usize,
        h: usize,
    ) -> Vec<f32> {
        let matvec = |w: &[Vec<f32>], v: &[f32]| -> Vec<f32> {
            w.iter()
                .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
                .collect()
        };
        // Shared expert.
        let g: Vec<f32> = matvec(sg, x).iter().map(|&v| silu(v)).collect();
        let u = matvec(su, x);
        let gu: Vec<f32> = g.iter().zip(&u).map(|(a, b)| a * b).collect();
        let mut shared = matvec(sd, &gu);
        let sgv = sigmoid(sgate.iter().zip(x).map(|(a, b)| a * b).sum());
        for v in shared.iter_mut() {
            *v *= sgv;
        }
        // Router softmax + top-k + renorm.
        let logits: Vec<f32> = matvec(router, x);
        let m = logits.iter().cloned().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - m).exp()).collect();
        let z: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&v| v / z).collect();
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        let top = &order[..top_k];
        let sum: f32 = top.iter().map(|&i| probs[i]).sum();
        // Routed experts.
        let mut out = shared;
        for &e in top {
            let w = probs[e] / sum;
            let geu = &gate_up[e]; // (2*im, h)
            let mut gate = vec![0f32; im];
            let mut upv = vec![0f32; im];
            for j in 0..im {
                gate[j] = silu(geu[j].iter().zip(x).map(|(a, b)| a * b).sum());
                upv[j] = geu[im + j].iter().zip(x).map(|(a, b)| a * b).sum();
            }
            let hv: Vec<f32> = gate.iter().zip(&upv).map(|(a, b)| a * b).collect();
            for (k, o) in out.iter_mut().enumerate().take(h) {
                let d: f32 = down[e][k].iter().zip(&hv).map(|(a, b)| a * b).sum();
                *o += w * d;
            }
        }
        out
    }

    #[test]
    fn matches_plain_rust_reference() {
        let c = cfg();
        let (h, im, is, e) = (
            c.hidden_size,
            c.moe_intermediate_size,
            c.shared_expert_intermediate_size,
            c.num_experts,
        );
        let dev = Device::Cpu;

        // Build weights as nested Vecs for the reference, flat for candle.
        let as2 = |flat: &[f32], rows: usize, cols: usize| -> Vec<Vec<f32>> {
            (0..rows)
                .map(|r| flat[r * cols..(r + 1) * cols].to_vec())
                .collect()
        };
        let router_f = fill(e * h, 1);
        let gate_up_f = fill(e * 2 * im * h, 2);
        let down_f = fill(e * h * im, 3);
        let sg_f = fill(is * h, 4);
        let su_f = fill(is * h, 5);
        let sd_f = fill(h * is, 6);
        let sgate_f = fill(h, 7);

        let router = as2(&router_f, e, h);
        let gate_up: Vec<Vec<Vec<f32>>> = (0..e)
            .map(|x| as2(&gate_up_f[x * 2 * im * h..(x + 1) * 2 * im * h], 2 * im, h))
            .collect();
        let down: Vec<Vec<Vec<f32>>> = (0..e)
            .map(|x| as2(&down_f[x * h * im..(x + 1) * h * im], h, im))
            .collect();
        let sg = as2(&sg_f, is, h);
        let su = as2(&su_f, is, h);
        let sd = as2(&sd_f, h, is);

        let mut w: HashMap<String, Tensor> = HashMap::new();
        w.insert(
            "gate.weight".into(),
            Tensor::from_vec(router_f, (e, h), &dev).unwrap(),
        );
        w.insert(
            "experts.gate_up_proj".into(),
            Tensor::from_vec(gate_up_f, (e, 2 * im, h), &dev).unwrap(),
        );
        w.insert(
            "experts.down_proj".into(),
            Tensor::from_vec(down_f, (e, h, im), &dev).unwrap(),
        );
        w.insert(
            "shared_expert.gate_proj.weight".into(),
            Tensor::from_vec(sg_f, (is, h), &dev).unwrap(),
        );
        w.insert(
            "shared_expert.up_proj.weight".into(),
            Tensor::from_vec(su_f, (is, h), &dev).unwrap(),
        );
        w.insert(
            "shared_expert.down_proj.weight".into(),
            Tensor::from_vec(sd_f, (h, is), &dev).unwrap(),
        );
        w.insert(
            "shared_expert_gate.weight".into(),
            Tensor::from_vec(sgate_f.clone(), (1, h), &dev).unwrap(),
        );

        let vb = VarBuilder::from_tensors(w, DType::F32, &dev);
        let moe = SparseMoe::new(&c, vb).unwrap();

        // Two tokens.
        let x_f = fill(2 * h, 99);
        let x = Tensor::from_vec(x_f.clone(), (2, h), &dev).unwrap();
        let got: Vec<Vec<f32>> = moe.forward(&x).unwrap().to_vec2().unwrap();

        for ti in 0..2 {
            let xv = &x_f[ti * h..(ti + 1) * h];
            let want = ref_token(
                xv,
                &router,
                &gate_up,
                &down,
                &sg,
                &su,
                &sd,
                &sgate_f,
                c.num_experts_per_tok,
                im,
                h,
            );
            for k in 0..h {
                assert!(
                    (got[ti][k] - want[k]).abs() < 1e-5,
                    "token {ti} dim {k}: got {} want {}",
                    got[ti][k],
                    want[k]
                );
            }
        }
    }

    #[test]
    fn shapes_hold_for_full_width_routing() {
        let mut c = cfg();
        c.norm_topk_prob = false; // exercise the un-normalised path
        let dev = Device::Cpu;
        let (h, im, is, e) = (
            4,
            c.moe_intermediate_size,
            c.shared_expert_intermediate_size,
            c.num_experts,
        );
        let mk = |n, s| Tensor::from_vec(fill(n, s), n, &dev).unwrap();
        let mut w: HashMap<String, Tensor> = HashMap::new();
        w.insert("gate.weight".into(), mk(e * h, 1).reshape((e, h)).unwrap());
        w.insert(
            "experts.gate_up_proj".into(),
            mk(e * 2 * im * h, 2).reshape((e, 2 * im, h)).unwrap(),
        );
        w.insert(
            "experts.down_proj".into(),
            mk(e * h * im, 3).reshape((e, h, im)).unwrap(),
        );
        w.insert(
            "shared_expert.gate_proj.weight".into(),
            mk(is * h, 4).reshape((is, h)).unwrap(),
        );
        w.insert(
            "shared_expert.up_proj.weight".into(),
            mk(is * h, 5).reshape((is, h)).unwrap(),
        );
        w.insert(
            "shared_expert.down_proj.weight".into(),
            mk(h * is, 6).reshape((h, is)).unwrap(),
        );
        w.insert(
            "shared_expert_gate.weight".into(),
            mk(h, 7).reshape((1, h)).unwrap(),
        );
        let vb = VarBuilder::from_tensors(w, DType::F32, &dev);
        let moe = SparseMoe::new(&c, vb).unwrap();
        let x = Tensor::from_vec(fill(5 * h, 42), (5, h), &dev).unwrap();
        assert_eq!(moe.forward(&x).unwrap().dims(), &[5, 4]);
    }
}
