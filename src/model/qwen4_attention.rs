// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-Exp gated attention — the "indexed_attention" layers.
//!
//! Faithful to `Qwen4MoeTextAttention` except the QSA sparse indexer is
//! **deliberately omitted**: the indexer restricts each query to at most
//! `indexer_budget` (2048) key tokens, so for any sequence no longer than the
//! budget it selects *all* tokens — a no-op. monk only ever runs short
//! abliteration prompts (far under 2048), so here the indexed-attention layers
//! reduce exactly to dense causal grouped-query attention. (Long-context
//! inference, which monk never does, would need the real indexer.)
//!
//! What this keeps from the reference: the doubled `q_proj` split into a query
//! and an output gate, per-head RMSNorm on q/k (Qwen4's `(1+w)` form), RoPE,
//! GQA, causal masking, `attn_out * sigmoid(gate)`, then `o_proj`.
//!
//! RoPE is **partial** (Qwen4's `partial_rotary_factor`, 0.25): only the first
//! `rotary_dim = 0.25 * head_dim` dims of each head are rotated, the rest pass
//! through, and the frequency base divides by `rotary_dim` (not head_dim). The
//! base (`rope_theta`) and factor are read from `rope_parameters`. This module's
//! output is numerically validated against the HF reference (see
//! `examples/qwen4_val.rs`); for text prompts mRoPE collapses to this partial
//! RoPE, and the QSA indexer is a no-op under the token budget.

use anyhow::Result;
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{linear_no_bias, ops, Linear, Module, VarBuilder};

use super::qwen4::Qwen4TextConfig;
use super::qwen4_norm::Qwen4RmsNorm;

fn repeat_kv(x: Tensor, n: usize) -> candle_core::Result<Tensor> {
    if n == 1 {
        return Ok(x);
    }
    let (b, kv, t, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, kv, n, t, d))?
        .reshape((b, kv * n, t, d))
}

pub struct GatedAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Qwen4RmsNorm,
    k_norm: Qwen4RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    /// Dims per head that RoPE rotates (Qwen4: `0.25 * head_dim`); the rest pass
    /// through unrotated.
    rotary_dim: usize,
    rope_theta: f64,
}

impl GatedAttention {
    pub fn new(cfg: &Qwen4TextConfig, vb: VarBuilder) -> Result<Self> {
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let h = cfg.hidden_size;
        Ok(Self {
            q_proj: linear_no_bias(h, nh * hd * 2, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, nkv * hd, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, nkv * hd, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(nh * hd, h, vb.pp("o_proj"))?,
            q_norm: Qwen4RmsNorm::new(hd, cfg.rms_norm_eps, None, vb.pp("q_norm"))?,
            k_norm: Qwen4RmsNorm::new(hd, cfg.rms_norm_eps, None, vb.pp("k_norm"))?,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.resolved_rope_theta(),
        })
    }

    /// RoPE cos/sin of shape `(seq, rotary_dim/2)` for a prefill from position 0.
    /// The frequency base divides by `rotary_dim` (partial rotary), not head_dim.
    fn rope(&self, seq: usize, dt: DType, dev: &Device) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.rotary_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| {
                1.0 / (self
                    .rope_theta
                    .powf((2 * i) as f64 / self.rotary_dim as f64)) as f32
            })
            .collect();
        let inv = Tensor::from_vec(inv, (1, half), dev)?;
        let t = Tensor::arange(0u32, seq as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((seq, 1))?;
        let freqs = t.matmul(&inv)?;
        Ok((freqs.cos()?.to_dtype(dt)?, freqs.sin()?.to_dtype(dt)?))
    }

    /// `x`: `(B, T, hidden)` -> `(B, T, hidden)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let hd = self.head_dim;
        let (nh, nkv) = (self.num_heads, self.num_kv_heads);

        // q_proj doubles the width: split per head into query and gate.
        let qg = self.q_proj.forward(x)?.reshape((b, t, nh, hd * 2))?;
        let q = qg.narrow(3, 0, hd)?;
        let gate = qg.narrow(3, hd, hd)?.reshape((b, t, nh * hd))?;

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?; // (B,nh,T,hd)
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(x)?.reshape((b, t, nkv, hd))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, t, nkv, hd))?
            .transpose(1, 2)?
            .contiguous()?;

        let (cos, sin) = self.rope(t, x.dtype(), x.device())?;
        let q = apply_partial_rope(&q, &cos, &sin, self.rotary_dim)?;
        let k = apply_partial_rope(&k, &cos, &sin, self.rotary_dim)?;

        let rep = nh / nkv;
        let k = repeat_kv(k, rep)?;
        let v = repeat_kv(v, rep)?;

        let scale = (hd as f64).powf(-0.5);
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?; // (B,nh,T,T)
        let scores = scores.broadcast_add(&causal_mask(t, x.dtype(), x.device())?)?;
        let probs = ops::softmax(&scores, D::Minus1)?;
        let out = probs.matmul(&v)?; // (B,nh,T,hd)

        let out = out.transpose(1, 2)?.reshape((b, t, nh * hd))?;
        let out = (out * ops::sigmoid(&gate)?)?;
        Ok(self.o_proj.forward(&out)?)
    }
}

/// Apply NeoX RoPE to the first `rot` dims of each head (`x`: `(B,H,T,D)`),
/// passing the remaining `D - rot` dims through unrotated (Qwen4 partial rotary).
fn apply_partial_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rot: usize,
) -> candle_core::Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let x = x.contiguous()?;
    if rot >= d {
        return candle_nn::rotary_emb::rope(&x, cos, sin);
    }
    let x_rot = candle_nn::rotary_emb::rope(&x.narrow(D::Minus1, 0, rot)?.contiguous()?, cos, sin)?;
    let x_pass = x.narrow(D::Minus1, rot, d - rot)?;
    Tensor::cat(&[x_rot, x_pass], D::Minus1)
}

/// `(T, T)` additive mask: 0 on/below the diagonal, -inf above (no future leak).
fn causal_mask(t: usize, dt: DType, dev: &Device) -> candle_core::Result<Tensor> {
    let mut m = vec![0f32; t * t];
    for (i, row) in m.chunks_mut(t).enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            if j > i {
                *cell = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(m, (t, t), dev)?.to_dtype(dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn cfg() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{
              "vocab_size": 10, "hidden_size": 8, "num_hidden_layers": 1,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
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

    fn build() -> (GatedAttention, usize) {
        let c = cfg();
        let (h, hd, nh, nkv) = (
            c.hidden_size,
            c.head_dim,
            c.num_attention_heads,
            c.num_key_value_heads,
        );
        let dev = Device::Cpu;
        let mut w: HashMap<String, Tensor> = HashMap::new();
        let mut put = |name: &str, rows: usize, cols: usize, seed: u64| {
            w.insert(
                name.into(),
                Tensor::from_vec(fill(rows * cols, seed), (rows, cols), &dev).unwrap(),
            );
        };
        put("q_proj.weight", nh * hd * 2, h, 1);
        put("k_proj.weight", nkv * hd, h, 2);
        put("v_proj.weight", nkv * hd, h, 3);
        put("o_proj.weight", h, nh * hd, 4);
        w.insert(
            "q_norm.weight".into(),
            Tensor::from_vec(fill(hd, 5), hd, &dev).unwrap(),
        );
        w.insert(
            "k_norm.weight".into(),
            Tensor::from_vec(fill(hd, 6), hd, &dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(w, DType::F32, &dev);
        (GatedAttention::new(&cfg(), vb).unwrap(), h)
    }

    #[test]
    fn output_shape_matches_input() {
        let (attn, h) = build();
        let x = Tensor::from_vec(fill(2 * 5 * h, 42), (2, 5, h), &Device::Cpu).unwrap();
        assert_eq!(attn.forward(&x).unwrap().dims(), &[2, 5, h]);
    }

    #[test]
    fn attention_is_causal() {
        // Perturbing a future token must not change earlier positions' outputs.
        let (attn, h) = build();
        let t = 4;
        let base = fill(t * h, 7);
        let x0 = Tensor::from_vec(base.clone(), (1, t, h), &Device::Cpu).unwrap();
        let mut pert = base.clone();
        for v in pert.iter_mut().skip((t - 1) * h) {
            *v += 1.0; // perturb only the LAST position
        }
        let x1 = Tensor::from_vec(pert, (1, t, h), &Device::Cpu).unwrap();
        let o0: Vec<Vec<Vec<f32>>> = attn.forward(&x0).unwrap().to_vec3().unwrap();
        let o1: Vec<Vec<Vec<f32>>> = attn.forward(&x1).unwrap().to_vec3().unwrap();
        for p in 0..t - 1 {
            for k in 0..h {
                assert!(
                    (o0[0][p][k] - o1[0][p][k]).abs() < 1e-6,
                    "pos {p} leaked future info"
                );
            }
        }
        // The perturbed last position *should* differ.
        let diff: f32 = (0..h)
            .map(|k| (o0[0][t - 1][k] - o1[0][t - 1][k]).abs())
            .sum();
        assert!(diff > 1e-4, "last position should react to its own change");
    }
}
