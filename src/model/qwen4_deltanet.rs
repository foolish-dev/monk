// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-Exp gated DeltaNet linear-attention layer.
//!
//! BLIND PORT: this is a faithful structural port of
//! `Qwen4MoeTextGatedDeltaNet` from the HF transformers reference, but monk
//! cannot run the 57B model and there are no reference activations here, so it
//! is verified for SHAPES ONLY. Its numerics are unvalidated until the module
//! is exercised against the real model on a machine that can load it.
//!
//! It implements the no-cache single-prefill path using the *recurrent*
//! gated delta rule (`torch_recurrent_gated_delta_rule`) over the whole
//! sequence from a zero initial state. That recurrence is mathematically
//! equivalent to the chunked kernel the dense prefill path normally uses, but
//! is far simpler (and lower-risk) to port; speed is irrelevant here.
//!
//! Pipeline: in_proj_qkv -> depthwise causal conv1d (+silu) -> split q/k/v ->
//! l2norm(q,k), scale q by 1/sqrt(head_k_dim) -> recurrent gated delta scan
//! (beta = sigmoid(b), g = -exp(A_log)*softplus(a+dt_bias)) -> gated RMSNorm
//! with the z branch -> out_proj.

use anyhow::Result;
use candle_core::{DType, Tensor, D};
use candle_nn::{linear_no_bias, ops, Linear, Module, VarBuilder};

use super::qwen4::Qwen4TextConfig;
use super::qwen4_norm::{GateAct, Qwen4RmsNormGated};

/// softplus(x) = max(x,0) + ln(1 + exp(-|x|)), numerically stable.
fn softplus(x: &Tensor) -> candle_core::Result<Tensor> {
    let ln_term = x.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?;
    x.relu()? + ln_term
}

/// `x * rsqrt(sum(x^2, last) + eps)` — FLA-style L2 normalisation.
fn l2norm_last(x: &Tensor) -> candle_core::Result<Tensor> {
    let ss = x.sqr()?.sum_keepdim(D::Minus1)?;
    let denom = ss.affine(1.0, 1e-6)?.sqrt()?;
    x.broadcast_div(&denom)
}

/// Repeat each head along dim 2 `rep` times (torch repeat_interleave on heads).
/// `x`: `(B, T, heads, dim)` -> `(B, T, heads*rep, dim)`.
fn repeat_interleave_heads(x: &Tensor, rep: usize) -> candle_core::Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (b, t, h, d) = x.dims4()?;
    x.unsqueeze(3)?
        .expand((b, t, h, rep, d))?
        .reshape((b, t, h * rep, d))
}

pub struct GatedDeltaNet {
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    conv_w: Tensor, // (conv_dim, 1, k)
    dt_bias: Tensor,
    a_log: Tensor,
    norm: Qwen4RmsNormGated,
    out_proj: Linear,

    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    conv_kernel: usize,
}

impl GatedDeltaNet {
    pub fn new(cfg: &Qwen4TextConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let num_k_heads = cfg.linear_num_key_heads;
        let num_v_heads = cfg.linear_num_value_heads;
        let head_k_dim = cfg.linear_key_head_dim;
        let head_v_dim = cfg.linear_value_head_dim;
        let key_dim = head_k_dim * num_k_heads;
        let value_dim = head_v_dim * num_v_heads;
        let conv_dim = key_dim * 2 + value_dim;
        let conv_kernel = cfg.linear_conv_kernel_dim;
        let act = GateAct::from_cfg(cfg.output_gate_type.as_deref())?;
        Ok(Self {
            in_proj_qkv: linear_no_bias(h, conv_dim, vb.pp("in_proj_qkv"))?,
            in_proj_z: linear_no_bias(h, value_dim, vb.pp("in_proj_z"))?,
            in_proj_b: linear_no_bias(h, num_v_heads, vb.pp("in_proj_b"))?,
            in_proj_a: linear_no_bias(h, num_v_heads, vb.pp("in_proj_a"))?,
            conv_w: vb.get((conv_dim, 1, conv_kernel), "conv1d.weight")?,
            dt_bias: vb.get(num_v_heads, "dt_bias")?,
            a_log: vb.get(num_v_heads, "A_log")?,
            norm: Qwen4RmsNormGated::new(head_v_dim, cfg.rms_norm_eps, act, vb.pp("norm"))?,
            out_proj: linear_no_bias(value_dim, h, vb.pp("out_proj"))?,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            key_dim,
            value_dim,
            conv_dim,
            conv_kernel,
        })
    }

    /// `x`: `(B, T, hidden)` -> `(B, T, hidden)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, _h) = x.dims3()?;

        // Depthwise causal conv1d over the fused qkv channels, + silu.
        let qkv = self.in_proj_qkv.forward(x)?.transpose(1, 2)?.contiguous()?; // (B, conv_dim, T)
        let conv = qkv
            .conv1d(&self.conv_w, self.conv_kernel - 1, 1, 1, self.conv_dim)?
            .narrow(2, 0, t)?; // causal: keep the first T positions
        let mixed = ops::silu(&conv)?.transpose(1, 2)?.contiguous()?; // (B, T, conv_dim)

        let q =
            mixed
                .narrow(2, 0, self.key_dim)?
                .reshape((b, t, self.num_k_heads, self.head_k_dim))?;
        let k = mixed.narrow(2, self.key_dim, self.key_dim)?.reshape((
            b,
            t,
            self.num_k_heads,
            self.head_k_dim,
        ))?;
        let v = mixed
            .narrow(2, 2 * self.key_dim, self.value_dim)?
            .reshape((b, t, self.num_v_heads, self.head_v_dim))?;

        let z = self
            .in_proj_z
            .forward(x)?
            .reshape((b, t, self.num_v_heads, self.head_v_dim))?;
        let beta = ops::sigmoid(&self.in_proj_b.forward(x)?)?; // (B, T, num_v)
                                                               // g = -exp(A_log) * softplus(a + dt_bias)
        let a = self.in_proj_a.forward(x)?.broadcast_add(&self.dt_bias)?;
        let g = softplus(&a)?.broadcast_mul(&self.a_log.exp()?.neg()?)?; // (B, T, num_v)

        // The recurrence runs in f32 for stability; bring it back to the model
        // dtype so the gated norm + out_proj see matching dtypes (bf16 runs).
        let core = self
            .recurrent_delta_rule(&q, &k, &v, &g, &beta)?
            .to_dtype(x.dtype())?; // (B, T, num_v, head_v)

        // Gated RMSNorm over head_v_dim, then out_proj.
        let core = core.reshape((b * t * self.num_v_heads, self.head_v_dim))?;
        let z = z.reshape((b * t * self.num_v_heads, self.head_v_dim))?;
        let normed = self
            .norm
            .forward(&core, &z)?
            .reshape((b, t, self.value_dim))?;
        Ok(self.out_proj.forward(&normed)?)
    }

    /// Recurrent gated delta rule over the whole sequence from a zero state.
    /// q,k: `(B,T,num_k,head_k)`  v: `(B,T,num_v,head_v)`  g,beta: `(B,T,num_v)`.
    fn recurrent_delta_rule(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
    ) -> Result<Tensor> {
        let (b, t, _, _) = q.dims4()?;
        let (hk, hv, hv_heads) = (self.head_k_dim, self.head_v_dim, self.num_v_heads);
        let rep = self.num_v_heads / self.num_k_heads;

        // Grouped value attention: expand q/k heads to num_v_heads, everything fp32.
        let q = repeat_interleave_heads(q, rep)?.to_dtype(DType::F32)?;
        let k = repeat_interleave_heads(k, rep)?.to_dtype(DType::F32)?;
        let v = v.to_dtype(DType::F32)?;
        let g = g.to_dtype(DType::F32)?;
        let beta = beta.to_dtype(DType::F32)?;

        // -> (B, num_v, T, dim); scalars -> (B, num_v, T).
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let g = g.transpose(1, 2)?.contiguous()?;
        let beta = beta.transpose(1, 2)?.contiguous()?;

        // l2norm q,k; scale q by 1/sqrt(head_k_dim).
        let q = l2norm_last(&q)?.affine(1.0 / (hk as f64).sqrt(), 0.0)?;
        let k = l2norm_last(&k)?;

        let dev = q.device();
        let mut state = Tensor::zeros((b, hv_heads, hk, hv), DType::F32, dev)?;
        let mut outs: Vec<Tensor> = Vec::with_capacity(t);

        for i in 0..t {
            let q_t = q.narrow(2, i, 1)?.squeeze(2)?; // (B, num_v, hk)
            let k_t = k.narrow(2, i, 1)?.squeeze(2)?; // (B, num_v, hk)
            let v_t = v.narrow(2, i, 1)?.squeeze(2)?; // (B, num_v, hv)
            let g_t = g.narrow(2, i, 1)?.squeeze(2)?; // (B, num_v)
            let beta_t = beta.narrow(2, i, 1)?.squeeze(2)?; // (B, num_v)

            // state *= exp(g_t)  (broadcast over hk, hv)
            let decay = g_t.exp()?.reshape((b, hv_heads, 1, 1))?;
            state = state.broadcast_mul(&decay)?;

            // kv_mem = sum_hk(state * k_t)  -> (B, num_v, hv)
            let k_col = k_t.unsqueeze(3)?; // (B, num_v, hk, 1)
            let kv_mem = state.broadcast_mul(&k_col)?.sum(2)?; // (B, num_v, hv)

            // delta = (v_t - kv_mem) * beta_t  -> (B, num_v, hv)
            let delta = v_t.sub(&kv_mem)?.broadcast_mul(&beta_t.unsqueeze(2)?)?; // beta_t (B,num_v,1)

            // state += k_t[..,None] * delta[..,None,:]
            let update = k_col.broadcast_mul(&delta.unsqueeze(2)?)?; // (B,num_v,hk,hv)
            state = (state + update)?;

            // out_i = sum_hk(state * q_t)  -> (B, num_v, hv)
            let out_i = state.broadcast_mul(&q_t.unsqueeze(3)?)?.sum(2)?;
            outs.push(out_i);
        }

        let core = Tensor::stack(&outs, 2)?; // (B, num_v, T, hv)
        Ok(core.transpose(1, 2)?.contiguous()?) // (B, T, num_v, hv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    fn tiny_cfg(num_k: usize, num_v: usize) -> Qwen4TextConfig {
        let json = format!(
            r#"{{
              "vocab_size": 32, "hidden_size": 8, "num_hidden_layers": 1,
              "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
              "num_experts": 2, "num_experts_per_tok": 1,
              "moe_intermediate_size": 4, "shared_expert_intermediate_size": 4,
              "full_attention_interval": 4,
              "linear_conv_kernel_dim": 4, "linear_key_head_dim": 4,
              "linear_value_head_dim": 4, "linear_num_key_heads": {num_k},
              "linear_num_value_heads": {num_v},
              "indexer_budget": 8, "indexer_head_dim": 4, "indexer_n_heads": 1
            }}"#
        );
        serde_json::from_str(&json).unwrap()
    }

    fn weights(cfg: &Qwen4TextConfig, dev: &Device) -> VarBuilder<'static> {
        let h = cfg.hidden_size;
        let num_k = cfg.linear_num_key_heads;
        let num_v = cfg.linear_num_value_heads;
        let key_dim = cfg.linear_key_head_dim * num_k;
        let value_dim = cfg.linear_value_head_dim * num_v;
        let conv_dim = key_dim * 2 + value_dim;
        let k = cfg.linear_conv_kernel_dim;
        // Deterministic small values so the forward stays finite.
        let fill = |n: usize, seed: u64| -> Tensor {
            let mut s = seed.wrapping_add(1);
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
                })
                .collect();
            Tensor::from_vec(v, n, dev).unwrap()
        };
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert(
            "in_proj_qkv.weight".into(),
            fill(conv_dim * h, 1).reshape((conv_dim, h)).unwrap(),
        );
        m.insert(
            "in_proj_z.weight".into(),
            fill(value_dim * h, 2).reshape((value_dim, h)).unwrap(),
        );
        m.insert(
            "in_proj_b.weight".into(),
            fill(num_v * h, 3).reshape((num_v, h)).unwrap(),
        );
        m.insert(
            "in_proj_a.weight".into(),
            fill(num_v * h, 4).reshape((num_v, h)).unwrap(),
        );
        m.insert(
            "conv1d.weight".into(),
            fill(conv_dim * k, 5).reshape((conv_dim, 1, k)).unwrap(),
        );
        m.insert("dt_bias".into(), fill(num_v, 6));
        m.insert("A_log".into(), fill(num_v, 7));
        m.insert("norm.weight".into(), fill(cfg.linear_value_head_dim, 8));
        m.insert(
            "out_proj.weight".into(),
            fill(h * value_dim, 9).reshape((h, value_dim)).unwrap(),
        );
        VarBuilder::from_tensors(m, DType::F32, dev)
    }

    #[test]
    fn forward_preserves_shape() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg(2, 2);
        let net = GatedDeltaNet::new(&cfg, weights(&cfg, &dev)).unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 5, cfg.hidden_size), &dev).unwrap();
        assert_eq!(net.forward(&x).unwrap().dims(), &[2, 5, 8]);
        // seq_len = 1 also works (single-token prefill).
        let x1 = Tensor::randn(0f32, 1.0, (1, 1, cfg.hidden_size), &dev).unwrap();
        assert_eq!(net.forward(&x1).unwrap().dims(), &[1, 1, 8]);
    }

    #[test]
    fn grouped_value_heads_preserve_shape() {
        // num_v = 2 * num_k exercises the repeat_interleave grouping path.
        let dev = Device::Cpu;
        let cfg = tiny_cfg(2, 4);
        let net = GatedDeltaNet::new(&cfg, weights(&cfg, &dev)).unwrap();
        let x = Tensor::randn(0f32, 1.0, (1, 3, cfg.hidden_size), &dev).unwrap();
        assert_eq!(net.forward(&x).unwrap().dims(), &[1, 3, 8]);
    }
}
