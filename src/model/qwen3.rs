// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//
// The forward-pass math (per-head q/k RMSNorm, RoPE, GQA, SwiGLU) follows the
// Qwen3 implementation in candle-transformers 0.11 (Apache-2.0 / MIT), reduced
// to the single standard-attention path and extended to return the per-layer
// residual stream, which abliteration needs and the upstream model does not
// expose.
//
//! A minimal, inference-only Qwen3 decoder that returns residual-stream
//! activations. No KV cache: monk only ever runs a single prefill per prompt.

use crate::config::Config;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{
    embedding, linear_b, linear_no_bias, rms_norm, Embedding, Linear, Module, RmsNorm, VarBuilder,
};
use std::sync::Arc;

/// Repeat each KV head `n` times along the head dim for grouped-query attention.
fn repeat_kv(x: Tensor, n: usize) -> candle_core::Result<Tensor> {
    if n == 1 {
        return Ok(x);
    }
    let (b, kv_heads, seq, head_dim) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, kv_heads, n, seq, head_dim))?
        .reshape((b, kv_heads * n, seq, head_dim))
}

struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    fn new(dtype: DType, cfg: &Config, dev: &Device) -> candle_core::Result<Self> {
        let dim = cfg.head_dim();
        let max_seq = cfg.max_position_embeddings();
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / (cfg.rope_theta.powf(i as f64 / dim as f64) as f32))
            .collect();
        let inv_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_len), dev)?;
        let t = Tensor::arange(0u32, max_seq as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            cos: freqs.cos()?.to_dtype(dtype)?,
            sin: freqs.sin()?.to_dtype(dtype)?,
        })
    }

    /// q, k: (B, H, L, D). Prefill only, so position offset is always 0.
    fn apply(&self, q: &Tensor, k: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let (_, _, seq, _) = q.dims4()?;
        let cos = self.cos.narrow(0, 0, seq)?;
        let sin = self.sin.narrow(0, 0, seq)?;
        let q = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q, k))
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        Ok(Self {
            gate: linear_no_bias(h, i, vb.pp("gate_proj"))?,
            up: linear_no_bias(h, i, vb.pp("up_proj"))?,
            down: linear_no_bias(i, h, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let lhs = candle_nn::ops::silu(&self.gate.forward(x)?)?;
        let rhs = self.up.forward(x)?;
        self.down.forward(&(lhs * rhs)?)
    }
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary: Arc<Rotary>,
}

impl Attention {
    fn new(cfg: &Config, rotary: Arc<Rotary>, vb: VarBuilder) -> Result<Self> {
        let hd = cfg.head_dim();
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_kv_heads());
        let b = cfg.attention_bias;
        Ok(Self {
            q_proj: linear_b(cfg.hidden_size, nh * hd, b, vb.pp("q_proj"))?,
            k_proj: linear_b(cfg.hidden_size, nkv * hd, b, vb.pp("k_proj"))?,
            v_proj: linear_b(cfg.hidden_size, nkv * hd, b, vb.pp("v_proj"))?,
            o_proj: linear_b(nh * hd, cfg.hidden_size, b, vb.pp("o_proj"))?,
            q_norm: rms_norm(hd, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: rms_norm(hd, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            rotary,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor) -> candle_core::Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        // (B, L, H, D) -> (B, H, L, D)
        let q = q
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        // Per-head RMSNorm on q and k (Qwen3).
        let q = self
            .q_norm
            .forward(&q.flatten(0, 2)?)?
            .reshape((b, self.num_heads, l, self.head_dim))?;
        let k = self
            .k_norm
            .forward(&k.flatten(0, 2)?)?
            .reshape((b, self.num_kv_heads, l, self.head_dim))?;

        let (q, k) = self.rotary.apply(&q, &k)?;

        let groups = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(k, groups)?.contiguous()?;
        let v = repeat_kv(v, groups)?.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q.contiguous()?.matmul(&k.transpose(2, 3)?)? * scale)?;
        let scores = scores.broadcast_add(mask)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v)?; // (B, H, L, D)

        ctx.transpose(1, 2)?
            .reshape((b, l, self.num_heads * self.head_dim))?
            .apply(&self.o_proj)
    }
}

struct Layer {
    attn: Attention,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

impl Layer {
    fn new(cfg: &Config, rotary: Arc<Rotary>, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            attn: Attention::new(cfg, rotary, vb.pp("self_attn"))?,
            mlp: Mlp::new(cfg, vb.pp("mlp"))?,
            ln1: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            ln2: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.attn.forward(&self.ln1.forward(x)?, mask)?;
        let x = (x + h)?;
        let h2 = self.mlp.forward(&self.ln2.forward(&x)?)?;
        x + h2
    }
}

pub struct Model {
    embed: Embedding,
    layers: Vec<Layer>,
    device: Device,
    dtype: DType,
}

impl Model {
    pub fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let embed = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("model.embed_tokens"))?;
        let rotary = Arc::new(Rotary::new(vb.dtype(), cfg, vb.device())?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vl = vb.pp("model.layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(Layer::new(cfg, rotary.clone(), vl.pp(i))?);
        }
        Ok(Self {
            embed,
            layers,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    fn causal_mask(&self, seq: usize) -> candle_core::Result<Tensor> {
        let mut data = vec![0f32; seq * seq];
        for i in 0..seq {
            for j in (i + 1)..seq {
                data[i * seq + j] = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(data, (seq, seq), &self.device)?.to_dtype(self.dtype)
    }

    /// Run one prompt and return the residual-stream activation at the **last
    /// token** after each decoder layer — `num_hidden_layers` tensors of shape
    /// `(hidden_size,)`, in f32.
    pub fn last_token_residuals(&self, tokens: &[u32]) -> Result<Vec<Tensor>> {
        let seq = tokens.len();
        let input = Tensor::from_vec(tokens.to_vec(), (1, seq), &self.device)?;
        let mask = self.causal_mask(seq)?;
        let mut h = self.embed.forward(&input)?;
        let mut out = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            h = layer.forward(&h, &mask)?;
            // last position, drop batch+seq dims -> (hidden,)
            let last = h.narrow(1, seq - 1, 1)?.squeeze(1)?.squeeze(0)?;
            out.push(last.to_dtype(DType::F32)?);
        }
        Ok(out)
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}
