// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-Exp n-gram Parallel-Layer-Embedding (PLE).
//!
//! The forward is validated bit-exact against transformers on a tiny model (the
//! integer hashing included). The released multimodal checkpoint shards the
//! n-gram table (`ngram_embedding.shard_{k}.weight`, tens of GiB); it is
//! reassembled on load (see `load_ngram_embedding`).
//!
//! Faithful to `Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`, no-cache
//! single-prefill path only (cache/conv-state and padding-mask paths dropped).
//! The n-gram id computation (segment-aware right shifts, multiplier mixing via
//! wrapping i64 XOR, per-head prime modulo + offset) is done in Rust so the
//! hashing is exact; candle handles the embedding lookup, projections, grouped
//! RMSNorms, the signed-sqrt key/query gate, and the dilated depthwise causal
//! conv. Output shape is `(batch, seq, hc_count * hidden_size)` — it adds
//! straight into the widened hyper-connection residual stream.

use anyhow::Result;
use candle_core::{DType, Tensor, D};
use candle_nn::{linear_no_bias, ops, Linear, Module, VarBuilder};

use super::qwen4::Qwen4TextConfig;
use super::qwen4_norm::Qwen4RmsNorm;

// ─── Integer hashing (exact port; u64 wrapping == Python `& _MASK64`) ───────────
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(value: u64) -> u64 {
    let v = value.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    let v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

fn build_layer_multipliers(
    unigram_vocab_size: u64,
    ngram_size: usize,
    ple_layer_index: u64,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / unigram_vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut d = 3u64;
    while d * d <= value {
        if value.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

// ─── N-gram embedding ───────────────────────────────────────────────────────
struct NGramEmbedding {
    embedding: Tensor, // (padded_vocab, head_dim_per_ngram)
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_heads: usize,
    context_len: usize,
    head_dim_per_ngram: usize,
    eos: i64,
}

/// Load the n-gram embedding table. The released multimodal checkpoint splits it
/// into `ngram_embedding.shard_{k}.weight` (the table is tens of GiB); the
/// text-only reference checkpoint stores a single `ngram_embedding.weight`.
fn load_ngram_embedding(vb: &VarBuilder, padded: usize, dim: usize) -> Result<Tensor> {
    // Try the single tensor first (reference checkpoint, and lazy VarMap backends
    // where `contains_tensor` can't see not-yet-created vars); fall back to the
    // sharded layout only on a genuine miss.
    if let Ok(t) = vb.get((padded, dim), "ngram_embedding.weight") {
        return Ok(t);
    }
    let evb = vb.pp("ngram_embedding");
    let mut shards = Vec::new();
    let mut i = 0usize;
    while evb.contains_tensor(&format!("shard_{i}.weight")) {
        shards.push(evb.get_unchecked(&format!("shard_{i}.weight"))?);
        i += 1;
    }
    if shards.is_empty() {
        anyhow::bail!("PLE ngram_embedding: neither `.weight` nor `.shard_0.weight` present");
    }
    let table = Tensor::cat(&shards, 0)?;
    let rows = table.dim(0)?;
    if rows != padded {
        anyhow::bail!("PLE ngram_embedding: {i} shards gave {rows} rows, config implies {padded}");
    }
    Ok(table)
}

impl NGramEmbedding {
    fn new(
        cfg: &Qwen4TextConfig,
        embedding_dim: usize,
        ple_layer_index: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let ngram_size = cfg.ngram_size;
        let heads_per_ngram = cfg.heads_per_ngram;
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        let head_dim_per_ngram = embedding_dim / ngram_heads;

        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total: i64 = 0;
        for head_idx in 0..ngram_heads {
            let global = ple_layer_index * ngram_heads + head_idx;
            let size =
                find_nth_prime_after(cfg.ngram_vocab_size_base as u64 - 1, global + 1) as i64;
            head_vocab_sizes.push(size);
            head_offsets.push(total);
            total += size;
        }
        let multipliers = build_layer_multipliers(
            cfg.vocab_size as u64,
            ngram_size,
            ple_layer_index as u64,
            cfg.seed,
        );
        let divisor = cfg.make_ngram_vocab_size_divisible_by as i64;
        let padded = (total + divisor - 1) / divisor * divisor;

        Ok(Self {
            embedding: load_ngram_embedding(&vb, padded as usize, head_dim_per_ngram)?,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            ngram_size,
            heads_per_ngram,
            ngram_heads,
            context_len: ngram_size - 1,
            head_dim_per_ngram,
            eos: cfg.eos_id(),
        })
    }

    /// Segment-aware right shift (reset at EOS); mirrors `_shift_right_ignore_eos`.
    fn shift_right_ignore_eos(&self, hist: &[i64], shift: usize) -> Vec<i64> {
        if shift == 0 {
            return hist.to_vec();
        }
        let l = hist.len();
        let mut prev_eos_incl = vec![-1i64; l];
        let mut run = -1i64;
        for (i, (&tok, slot)) in hist.iter().zip(prev_eos_incl.iter_mut()).enumerate() {
            if tok == self.eos {
                run = i as i64;
            }
            *slot = run;
        }
        let mut out = Vec::with_capacity(l);
        for i in 0..l {
            let previous_eos = if i == 0 { -1 } else { prev_eos_incl[i - 1] };
            let segment_start = previous_eos + 1;
            let position_in_segment = i as i64 - segment_start;
            let source_pos = i as i64 - shift as i64;
            let gather = source_pos.max(0) as usize;
            let valid = position_in_segment >= shift as i64 && source_pos >= 0;
            out.push(if valid { hist[gather] } else { self.eos });
        }
        out
    }

    /// `input_ids`: `(B, T)` -> `(B, T, ngram_heads * head_dim_per_ngram)`.
    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (b, t) = input_ids.dims2()?;
        let dev = input_ids.device();
        let ids: Vec<i64> = input_ids.to_dtype(DType::I64)?.flatten_all()?.to_vec1()?;
        let l = self.context_len + t;

        let mut out_ids: Vec<u32> = Vec::with_capacity(b * t * self.ngram_heads);
        for bi in 0..b {
            let mut hist = vec![self.eos; self.context_len];
            hist.extend_from_slice(&ids[bi * t..(bi + 1) * t]);
            let shifted: Vec<Vec<i64>> = (0..self.ngram_size)
                .map(|s| self.shift_right_ignore_eos(&hist, s))
                .collect();

            // Keep only the last T positions (`[:, -T:]`).
            for li in self.context_len..l {
                for ngram in 2..=self.ngram_size {
                    let mut mixed = shifted[0][li].wrapping_mul(self.multipliers[0]);
                    for position in 1..ngram {
                        mixed ^= shifted[position][li].wrapping_mul(self.multipliers[position]);
                    }
                    let start = (ngram - 2) * self.heads_per_ngram;
                    for h in 0..self.heads_per_ngram {
                        let gh = start + h;
                        let id =
                            mixed.rem_euclid(self.head_vocab_sizes[gh]) + self.head_offsets[gh];
                        out_ids.push(id as u32);
                    }
                }
            }
        }

        let idx = Tensor::from_vec(out_ids, b * t * self.ngram_heads, dev)?;
        let looked = self.embedding.index_select(&idx, 0)?; // (B*T*ngram_heads, hdpg)
        Ok(looked.reshape((b, t, self.ngram_heads * self.head_dim_per_ngram))?)
    }
}

// ─── PLE layer ────────────────────────────────────────────────────────────────
/// Injects hashed n-gram features into the widened residual stream.
pub struct PleLayer {
    ple_embedding: NGramEmbedding,
    key_proj: Linear,
    value_proj: Linear,
    norm_key: Qwen4RmsNorm,
    norm_query: Qwen4RmsNorm,
    norm_conv: Qwen4RmsNorm,
    conv_weight: Tensor, // (hc*H, 1, kernel)
    hc_count: usize,
    hidden: usize,
    dilation: usize,
}

impl PleLayer {
    pub fn new(cfg: &Qwen4TextConfig, ple_layer_index: usize, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let wide = h * hc;
        let ple_embed_dim = cfg.resolved_ple_embed_dim();
        let kernel = cfg.ple_conv_kernel_size;
        Ok(Self {
            ple_embedding: NGramEmbedding::new(
                cfg,
                ple_embed_dim,
                ple_layer_index,
                vb.pp("ple_embedding"),
            )?,
            key_proj: linear_no_bias(ple_embed_dim, wide, vb.pp("key_proj"))?,
            value_proj: linear_no_bias(ple_embed_dim, h, vb.pp("value_proj"))?,
            norm_key: Qwen4RmsNorm::new(wide, cfg.rms_norm_eps, Some(h), vb.pp("norm_key"))?,
            norm_query: Qwen4RmsNorm::new(wide, cfg.rms_norm_eps, Some(h), vb.pp("norm_query"))?,
            norm_conv: Qwen4RmsNorm::new(wide, cfg.rms_norm_eps, Some(h), vb.pp("norm_conv"))?,
            conv_weight: vb.get((wide, 1, kernel), "conv1d.weight")?,
            hc_count: hc,
            hidden: h,
            dilation: cfg.ngram_size,
        })
    }

    /// `hidden_states`: `(B, T, hc*H)`, `input_ids`: `(B, T)` -> `(B, T, hc*H)`.
    pub fn forward(&self, hidden_states: &Tensor, input_ids: &Tensor) -> Result<Tensor> {
        let (b, t, _) = hidden_states.dims3()?;
        let (hc, h) = (self.hc_count, self.hidden);

        let emb = self.ple_embedding.forward(input_ids)?; // (B,T,ple_embed_dim)
        let key = self
            .norm_key
            .forward(&self.key_proj.forward(&emb)?)?
            .reshape((b, t, hc, h))?;
        let value = self.value_proj.forward(&emb)?; // (B,T,H)
        let query = self
            .norm_query
            .forward(hidden_states)?
            .reshape((b, t, hc, h))?;

        let gate = ((&key * &query)?.sum_keepdim(D::Minus1)? / (h as f64).sqrt())?; // (B,T,hc,1)
        let gate = signed_sqrt(&gate)?;
        let gated = ops::sigmoid(&gate)?.broadcast_mul(&value.reshape((b, t, 1, h))?)?; // (B,T,hc,H)
        let gated_flat = gated.reshape((b, t, hc * h))?;

        let gated_normed = self.norm_conv.forward(&gated_flat)?;
        let conv = self.short_conv(&gated_normed)?;
        Ok((gated_flat + conv)?)
    }

    /// Depthwise dilated causal conv1d + silu over `(B, T, C)`.
    fn short_conv(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, c) = x.dims3()?;
        let xt = x.transpose(1, 2)?.contiguous()?; // (B,C,T)
        let kernel = self.conv_weight.dim(2)?;
        let pad = (kernel - 1) * self.dilation;
        let xpad = xt.pad_with_zeros(2, pad, 0)?; // causal left pad
        let y = xpad.conv1d(&self.conv_weight, 0, 1, self.dilation, c)?; // (B,C,T)
        Ok(ops::silu(&y)?.transpose(1, 2)?.contiguous()?)
    }
}

/// `sign(g) * sqrt(max(|g|, 1e-6))`.
fn signed_sqrt(g: &Tensor) -> Result<Tensor> {
    let abs = g.abs()?;
    let mag = abs.clamp(1e-6, f64::INFINITY)?.sqrt()?;
    let sign = g.broadcast_div(&abs.clamp(1e-20, f64::INFINITY)?)?;
    Ok((sign * mag)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    #[test]
    fn splitmix64_matches_u128_reference() {
        // Independent impl: explicit u128 masking instead of u64 wrapping.
        fn reference(value: u64) -> u64 {
            let mask = u64::MAX as u128;
            let mut v = value as u128;
            v = (v + SPLITMIX_GAMMA as u128) & mask;
            v = ((v ^ (v >> 30)) * SPLITMIX_M1 as u128) & mask;
            v = ((v ^ (v >> 27)) * SPLITMIX_M2 as u128) & mask;
            ((v ^ (v >> 31)) & mask) as u64
        }
        for x in [
            0u64,
            1,
            42,
            1234,
            u64::MAX,
            0x9E37_79B9_7F4A_7C15,
            20_000_000,
        ] {
            assert_eq!(splitmix64(x), reference(x), "x={x}");
        }
        // Deterministic.
        assert_eq!(splitmix64(7), splitmix64(7));
    }

    #[test]
    fn primes() {
        assert!(is_prime(2) && is_prime(11) && is_prime(101));
        assert!(!is_prime(0) && !is_prime(1) && !is_prime(10) && !is_prime(100));
        assert_eq!(find_nth_prime_after(10, 1), 11);
        assert_eq!(find_nth_prime_after(100, 1), 101);
        assert_eq!(find_nth_prime_after(1, 3), 5); // 2,3,5
    }

    #[test]
    fn multipliers_are_odd() {
        let m = build_layer_multipliers(248320, 3, 0, 1234);
        assert_eq!(m.len(), 3);
        assert!(m.iter().all(|&x| x > 0 && x % 2 == 1));
    }

    fn tiny_cfg() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{"vocab_size":50,"hidden_size":8,"num_hidden_layers":3,
                "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
                "num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":2,
                "shared_expert_intermediate_size":2,"full_attention_interval":4,
                "linear_conv_kernel_dim":4,"linear_key_head_dim":2,"linear_value_head_dim":2,
                "linear_num_key_heads":1,"linear_num_value_heads":1,"indexer_budget":8,
                "indexer_head_dim":2,"indexer_n_heads":1,"hc_count":2,"hc_lowrank":3,
                "ngram_vocab_size_base":50,"ngram_size":3,"heads_per_ngram":2,
                "ple_embed_dim":8,"ple_conv_kernel_size":4,
                "make_ngram_vocab_size_divisible_by":8}"#,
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

    #[test]
    fn ple_forward_shape_matches_wide_stream() {
        let c = tiny_cfg();
        let dev = Device::Cpu;
        let (h, hc) = (c.hidden_size, c.hc_count);
        let wide = h * hc;
        let ple_embed_dim = c.resolved_ple_embed_dim();
        let ngram_heads = (c.ngram_size - 1) * c.heads_per_ngram;
        let hdpg = ple_embed_dim / ngram_heads;

        // Reproduce padded vocab to size the embedding table exactly.
        let mut total = 0i64;
        for gh in 0..ngram_heads {
            total += find_nth_prime_after(c.ngram_vocab_size_base as u64 - 1, gh + 1) as i64;
        }
        let div = c.make_ngram_vocab_size_divisible_by as i64;
        let padded = ((total + div - 1) / div * div) as usize;

        let dev_ref = &dev;
        let t2 = |v: Vec<f32>, shp: (usize, usize)| Tensor::from_vec(v, shp, dev_ref).unwrap();
        let mut w: HashMap<String, Tensor> = HashMap::new();
        w.insert(
            "ple_embedding.ngram_embedding.weight".into(),
            Tensor::from_vec(fill(padded * hdpg, 1), (padded, hdpg), &dev).unwrap(),
        );
        w.insert(
            "key_proj.weight".into(),
            t2(fill(wide * ple_embed_dim, 2), (wide, ple_embed_dim)),
        );
        w.insert(
            "value_proj.weight".into(),
            t2(fill(h * ple_embed_dim, 3), (h, ple_embed_dim)),
        );
        for (name, s) in [("norm_key", 4u64), ("norm_query", 5), ("norm_conv", 6)] {
            w.insert(
                format!("{name}.weight"),
                Tensor::from_vec(fill(wide, s), wide, &dev).unwrap(),
            );
        }
        w.insert(
            "conv1d.weight".into(),
            Tensor::from_vec(
                fill(wide * c.ple_conv_kernel_size, 7),
                (wide, 1, c.ple_conv_kernel_size),
                &dev,
            )
            .unwrap(),
        );

        let vb = VarBuilder::from_tensors(w, DType::F32, &dev);
        let ple = PleLayer::new(&c, 0, vb).unwrap();

        let t = 5;
        let hidden = Tensor::from_vec(fill(t * wide, 9), (1, t, wide), &dev).unwrap();
        let input_ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, t), &dev).unwrap();
        let out = ple.forward(&hidden, &input_ids).unwrap();
        assert_eq!(out.dims(), &[1, t, wide]);
    }
}
