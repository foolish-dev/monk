// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-Exp hyper-connection mixer (`Qwen4MoeTextGatedResidual`).
//!
//! Qwen4-Exp keeps a *widened* residual stream of `hc_count * hidden_size`
//! features. Before each sub-block (attention / MoE) this mixer collapses that
//! wide stream to a single `hidden_size` input, and emits per-connection
//! injection weights used to scatter the sub-block's narrow output back into
//! the wide stream (that scatter lives in the decoder layer, not here).
//!
//! forward(wide) -> (mixed, injection_weights):
//!   normed   = hc_norm(wide)                      # grouped RMSNorm, group=H
//!   w        = sigmoid(up(silu(down(normed)/hc))) # (.., hc*H)
//!   mixed    = mean_hc( w.view(hc,H) * normed.view(hc,H) )   # (.., H)
//!   inject   = 2 * sigmoid(block_inject(normed) / hc)        # (.., hc)
//!
//! The mixing is deterministic elementwise/matmul math, so it is verified here
//! against a plain-Rust reference — unlike the tensor-flow blind modules.

use anyhow::Result;
use candle_nn::{linear_no_bias, ops, Linear, Module, VarBuilder};

use super::qwen4::Qwen4TextConfig;
use super::qwen4_norm::Qwen4RmsNorm;
use candle_core::Tensor;

pub struct GatedResidual {
    hc_norm: Qwen4RmsNorm,
    down: Linear,
    up: Linear,
    /// Present only when `use_combine` (the per-sub-block mixers); the final
    /// model-level `hyper_connection_mixer` is built with `use_combine=false`
    /// and only collapses the wide stream to `(.., hidden)`.
    block_inject: Option<Linear>,
    hc_count: usize,
    hidden: usize,
}

impl GatedResidual {
    pub fn new(cfg: &Qwen4TextConfig, vb: VarBuilder, use_combine: bool) -> Result<Self> {
        let hc = cfg.hc_count;
        let h = cfg.hidden_size;
        let wide = hc * h;
        let block_inject = if use_combine {
            Some(linear_no_bias(wide, hc, vb.pp("block_inject_weight"))?)
        } else {
            None
        };
        Ok(Self {
            hc_norm: Qwen4RmsNorm::new(wide, cfg.rms_norm_eps, Some(h), vb.pp("hc_norm"))?,
            down: linear_no_bias(wide, cfg.hc_lowrank, vb.pp("input_mix_weight_down"))?,
            up: linear_no_bias(cfg.hc_lowrank, wide, vb.pp("input_mix_weight_up"))?,
            block_inject,
            hc_count: hc,
            hidden: h,
        })
    }

    /// Shared: normalise the wide stream and produce the mixed `(B,T,H)` input.
    fn normed_and_mixed(&self, wide: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = wide.dims3()?;
        let normed = self.hc_norm.forward(wide)?; // (B,T,hc*H)
        let mix = ops::silu(&(self.down.forward(&normed)? / self.hc_count as f64)?)?;
        let mix = ops::sigmoid(&self.up.forward(&mix)?)?; // (B,T,hc*H)
        let mix = mix.reshape((b, t, self.hc_count, self.hidden))?;
        let normed_hc = normed.reshape((b, t, self.hc_count, self.hidden))?;
        let mixed = (mix * normed_hc)?.mean(2)?; // mean over hc -> (B,T,H)
        Ok((normed, mixed))
    }

    /// `wide`: `(B, T, hc_count*hidden)` -> (`mixed` `(B,T,hidden)`,
    /// `injection_weights` `(B,T,hc_count)`). Requires `use_combine=true`.
    pub fn forward(&self, wide: &Tensor) -> Result<(Tensor, Tensor)> {
        let (normed, mixed) = self.normed_and_mixed(wide)?;
        let block_inject = self
            .block_inject
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("GatedResidual::forward needs use_combine=true"))?;
        let inject =
            (ops::sigmoid(&(block_inject.forward(&normed)? / self.hc_count as f64)?)? * 2.0)?;
        Ok((mixed, inject))
    }

    /// Collapse the wide stream to `(B,T,hidden)` with no injection weights
    /// (the model-level final mixer, `use_combine=false`).
    pub fn forward_mix(&self, wide: &Tensor) -> Result<Tensor> {
        Ok(self.normed_and_mixed(wide)?.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use std::collections::HashMap;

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

    #[test]
    fn mixer_matches_reference() {
        // hc_count 2, hidden 2 (wide 4), lowrank 3; one token.
        let c: Qwen4TextConfig = serde_json::from_str(
            r#"{"vocab_size":10,"hidden_size":2,"num_hidden_layers":1,
                "num_attention_heads":2,"num_key_value_heads":1,"head_dim":2,
                "num_experts":2,"num_experts_per_tok":1,"moe_intermediate_size":2,
                "shared_expert_intermediate_size":2,"full_attention_interval":4,
                "linear_conv_kernel_dim":4,"linear_key_head_dim":2,"linear_value_head_dim":2,
                "linear_num_key_heads":1,"linear_num_value_heads":1,"indexer_budget":8,
                "indexer_head_dim":2,"indexer_n_heads":1,"hc_count":2,"hc_lowrank":3}"#,
        )
        .unwrap();
        let (hc, h, lr, wide) = (2usize, 2usize, 3usize, 4usize);
        let dev = Device::Cpu;

        let hcn = fill(wide, 1);
        let down = fill(lr * wide, 2);
        let up = fill(wide * lr, 3);
        let binj = fill(hc * wide, 4);

        let mut w: HashMap<String, Tensor> = HashMap::new();
        w.insert(
            "hc_norm.weight".into(),
            Tensor::from_vec(hcn.clone(), wide, &dev).unwrap(),
        );
        w.insert(
            "input_mix_weight_down.weight".into(),
            Tensor::from_vec(down.clone(), (lr, wide), &dev).unwrap(),
        );
        w.insert(
            "input_mix_weight_up.weight".into(),
            Tensor::from_vec(up.clone(), (wide, lr), &dev).unwrap(),
        );
        w.insert(
            "block_inject_weight.weight".into(),
            Tensor::from_vec(binj.clone(), (hc, wide), &dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(w, DType::F32, &dev);
        let gr = GatedResidual::new(&c, vb, true).unwrap();

        let x = fill(wide, 99);
        let xt = Tensor::from_vec(x.clone(), (1, 1, wide), &dev).unwrap();
        let (mixed, inject) = gr.forward(&xt).unwrap();
        let mixed: Vec<f32> = mixed.flatten_all().unwrap().to_vec1().unwrap();
        let inject: Vec<f32> = inject.flatten_all().unwrap().to_vec1().unwrap();

        // Reference. Grouped RMSNorm (group=H) then *(1+w).
        let matvec = |mat: &[f32], v: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| (0..cols).map(|cc| mat[r * cols + cc] * v[cc]).sum())
                .collect()
        };
        let mut normed = vec![0f32; wide];
        for g in 0..hc {
            let seg = &x[g * h..(g + 1) * h];
            let ms = seg.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let inv = 1.0 / (ms + 1e-6f32).sqrt();
            for j in 0..h {
                normed[g * h + j] = seg[j] * inv * (1.0 + hcn[g * h + j]);
            }
        }
        let d: Vec<f32> = matvec(&down, &normed, lr, wide)
            .iter()
            .map(|v| silu(v / hc as f32))
            .collect();
        let u: Vec<f32> = matvec(&up, &d, wide, lr)
            .iter()
            .map(|v| sigmoid(*v))
            .collect();
        let mut want_mixed = vec![0f32; h];
        for j in 0..h {
            let s: f32 = (0..hc).map(|g| u[g * h + j] * normed[g * h + j]).sum();
            want_mixed[j] = s / hc as f32;
        }
        let bi = matvec(&binj, &normed, hc, wide);
        let want_inject: Vec<f32> = bi.iter().map(|v| 2.0 * sigmoid(v / hc as f32)).collect();

        for j in 0..h {
            assert!(
                (mixed[j] - want_mixed[j]).abs() < 1e-5,
                "mixed {j}: {} vs {}",
                mixed[j],
                want_mixed[j]
            );
        }
        for g in 0..hc {
            assert!((inject[g] - want_inject[g]).abs() < 1e-5, "inject {g}");
            assert!(inject[g] > 0.0 && inject[g] < 2.0);
        }
    }
}
