// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-Exp RMSNorm variants shared by the attention, DeltaNet and
//! hyper-connection modules.
//!
//!   * [`Qwen4RmsNorm`] — RMSNorm scaled by `(1 + weight)` (Qwen4 stores the
//!     weight as a delta from 1), with an optional `group_size`: the last dim
//!     is split into contiguous groups, each normalised independently, then
//!     flattened back (used by the hyper-connection `hc_norm`).
//!   * [`Qwen4RmsNormGated`] — normalise (weight, no `+1`) then multiply by
//!     `act(gate)`; the gated DeltaNet output norm.
//!
//! Faithful ports of `Qwen4MoeTextRMSNorm` / `Qwen4MoeTextRMSNormGated`,
//! verified against a plain-Rust reference. Numerics for these are
//! self-contained (no dependence on the full model), so this module is fully
//! validated here, unlike the tensor-flow modules built on top of it.

use anyhow::{bail, Result};
use candle_core::{DType, Tensor, D};
use candle_nn::{ops, VarBuilder};

/// `x * rsqrt(mean(x^2, last) + eps)` over the last dim.
fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = (var + eps)?.sqrt()?;
    Ok(x.broadcast_div(&denom)?)
}

/// RMSNorm with Qwen4's `(1 + weight)` scaling and optional group normalisation.
pub struct Qwen4RmsNorm {
    weight: Tensor,
    eps: f64,
    group_size: Option<usize>,
}

impl Qwen4RmsNorm {
    pub fn new(hidden: usize, eps: f64, group_size: Option<usize>, vb: VarBuilder) -> Result<Self> {
        if let Some(g) = group_size {
            if g == 0 || !hidden.is_multiple_of(g) {
                bail!("hidden_size ({hidden}) must be divisible by group_size ({g})");
            }
        }
        Ok(Self {
            weight: vb.get(hidden, "weight")?,
            eps,
            group_size,
        })
    }

    /// `x`: `(.., H)` -> `(.., H)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let normed = match self.group_size {
            None => rms(&xf, self.eps)?,
            Some(g) => {
                let dims = xf.dims().to_vec();
                let h = *dims.last().expect("rank >= 1");
                let mut grouped = dims[..dims.len() - 1].to_vec();
                grouped.push(h / g);
                grouped.push(g);
                let nr = rms(&xf.reshape(grouped)?, self.eps)?;
                nr.reshape(dims)?
            }
        };
        let w = (self.weight.to_dtype(DType::F32)? + 1.0)?;
        Ok(normed.broadcast_mul(&w)?.to_dtype(dt)?)
    }
}

/// Activation applied to the gate in [`Qwen4RmsNormGated`].
#[derive(Clone, Copy)]
pub enum GateAct {
    Silu,
    Sigmoid,
}

impl GateAct {
    /// Resolve from `output_gate_type` (falling back to hidden_act = silu).
    pub fn from_cfg(output_gate_type: Option<&str>) -> Result<Self> {
        match output_gate_type.unwrap_or("silu") {
            "silu" => Ok(GateAct::Silu),
            "sigmoid" => Ok(GateAct::Sigmoid),
            other => bail!("unsupported output gate activation {other:?}"),
        }
    }

    fn apply(self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            GateAct::Silu => ops::silu(x),
            GateAct::Sigmoid => ops::sigmoid(x),
        }
    }
}

/// Norm-before-gate: `(weight * rmsnorm(x)) * act(gate)`.
pub struct Qwen4RmsNormGated {
    weight: Tensor,
    eps: f64,
    act: GateAct,
}

impl Qwen4RmsNormGated {
    pub fn new(hidden: usize, eps: f64, act: GateAct, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(hidden, "weight")?,
            eps,
            act,
        })
    }

    /// `x`, `gate`: `(.., H)` -> `(.., H)`.
    pub fn forward(&self, x: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let normed = rms(&x.to_dtype(DType::F32)?, self.eps)?;
        let h = normed.broadcast_mul(&self.weight.to_dtype(DType::F32)?)?;
        let g = self.act.apply(&gate.to_dtype(DType::F32)?)?;
        Ok((h * g)?.to_dtype(dt)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    fn vb(name: &str, w: Vec<f32>, dev: &Device) -> VarBuilder<'static> {
        let n = w.len();
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert(name.into(), Tensor::from_vec(w, n, dev).unwrap());
        VarBuilder::from_tensors(m, DType::F32, dev)
    }

    fn ref_rms(x: &[f32], eps: f64) -> Vec<f32> {
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean_sq + eps as f32).sqrt();
        x.iter().map(|v| v * inv).collect()
    }

    #[test]
    fn rmsnorm_plain_vs_reference() {
        let dev = Device::Cpu;
        let w = vec![0.1f32, -0.2, 0.3, 0.0];
        let norm = Qwen4RmsNorm::new(4, 1e-6, None, vb("weight", w.clone(), &dev)).unwrap();
        let x = vec![1.0f32, 2.0, -3.0, 0.5];
        let got: Vec<f32> = norm
            .forward(&Tensor::from_vec(x.clone(), (1, 4), &dev).unwrap())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let r = ref_rms(&x, 1e-6);
        for i in 0..4 {
            let want = r[i] * (1.0 + w[i]);
            assert!((got[i] - want).abs() < 1e-5, "i{i}: {} vs {want}", got[i]);
        }
    }

    #[test]
    fn rmsnorm_grouped_normalises_each_group() {
        let dev = Device::Cpu;
        // hidden 4, group_size 2 -> two groups of 2, each normalised alone.
        let w = vec![0.0f32; 4];
        let norm = Qwen4RmsNorm::new(4, 1e-6, Some(2), vb("weight", w, &dev)).unwrap();
        let x = vec![1.0f32, 2.0, -3.0, 0.5];
        let got: Vec<f32> = norm
            .forward(&Tensor::from_vec(x.clone(), (1, 4), &dev).unwrap())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let mut want = ref_rms(&x[0..2], 1e-6);
        want.extend(ref_rms(&x[2..4], 1e-6));
        for i in 0..4 {
            assert!(
                (got[i] - want[i]).abs() < 1e-5,
                "i{i}: {} vs {}",
                got[i],
                want[i]
            );
        }
    }

    #[test]
    fn rmsnorm_gated_norm_then_gate() {
        let dev = Device::Cpu;
        let w = vec![1.0f32, 1.0, 1.0, 1.0];
        let norm = Qwen4RmsNormGated::new(4, 1e-6, GateAct::Silu, vb("weight", w, &dev)).unwrap();
        let x = vec![1.0f32, 2.0, -3.0, 0.5];
        let gate = vec![0.5f32, -1.0, 2.0, 0.0];
        let got: Vec<f32> = norm
            .forward(
                &Tensor::from_vec(x.clone(), (1, 4), &dev).unwrap(),
                &Tensor::from_vec(gate.clone(), (1, 4), &dev).unwrap(),
            )
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let r = ref_rms(&x, 1e-6);
        let silu = |v: f32| v / (1.0 + (-v).exp());
        for i in 0..4 {
            let want = r[i] * silu(gate[i]);
            assert!((got[i] - want).abs() < 1e-5, "i{i}: {} vs {want}", got[i]);
        }
    }
}
