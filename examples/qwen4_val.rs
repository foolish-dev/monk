// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Numerical validation harness for the Qwen4-Exp port: load a tiny checkpoint
//! (weights + config produced by the transformers reference), run the forward,
//! and dump the tiled embedding, per-layer wide residuals, and final mixer
//! output so a reference diff can confirm the blind port is numerically correct.
//!
//! Not shipped in the abliteration pipeline — a dev-only harness.
//!   cargo run --example qwen4_val -- <model_dir>

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use monk::model::qwen4::Qwen4TextConfig;
use monk::model::qwen4_decoder::Qwen4Model;
use std::collections::HashMap;

fn main() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("usage: qwen4_val <dir>"));
    let cfg: Qwen4TextConfig =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let ids2d: Vec<Vec<u32>> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("input_ids.json"))?)?;
    let dev = Device::Cpu;
    let (b, t) = (ids2d.len(), ids2d[0].len());
    let flat: Vec<u32> = ids2d.into_iter().flatten().collect();
    let input = Tensor::from_vec(flat, (b, t), &dev)?;

    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &dev)?
    };
    let model = Qwen4Model::new(&cfg, vb)?;
    let (tiled, residuals, final_h) = model.forward_debug(&input)?;

    let mut out: HashMap<String, Tensor> = HashMap::new();
    out.insert("emb".into(), tiled);
    for (i, r) in residuals.iter().enumerate() {
        out.insert(format!("res_{i}"), r.clone());
    }
    out.insert("final".into(), final_h);
    candle_core::safetensors::save(&out, dir.join("monk_out.safetensors"))?;
    println!("wrote monk_out.safetensors ({} tensors)", out.len());
    Ok(())
}
