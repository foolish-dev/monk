// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Weight orthogonalization ("abliteration"): remove the refusal direction from
//! every weight matrix that writes into the residual stream, then export.

use crate::config::Config;
use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use std::collections::HashMap;
use std::path::Path;

/// Remove the component along unit direction `r` (length = hidden) from `w`,
/// along `axis` (0 = rows are the hidden dim, 1 = columns are). Math in f32,
/// result cast back to `w`'s original dtype.
pub(crate) fn ablate_axis(w: &Tensor, r: &Tensor, axis: usize) -> Result<Tensor> {
    let orig = w.dtype();
    let w32 = w.to_dtype(candle_core::DType::F32)?;
    let hidden = r.dim(0)?;
    let out = match axis {
        0 => {
            // w: (hidden, in). proj = r (rᵀ w)
            let rt_w = r.reshape((1, hidden))?.matmul(&w32)?; // (1, in)
            let proj = r.reshape((hidden, 1))?.matmul(&rt_w)?; // (hidden, in)
            (w32 - proj)?
        }
        1 => {
            // w: (rows, hidden). proj = (w r) rᵀ
            let w_r = w32.matmul(&r.reshape((hidden, 1))?)?; // (rows, 1)
            let proj = w_r.matmul(&r.reshape((1, hidden))?)?; // (rows, hidden)
            (w32 - proj)?
        }
        _ => unreachable!(),
    };
    Ok(out.to_dtype(orig)?)
}

pub struct Report {
    pub modified: Vec<String>,
    pub output: std::path::PathBuf,
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    weights: &[std::path::PathBuf],
    direction: &[f32],
    cfg: &Config,
    skip_embed: bool,
    out_dir: &Path,
    config_path: &Path,
    tokenizer_path: &Path,
    aux: &[std::path::PathBuf],
) -> Result<Report> {
    let device = Device::Cpu;
    let hidden = cfg.hidden_size;
    anyhow::ensure!(
        direction.len() == hidden,
        "direction length {} != hidden_size {hidden}",
        direction.len()
    );
    let r = Tensor::from_vec(direction.to_vec(), (hidden,), &device)?;

    // Load every tensor from every shard into one map (keeps original dtypes).
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for path in weights {
        let shard = candle_core::safetensors::load(path, &device)
            .with_context(|| format!("loading {}", path.display()))?;
        tensors.extend(shard);
    }

    // Collect the target keys + the axis along which hidden lives.
    let mut targets: Vec<(String, usize)> = Vec::new();
    if !skip_embed {
        targets.push(("model.embed_tokens.weight".to_string(), 1));
    }
    for i in 0..cfg.num_hidden_layers {
        targets.push((format!("model.layers.{i}.self_attn.o_proj.weight"), 0));
        targets.push((format!("model.layers.{i}.mlp.down_proj.weight"), 0));
    }

    let mut modified = Vec::new();
    for (key, axis) in targets {
        if let Some(w) = tensors.get(&key) {
            let new = ablate_axis(w, &r, axis).with_context(|| format!("ablating {key}"))?;
            tensors.insert(key.clone(), new);
            modified.push(key);
        }
    }
    anyhow::ensure!(
        !modified.is_empty(),
        "no target weights were found to ablate"
    );

    std::fs::create_dir_all(out_dir)?;
    candle_core::safetensors::save(&tensors, out_dir.join("model.safetensors"))
        .context("writing model.safetensors")?;

    // Copy config, tokenizer, and auxiliary files verbatim.
    std::fs::copy(config_path, out_dir.join("config.json"))?;
    std::fs::copy(tokenizer_path, out_dir.join("tokenizer.json"))?;
    for a in aux {
        if let Some(name) = a.file_name() {
            let _ = std::fs::copy(a, out_dir.join(name));
        }
    }

    Ok(Report {
        modified,
        output: out_dir.join("model.safetensors"),
    })
}
