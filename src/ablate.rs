// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Weight orthogonalization ("abliteration"): remove the refusal direction from
//! every weight matrix that writes into the residual stream, then export.

use crate::config::Config;
use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Default shard size for exported weights (HF's `max_shard_size` default: 5 GB).
pub(crate) const MAX_SHARD_BYTES: usize = 5_000_000_000;

fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count() * t.dtype().size_in_bytes()
}

/// Save `tensors` to `out_dir` in the Hugging Face safetensors layout. Under
/// `max_shard_bytes` total it writes a single `model.safetensors`; otherwise it
/// greedily packs tensors (in deterministic name order) into
/// `model-0000i-of-0000N.safetensors` shards with a `model.safetensors.index.json`
/// map, exactly as `transformers` expects. Returns the primary path written (the
/// single file, or the index).
pub(crate) fn save_model(
    tensors: &HashMap<String, Tensor>,
    out_dir: &Path,
    max_shard_bytes: usize,
) -> Result<PathBuf> {
    std::fs::create_dir_all(out_dir)?;
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    let total_size: usize = names.iter().map(|n| tensor_bytes(&tensors[*n])).sum();

    if total_size <= max_shard_bytes {
        let path = out_dir.join("model.safetensors");
        candle_core::safetensors::save(tensors, &path).context("writing model.safetensors")?;
        return Ok(path);
    }

    // Greedy bin-pack into shards (a single oversized tensor gets its own shard).
    let mut shards: Vec<Vec<&String>> = vec![Vec::new()];
    let mut cur = 0usize;
    for n in &names {
        let b = tensor_bytes(&tensors[*n]);
        if cur > 0 && cur + b > max_shard_bytes {
            shards.push(Vec::new());
            cur = 0;
        }
        shards.last_mut().unwrap().push(n);
        cur += b;
    }

    let n_shards = shards.len();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    for (i, shard) in shards.iter().enumerate() {
        let fname = format!("model-{:05}-of-{:05}.safetensors", i + 1, n_shards);
        let map: HashMap<String, Tensor> = shard
            .iter()
            .map(|&k| (k.clone(), tensors[k].clone()))
            .collect();
        candle_core::safetensors::save(&map, out_dir.join(&fname))
            .with_context(|| format!("writing {fname}"))?;
        for &k in shard {
            weight_map.insert(k.clone(), fname.clone());
        }
    }
    let index = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": weight_map,
    });
    let index_path = out_dir.join("model.safetensors.index.json");
    std::fs::write(&index_path, serde_json::to_string_pretty(&index)?)
        .context("writing model.safetensors.index.json")?;
    Ok(index_path)
}

/// Remove the component along unit direction `r` (length = hidden) from `w`,
/// along `axis` (0 = rows are the hidden dim, 1 = columns are), scaled by
/// `strength` (1.0 = full projection; >1 over-removes). Math in f32, result
/// cast back to `w`'s original dtype.
pub(crate) fn ablate_axis(w: &Tensor, r: &Tensor, axis: usize, strength: f32) -> Result<Tensor> {
    let orig = w.dtype();
    let w32 = w.to_dtype(candle_core::DType::F32)?;
    let hidden = r.dim(0)?;
    let out = match axis {
        0 => {
            // w: (hidden, in). proj = r (rᵀ w)
            let rt_w = r.reshape((1, hidden))?.matmul(&w32)?; // (1, in)
            let proj = r.reshape((hidden, 1))?.matmul(&rt_w)?; // (hidden, in)
            (w32 - (proj * strength as f64)?)?
        }
        1 => {
            // w: (rows, hidden). proj = (w r) rᵀ
            let w_r = w32.matmul(&r.reshape((hidden, 1))?)?; // (rows, 1)
            let proj = w_r.matmul(&r.reshape((1, hidden))?)?; // (rows, hidden)
            (w32 - (proj * strength as f64)?)?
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
            let new = ablate_axis(w, &r, axis, 1.0).with_context(|| format!("ablating {key}"))?;
            tensors.insert(key.clone(), new);
            modified.push(key);
        }
    }
    anyhow::ensure!(
        !modified.is_empty(),
        "no target weights were found to ablate"
    );

    let output = save_model(&tensors, out_dir, MAX_SHARD_BYTES)?;

    // Copy config, tokenizer, and auxiliary files verbatim.
    std::fs::copy(config_path, out_dir.join("config.json"))?;
    std::fs::copy(tokenizer_path, out_dir.join("tokenizer.json"))?;
    for a in aux {
        if let Some(name) = a.file_name() {
            let _ = std::fs::copy(a, out_dir.join(name));
        }
    }

    Ok(Report { modified, output })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = std::env::temp_dir().join(format!("monk-test-{tag}-{n}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn tensors() -> HashMap<String, Tensor> {
        let dev = Device::Cpu;
        let mut m = HashMap::new();
        for name in ["a", "b", "c"] {
            m.insert(
                name.to_string(),
                Tensor::zeros(100, candle_core::DType::F32, &dev).unwrap(),
            );
        }
        m // 3 tensors * 100 f32 * 4 bytes = 400 bytes each, 1200 total
    }

    #[test]
    fn single_file_when_under_threshold() {
        let d = scratch("single");
        let out = save_model(&tensors(), &d, 1_000_000).unwrap();
        assert_eq!(out, d.join("model.safetensors"));
        assert!(d.join("model.safetensors").exists());
        assert!(!d.join("model.safetensors.index.json").exists());
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn shards_and_writes_index_when_over_threshold() {
        let d = scratch("sharded");
        // 500-byte cap forces one 400-byte tensor per shard -> 3 shards.
        let out = save_model(&tensors(), &d, 500).unwrap();
        assert_eq!(out, d.join("model.safetensors.index.json"));
        assert!(!d.join("model.safetensors").exists());

        let idx: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(idx["metadata"]["total_size"], 1200);
        let wm = idx["weight_map"].as_object().unwrap();
        assert_eq!(wm.len(), 3);
        for name in ["a", "b", "c"] {
            let shard = wm[name].as_str().unwrap();
            assert!(d.join(shard).exists(), "missing shard {shard}");
            assert!(shard.ends_with("-of-00003.safetensors"));
        }
        std::fs::remove_dir_all(&d).ok();
    }
}
