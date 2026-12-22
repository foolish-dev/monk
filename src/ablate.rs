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
/// `directions` holds either one direction for the whole model, or one per
/// decoder layer (the embedding then uses layer 0's, as the Qwen4 path does).
pub fn run(
    weights: &[std::path::PathBuf],
    directions: &[Vec<f32>],
    strength: f32,
    cfg: &Config,
    skip_embed: bool,
    out_dir: &Path,
    config_path: &Path,
    tokenizer_path: &Path,
    aux: &[std::path::PathBuf],
) -> Result<Report> {
    let device = Device::Cpu;
    let hidden = cfg.hidden_size;
    let n_layers = cfg.num_hidden_layers;
    anyhow::ensure!(
        directions.len() == 1 || directions.len() == n_layers,
        "expected 1 or {n_layers} directions, got {}",
        directions.len()
    );
    for d in directions {
        anyhow::ensure!(
            d.len() == hidden,
            "direction length {} != hidden_size {hidden}",
            d.len()
        );
    }
    let rs = directions
        .iter()
        .map(|d| Tensor::from_vec(d.clone(), (hidden,), &device))
        .collect::<candle_core::Result<Vec<_>>>()?;
    let dir_for = |layer: usize| if rs.len() == 1 { &rs[0] } else { &rs[layer] };

    // Which tensors to ablate, and the axis along which hidden lives.
    let target = |name: &str| -> Option<(usize, usize)> {
        if !skip_embed && name == "model.embed_tokens.weight" {
            return Some((1, 0));
        }
        let rest = name.strip_prefix("model.layers.")?;
        let (idx, rest) = rest.split_once('.')?;
        let layer: usize = idx.parse().ok()?;
        if layer >= n_layers {
            return None;
        }
        match rest {
            "self_attn.o_proj.weight" | "mlp.down_proj.weight" => Some((0, layer)),
            _ => None,
        }
    };

    std::fs::create_dir_all(out_dir)?;
    let mut modified = Vec::new();
    let mut output;

    if weights.len() > 1 {
        // Already sharded: ablate and write one shard at a time, so peak memory
        // is one shard rather than the whole model. Shard names are preserved,
        // which keeps the sibling index.json's weight_map valid.
        for path in weights {
            let mut shard = candle_core::safetensors::load(path, &device)
                .with_context(|| format!("loading {}", path.display()))?;
            for (name, tensor) in shard.iter_mut() {
                if let Some((axis, layer)) = target(name) {
                    *tensor = ablate_axis(tensor, dir_for(layer), axis, strength)
                        .with_context(|| format!("ablating {name}"))?;
                    modified.push(name.clone());
                }
            }
            let fname = path
                .file_name()
                .with_context(|| format!("weight path {} has no file name", path.display()))?;
            candle_core::safetensors::save(&shard, out_dir.join(fname))
                .with_context(|| format!("writing {}", fname.to_string_lossy()))?;
        }
        output = out_dir.join("model.safetensors");
        if let Some(idx) = weights
            .first()
            .and_then(|p| p.parent())
            .map(|d| d.join("model.safetensors.index.json"))
            .filter(|p| p.exists())
        {
            std::fs::copy(&idx, out_dir.join("model.safetensors.index.json"))?;
            output = out_dir.join("model.safetensors.index.json");
        }
    } else {
        // Single file: load it, ablate, and re-shard on the way out.
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for path in weights {
            let shard = candle_core::safetensors::load(path, &device)
                .with_context(|| format!("loading {}", path.display()))?;
            tensors.extend(shard);
        }
        let keys: Vec<String> = tensors.keys().cloned().collect();
        for key in keys {
            if let Some((axis, layer)) = target(&key) {
                let w = &tensors[&key];
                let new = ablate_axis(w, dir_for(layer), axis, strength)
                    .with_context(|| format!("ablating {key}"))?;
                tensors.insert(key.clone(), new);
                modified.push(key);
            }
        }
        output = save_model(&tensors, out_dir, MAX_SHARD_BYTES)?;
    }

    anyhow::ensure!(
        !modified.is_empty(),
        "no target weights were found to ablate"
    );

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

    fn proj(w: &Tensor, r: &[f32]) -> Vec<f32> {
        let r = Tensor::from_vec(r.to_vec(), (1, r.len()), &Device::Cpu).unwrap();
        r.matmul(w)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    /// A dense model gets per-layer directions and a strength, like Qwen4 does:
    /// each layer's writers must be ablated with *that* layer's direction, and
    /// `r^T W' == (1 - s) r^T W`. Sharded input must stream out under the same
    /// shard names, so the sibling index stays valid.
    #[test]
    fn dense_per_layer_directions_and_strength() {
        let dev = Device::Cpu;
        let d = scratch("dense-per-layer");
        let src = d.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let w = |seed: f32| {
            let v: Vec<f32> = (0..9).map(|i| ((i as f32 + seed) * 0.37).sin()).collect();
            Tensor::from_vec(v, (3, 3), &dev).unwrap()
        };
        let names = [
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
        ];
        let mut a = HashMap::new();
        let mut b = HashMap::new();
        for (i, n) in names.iter().enumerate() {
            let t = w(i as f32 + 1.0);
            if i < 2 {
                a.insert(n.to_string(), t)
            } else {
                b.insert(n.to_string(), t)
            };
        }
        // Must be left alone.
        a.insert("model.layers.0.self_attn.q_proj.weight".into(), w(9.0));
        let shards = vec![
            src.join("model-00001-of-00002.safetensors"),
            src.join("model-00002-of-00002.safetensors"),
        ];
        candle_core::safetensors::save(&a, &shards[0]).unwrap();
        candle_core::safetensors::save(&b, &shards[1]).unwrap();
        for f in ["config.json", "tokenizer.json"] {
            std::fs::write(src.join(f), "{}").unwrap();
        }
        let cfg: Config = serde_json::from_str(
            r#"{"vocab_size":4,"hidden_size":3,"intermediate_size":4,
                "num_hidden_layers":2,"num_attention_heads":1}"#,
        )
        .unwrap();
        let dirs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 0.6, 0.8]];

        for strength in [1.0f32, 2.0] {
            let out = d.join(format!("out{strength}"));
            let rep = run(
                &shards,
                &dirs,
                strength,
                &cfg,
                true,
                &out,
                &src.join("config.json"),
                &src.join("tokenizer.json"),
                &[],
            )
            .unwrap();
            assert_eq!(rep.modified.len(), 4, "q_proj must not be ablated");
            for (i, n) in names.iter().enumerate() {
                let shard = if i < 2 { &shards[0] } else { &shards[1] };
                let fname = shard.file_name().unwrap();
                assert!(out.join(fname).exists(), "shard name must be preserved");
                let before = proj(if i < 2 { &a[*n] } else { &b[*n] }, &dirs[i / 2]);
                let after = proj(
                    &candle_core::safetensors::load(out.join(fname), &dev).unwrap()[*n],
                    &dirs[i / 2],
                );
                for (x, y) in before.iter().zip(&after) {
                    assert!(
                        (y - (1.0 - strength) * x).abs() < 1e-5,
                        "{n} s={strength}: {y} vs {x}"
                    );
                }
            }
            let q = candle_core::safetensors::load(out.join(shards[0].file_name().unwrap()), &dev)
                .unwrap();
            let q = q["model.layers.0.self_attn.q_proj.weight"]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let orig = a["model.layers.0.self_attn.q_proj.weight"]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert_eq!(q, orig);
        }
        std::fs::remove_dir_all(&d).ok();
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
