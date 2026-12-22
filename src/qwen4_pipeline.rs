// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! End-to-end abliteration pipeline for Qwen4-Exp (`qwen4_moe`) models.
//!
//! Separate from the dense pipeline in `lib.rs` because Qwen4 uses its own
//! nested config, a hybrid DeltaNet/MoE/hyper-connection model, a hidden-space
//! (not wide-stream) residual readout, and a different set of residual-writing
//! weights to orthogonalize.
//!
//! Residual readout: the hyper-connections keep `hc_count` hidden-size residual
//! streams. Every writer adds the same block output to each stream (scaled per
//! stream), so the direction is estimated from the streams summed after each
//! layer — see [`Qwen4Model::last_token_readouts`]. Directions can also be
//! imported (`--directions`), applied per layer (`--per-layer`) and scaled
//! (`--strength`).
//!
//! Ablation targets (every weight whose 2048-dim output is injected into the
//! residual stream): `embed_tokens`, each full-attention `self_attn.o_proj`,
//! each linear-attention `linear_attn.out_proj`, every expert's fused
//! `mlp.experts.down_proj` (3-D), and each `mlp.shared_expert.down_proj`. The
//! PLE value path is a minor approximate writer and is left untouched.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use std::path::Path;
use tokenizers::Tokenizer;

use crate::ablate::{ablate_axis, Report};
use crate::direction::{choose_layer_and_dir, per_layer_dirs};
use crate::hub::ModelFiles;
use crate::model::qwen4::{LayerKind, Qwen4Config, Qwen4TextConfig};
use crate::model::qwen4_decoder::Qwen4Model;
use crate::report::{log, Event};
use crate::{prompts, read_prompts, AbliterateParams};

/// True if `config.json` describes a Qwen4-Exp (`qwen4_moe`) model.
pub fn is_qwen4(config_path: &Path) -> Result<bool> {
    let txt = std::fs::read_to_string(config_path)
        .with_context(|| format!("reading {}", config_path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&txt)?;
    let mt = v
        .get("model_type")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_lowercase();
    let arch = v
        .get("architectures")
        .and_then(|a| a.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str())
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        })
        .unwrap_or_default();
    Ok(mt.contains("qwen4") || arch.contains("qwen4"))
}

/// Parse the Qwen4 text config, whether `config.json` is the multimodal wrapper
/// (`{..., "text_config": {...}}`) or the bare text config.
fn parse_cfg(config_path: &Path) -> Result<Qwen4TextConfig> {
    let txt = std::fs::read_to_string(config_path)?;
    let v: serde_json::Value = serde_json::from_str(&txt)?;
    if v.get("text_config").is_some() {
        let c: Qwen4Config = serde_json::from_str(&txt)?;
        Ok(c.text_config)
    } else {
        Ok(serde_json::from_str(&txt)?)
    }
}

/// Wrap a prompt in Qwen4's chat frame with thinking off — the exact text the
/// released `chat_template.jinja` renders for `enable_thinking=false`, so the
/// last token is the one the model answers from (`<think></think>`).
fn tokenize(tok: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    let text = format!(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
         <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
    tok.encode(text, false)
        .map(|e| e.get_ids().to_vec())
        .map_err(|e| anyhow::anyhow!("tokenizing: {e}"))
}

/// Mean per-layer last-token readout over a prompt set: `[n_layers][hidden]`.
fn mean_readouts(
    model: &Qwen4Model,
    tok: &Tokenizer,
    prompts: &[String],
    report: &dyn Fn(Event),
    done: &mut usize,
    total: usize,
) -> Result<Vec<Vec<f32>>> {
    let dev = Device::Cpu;
    let mut sums: Vec<Vec<f32>> = Vec::new();
    let mut count = 0usize;
    for p in prompts {
        let ids = tokenize(tok, p)?;
        *done += 1;
        report(Event::Progress { done: *done, total });
        if ids.is_empty() {
            continue;
        }
        let input = Tensor::from_vec(ids.clone(), (1, ids.len()), &dev)?;
        let reads = model.last_token_readouts(&input)?;
        if sums.is_empty() {
            sums = vec![Vec::new(); reads.len()];
        }
        for (l, t) in reads.iter().enumerate() {
            let v = t.to_vec1::<f32>()?;
            if sums[l].is_empty() {
                sums[l] = vec![0f32; v.len()];
            }
            for (acc, x) in sums[l].iter_mut().zip(v) {
                *acc += x;
            }
        }
        count += 1;
    }
    if count == 0 {
        anyhow::bail!("no usable prompts");
    }
    for layer in sums.iter_mut() {
        for x in layer.iter_mut() {
            *x /= count as f32;
        }
    }
    Ok(sums)
}

/// The Qwen4 abliteration pipeline: estimate the refusal direction from
/// hidden-space readouts, orthogonalize every residual-writer, and export.
pub fn abliterate_qwen4(
    files: ModelFiles,
    p: &AbliterateParams,
    report: &dyn Fn(Event),
) -> Result<Report> {
    let cfg = parse_cfg(&files.config)?;
    log(
        report,
        format!(
            "Qwen4-Exp: {} layers, hidden {}, {} experts, {} weight file(s)",
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.num_experts,
            files.weights.len()
        ),
    );
    let n_layers = cfg.num_hidden_layers;
    let dirs: Vec<Vec<f32>> = if let Some(path) = &p.directions {
        let d = crate::npy::read_f32_2d(path)?;
        anyhow::ensure!(
            d.len() == n_layers && d.iter().all(|r| r.len() == cfg.hidden_size),
            "--directions must be [{n_layers}, {}], got [{}, {}]",
            cfg.hidden_size,
            d.len(),
            d.first().map_or(0, |r| r.len())
        );
        log(
            report,
            format!(
                "using {n_layers} per-layer directions from {}",
                path.display()
            ),
        );
        let d = d
            .into_iter()
            .map(|r| {
                let n = crate::direction::norm(&r);
                anyhow::ensure!(n > 0.0, "zero direction in --directions");
                Ok(r.iter().map(|x| x / n).collect())
            })
            .collect::<Result<Vec<Vec<f32>>>>()?;
        if p.per_layer {
            d
        } else {
            let l = p.layer.unwrap_or(n_layers / 2);
            anyhow::ensure!(l < n_layers, "--layer {l} out of range");
            log(report, format!("refusal direction taken from layer {l}"));
            vec![d[l].clone()]
        }
    } else {
        let (mean_h, mean_b) = estimate_means(&files, p, &cfg, report)?;
        if p.per_layer {
            log(
                report,
                "using each layer's own refusal direction".to_string(),
            );
            per_layer_dirs(&mean_h, &mean_b, p.orthogonalize)?
        } else {
            let (layer, dir) = choose_layer_and_dir(&mean_h, &mean_b, p.layer, p.orthogonalize)?;
            log(
                report,
                format!("refusal direction taken from layer {layer}"),
            );
            vec![dir]
        }
    };

    log(
        report,
        format!(
            "ablating (strength {}) and exporting to {}",
            p.strength,
            p.output.display()
        ),
    );
    run_ablate(
        &files.weights,
        &dirs,
        p.strength,
        &cfg,
        p.skip_embed,
        &p.output,
        &files.config,
        &files.tokenizer,
        &files.aux,
    )
}

/// Per-layer mean readouts, `[n_layers][hidden]`.
type LayerMeans = Vec<Vec<f32>>;

/// Run the forward pass over both prompt sets: per-layer mean readouts
/// (`harmful`, `harmless`).
fn estimate_means(
    files: &ModelFiles,
    p: &AbliterateParams,
    cfg: &Qwen4TextConfig,
    report: &dyn Fn(Event),
) -> Result<(LayerMeans, LayerMeans)> {
    let tok = Tokenizer::from_file(&files.tokenizer)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;
    let dev = Device::Cpu;
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&files.weights, p.dtype, &dev)
            .context("mmapping weights")?
    };
    let model = Qwen4Model::new(cfg, vb)?;

    let harmful = read_prompts(&p.harmful, prompts::HARMFUL, p.max_prompts)?;
    let harmless = read_prompts(&p.harmless, prompts::HARMLESS, p.max_prompts)?;
    let total = harmful.len() + harmless.len();
    let mut done = 0usize;
    log(
        report,
        format!(
            "estimating refusal direction from {} harmful / {} harmless prompts",
            harmful.len(),
            harmless.len()
        ),
    );
    let mean_h = mean_readouts(&model, &tok, &harmful, report, &mut done, total)?;
    let mean_b = mean_readouts(&model, &tok, &harmless, report, &mut done, total)?;
    Ok((mean_h, mean_b))
}

/// Orthogonalize the refusal direction out of a fused 3-D experts `down_proj`
/// `(E, hidden, interm)` — per expert, remove the component along `r` from the
/// `hidden` (output) axis. Math in f32, cast back to the original dtype.
fn ablate_experts_down(w: &Tensor, r: &Tensor, strength: f32) -> Result<Tensor> {
    let orig = w.dtype();
    let w32 = w.to_dtype(DType::F32)?;
    let (e, hidden, interm) = w32.dims3()?;
    let r_col = r.reshape((1, hidden, 1))?; // (1, hidden, 1)
                                            // rw[e,i] = sum_h r[h] * w[e,h,i]
    let rw = w32.broadcast_mul(&r_col)?.sum(1)?; // (E, interm)
                                                 // proj[e,h,i] = r[h] * rw[e,i]
    let proj = r_col.broadcast_mul(&rw.reshape((e, 1, interm))?)?; // (E, hidden, interm)
    Ok((w32 - (proj * strength as f64)?)?.to_dtype(orig)?)
}

/// How a residual-writer's hidden axis is oriented.
#[derive(Clone, Copy)]
enum AblKind {
    Axis0,
    Axis1,
    Experts,
}

/// Classify a tensor as a residual-writer to orthogonalize, with the decoder
/// layer it belongs to (the embedding counts as layer 0). Prefix-agnostic:
/// matches under both `model.` (reference) and `model.language_model.` (released
/// multimodal) layouts; everything else (incl. `model.visual.`/`mtp.`) is None.
fn classify(name: &str, cfg: &Qwen4TextConfig, skip_embed: bool) -> Option<(AblKind, usize)> {
    let s = name
        .strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))?;
    if s == "embed_tokens.weight" {
        return if skip_embed {
            None
        } else {
            Some((AblKind::Axis1, 0))
        };
    }
    let (idx, tail) = s.strip_prefix("layers.")?.split_once('.')?;
    let i: usize = idx.parse().ok()?;
    if i >= cfg.num_hidden_layers {
        return None;
    }
    let kind = match tail {
        "self_attn.o_proj.weight" => match cfg.layer_kind(i) {
            LayerKind::Indexed => AblKind::Axis0,
            _ => return None,
        },
        "linear_attn.out_proj.weight" => match cfg.layer_kind(i) {
            LayerKind::Linear => AblKind::Axis0,
            _ => return None,
        },
        "mlp.shared_expert.down_proj.weight" => AblKind::Axis0,
        "mlp.experts.down_proj" => AblKind::Experts,
        _ => return None,
    };
    Some((kind, i))
}

/// Orthogonalize the Qwen4 residual-writers and save, streaming one source shard
/// at a time (load → ablate matching tensors → write → drop). Peak memory is one
/// shard, not the whole model — the 57B checkpoint is ~114 GB and cannot be held
/// in RAM at once. Output keeps each source file's name and tensor set, so a
/// sibling `model.safetensors.index.json` stays valid and is copied verbatim.
#[allow(clippy::too_many_arguments)]
fn run_ablate(
    weights: &[std::path::PathBuf],
    directions: &[Vec<f32>],
    strength: f32,
    cfg: &Qwen4TextConfig,
    skip_embed: bool,
    out_dir: &Path,
    config_path: &Path,
    tokenizer_path: &Path,
    aux: &[std::path::PathBuf],
) -> Result<Report> {
    let dev = Device::Cpu;
    let hidden = cfg.hidden_size;
    anyhow::ensure!(
        directions.len() == 1 || directions.len() == cfg.num_hidden_layers,
        "need 1 global or {} per-layer directions, got {}",
        cfg.num_hidden_layers,
        directions.len()
    );
    // One global direction is reused for every layer.
    let rs = directions
        .iter()
        .map(|d| {
            anyhow::ensure!(
                d.len() == hidden,
                "direction length {} != hidden_size {hidden}",
                d.len()
            );
            Ok(Tensor::from_vec(d.clone(), (hidden,), &dev)?)
        })
        .collect::<Result<Vec<Tensor>>>()?;
    let dir_for = |layer: usize| &rs[if rs.len() == 1 { 0 } else { layer }];

    std::fs::create_dir_all(out_dir)?;
    let mut modified = Vec::new();

    for path in weights {
        let mut shard = candle_core::safetensors::load(path, &dev)
            .with_context(|| format!("loading {}", path.display()))?;
        for (name, tensor) in shard.iter_mut() {
            if let Some((kind, layer)) = classify(name, cfg, skip_embed) {
                let r = dir_for(layer);
                *tensor = match kind {
                    AblKind::Axis0 => ablate_axis(tensor, r, 0, strength),
                    AblKind::Axis1 => ablate_axis(tensor, r, 1, strength),
                    AblKind::Experts => ablate_experts_down(tensor, r, strength),
                }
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

    anyhow::ensure!(
        !modified.is_empty(),
        "no target weights were found to ablate"
    );

    // A sharded checkpoint carries a sibling index; its weight_map is unchanged
    // (same file names, same tensor names), so copy it verbatim.
    let mut output = out_dir.join("model.safetensors");
    if let Some(idx) = weights
        .first()
        .and_then(|p| p.parent())
        .map(|d| d.join("model.safetensors.index.json"))
        .filter(|p| p.exists())
    {
        std::fs::copy(&idx, out_dir.join("model.safetensors.index.json"))?;
        output = out_dir.join("model.safetensors.index.json");
    }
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
    use std::collections::HashMap;

    fn cfg() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{
              "vocab_size": 4, "hidden_size": 3, "num_hidden_layers": 2,
              "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 3,
              "num_experts": 2, "num_experts_per_tok": 1,
              "moe_intermediate_size": 2, "shared_expert_intermediate_size": 2,
              "full_attention_interval": 2,
              "layer_types": ["linear_attention", "indexed_attention"],
              "linear_conv_kernel_dim": 4, "linear_key_head_dim": 3,
              "linear_value_head_dim": 3, "linear_num_key_heads": 1,
              "linear_num_value_heads": 1,
              "indexer_budget": 8, "indexer_head_dim": 3, "indexer_n_heads": 1,
              "hc_count": 2, "hc_lowrank": 2, "ple_layer_ids": [],
              "ngram_size": 3, "heads_per_ngram": 1
            }"#,
        )
        .unwrap()
    }

    /// `r^T W` along the hidden axis of a writer (axis 0 rows, or per expert).
    fn proj(w: &Tensor, r: &[f32]) -> Vec<f32> {
        let r = Tensor::from_vec(r.to_vec(), (3,), &Device::Cpu).unwrap();
        match w.rank() {
            2 => r
                .reshape((1, 3))
                .unwrap()
                .matmul(w)
                .unwrap()
                .flatten_all()
                .unwrap(),
            _ => w
                .broadcast_mul(&r.reshape((1, 3, 1)).unwrap())
                .unwrap()
                .sum(1)
                .unwrap()
                .flatten_all()
                .unwrap(),
        }
        .to_vec1()
        .unwrap()
    }

    #[test]
    fn per_layer_directions_and_strength() {
        let dev = Device::Cpu;
        let dir = std::env::temp_dir().join(format!("monk-q4-test-{}", std::process::id()));
        let src = dir.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let w = |shape: &[usize], seed: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect();
            Tensor::from_vec(v, shape, &dev).unwrap()
        };
        let p = "model.language_model.";
        let mut t = HashMap::new();
        t.insert(
            format!("{p}layers.0.linear_attn.out_proj.weight"),
            w(&[3, 3], 1.0),
        );
        t.insert(
            format!("{p}layers.1.self_attn.o_proj.weight"),
            w(&[3, 3], 2.0),
        );
        t.insert(
            format!("{p}layers.1.mlp.experts.down_proj"),
            w(&[2, 3, 2], 3.0),
        );
        t.insert(
            format!("{p}layers.1.mlp.shared_expert.down_proj.weight"),
            w(&[3, 2], 4.0),
        );
        t.insert(
            format!("{p}layers.1.self_attn.q_proj.weight"),
            w(&[3, 3], 5.0),
        );
        let shard = src.join("model.safetensors");
        candle_core::safetensors::save(&t, &shard).unwrap();
        for f in ["config.json", "tokenizer.json"] {
            std::fs::write(src.join(f), "{}").unwrap();
        }
        let dirs = vec![vec![1.0, 0.0, 0.0], vec![0.0, 0.6, 0.8]];
        let cfg = cfg();
        for strength in [1.0f32, 2.0] {
            let out = dir.join(format!("out{strength}"));
            let rep = run_ablate(
                std::slice::from_ref(&shard),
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
            assert_eq!(rep.modified.len(), 4, "q_proj must not be touched");
            let o = candle_core::safetensors::load(out.join("model.safetensors"), &dev).unwrap();
            for (name, layer) in [
                ("layers.0.linear_attn.out_proj.weight", 0),
                ("layers.1.self_attn.o_proj.weight", 1),
                ("layers.1.mlp.experts.down_proj", 1),
                ("layers.1.mlp.shared_expert.down_proj.weight", 1),
            ] {
                let before = proj(&t[&format!("{p}{name}")], &dirs[layer]);
                let after = proj(&o[&format!("{p}{name}")], &dirs[layer]);
                for (b, a) in before.iter().zip(&after) {
                    // W' = W - s r r^T W  =>  r^T W' = (1 - s) r^T W
                    assert!(
                        (a - (1.0 - strength) * b).abs() < 1e-5,
                        "{name} s={strength}: {a} vs {b}"
                    );
                }
            }
            assert_eq!(
                o[&format!("{p}layers.1.self_attn.q_proj.weight")]
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
                t[&format!("{p}layers.1.self_attn.q_proj.weight")]
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
