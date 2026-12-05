// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! End-to-end abliteration pipeline for Qwen4-Exp (`qwen4_moe`) models.
//!
//! Separate from the dense pipeline in `lib.rs` because Qwen4 uses its own
//! nested config, a hybrid DeltaNet/MoE/hyper-connection model, a hidden-space
//! (not wide-stream) residual readout, and a different set of residual-writing
//! weights to orthogonalize.
//!
//! Residual readout: the hyper-connections keep a widened `hc_count*hidden`
//! stream, which is not a single residual. The direction is estimated from each
//! layer's attention-block *mixed input* (the hidden-size vector the block
//! reads) — see [`Qwen4Model::last_token_readouts`].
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
use crate::direction::choose_layer_and_dir;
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

/// Wrap a prompt in the Qwen ChatML frame (same as Qwen2/Qwen3).
fn tokenize(tok: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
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
    let tok = Tokenizer::from_file(&files.tokenizer)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;
    let dev = Device::Cpu;
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&files.weights, p.dtype, &dev)
            .context("mmapping weights")?
    };
    let model = Qwen4Model::new(&cfg, vb)?;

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
    let (layer, dir) = choose_layer_and_dir(&mean_h, &mean_b, p.layer, p.orthogonalize)?;
    log(
        report,
        format!("refusal direction taken from layer {layer}"),
    );

    // Free the forward model before reloading the weights for export.
    drop(model);

    log(
        report,
        format!("ablating and exporting to {}", p.output.display()),
    );
    run_ablate(
        &files.weights,
        &dir,
        &cfg,
        p.skip_embed,
        &p.output,
        &files.config,
        &files.tokenizer,
        &files.aux,
    )
}

/// Orthogonalize the refusal direction out of a fused 3-D experts `down_proj`
/// `(E, hidden, interm)` — per expert, remove the component along `r` from the
/// `hidden` (output) axis. Math in f32, cast back to the original dtype.
fn ablate_experts_down(w: &Tensor, r: &Tensor) -> Result<Tensor> {
    let orig = w.dtype();
    let w32 = w.to_dtype(DType::F32)?;
    let (e, hidden, interm) = w32.dims3()?;
    let r_col = r.reshape((1, hidden, 1))?; // (1, hidden, 1)
                                            // rw[e,i] = sum_h r[h] * w[e,h,i]
    let rw = w32.broadcast_mul(&r_col)?.sum(1)?; // (E, interm)
                                                 // proj[e,h,i] = r[h] * rw[e,i]
    let proj = r_col.broadcast_mul(&rw.reshape((e, 1, interm))?)?; // (E, hidden, interm)
    Ok((w32 - proj)?.to_dtype(orig)?)
}

/// How a residual-writer's hidden axis is oriented.
#[derive(Clone, Copy)]
enum AblKind {
    Axis0,
    Axis1,
    Experts,
}

/// Classify a tensor as a residual-writer to orthogonalize. Prefix-agnostic:
/// matches under both `model.` (reference) and `model.language_model.` (released
/// multimodal) layouts; everything else (incl. `model.visual.`/`mtp.`) is None.
fn classify(name: &str, cfg: &Qwen4TextConfig, skip_embed: bool) -> Option<AblKind> {
    let s = name
        .strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("model."))?;
    if s == "embed_tokens.weight" {
        return if skip_embed {
            None
        } else {
            Some(AblKind::Axis1)
        };
    }
    let (idx, tail) = s.strip_prefix("layers.")?.split_once('.')?;
    let i: usize = idx.parse().ok()?;
    if i >= cfg.num_hidden_layers {
        return None;
    }
    match tail {
        "self_attn.o_proj.weight" => match cfg.layer_kind(i) {
            LayerKind::Indexed => Some(AblKind::Axis0),
            _ => None,
        },
        "linear_attn.out_proj.weight" => match cfg.layer_kind(i) {
            LayerKind::Linear => Some(AblKind::Axis0),
            _ => None,
        },
        "mlp.shared_expert.down_proj.weight" => Some(AblKind::Axis0),
        "mlp.experts.down_proj" => Some(AblKind::Experts),
        _ => None,
    }
}

/// Orthogonalize the Qwen4 residual-writers and save, streaming one source shard
/// at a time (load → ablate matching tensors → write → drop). Peak memory is one
/// shard, not the whole model — the 57B checkpoint is ~114 GB and cannot be held
/// in RAM at once. Output keeps each source file's name and tensor set, so a
/// sibling `model.safetensors.index.json` stays valid and is copied verbatim.
#[allow(clippy::too_many_arguments)]
fn run_ablate(
    weights: &[std::path::PathBuf],
    direction: &[f32],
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
        direction.len() == hidden,
        "direction length {} != hidden_size {hidden}",
        direction.len()
    );
    let r = Tensor::from_vec(direction.to_vec(), (hidden,), &dev)?;

    std::fs::create_dir_all(out_dir)?;
    let mut modified = Vec::new();

    for path in weights {
        let mut shard = candle_core::safetensors::load(path, &dev)
            .with_context(|| format!("loading {}", path.display()))?;
        for (name, tensor) in shard.iter_mut() {
            if let Some(kind) = classify(name, cfg, skip_embed) {
                *tensor = match kind {
                    AblKind::Axis0 => ablate_axis(tensor, &r, 0),
                    AblKind::Axis1 => ablate_axis(tensor, &r, 1),
                    AblKind::Experts => ablate_experts_down(tensor, &r),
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
