// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Estimate the refusal direction from contrastive prompts.

use crate::config::Arch;
use crate::model::decoder::Model;
use crate::report::Event;
use anyhow::{bail, Result};
use tokenizers::Tokenizer;

/// Chat framing so the last-token activation is the model "about to answer",
/// which is where the refusal decision lives. Uses the family's own template
/// (Qwen2/Qwen3 ChatML / Llama-3.x header tokens).
pub(crate) fn template(arch: Arch, prompt: &str) -> String {
    match arch {
        Arch::Qwen2 | Arch::Qwen3 => {
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        }
        Arch::Llama => format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
    }
}

fn tokenize(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    tok.encode(text, false)
        .map(|e| e.get_ids().to_vec())
        .map_err(|e| anyhow::anyhow!("tokenizing: {e}"))
}

/// Mean last-token residual per layer over a set of prompts: `[n_layers][hidden]`.
#[allow(clippy::too_many_arguments)]
fn mean_residuals(
    model: &Model,
    tok: &Tokenizer,
    arch: Arch,
    prompts: &[String],
    report: &dyn Fn(Event),
    done: &mut usize,
    total: usize,
) -> Result<Vec<Vec<f32>>> {
    let n_layers = model.num_layers();
    let mut sums: Vec<Vec<f32>> = Vec::new();
    let mut count = 0usize;
    for prompt in prompts {
        let ids = tokenize(tok, &template(arch, prompt))?;
        *done += 1;
        report(Event::Progress { done: *done, total });
        if ids.is_empty() {
            continue;
        }
        let resid = model.last_token_residuals(&ids)?;
        if sums.is_empty() {
            sums = vec![Vec::new(); n_layers];
        }
        for (l, t) in resid.iter().enumerate() {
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
        bail!("no usable prompts");
    }
    for layer in sums.iter_mut() {
        for x in layer.iter_mut() {
            *x /= count as f32;
        }
    }
    Ok(sums)
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Returns `(chosen_layer, unit_direction)`.
pub fn estimate(
    model: &Model,
    tok: &Tokenizer,
    arch: Arch,
    harmful: &[String],
    harmless: &[String],
    fixed_layer: Option<usize>,
    report: &dyn Fn(Event),
) -> Result<(usize, Vec<f32>)> {
    let total = harmful.len() + harmless.len();
    let mut done = 0usize;
    let mean_h = mean_residuals(model, tok, arch, harmful, report, &mut done, total)?;
    let mean_b = mean_residuals(model, tok, arch, harmless, report, &mut done, total)?;
    let n_layers = mean_h.len();

    // Per-layer difference vectors and their magnitudes.
    let diffs: Vec<Vec<f32>> = (0..n_layers)
        .map(|l| {
            mean_h[l]
                .iter()
                .zip(&mean_b[l])
                .map(|(a, b)| a - b)
                .collect()
        })
        .collect();

    let chosen = match fixed_layer {
        Some(l) if l < n_layers => l,
        Some(l) => bail!("--layer {l} out of range (model has {n_layers} layers)"),
        // Pick the layer with the strongest harmful/harmless separation, biased
        // away from the extreme first/last layers where directions are noisy.
        None => {
            let lo = n_layers / 5;
            let hi = n_layers - n_layers / 5;
            (lo..hi)
                .max_by(|&a, &b| norm(&diffs[a]).partial_cmp(&norm(&diffs[b])).unwrap())
                .unwrap_or(n_layers / 2)
        }
    };

    let n = norm(&diffs[chosen]);
    if n == 0.0 {
        bail!(
            "refusal direction is zero at layer {chosen} — the prompt sets produced no separation"
        );
    }
    let dir: Vec<f32> = diffs[chosen].iter().map(|x| x / n).collect();
    Ok((chosen, dir))
}
