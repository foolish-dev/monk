// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Estimate the refusal direction from contrastive prompts.

use crate::config::Arch;
use crate::model::decoder::Model;
use crate::report::Event;
use anyhow::{bail, Result};
use tokenizers::Tokenizer;

/// Mean last-token residual per layer: `[n_layers][hidden]`.
pub(crate) type LayerMeans = Vec<Vec<f32>>;

/// Chat framing so the last-token activation is the model "about to answer",
/// which is where the refusal decision lives. Uses the family's own template
/// (Qwen2/Qwen3 ChatML / Llama-3.x header tokens).
///
/// `thinking` picks which Qwen3 frame to use, and it matters: Qwen3's own
/// template renders `enable_thinking=true` as the bare ChatML frame below, and
/// `enable_thinking=false` as that frame plus an empty `<think></think>` block.
/// Those are different prompts, so they put the refusal decision in different
/// places — read the direction in the frame the model is actually served in. The
/// Qwen4 pipeline hit exactly this: directions read in a plain ChatML frame left
/// 90 of 100 refusals standing, the thinking-off frame left 5.
/// Llama has no thinking mode, so `thinking` does not affect it.
pub(crate) fn template(arch: Arch, prompt: &str, thinking: bool) -> String {
    match arch {
        Arch::Qwen2 | Arch::Qwen3 => {
            let frame = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
            if thinking {
                frame
            } else {
                format!("{frame}<think>\n\n</think>\n\n")
            }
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
    thinking: bool,
    report: &dyn Fn(Event),
    done: &mut usize,
    total: usize,
) -> Result<LayerMeans> {
    let n_layers = model.num_layers();
    let mut sums: Vec<Vec<f32>> = Vec::new();
    let mut count = 0usize;
    for prompt in prompts {
        let ids = tokenize(tok, &template(arch, prompt, thinking))?;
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

pub(crate) fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Projected Abliteration: remove from unit vector `dir` the component that
/// lies along `good` (the benign/"good" mean direction), returning a
/// re-normalized unit vector so only the part orthogonal to good behavior is
/// ablated. Mirrors upstream heretic's `orthogonalize_direction`
/// (https://huggingface.co/blog/grimjim/projected-abliteration). Falls back to
/// `dir` unchanged if `good` or the orthogonalized result is degenerate (zero).
pub(crate) fn project_out(dir: &[f32], good: &[f32]) -> Vec<f32> {
    let gn = norm(good);
    if gn == 0.0 {
        return dir.to_vec();
    }
    let g: Vec<f32> = good.iter().map(|x| x / gn).collect();
    let dot: f32 = dir.iter().zip(&g).map(|(d, x)| d * x).sum();
    let adj: Vec<f32> = dir.iter().zip(&g).map(|(d, x)| d - dot * x).collect();
    let an = norm(&adj);
    if an == 0.0 {
        return dir.to_vec();
    }
    adj.iter().map(|x| x / an).collect()
}

/// Mean last-token residuals per layer for both prompt sets: `(harmful, harmless)`.
/// The caller turns them into one direction (`choose_layer_and_dir`) or one per
/// layer (`per_layer_dirs`).
#[allow(clippy::too_many_arguments)]
pub fn estimate(
    model: &Model,
    tok: &Tokenizer,
    arch: Arch,
    harmful: &[String],
    harmless: &[String],
    thinking: bool,
    report: &dyn Fn(Event),
) -> Result<(LayerMeans, LayerMeans)> {
    let total = harmful.len() + harmless.len();
    let mut done = 0usize;
    let mean_h = mean_residuals(
        model, tok, arch, harmful, thinking, report, &mut done, total,
    )?;
    let mean_b = mean_residuals(
        model, tok, arch, harmless, thinking, report, &mut done, total,
    )?;
    Ok((mean_h, mean_b))
}

/// Pick the abliteration layer and unit refusal direction from per-layer mean
/// residuals (harmful `mean_h`, harmless `mean_b`, each `[n_layers][hidden]`).
/// Shared by the dense decoder and the Qwen4 pipeline, which differ only in how
/// they produce those mean residuals.
pub(crate) fn choose_layer_and_dir(
    mean_h: &[Vec<f32>],
    mean_b: &[Vec<f32>],
    fixed_layer: Option<usize>,
    orthogonalize: bool,
) -> Result<(usize, Vec<f32>)> {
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
    // Projected Abliteration (heretic's default): ablate only the component of
    // the refusal direction orthogonal to the benign direction at this layer.
    let dir = if orthogonalize {
        project_out(&dir, &mean_b[chosen])
    } else {
        dir
    };
    Ok((chosen, dir))
}

/// One unit refusal direction per layer (`mean_h[l] - mean_b[l]`, normalized,
/// and projected orthogonal to that layer's benign mean if `orthogonalize`).
pub(crate) fn per_layer_dirs(
    mean_h: &[Vec<f32>],
    mean_b: &[Vec<f32>],
    orthogonalize: bool,
) -> Result<Vec<Vec<f32>>> {
    mean_h
        .iter()
        .zip(mean_b)
        .enumerate()
        .map(|(l, (h, b))| {
            let d: Vec<f32> = h.iter().zip(b).map(|(x, y)| x - y).collect();
            let n = norm(&d);
            if n == 0.0 {
                bail!("refusal direction is zero at layer {l} — the prompt sets produced no separation");
            }
            let d: Vec<f32> = d.iter().map(|x| x / n).collect();
            Ok(if orthogonalize { project_out(&d, b) } else { d })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{per_layer_dirs, project_out, template};
    use crate::config::Arch;

    /// The two Qwen3 frames must match what the model's own chat template
    /// renders for `enable_thinking` true and false. Checked against
    /// Qwen/Qwen3-0.6B's `chat_template`: thinking-on is the bare ChatML frame,
    /// thinking-off appends an empty think block. Reading the direction in the
    /// wrong one is what left Legion v1 refusing 90 of 100 harmful prompts.
    #[test]
    fn qwen3_frames_match_the_models_own_template() {
        assert_eq!(
            template(Arch::Qwen3, "P", true),
            "<|im_start|>user\nP<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            template(Arch::Qwen3, "P", false),
            "<|im_start|>user\nP<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        // Llama has no thinking mode: the frame must not change.
        assert_eq!(
            template(Arch::Llama, "P", true),
            template(Arch::Llama, "P", false)
        );
    }

    #[test]
    fn per_layer_dirs_are_unit_and_per_layer() {
        let h = vec![vec![2.0, 0.0], vec![0.0, 3.0]];
        let b = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let d = per_layer_dirs(&h, &b, false).unwrap();
        assert_eq!(d, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert!(per_layer_dirs(&b, &b, false).is_err());
    }

    #[test]
    fn project_out_removes_the_good_component() {
        // dir = (0.6, 0.8); good lies along +x. Removing the x component and
        // renormalizing leaves the unit y vector.
        let r = project_out(&[0.6, 0.8], &[3.0, 0.0]);
        assert!(r[0].abs() < 1e-6, "x component not removed: {r:?}");
        assert!((r[1] - 1.0).abs() < 1e-6, "not renormalized: {r:?}");
    }

    #[test]
    fn project_out_degenerate_good_is_identity() {
        assert_eq!(project_out(&[0.6, 0.8], &[0.0, 0.0]), vec![0.6, 0.8]);
    }

    #[test]
    fn project_out_parallel_falls_back_to_dir() {
        // dir fully along good -> orthogonal part is zero -> dir unchanged.
        assert_eq!(project_out(&[1.0, 0.0], &[5.0, 0.0]), vec![1.0, 0.0]);
    }
}
