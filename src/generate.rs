// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Greedy generation, for eyeballing a model's behaviour before vs after
//! abliteration. No KV cache — each step re-prefills the growing sequence,
//! which is fine for the short completions this is meant for.

use crate::config::Arch;
use crate::direction::template;
use crate::model::decoder::Model;
use anyhow::{anyhow, Result};
use tokenizers::Tokenizer;

pub fn generate(
    model: &Model,
    tok: &Tokenizer,
    arch: Arch,
    prompt: &str,
    max_tokens: usize,
    eos: &[u32],
) -> Result<String> {
    let mut ids: Vec<u32> = tok
        .encode(template(arch, prompt, true), false)
        .map_err(|e| anyhow!("tokenizing: {e}"))?
        .get_ids()
        .to_vec();
    let start = ids.len();

    for _ in 0..max_tokens {
        let logits = model.logits_last(&ids)?;
        let v = logits.to_vec1::<f32>()?;
        let next = v
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .ok_or_else(|| anyhow!("empty logits"))?;
        if eos.contains(&next) {
            break;
        }
        ids.push(next);
    }

    tok.decode(&ids[start..], true)
        .map_err(|e| anyhow!("decoding: {e}"))
}
