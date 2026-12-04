// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Resolve a model to a set of local file paths, whether it is already on disk
//! or needs fetching from the Hugging Face Hub.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

pub struct ModelFiles {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub weights: Vec<PathBuf>,
    /// Auxiliary files (tokenizer_config.json, generation_config.json, …) that
    /// should be copied verbatim into an exported model.
    pub aux: Vec<PathBuf>,
}

const AUX_FILES: &[&str] = &[
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
];

/// `source` is either an existing local directory or a `owner/name` Hub repo id.
pub fn resolve(source: &str) -> Result<ModelFiles> {
    let p = Path::new(source);
    if p.is_dir() {
        resolve_local(p)
    } else {
        resolve_hub(source)
    }
}

fn resolve_local(dir: &Path) -> Result<ModelFiles> {
    let config = dir.join("config.json");
    if !config.exists() {
        bail!("{} has no config.json", dir.display());
    }
    let tokenizer = dir.join("tokenizer.json");
    if !tokenizer.exists() {
        bail!("{} has no tokenizer.json", dir.display());
    }
    let mut weights = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            weights.push(path);
        }
    }
    if weights.is_empty() {
        bail!("{} has no .safetensors weights", dir.display());
    }
    weights.sort();
    let aux = AUX_FILES
        .iter()
        .map(|f| dir.join(f))
        .filter(|p| p.exists())
        .collect();
    Ok(ModelFiles {
        config,
        tokenizer,
        weights,
        aux,
    })
}

fn resolve_hub(repo_id: &str) -> Result<ModelFiles> {
    let api = hf_hub::api::sync::ApiBuilder::new()
        .build()
        .context("building Hugging Face API client")?;
    let repo = api.model(repo_id.to_string());

    let config = repo.get("config.json").context("fetching config.json")?;
    let tokenizer = repo.get("tokenizer.json").context("fetching tokenizer.json")?;

    // Weights: a sharded model has an index listing the shards; otherwise there
    // is a single model.safetensors.
    let mut weights = Vec::new();
    match repo.get("model.safetensors.index.json") {
        Ok(index_path) => {
            let text = std::fs::read_to_string(&index_path)?;
            let index: serde_json::Value = serde_json::from_str(&text)?;
            let mut shards: Vec<String> = index["weight_map"]
                .as_object()
                .map(|m| m.values().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();
            shards.sort();
            shards.dedup();
            if shards.is_empty() {
                bail!("model.safetensors.index.json has an empty weight_map");
            }
            for shard in shards {
                weights.push(repo.get(&shard).with_context(|| format!("fetching {shard}"))?);
            }
        }
        Err(_) => {
            weights.push(
                repo.get("model.safetensors")
                    .context("fetching model.safetensors (no shard index found)")?,
            );
        }
    }

    let aux = AUX_FILES
        .iter()
        .filter_map(|f| repo.get(f).ok())
        .collect();

    Ok(ModelFiles {
        config,
        tokenizer,
        weights,
        aux,
    })
}
