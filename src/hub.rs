// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Resolve a model to a set of local file paths, whether it is already on disk
//! or needs fetching from the Hugging Face Hub.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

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
pub fn resolve(source: &str, report: &dyn Fn(crate::report::Event)) -> Result<ModelFiles> {
    let p = Path::new(source);
    if p.is_dir() {
        resolve_local(p)
    } else {
        resolve_hub(source, report)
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

fn cache_dir(repo_id: &str) -> Result<PathBuf> {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join(".cache/monk").join(repo_id);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// GET `https://huggingface.co/{repo}/resolve/main/{file}` into the cache,
/// following redirects (ureq resolves both relative and absolute `Location`s).
/// Returns the cached path, or `Ok(None)` on a 404.
fn fetch(repo_id: &str, dir: &Path, file: &str) -> Result<Option<PathBuf>> {
    let dest = dir.join(file);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if dest.exists() {
        return Ok(Some(dest));
    }
    let url = format!("https://huggingface.co/{repo_id}/resolve/main/{file}");
    // Connect timeout only — not an overall timeout, which would abort large
    // weight downloads.
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .build();
    let mut req = agent.get(&url);
    // Authenticate for gated/private repos if a token is in the environment.
    if let Some(token) = hf_token() {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    match req.call() {
        Ok(resp) => {
            let tmp = dest.with_extension("part");
            let mut reader = resp.into_reader();
            let mut out = std::fs::File::create(&tmp)?;
            std::io::copy(&mut reader, &mut out)?;
            drop(out);
            std::fs::rename(&tmp, &dest)?;
            Ok(Some(dest))
        }
        Err(ureq::Error::Status(404, _)) => Ok(None),
        Err(ureq::Error::Status(401 | 403, _)) => Err(anyhow::anyhow!(
            "fetching {file}: access denied (401/403). {repo_id} is likely gated or private — \
             set HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) to a token with access."
        )),
        Err(e) => Err(anyhow::anyhow!("fetching {file}: {e}")),
    }
}

/// Hugging Face access token from the usual environment variables.
fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .filter(|t| !t.trim().is_empty())
}

fn require(repo_id: &str, dir: &Path, file: &str) -> Result<PathBuf> {
    fetch(repo_id, dir, file)?.with_context(|| format!("{file} not found in {repo_id}"))
}

fn resolve_hub(repo_id: &str, report: &dyn Fn(crate::report::Event)) -> Result<ModelFiles> {
    let dir = cache_dir(repo_id)?;
    crate::report::log(report, format!("fetching {repo_id} into {}", dir.display()));

    let config = require(repo_id, &dir, "config.json")?;
    let tokenizer = require(repo_id, &dir, "tokenizer.json")?;

    // Weights: a sharded model has an index listing the shards; otherwise there
    // is a single model.safetensors.
    let mut weights = Vec::new();
    match fetch(repo_id, &dir, "model.safetensors.index.json")? {
        Some(index_path) => {
            let text = std::fs::read_to_string(&index_path)?;
            let index: serde_json::Value = serde_json::from_str(&text)?;
            let mut shards: Vec<String> = index["weight_map"]
                .as_object()
                .map(|m| {
                    m.values()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            shards.sort();
            shards.dedup();
            if shards.is_empty() {
                bail!("model.safetensors.index.json has an empty weight_map");
            }
            for shard in shards {
                weights.push(require(repo_id, &dir, &shard)?);
            }
        }
        None => weights.push(require(repo_id, &dir, "model.safetensors")?),
    }

    let aux = AUX_FILES
        .iter()
        .filter_map(|f| fetch(repo_id, &dir, f).ok().flatten())
        .collect();

    Ok(ModelFiles {
        config,
        tokenizer,
        weights,
        aux,
    })
}
