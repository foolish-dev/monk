// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Parsing of a Hugging Face `config.json` into the subset monk needs.

use anyhow::{bail, Result};
use serde::Deserialize;

fn default_rope_theta() -> f64 {
    1_000_000.0
}
fn default_rms_eps() -> f64 {
    1e-6
}

/// The fields monk reads from a model's `config.json`. Unknown fields are
/// ignored; optional ones fall back to Qwen3-family defaults.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: String,

    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

/// RoPE scaling block (Llama-3.x "llama3" rescaling, or simple "linear").
#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    #[serde(default, alias = "type")]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub factor: Option<f64>,
    #[serde(default)]
    pub low_freq_factor: Option<f64>,
    #[serde(default)]
    pub high_freq_factor: Option<f64>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
}

/// Which decoder family a config describes. Only Qwen3 is wired up today;
/// Llama is recognised so the CLI can give a clear "not yet" instead of a
/// cryptic weight-shape error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Qwen3,
    Llama,
}

impl Config {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings.unwrap_or(32768)
    }

    /// EOS token id(s) — the config holds either a single int or an array.
    pub fn eos_ids(&self) -> Vec<u32> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|x| vec![x as u32]).unwrap_or_default()
            }
            Some(serde_json::Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_u64().map(|x| x as u32))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Detect the architecture from `architectures` / `model_type`.
    pub fn arch(&self) -> Result<Arch> {
        let hay = format!(
            "{} {}",
            self.architectures.join(" ").to_lowercase(),
            self.model_type.to_lowercase()
        );
        if hay.contains("qwen3") {
            Ok(Arch::Qwen3)
        } else if hay.contains("qwen2") {
            // Qwen2 is close to Qwen3 but lacks per-head q/k norm and uses qkv
            // bias; refuse rather than silently mis-run it.
            bail!("Qwen2 detected; monk currently supports Qwen3 (and recognises Llama). Qwen2 support is not wired up yet.")
        } else if hay.contains("llama") {
            Ok(Arch::Llama)
        } else {
            bail!(
                "could not identify a supported architecture from config (architectures={:?}, model_type={:?}); monk supports Qwen3 today",
                self.architectures, self.model_type
            )
        }
    }

    pub fn load(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
        Ok(serde_json::from_str(&text)?)
    }
}
