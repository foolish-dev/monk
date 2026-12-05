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

/// Which dense decoder family a config describes. All are fully wired up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Qwen2,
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
        // Qwen4-Exp (model_type "qwen4_moe"): a full Rust port of this
        // experimental architecture lives in `model::qwen4*` (hybrid
        // DeltaNet/gated attention, 256-expert MoE, hyper-connections, n-gram
        // PLE), built as shape-verified blind scaffolding. It is NOT part of the
        // in-process dense abliteration pipeline — the ~57B weights can't be
        // loaded here — so route it to a distinct, informative error rather than
        // the generic MoE message. Must run before the "moe" guard below, since
        // "qwen4_moe" contains "moe".
        if hay.contains("qwen4") {
            bail!("Qwen4-Exp detected (architectures={:?}, model_type={:?}); monk ships a Rust port of this architecture (src/model/qwen4*, blind shape-verified scaffolding), but the abliteration pipeline is not wired to it and the ~57B weights cannot be loaded in-process here — validate and run it on a machine that can load the full model.",
                self.architectures, self.model_type)
        }
        // Mixture-of-Experts variants (e.g. Qwen3-MoE) share the family name
        // but replace the per-layer MLP with experts + a gate, so the dense
        // decoder would fail later with a cryptic missing-tensor error. Refuse
        // up front with a clear message.
        if hay.contains("moe") {
            bail!("Mixture-of-Experts model detected (architectures={:?}, model_type={:?}); monk abliterates dense models only (Qwen3, Llama), not MoE.",
                self.architectures, self.model_type)
        } else if hay.contains("qwen3") {
            Ok(Arch::Qwen3)
        } else if hay.contains("qwen2") {
            // Qwen2 is close to Qwen3 but lacks per-head q/k norm and puts a
            // bias on q/k/v (not o_proj); the decoder handles both differences.
            Ok(Arch::Qwen2)
        } else if hay.contains("llama") {
            Ok(Arch::Llama)
        } else {
            bail!(
                "could not identify a supported architecture from config (architectures={:?}, model_type={:?}); monk supports dense Qwen3 and Llama.",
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

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal required fields; arch() only reads architectures/model_type.
    const DIMS: &str = r#""vocab_size":1,"hidden_size":1,"intermediate_size":1,"num_hidden_layers":1,"num_attention_heads":1"#;

    fn cfg(head: &str) -> Config {
        serde_json::from_str(&format!("{{{head},{DIMS}}}")).unwrap()
    }

    #[test]
    fn detects_qwen3_and_llama() {
        assert_eq!(cfg(r#""model_type":"qwen3""#).arch().unwrap(), Arch::Qwen3);
        assert_eq!(
            cfg(r#""architectures":["LlamaForCausalLM"]"#)
                .arch()
                .unwrap(),
            Arch::Llama
        );
    }

    #[test]
    fn rejects_moe_before_matching_family() {
        // Must not be mis-detected as Qwen3 just because the name contains it.
        assert!(cfg(r#""model_type":"qwen3_moe""#).arch().is_err());
        assert!(cfg(r#""architectures":["Qwen3MoeForCausalLM"]"#)
            .arch()
            .is_err());
    }

    #[test]
    fn detects_qwen2() {
        assert_eq!(cfg(r#""model_type":"qwen2""#).arch().unwrap(), Arch::Qwen2);
        assert_eq!(
            cfg(r#""architectures":["Qwen2ForCausalLM"]"#)
                .arch()
                .unwrap(),
            Arch::Qwen2
        );
        // Qwen2-MoE is still rejected — the MoE guard runs before the family.
        assert!(cfg(r#""model_type":"qwen2_moe""#).arch().is_err());
    }

    #[test]
    fn rejects_unknown() {
        assert!(cfg(r#""model_type":"mistral""#).arch().is_err());
    }

    #[test]
    fn qwen4_gets_a_distinct_message() {
        // "qwen4_moe" contains "moe"; the qwen4 branch must win and name itself.
        let e = cfg(r#""model_type":"qwen4_moe""#).arch().unwrap_err();
        assert!(e.to_string().contains("Qwen4-Exp"), "got: {e}");
        let e = cfg(r#""architectures":["Qwen4MoeForConditionalGeneration"]"#)
            .arch()
            .unwrap_err();
        assert!(e.to_string().contains("Qwen4-Exp"), "got: {e}");
    }
}
