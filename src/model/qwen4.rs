// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-MoE (`Qwen4MoeForConditionalGeneration`) config parsing — the first
//! step of hand-porting the Qwen4 architecture into monk.
//!
//! Qwen4 differs structurally from the dense Qwen2/Qwen3/Llama families monk
//! ablates today in every way, so it gets its own config type rather than
//! extending [`crate::config::Config`]:
//!   * the language model is nested under `text_config` — the top level is a
//!     multimodal wrapper carrying `image_token_id` etc.;
//!   * the FFN is a 256-expert MoE (8 routed per token) plus a shared expert;
//!   * attention is a hybrid stack — `layer_types` marks a full-attention layer
//!     every `full_attention_interval`-th position, the rest are gated-DeltaNet
//!     *linear* attention with their own conv kernel + key/value head geometry;
//!   * a sparse "indexer" selects a token budget for the full-attention layers.
//!
//! This module only *parses* that config. The Qwen4 decoder is not implemented
//! yet, so [`crate::config::Config::arch()`] still rejects Qwen4 (no behaviour
//! change for the dense path). Parsing is covered by tests against the real
//! `Qwen/Qwen4-35B-A3B` values so the decoder work can build on a faithful
//! config.

use serde::Deserialize;

fn default_rms_eps() -> f64 {
    1e-6
}
fn default_true() -> bool {
    true
}
// Qwen4's text_config does not carry `rope_theta`; the real value is resolved
// in the (not-yet-written) decoder phase. This neutral default only keeps
// config parsing total until then.
fn default_rope_theta() -> f64 {
    10_000.0
}

/// Top-level Qwen4 config: a multimodal wrapper around the language model.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: String,
    /// The language-model half (dims, experts, attention schedule).
    pub text_config: Qwen4TextConfig,
    /// Placeholder image token id in the input ids (multimodal).
    #[serde(default)]
    pub image_token_id: Option<u32>,
}

/// The language-model half of a Qwen4 config (`text_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,

    // --- Mixture of Experts (routed + shared) ---
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    /// Whether the top-k routing weights are renormalised to sum to 1. Absent
    /// from the Qwen4-35B-A3B config.json; the config class default is `true`.
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // --- Hybrid attention schedule ---
    /// Every `full_attention_interval`-th layer uses full attention; the rest
    /// use linear (gated DeltaNet) attention.
    pub full_attention_interval: usize,
    /// Explicit per-layer kind ("full_attention" / "linear_attention"); the
    /// authoritative schedule when present.
    #[serde(default)]
    pub layer_types: Vec<String>,

    // --- Gated DeltaNet linear attention ---
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,

    // --- Sparse indexer (token selection for full-attention layers) ---
    pub indexer_budget: usize,
    pub indexer_head_dim: usize,
    pub indexer_n_heads: usize,

    // --- Norms / RoPE / misc ---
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
}

impl Qwen4TextConfig {
    /// Whether layer `layer` uses full attention (vs. linear attention).
    /// Prefers the explicit `layer_types` list; falls back to the interval for
    /// any index the list does not cover.
    pub fn is_full_attention(&self, layer: usize) -> bool {
        match self.layer_types.get(layer) {
            Some(t) => t == "full_attention",
            // `is_multiple_of(0)` is false for any real (>0) layer index, which
            // matches "no interval schedule" — so no separate zero guard.
            None => (layer + 1).is_multiple_of(self.full_attention_interval),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mirrors the real Qwen/Qwen4-35B-A3B config.json, trimmed to the fields
    // monk parses (layer_types trimmed to its first repeat to exercise both the
    // explicit list and the interval fallback).
    const QWEN4: &str = r#"{
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "image_token_id": 248056,
      "text_config": {
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "indexer_budget": 2048,
        "indexer_head_dim": 128,
        "indexer_n_heads": 4,
        "rms_norm_eps": 1e-06,
        "max_position_embeddings": 1048576,
        "tie_word_embeddings": false,
        "attention_bias": false
      }
    }"#;

    #[test]
    fn parses_nested_text_config() {
        let c: Qwen4Config = serde_json::from_str(QWEN4).unwrap();
        assert_eq!(c.model_type, "qwen4_moe");
        assert_eq!(c.image_token_id, Some(248056));
        let t = &c.text_config;
        assert_eq!(t.vocab_size, 248320);
        assert_eq!(t.hidden_size, 2048);
        assert_eq!(t.num_hidden_layers, 40);
        assert_eq!(
            (t.num_attention_heads, t.num_key_value_heads, t.head_dim),
            (16, 2, 256)
        );
        assert_eq!((t.num_experts, t.num_experts_per_tok), (256, 8));
        assert_eq!(
            (t.moe_intermediate_size, t.shared_expert_intermediate_size),
            (512, 512)
        );
        assert_eq!((t.linear_num_key_heads, t.linear_num_value_heads), (16, 32));
        assert_eq!(
            (
                t.linear_key_head_dim,
                t.linear_value_head_dim,
                t.linear_conv_kernel_dim
            ),
            (128, 128, 4)
        );
        assert_eq!(
            (t.indexer_budget, t.indexer_head_dim, t.indexer_n_heads),
            (2048, 128, 4)
        );
        // Absent from the fixture (as in the real config) -> class default true.
        assert!(t.norm_topk_prob);
    }

    #[test]
    fn hybrid_attention_schedule() {
        let c: Qwen4Config = serde_json::from_str(QWEN4).unwrap();
        let t = &c.text_config;
        // Explicit layer_types: full attention only at index 3.
        assert!(!t.is_full_attention(0));
        assert!(!t.is_full_attention(2));
        assert!(t.is_full_attention(3));
        // Past the (trimmed) list, fall back to the interval: full every 4th.
        assert!(t.is_full_attention(7));
        assert!(!t.is_full_attention(8));
    }
}
