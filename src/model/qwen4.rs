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
// Qwen4-Exp config-class defaults for fields the 35B-A3B config.json may omit.
fn default_hc_count() -> usize {
    4
}
fn default_hc_lowrank() -> usize {
    320
}
fn default_ple_conv() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_ngram_vocab_base() -> usize {
    20_000_000
}
fn default_ngram_div() -> usize {
    128
}
fn default_seed() -> u64 {
    1234
}
fn default_split_ngram() -> usize {
    512
}
fn default_indexer_kv_heads() -> usize {
    1
}
fn default_indexer_compress_ratio() -> usize {
    4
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

    // --- QSA sparse indexer (token selection for indexed-attention layers) ---
    pub indexer_budget: usize,
    pub indexer_head_dim: usize,
    pub indexer_n_heads: usize,
    #[serde(default = "default_indexer_kv_heads")]
    pub indexer_kv_heads: usize,
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: usize,

    // --- Hyper-connections (the residual stream is widened x hc_count) ---
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,

    // --- Parallel Layer Embedding (PLE) / n-gram embedding ---
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default = "default_ngram_div")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_split_ngram")]
    pub split_ngram_parts: usize,

    // --- Norms / RoPE / misc ---
    /// Activation of the per-layer output gate; `None` falls back to hidden_act
    /// (silu). Either "sigmoid" or "silu".
    #[serde(default)]
    pub output_gate_type: Option<String>,
    #[serde(default)]
    pub attention_dropout: f64,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Fraction of each attention head that RoPE rotates (Qwen4 uses 0.25 — a
    /// *partial* rotary; the remaining dims pass through unrotated). May appear
    /// top-level or inside `rope_parameters`.
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    /// RoPE block carrying the real `rope_theta` / `partial_rotary_factor`.
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    /// EOS token id, used by the n-gram PLE embedding to reset n-gram segments
    /// and pad the initial context. A single id (the HF config may also give a
    /// list; `eos_token_id()` takes the first then).
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
}

/// `eos_token_id` as the HF config may serialise it: a single id or a list.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    One(i64),
    Many(Vec<i64>),
}

/// The `rope_parameters` block. Qwen4's text_config carries the real RoPE base
/// (`rope_theta`, e.g. 1e7) and `partial_rotary_factor` here rather than at the
/// top level, so these must be read from it (the checkpoint has no top-level
/// `rope_theta`).
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
}

/// Resolved per-layer attention kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear attention.
    Linear,
    /// Gated attention with QSA sparse-indexer token selection. (The real
    /// checkpoint labels these "full_attention"; the config class remaps them
    /// to "indexed_attention".)
    Indexed,
}

impl Qwen4TextConfig {
    /// Resolved attention kind of layer `layer`. Prefers the explicit
    /// `layer_types` list (where only "linear_attention" is linear; everything
    /// else — "indexed_attention" or the checkpoint's "full_attention" — is
    /// indexed); falls back to the interval for any index the list omits.
    pub fn layer_kind(&self, layer: usize) -> LayerKind {
        let is_linear = match self.layer_types.get(layer) {
            Some(t) => t == "linear_attention",
            // `is_multiple_of(0)` is false for any real (>0) layer index, which
            // matches "no interval schedule" — so no separate zero guard.
            None => !(layer + 1).is_multiple_of(self.full_attention_interval),
        };
        if is_linear {
            LayerKind::Linear
        } else {
            LayerKind::Indexed
        }
    }

    /// Whether layer `layer` is an (indexed) attention layer rather than a
    /// linear-attention (gated DeltaNet) layer.
    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_kind(layer) == LayerKind::Indexed
    }

    /// PLE embedding dim, defaulting to `hidden_size` when unset.
    pub fn resolved_ple_embed_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    /// RoPE base, preferring `rope_parameters.rope_theta` (where Qwen4 keeps the
    /// real value) over the top-level default.
    pub fn resolved_rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .unwrap_or(self.rope_theta)
    }

    /// Fraction of each head rotated by RoPE (top-level wins, then
    /// `rope_parameters`, else 1.0 = full rotary).
    pub fn resolved_partial_rotary_factor(&self) -> f64 {
        self.partial_rotary_factor
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|r| r.partial_rotary_factor)
            })
            .unwrap_or(1.0)
    }

    /// Number of head dims RoPE rotates (`head_dim * partial_rotary_factor`,
    /// rounded to an even count).
    pub fn rotary_dim(&self) -> usize {
        let d = (self.head_dim as f64 * self.resolved_partial_rotary_factor()) as usize;
        d - (d % 2)
    }

    /// First EOS id (0 when unset — a blind-port fallback; the n-gram segment
    /// logic only diverges at actual EOS tokens).
    pub fn eos_id(&self) -> i64 {
        match &self.eos_token_id {
            Some(EosTokenId::One(x)) => *x,
            Some(EosTokenId::Many(v)) => v.first().copied().unwrap_or(0),
            None => 0,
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
        // Absent from the fixture (as in the real config) -> class defaults.
        assert!(t.norm_topk_prob);
        assert_eq!((t.hc_count, t.hc_lowrank), (4, 320));
        assert_eq!((t.indexer_kv_heads, t.indexer_compress_ratio), (1, 4));
        assert_eq!((t.ngram_size, t.heads_per_ngram), (3, 8));
        assert_eq!(t.ple_conv_kernel_size, 4);
        assert!(t.ple_layer_ids.is_empty());
        assert_eq!(t.resolved_ple_embed_dim(), 2048);
        assert_eq!(t.output_gate_type, None);
    }

    #[test]
    fn hybrid_attention_schedule() {
        let c: Qwen4Config = serde_json::from_str(QWEN4).unwrap();
        let t = &c.text_config;
        // Explicit layer_types: indexed attention only at index 3 (the
        // checkpoint's "full_attention" resolves to Indexed).
        assert_eq!(t.layer_kind(0), LayerKind::Linear);
        assert_eq!(t.layer_kind(2), LayerKind::Linear);
        assert_eq!(t.layer_kind(3), LayerKind::Indexed);
        assert!(!t.is_full_attention(0));
        assert!(t.is_full_attention(3));
        // Past the (trimmed) list, fall back to the interval: indexed every 4th.
        assert!(t.is_full_attention(7));
        assert!(!t.is_full_attention(8));
        assert_eq!(t.layer_kind(8), LayerKind::Linear);
    }
}
