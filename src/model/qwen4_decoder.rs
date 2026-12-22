// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! Qwen4-Exp decoder-layer and whole-model assembly.
//!
//! Wires the ported components into the architecture described by the HF
//! reference (`Qwen4MoeTextDecoderLayer` / `Qwen4MoeTextModel` /
//! `Qwen4MoeForCausalLM`):
//!
//!   embed -> tile x hc_count into the widened residual stream
//!         -> [ per layer: optional PLE add;
//!              attn hyper-connection (mix -> DeltaNet|GatedAttention -> inject);
//!              mlp  hyper-connection (mix -> SparseMoe -> inject) ]
//!         -> hyper_connection_mixer (wide -> hidden, its hc_norm is the final
//!            norm) -> lm_head.
//!
//! BLIND assembly: every sub-module is a shape-verified blind port, so the
//! composed model is verified here only by running a *tiny* synthetic instance
//! end-to-end and checking shapes/finiteness. Real numerics (and the 33-shard
//! 57B weights) require a machine that can run the model.
//!
//! The forward also returns the per-layer **wide** residual stream, which is
//! what abliteration will hook; mapping that hc_count*hidden stream to a
//! hidden-size ablation direction is deferred to the abliteration wiring.

use anyhow::Result;
use candle_core::{Tensor, D};
use candle_nn::{embedding, linear_no_bias, Embedding, Linear, Module, VarBuilder};

use super::qwen4::{LayerKind, Qwen4TextConfig};
use super::qwen4_attention::GatedAttention;
use super::qwen4_deltanet::GatedDeltaNet;
use super::qwen4_hyper::GatedResidual;
use super::qwen4_moe::SparseMoe;
use super::qwen4_ple::PleLayer;

enum Mixer {
    Linear(GatedDeltaNet),
    Indexed(GatedAttention),
}

/// One Qwen4-Exp decoder layer over the widened residual stream.
pub struct DecoderLayer {
    ple: Option<PleLayer>,
    attn: Mixer,
    attn_hc: GatedResidual,
    moe: SparseMoe,
    mlp_hc: GatedResidual,
    hc_count: usize,
    hidden: usize,
}

impl DecoderLayer {
    pub fn new(cfg: &Qwen4TextConfig, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        let attn = match cfg.layer_kind(layer_idx) {
            LayerKind::Linear => Mixer::Linear(GatedDeltaNet::new(cfg, vb.pp("linear_attn"))?),
            LayerKind::Indexed => Mixer::Indexed(GatedAttention::new(cfg, vb.pp("self_attn"))?),
        };
        // PLE is active on the layer whose (layer_idx + 1) is in ple_layer_ids;
        // its position in that list is the ple_layer_index (seeds the n-gram
        // multipliers).
        let ple = match cfg.ple_layer_ids.iter().position(|&x| x == layer_idx + 1) {
            Some(pos) => Some(PleLayer::new(cfg, pos, vb.pp("ple"))?),
            None => None,
        };
        Ok(Self {
            ple,
            attn,
            attn_hc: GatedResidual::new(cfg, vb.pp("attn_hyper_connection"), true)?,
            moe: SparseMoe::new(cfg, vb.pp("mlp"))?,
            mlp_hc: GatedResidual::new(cfg, vb.pp("mlp_hyper_connection"), true)?,
            hc_count: cfg.hc_count,
            hidden: cfg.hidden_size,
        })
    }

    /// Scatter a sub-block's narrow `(B,T,H)` output back into the wide stream:
    /// `wide + (narrow[:,:,None,:] * inject[:,:,:,None]).flatten(-2)`.
    fn inject(&self, wide: &Tensor, narrow: &Tensor, inject: &Tensor) -> Result<Tensor> {
        let (b, t, _) = wide.dims3()?;
        let n = narrow.unsqueeze(2)?; // (B,T,1,H)
        let w = inject.unsqueeze(D::Minus1)?; // (B,T,hc,1)
        let injection = n
            .broadcast_mul(&w)?
            .reshape((b, t, self.hc_count * self.hidden))?;
        Ok((wide + injection)?)
    }

    /// `hidden`: wide `(B,T,hc*H)`; `input_ids`: `(B,T)` -> wide `(B,T,hc*H)`.
    pub fn forward(&self, hidden: &Tensor, input_ids: &Tensor) -> Result<Tensor> {
        Ok(self.forward_capture(hidden, input_ids)?.0)
    }

    /// Like [`forward`](Self::forward) but also returns the attention block's
    /// 2048-dim mixed input (`(B,T,H)`).
    pub fn forward_capture(&self, hidden: &Tensor, input_ids: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, t, _) = hidden.dims3()?;
        let h = self.hidden;

        let mut hs = hidden.clone();
        if let Some(ple) = &self.ple {
            let p = ple.forward(&hs, input_ids)?;
            hs = (hs + p)?;
        }

        // Attention sub-block.
        let (mixed, inject) = self.attn_hc.forward(&hs)?;
        let a = match &self.attn {
            Mixer::Linear(d) => d.forward(&mixed)?,
            Mixer::Indexed(at) => at.forward(&mixed)?,
        };
        hs = self.inject(&hs, &a, &inject)?;

        // MoE sub-block (SparseMoe works on flattened (tokens, hidden)).
        let (mixed2, inject2) = self.mlp_hc.forward(&hs)?;
        let m = self
            .moe
            .forward(&mixed2.reshape((b * t, h))?)?
            .reshape((b, t, h))?;
        hs = self.inject(&hs, &m, &inject2)?;

        Ok((hs, mixed))
    }
}

/// The full Qwen4-Exp causal LM.
pub struct Qwen4Model {
    embed: Embedding,
    layers: Vec<DecoderLayer>,
    mixer: GatedResidual,
    lm_head: Linear,
    hc_count: usize,
}

impl Qwen4Model {
    pub fn new(cfg: &Qwen4TextConfig, vb: VarBuilder) -> Result<Self> {
        // The released multimodal checkpoint nests the text model under
        // `model.language_model.` (alongside `model.visual.`/`mtp.`, which we
        // never reference); the text-only reference checkpoint uses `model.`.
        let m = vb.pp("model");
        let m = if m.contains_tensor("language_model.embed_tokens.weight") {
            m.pp("language_model")
        } else {
            m
        };
        let embed = embedding(cfg.vocab_size, cfg.hidden_size, m.pp("embed_tokens"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::new(cfg, i, m.pp(format!("layers.{i}")))?);
        }
        Ok(Self {
            embed,
            layers,
            mixer: GatedResidual::new(cfg, m.pp("hyper_connection_mixer"), false)?,
            lm_head: linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?,
            hc_count: cfg.hc_count,
        })
    }

    /// Validation hook: returns the tiled embedding (wide `(B,T,hc*H)`), the
    /// per-layer wide residual streams, and the final mixer output (narrow
    /// `(B,T,H)`) — the tensors a numerical check compares against the HF
    /// reference's `hidden_states` / `last_hidden_state`.
    pub fn forward_debug(&self, input_ids: &Tensor) -> Result<(Tensor, Vec<Tensor>, Tensor)> {
        let emb = self.embed.forward(input_ids)?;
        let tiled: Vec<&Tensor> = (0..self.hc_count).map(|_| &emb).collect();
        let tiled = Tensor::cat(&tiled, D::Minus1)?;
        let mut hs = tiled.clone();
        let mut residuals = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            hs = layer.forward(&hs, input_ids)?;
            residuals.push(hs.clone());
        }
        let final_h = self.mixer.forward_mix(&hs)?;
        Ok((tiled, residuals, final_h))
    }

    /// Per-layer **last-token** residual readout for abliteration: the
    /// hyper-connection residual streams after each layer, summed over the
    /// `hc_count` streams and dropped to `(hidden,)` in f32.
    ///
    /// The residual-writers add the same hidden-size block output to every
    /// stream (scaled by a per-stream scalar), so the refusal direction lives in
    /// this hidden space. The attention block's *mixed input* is NOT a usable
    /// readout: the mixer applies a per-feature gain and a per-feature sigmoid
    /// gate before averaging the streams, so a direction estimated there does not
    /// match what the writers write (and ablating it barely moves refusals).
    pub fn last_token_readouts(&self, input_ids: &Tensor) -> Result<Vec<Tensor>> {
        let (_, seq) = input_ids.dims2()?;
        let emb = self.embed.forward(input_ids)?;
        let tiled: Vec<&Tensor> = (0..self.hc_count).map(|_| &emb).collect();
        let mut hs = Tensor::cat(&tiled, D::Minus1)?;
        let hidden = emb.dim(D::Minus1)?;
        let mut out = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            hs = layer.forward(&hs, input_ids)?;
            let last = hs
                .narrow(1, seq - 1, 1)?
                .reshape((self.hc_count, hidden))?
                .to_dtype(candle_core::DType::F32)?
                .sum(0)?;
            out.push(last);
        }
        Ok(out)
    }

    /// `input_ids`: `(B,T)` -> (`logits` `(B,T,vocab)`, per-layer wide residual
    /// streams each `(B,T,hc*H)`).
    pub fn forward(&self, input_ids: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        let emb = self.embed.forward(input_ids)?; // (B,T,H)
                                                  // Widen the residual stream by tiling the embedding hc_count times.
        let tiled: Vec<&Tensor> = (0..self.hc_count).map(|_| &emb).collect();
        let mut hs = Tensor::cat(&tiled, D::Minus1)?; // (B,T,hc*H)

        let mut residuals = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            hs = layer.forward(&hs, input_ids)?;
            residuals.push(hs.clone());
        }

        let final_h = self.mixer.forward_mix(&hs)?; // (B,T,H)
        let logits = self.lm_head.forward(&final_h)?; // (B,T,vocab)
        Ok((logits, residuals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    // Tiny two-layer model (layer 0 linear/DeltaNet, layer 1 indexed + PLE),
    // built with a VarMap so every weight is auto-created, then run end to end.
    fn cfg() -> Qwen4TextConfig {
        serde_json::from_str(
            r#"{
              "vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 2,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
              "num_experts": 4, "num_experts_per_tok": 2,
              "moe_intermediate_size": 6, "shared_expert_intermediate_size": 6,
              "full_attention_interval": 2,
              "layer_types": ["linear_attention", "indexed_attention"],
              "linear_conv_kernel_dim": 4, "linear_key_head_dim": 4,
              "linear_value_head_dim": 4, "linear_num_key_heads": 2,
              "linear_num_value_heads": 2,
              "indexer_budget": 32, "indexer_head_dim": 4, "indexer_n_heads": 2,
              "hc_count": 2, "hc_lowrank": 6, "ple_layer_ids": [2],
              "ngram_size": 3, "heads_per_ngram": 2
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn whole_model_composes_end_to_end() {
        let dev = Device::Cpu;
        let c = cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let model = Qwen4Model::new(&c, vb).unwrap();

        let ids = Tensor::from_vec(vec![1u32, 5, 2, 9, 0], (1, 5), &dev).unwrap();
        let (logits, residuals) = model.forward(&ids).unwrap();

        assert_eq!(logits.dims(), &[1, 5, c.vocab_size]);
        assert_eq!(residuals.len(), c.num_hidden_layers);
        for r in &residuals {
            assert_eq!(r.dims(), &[1, 5, c.hc_count * c.hidden_size]);
        }
        // No NaNs/inf from the composed forward.
        let flat: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        assert!(flat.iter().all(|v| v.is_finite()), "non-finite logits");
    }
}
