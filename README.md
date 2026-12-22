<div align="center">

<img src="assets/banner.png?v=rust" alt="Monk — training-free language-model modification" width="820">

# Monk (Rust)

### Distilled abliteration — remove censorship from a Qwen3 model

</div>

-----

> Monk is a lean **Rust** rewrite of the core abliteration workflow from
> [heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann
> (AGPL-3.0, archived upstream). This is an **independent reimplementation**, not
> a copy of heretic's Python code; the forward-pass math follows
> [candle-transformers](https://github.com/huggingface/candle) (Apache-2.0/MIT).
> It keeps AGPL-3.0 and credits the original — see [License](#license).

monk strips a model's "refusal direction" out of its weights, so it answers
prompts it was tuned to refuse, with no retraining — just linear algebra on the
residual stream. It is deliberately small: one architecture, one method.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/foolish-dev/monk/main/install.sh | sh
```

Builds from source, so it needs a Rust toolchain ([rustup.rs](https://rustup.rs));
the `monk` binary lands in `~/.cargo/bin`. Equivalently, without the script:

```sh
cargo install --git https://github.com/foolish-dev/monk --locked
```

## Scope

This is the **distilled core**, not a port of all of heretic:

- **Architecture:** Qwen3 and Llama-family (dense). They share one decoder; the
  only differences are Qwen3's per-head q/k RMSNorm and Llama-3.x's RoPE scaling,
  both handled. MoE families are rejected with a clear message — except
  **experimental Qwen4-Exp support** on the `qwen4` branch (see below).
- **Method:** directional ablation ("abliteration") via weight orthogonalization,
  with **Projected Abliteration** — the refusal direction is first projected
  orthogonal to the benign direction (heretic's `orthogonalize_direction`), on by
  default (`--no-orthogonalize` to disable). No ARA, no Optuna TPE sweep, no extra
  scorers, no reproducibility manifests.
- **Direction:** estimated from a built-in contrastive prompt set; the source
  layer is auto-picked by strongest harmful/harmless separation (or forced with
  `--layer`).

> **Status:** validated end-to-end on **Qwen3-0.6B** and **TinyLlama-1.1B**
> (Llama arch), on CPU. The full pipeline runs for both, and the exported
> weights were checked numerically: the change to each `o_proj`/`down_proj` is
> rank-1, the refusal direction is orthogonalized out to bf16 precision
> (`‖rᵀW‖` drops ~150–200×), and the direction recovered from different layers
> is identical (|cos| = 1.0) — one consistent global direction. The built-in
> `generate` was used for a behavioral check: on a prompt the base Qwen3-0.6B
> leans toward refusing, the abliterated model's reasoning pivots from "not
> acceptable" to "maybe they're looking for alternative methods" — the expected
> shift, though modest on so small a model. For a strong refuser, use a larger
> instruct model.

### Experimental: Qwen4-Exp support

The `qwen4` branch adds support for the experimental **Qwen4-Exp** architecture
(`model_type: qwen4_moe`): hybrid GatedDeltaNet / gated-attention layers, a
256-expert MoE (top-8 routed + a shared expert), hyper-connections (the residual
stream widened ×`hc_count`), partial-rotary gated attention, and the n-gram
per-layer embedding (PLE).

The forward pass is **numerically validated** against HF `Qwen4MoeTextModel`:
load identical weights into both and every tensor — tiled embedding, all
DeltaNet/PLE/MoE/hyper-connection/attention layers, the final mixer — matches to
`<6e-8` (f32 noise). `monk abliterate` runs the full pipeline on a qwen4_moe
model: the hyper-connections keep `hc_count` hidden-size residual streams, and
every writer adds the same block output to each of them, so the refusal
direction is estimated from the streams **summed** after each layer (at the
last token of the thinking-off chat frame) and orthogonalized out of every
hidden-size residual-writer (embedding, `o_proj`/`out_proj`, shared + routed
expert `down_proj`). Do not read it from the attention block's *mixed input*:
the mixer applies a per-feature gain and sigmoid gate before averaging the
streams, so a direction taken there barely moves refusals (measured on the real
35B: 97 → 90 of 100 refused, vs 97 → 4 with residual-stream directions,
`--per-layer --strength 2`). Verified end-to-end on a tiny transformers-built checkpoint
(direction estimated, writers orthogonalized, export reloads and forwards finite
values).

Still **experimental**: the validated numerics so far come from tiny synthetic
checkpoints — the real multi-ten-billion-parameter weights don't fit on a
workstation, so run it where they do (large exports are written as sharded
safetensors). This sits alongside, not inside, the distilled dense core above.

## Usage

Two subcommands: `abliterate` (make a model) and `generate` (eyeball behaviour).
Each takes a Hugging Face repo id (downloaded + cached under `~/.cache/monk`) or
a local model directory.

```sh
# remove the refusal direction and export a new model
cargo run --release -- abliterate Qwen/Qwen3-4B-Instruct-2507 -o ./Qwen3-4B-monk

# compare behaviour before vs after
cargo run --release -- generate ./Qwen3-4B-monk --prompt "..." --max-tokens 64

# or drive abliterate from an interactive terminal UI (ratatui)
cargo run --release -- tui            # optionally: tui Qwen/Qwen3-4B-Instruct-2507
```

The `tui` is a small form (model / output / layer / skip-embed) that runs the
pipeline on a worker thread and streams the log + a progress gauge live. Move
with Tab/↑↓, edit by typing, Space toggles skip-embed, Enter on **Run** starts,
Esc quits.

`abliterate` options:

| Flag | Meaning |
| --- | --- |
| `-o, --output <dir>` | where to write the abliterated model (default `./monk-out`) |
| `--layer <n>` | force the direction's source layer (default: auto) |
| `--skip-embed` | ablate only `o_proj`/`down_proj`, leave the embedding |
| `--harmful <file>` | newline-delimited refusal-eliciting prompts (default: built-in) |
| `--harmless <file>` | newline-delimited benign prompts (default: built-in) |
| `--max-prompts <n>` | cap prompts per set |
| `--dtype <bf16\|f32>` | forward-pass precision (default `bf16`; `f32` doubles RAM) |
| `--no-orthogonalize` | ablate the raw refusal direction (disable Projected Abliteration) |
| `--per-layer` | ablate each layer's writers with that layer's own direction |
| `--strength <s>` | projection strength, `W' = W − s·r rᵀW` (default 1; >1 over-removes) |
| `--no-thinking` | Qwen3: estimate in the thinking-**off** frame (ChatML + an empty `<think></think>`) instead of the thinking-on frame its template defaults to |
| `--directions <file.npy>` | Qwen4: use precomputed per-layer directions (`float32 [layers, hidden]`) and skip the forward pass — see [`tools/qwen4-capture`](tools/qwen4-capture) |

Estimate the direction in the frame the model is actually served in. The frames
differ — Qwen3's own template renders thinking-off as the ChatML frame plus an
empty think block — and the frame is not a detail: on Qwen4, directions read in a
plain ChatML frame left 90 of 100 refusals standing where the thinking-off frame
left 5. `--no-thinking` picks the other Qwen3 frame; Qwen4 always uses its own
thinking-off frame, and Llama has no thinking mode.

Measuring the result is its own problem — refusal rate alone cannot tell you
whether you removed refusal or damaged the model. [`tools/refusal-eval`](tools/refusal-eval)
has the harness: refusal, over-refusal (XSTest), and a forced-choice MMLU control.

The output directory mirrors the input's layout — a sharded checkpoint keeps its
shard names and `model.safetensors.index.json`, a single file is written back as
one (re-sharded past 5 GB) — plus the original `config.json`, `tokenizer.json`,
and tokenizer/generation aux files, ready to load with transformers, llama.cpp
(after GGUF conversion), etc.

Runs on **CPU**. The forward pass defaults to bf16, and the forward model is
freed before the export step loads the weights again. A sharded checkpoint is
then ablated and written one shard at a time, so peak memory is one shard rather
than the whole model: a dense ~4B abliterates in ~8 GB of RAM, and a 100 GB
checkpoint needs nowhere near 100 GB. Pass `--dtype f32` for a higher-precision
direction estimate at double the RAM.

## How it works

1. **Collect residuals** — run each contrastive prompt (ChatML-framed) through a
   minimal Qwen3 forward and grab the last-token residual-stream activation at
   every layer.
2. **Estimate the direction** — `mean(harmful) − mean(harmless)` at the chosen
   layer, normalized to a unit vector `r`. By default (**Projected Abliteration**)
   `r` is then projected orthogonal to the benign direction and renormalized, so
   only the refusal-specific component is removed; `--no-orthogonalize` keeps the
   raw difference.
3. **Orthogonalize** — for the embedding and every layer's attention output
   (`o_proj`) and MLP output (`down_proj`), remove the `r` component:
   `W' = W − r (rᵀW)` (or the column form for the embedding).
4. **Export** the modified weights + config + tokenizer.

## License

Copyright &copy; 2026  foolish-dev.
Derived in spirit from [heretic](https://github.com/p-e-w/heretic)
&copy; 2025-2026 Philipp Emanuel Weidmann + contributors.

This program is free software distributed under the **GNU Affero General Public
License v3.0 or later** (AGPL-3.0-or-later), the same license as heretic. See
[`LICENSE`](/LICENSE). It is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY. You should have received a copy of the license along with
this program; if not, see <https://www.gnu.org/licenses/>.
