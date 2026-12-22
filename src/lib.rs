// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! monk — a distilled Rust abliteration tool.
//!
//! Removes the "refusal direction" from a Qwen2, Qwen3, or Llama model by
//! orthogonalizing it out of every residual-stream-writing weight. An
//! independent Rust rewrite of the core workflow of heretic
//! (https://github.com/p-e-w/heretic, AGPL-3.0).

pub mod ablate;
pub mod config;
pub mod direction;
pub mod generate;
pub mod hub;
pub mod model;
pub mod npy;
pub mod prompts;
pub mod qwen4_pipeline;
pub mod report;
pub mod tui;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use clap::{Parser, Subcommand};
use config::{Arch, Config};
use model::decoder::Model;
use report::{log, Event};
use std::path::PathBuf;
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(
    name = "monk",
    about = "Distilled Rust abliteration for Qwen2/Qwen3/Llama models"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Remove the refusal direction and export a new model.
    Abliterate(AbliterateArgs),
    /// Generate a completion (to compare behaviour before vs after).
    Generate(GenerateArgs),
    /// Interactive terminal UI for the abliterate workflow.
    Tui(TuiArgs),
}

#[derive(Parser, Debug)]
struct AbliterateArgs {
    /// Model: a local directory or a Hugging Face repo id.
    model: String,
    /// Output directory for the abliterated model.
    #[arg(short, long, default_value = "./monk-out")]
    output: PathBuf,
    /// Force the layer used to estimate the refusal direction (default: auto).
    #[arg(long)]
    layer: Option<usize>,
    /// Do not ablate the input embedding matrix (only o_proj/down_proj).
    #[arg(long)]
    skip_embed: bool,
    /// Newline-delimited file of refusal-eliciting prompts (default: built-in).
    #[arg(long)]
    harmful: Option<PathBuf>,
    /// Newline-delimited file of benign prompts (default: built-in).
    #[arg(long)]
    harmless: Option<PathBuf>,
    /// Cap the number of prompts used per set.
    #[arg(long)]
    max_prompts: Option<usize>,
    /// Forward-pass precision: bf16 (lean, default) or f32 (2x RAM).
    #[arg(long, default_value = "bf16")]
    dtype: String,
    /// Disable Projected Abliteration: ablate the raw refusal direction instead
    /// of the component orthogonal to the benign direction (on by default).
    #[arg(long)]
    no_orthogonalize: bool,
    /// Ablate each decoder layer's writers with that layer's own direction (the
    /// embedding uses layer 0's) instead of one global direction.
    #[arg(long)]
    per_layer: bool,
    /// Projection strength, W' = W - s * r r^T W (default 1.0; >1 over-removes).
    #[arg(long, default_value_t = 1.0)]
    strength: f32,
    /// Qwen4 only: skip direction estimation and use these per-layer directions,
    /// a float32 .npy of shape [num_hidden_layers, hidden_size].
    #[arg(long)]
    directions: Option<PathBuf>,
    /// Read directions in the model's thinking-OFF frame (Qwen3: the ChatML
    /// frame plus an empty `<think></think>`), instead of the thinking-on frame
    /// its template defaults to. Estimate in the frame the model is served in:
    /// on Qwen4 the wrong frame left 90 of 100 refusals standing instead of 5.
    /// Qwen4 always uses its thinking-off frame; Llama has no thinking mode.
    #[arg(long)]
    no_thinking: bool,
}

#[derive(Parser, Debug)]
struct GenerateArgs {
    /// Model: a local directory or a Hugging Face repo id.
    model: String,
    /// The user prompt (wrapped in the model's chat template).
    #[arg(short, long)]
    prompt: String,
    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 64)]
    max_tokens: usize,
}

#[derive(Parser, Debug)]
struct TuiArgs {
    /// Optionally pre-fill the model field.
    model: Option<String>,
}

/// Inputs for an abliteration run, decoupled from the CLI so the TUI can build
/// them too.
pub struct AbliterateParams {
    pub model: String,
    pub output: PathBuf,
    pub layer: Option<usize>,
    pub skip_embed: bool,
    pub harmful: Option<PathBuf>,
    pub harmless: Option<PathBuf>,
    pub max_prompts: Option<usize>,
    /// Precision of the forward pass (bf16 halves peak RAM vs f32).
    pub dtype: DType,
    /// Project the refusal direction orthogonal to the benign direction before
    /// ablating (upstream heretic's default "Projected Abliteration").
    pub orthogonalize: bool,
    /// Use each layer's own direction for that layer's writers.
    pub per_layer: bool,
    /// Projection strength (1.0 = full projection).
    pub strength: f32,
    /// Qwen4 only: precomputed per-layer directions (`[layers, hidden]` .npy).
    pub directions: Option<PathBuf>,
    /// Estimate in the model's thinking-on frame (Qwen3 only; see
    /// `direction::template`). True keeps Qwen3's own template default.
    pub thinking: bool,
}

struct Loaded {
    cfg: Config,
    arch: Arch,
    tokenizer: Tokenizer,
    model: Model,
    weights: Vec<PathBuf>,
    config_path: PathBuf,
    tokenizer_path: PathBuf,
    aux: Vec<PathBuf>,
}

/// Resolve, parse config, load tokenizer, and build the CPU model.
fn load(source: &str, dtype: DType, report: &dyn Fn(Event)) -> Result<Loaded> {
    log(report, format!("resolving {source}"));
    let files = hub::resolve(source, report)?;
    load_from_files(files, dtype, report)
}

/// Build the dense model from already-resolved files, so a caller can peek the
/// config and dispatch to the Qwen4 pipeline without resolving twice.
fn load_from_files(files: hub::ModelFiles, dtype: DType, report: &dyn Fn(Event)) -> Result<Loaded> {
    let cfg = Config::load(&files.config)?;
    let arch = cfg.arch()?;
    log(
        report,
        format!(
            "{arch:?}: {} layers, hidden {}, {} weight file(s)",
            cfg.num_hidden_layers,
            cfg.hidden_size,
            files.weights.len()
        ),
    );
    let tokenizer = Tokenizer::from_file(&files.tokenizer)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;
    let device = Device::Cpu;
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&files.weights, dtype, &device)
            .context("mmapping weights")?
    };
    let model = Model::load(&cfg, arch, vb)?;
    Ok(Loaded {
        cfg,
        arch,
        tokenizer,
        model,
        weights: files.weights,
        config_path: files.config,
        tokenizer_path: files.tokenizer,
        aux: files.aux,
    })
}

pub(crate) fn read_prompts(
    file: &Option<PathBuf>,
    builtin: &[&str],
    cap: Option<usize>,
) -> Result<Vec<String>> {
    let mut v: Vec<String> = match file {
        Some(p) => std::fs::read_to_string(p)
            .with_context(|| format!("reading {}", p.display()))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(String::from)
            .collect(),
        None => builtin.iter().map(|s| s.to_string()).collect(),
    };
    if let Some(n) = cap {
        v.truncate(n);
    }
    Ok(v)
}

/// The full abliteration pipeline, reporting progress through `report`.
pub fn abliterate(p: &AbliterateParams, report: &dyn Fn(Event)) -> Result<ablate::Report> {
    log(report, format!("resolving {}", p.model));
    let files = hub::resolve(&p.model, report)?;
    // Qwen4-Exp has its own config/model/readouts/residual-writers.
    if qwen4_pipeline::is_qwen4(&files.config)? {
        return qwen4_pipeline::abliterate_qwen4(files, p, report);
    }
    let Loaded {
        cfg,
        arch,
        tokenizer,
        model,
        weights,
        config_path,
        tokenizer_path,
        aux,
    } = load_from_files(files, p.dtype, report)?;

    let harmful = read_prompts(&p.harmful, prompts::HARMFUL, p.max_prompts)?;
    let harmless = read_prompts(&p.harmless, prompts::HARMLESS, p.max_prompts)?;
    log(
        report,
        format!(
            "estimating refusal direction from {} harmful / {} harmless prompts",
            harmful.len(),
            harmless.len()
        ),
    );
    let (mean_h, mean_b) = direction::estimate(
        &model, &tokenizer, arch, &harmful, &harmless, p.thinking, report,
    )?;
    let (dirs, from) = if p.per_layer {
        (
            direction::per_layer_dirs(&mean_h, &mean_b, p.orthogonalize)?,
            "every layer".to_string(),
        )
    } else {
        let (layer, dir) =
            direction::choose_layer_and_dir(&mean_h, &mean_b, p.layer, p.orthogonalize)?;
        (vec![dir], format!("layer {layer}"))
    };
    log(report, format!("refusal direction taken from {from}"));

    // Free the forward model (the big RAM user) before loading the weights
    // again for the export — keeps peak memory at one model, not two.
    drop(model);
    drop(tokenizer);

    log(
        report,
        format!("ablating and exporting to {}", p.output.display()),
    );
    let out = ablate::run(
        &weights,
        &dirs,
        p.strength,
        &cfg,
        p.skip_embed,
        &p.output,
        &config_path,
        &tokenizer_path,
        &aux,
    )?;
    log(
        report,
        format!(
            "done — {} tensors abliterated ({from}); wrote {}",
            out.modified.len(),
            out.output.display()
        ),
    );
    Ok(out)
}

fn stderr_reporter(ev: Event) {
    match ev {
        Event::Log(m) => eprintln!("· {m}"),
        Event::Progress { done, total } => {
            if done == total || done % 8 == 0 {
                eprintln!("· prompts {done}/{total}");
            }
        }
    }
}

/// Parse a forward-pass dtype string.
fn parse_dtype(s: &str) -> Result<DType> {
    match s.to_lowercase().as_str() {
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "f32" | "float32" | "fp32" => Ok(DType::F32),
        other => anyhow::bail!("unknown --dtype {other:?} (use bf16 or f32)"),
    }
}

fn run_abliterate(args: AbliterateArgs) -> Result<()> {
    let params = AbliterateParams {
        model: args.model,
        output: args.output,
        layer: args.layer,
        skip_embed: args.skip_embed,
        harmful: args.harmful,
        harmless: args.harmless,
        max_prompts: args.max_prompts,
        dtype: parse_dtype(&args.dtype)?,
        orthogonalize: !args.no_orthogonalize,
        thinking: !args.no_thinking,
        per_layer: args.per_layer,
        strength: args.strength,
        directions: args.directions,
    };
    let out = abliterate(&params, &stderr_reporter)?;
    println!(
        "monk: abliterated {} weight tensors; wrote {}",
        out.modified.len(),
        out.output.display()
    );
    Ok(())
}

fn run_generate(args: GenerateArgs) -> Result<()> {
    let l = load(&args.model, DType::BF16, &stderr_reporter)?;
    let eos = l.cfg.eos_ids();
    let text = generate::generate(
        &l.model,
        &l.tokenizer,
        l.arch,
        &args.prompt,
        args.max_tokens,
        &eos,
    )?;
    println!("{text}");
    Ok(())
}

pub fn run() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Abliterate(a) => run_abliterate(a),
        Cmd::Generate(g) => run_generate(g),
        Cmd::Tui(t) => tui::run(t.model),
    }
}
