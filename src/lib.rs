// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026  foolish-dev
//! monk — a distilled Rust abliteration tool.
//!
//! Removes the "refusal direction" from a Qwen3 model by orthogonalizing it out
//! of every residual-stream-writing weight. An independent Rust rewrite of the
//! core workflow of heretic (https://github.com/p-e-w/heretic, AGPL-3.0).

pub mod ablate;
pub mod config;
pub mod direction;
pub mod hub;
pub mod model;
pub mod prompts;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "monk",
    about = "Distilled Rust abliteration — remove censorship from a Qwen3 model"
)]
struct Args {
    /// Model to process: a local directory or a Hugging Face repo id
    /// (e.g. `Qwen/Qwen3-4B-Instruct-2507`).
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
}

fn load_prompts(file: &Option<PathBuf>, builtin: &[&str], cap: Option<usize>) -> Result<Vec<String>> {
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

pub fn run() -> Result<()> {
    let args = Args::parse();

    eprintln!("· resolving {}", args.model);
    let files = hub::resolve(&args.model)?;

    let cfg = config::Config::load(&files.config)?;
    let arch = cfg.arch()?;
    if arch != config::Arch::Qwen3 {
        anyhow::bail!("{arch:?} is recognised but not yet implemented; monk supports Qwen3 today");
    }
    eprintln!(
        "· Qwen3: {} layers, hidden {}, {} weight file(s)",
        cfg.num_hidden_layers,
        cfg.hidden_size,
        files.weights.len()
    );

    let tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer)
        .map_err(|e| anyhow::anyhow!("loading tokenizer: {e}"))?;

    let device = Device::Cpu;
    // Run the forward pass in f32 on CPU for numerical stability.
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&files.weights, DType::F32, &device)
            .context("mmapping weights for the forward pass")?
    };
    let model = model::qwen3::Model::load(&cfg, vb)?;

    let harmful = load_prompts(&args.harmful, prompts::HARMFUL, args.max_prompts)?;
    let harmless = load_prompts(&args.harmless, prompts::HARMLESS, args.max_prompts)?;
    eprintln!(
        "· estimating refusal direction from {} harmful / {} harmless prompts",
        harmful.len(),
        harmless.len()
    );

    let (layer, dir) = direction::estimate(&model, &tokenizer, &harmful, &harmless, args.layer)?;
    eprintln!("· refusal direction taken from layer {layer}");

    eprintln!("· ablating and exporting to {}", args.output.display());
    let report = ablate::run(
        &files.weights,
        &dir,
        &cfg,
        args.skip_embed,
        &args.output,
        &files.config,
        &files.tokenizer,
        &files.aux,
    )?;

    println!(
        "monk: abliterated {} weight tensors (direction from layer {layer}); wrote {}",
        report.modified.len(),
        report.output.display()
    );
    Ok(())
}
