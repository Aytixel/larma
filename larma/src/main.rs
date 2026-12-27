mod model;
mod vulkan;

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use clap::Parser;
use gguf_rs::get_gguf_container;
use shimmytok::Tokenizer;

use crate::model::{BuildOptions, Registry, sampler::Sampler};
use crate::vulkan::Backend;

#[derive(Parser)]
#[command(about = "larma - Vulkan compute-shader LLM inference")]
struct Args {
    /// Path to the GGUF model file
    model: String,

    /// Prompt text
    #[arg(default_value = "Hello")]
    prompt: String,

    /// Maximum new tokens to generate
    #[arg(default_value = "128")]
    max_new: usize,

    /// Sampling temperature
    #[arg(default_value = "0.7")]
    temperature: f32,

    /// Batch size for prefill (number of tokens processed per forward pass)
    #[arg(long, default_value = "1")]
    batch: usize,

    /// List tensor layout and exit (without initializing Vulkan)
    #[arg(long)]
    list_tensors: bool,
}

pub fn main() -> anyhow::Result<()> {
    env_logger::try_init_from_env(
        env_logger::Env::new()
            .filter_or("LARMA_LOG", "info")
            .write_style("LARMA_LOG_STYLE"),
    )?;

    let args = Args::parse();

    // `--list-tensors` prints the model's tensor layout and exits
    // without initializing Vulkan. Useful for adapting to a new architecture.
    if args.list_tensors {
        let mut container = get_gguf_container(&args.model)?;
        let model = container.decode()?;
        for tensor in model.tensors() {
            let shape = tensor
                .shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x");
            println!(
                "{:>6} kind={:>2} shape={shape:<24} {}",
                tensor.size, tensor.kind, tensor.name
            );
        }
        return Ok(());
    }

    let gguf_filename = args.model;
    let prompt = args.prompt;
    let max_new = args.max_new;
    let temperature = args.temperature;
    let batch_size = if args.batch > 1 {
        Some(args.batch)
    } else {
        None
    };

    let devices = Backend::new()?.select_devices()?;
    let device = devices.first().context("no devices found")?;

    let mut container = get_gguf_container(&gguf_filename)?;
    let gguf_model = container.decode()?;

    log::info!("");
    log::info!("Model info:");
    log::info!(
        " - filename: {}",
        Path::new(&gguf_filename)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&gguf_filename)
    );
    log::info!(
        " - name: {}",
        gguf_model
            .metadata()
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
    );
    log::info!(
        " - arch: {}-{}",
        gguf_model.model_family(),
        gguf_model.model_parameters()
    );
    log::info!("");

    let tokenizer = Tokenizer::from_gguf_file(&gguf_filename)?;

    let options = BuildOptions {
        kv_cap: None,
        batch_size,
    };

    let registry = Registry::new();
    let mut model = registry.build(device, &gguf_filename, &gguf_model, &options)?;
    log::info!("config: {:?}", model.config());

    let prompt_tokens = tokenizer.encode(&prompt, false)?;
    log::info!("prompt: {prompt:?} -> {} tokens", prompt_tokens.len());

    let kv_cap = model.config().kv_cap;
    anyhow::ensure!(
        prompt_tokens.len() <= kv_cap,
        "prompt length {} exceeds KV capacity {kv_cap}",
        prompt_tokens.len()
    );

    let eos = tokenizer.eos_token();
    let mut sampler = Sampler::new(temperature, 0.9, 40);

    let bs = batch_size.unwrap_or(1);
    let max_total = (prompt_tokens.len() + max_new).min(kv_cap);
    let mut seq = prompt_tokens.clone();
    let mut generated = Vec::new();
    let mut prev_last_line_index: usize = 0;

    // Phase 1: batched prefill — feed the prompt through in chunks of `bs`.
    // All chunks run the trunk; only the last chunk's forward_batch computes
    // the LM head (for the first generated token).
    let prefill_start = Instant::now();
    let mut first_logits: Option<Vec<f32>> = None;
    let mut prompt_pos: usize = 0;
    while prompt_pos < prompt_tokens.len() {
        let end = (prompt_pos + bs).min(prompt_tokens.len());
        let chunk = &prompt_tokens[prompt_pos..end];
        let logits = model.forward_batch(chunk, prompt_pos as u32)?;
        if end >= prompt_tokens.len() {
            first_logits = Some(logits);
        }
        prompt_pos = end;
    }
    let prefill_elapsed = prefill_start.elapsed();
    let prefill_tps = prompt_tokens.len() as f64 / prefill_elapsed.as_secs_f64();
    log::info!(
        "prefill: {} tokens in {prefill_elapsed:.3?} ({prefill_tps:.1} tok/s, bs={bs})",
        prompt_tokens.len(),
    );

    // Phase 2: decode loop — starting from the last prompt token's position.
    let decode_start = Instant::now();
    let mut logits = first_logits.unwrap_or_default();
    let mut pos = prompt_tokens.len() as u32;
    let mut decode_tokens = 0usize;
    loop {
        if logits.is_empty() {
            break;
        }

        let next = sampler.sample(&logits);
        seq.push(next);
        generated.push(next);
        decode_tokens += 1;

        // Rebuild display text: keep all newlines as-is (they're committed),
        // and overwrite only the last line by splitting on the last newline.
        let text = prompt.clone() + &tokenizer.decode(&generated, true)?;
        let last_line = if let Some(index) = text.rfind("\n") {
            if prev_last_line_index != index {
                println!();
                prev_last_line_index = index;
            }

            &text[index + 1..]
        } else {
            text.as_str()
        };
        print!("\r{last_line}");
        std::io::stdout().flush()?;

        if next == eos {
            break;
        }

        logits = model.forward_token(next, pos)?;
        pos += 1;

        if seq.len() >= max_total {
            break;
        }
    }

    println!();

    let decode_elapsed = decode_start.elapsed();
    let decode_tps = if decode_tokens > 0 {
        decode_tokens as f64 / decode_elapsed.as_secs_f64()
    } else {
        0.0
    };
    log::info!("decode: {decode_tokens} tokens in {decode_elapsed:.3?} ({decode_tps:.1} tok/s)");

    Ok(())
}
