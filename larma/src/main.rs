mod model;
mod vulkan;

use std::io::Write;
use std::path::Path;

use anyhow::Context;
use gguf_rs::get_gguf_container;
use shimmytok::Tokenizer;

use crate::model::{BuildOptions, Registry, sampler::Sampler};
use crate::vulkan::Backend;

pub fn main() -> anyhow::Result<()> {
    env_logger::try_init_from_env(
        env_logger::Env::new()
            .filter_or("LARMA_LOG", "info")
            .write_style("LARMA_LOG_STYLE"),
    )?;

    let mut args = std::env::args().skip(1);
    let first = args.next();

    // `--list-tensors <model.gguf>` prints the model's tensor layout and exits
    // without initializing Vulkan. Useful for adapting to a new architecture.
    if first.as_deref() == Some("--list-tensors") {
        let path = args
            .next()
            .context("usage: larma --list-tensors <model.gguf>")?;
        let mut container = get_gguf_container(&path)?;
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

    let gguf_filename =
        first.context("usage: larma <model.gguf> [prompt] [max_new] [temperature]")?;
    let prompt = args.next().unwrap_or_else(|| "Hello".to_string());
    let max_new: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(128);
    let temperature: f32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0.7);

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

    let registry = Registry::new();
    let mut model = registry.build(
        device,
        &gguf_filename,
        &gguf_model,
        &BuildOptions::default(),
    )?;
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

    let max_total = (prompt_tokens.len() + max_new).min(kv_cap);
    let mut seq = prompt_tokens.clone();
    let mut generated = Vec::new();
    let mut prev_last_line_index: usize = 0;

    for pos in 0..max_total {
        if pos >= seq.len() {
            break;
        }

        let logits = model.forward_token(seq[pos], pos as u32)?;

        // Only the last present token extends the sequence; intermediate prompt
        // tokens just populate the KV cache.
        if pos + 1 < seq.len() {
            continue;
        }

        let next = sampler.sample(&logits);
        seq.push(next);
        generated.push(next);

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
    }

    println!();

    Ok(())
}
