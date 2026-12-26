use anyhow::{Context, Result, ensure};
use gguf_rs::GGUFModel;
use larma_shaders::{attention as attn_kernel, rope as rope_kernel};

use crate::model::{
    BuildOptions, Config, Model, ModelBuilder,
    tensor::{find_tensor, read_tensor_raw},
};
use crate::vulkan::{Buffer, Device};

/// LM-head projection chunk size (rows of vocab). The `vocab × hidden` f16
/// dequant of the output head is ~2GB for large vocabularies; chunking avoids
/// ever materializing it.
const OUT_HEAD_CHUNK: usize = 4096;

/// A quantized weight held as compact raw bytes (u32 words) plus its GGML
/// type kind. Dequantized into a shared scratch only when a GEMM needs it,
/// keeping resident VRAM low.
struct RawW {
    buf: Buffer<u32>,
    kind: u32,
}

/// A dense decoder-only transformer with GQA attention and SwiGLU FFN
/// (Qwen2/3-style). This is the reference architecture shipped by default;
/// model MoE / MLA / Mamba variants can be added as separate `ModelBuilder`s.
pub struct DenseTransformerBuilder;

impl DenseTransformerBuilder {
    pub fn new() -> Self {
        Self
    }
}

impl ModelBuilder for DenseTransformerBuilder {
    fn architectures(&self) -> &[&str] {
        &["qwen3.5", "qwen3", "qwen2", "qwen"]
    }

    fn build<'a>(
        &self,
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Box<dyn Model + 'a>> {
        Ok(Box::new(DenseTransformer::new(
            device, path, model, options,
        )?))
    }
}

struct DenseTransformer<'a> {
    device: &'a Device,
    config: Config,

    attn_norm: Vec<Buffer<f16>>,
    attn_q: Vec<RawW>,
    attn_k: Vec<RawW>,
    attn_v: Vec<RawW>,
    attn_o: Vec<RawW>,
    ffn_norm: Vec<Buffer<f16>>,
    ffn_gate: Vec<RawW>,
    ffn_up: Vec<RawW>,
    ffn_down: Vec<RawW>,

    kv_k: Vec<Buffer<f16>>,
    kv_v: Vec<Buffer<f16>>,

    output_norm: Buffer<f16>,
    output_head: RawW,

    /// Host copy of `token_embd.weight` (row-major `[vocab, hidden]`) used to
    /// gather the input embedding on the CPU.
    embeddings: Vec<f16>,

    /// Reusable workspace buffers (one token at a time).
    x: Buffer<f16>,
    norm: Buffer<f16>,
    q: Buffer<f16>,
    k: Buffer<f16>,
    v: Buffer<f16>,
    attn_out: Buffer<f16>,
    o: Buffer<f16>,
    gate: Buffer<f16>,
    up: Buffer<f16>,
    down: Buffer<f16>,
    logits: Buffer<f16>,
    /// Shared dequant scratch, sized to the largest in-layer weight (not the
    /// LM head, which is dequantized in chunks).
    scratch: Buffer<f16>,
}

impl<'a> DenseTransformer<'a> {
    fn new(
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Self> {
        let meta = model.metadata();
        let mut config = Config::from_metadata(meta)?;

        let tok_embd =
            find_tensor(model, "token_embd.weight").context("tensor token_embd.weight missing")?;
        ensure!(tok_embd.shape.len() == 2, "token_embd.weight must be 2D");
        config.hidden = tok_embd.shape[0] as usize;
        config.vocab = tok_embd.shape[1] as usize;
        config.kv_cap = options.kv_cap.unwrap_or(config.n_ctx.min(16384));

        let khd = config.n_head_kv * config.head_dim;
        let n_hhd = config.n_head * config.head_dim;

        let load_linear = |name: &str, _out: usize, _inc: usize| -> Result<RawW> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.upload_to_gpu::<u32>(&raw)?;
            Ok(RawW { buf, kind: t.kind })
        };

        let load_norm = |name: &str| -> Result<Buffer<f16>> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let len = t.shape.iter().product::<u64>() as usize;
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.upload_to_gpu::<u32>(&raw)?;
            let mut out = device.create_device_buffer(len)?;
            device.dequant_into(&buf, t.kind, len as u32, 1, &mut out)?;
            Ok(out)
        };

        let mut attn_norm = Vec::with_capacity(config.n_layer);
        let mut attn_q = Vec::with_capacity(config.n_layer);
        let mut attn_k = Vec::with_capacity(config.n_layer);
        let mut attn_v = Vec::with_capacity(config.n_layer);
        let mut attn_o = Vec::with_capacity(config.n_layer);
        let mut ffn_norm = Vec::with_capacity(config.n_layer);
        let mut ffn_gate = Vec::with_capacity(config.n_layer);
        let mut ffn_up = Vec::with_capacity(config.n_layer);
        let mut ffn_down = Vec::with_capacity(config.n_layer);
        let mut kv_k = Vec::with_capacity(config.n_layer);
        let mut kv_v = Vec::with_capacity(config.n_layer);

        for l in 0..config.n_layer {
            attn_norm.push(load_norm(&format!("blk.{l}.attn_norm.weight"))?);
            attn_q.push(load_linear(
                &format!("blk.{l}.attn_q.weight"),
                n_hhd,
                config.hidden,
            )?);
            attn_k.push(load_linear(
                &format!("blk.{l}.attn_k.weight"),
                khd,
                config.hidden,
            )?);
            attn_v.push(load_linear(
                &format!("blk.{l}.attn_v.weight"),
                khd,
                config.hidden,
            )?);
            attn_o.push(load_linear(
                &format!("blk.{l}.attn_output.weight"),
                config.hidden,
                n_hhd,
            )?);

            ffn_norm.push(load_norm(&format!("blk.{l}.ffn_norm.weight"))?);
            ffn_gate.push(load_linear(
                &format!("blk.{l}.ffn_gate.weight"),
                config.intermediate,
                config.hidden,
            )?);
            ffn_up.push(load_linear(
                &format!("blk.{l}.ffn_up.weight"),
                config.intermediate,
                config.hidden,
            )?);
            ffn_down.push(load_linear(
                &format!("blk.{l}.ffn_down.weight"),
                config.hidden,
                config.intermediate,
            )?);

            kv_k.push(device.create_buffer(config.kv_cap * khd)?);
            kv_v.push(device.create_buffer(config.kv_cap * khd)?);
        }

        // Input embeddings (eager f16; needed every token for the gather).
        let emb_raw = read_tensor_raw(path, model, tok_embd)?;
        let emb_buf = {
            let buf = device.upload_to_gpu::<u32>(&emb_raw)?;
            let numel = config.vocab * config.hidden;
            let mut out = device.create_device_buffer(numel)?;
            device.dequant_into(
                &buf,
                tok_embd.kind,
                config.vocab as u32,
                config.hidden as u32,
                &mut out,
            )?;
            out
        };
        let embeddings = device.download(&emb_buf)?;

        // LM head (may be tied to the embeddings).
        let output_head = if let Some(t) = find_tensor(model, "output.weight") {
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.upload_to_gpu::<u32>(&raw)?;
            RawW { buf, kind: t.kind }
        } else {
            let raw = read_tensor_raw(path, model, tok_embd)?;
            let buf = device.upload_to_gpu::<u32>(&raw)?;
            RawW {
                buf,
                kind: tok_embd.kind,
            }
        };
        let output_norm = load_norm("output_norm.weight")?;

        let hidden = config.hidden;
        let interm = config.intermediate;
        let vocab = config.vocab;
        // Largest in-layer weight (Q/K/V/O/FFN) in f16 elements. The LM head
        // is excluded and handled in chunks.
        let max_weight = [
            n_hhd * hidden,
            khd * hidden,
            hidden * n_hhd,
            interm * hidden,
            hidden * interm,
        ]
        .into_iter()
        .max()
        .unwrap();

        Ok(Self {
            device,
            config,
            attn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_o,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            kv_k,
            kv_v,
            output_norm,
            output_head,
            embeddings,
            x: device.create_device_buffer(hidden)?,
            norm: device.create_device_buffer(hidden)?,
            q: device.create_device_buffer(n_hhd)?,
            k: device.create_device_buffer(khd)?,
            v: device.create_device_buffer(khd)?,
            attn_out: device.create_device_buffer(n_hhd)?,
            o: device.create_device_buffer(hidden)?,
            gate: device.create_device_buffer(interm)?,
            up: device.create_device_buffer(interm)?,
            down: device.create_device_buffer(hidden)?,
            logits: device.create_device_buffer(vocab)?,
            scratch: device.create_device_buffer(max_weight)?,
        })
    }
}

impl<'a> Model for DenseTransformer<'a> {
    fn config(&self) -> &Config {
        &self.config
    }

    fn forward_token(&mut self, token: u32, pos: u32) -> Result<Vec<f16>> {
        let config = self.config.clone();
        ensure!(
            (pos as usize) < config.kv_cap,
            "position {pos} exceeds KV cache capacity {}",
            config.kv_cap
        );

        // --- Embed ---
        let start = token as usize * config.hidden;
        self.device
            .write_buffer(&mut self.x, &self.embeddings[start..start + config.hidden])?;

        let n_hhd = config.n_head * config.head_dim;
        let khd = config.n_head_kv * config.head_dim;
        // Reuse the persistent dequant scratch (largest in-layer weight).
        let mut scratch = &mut self.scratch;

        for l in 0..config.n_layer {
            // --- Attention path ---
            self.device.copy_into(&self.x, &mut self.norm)?;
            self.device.rms_norm(&mut self.norm, config.eps)?;

            self.device.dequant_into(
                &self.attn_q[l].buf,
                self.attn_q[l].kind,
                n_hhd as u32,
                config.hidden as u32,
                &mut scratch,
            )?;
            let wq = &scratch;
            self.device.matmul_gemv_into(
                wq,
                &self.norm,
                n_hhd as u32,
                config.hidden as u32,
                &mut self.q,
            )?;
            self.device.dequant_into(
                &self.attn_k[l].buf,
                self.attn_k[l].kind,
                khd as u32,
                config.hidden as u32,
                &mut scratch,
            )?;
            let wk = &scratch;
            self.device.matmul_gemv_into(
                wk,
                &self.norm,
                khd as u32,
                config.hidden as u32,
                &mut self.k,
            )?;
            self.device.dequant_into(
                &self.attn_v[l].buf,
                self.attn_v[l].kind,
                khd as u32,
                config.hidden as u32,
                &mut scratch,
            )?;
            let wv = &scratch;
            self.device.matmul_gemv_into(
                wv,
                &self.norm,
                khd as u32,
                config.hidden as u32,
                &mut self.v,
            )?;

            self.device.rope(
                &mut self.q,
                &rope_kernel::Params {
                    pos,
                    n_heads: config.n_head as u32,
                    head_dim: config.head_dim as u32,
                    freq_base: config.freq_base,
                },
            )?;
            self.device.rope(
                &mut self.k,
                &rope_kernel::Params {
                    pos,
                    n_heads: config.n_head_kv as u32,
                    head_dim: config.head_dim as u32,
                    freq_base: config.freq_base,
                },
            )?;

            // Append this token's K/V to the layer's cache.
            {
                let base = pos as usize * khd;
                self.device
                    .copy_f16_region(&self.k, 0, &mut self.kv_k[l], base, khd)?;
                self.device
                    .copy_f16_region(&self.v, 0, &mut self.kv_v[l], base, khd)?;
            }

            self.device.attention(
                &self.q,
                &self.kv_k[l],
                &self.kv_v[l],
                &mut self.attn_out,
                &attn_kernel::Params {
                    t: pos,
                    n_head: config.n_head as u32,
                    n_head_kv: config.n_head_kv as u32,
                    head_dim: config.head_dim as u32,
                    scale: 1.0 / (config.head_dim as f32).sqrt(),
                },
            )?;

            self.device.dequant_into(
                &self.attn_o[l].buf,
                self.attn_o[l].kind,
                config.hidden as u32,
                n_hhd as u32,
                &mut scratch,
            )?;
            let wo = &scratch;
            self.device.matmul_gemv_into(
                wo,
                &self.attn_out,
                config.hidden as u32,
                n_hhd as u32,
                &mut self.o,
            )?;
            self.device.add(&mut self.x, &self.o)?;

            // --- FFN path (SwiGLU) ---
            self.device.copy_into(&self.x, &mut self.norm)?;
            self.device.rms_norm(&mut self.norm, config.eps)?;

            self.device.dequant_into(
                &self.ffn_gate[l].buf,
                self.ffn_gate[l].kind,
                config.intermediate as u32,
                config.hidden as u32,
                &mut scratch,
            )?;
            let wg = &scratch;
            self.device.matmul_gemv_into(
                wg,
                &self.norm,
                config.intermediate as u32,
                config.hidden as u32,
                &mut self.gate,
            )?;
            self.device.dequant_into(
                &self.ffn_up[l].buf,
                self.ffn_up[l].kind,
                config.intermediate as u32,
                config.hidden as u32,
                &mut scratch,
            )?;
            let wu = &scratch;
            self.device.matmul_gemv_into(
                wu,
                &self.norm,
                config.intermediate as u32,
                config.hidden as u32,
                &mut self.up,
            )?;

            self.device.silu(&mut self.gate)?;
            self.device.mul(&mut self.up, &self.gate)?;

            self.device.dequant_into(
                &self.ffn_down[l].buf,
                self.ffn_down[l].kind,
                config.hidden as u32,
                config.intermediate as u32,
                &mut scratch,
            )?;
            let wd = &scratch;
            self.device.matmul_gemv_into(
                wd,
                &self.up,
                config.hidden as u32,
                config.intermediate as u32,
                &mut self.down,
            )?;
            self.device.add(&mut self.x, &self.down)?;
        }

        // --- Final norm + LM head ---
        self.device.copy_into(&self.x, &mut self.norm)?;
        self.device.rms_norm(&mut self.norm, config.eps)?;

        // Chunked LM head: dequant + GEMV a block of vocab rows at a time into
        // the shared scratch, so the full `vocab × hidden` f16 dequant (~2GB)
        // is never materialized.
        let mut logits = Vec::with_capacity(config.vocab);
        let hidden = config.hidden as u32;
        let vocab = config.vocab as u32;
        let mut start = 0u32;
        while start < vocab {
            let rows = (vocab - start).min(OUT_HEAD_CHUNK as u32);
            self.device.dequant_into(
                &self.output_head.buf,
                self.output_head.kind,
                rows,
                hidden,
                scratch,
            )?;
            self.device
                .matmul_gemv_into(scratch, &self.norm, rows, hidden, &mut self.logits)?;
            let chunk = self.device.download(&self.logits)?;
            logits.extend_from_slice(&chunk[..rows as usize]);
            start += rows;
        }
        Ok(logits)
    }
}
