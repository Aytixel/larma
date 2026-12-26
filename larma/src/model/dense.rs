use anyhow::{Context, Result, ensure};
use gguf_rs::GGUFModel;
use larma_shaders::{attention as attn_kernel, rope as rope_kernel};

use crate::model::{
    BuildOptions, Config, Model, ModelBuilder,
    tensor::{find_tensor, read_tensor_raw, words_from_bytes},
};
use crate::vulkan::{Buffer, Device};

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
    cfg: Config,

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
}

impl<'a> DenseTransformer<'a> {
    fn new(
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Self> {
        let meta = model.metadata();
        let mut cfg = Config::from_metadata(meta)?;

        let tok_embd =
            find_tensor(model, "token_embd.weight").context("tensor token_embd.weight missing")?;
        ensure!(tok_embd.shape.len() == 2, "token_embd.weight must be 2D");
        cfg.hidden = tok_embd.shape[0] as usize;
        cfg.vocab = tok_embd.shape[1] as usize;
        cfg.kv_cap = options.kv_cap.unwrap_or(cfg.n_ctx.min(16384));

        let khd = cfg.n_head_kv * cfg.head_dim;
        let n_hhd = cfg.n_head * cfg.head_dim;

        let mut max_elems = 0usize;
        let mut load_linear = |name: &str, out: usize, inc: usize| -> Result<RawW> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let raw = read_tensor_raw(path, model, t)?;
            let ne = out * inc;
            max_elems = max_elems.max(ne);
            let buf = device.create_buffer_from(&words_from_bytes(&raw))?;
            Ok(RawW { buf, kind: t.kind })
        };

        let load_norm = |name: &str| -> Result<Buffer<f16>> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let len = t.shape.iter().product::<u64>() as usize;
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.create_buffer_from(&words_from_bytes(&raw))?;
            device.dequant(&buf, t.kind, len as u32, 1)
        };

        let mut attn_norm = Vec::with_capacity(cfg.n_layer);
        let mut attn_q = Vec::with_capacity(cfg.n_layer);
        let mut attn_k = Vec::with_capacity(cfg.n_layer);
        let mut attn_v = Vec::with_capacity(cfg.n_layer);
        let mut attn_o = Vec::with_capacity(cfg.n_layer);
        let mut ffn_norm = Vec::with_capacity(cfg.n_layer);
        let mut ffn_gate = Vec::with_capacity(cfg.n_layer);
        let mut ffn_up = Vec::with_capacity(cfg.n_layer);
        let mut ffn_down = Vec::with_capacity(cfg.n_layer);
        let mut kv_k = Vec::with_capacity(cfg.n_layer);
        let mut kv_v = Vec::with_capacity(cfg.n_layer);

        for l in 0..cfg.n_layer {
            attn_norm.push(load_norm(&format!("blk.{l}.attn_norm.weight"))?);
            attn_q.push(load_linear(
                &format!("blk.{l}.attn_q.weight"),
                n_hhd,
                cfg.hidden,
            )?);
            attn_k.push(load_linear(
                &format!("blk.{l}.attn_k.weight"),
                khd,
                cfg.hidden,
            )?);
            attn_v.push(load_linear(
                &format!("blk.{l}.attn_v.weight"),
                khd,
                cfg.hidden,
            )?);
            attn_o.push(load_linear(
                &format!("blk.{l}.attn_output.weight"),
                cfg.hidden,
                n_hhd,
            )?);

            ffn_norm.push(load_norm(&format!("blk.{l}.ffn_norm.weight"))?);
            ffn_gate.push(load_linear(
                &format!("blk.{l}.ffn_gate.weight"),
                cfg.intermediate,
                cfg.hidden,
            )?);
            ffn_up.push(load_linear(
                &format!("blk.{l}.ffn_up.weight"),
                cfg.intermediate,
                cfg.hidden,
            )?);
            ffn_down.push(load_linear(
                &format!("blk.{l}.ffn_down.weight"),
                cfg.hidden,
                cfg.intermediate,
            )?);

            kv_k.push(device.create_buffer(cfg.kv_cap * khd)?);
            kv_v.push(device.create_buffer(cfg.kv_cap * khd)?);
        }

        // Input embeddings (eager f16; needed every token for the gather).
        let emb_raw = read_tensor_raw(path, model, tok_embd)?;
        let emb_buf = {
            let buf = device.create_buffer_from(&words_from_bytes(&emb_raw))?;
            device.dequant(&buf, tok_embd.kind, cfg.vocab as u32, cfg.hidden as u32)?
        };
        let embeddings = emb_buf.as_slice().to_vec();

        // LM head (may be tied to the embeddings).
        let output_head = if let Some(t) = find_tensor(model, "output.weight") {
            let raw = read_tensor_raw(path, model, t)?;
            let ne = cfg.vocab * cfg.hidden;
            max_elems = max_elems.max(ne);
            let buf = device.create_buffer_from(&words_from_bytes(&raw))?;
            RawW { buf, kind: t.kind }
        } else {
            let raw = read_tensor_raw(path, model, tok_embd)?;
            let ne = cfg.vocab * cfg.hidden;
            max_elems = max_elems.max(ne);
            let buf = device.create_buffer_from(&words_from_bytes(&raw))?;
            RawW {
                buf,
                kind: tok_embd.kind,
            }
        };
        let output_norm = load_norm("output_norm.weight")?;

        let hidden = cfg.hidden;

        Ok(Self {
            device,
            cfg,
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
            x: device.create_buffer(hidden)?,
            norm: device.create_buffer(hidden)?,
        })
    }
}

impl<'a> Model for DenseTransformer<'a> {
    fn cfg(&self) -> &Config {
        &self.cfg
    }

    fn forward_token(&mut self, token: u32, pos: u32) -> Result<Vec<f16>> {
        let cfg = self.cfg.clone();
        ensure!(
            (pos as usize) < cfg.kv_cap,
            "position {pos} exceeds KV cache capacity {}",
            cfg.kv_cap
        );

        // --- Embed ---
        let start = token as usize * cfg.hidden;
        self.x
            .as_slice_mut()
            .copy_from_slice(&self.embeddings[start..start + cfg.hidden]);

        let n_hhd = cfg.n_head * cfg.head_dim;
        let khd = cfg.n_head_kv * cfg.head_dim;
        // Shared scratch for lazy weight dequantization (one weight at a time).
        let mut scratch = self.device.create_buffer(cfg.vocab * cfg.hidden)?;

        for l in 0..cfg.n_layer {
            // --- Attention path ---
            self.norm.as_slice_mut().copy_from_slice(self.x.as_slice());
            self.device.rms_norm(&mut self.norm, cfg.eps)?;

            self.device.dequant_into(
                &self.attn_q[l].buf,
                self.attn_q[l].kind,
                n_hhd as u32,
                cfg.hidden as u32,
                &mut scratch,
            )?;
            let wq = &scratch;
            let mut q = self
                .device
                .matmul_gemv(wq, &self.norm, n_hhd as u32, cfg.hidden as u32)?;
            self.device.dequant_into(
                &self.attn_k[l].buf,
                self.attn_k[l].kind,
                khd as u32,
                cfg.hidden as u32,
                &mut scratch,
            )?;
            let wk = &scratch;
            let mut k = self
                .device
                .matmul_gemv(wk, &self.norm, khd as u32, cfg.hidden as u32)?;
            self.device.dequant_into(
                &self.attn_v[l].buf,
                self.attn_v[l].kind,
                khd as u32,
                cfg.hidden as u32,
                &mut scratch,
            )?;
            let wv = &scratch;
            let v = self
                .device
                .matmul_gemv(wv, &self.norm, khd as u32, cfg.hidden as u32)?;

            self.device.rope(
                &mut q,
                &rope_kernel::Params {
                    pos,
                    n_heads: cfg.n_head as u32,
                    head_dim: cfg.head_dim as u32,
                    freq_base: cfg.freq_base,
                },
            )?;
            self.device.rope(
                &mut k,
                &rope_kernel::Params {
                    pos,
                    n_heads: cfg.n_head_kv as u32,
                    head_dim: cfg.head_dim as u32,
                    freq_base: cfg.freq_base,
                },
            )?;

            // Append this token's K/V to the layer's cache.
            {
                let base = pos as usize * khd;
                self.kv_k[l].as_slice_mut()[base..base + khd].copy_from_slice(k.as_slice());
                self.kv_v[l].as_slice_mut()[base..base + khd].copy_from_slice(v.as_slice());
            }

            let mut attn_out = self.device.create_buffer(n_hhd)?;
            self.device.attention(
                &q,
                &self.kv_k[l],
                &self.kv_v[l],
                &mut attn_out,
                &attn_kernel::Params {
                    t: pos,
                    n_head: cfg.n_head as u32,
                    n_head_kv: cfg.n_head_kv as u32,
                    head_dim: cfg.head_dim as u32,
                    scale: 1.0 / (cfg.head_dim as f32).sqrt(),
                },
            )?;

            self.device.dequant_into(
                &self.attn_o[l].buf,
                self.attn_o[l].kind,
                cfg.hidden as u32,
                n_hhd as u32,
                &mut scratch,
            )?;
            let wo = &scratch;
            let o = self
                .device
                .matmul_gemv(wo, &attn_out, cfg.hidden as u32, n_hhd as u32)?;
            self.device.add(&mut self.x, &o)?;

            // --- FFN path (SwiGLU) ---
            self.norm.as_slice_mut().copy_from_slice(self.x.as_slice());
            self.device.rms_norm(&mut self.norm, cfg.eps)?;

            self.device.dequant_into(
                &self.ffn_gate[l].buf,
                self.ffn_gate[l].kind,
                cfg.intermediate as u32,
                cfg.hidden as u32,
                &mut scratch,
            )?;
            let wg = &scratch;
            let mut gate = self.device.matmul_gemv(
                wg,
                &self.norm,
                cfg.intermediate as u32,
                cfg.hidden as u32,
            )?;
            self.device.dequant_into(
                &self.ffn_up[l].buf,
                self.ffn_up[l].kind,
                cfg.intermediate as u32,
                cfg.hidden as u32,
                &mut scratch,
            )?;
            let wu = &scratch;
            let mut up = self.device.matmul_gemv(
                wu,
                &self.norm,
                cfg.intermediate as u32,
                cfg.hidden as u32,
            )?;

            self.device.silu(&mut gate)?;
            self.device.mul(&mut up, &gate)?;

            self.device.dequant_into(
                &self.ffn_down[l].buf,
                self.ffn_down[l].kind,
                cfg.hidden as u32,
                cfg.intermediate as u32,
                &mut scratch,
            )?;
            let wd = &scratch;
            let down =
                self.device
                    .matmul_gemv(wd, &up, cfg.hidden as u32, cfg.intermediate as u32)?;
            self.device.add(&mut self.x, &down)?;
        }

        // --- Final norm + LM head ---
        self.norm.as_slice_mut().copy_from_slice(self.x.as_slice());
        self.device.rms_norm(&mut self.norm, cfg.eps)?;

        self.device.dequant_into(
            &self.output_head.buf,
            self.output_head.kind,
            cfg.vocab as u32,
            cfg.hidden as u32,
            &mut scratch,
        )?;
        let wo_head = &scratch;
        let logits =
            self.device
                .matmul_gemv(wo_head, &self.norm, cfg.vocab as u32, cfg.hidden as u32)?;

        Ok(logits.as_slice().to_vec())
    }
}
