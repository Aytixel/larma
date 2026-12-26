//! Qwen3.5 ("qwen35") hybrid engine — gated full attention + gated delta-net
//! linear attention (SSM-style), with auxiliary MTP heads ignored.
//!
//! This is a faithful transcription of llama.cpp's `models/qwen35.cpp` and
//! `ggml_compute_forward_gated_delta_net` math. The matrix-heavy projections,
//! RMSNorm and full attention run on the GPU (reusing `Device`); the recurrent
//! delta-net core (conv1d, L2 norms, recurrence, gated norm) runs on the host
//! because it is per-token state recurrence and matches the reference 1:1.

use std::collections::VecDeque;

use anyhow::{Context, Result, ensure};
use gguf_rs::GGUFModel;
use larma_shaders::attention as attn_kernel;
use serde_json::Value;

use crate::model::{
    BuildOptions, Config, Model, ModelBuilder,
    tensor::{find_tensor, read_tensor_raw},
};
use crate::vulkan::{Buffer, Device};

// ---------------------------------------------------------------------------
// Host math helpers (reference semantics)
// ---------------------------------------------------------------------------

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
}

/// `x / sqrt(mean(x^2) + eps)` (RMSNorm without a learned weight).
fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let rms = (mean_sq + eps).sqrt();
    x.iter().map(|v| v / rms).collect()
}

/// `x / sqrt(mean(x^2) + eps) * w` (weighted RMSNorm).
fn rms_norm_weighted(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let rms = (mean_sq + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a / rms * b).collect()
}

/// `x / sqrt(sum(x^2) + eps)` (llama.cpp `build_gdn_l2_norm`).
fn l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let norm = (sum_sq + eps).sqrt();
    x.iter().map(|v| v / norm).collect()
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct HybridConfig {
    arch: String,
    n_layer: usize,
    hidden: usize,
    intermediate: usize,
    // full-attention blocks
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    // SSM (gated delta-net) blocks
    d_conv: usize,
    // derived
    key_dim: usize,     // d_state * n_group
    value_dim: usize,   // d_inner
    head_k_dim: usize,  // d_state
    head_v_dim: usize,  // d_inner / dt_rank
    num_k_heads: usize, // n_group
    num_v_heads: usize, // dt_rank
    conv_channels: usize,
    eps: f32,
    freq_base: f32,
    vocab: usize,
    kv_cap: usize,
}

impl HybridConfig {
    fn from_metadata(meta: &std::collections::BTreeMap<String, Value>) -> Result<Self> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .context("missing general.architecture")?
            .to_string();

        let u = |key: &str| meta.get(&format!("{arch}.{key}")).and_then(|v| v.as_u64());
        let f = |key: &str| meta.get(&format!("{arch}.{key}")).and_then(|v| v.as_f64());

        let n_layer = u("block_count").context("block_count")? as usize;
        let hidden = u("embedding_length").context("embedding_length")? as usize;
        let intermediate = u("feed_forward_length").context("feed_forward_length")? as usize;
        let n_head = u("attention.head_count").context("attention.head_count")? as usize;
        let n_head_kv = u("attention.head_count_kv").unwrap_or(n_head as u64) as usize;
        let head_dim = u("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(hidden / n_head);

        let d_inner = u("ssm.inner_size").context("ssm.inner_size")? as usize;
        let d_state = u("ssm.state_size").context("ssm.state_size")? as usize;
        let dt_rank = u("ssm.time_step_rank").context("ssm.time_step_rank")? as usize;
        let n_group = u("ssm.group_count").context("ssm.group_count")? as usize;
        let d_conv = u("ssm.conv_kernel").context("ssm.conv_kernel")? as usize;

        let eps = f("attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        let freq_base = f("rope.freq_base").unwrap_or(1_000_000.0) as f32;

        let key_dim = d_state * n_group;
        let value_dim = d_inner;
        let head_v_dim = d_inner / dt_rank;
        let conv_channels = d_inner + 2 * key_dim;

        ensure!(
            d_inner % dt_rank == 0,
            "ssm.inner_size not divisible by time_step_rank"
        );
        ensure!(
            value_dim % head_v_dim == 0,
            "value_dim not divisible by head_v_dim"
        );

        Ok(Self {
            arch,
            n_layer,
            hidden,
            intermediate,
            n_head,
            n_head_kv,
            head_dim,
            d_conv,
            key_dim,
            value_dim,
            head_k_dim: d_state,
            head_v_dim,
            num_k_heads: n_group,
            num_v_heads: dt_rank,
            conv_channels,
            eps,
            freq_base,
            vocab: 0,
            kv_cap: 0,
        })
    }

    /// Whether layer `il` is a recurrent (linear-attention) layer.
    fn is_recr(&self, il: usize) -> bool {
        // llama.cpp default (full_attn_interval = 4): layers with
        // (il + 1) % 4 == 0 are full attention.
        (il + 1) % 4 != 0
    }
}

/// A quantized weight held as compact raw bytes (u32 words) plus its GGML
/// type kind. Dequantized into a transient f16 buffer only when a GEMM needs
/// it, so resident VRAM stays low.
struct RawW {
    buf: Buffer<u32>,
    kind: u32,
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

pub struct HybridTransformerBuilder;

impl HybridTransformerBuilder {
    pub fn new() -> Self {
        Self
    }
}

impl ModelBuilder for HybridTransformerBuilder {
    fn architectures(&self) -> &[&str] {
        &["qwen35"]
    }

    fn build<'a>(
        &self,
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Box<dyn Model + 'a>> {
        Ok(Box::new(HybridTransformer::new(
            device, path, model, options,
        )?))
    }
}

// ---------------------------------------------------------------------------
// Transformer
// ---------------------------------------------------------------------------

struct HybridTransformer<'a> {
    device: &'a Device,
    cfg: HybridConfig,
    base_cfg: Config,

    attn_norm: Vec<Vec<f32>>,
    post_norm: Vec<Vec<f32>>,
    ffn_gate: Vec<RawW>,
    ffn_up: Vec<RawW>,
    ffn_down: Vec<RawW>,

    // full-attention layers
    attn_q: Vec<Option<RawW>>,
    attn_k: Vec<Option<RawW>>,
    attn_v: Vec<Option<RawW>>,
    attn_o: Vec<Option<RawW>>,
    attn_q_norm: Vec<Option<Vec<f32>>>,
    attn_k_norm: Vec<Option<Vec<f32>>>,
    kv_k: Vec<Option<Buffer<f16>>>,
    kv_v: Vec<Option<Buffer<f16>>>,

    // recurrent (gated delta-net) layers
    wqkv: Vec<Option<RawW>>,
    wgate: Vec<Option<RawW>>,
    ssm_conv1d: Vec<Option<Buffer<f16>>>,
    ssm_beta: Vec<Option<RawW>>,
    ssm_alpha: Vec<Option<RawW>>,
    ssm_norm: Vec<Option<Vec<f32>>>,
    ssm_out: Vec<Option<RawW>>,
    ssm_dt_bias: Vec<Option<Vec<f32>>>,
    ssm_a: Vec<Option<Vec<f32>>>,

    // host recurrent state
    conv_hist: Vec<Option<VecDeque<Vec<f32>>>>,
    ssm_state: Vec<Option<Vec<f32>>>,

    output_norm: Vec<f32>,
    output_head: RawW,
    emb_raw: Buffer<u32>,
    emb_kind: u32,
}

impl<'a> HybridTransformer<'a> {
    fn new(
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Self> {
        let meta = model.metadata();
        let mut cfg = HybridConfig::from_metadata(meta)?;

        // MTP (multi-token-prediction) blocks carry `nextn.*` tensors and are
        // auxiliary; they are not part of the main trunk. Exclude them so we
        // don't try to load their (often absent) trunk weights.
        fn block_index(name: &str) -> Option<usize> {
            let rest = name.strip_prefix("blk.")?;
            let num = rest.split('.').next()?;
            num.parse().ok()
        }
        let mtp_blocks: std::collections::HashSet<usize> = model
            .tensors()
            .iter()
            .filter(|t| t.name.contains(".nextn."))
            .filter_map(|t| block_index(&t.name))
            .collect();
        if !mtp_blocks.is_empty() {
            cfg.n_layer -= mtp_blocks.len();
        }

        let tok_embd =
            find_tensor(model, "token_embd.weight").context("token_embd.weight missing")?;
        ensure!(tok_embd.shape.len() == 2, "token_embd.weight must be 2D");
        cfg.hidden = tok_embd.shape[0] as usize;
        cfg.vocab = tok_embd.shape[1] as usize;
        cfg.kv_cap = options.kv_cap.unwrap_or(16384);

        let n_headkhd = cfg.n_head * cfg.head_dim;
        let n_kvkhd = cfg.n_head_kv * cfg.head_dim;
        let qkv_out = cfg.key_dim * 2 + cfg.value_dim;

        let load_linear = |name: &str, out: usize, inc: usize| -> Result<RawW> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.create_buffer_from_bytes(&raw)?;
            Ok(RawW { buf, kind: t.kind })
        };
        let load_f32 = |name: &str| -> Result<Vec<f32>> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let raw = read_tensor_raw(path, model, t)?;
            // Fast path: F32 (kind 0) weights are already stored host-side, so
            // there is no need to round-trip them through the GPU (upload +
            // dequant + download) just to land back on the host.
            if t.kind == 0 {
                let mut out = Vec::with_capacity(raw.len() / 4);
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                return Ok(out);
            }
            let len = t.shape.iter().product::<u64>() as usize;
            let buf = device.create_buffer_from_bytes(&raw)?;
            let f16v = device.dequant(&buf, t.kind, len as u32, 1)?;
            Ok(f16v.as_slice().iter().map(|&v| v as f32).collect())
        };
        // conv1d weight: [d_conv, conv_channels] row-major. The GPU dequant
        // produces [channels, d_conv]; transpose here.
        let load_conv = |name: &str, d_conv: usize, channels: usize| -> Result<Buffer<f16>> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.create_buffer_from_bytes(&raw)?;
            let f16v = device.dequant(&buf, t.kind, channels as u32, d_conv as u32)?;
            let sl = f16v.as_slice();
            let mut w = vec![0.0f16; d_conv * channels];
            for c in 0..channels {
                for j in 0..d_conv {
                    w[j * channels + c] = sl[c * d_conv + j];
                }
            }
            device.create_buffer_from(&w)
        };

        let mut attn_norm = Vec::with_capacity(cfg.n_layer);
        let mut post_norm = Vec::with_capacity(cfg.n_layer);
        let mut ffn_gate = Vec::with_capacity(cfg.n_layer);
        let mut ffn_up = Vec::with_capacity(cfg.n_layer);
        let mut ffn_down = Vec::with_capacity(cfg.n_layer);

        let mut attn_q = Vec::with_capacity(cfg.n_layer);
        let mut attn_k = Vec::with_capacity(cfg.n_layer);
        let mut attn_v = Vec::with_capacity(cfg.n_layer);
        let mut attn_o = Vec::with_capacity(cfg.n_layer);
        let mut attn_q_norm = Vec::with_capacity(cfg.n_layer);
        let mut attn_k_norm = Vec::with_capacity(cfg.n_layer);
        let mut kv_k = Vec::with_capacity(cfg.n_layer);
        let mut kv_v = Vec::with_capacity(cfg.n_layer);

        let mut wqkv = Vec::with_capacity(cfg.n_layer);
        let mut wgate = Vec::with_capacity(cfg.n_layer);
        let mut ssm_conv1d = Vec::with_capacity(cfg.n_layer);
        let mut ssm_beta = Vec::with_capacity(cfg.n_layer);
        let mut ssm_alpha = Vec::with_capacity(cfg.n_layer);
        let mut ssm_norm = Vec::with_capacity(cfg.n_layer);
        let mut ssm_out = Vec::with_capacity(cfg.n_layer);
        let mut ssm_dt_bias = Vec::with_capacity(cfg.n_layer);
        let mut ssm_a = Vec::with_capacity(cfg.n_layer);
        let mut conv_hist = Vec::with_capacity(cfg.n_layer);
        let mut ssm_state = Vec::with_capacity(cfg.n_layer);

        for il in 0..cfg.n_layer {
            attn_norm.push(load_f32(&format!("blk.{il}.attn_norm.weight"))?);
            post_norm.push(load_f32(&format!("blk.{il}.post_attention_norm.weight"))?);
            ffn_gate.push(load_linear(
                &format!("blk.{il}.ffn_gate.weight"),
                cfg.intermediate,
                cfg.hidden,
            )?);
            ffn_up.push(load_linear(
                &format!("blk.{il}.ffn_up.weight"),
                cfg.intermediate,
                cfg.hidden,
            )?);
            ffn_down.push(load_linear(
                &format!("blk.{il}.ffn_down.weight"),
                cfg.hidden,
                cfg.intermediate,
            )?);

            if cfg.is_recr(il) {
                wqkv.push(Some(load_linear(
                    &format!("blk.{il}.attn_qkv.weight"),
                    qkv_out,
                    cfg.hidden,
                )?));
                wgate.push(Some(load_linear(
                    &format!("blk.{il}.attn_gate.weight"),
                    cfg.value_dim,
                    cfg.hidden,
                )?));
                ssm_conv1d.push(Some(load_conv(
                    &format!("blk.{il}.ssm_conv1d.weight"),
                    cfg.d_conv,
                    cfg.conv_channels,
                )?));
                ssm_beta.push(Some(load_linear(
                    &format!("blk.{il}.ssm_beta.weight"),
                    cfg.num_v_heads,
                    cfg.hidden,
                )?));
                ssm_alpha.push(Some(load_linear(
                    &format!("blk.{il}.ssm_alpha.weight"),
                    cfg.num_v_heads,
                    cfg.hidden,
                )?));
                ssm_norm.push(Some(load_f32(&format!("blk.{il}.ssm_norm.weight"))?));
                ssm_out.push(Some(load_linear(
                    &format!("blk.{il}.ssm_out.weight"),
                    cfg.hidden,
                    cfg.value_dim,
                )?));
                ssm_dt_bias.push(Some(load_f32(&format!("blk.{il}.ssm_dt.bias"))?));
                ssm_a.push(Some(load_f32(&format!("blk.{il}.ssm_a"))?));
                conv_hist.push(Some(VecDeque::new()));
                ssm_state.push(Some(vec![
                    0.0f32;
                    cfg.head_v_dim * cfg.head_v_dim * cfg.num_v_heads
                ]));

                attn_q.push(None);
                attn_k.push(None);
                attn_v.push(None);
                attn_o.push(None);
                attn_q_norm.push(None);
                attn_k_norm.push(None);
                kv_k.push(None);
                kv_v.push(None);
            } else {
                attn_q.push(Some(load_linear(
                    &format!("blk.{il}.attn_q.weight"),
                    n_headkhd * 2,
                    cfg.hidden,
                )?));
                attn_k.push(Some(load_linear(
                    &format!("blk.{il}.attn_k.weight"),
                    n_kvkhd,
                    cfg.hidden,
                )?));
                attn_v.push(Some(load_linear(
                    &format!("blk.{il}.attn_v.weight"),
                    n_kvkhd,
                    cfg.hidden,
                )?));
                attn_o.push(Some(load_linear(
                    &format!("blk.{il}.attn_output.weight"),
                    cfg.hidden,
                    n_headkhd,
                )?));
                attn_q_norm.push(Some(load_f32(&format!("blk.{il}.attn_q_norm.weight"))?));
                attn_k_norm.push(Some(load_f32(&format!("blk.{il}.attn_k_norm.weight"))?));
                kv_k.push(Some(device.create_buffer(cfg.kv_cap * n_kvkhd)?));
                kv_v.push(Some(device.create_buffer(cfg.kv_cap * n_kvkhd)?));

                wqkv.push(None);
                wgate.push(None);
                ssm_conv1d.push(None);
                ssm_beta.push(None);
                ssm_alpha.push(None);
                ssm_norm.push(None);
                ssm_out.push(None);
                ssm_dt_bias.push(None);
                ssm_a.push(None);
                conv_hist.push(None);
                ssm_state.push(None);
            }
        }

        let emb_raw = {
            let raw = read_tensor_raw(path, model, tok_embd)?;
            device.create_buffer_from_bytes(&raw)?
        };
        let emb_kind = tok_embd.kind;
        let output_head = if let Some(t) = find_tensor(model, "output.weight") {
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.create_buffer_from_bytes(&raw)?;
            RawW { buf, kind: t.kind }
        } else {
            let raw = read_tensor_raw(path, model, tok_embd)?;
            let buf = device.create_buffer_from_bytes(&raw)?;
            RawW {
                buf,
                kind: tok_embd.kind,
            }
        };
        let output_norm = load_f32("output_norm.weight")?;

        let base_cfg = Config {
            arch: cfg.arch.clone(),
            n_layer: cfg.n_layer,
            hidden: cfg.hidden,
            intermediate: cfg.intermediate,
            n_head: cfg.n_head,
            n_head_kv: cfg.n_head_kv,
            head_dim: cfg.head_dim,
            eps: cfg.eps,
            freq_base: cfg.freq_base,
            n_ctx: cfg.kv_cap,
            vocab: cfg.vocab,
            kv_cap: cfg.kv_cap,
        };
        Ok(Self {
            device,
            cfg,
            base_cfg,
            attn_norm,
            post_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            attn_q,
            attn_k,
            attn_v,
            attn_o,
            attn_q_norm,
            attn_k_norm,
            kv_k,
            kv_v,
            wqkv,
            wgate,
            ssm_conv1d,
            ssm_beta,
            ssm_alpha,
            ssm_norm,
            ssm_out,
            ssm_dt_bias,
            ssm_a,
            conv_hist,
            ssm_state,
            output_norm,
            output_head,
            emb_raw,
            emb_kind,
        })
    }

    fn gemv_f32(
        &self,
        w: &Buffer<f16>,
        x: &Buffer<f16>,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        let out = self.device.matmul_gemv(w, x, rows as u32, cols as u32)?;
        Ok(out.as_slice().iter().map(|&v| v as f32).collect())
    }

    /// Dequantize a raw weight into a transient f16 buffer, then GEMM.
    fn gemv_raw(&self, raw: &RawW, rows: usize, cols: usize, x: &Buffer<f16>) -> Result<Vec<f32>> {
        let w = self
            .device
            .dequant(&raw.buf, raw.kind, rows as u32, cols as u32)?;
        self.gemv_f32(&w, x, rows, cols)
    }

    /// Run the recurrent (gated delta-net) layer on the host.
    #[allow(non_snake_case)]
    fn linear_attention(&mut self, il: usize, norm: &Buffer<f16>) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let (S_v, H_v) = (cfg.head_v_dim, cfg.num_v_heads);
        let (S_k, H_k) = (cfg.head_k_dim, cfg.num_k_heads);

        let qkv_mixed = self.gemv_raw(
            self.wqkv[il].as_ref().unwrap(),
            cfg.key_dim * 2 + cfg.value_dim,
            cfg.hidden,
            norm,
        )?;

        let z = self.gemv_raw(
            self.wgate[il].as_ref().unwrap(),
            cfg.value_dim,
            cfg.hidden,
            norm,
        )?;

        let alpha = self.gemv_raw(self.ssm_alpha[il].as_ref().unwrap(), H_v, cfg.hidden, norm)?;
        let beta_raw = self.gemv_raw(self.ssm_beta[il].as_ref().unwrap(), H_v, cfg.hidden, norm)?;
        let dt_bias = self.ssm_dt_bias[il].as_ref().unwrap();
        let a = self.ssm_a[il].as_ref().unwrap();

        let mut gate_v = vec![0.0f32; H_v];
        let mut beta = vec![0.0f32; H_v];
        for hv in 0..H_v {
            gate_v[hv] = softplus(alpha[hv] + dt_bias[hv]) * a[hv];
            beta[hv] = sigmoid(beta_raw[hv]);
        }

        // --- causal conv1d over the fused qkv stream ---
        let hist = self.conv_hist[il].as_mut().unwrap();
        hist.push_back(qkv_mixed.clone());
        while hist.len() > cfg.d_conv - 1 {
            hist.pop_front();
        }

        // conv window: [oldest .. newest], length d_conv
        let mut window: Vec<Vec<f32>> = hist.iter().cloned().collect();
        while window.len() < cfg.d_conv {
            window.insert(0, vec![0.0f32; cfg.conv_channels]);
        }

        let conv_w = self.ssm_conv1d[il].as_ref().unwrap();
        let conv_w = conv_w.as_slice(); // row-major [d_conv, conv_channels]
        let mut conv_out = vec![0.0f32; cfg.conv_channels];
        for c in 0..cfg.conv_channels {
            let mut acc = 0.0f32;
            for j in 0..cfg.d_conv {
                acc += conv_w[j * cfg.conv_channels + c] as f32 * window[j][c];
            }
            conv_out[c] = acc;
        }
        for v in conv_out.iter_mut() {
            *v = *v / (1.0 + (-*v).exp()); // silu
        }

        // --- split into q/k/v and L2-normalize q,k ---
        let mut q_conv = vec![0.0f32; cfg.key_dim];
        let mut k_conv = vec![0.0f32; cfg.key_dim];
        let mut v_conv = vec![0.0f32; cfg.value_dim];
        q_conv.copy_from_slice(&conv_out[0..cfg.key_dim]);
        k_conv.copy_from_slice(&conv_out[cfg.key_dim..2 * cfg.key_dim]);
        v_conv.copy_from_slice(&conv_out[2 * cfg.key_dim..2 * cfg.key_dim + cfg.value_dim]);

        let mut q_cols = vec![vec![0.0f32; S_k]; H_k];
        let mut k_cols = vec![vec![0.0f32; S_k]; H_k];
        for h in 0..H_k {
            let mut qc = vec![0.0f32; S_k];
            let mut kc = vec![0.0f32; S_k];
            for i in 0..S_k {
                qc[i] = q_conv[h * S_k + i];
                kc[i] = k_conv[h * S_k + i];
            }
            q_cols[h] = l2_norm(&qc, cfg.eps);
            k_cols[h] = l2_norm(&kc, cfg.eps);
        }

        let mut v_cols = vec![vec![0.0f32; S_v]; H_v];
        for hv in 0..H_v {
            for i in 0..S_v {
                v_cols[hv][i] = v_conv[hv * S_v + i];
            }
        }

        // --- gated delta-net recurrence ---
        let state = self.ssm_state[il].as_mut().unwrap();
        let mut out = vec![0.0f32; S_v * H_v];
        let scale = 1.0 / (S_v as f32).sqrt();

        for hv in 0..H_v {
            let ih = hv % H_k; // q/k head index
            let mut m = vec![0.0f32; S_v * S_v];
            m.copy_from_slice(&state[hv * S_v * S_v..(hv + 1) * S_v * S_v]);

            let g = gate_v[hv];
            let b = beta[hv];
            let expg = g.exp();

            // decay state
            for e in m.iter_mut() {
                *e *= expg;
            }

            let k = &k_cols[ih];
            let q = &q_cols[ih];
            let v = &v_cols[hv];

            let mut delta = vec![0.0f32; S_v];
            for j in 0..S_v {
                let row = &m[j * S_v..(j + 1) * S_v];
                let sum: f32 = row.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
                delta[j] = (v[j] - sum) * b;
            }
            for j in 0..S_v {
                let d = delta[j];
                for i in 0..S_v {
                    m[j * S_v + i] += d * k[i];
                }
            }
            for j in 0..S_v {
                let row = &m[j * S_v..(j + 1) * S_v];
                let sum: f32 = row.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                out[hv * S_v + j] = sum * scale;
            }

            state[hv * S_v * S_v..(hv + 1) * S_v * S_v].copy_from_slice(&m);
        }

        // --- gated norm: rmsnorm(out) * ssm_norm * silu(z) ---
        let ssm_norm_w = self.ssm_norm[il].as_ref().unwrap().as_slice();
        let mut result = vec![0.0f32; S_v * H_v];
        for hv in 0..H_v {
            let slice = &out[hv * S_v..(hv + 1) * S_v];
            let normed = rms_norm(slice, cfg.eps);
            for i in 0..S_v {
                let zi = z[hv * S_v + i];
                let zi_silu = zi / (1.0 + (-zi).exp());
                result[hv * S_v + i] = normed[i] * ssm_norm_w[i] as f32 * zi_silu;
            }
        }

        Ok(result)
    }

    /// Run a full-attention layer (GPU projections/attention, host QK glue).
    #[allow(non_snake_case)]
    fn full_attention(&mut self, il: usize, pos: u32, norm: &Buffer<f16>) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n_hhd = cfg.n_head * cfg.head_dim;
        let n_kvkhd = cfg.n_head_kv * cfg.head_dim;

        let q_combined = self.gemv_raw(
            self.attn_q[il].as_ref().unwrap(),
            n_hhd * 2,
            cfg.hidden,
            norm,
        )?;
        let mut k = self.gemv_raw(self.attn_k[il].as_ref().unwrap(), n_kvkhd, cfg.hidden, norm)?;
        let v = self.gemv_raw(self.attn_v[il].as_ref().unwrap(), n_kvkhd, cfg.hidden, norm)?;

        // split Q into query + gate halves and apply per-head QK RMSNorm
        let mut q = vec![0.0f32; n_hhd];
        let mut gate = vec![0.0f32; n_hhd];
        let q_norm_w = self.attn_q_norm[il].as_ref().unwrap().as_slice();
        let k_norm_w = self.attn_k_norm[il].as_ref().unwrap().as_slice();

        for h in 0..cfg.n_head {
            let base = h * 2 * cfg.head_dim;
            let mut qh = vec![0.0f32; cfg.head_dim];
            for i in 0..cfg.head_dim {
                qh[i] = q_combined[base + i];
                gate[h * cfg.head_dim + i] = q_combined[base + cfg.head_dim + i];
            }
            let qn = rms_norm(&qh, cfg.eps);
            for i in 0..cfg.head_dim {
                q[h * cfg.head_dim + i] = qn[i] * q_norm_w[i] as f32;
            }
        }
        for h in 0..cfg.n_head_kv {
            let mut kh = vec![0.0f32; cfg.head_dim];
            for i in 0..cfg.head_dim {
                kh[i] = k[h * cfg.head_dim + i];
            }
            let kn = rms_norm(&kh, cfg.eps);
            for i in 0..cfg.head_dim {
                k[h * cfg.head_dim + i] = kn[i] * k_norm_w[i] as f32;
            }
        }

        // RoPE (full-head rotation)
        apply_rope(&mut q, cfg.n_head, cfg.head_dim, pos, cfg.freq_base);
        apply_rope(&mut k, cfg.n_head_kv, cfg.head_dim, pos, cfg.freq_base);

        let q_buf = self.buf_from_f32(&q)?;
        let k_buf = self.buf_from_f32(&k)?;
        let v_buf = self.buf_from_f32(&v)?;

        // append to KV cache
        {
            let kv_k = self.kv_k[il].as_mut().unwrap();
            let kv_v = self.kv_v[il].as_mut().unwrap();
            let base = pos as usize * n_kvkhd;
            kv_k.as_slice_mut()[base..base + n_kvkhd].copy_from_slice(k_buf.as_slice());
            kv_v.as_slice_mut()[base..base + n_kvkhd].copy_from_slice(v_buf.as_slice());
        }

        let mut attn_out = self.device.create_buffer(n_hhd)?;
        self.device.attention(
            &q_buf,
            self.kv_k[il].as_ref().unwrap(),
            self.kv_v[il].as_ref().unwrap(),
            &mut attn_out,
            &attn_kernel::Params {
                t: pos,
                n_head: cfg.n_head as u32,
                n_head_kv: cfg.n_head_kv as u32,
                head_dim: cfg.head_dim as u32,
                scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            },
        )?;

        // gate attention output per head by sigmoid(gate)
        let mut gated = vec![0.0f32; n_hhd];
        let attn = attn_out.as_slice();
        for h in 0..cfg.n_head {
            for i in 0..cfg.head_dim {
                gated[h * cfg.head_dim + i] =
                    attn[h * cfg.head_dim + i] as f32 * sigmoid(gate[h * cfg.head_dim + i]);
            }
        }

        // output projection
        let gated_buf = self.buf_from_f32(&gated)?;
        Ok(self.gemv_raw(
            self.attn_o[il].as_ref().unwrap(),
            cfg.hidden,
            n_hhd,
            &gated_buf,
        )?)
    }

    fn buf_from_f32(&self, v: &[f32]) -> Result<Buffer<f16>> {
        let b: Vec<f16> = v.iter().map(|&x| x as f16).collect();
        self.device.create_buffer_from(&b)
    }
}

fn apply_rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: u32, base: f32) {
    for h in 0..n_heads {
        for d in (0..head_dim).step_by(2) {
            let theta = pos as f32 / base.powf((2.0 * d as f32) / head_dim as f32);
            let (c, s) = (theta.cos(), theta.sin());
            let i = h * head_dim + d;
            let a = x[i];
            let b = x[i + 1];
            x[i] = a * c - b * s;
            x[i + 1] = a * s + b * c;
        }
    }
}

impl<'a> Model for HybridTransformer<'a> {
    fn cfg(&self) -> &Config {
        &self.base_cfg
    }

    fn forward_token(&mut self, token: u32, pos: u32) -> Result<Vec<f16>> {
        let cfg = self.cfg.clone();
        ensure!(
            (pos as usize) < cfg.kv_cap,
            "position {pos} exceeds KV capacity {}",
            cfg.kv_cap
        );

        let mut x = self.device.gather_embed_dequant(
            &self.emb_raw,
            self.emb_kind,
            token,
            cfg.hidden as u32,
            cfg.vocab as u32,
        )?;

        for il in 0..cfg.n_layer {
            // attention pre-norm (host, with learned weight)
            let xs: Vec<f32> = {
                let s = x.as_slice();
                s.iter().map(|&v| v as f32).collect()
            };
            let n = rms_norm_weighted(&xs, &self.attn_norm[il], cfg.eps);
            let norm_buf = self.buf_from_f32(&n)?;

            let attn_out = if cfg.is_recr(il) {
                self.linear_attention(il, &norm_buf)?
            } else {
                self.full_attention(il, pos, &norm_buf)?
            };
            let attn_out_buf = self.buf_from_f32(&attn_out)?;
            self.device.add(&mut x, &attn_out_buf)?;

            // FFN (post-attention norm, separate residual)
            let xs: Vec<f32> = {
                let s = x.as_slice();
                s.iter().map(|&v| v as f32).collect()
            };
            let n = rms_norm_weighted(&xs, &self.post_norm[il], cfg.eps);
            let ffn_norm = self.buf_from_f32(&n)?;

            let wg = self.device.dequant(
                &self.ffn_gate[il].buf,
                self.ffn_gate[il].kind,
                cfg.intermediate as u32,
                cfg.hidden as u32,
            )?;
            let mut gate = self.device.matmul_gemv(
                &wg,
                &ffn_norm,
                cfg.intermediate as u32,
                cfg.hidden as u32,
            )?;
            let wu = self.device.dequant(
                &self.ffn_up[il].buf,
                self.ffn_up[il].kind,
                cfg.intermediate as u32,
                cfg.hidden as u32,
            )?;
            let mut up = self.device.matmul_gemv(
                &wu,
                &ffn_norm,
                cfg.intermediate as u32,
                cfg.hidden as u32,
            )?;
            self.device.silu(&mut gate)?;
            self.device.mul(&mut up, &gate)?;
            let wd = self.device.dequant(
                &self.ffn_down[il].buf,
                self.ffn_down[il].kind,
                cfg.hidden as u32,
                cfg.intermediate as u32,
            )?;
            let down =
                self.device
                    .matmul_gemv(&wd, &up, cfg.hidden as u32, cfg.intermediate as u32)?;
            self.device.add(&mut x, &down)?;
        }

        let xs: Vec<f32> = {
            let s = x.as_slice();
            s.iter().map(|&v| v as f32).collect()
        };
        let n = rms_norm_weighted(&xs, &self.output_norm, cfg.eps);
        let out_norm = self.buf_from_f32(&n)?;
        let wo_head = self.device.dequant(
            &self.output_head.buf,
            self.output_head.kind,
            cfg.vocab as u32,
            cfg.hidden as u32,
        )?;
        let logits =
            self.device
                .matmul_gemv(&wo_head, &out_norm, cfg.vocab as u32, cfg.hidden as u32)?;
        Ok(logits.as_slice().to_vec())
    }
}
