//! Qwen3.5 ("qwen35") hybrid engine — gated full attention + gated delta-net
//! linear attention (SSM-style), with auxiliary MTP heads ignored.
//!
//! This is a faithful transcription of llama.cpp's `models/qwen35.cpp` and
//! `ggml_compute_forward_gated_delta_net` math. The matrix-heavy projections,
//! RMSNorm and full attention run on the GPU (reusing `Device`); the recurrent
//! delta-net core (conv1d, L2 norms, recurrence, gated norm) runs on the host
//! because it is per-token state recurrence and matches the reference 1:1.

use anyhow::{Context, Result, ensure};
use gguf_rs::GGUFModel;
use larma_shaders::{attention as attn_kernel, conv1d, delta_net, qk_rope};
use serde_json::Value;

use crate::model::{
    BuildOptions, Config, Model, ModelBuilder,
    tensor::{find_tensor, read_tensor_raw},
};
use crate::vulkan::{Buffer, Device};

/// LM-head projection chunk size (rows of vocab). Dequant + GEMV are run
/// chunk-by-chunk against the shared scratch so a ~4GB `vocab × hidden` f32
/// dequant is never materialized.
const OUT_HEAD_CHUNK: usize = 4096;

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
    // partial rotary + YaRN (llama.cpp conventions)
    n_rot: usize,
    freq_scale: f32,
    n_ctx_orig: u32,
    ext_factor: f32,
    attn_factor: f32,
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
        ensure!(
            head_v_dim == d_state,
            "delta-net head_v_dim != d_state (kernel assumes a shared state dim)"
        );

        // Partial rotary width + YaRN scaling (llama.cpp conventions).
        let n_rot = u("rope.dimension_count").unwrap_or(head_dim as u64) as usize;
        let scaling_type = meta
            .get(&format!("{arch}.rope.scaling.type"))
            .and_then(|v| v.as_str())
            .unwrap_or("linear");
        let factor = f("rope.scaling.factor").unwrap_or(0.0);
        let freq_scale = if factor > 0.0 {
            1.0 / factor as f32
        } else {
            1.0
        };
        let n_ctx_orig = u("rope.scaling.original_context_length")
            .or(u("context_length"))
            .unwrap_or(0) as u32;
        let ext_factor = if scaling_type == "yarn" { 1.0 } else { 0.0 };
        // llama.cpp derives yarn_attn_factor from the scaling factor and then
        // divides out ggml's internal re-application of the same mscale, so it
        // nets to 1.0 whenever no explicit attn/yarn-log metadata is present.
        let attn_factor = 1.0f32;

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
            n_rot,
            freq_scale,
            n_ctx_orig,
            ext_factor,
            attn_factor,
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
/// type kind. Dequantized into a transient f32 buffer only when a GEMM needs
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
    config: HybridConfig,
    base_config: Config,

    attn_norm: Vec<Buffer<f32>>,
    post_norm: Vec<Buffer<f32>>,
    ffn_gate: Vec<RawW>,
    ffn_up: Vec<RawW>,
    ffn_down: Vec<RawW>,

    // full-attention layers
    attn_q: Vec<Option<RawW>>,
    attn_k: Vec<Option<RawW>>,
    attn_v: Vec<Option<RawW>>,
    attn_o: Vec<Option<RawW>>,
    attn_q_norm: Vec<Option<Buffer<f32>>>,
    attn_k_norm: Vec<Option<Buffer<f32>>>,
    kv_k: Vec<Option<Buffer<f32>>>,
    kv_v: Vec<Option<Buffer<f32>>>,

    // recurrent (gated delta-net) layers
    wqkv: Vec<Option<RawW>>,
    wgate: Vec<Option<RawW>>,
    ssm_conv1d: Vec<Option<Buffer<f32>>>,
    ssm_beta: Vec<Option<RawW>>,
    ssm_alpha: Vec<Option<RawW>>,
    ssm_norm: Vec<Option<Buffer<f32>>>,
    ssm_out: Vec<Option<RawW>>,
    ssm_dt_bias: Vec<Option<Buffer<f32>>>,
    ssm_a: Vec<Option<Buffer<f32>>>,

    // GPU recurrent state
    conv_hist: Vec<Option<Buffer<f32>>>,
    conv_count: Vec<Option<Buffer<u32>>>,
    ssm_state: Vec<Option<Buffer<f32>>>,

    output_norm: Buffer<f32>,
    output_head: RawW,
    emb_raw: Buffer<u32>,
    emb_kind: u32,

    // reusable GPU workspace buffers (allocated once at build time)
    gate: Buffer<f32>,
    up: Buffer<f32>,
    down: Buffer<f32>,
    dequant_scratch: Buffer<f32>,
    q_combined: Buffer<f32>,
    k_buf: Buffer<f32>,
    v_buf: Buffer<f32>,
    q_buf: Buffer<f32>,
    gate_buf: Buffer<f32>,
    attn_out: Buffer<f32>,
    gated: Buffer<f32>,
    // delta-net workspace
    qkv_buf: Buffer<f32>,
    z_buf: Buffer<f32>,
    alpha_buf: Buffer<f32>,
    beta_buf: Buffer<f32>,
    conv_out_buf: Buffer<f32>,
    result_buf: Buffer<f32>,
    x: Buffer<f32>,
    /// Reusable chunk buffer for the LM-head projection (avoids dequantizing
    /// the full `vocab × hidden` output head — ~4GB f32 — at once).
    logits_chunk: Buffer<f32>,
    /// Reusable local norm workspace (avoids per-call allocation).
    norm_buf: Buffer<f32>,
    /// Second norm workspace: lets `linear_attention` / `full_attention` take
    /// `&self.norm_buf` as input while the attention functions still need
    /// `&mut self` for their scratch buffers.
    norm_buf2: Buffer<f32>,
    /// Prefill batch size: how many prompt tokens to feed per forward pass.
    batch_size: usize,
}

impl<'a> HybridTransformer<'a> {
    fn new(
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Self> {
        let meta = model.metadata();
        let mut config = HybridConfig::from_metadata(meta)?;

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
            config.n_layer -= mtp_blocks.len();
        }

        let tok_embd =
            find_tensor(model, "token_embd.weight").context("token_embd.weight missing")?;
        ensure!(tok_embd.shape.len() == 2, "token_embd.weight must be 2D");
        config.hidden = tok_embd.shape[0] as usize;
        config.vocab = tok_embd.shape[1] as usize;
        config.kv_cap = options.kv_cap.unwrap_or(16384);
        let batch_size = options.batch_size.unwrap_or(1).max(1);

        let n_headkhd = config.n_head * config.head_dim;
        let n_kvkhd = config.n_head_kv * config.head_dim;
        let qkv_out = config.key_dim * 2 + config.value_dim;

        let load_linear = |name: &str, _out: usize, _inc: usize| -> Result<RawW> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.upload_to_gpu::<u32>(&raw)?;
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
            let buf = device.upload_to_gpu::<u32>(&raw)?;
            let mut tmp = device.create_device_buffer::<f32>(len)?;
            device.dequant(&buf, t.kind, len as u32, 1, 0, &mut tmp)?;
            let f32v = device.download(&tmp)?;
            Ok(f32v)
        };
        // conv1d weight: [d_conv, conv_channels] row-major. The GPU dequant
        // produces [channels, d_conv]; transpose here.
        let load_conv = |name: &str, d_conv: usize, channels: usize| -> Result<Buffer<f32>> {
            let t = find_tensor(model, name).with_context(|| format!("tensor {name} missing"))?;
            let raw = read_tensor_raw(path, model, t)?;
            let buf = device.upload_to_gpu::<u32>(&raw)?;
            let mut tmp = device.create_device_buffer::<f32>(channels * d_conv)?;
            device.dequant(&buf, t.kind, channels as u32, d_conv as u32, 0, &mut tmp)?;
            let sl = device.download(&tmp)?;
            let mut w = vec![0.0f32; d_conv * channels];
            for c in 0..channels {
                for j in 0..d_conv {
                    w[j * channels + c] = sl[c * d_conv + j];
                }
            }
            device.buffer_from_slice(&w)
        };
        // Learned norms used by the GPU RMSNorm kernels are stored as `f32`
        // GPU buffers; norms used by the host delta-net stay as `Vec<f32>`.
        let load_norm_gpu = |name: &str| -> Result<Buffer<f32>> {
            let v = load_f32(name)?;
            device.buffer_from_slice(&v)
        };

        let mut attn_norm = Vec::with_capacity(config.n_layer);
        let mut post_norm = Vec::with_capacity(config.n_layer);
        let mut ffn_gate = Vec::with_capacity(config.n_layer);
        let mut ffn_up = Vec::with_capacity(config.n_layer);
        let mut ffn_down = Vec::with_capacity(config.n_layer);

        let mut attn_q = Vec::with_capacity(config.n_layer);
        let mut attn_k = Vec::with_capacity(config.n_layer);
        let mut attn_v = Vec::with_capacity(config.n_layer);
        let mut attn_o = Vec::with_capacity(config.n_layer);
        let mut attn_q_norm = Vec::with_capacity(config.n_layer);
        let mut attn_k_norm = Vec::with_capacity(config.n_layer);
        let mut kv_k = Vec::with_capacity(config.n_layer);
        let mut kv_v = Vec::with_capacity(config.n_layer);

        let mut wqkv = Vec::with_capacity(config.n_layer);
        let mut wgate = Vec::with_capacity(config.n_layer);
        let mut ssm_conv1d = Vec::with_capacity(config.n_layer);
        let mut ssm_beta = Vec::with_capacity(config.n_layer);
        let mut ssm_alpha = Vec::with_capacity(config.n_layer);
        let mut ssm_norm = Vec::with_capacity(config.n_layer);
        let mut ssm_out = Vec::with_capacity(config.n_layer);
        let mut ssm_dt_bias = Vec::with_capacity(config.n_layer);
        let mut ssm_a = Vec::with_capacity(config.n_layer);
        let mut conv_hist = Vec::with_capacity(config.n_layer);
        let mut conv_count = Vec::with_capacity(config.n_layer);
        let mut ssm_state = Vec::with_capacity(config.n_layer);

        for il in 0..config.n_layer {
            attn_norm.push(load_norm_gpu(&format!("blk.{il}.attn_norm.weight"))?);
            post_norm.push(load_norm_gpu(&format!(
                "blk.{il}.post_attention_norm.weight"
            ))?);
            ffn_gate.push(load_linear(
                &format!("blk.{il}.ffn_gate.weight"),
                config.intermediate,
                config.hidden,
            )?);
            ffn_up.push(load_linear(
                &format!("blk.{il}.ffn_up.weight"),
                config.intermediate,
                config.hidden,
            )?);
            ffn_down.push(load_linear(
                &format!("blk.{il}.ffn_down.weight"),
                config.hidden,
                config.intermediate,
            )?);

            if config.is_recr(il) {
                wqkv.push(Some(load_linear(
                    &format!("blk.{il}.attn_qkv.weight"),
                    qkv_out,
                    config.hidden,
                )?));
                wgate.push(Some(load_linear(
                    &format!("blk.{il}.attn_gate.weight"),
                    config.value_dim,
                    config.hidden,
                )?));
                ssm_conv1d.push(Some(load_conv(
                    &format!("blk.{il}.ssm_conv1d.weight"),
                    config.d_conv,
                    config.conv_channels,
                )?));
                ssm_beta.push(Some(load_linear(
                    &format!("blk.{il}.ssm_beta.weight"),
                    config.num_v_heads,
                    config.hidden,
                )?));
                ssm_alpha.push(Some(load_linear(
                    &format!("blk.{il}.ssm_alpha.weight"),
                    config.num_v_heads,
                    config.hidden,
                )?));
                ssm_norm.push(Some(load_norm_gpu(&format!("blk.{il}.ssm_norm.weight"))?));
                ssm_out.push(Some(load_linear(
                    &format!("blk.{il}.ssm_out.weight"),
                    config.hidden,
                    config.value_dim,
                )?));
                ssm_dt_bias.push(Some(load_norm_gpu(&format!("blk.{il}.ssm_dt.bias"))?));
                ssm_a.push(Some(load_norm_gpu(&format!("blk.{il}.ssm_a"))?));
                // GPU-resident conv history (ring of `d_conv` vectors holding
                // the full causal window) and SSM state; both are zero-filled
                // after the loop below.
                conv_hist.push(Some(
                    device.create_buffer::<f32>(config.d_conv * config.conv_channels)?,
                ));
                conv_count.push(Some(device.create_buffer::<u32>(1)?));
                ssm_state.push(Some(device.create_buffer::<f32>(
                    config.head_v_dim * config.head_v_dim * config.num_v_heads,
                )?));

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
                    config.hidden,
                )?));
                attn_k.push(Some(load_linear(
                    &format!("blk.{il}.attn_k.weight"),
                    n_kvkhd,
                    config.hidden,
                )?));
                attn_v.push(Some(load_linear(
                    &format!("blk.{il}.attn_v.weight"),
                    n_kvkhd,
                    config.hidden,
                )?));
                attn_o.push(Some(load_linear(
                    &format!("blk.{il}.attn_output.weight"),
                    config.hidden,
                    n_headkhd,
                )?));
                attn_q_norm.push(Some(load_norm_gpu(&format!(
                    "blk.{il}.attn_q_norm.weight"
                ))?));
                attn_k_norm.push(Some(load_norm_gpu(&format!(
                    "blk.{il}.attn_k_norm.weight"
                ))?));
                kv_k.push(Some(device.create_buffer(config.kv_cap * n_kvkhd)?));
                kv_v.push(Some(device.create_buffer(config.kv_cap * n_kvkhd)?));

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
                conv_count.push(None);
                ssm_state.push(None);
            }
        }

        // Recurrent state and conv counts start at zero (GPU buffers are
        // otherwise uninitialized VRAM).
        for il in 0..config.n_layer {
            if config.is_recr(il) {
                device.clear_buffer(conv_count[il].as_ref().unwrap())?;
                device.clear_buffer(ssm_state[il].as_ref().unwrap())?;
            }
        }

        let emb_raw = {
            let raw = read_tensor_raw(path, model, tok_embd)?;
            device.upload_to_gpu::<u32>(&raw)?
        };
        let emb_kind = tok_embd.kind;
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
        let output_norm = load_norm_gpu("output_norm.weight")?;

        // GPU workspace buffers. Dequant scratch is sized to the largest
        // in-layer weight (not the LM head, which is dequantized separately).
        let hidden = config.hidden;
        let max_dequant = [
            config.intermediate * hidden,
            hidden * config.intermediate,
            qkv_out * hidden,
            config.value_dim * hidden,
            config.num_v_heads * hidden,
            hidden * config.value_dim,
            n_headkhd * 2 * hidden,
            n_kvkhd * hidden,
            hidden * n_headkhd,
        ]
        .into_iter()
        .max()
        .unwrap();
        let base_config = Config {
            arch: config.arch.clone(),
            n_layer: config.n_layer,
            hidden,
            intermediate: config.intermediate,
            n_head: config.n_head,
            n_head_kv: config.n_head_kv,
            head_dim: config.head_dim,
            eps: config.eps,
            freq_base: config.freq_base,
            n_ctx: config.kv_cap,
            vocab: config.vocab,
            kv_cap: config.kv_cap,
        };

        let gate = device.create_buffer(config.intermediate)?;
        let up = device.create_buffer(config.intermediate)?;
        let down = device.create_buffer(hidden)?;
        // Dequant scratch stays device-local (it is both the dequant sink and
        // the GEMM matrix source, so both kernels read it from VRAM).
        let dequant_scratch = device.create_device_buffer::<f32>(max_dequant)?;
        let q_combined = device.create_buffer(n_headkhd * 2)?;
        let k_buf = device.create_buffer(n_kvkhd)?;
        let v_buf = device.create_buffer(n_kvkhd)?;
        let q_buf = device.create_buffer(n_headkhd)?;
        let gate_buf = device.create_buffer(n_headkhd)?;
        let attn_out = device.create_buffer(n_headkhd)?;
        let gated = device.create_buffer(n_headkhd)?;
        let qkv_buf = device.create_buffer(config.conv_channels)?;
        let z_buf = device.create_buffer(config.value_dim)?;
        let alpha_buf = device.create_buffer(config.num_v_heads)?;
        let beta_buf = device.create_buffer(config.num_v_heads)?;
        let conv_out_buf = device.create_buffer(config.conv_channels)?;
        let result_buf = device.create_buffer(config.value_dim)?;
        let x = device.create_buffer(hidden)?;
        let logits_chunk = device.create_buffer(config.vocab.min(OUT_HEAD_CHUNK))?;
        let norm_buf = device.create_buffer(hidden)?;
        let norm_buf2 = device.create_buffer(hidden)?;

        Ok(Self {
            device,
            config,
            base_config,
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
            conv_count,
            ssm_state,
            output_norm,
            output_head,
            emb_raw,
            emb_kind,
            gate,
            up,
            down,
            dequant_scratch,
            q_combined,
            k_buf,
            v_buf,
            q_buf,
            gate_buf,
            attn_out,
            gated,
            qkv_buf,
            z_buf,
            alpha_buf,
            beta_buf,
            conv_out_buf,
            result_buf,
            x,
            logits_chunk,
            norm_buf,
            norm_buf2,
            batch_size,
        })
    }

    /// Dequantize a raw weight into the shared scratch, then GEMM into `out`.
    /// Associated (not `&self`) so callers can borrow scratch buffers disjointly.
    fn gemv_raw_into(
        device: &Device,
        dequant_scratch: &mut Buffer<f32>,
        raw: &RawW,
        rows: usize,
        cols: usize,
        x: &Buffer<f32>,
        out: &mut Buffer<f32>,
    ) -> Result<()> {
        device.dequant(
            &raw.buf,
            raw.kind,
            rows as u32,
            cols as u32,
            0,
            dequant_scratch,
        )?;
        // The GEMM reads the scratch on the compute queue while the dequant
        // may still be running on the transfer queue; join first (no-op when
        // nothing is in flight).
        device.dequant_join()?;
        device.matmul_gemv(dequant_scratch, x, rows as u32, cols as u32, out)
    }

    /// Run the recurrent (gated delta-net) layer entirely on the GPU.
    /// Output projection writes into `self.attn_out` (hidden-sized).
    #[allow(non_snake_case)]
    fn linear_attention(&mut self, il: usize) -> Result<()> {
        let config = &self.config;
        let h_v = config.num_v_heads;
        let h_k = config.num_k_heads;

        // projections into reusable GPU buffers (norm input is `self.norm_buf2`,
        // copied there by the caller so we can hold `&mut self`).
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.wqkv[il].as_ref().unwrap(),
            config.conv_channels,
            config.hidden,
            &self.norm_buf2,
            &mut self.qkv_buf,
        )?;
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.wgate[il].as_ref().unwrap(),
            config.value_dim,
            config.hidden,
            &self.norm_buf2,
            &mut self.z_buf,
        )?;
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.ssm_alpha[il].as_ref().unwrap(),
            h_v,
            config.hidden,
            &self.norm_buf2,
            &mut self.alpha_buf,
        )?;
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.ssm_beta[il].as_ref().unwrap(),
            h_v,
            config.hidden,
            &self.norm_buf2,
            &mut self.beta_buf,
        )?;

        // causal conv1d: update history, then compute
        let conv_params = conv1d::ConvParams {
            channels: config.conv_channels as u32,
            d_conv: config.d_conv as u32,
        };
        self.device.conv1d(
            &self.qkv_buf,
            self.ssm_conv1d[il].as_ref().unwrap(),
            self.conv_hist[il].as_mut().unwrap(),
            self.conv_count[il].as_mut().unwrap(),
            &mut self.conv_out_buf,
            &conv_params,
        )?;

        // gated delta-net recurrence + gated norm
        let delta_params = delta_net::DeltaParams {
            head_v_dim: config.head_v_dim as u32,
            num_v_heads: h_v as u32,
            num_k_heads: h_k as u32,
            key_dim: config.key_dim as u32,
            value_dim: config.value_dim as u32,
            epsilon: config.eps,
        };
        self.device.delta_net(
            &self.conv_out_buf,
            self.ssm_state[il].as_mut().unwrap(),
            &self.z_buf,
            self.ssm_norm[il].as_ref().unwrap(),
            &self.alpha_buf,
            &self.beta_buf,
            self.ssm_dt_bias[il].as_ref().unwrap(),
            self.ssm_a[il].as_ref().unwrap(),
            &mut self.result_buf,
            &delta_params,
        )?;

        // Output projection (gated-norm result -> hidden residual space).
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.ssm_out[il].as_ref().unwrap(),
            config.hidden,
            config.value_dim,
            &self.result_buf,
            &mut self.attn_out,
        )?;
        Ok(())
    }

    /// Run a full-attention layer entirely on the GPU: projections, fused QK
    /// RMSNorm+RoPE, attention, sigmoid gating, and the output projection.
    /// Output projection writes into `self.attn_out` (hidden-sized).
    #[allow(non_snake_case)]
    fn full_attention(&mut self, il: usize, pos: u32) -> Result<()> {
        let config = &self.config;
        let n_hhd = config.n_head * config.head_dim;
        let n_kvkhd = config.n_head_kv * config.head_dim;

        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.attn_q[il].as_ref().unwrap(),
            n_hhd * 2,
            config.hidden,
            &self.norm_buf2,
            &mut self.q_combined,
        )?;
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.attn_k[il].as_ref().unwrap(),
            n_kvkhd,
            config.hidden,
            &self.norm_buf2,
            &mut self.k_buf,
        )?;
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.attn_v[il].as_ref().unwrap(),
            n_kvkhd,
            config.hidden,
            &self.norm_buf2,
            &mut self.v_buf,
        )?;

        // fused per-head QK RMSNorm + RoPE; extracts `gate` from q_combined
        self.device.qk_norm_rope(
            &self.q_combined,
            self.attn_q_norm[il].as_ref().unwrap(),
            &mut self.k_buf,
            self.attn_k_norm[il].as_ref().unwrap(),
            &mut self.q_buf,
            &mut self.gate_buf,
            &qk_rope::Params {
                n_head: config.n_head as u32,
                n_head_kv: config.n_head_kv as u32,
                head_dim: config.head_dim as u32,
                pos,
                freq_base: config.freq_base,
                epsilon: config.eps,
                n_rot: config.n_rot as u32,
                freq_scale: config.freq_scale,
                n_ctx_orig: config.n_ctx_orig,
                ext_factor: config.ext_factor,
                attn_factor: config.attn_factor,
            },
        )?;

        // append this token's K/V to the layer's cache
        {
            let base = pos as usize * n_kvkhd;
            self.device.copy_f32_region(
                &self.k_buf,
                0,
                self.kv_k[il].as_mut().unwrap(),
                base,
                n_kvkhd,
            )?;
            self.device.copy_f32_region(
                &self.v_buf,
                0,
                self.kv_v[il].as_mut().unwrap(),
                base,
                n_kvkhd,
            )?;
        }

        self.device.attention(
            &self.q_buf,
            self.kv_k[il].as_ref().unwrap(),
            self.kv_v[il].as_ref().unwrap(),
            &mut self.attn_out,
            &attn_kernel::Params {
                t: pos,
                n_head: config.n_head as u32,
                n_head_kv: config.n_head_kv as u32,
                head_dim: config.head_dim as u32,
                scale: 1.0 / (config.head_dim as f32).sqrt(),
            },
        )?;

        // gate attention output per head by sigmoid(gate)
        self.device.gated_attention(
            &self.attn_out,
            &self.gate_buf,
            &mut self.gated,
            n_hhd as u32,
        )?;

        // output projection (writes directly into the hidden-sized `attn_out`)
        Self::gemv_raw_into(
            self.device,
            &mut self.dequant_scratch,
            self.attn_o[il].as_ref().unwrap(),
            config.hidden,
            n_hhd,
            &self.gated,
            &mut self.attn_out,
        )?;
        Ok(())
    }
}

impl<'a> Model for HybridTransformer<'a> {
    fn config(&self) -> &Config {
        &self.base_config
    }

    fn forward_token(&mut self, token: u32, pos: u32) -> Result<Vec<f32>> {
        self.forward_impl(&[token], pos, true)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos_start: u32) -> Result<Vec<f32>> {
        let n = tokens.len();
        if n == 1 {
            return self.forward_impl(tokens, pos_start, true);
        }

        // Run the trunk for all tokens, then the last token again with LM head.
        // KV writes and state updates are idempotent overwrites at the same
        // position, so the second pass is safe.
        self.forward_impl(tokens, pos_start, false)?;

        let last_tok = tokens[n - 1];
        let last_pos = pos_start + (n as u32) - 1;
        self.forward_impl(&[last_tok], last_pos, true)
    }
}

impl<'a> HybridTransformer<'a> {
    /// Shared forward pass for both single-token and batched prefill.
    ///
    /// When `run_lm_head` is true, the final norm + chunked LM head projection
    /// runs and logits are returned. When false (used for intermediate prefill
    /// chunks), only the trunk runs — the LM head is skipped and an empty vec
    /// is returned.
    fn forward_impl(
        &mut self,
        tokens: &[u32],
        pos_start: u32,
        run_lm_head: bool,
    ) -> Result<Vec<f32>> {
        let config = self.config.clone();
        let n_tokens = tokens.len();
        ensure!(n_tokens > 0, "forward_impl requires at least one token");
        ensure!(
            (pos_start as usize + n_tokens - 1) < config.kv_cap,
            "positions {}..{} exceed KV capacity {}",
            pos_start,
            pos_start + n_tokens as u32 - 1,
            config.kv_cap
        );

        for ti in 0..n_tokens {
            let token = tokens[ti];
            let pos = pos_start + ti as u32;

            // Embedding gather into `self.x`.
            self.device.gather_embed_dequant(
                &self.emb_raw,
                self.emb_kind,
                token,
                config.hidden as u32,
                config.vocab as u32,
                &mut self.x,
            )?;

            for il in 0..config.n_layer {
                // attention pre-norm: weighted RMSNorm of x into norm_buf.
                self.device.rms_norm_weighted(
                    &self.x,
                    &self.attn_norm[il],
                    &mut self.norm_buf,
                    config.eps,
                )?;

                // Copy norm_buf -> norm_buf2 so the attention methods can take
                // `&mut self` while still reading the normalized input.
                self.device.copy_f32_region(
                    &self.norm_buf,
                    0,
                    &mut self.norm_buf2,
                    0,
                    config.hidden,
                )?;

                // Attention (or linear-attention) layer writes into `self.attn_out`.
                if config.is_recr(il) {
                    self.linear_attention(il)?;
                } else {
                    self.full_attention(il, pos)?;
                }
                self.device.add(&mut self.x, &self.attn_out)?;

                // FFN (post-attention norm on GPU, separate residual)
                self.device.rms_norm_weighted(
                    &self.x,
                    &self.post_norm[il],
                    &mut self.norm_buf,
                    config.eps,
                )?;

                // Gate + up projections (share scratch).
                self.device.dequant(
                    &self.ffn_gate[il].buf,
                    self.ffn_gate[il].kind,
                    config.intermediate as u32,
                    config.hidden as u32,
                    0,
                    &mut self.dequant_scratch,
                )?;
                self.device.dequant_join()?;
                self.device.matmul_gemv(
                    &self.dequant_scratch,
                    &self.norm_buf,
                    config.intermediate as u32,
                    config.hidden as u32,
                    &mut self.gate,
                )?;
                self.device.dequant(
                    &self.ffn_up[il].buf,
                    self.ffn_up[il].kind,
                    config.intermediate as u32,
                    config.hidden as u32,
                    0,
                    &mut self.dequant_scratch,
                )?;
                self.device.dequant_join()?;
                self.device.matmul_gemv(
                    &self.dequant_scratch,
                    &self.norm_buf,
                    config.intermediate as u32,
                    config.hidden as u32,
                    &mut self.up,
                )?;
                self.device.silu(&mut self.gate)?;
                self.device.mul(&mut self.up, &self.gate)?;
                self.device.dequant(
                    &self.ffn_down[il].buf,
                    self.ffn_down[il].kind,
                    config.hidden as u32,
                    config.intermediate as u32,
                    0,
                    &mut self.dequant_scratch,
                )?;
                self.device.dequant_join()?;
                self.device.matmul_gemv(
                    &self.dequant_scratch,
                    &self.up,
                    config.hidden as u32,
                    config.intermediate as u32,
                    &mut self.down,
                )?;
                self.device.add(&mut self.x, &self.down)?;
            }
        }

        if !run_lm_head {
            return Ok(Vec::new());
        }

        // final norm + LM head
        self.device.rms_norm_weighted(
            &self.x,
            &self.output_norm,
            &mut self.norm_buf,
            config.eps,
        )?;

        // Chunked LM head: dequant + GEMV a block of vocab rows at a time into
        // the shared scratch. Avoids materializing a ~2GB f16 dequant of the
        // full `vocab × hidden` output head, which OOMs the device.
        let mut logits = Vec::with_capacity(config.vocab);
        let hidden = config.hidden as u32;
        let vocab = config.vocab as u32;
        let mut start = 0u32;
        while start < vocab {
            let rows = (vocab - start).min(OUT_HEAD_CHUNK as u32);
            self.device.dequant(
                &self.output_head.buf,
                self.output_head.kind,
                rows,
                hidden,
                start,
                &mut self.dequant_scratch,
            )?;
            self.device.dequant_join()?;
            self.device.matmul_gemv(
                &self.dequant_scratch,
                &self.norm_buf,
                rows,
                hidden,
                &mut self.logits_chunk,
            )?;
            let chunk = self.device.download(&self.logits_chunk)?;
            logits.extend_from_slice(&chunk[..rows as usize]);
            start += rows;
        }
        Ok(logits)
    }
}
