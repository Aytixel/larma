use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde_json::Value;

/// Architecture-neutral hyperparameters shared by the supported decoder
/// architectures. Each architecture extracts these from its GGUF metadata
/// (which is prefixed by `general.architecture`).
#[derive(Debug, Clone)]
pub struct Config {
    /// Value of `general.architecture` (e.g. "qwen3", "llama", ...).
    pub arch: String,
    /// Number of transformer blocks.
    pub n_layer: usize,
    /// Hidden / embedding size.
    pub hidden: usize,
    /// FFN intermediate size.
    pub intermediate: usize,
    /// Number of query heads.
    pub n_head: usize,
    /// Number of KV heads (GQA); equals `n_head` for plain MHA.
    pub n_head_kv: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base frequency.
    pub freq_base: f32,
    /// Model context length (the KV cache is capped at this unless overridden).
    pub n_ctx: usize,
    /// Vocabulary size (filled in from `token_embd.weight`).
    pub vocab: usize,
    /// KV cache capacity in tokens.
    pub kv_cap: usize,
}

impl Config {
    /// Parse the shared hyperparameters from GGUF metadata. Architecture-
    /// specific extra fields (e.g. MoE expert count) are validated here so
    /// that unsupported variants fail fast with a clear message.
    pub fn from_metadata(meta: &BTreeMap<String, Value>) -> Result<Self> {
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .context("missing general.architecture")?
            .to_string();

        let n_layer = meta_u64(meta, &arch, "block_count").context("block_count")? as usize;
        let hidden =
            meta_u64(meta, &arch, "embedding_length").context("embedding_length")? as usize;
        let intermediate =
            meta_u64(meta, &arch, "feed_forward_length").context("feed_forward_length")? as usize;
        let n_head =
            meta_u64(meta, &arch, "attention.head_count").context("attention.head_count")? as usize;
        let n_head_kv =
            meta_u64(meta, &arch, "attention.head_count_kv").unwrap_or(n_head as u64) as usize;
        let head_dim = meta_u64(meta, &arch, "attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(hidden / n_head);

        let eps = meta
            .get(&format!("{arch}.attention.layer_norm_epsilon"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;

        let freq_base = meta
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1_000_000.0) as f32;

        let n_ctx = meta_u64(meta, &arch, "context_length").context("context_length")? as usize;

        // Fail fast on variants this engine does not implement yet.
        if let Some(expert_count) = meta_u64(meta, &arch, "expert_count") {
            if expert_count > 0 {
                anyhow::bail!(
                    "MoE architecture (expert_count={expert_count}) is not supported yet"
                );
            }
        }
        anyhow::ensure!(hidden % n_head == 0, "hidden_size not divisible by n_head");
        anyhow::ensure!(n_head_kv <= n_head, "n_head_kv > n_head");
        anyhow::ensure!(head_dim % 2 == 0, "head_dim must be even for RoPE");

        Ok(Self {
            arch,
            n_layer,
            hidden,
            intermediate,
            n_head,
            n_head_kv,
            head_dim,
            eps,
            freq_base,
            n_ctx,
            vocab: 0,
            kv_cap: 0,
        })
    }
}

/// Look up an unsigned-integer metadata value under `{arch}.{key}`.
fn meta_u64(meta: &BTreeMap<String, Value>, arch: &str, key: &str) -> Option<u64> {
    meta.get(&format!("{arch}.{key}")).and_then(|v| v.as_u64())
}
