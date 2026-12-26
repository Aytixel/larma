pub mod config;
pub mod dense;
pub mod dequant;
pub mod hybrid;
pub mod sampler;
pub mod tensor;

use anyhow::Result;
use gguf_rs::GGUFModel;

use crate::vulkan::Device;

pub use config::Config;

/// Options controlling model construction. Extend this as new knobs are
/// added; it is passed through to every `ModelBuilder`.
#[derive(Debug, Clone, Default)]
pub struct BuildOptions {
    /// Override the KV cache capacity (in tokens). Defaults to
    /// `min(context_length, 16384)`.
    pub kv_cap: Option<usize>,
}

/// A loaded, runnable model. Implementations are backend-agnostic from the
/// caller's perspective; the only required primitive is a single-token
/// forward pass.
pub trait Model {
    fn cfg(&self) -> &Config;

    /// Run one forward pass for the token at absolute position `pos`, appending
    /// its KV state to the cache. Returns the vocabulary logits.
    ///
    /// Positions must be visited in strictly increasing order (this is an
    /// autoregressive cache).
    fn forward_token(&mut self, token: u32, pos: u32) -> Result<Vec<f16>>;
}

/// Factory for a concrete architecture. Register instances on a [`Registry`]
/// to make new model families loadable without touching existing code.
pub trait ModelBuilder {
    /// The `general.architecture` values this builder can construct (e.g.
    /// `["qwen3"]`).
    fn architectures(&self) -> &[&str];

    /// Build a model from a GGUF file.
    fn build<'a>(
        &self,
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Box<dyn Model + 'a>>;
}

/// Architecture registry. Dispatches to the first builder that claims the
/// model's `general.architecture`.
pub struct Registry {
    builders: Vec<Box<dyn ModelBuilder>>,
}

impl Registry {
    pub fn new() -> Self {
        Self {
            builders: vec![
                Box::new(dense::DenseTransformerBuilder::new()),
                Box::new(hybrid::HybridTransformerBuilder::new()),
            ],
        }
    }

    /// Register an additional builder. Later registrations take precedence
    /// over earlier ones.
    pub fn push(&mut self, builder: Box<dyn ModelBuilder>) {
        self.builders.push(builder);
    }

    /// Build a model for the architecture declared by the GGUF metadata.
    pub fn build<'a>(
        &self,
        device: &'a Device,
        path: &str,
        model: &GGUFModel,
        options: &BuildOptions,
    ) -> Result<Box<dyn Model + 'a>> {
        let arch = model
            .metadata()
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        for builder in &self.builders {
            if builder.architectures().iter().any(|a| *a == arch) {
                return builder.build(device, path, model, options);
            }
        }

        anyhow::bail!("unsupported architecture: {arch}")
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}
