use bytemuck::{Pod, Zeroable};
use glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    /// Absolute position of the token being rotated (0-based).
    pub pos: u32,
    /// Number of heads in the buffer (`n_head` for Q, `n_head_kv` for K/V).
    pub n_heads: u32,
    /// Rotary dimension (== head dim for Qwen); must be even.
    pub head_dim: u32,
    /// RoPE base frequency (Qwen uses 1_000_000).
    pub freq_base: f32,
}

/// Applies rotary position embeddings in-place to a single token's Q/K/V
/// buffer laid out as `[n_heads * head_dim]` (head-major).
///
/// Each even-indexed dimension pairs with the following odd dimension:
/// ```text
/// (x0, x1) <- (x0*cos - x1*sin, x0*sin + x1*cos)
/// ```
/// with `theta = pos / base^(2d/head_dim)`.
#[spirv(compute(threads(256)))]
pub fn rope(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f16],
    #[spirv(push_constant)] params: &Params,
) {
    let i = global_id.x as usize;
    let total = params.n_heads as usize * params.head_dim as usize;

    if i >= total {
        return;
    }

    let d = i % params.head_dim as usize;

    // Only even dimensions perform the rotation and write both elements;
    // odd dimensions are covered by their even partner.
    if d % 2 != 0 {
        return;
    }

    let theta = params.pos as f32
        / params
            .freq_base
            .powf((2.0 * d as f32) / params.head_dim as f32);
    let (cos, sin) = (theta.cos(), theta.sin());

    let a = x[i] as f32;
    let b = x[i + 1] as f32;

    x[i] = (a * cos - b * sin) as f16;
    x[i + 1] = (a * sin + b * cos) as f16;
}
