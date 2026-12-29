use bytemuck::{Pod, Zeroable};
use glam::UVec3;
use spirv_std::arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

pub const WORKGROUP_THREADS: usize = 256;
const SUBGROUP_THREADS: usize = 32;

/// YaRN blend boundaries — llama.cpp's defaults for the (usually absent)
/// `rope.scaling.yarn_beta_fast` / `yarn_beta_slow` metadata keys.
const BETA_FAST: f32 = 32.0;
const BETA_SLOW: f32 = 1.0;

/// Fused per-head QK RMSNorm + partial YaRN RoPE for one full-attention layer.
///
/// Dispatched with `n_head + n_head_kv` workgroups. Query heads
/// (`workgroup_id.x < n_head`) read `q_combined` (which packs `[q | gate]`
/// per head), RMS-normalize against `q_norm_w`, apply RoPE, and write the
/// normalized query to `q` and the raw gate half to `gate`. KV heads read `k`,
/// normalize against `k_norm_w`, apply RoPE, and rewrite `k` in place.
///
/// Only the first `n_rot` dimensions of each head are rotated (Qwen3.5 uses
/// partial rotary — 64 of 256 dims); the remaining dims pass through. Within
/// the rotary region, element `p` pairs with `p + n_rot/2` (llama.cpp's NeoX
/// convention) and uses the YaRN-corrected frequency, mirroring
/// `ggml_compute_forward_rope`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub pos: u32,
    pub freq_base: f32,
    pub epsilon: f32,
    /// Rotary width in elements (64 for Qwen3.5); dims at/above this are not
    /// rotated.
    pub n_rot: u32,
    /// YaRN interpolation scale (`1 / rope.scaling.factor`).
    pub freq_scale: f32,
    /// Context length the YaRN correction is relative to
    /// (`rope.scaling.original_context_length`).
    pub n_ctx_orig: u32,
    /// 1.0 for YaRN-scaled models, 0 otherwise (then only `freq_scale` applies).
    pub ext_factor: f32,
    /// Attention magnitude scaling folded into cos/sin. llama.cpp nets this to
    /// 1.0 via its cancellation step; ggml re-applies the mscale factor for
    /// `ext_factor != 0`.
    pub attn_factor: f32,
}

/// `ggml_rope_yarn_corr_dim`: the dimension index at which a frequency's
/// rotation ratio over `n_ctx_orig` positions drops to `beta` rotations.
#[inline(always)]
fn yarn_corr_dim(n_dims: f32, n_ctx_orig: f32, beta: f32, base: f32) -> f32 {
    n_dims * (n_ctx_orig / (beta * 6.283185307179586)).ln() / (2.0 * base.ln())
}

#[spirv(compute(threads(256)))]
pub fn qk_norm_rope(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,
    #[spirv(subgroup_id)] subgroup_id: u32,
    #[spirv(num_subgroups)] num_subgroups: u32,

    #[spirv(workgroup)] rms: &mut f32,
    #[spirv(workgroup)] subgroup_partials: &mut [f32; WORKGROUP_THREADS / SUBGROUP_THREADS],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q_combined: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] q_norm_w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] k: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] k_norm_w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] q: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] gate: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    let is_q = workgroup_id.x < params.n_head;
    let head = if is_q {
        workgroup_id.x
    } else {
        workgroup_id.x - params.n_head
    };
    let base = head * params.head_dim;

    // --- per-head sum of squares reduction ---
    let mut partial = 0.0f32;
    if local_id.x < params.head_dim {
        let v = if is_q {
            q_combined[(head * 2 * params.head_dim + local_id.x) as usize]
        } else {
            k[(base + local_id.x) as usize]
        };
        partial = v * v;
    }

    subgroup_partials[subgroup_id as usize] = subgroup_f_add(partial);

    workgroup_memory_barrier_with_group_sync();

    if subgroup_id == 0 && subgroup_local_id < num_subgroups {
        *rms = (subgroup_f_add(subgroup_partials[subgroup_local_id as usize])
            / params.head_dim as f32
            + params.epsilon)
            .sqrt();
    }

    workgroup_memory_barrier_with_group_sync();

    // --- apply norm + RoPE ---
    let npairs = params.head_dim / 2;
    let nrot_pairs = params.n_rot / 2;
    if local_id.x < npairs {
        let rotate = local_id.x < nrot_pairs;
        // Rotated pairs use the NeoX (p, p + n_rot/2) layout; the passthrough
        // region beyond the rotary width is copied in adjacent pairs.
        let (e0, e1) = if rotate {
            (local_id.x, local_id.x + nrot_pairs)
        } else {
            (2 * local_id.x, 2 * local_id.x + 1)
        };
        let base_e0 = (base + e0) as usize;
        let base_e1 = (base + e1) as usize;
        let e0 = e0 as usize;
        let e1 = e1 as usize;

        let src = head * 2 * params.head_dim;
        let (a_raw, b_raw, w0, w1) = if is_q {
            (
                q_combined[src as usize + e0],
                q_combined[src as usize + e1],
                q_norm_w[e0],
                q_norm_w[e1],
            )
        } else {
            (k[base_e0], k[base_e1], k_norm_w[e0], k_norm_w[e1])
        };
        let rms = *rms;
        let a = a_raw / rms * w0;
        let b = b_raw / rms * w1;

        if rotate {
            // theta_p = pos * freq_base^(-2p / n_rot), then the YaRN blend
            // between the interpolated and extrapolated frequencies.
            let mut theta = params.pos as f32
                * ((-2.0 * local_id.x as f32 / params.n_rot as f32) * params.freq_base.ln()).exp();
            let interp = params.freq_scale * theta;
            let mut mscale = params.attn_factor;
            if params.ext_factor != 0.0 {
                let c0 = yarn_corr_dim(
                    params.n_rot as f32,
                    params.n_ctx_orig as f32,
                    BETA_FAST,
                    params.freq_base,
                );
                let c1 = yarn_corr_dim(
                    params.n_rot as f32,
                    params.n_ctx_orig as f32,
                    BETA_SLOW,
                    params.freq_base,
                );
                // truncate (floor/ceil) and clamp to [0, n_rot - 1], as ggml does
                let c0 = if c0 < 0.0 {
                    0.0
                } else if c0 > params.n_rot as f32 - 1.0 {
                    params.n_rot as f32 - 1.0
                } else {
                    c0.floor()
                };
                let c1 = if c1 < 0.0 {
                    0.0
                } else if c1 > params.n_rot as f32 - 1.0 {
                    params.n_rot as f32 - 1.0
                } else {
                    c1.ceil()
                };
                let y = (local_id.x as f32 - c0) / (c1 - c0).max(0.001);
                let ramp = if y < 0.0 {
                    1.0
                } else if y > 1.0 {
                    0.0
                } else {
                    1.0 - y
                };
                let mix = ramp * params.ext_factor;
                theta = interp * (1.0 - mix) + theta * mix;
                mscale *= 1.0 + 0.1 * (1.0 / params.freq_scale).ln();
            } else {
                theta = interp;
            }
            let cos = theta.cos() * mscale;
            let sin = theta.sin() * mscale;

            if is_q {
                q[base_e0] = a * cos - b * sin;
                q[base_e1] = a * sin + b * cos;
            } else {
                k[base_e0] = a * cos - b * sin;
                k[base_e1] = a * sin + b * cos;
            }
        } else if is_q {
            q[base_e0] = a;
            q[base_e1] = b;
        } else {
            k[base_e0] = a;
            k[base_e1] = b;
        }

        // raw gate half (query heads only)
        if is_q {
            let gsrc = src + params.head_dim;
            gate[base_e0] = q_combined[gsrc as usize + e0];
            gate[base_e1] = q_combined[gsrc as usize + e1];
        }
    }
}
