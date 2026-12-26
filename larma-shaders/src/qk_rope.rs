use bytemuck::{Pod, Zeroable};
use glam::UVec3;
use spirv_std::arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

pub const WORKGROUP_THREADS: usize = 256;
const SUBGROUP_THREADS: usize = 32;

/// Fused per-head QK RMSNorm + RoPE for one full-attention layer.
///
/// Dispatched with `n_head + n_head_kv` workgroups. Query heads
/// (`workgroup_id.x < n_head`) read `q_combined` (which packs `[q | gate]`
/// per head), L2/RMS-normalize against `q_norm_w`, apply RoPE, and write the
/// normalized query to `q` and the raw gate half to `gate`. KV heads read `k`,
/// normalize against `k_norm_w`, apply RoPE, and rewrite `k` in place.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub pos: u32,
    pub freq_base: f32,
    pub epsilon: f32,
}

#[spirv(compute(threads(256)))]
pub fn qk_norm_rope(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,
    #[spirv(subgroup_id)] subgroup_id: u32,
    #[spirv(num_subgroups)] num_subgroups: u32,

    #[spirv(workgroup)] rms: &mut f16,
    #[spirv(workgroup)] subgroup_partials: &mut [f32; WORKGROUP_THREADS / SUBGROUP_THREADS],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q_combined: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] q_norm_w: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] k: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] k_norm_w: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] q: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] gate: &mut [f16],
    #[spirv(push_constant)] params: &Params,
) {
    let h = workgroup_id.x as usize;
    let hd = params.head_dim as usize;
    let n_q = params.n_head as usize;
    let is_q = h < n_q;
    let head = if is_q { h } else { h - n_q };
    let base = head * hd;
    let tid = local_id.x as usize;

    // --- per-head sum of squares reduction ---
    let mut partial = 0.0f16;
    if tid < hd {
        let v = if is_q {
            q_combined[head * 2 * hd + tid]
        } else {
            k[base + tid]
        };
        partial = v * v;
    }

    subgroup_partials[subgroup_id as usize] = subgroup_f_add(partial as f32);

    workgroup_memory_barrier_with_group_sync();

    if subgroup_id == 0 && subgroup_local_id < num_subgroups {
        *rms = (subgroup_f_add(subgroup_partials[subgroup_local_id as usize]) / hd as f32
            + params.epsilon)
            .sqrt() as f16;
    }

    workgroup_memory_barrier_with_group_sync();

    // --- apply norm + RoPE per even/odd pair ---
    let npairs = hd / 2;
    if tid < npairs {
        let d = tid * 2;
        let theta = params.pos as f32 / params.freq_base.powf((2.0 * d as f32) / hd as f32);
        let (c, s) = (theta.cos(), theta.sin());
        let rms = *rms as f32;

        if is_q {
            let src = head * 2 * hd;
            let a = q_combined[src + d] as f32;
            let b = q_combined[src + d + 1] as f32;
            let na = a / rms * q_norm_w[d] as f32;
            let nb = b / rms * q_norm_w[d + 1] as f32;
            q[base + d] = (na * c - nb * s) as f16;
            q[base + d + 1] = (na * s + nb * c) as f16;
            gate[base + d] = q_combined[src + hd + d];
            gate[base + d + 1] = q_combined[src + hd + d + 1];
        } else {
            let a = k[base + d] as f32;
            let b = k[base + d + 1] as f32;
            let na = a / rms * k_norm_w[d] as f32;
            let nb = b / rms * k_norm_w[d + 1] as f32;
            k[base + d] = (na * c - nb * s) as f16;
            k[base + d + 1] = (na * s + nb * c) as f16;
        }
    }
}
