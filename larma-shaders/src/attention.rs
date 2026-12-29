use bytemuck::{Pod, Zeroable};
use glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::{arch::workgroup_memory_barrier_with_group_sync, spirv};

pub const WORKGROUP_THREADS: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    /// Position of the query token. The KV cache holds entries `0..=t`;
    /// because we always generate one token at a time, the causal mask is
    /// trivially satisfied (every cached entry is `<= t`).
    pub t: u32,
    /// Number of query heads.
    pub n_head: u32,
    /// Number of KV heads (grouped-query attention).
    pub n_head_kv: u32,
    pub head_dim: u32,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Fused attention over a single query token and the KV cache of one layer.
///
/// Buffer layouts (all `f32`):
/// - `q`:  `[n_head * head_dim]` (post-RoPE)
/// - `k`:  `[kv_cap * n_head_kv * head_dim]`
/// - `v`:  `[kv_cap * n_head_kv * head_dim]`
/// - `out`: `[n_head * head_dim]`
///
/// One workgroup per query head. Each query head `h` attends to its KV group
/// `g = h * n_head_kv / n_head`. A numerically-stable online softmax is used
/// so no full score matrix is materialized.
#[spirv(compute(threads(256)))]
pub fn attention(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,

    #[spirv(workgroup)] q_sh: &mut [f32; WORKGROUP_THREADS],
    #[spirv(workgroup)] score_sh: &mut [f32; WORKGROUP_THREADS],
    #[spirv(workgroup)] acc_sh: &mut [f32; WORKGROUP_THREADS],
    #[spirv(workgroup)] m_sh: &mut f32,
    #[spirv(workgroup)] l_sh: &mut f32,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] k: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] v: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    let kv_len = params.t + 1;
    let g = workgroup_id.x * params.n_head_kv / params.n_head;

    if local_id.x < params.head_dim {
        q_sh[local_id.x as usize] = q[(workgroup_id.x * params.head_dim + local_id.x) as usize];
        acc_sh[local_id.x as usize] = 0.0;
    }

    workgroup_memory_barrier_with_group_sync();

    // --- Pass 1: online softmax statistics (max + sum of exp) ---
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut chunk = 0u32;

    while chunk < kv_len {
        let j = chunk + local_id.x;
        let s = if j < kv_len {
            let base = (j * params.n_head_kv + g) * params.head_dim;
            let mut dot = 0.0f32;

            for d in 0..params.head_dim {
                dot += q_sh[d as usize] * k[(base + d) as usize];
            }

            dot * params.scale
        } else {
            f32::NEG_INFINITY
        };

        score_sh[local_id.x as usize] = s;
        workgroup_memory_barrier_with_group_sync();

        if local_id.x == 0 {
            let n = core::cmp::min(WORKGROUP_THREADS, (kv_len - chunk) as usize);

            for t in 0..n {
                let s = score_sh[t];
                let new_m = m.max(s);

                l = l * (m - new_m).exp() + (s - new_m).exp();
                m = new_m;
            }
        }

        workgroup_memory_barrier_with_group_sync();
        chunk += WORKGROUP_THREADS as u32;
    }

    if local_id.x == 0 {
        *m_sh = m;
        *l_sh = l;
    }

    workgroup_memory_barrier_with_group_sync();

    // --- Pass 2: weighted sum of V with softmax weights ---
    let m = *m_sh;
    let l = *l_sh;
    let mut chunk = 0u32;

    while chunk < kv_len {
        let j = chunk + local_id.x;
        let s = if j < kv_len {
            let base = (j * params.n_head_kv + g) * params.head_dim;
            let mut dot = 0.0f32;

            for d in 0..params.head_dim {
                dot += q_sh[d as usize] * k[(base + d) as usize];
            }

            dot * params.scale
        } else {
            f32::NEG_INFINITY
        };

        score_sh[local_id.x as usize] = s;
        workgroup_memory_barrier_with_group_sync();

        if local_id.x < params.head_dim {
            let n = core::cmp::min(WORKGROUP_THREADS, (kv_len - chunk) as usize);
            let mut sum = 0.0f32;

            for t in 0..n {
                let prob = (score_sh[t] - m).exp();
                let base =
                    ((chunk + t as u32) * params.n_head_kv + g) * params.head_dim + local_id.x;

                sum += prob * v[base as usize];
            }

            acc_sh[local_id.x as usize] += sum;
        }

        workgroup_memory_barrier_with_group_sync();
        chunk += WORKGROUP_THREADS as u32;
    }

    if local_id.x < params.head_dim {
        out[(workgroup_id.x * params.head_dim + local_id.x) as usize] =
            acc_sh[local_id.x as usize] / l;
    }
}
