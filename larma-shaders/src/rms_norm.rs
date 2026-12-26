use bytemuck::{Pod, Zeroable};
use glam::UVec3;
use spirv_std::arch::{
    subgroup_f_add, workgroup_memory_barrier, workgroup_memory_barrier_with_group_sync,
};
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub n: u32,
    pub epsilon: f32,
}

pub const WORKGROUP_THREADS: usize = 256;
const SUBGROUP_THREADS: usize = 32;

/// Pass 1: each workgroup reduces its contiguous chunk of the row to one
/// partial sum of squares, written to `partials[workgroup_id]`.
#[spirv(compute(threads(256)))]
pub fn rms_norm_reduce(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(subgroup_id)] subgroup_id: u32,

    #[spirv(num_subgroups)] num_subgroups: u32,

    #[spirv(workgroup)] subgroup_partials: &mut [f16; WORKGROUP_THREADS / SUBGROUP_THREADS],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] partials: &mut [f16],
    #[spirv(push_constant)] params: &Params,
) {
    if global_id.x < params.n {
        let square = x[global_id.x as usize] * x[global_id.x as usize];
        subgroup_partials[subgroup_id as usize] = subgroup_f_add(square as f32) as f16;
    }

    workgroup_memory_barrier();

    if local_id.x == 0 {
        let mut total = 0.0;

        for k in 0..num_subgroups as usize {
            total += subgroup_partials[k];
        }

        partials[workgroup_id.x as usize] = total;
    }
}

/// Pass 2: fold the per-workgroup partials and normalize the row in place:
///
/// ```text
/// x[i] = x[i] / sqrt(mean(x^2) + epsilon)
/// ```
#[spirv(compute(threads(256)))]
pub fn rms_norm_normalize(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,
    #[spirv(subgroup_id)] subgroup_id: u32,

    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(num_subgroups)] num_subgroups: u32,

    #[spirv(workgroup)] rms: &mut f16,
    #[spirv(workgroup)] subgroup_partials: &mut [f32; WORKGROUP_THREADS / SUBGROUP_THREADS],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] partials: &[f16],
    #[spirv(push_constant)] params: &Params,
) {
    let mut partial = 0.0f16;

    for offset in (0..num_workgroups.x).step_by(WORKGROUP_THREADS) {
        let offset = local_id.x + offset;

        if offset >= num_workgroups.x {
            break;
        }

        partial += partials[offset as usize];
    }

    subgroup_partials[subgroup_id as usize] = subgroup_f_add(partial as f32);

    workgroup_memory_barrier_with_group_sync();

    if subgroup_id == 0 && subgroup_local_id < num_subgroups {
        *rms = (subgroup_f_add(subgroup_partials[subgroup_local_id as usize]) / params.n as f32
            + params.epsilon)
            .sqrt() as f16;
    }

    workgroup_memory_barrier_with_group_sync();

    if global_id.x < params.n {
        x[global_id.x as usize] /= *rms;
    }
}

/// Pass 2 variant that also multiplies by a learned per-element `w`:
///
/// ```text
/// x[i] = x[i] / sqrt(mean(x^2) + epsilon) * w[i]
/// ```
///
/// Reuses the `rms_norm_reduce` pass (same `partials` layout); only this
/// normalize stage is produced. `w` reads the same `n`-length slice as `x`.
#[spirv(compute(threads(256)))]
pub fn rms_norm_weighted_normalize(
    #[spirv(global_invocation_id)] global_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,
    #[spirv(subgroup_id)] subgroup_id: u32,

    #[spirv(num_workgroups)] num_workgroups: UVec3,
    #[spirv(num_subgroups)] num_subgroups: u32,

    #[spirv(workgroup)] rms: &mut f16,
    #[spirv(workgroup)] subgroup_partials: &mut [f32; WORKGROUP_THREADS / SUBGROUP_THREADS],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] partials: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] w: &[f16],
    #[spirv(push_constant)] params: &Params,
) {
    let mut partial = 0.0f16;

    for offset in (0..num_workgroups.x).step_by(WORKGROUP_THREADS) {
        let offset = local_id.x + offset;

        if offset >= num_workgroups.x {
            break;
        }

        partial += partials[offset as usize];
    }

    subgroup_partials[subgroup_id as usize] = subgroup_f_add(partial as f32);

    workgroup_memory_barrier_with_group_sync();

    if subgroup_id == 0 && subgroup_local_id < num_subgroups {
        *rms = (subgroup_f_add(subgroup_partials[subgroup_local_id as usize]) / params.n as f32
            + params.epsilon)
            .sqrt() as f16;
    }

    workgroup_memory_barrier_with_group_sync();

    if global_id.x < params.n {
        let i = global_id.x as usize;
        x[i] = x[i] / *rms * w[i];
    }
}
