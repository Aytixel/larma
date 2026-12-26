use bytemuck::{Pod, Zeroable};
use spirv_std::{
    arch::{
        subgroup_shuffle_xor, workgroup_memory_barrier, workgroup_memory_barrier_with_group_sync,
    },
    glam::UVec3,
    spirv,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub rows: u32,
    pub cols: u32,
}

pub const WORKGROUP_THREADS: usize = 256;
const SUBGROUP_THREADS: usize = 32;

fn is_better(value: f16, index: u32, best_value: f16, best_index: u32) -> bool {
    value > best_value || (value == best_value && index < best_index)
}

fn subgroup_f_argmax(subgroup_size: u32, mut value: f16, mut index: u32) -> (f16, u32) {
    let mut mask = 1;

    while mask < subgroup_size {
        let other_value = subgroup_shuffle_xor(value as f32, mask) as f16;
        let other_index = subgroup_shuffle_xor(index, mask);

        if is_better(other_value, other_index, value, index) {
            value = other_value;
            index = other_index;
        };

        mask <<= 1;
    }

    (value, index)
}

#[spirv(compute(threads(256)))]
pub fn argmax_reduce(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(subgroup_id)] subgroup_id: u32,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,

    #[spirv(num_subgroups)] num_subgroups: u32,
    #[spirv(subgroup_size)] subgroup_size: u32,

    #[spirv(workgroup)] shared_values: &mut [f16; WORKGROUP_THREADS / SUBGROUP_THREADS],
    #[spirv(workgroup)] shared_indexes: &mut [u32; WORKGROUP_THREADS / SUBGROUP_THREADS],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] partial_values: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] partial_indexes: &mut [u32],
    #[spirv(push_constant)] params: &Params,
) {
    let index = workgroup_id.x * WORKGROUP_THREADS as u32 + local_id.x;
    let value = if index < params.cols {
        a[(index + workgroup_id.y * params.cols) as usize]
    } else {
        f16::NEG_INFINITY
    };

    let (best_value, best_index) = subgroup_f_argmax(subgroup_size, value, index);

    shared_values[subgroup_id as usize] = best_value;
    shared_indexes[subgroup_id as usize] = best_index;

    workgroup_memory_barrier();

    if subgroup_id == 0 && subgroup_local_id < num_subgroups {
        let (best_value, best_index) = subgroup_f_argmax(
            num_subgroups,
            shared_values[subgroup_local_id as usize],
            shared_indexes[subgroup_local_id as usize],
        );

        let index = (workgroup_id.x
            + workgroup_id.y * params.cols.div_ceil(WORKGROUP_THREADS as u32))
            as usize;

        partial_values[index] = best_value as f16;
        partial_indexes[index] = best_index;
    }
}

#[spirv(compute(threads(256)))]
pub fn argmax_select(
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,
    #[spirv(subgroup_id)] subgroup_id: u32,

    #[spirv(num_subgroups)] num_subgroups: u32,
    #[spirv(subgroup_size)] subgroup_size: u32,

    #[spirv(workgroup)] shared_values: &mut [f16; WORKGROUP_THREADS / SUBGROUP_THREADS],
    #[spirv(workgroup)] shared_indexes: &mut [u32; WORKGROUP_THREADS / SUBGROUP_THREADS],

    #[spirv(storage_buffer, descriptor_set = 1, binding = 0)] output: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 1)] partial_values: &[f16],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 2)] partial_indexes: &[u32],
    #[spirv(push_constant)] params: &Params,
) {
    let cols_groups = (params.cols as usize).div_ceil(WORKGROUP_THREADS);
    let start = workgroup_id.x as usize * cols_groups;
    let end = start + cols_groups;
    let mut best_value = partial_values[start];
    let mut best_index = partial_indexes[start];

    for offset in (start..end).step_by(WORKGROUP_THREADS) {
        let offset = local_id.x as usize + offset;

        if offset >= end {
            break;
        }

        let value = partial_values[offset];
        let index = partial_indexes[offset];

        if is_better(value, index, best_value, best_index) {
            best_value = value;
            best_index = index;
        }
    }

    let (best_value, best_index) = subgroup_f_argmax(subgroup_size, best_value, best_index);

    shared_values[subgroup_id as usize] = best_value;
    shared_indexes[subgroup_id as usize] = best_index;

    workgroup_memory_barrier_with_group_sync();

    if subgroup_id == 0 && subgroup_local_id < num_subgroups {
        let (_, best_index) = subgroup_f_argmax(
            num_subgroups,
            shared_values[subgroup_local_id as usize],
            shared_indexes[subgroup_local_id as usize],
        );

        if subgroup_local_id == 0 {
            output[workgroup_id.x as usize] = best_index;
        }
    }
}
