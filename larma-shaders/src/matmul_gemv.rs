use bytemuck::{Pod, Zeroable};
use spirv_std::{arch::workgroup_memory_barrier_with_group_sync, glam::UVec3, spirv};

const WORKGROUP_THREADS: u32 = 256;
const TILE: u32 = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, Zeroable, Pod)]
pub struct Params {
    pub rows: u32,
    pub cols: u32,
}

#[spirv(compute(threads(256)))]
pub fn matmul_gemv(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] local_index: u32,

    #[spirv(workgroup)] shared_x: &mut [f16; TILE as usize],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(push_constant)] params: &Params,
) {
    let row = workgroup_id.x * WORKGROUP_THREADS + local_index;

    let mut acc = 0.0f16;

    for tile in 0..(params.cols + TILE - 1) / TILE {
        let col = tile * TILE + local_index;

        shared_x[local_index as usize] = if col < params.cols {
            x[col as usize]
        } else {
            0.0
        };

        workgroup_memory_barrier_with_group_sync();

        if row < params.rows {
            for j in 0..TILE {
                let global_col = tile * TILE + j;

                if global_col < params.cols {
                    acc += a[(row * params.cols + global_col) as usize] * shared_x[j as usize];
                }
            }
        }

        workgroup_memory_barrier_with_group_sync();
    }

    if row < params.rows {
        output[row as usize] = acc;
    }
}
