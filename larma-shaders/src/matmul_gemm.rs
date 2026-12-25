use bytemuck::{Pod, Zeroable};
use spirv_std::{arch::workgroup_memory_barrier_with_group_sync, glam::UVec3, spirv};

pub const TILE: u32 = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Zeroable, Pod)]
pub struct Params {
    pub rows_m: u32,
    pub cols_k: u32,
    pub cols_n: u32,
}

fn compute_tile(
    local_index: u32,
    buffer: &[f16],
    params_row: u32,
    params_col: u32,
    tile_buffer: &mut [f16; (TILE * TILE) as usize],
    tile_row: u32,
    tile_col: u32,
) {
    tile_buffer[local_index as usize] = if tile_row < params_row && tile_col < params_col {
        buffer[(tile_row * params_col + tile_col) as usize]
    } else {
        0.0
    };
}

#[spirv(compute(threads(256)))]
pub fn matmul_gemm(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] local_index: u32,

    #[spirv(workgroup)] tile_a: &mut [f16; (TILE * TILE) as usize],
    #[spirv(workgroup)] tile_b: &mut [f16; (TILE * TILE) as usize],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f16],
    #[spirv(push_constant)] params: &Params,
) {
    let tile_row = workgroup_id.y * TILE;
    let tile_col = workgroup_id.x * TILE;

    let local_row = local_index / TILE;
    let local_col = local_index % TILE;

    let mut acc = 0.0f16;

    for k_tile in 0..(params.cols_k + TILE - 1) / TILE {
        let k_offset = k_tile * TILE;

        compute_tile(
            local_index,
            a,
            params.rows_m,
            params.cols_k,
            tile_a,
            tile_row + local_row,
            k_offset + local_col,
        );
        compute_tile(
            local_index,
            b,
            params.cols_k,
            params.cols_n,
            tile_b,
            k_offset + local_row,
            tile_col + local_col,
        );

        workgroup_memory_barrier_with_group_sync();

        for p in 0..TILE {
            acc +=
                tile_a[(local_row * TILE + p) as usize] * tile_b[(p * TILE + local_col) as usize];
        }

        workgroup_memory_barrier_with_group_sync();
    }

    let global_row = tile_row + local_row;
    let global_col = tile_col + local_col;

    if global_row < params.rows_m && global_col < params.cols_n {
        output[(global_row * params.cols_n + global_col) as usize] = acc;
    }
}
