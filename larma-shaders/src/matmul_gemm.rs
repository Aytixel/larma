use bytemuck::{Pod, Zeroable};
use spirv_std::{arch::workgroup_memory_barrier_with_group_sync, glam::UVec3, spirv};

/// Workgroup is 256 threads. Tile dims come from push constants at dispatch
/// time so the host can size the tile to the problem (e.g. one workgroup per
/// 32-row × 8-col block on 32-wide subgroups).
#[repr(C)]
#[derive(Debug, Clone, Copy, Zeroable, Pod)]
pub struct Params {
    pub rows_m: u32,
    pub cols_k: u32,
    pub cols_n: u32,
    /// Tile height: number of output rows per workgroup. Sized to the device
    /// subgroup size by the host so each tile row maps to whole subgroups.
    pub tile_m: u32,
    /// Tile width: number of output cols per workgroup (256 / tile_m).
    pub tile_n: u32,
    /// Number of subgroups in the workgroup (256 / subgroup_size).
    pub num_subgroups: u32,
}

/// Upper bound on the K-tile (fixed compile-time constant for the shared
/// buffers); the K loop always steps by this.
const K_TILE: u32 = 16;

#[spirv(compute(threads(256)))]
pub fn matmul_gemm(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,
    #[spirv(subgroup_id)] subgroup_id: u32,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,
    #[spirv(num_subgroups)] num_subgroups: u32,
    #[spirv(subgroup_size)] subgroup_size: u32,

    #[spirv(workgroup)] tile_a: &mut [f32; 256],
    #[spirv(workgroup)] tile_b: &mut [f32; 256],
    #[spirv(workgroup)] partials: &mut [f32; 8],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    let tile_m = params.tile_m;
    let tile_n = params.tile_n;

    let tile_row = workgroup_id.y * tile_m;
    let tile_col = workgroup_id.x * tile_n;

    // Each thread computes one output element of the tile.
    let local_row = local_id.x / tile_n;
    let local_col = local_id.x % tile_n;

    let mut acc = 0.0f32;

    for k_tile in 0..(params.cols_k + K_TILE - 1) / K_TILE {
        let k_offset = k_tile * K_TILE;

        // tile_a: tile_m × K_TILE — 256 threads load it.
        {
            let r = local_id.x / K_TILE;
            let c = local_id.x % K_TILE;
            let gr = tile_row + r;
            let gk = k_offset + c;
            tile_a[local_id.x as usize] = if r < tile_m && gk < params.cols_k && gr < params.rows_m
            {
                a[(gr * params.cols_k + gk) as usize]
            } else {
                0.0
            };
        }

        // tile_b: K_TILE × tile_n.
        {
            let r = local_id.x / tile_n;
            let c = local_id.x % tile_n;
            let gk = k_offset + r;
            let gc = tile_col + c;
            tile_b[local_id.x as usize] = if r < K_TILE && gk < params.cols_k && gc < params.cols_n
            {
                b[(gk * params.cols_n + gc) as usize]
            } else {
                0.0
            };
        }

        workgroup_memory_barrier_with_group_sync();

        for p in 0..K_TILE {
            acc += tile_a[(local_row * K_TILE + p) as usize]
                * tile_b[(p * tile_n + local_col) as usize];
        }

        workgroup_memory_barrier_with_group_sync();
    }

    // Subgroup reduce: each thread holds acc for one (local_row, local_col);
    // threads of the same row live in different subgroups when tile_n < 32,
    // so reduce across the whole workgroup via per-subgroup partials instead.
    let global_row = tile_row + local_row;
    let global_col = tile_col + local_col;

    if global_row < params.rows_m && global_col < params.cols_n {
        partials[subgroup_id as usize] = acc;
        workgroup_memory_barrier_with_group_sync();

        if subgroup_local_id == 0 {
            let mut total = 0.0;
            for k in 0..num_subgroups {
                total += partials[k as usize];
            }
            output[(global_row * params.cols_n + global_col) as usize] = total;
        }
        workgroup_memory_barrier_with_group_sync();
    }
}
