use bytemuck::{Pod, Zeroable};
use spirv_std::{
    arch::{subgroup_f_add, workgroup_memory_barrier_with_group_sync},
    glam::UVec3,
    spirv,
};

/// Workgroup size is fixed at 256 (the spirv-std compute(threads) attribute).
/// Tile width (cols processed per iteration) is sized at dispatch time to a
/// whole number of subgroups; the host queries the device's subgroup size and
/// passes `cols_per_iteration` so each thread handles exactly one element per
/// iteration with no idle lanes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Zeroable, Pod)]
pub struct Params {
    pub rows: u32,
    pub cols: u32,
    /// Columns consumed per iteration; must be ≤ 256 and a multiple of the
    /// device subgroup size (e.g. 256 on 32-wide subgroups, 128 on 64-wide).
    pub cols_per_iteration: u32,
}

/// Upper bound on the shared x tile (host clamps `cols_per_iteration` to this).
const MAX_TILE: u32 = 256;
/// Maximum number of subgroups in a 256-thread workgroup (subgroup size ≥ 32).
const MAX_SUBGROUPS: usize = 8;

/// One workgroup per output row. Each iteration cooperatively loads a tile of
/// `cols_per_iteration` x values into shared memory; each thread then
/// multiplies its element of `a` by the shared x value and accumulates. The
/// per-thread partial is a subgroup reduce, and the per-subgroup partials are
/// folded by one thread.
#[spirv(compute(threads(256)))]
pub fn matmul_gemv(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_index)] local_index: u32,
    #[spirv(subgroup_id)] subgroup_id: u32,
    #[spirv(subgroup_local_invocation_id)] subgroup_local_id: u32,
    #[spirv(num_subgroups)] num_subgroups: u32,

    #[spirv(workgroup)] shared_x: &mut [f32; MAX_TILE as usize],
    #[spirv(workgroup)] partials: &mut [f32; MAX_SUBGROUPS],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] output: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    if workgroup_id.x >= params.rows {
        return;
    }

    let row_base = workgroup_id.x * params.cols;
    let mut acc = 0.0f32;

    for t in 0..params.cols.div_ceil(params.cols_per_iteration) {
        let col = t * params.cols_per_iteration + local_index;

        // Cooperative load of the x tile into shared memory.
        shared_x[local_index as usize] = if col < params.cols {
            x[col as usize]
        } else {
            0.0
        };

        workgroup_memory_barrier_with_group_sync();

        // Each thread handles one element of the tile (local_index < tile ≤ 256).
        if local_index < params.cols_per_iteration && col < params.cols {
            acc += a[(row_base + col) as usize] * shared_x[local_index as usize];
        }

        workgroup_memory_barrier_with_group_sync();
    }

    // Subgroup reduce, then fold the per-subgroup partials.
    partials[subgroup_id as usize] = subgroup_f_add(acc);

    workgroup_memory_barrier_with_group_sync();

    if subgroup_id == 0 && subgroup_local_id == 0 {
        let mut total = 0.0;

        for k in 0..num_subgroups {
            total += partials[k as usize];
        }

        output[workgroup_id.x as usize] = total;
    }
}
