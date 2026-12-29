use bytemuck::{Pod, Zeroable};
use glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub token: u32,
    pub hidden: u32,
}

/// Copy the embedding row for a single token into `output`.
#[spirv(compute(threads(256)))]
pub fn gather_embedding(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] embedding: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] output: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    if global_id.x >= params.hidden {
        return;
    }

    output[global_id.x as usize] = embedding[(params.token * params.hidden + global_id.x) as usize];
}
