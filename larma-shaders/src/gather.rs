use bytemuck::{Pod, Zeroable};
use glam::UVec3;
use spirv_std::spirv;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub token: u32,
    pub hidden: u32,
}

/// Copy the embedding row for a single token into `out`.
#[spirv(compute(threads(256)))]
pub fn gather_embed(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] emb: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    let i = global_id.x as usize;
    if i < params.hidden as usize {
        out[i] = emb[params.token as usize * params.hidden as usize + i];
    }
}
