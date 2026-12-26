use bytemuck::{Pod, Zeroable};
use glam::UVec3;
use spirv_std::spirv;

/// Element-wise copy: `dst[i] = src[i]` for `i < n`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub n: u32,
}

#[spirv(compute(threads(256)))]
pub fn copy(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst: &mut [f16],
    #[spirv(push_constant)] params: &Params,
) {
    let i = global_id.x as usize;
    if i < params.n as usize {
        dst[i] = src[i];
    }
}
