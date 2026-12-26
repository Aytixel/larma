use bytemuck::{Pod, Zeroable};
use glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

/// Multiply the (un-gated) attention output element-wise by `sigmoid(gate)`:
///
/// ```text
/// out[i] = attn[i] * sigmoid(gate[i])
/// ```
///
/// Element-wise; dispatched over `n_head * head_dim` elements.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub n: u32,
}

#[spirv(compute(threads(256)))]
pub fn gated_attention(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] attn: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] gate: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f16],
    #[spirv(push_constant)] params: &Params,
) {
    let i = global_id.x as usize;
    if i < params.n as usize {
        let g = gate[i] as f32;
        let sg = 1.0 / (1.0 + (-g).exp());
        out[i] = (attn[i] as f32 * sg) as f16;
    }
}
