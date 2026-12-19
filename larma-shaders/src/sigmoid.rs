use glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

#[spirv(compute(threads(256)))]
pub fn sigmoid(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f16],
    #[spirv(push_constant)] n: &u32,
) {
    let global_thead_id = global_id.x as usize;

    if global_thead_id < *n as usize {
        x[global_thead_id] = 1.0 / (1.0 + (-x[global_thead_id] as f32).exp() as f16);
    }
}
