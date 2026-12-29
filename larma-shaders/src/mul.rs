use glam::UVec3;
use spirv_std::spirv;

#[spirv(compute(threads(256)))]
pub fn mul(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],

    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] y: &[f32],
    #[spirv(push_constant)] n: &u32,
) {
    if global_id.x >= *n {
        return;
    }

    x[global_id.x as usize] *= y[global_id.x as usize];
}
