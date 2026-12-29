use bytemuck::{Pod, Zeroable};
use glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

// ---------------------------------------------------------------------------
// gated delta-net recurrence (one workgroup per value head, one active thread)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DeltaParams {
    pub head_v_dim: u32, // S (== head_k_dim, asserted at load)
    pub num_v_heads: u32,
    pub num_k_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub epsilon: f32,
}

#[inline(always)]
fn softplus_f(x: f32) -> f32 {
    x.max(0.0) + (1.0 + (-x.abs()).exp()).ln()
}

/// Per-head gated delta-net recurrence + L2 normalization + gated norm.
/// Each workgroup handles one value head `hv`; only `local_id.x == 0` runs,
/// so the state recurrence is strictly serial and matches the CPU reference.
#[spirv(compute(threads(256)))]
pub fn delta_net(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] conv_out: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] state: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] z: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ssm_norm: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] alpha: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] beta_raw: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] dt_bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out: &mut [f32],
    #[spirv(push_constant)] params: &DeltaParams,
) {
    if local_id.x != 0 {
        return;
    }

    let ih = workgroup_id.x % params.num_k_heads;
    let base = workgroup_id.x * params.head_v_dim * params.head_v_dim;
    let hv_s = workgroup_id.x * params.head_v_dim;
    let ih_s = ih * params.head_v_dim;

    // L2 normalize q and k for this head's key group.
    let mut sq_q = 0.0f32;
    let mut sq_k = 0.0f32;

    for i in 0..params.head_v_dim {
        let q = conv_out[(ih_s + i) as usize];
        let k = conv_out[(params.key_dim + ih_s + i) as usize];

        sq_q += q * q;
        sq_k += k * k;
    }

    let nq = (sq_q + params.epsilon).sqrt();
    let nk = (sq_k + params.epsilon).sqrt();

    let g = softplus_f(alpha[workgroup_id.x as usize] + dt_bias[workgroup_id.x as usize])
        * a[workgroup_id.x as usize];
    let expg = g.exp();
    let b = 1.0 / (1.0 + (-beta_raw[workgroup_id.x as usize]).exp());

    // decay state
    for e in 0..params.head_v_dim * params.head_v_dim {
        state[(base + e) as usize] *= expg;
    }

    let scale = 1.0 / (params.head_v_dim as f32).sqrt();

    // recurrence: delta/update
    for j in 0..params.head_v_dim {
        let mut sum = 0.0f32;

        for i in 0..params.head_v_dim {
            let ki = conv_out[(params.key_dim + ih_s + i) as usize] / nk;

            sum += state[(base + j * params.head_v_dim + i) as usize] * ki;
        }

        let vj = conv_out[(2 * params.key_dim + hv_s + j) as usize];
        let dj = (vj - sum) * b;

        for i in 0..params.head_v_dim {
            let ki = conv_out[(params.key_dim + ih_s + i) as usize] / nk;

            state[(base + j * params.head_v_dim + i) as usize] += dj * ki;
        }
    }

    // output + gated norm
    let mut sq = 0.0f32;

    for j in 0..params.head_v_dim {
        let mut sum = 0.0f32;

        for i in 0..params.head_v_dim {
            let qi = conv_out[(ih_s + i) as usize] / nq;

            sum += state[(base + j * params.head_v_dim + i) as usize] * qi;
        }

        out[(hv_s + j) as usize] = sum * scale;

        let o = out[(hv_s + j) as usize];

        sq += o * o;
    }
    let rms = (sq / params.head_v_dim as f32 + params.epsilon).sqrt();
    for j in 0..params.head_v_dim {
        let zi = z[(hv_s + j) as usize];

        out[(hv_s + j) as usize] =
            (out[(hv_s + j) as usize] / rms) * ssm_norm[j as usize] * (zi / (1.0 + (-zi).exp()));
    }
}
