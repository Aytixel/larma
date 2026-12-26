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
    let relu = if x > 0.0 { x } else { 0.0 };
    relu + (1.0 + (-x.abs()).exp()).ln()
}

/// Per-head gated delta-net recurrence + L2 normalization + gated norm.
/// Each workgroup handles one value head `hv`; only `local_id.x == 0` runs,
/// so the state recurrence is strictly serial and matches the CPU reference.
#[spirv(compute(threads(256)))]
pub fn delta_net(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(local_invocation_id)] local_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] conv_out: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] state: &mut [f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] z: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] ssm_norm: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] alpha: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 5)] beta_raw: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 6)] dt_bias: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 7)] a: &[f16],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 8)] out: &mut [f16],
    #[spirv(push_constant)] params: &DeltaParams,
) {
    if local_id.x != 0 {
        return;
    }

    let hv = workgroup_id.x as usize;
    let s = params.head_v_dim as usize;
    let hk = params.num_k_heads as usize;
    let ih = hv % hk;
    let key_dim = params.key_dim as usize;
    let base = hv * s * s;
    let hv_s = hv * s;
    let ih_s = ih * s;

    // L2 normalize q and k for this head's key group.
    let mut sq_q = 0.0f32;
    let mut sq_k = 0.0f32;
    for i in 0..s {
        let q = conv_out[ih_s + i] as f32;
        let k = conv_out[key_dim + ih_s + i] as f32;
        sq_q += q * q;
        sq_k += k * k;
    }
    let nq = (sq_q + params.epsilon).sqrt();
    let nk = (sq_k + params.epsilon).sqrt();

    let g = softplus_f(alpha[hv] as f32 + dt_bias[hv] as f32) * a[hv] as f32;
    let expg = g.exp();
    let b = 1.0 / (1.0 + (-beta_raw[hv] as f32).exp());

    // decay state
    for e in 0..s * s {
        state[base + e] = (state[base + e] as f32 * expg) as f16;
    }

    let scale = 1.0 / (s as f32).sqrt();

    // recurrence: delta/update
    for j in 0..s {
        let mut sum = 0.0f32;
        for i in 0..s {
            let ki = conv_out[key_dim + ih_s + i] as f32 / nk;
            sum += state[base + j * s + i] as f32 * ki;
        }
        let vj = conv_out[2 * key_dim + hv_s + j] as f32;
        let dj = (vj - sum) * b;
        for i in 0..s {
            let ki = conv_out[key_dim + ih_s + i] as f32 / nk;
            state[base + j * s + i] = (state[base + j * s + i] as f32 + dj * ki) as f16;
        }
    }

    // output + gated norm
    let mut sq = 0.0f32;
    for j in 0..s {
        let mut sum = 0.0f32;
        for i in 0..s {
            let qi = conv_out[ih_s + i] as f32 / nq;
            sum += state[base + j * s + i] as f32 * qi;
        }
        out[hv_s + j] = (sum * scale) as f16;
        let o = out[hv_s + j] as f32;
        sq += o * o;
    }
    let rms = (sq / s as f32 + params.epsilon).sqrt();
    for j in 0..s {
        let o = out[hv_s + j] as f32;
        let zi = z[hv_s + j] as f32;
        let zi_silu = zi / (1.0 + (-zi).exp());
        out[hv_s + j] = ((o / rms) * ssm_norm[j] as f32 * zi_silu) as f16;
    }
}
