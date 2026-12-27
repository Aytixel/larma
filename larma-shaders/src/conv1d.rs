use bytemuck::{Pod, Zeroable};
use glam::UVec3;
#[cfg(target_arch = "spirv")]
use spirv_std::num_traits::real::Real;
use spirv_std::spirv;

// ---------------------------------------------------------------------------
// conv1d (causal, with per-layer history kept on the GPU)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ConvParams {
    pub channels: u32,
    pub d_conv: u32,
}

/// Append the current `qkv` vector to the layer's conv history (a ring of the
/// last `d_conv - 1` vectors) and advance the valid count. Run *before*
/// `conv1d_compute` so the convolution window sees the newest sample.
///
/// Must be dispatched with enough workgroups that every channel is covered;
/// only the first workgroup updates the count.
#[spirv(compute(threads(256)))]
pub fn conv1d_update(
    #[spirv(workgroup_id)] workgroup_id: UVec3,
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] qkv: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] hist: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] count: &mut [u32],
    #[spirv(push_constant)] params: &ConvParams,
) {
    let ch = params.channels as usize;
    let dc = params.d_conv as usize;
    // The ring holds the full `d_conv`-wide window (the newest sample occupies
    // the last slot), so the compute pass can index slot `j` directly.
    let k = dc;
    let last = if k > 0 { k - 1 } else { 0 };
    let c = global_id.x as usize;
    if c >= ch {
        return;
    }

    // shift history left by one vector, then append the new sample at the end
    for i in 0..last {
        hist[i * ch + c] = hist[(i + 1) * ch + c];
    }
    hist[last * ch + c] = qkv[c];

    if workgroup_id.x == 0 && global_id.x == 0 {
        let v = count[0];
        count[0] = if v < k as u32 { v + 1 } else { v };
    }
}

/// Compute `conv_out[c] = silu(sum_j w[j,c] * window[j][c])`, where
/// `window` is the `d_conv`-length causal history (zero-padded at the front,
/// newest sample last).
#[spirv(compute(threads(256)))]
pub fn conv1d_compute(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 1, binding = 0)] w: &[f32],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 1)] hist: &[f32],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 2)] count: &[u32],
    #[spirv(storage_buffer, descriptor_set = 1, binding = 3)] out: &mut [f32],
    #[spirv(push_constant)] params: &ConvParams,
) {
    let c = global_id.x as usize;
    let ch = params.channels as usize;
    if c >= ch {
        return;
    }
    let dc = params.d_conv as usize;
    let valid = count[0] as i32;

    let mut acc = 0.0f32;
    for j in 0..dc {
        // Slot `j` holds sample `t - dc + 1 + j` once that sample has been
        // appended; earlier slots were never written and count as zero padding.
        let val = if valid - dc as i32 + j as i32 >= 0 {
            hist[j * ch + c]
        } else {
            0.0
        };
        acc += w[j * ch + c] * val;
    }

    let si = acc / (1.0 + (-acc).exp());
    out[c] = si;
}
