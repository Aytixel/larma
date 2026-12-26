use anyhow::{Result, anyhow, ensure};

const BLOCK: usize = 32;

fn f16_le(data: &[u8], off: usize) -> f16 {
    f16::from_bits(u16::from_le_bytes([data[off], data[off + 1]]))
}

fn to_f16(v: f32) -> f16 {
    v as f16
}

/// Dequantize a tensor's raw bytes into `f16` values in the stored GGML
/// layout (column-major over `shape`).
///
/// Supported GGML types are the unquantized F32/F16/BF16 plus the simple
/// block quantizations Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1. K-quants and IQ
/// formats are rejected with a descriptive error.
pub fn dequant_to_f16(kind: u32, data: &[u8], numel: usize) -> Result<Vec<f16>> {
    match kind {
        0 => dequant_f32(data, numel),
        1 => dequant_f16(data, numel),
        30 => dequant_bf16(data, numel),
        2 => dequant_q4_0(data, numel),
        3 => dequant_q4_1(data, numel),
        6 => dequant_q5_0(data, numel),
        7 => dequant_q5_1(data, numel),
        8 => dequant_q8_0(data, numel),
        9 => dequant_q8_1(data, numel),
        _ => Err(anyhow!(
            "unsupported GGUF tensor type {kind} (supported: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1); \
             convert the model to Q8_0 or F16 before loading"
        )),
    }
}

fn dequant_f32(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(data.len() >= numel * 4, "F32 tensor data too short");
    Ok((0..numel)
        .map(|i| {
            to_f16(f32::from_le_bytes(
                data[i * 4..i * 4 + 4].try_into().unwrap(),
            ))
        })
        .collect())
}

fn dequant_f16(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(data.len() >= numel * 2, "F16 tensor data too short");
    let mut out = vec![0.0f16; numel];
    for i in 0..numel {
        out[i] = f16_le(data, i * 2);
    }
    Ok(out)
}

fn dequant_bf16(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(data.len() >= numel * 2, "BF16 tensor data too short");
    Ok((0..numel)
        .map(|i| {
            let bits = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
            to_f16(f32::from_bits((bits as u32) << 16))
        })
        .collect())
}

fn dequant_q4_0(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(
        numel % BLOCK == 0,
        "Q4_0 requires a multiple of 32 elements"
    );
    let nb = numel / BLOCK;
    ensure!(data.len() >= nb * 18, "Q4_0 tensor data too short");

    let mut out = vec![0.0f16; numel];
    for b in 0..nb {
        let d = f16_le(data, b * 18) as f32;
        let base = b * 18 + 2;
        for i in 0..BLOCK {
            let byte = data[base + i / 2];
            let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let q = nib as i8 - 8;
            out[b * BLOCK + i] = to_f16(d * q as f32);
        }
    }
    Ok(out)
}

fn dequant_q4_1(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(
        numel % BLOCK == 0,
        "Q4_1 requires a multiple of 32 elements"
    );
    let nb = numel / BLOCK;
    ensure!(data.len() >= nb * 20, "Q4_1 tensor data too short");

    let mut out = vec![0.0f16; numel];
    for b in 0..nb {
        let d = f16_le(data, b * 20) as f32;
        let m = f16_le(data, b * 20 + 2) as f32;
        let base = b * 20 + 4;
        for i in 0..BLOCK {
            let byte = data[base + i / 2];
            let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            out[b * BLOCK + i] = to_f16(d * nib as f32 + m);
        }
    }
    Ok(out)
}

fn dequant_q5_0(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(
        numel % BLOCK == 0,
        "Q5_0 requires a multiple of 32 elements"
    );
    let nb = numel / BLOCK;
    ensure!(data.len() >= nb * 22, "Q5_0 tensor data too short");

    let mut out = vec![0.0f16; numel];
    for b in 0..nb {
        let d = f16_le(data, b * 22) as f32;
        let base = b * 22 + 2;
        for i in 0..BLOCK {
            let hi = (data[base + i / 8] >> (i % 8)) & 1;
            let byte = data[base + 4 + i / 2];
            let lo = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let q = ((hi << 4) | lo) as i32 - 16;
            out[b * BLOCK + i] = to_f16(d * q as f32);
        }
    }
    Ok(out)
}

fn dequant_q5_1(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(
        numel % BLOCK == 0,
        "Q5_1 requires a multiple of 32 elements"
    );
    let nb = numel / BLOCK;
    ensure!(data.len() >= nb * 24, "Q5_1 tensor data too short");

    let mut out = vec![0.0f16; numel];
    for b in 0..nb {
        let d = f16_le(data, b * 24) as f32;
        let m = f16_le(data, b * 24 + 2) as f32;
        let base = b * 24 + 4;
        for i in 0..BLOCK {
            let hi = (data[base + i / 8] >> (i % 8)) & 1;
            let byte = data[base + 4 + i / 2];
            let lo = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let q = ((hi << 4) | lo) as i32;
            out[b * BLOCK + i] = to_f16(d * q as f32 + m);
        }
    }
    Ok(out)
}

fn dequant_q8_0(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(
        numel % BLOCK == 0,
        "Q8_0 requires a multiple of 32 elements"
    );
    let nb = numel / BLOCK;
    ensure!(data.len() >= nb * 34, "Q8_0 tensor data too short");

    let mut out = vec![0.0f16; numel];
    for b in 0..nb {
        let d = f16_le(data, b * 34) as f32;
        let base = b * 34 + 2;
        for i in 0..BLOCK {
            let q = data[base + i] as i8;
            out[b * BLOCK + i] = to_f16(d * q as f32);
        }
    }
    Ok(out)
}

fn dequant_q8_1(data: &[u8], numel: usize) -> Result<Vec<f16>> {
    ensure!(
        numel % BLOCK == 0,
        "Q8_1 requires a multiple of 32 elements"
    );
    let nb = numel / BLOCK;
    ensure!(data.len() >= nb * 36, "Q8_1 tensor data too short");

    let mut out = vec![0.0f16; numel];
    for b in 0..nb {
        let d = f16_le(data, b * 36) as f32;
        let base = b * 36 + 4; // skip d and s
        for i in 0..BLOCK {
            let q = data[base + i] as i8;
            out[b * BLOCK + i] = to_f16(d * q as f32);
        }
    }
    Ok(out)
}

/// Convert a 2D tensor from the stored column-major flow (`ne[0] = in`,
/// `ne[1] = out`) to a row-major `[out, in]` layout.
///
/// The compute kernels expect row-major matrices, so this is the repack
/// performed once at load time.
pub fn to_row_major_2d(flat: &[f16], in_dim: usize, out_dim: usize) -> Vec<f16> {
    debug_assert_eq!(flat.len(), in_dim * out_dim);

    let mut row_major = Vec::with_capacity(in_dim * out_dim);
    for r in 0..out_dim {
        for c in 0..in_dim {
            row_major.push(flat[c * out_dim + r]);
        }
    }
    row_major
}
