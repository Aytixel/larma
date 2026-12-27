use bytemuck::{Pod, Zeroable};
use glam::UVec3;
use spirv_std::spirv;

/// Raw tensor bytes are uploaded as `u32` words; the dequant kernel reads the
/// byte stream, dequantizes and writes `f32` in the row-major `[out, in]`
/// layout the GEMM kernels expect.
///
/// Supported GGML types: F32(0), F16(1), BF16(30), Q8_0(8), and the K-quants
/// Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), Q8_K(15).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Params {
    pub kind: u32,
    pub out_rows: u32,
    pub in_cols: u32,
    /// First output row of this chunk within the full tensor (chunked LM
    /// head). Raw bytes are indexed from global element `row_start * in_cols`.
    pub row_start: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherParams {
    pub token: u32,
    pub hidden: u32,
    pub vocab: u32,
    pub kind: u32,
}

/// Superblock size shared by every quant format (256 elements per block).
pub const QK_K: usize = 256;
const SCALE_SIZE: usize = 12;
const B_Q2K: usize = 84;
const B_Q3K: usize = 110;
const B_Q4K: usize = 144;
const B_Q5K: usize = 176;
const B_Q6K: usize = 210;
const B_Q8K: usize = 292;

#[inline(always)]
fn rd_u8(buf: &[u32], byte: usize) -> u8 {
    let w = buf[byte >> 2];
    ((w >> ((byte & 3) << 3)) & 0xFF) as u8
}

#[inline(always)]
fn rd_u16(buf: &[u32], byte: usize) -> u16 {
    rd_u8(buf, byte) as u16 | ((rd_u8(buf, byte + 1) as u16) << 8)
}

#[inline(always)]
fn rd_f16(buf: &[u32], byte: usize) -> f32 {
    f16::from_bits(rd_u16(buf, byte)) as f32
}

#[inline(always)]
fn rd_f32(buf: &[u32], byte: usize) -> f32 {
    f32::from_bits(
        rd_u8(buf, byte) as u32
            | (rd_u8(buf, byte + 1) as u32) << 8
            | (rd_u8(buf, byte + 2) as u32) << 16
            | (rd_u8(buf, byte + 3) as u32) << 24,
    )
}

#[inline(always)]
fn sign_i8(v: u8) -> i8 {
    v as i8
}

#[inline(always)]
fn get_scale_min_k4(j: usize, scales: &[u32], base: usize) -> (u8, u8) {
    let q = |i: usize| rd_u8(scales, base + i);
    if j < 4 {
        (q(j) & 63, q(j + 4) & 63)
    } else {
        let d = (q(j + 4) & 0x0F) | ((q(j - 4) >> 6) << 4);
        let m = (q(j + 4) >> 4) | ((q(j) >> 6) << 4);
        (d, m)
    }
}

/// Q2_K: 256 elements, 84 bytes. Layout: d,dmin (f16), scales[16], qs[64].
#[inline(always)]
fn block_q2_k(buf: &[u32], bo: usize, y: &mut [f32; QK_K]) {
    let d = rd_f16(buf, bo);
    let min = rd_f16(buf, bo + 2);
    let scales_base = bo + 4;
    let qs_base = bo + 20;
    for e in 0..QK_K {
        let ngroup = e / 128;
        let local = e % 128;
        let j = local / 32;
        let within = local % 32;
        let l = within % 16;
        let second = within >= 16;
        let qb = rd_u8(buf, qs_base + ngroup * 32 + if second { 16 } else { 0 } + l);
        let nib = (qb >> (j * 2)) & 3;
        let sc = rd_u8(
            buf,
            scales_base + ngroup * 8 + j * 2 + if second { 1 } else { 0 },
        );
        let dl = d * (sc & 0x0F) as f32;
        let ml = min * (sc >> 4) as f32;
        y[e] = dl * nib as f32 - ml;
    }
}

/// Q3_K: 256 elements, 110 bytes. Layout: hmask[32], qs[64], scales[12], d.
#[inline(always)]
fn block_q3_k(buf: &[u32], bo: usize, y: &mut [f32; QK_K]) {
    let d = rd_f16(buf, bo + 108);
    let hmask_base = bo;
    let qs_base = bo + 32;
    let scales_base = bo + 96;

    // unpack 12 scale bytes into 16 int8 (llama.cpp aux repack)
    let b = |i: usize| rd_u8(buf, scales_base + i) as u32;
    let mut aux = [0u32; 4];
    aux[0] = b(0) | b(1) << 8 | b(2) << 16 | b(3) << 24;
    aux[1] = b(4) | b(5) << 8 | b(6) << 16 | b(7) << 24;
    aux[2] = b(8) | b(9) << 8 | b(10) << 16 | b(11) << 24;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
    let scale = |i: usize| sign_i8(((aux[i >> 2] >> ((i & 3) * 8)) & 0xFF) as u8);

    for e in 0..QK_K {
        let ngroup = e / 128;
        let local = e % 128;
        let j = local / 32;
        let within = local % 32;
        let l = within % 16;
        let second = within >= 16;
        let off = ngroup * 32 + if second { 16 } else { 0 } + l;
        let qb = rd_u8(buf, qs_base + off);
        let hb = rd_u8(buf, hmask_base + off);
        let m = 1u8 << (ngroup * 4 + j);
        let nib = (qb >> (j * 2)) & 3;
        let sub = if hb & m != 0 { 0i32 } else { 4 };
        let dl = d * (scale(ngroup * 8 + j * 2 + if second { 1 } else { 0 }) as f32 - 32.0);
        y[e] = dl * (nib as i32 - sub) as f32;
    }
}

/// Q4_K: 256 elements, 144 bytes. Layout: d,dmin (f16), scales[12], qs[128].
#[inline(always)]
fn block_q4_k(buf: &[u32], bo: usize, y: &mut [f32; QK_K]) {
    let d = rd_f16(buf, bo);
    let min = rd_f16(buf, bo + 2);
    let scales_base = bo + 4;
    let qs_base = bo + 4 + SCALE_SIZE;
    for e in 0..QK_K {
        let s = e / 64;
        let half = (e % 64) / 32;
        let l = e % 32;
        let byte = rd_u8(buf, qs_base + s * 32 + l);
        let nib = if half == 0 { byte & 0x0F } else { byte >> 4 };
        let (sc, m) = get_scale_min_k4(s * 2 + half, buf, scales_base);
        y[e] = d * sc as f32 * nib as f32 - min * m as f32;
    }
}

/// Q5_K: 256 elements, 176 bytes. Layout: d,dmin (f16), scales[12], qh[32], qs[128].
#[inline(always)]
fn block_q5_k(buf: &[u32], bo: usize, y: &mut [f32; QK_K]) {
    let d = rd_f16(buf, bo);
    let min = rd_f16(buf, bo + 2);
    let scales_base = bo + 4;
    let qh_base = bo + 16;
    let qs_base = bo + 48;
    for e in 0..QK_K {
        let s = e / 64;
        let half = (e % 64) / 32;
        let l = e % 32;
        let ql = rd_u8(buf, qs_base + s * 32 + l);
        let qh = rd_u8(buf, qh_base + l);
        let u = 1u8 << (s * 2 + half);
        let nib = if half == 0 { ql & 0x0F } else { ql >> 4 };
        let hi = if qh & u != 0 { 16 } else { 0 };
        let (sc, m) = get_scale_min_k4(s * 2 + half, buf, scales_base);
        y[e] = d * sc as f32 * (nib as f32 + hi as f32) - min * m as f32;
    }
}

/// Q6_K: 256 elements, 210 bytes. Layout: ql[128], qh[64], scales[16], d.
#[inline(always)]
fn block_q6_k(buf: &[u32], bo: usize, y: &mut [f32; QK_K]) {
    let d = rd_f16(buf, bo + 208);
    let ql_base = bo;
    let qh_base = bo + 128;
    let sc_base = bo + 192;
    for e in 0..QK_K {
        let ngroup = e / 128;
        let local = e % 128;
        let l = local % 32;
        let qpair = local / 32;
        let ql = rd_u8(buf, ql_base + ngroup * 64 + (qpair % 2) * 32 + l);
        let qh = rd_u8(buf, qh_base + ngroup * 32 + l);
        let shift = (qpair * 2) as u32;
        let nib = ((ql as u32) & 0x0F) | (((qh as u32 >> shift) & 0x03) << 4);
        let q = nib as i32 - 32;
        let sc = rd_u8(buf, sc_base + ngroup * 8 + l / 16 + qpair * 2) as i8;
        y[e] = d * sc as f32 * q as f32;
    }
}

/// Q8_K: 256 elements, 292 bytes. Layout: d (f32), qs[256].
#[inline(always)]
fn block_q8_k(buf: &[u32], bo: usize, y: &mut [f32; QK_K]) {
    let d = rd_f32(buf, bo);
    for e in 0..QK_K {
        let q = rd_u8(buf, bo + 4 + e) as i8;
        y[e] = d * q as f32;
    }
}

/// Dequantize the element at flat (column-major) index `flat`.
#[inline(always)]
fn decode_elem(raw: &[u32], kind: u32, flat: usize) -> f32 {
    let mut y = [0.0f32; QK_K];
    match kind {
        0 => rd_f32(raw, flat * 4),
        1 => rd_f16(raw, flat * 2),
        30 => {
            let u = rd_u16(raw, flat * 2);
            f32::from_bits((u as u32) << 16)
        }
        8 => {
            let block = flat / 32;
            let e = flat % 32;
            let d = rd_f16(raw, block * 34);
            let q = rd_u8(raw, block * 34 + 2 + e) as i8;
            d * q as f32
        }
        10 => {
            let block = flat / QK_K;
            block_q2_k(raw, block * B_Q2K, &mut y);
            y[flat % QK_K]
        }
        11 => {
            let block = flat / QK_K;
            block_q3_k(raw, block * B_Q3K, &mut y);
            y[flat % QK_K]
        }
        12 => {
            let block = flat / QK_K;
            block_q4_k(raw, block * B_Q4K, &mut y);
            y[flat % QK_K]
        }
        13 => {
            let block = flat / QK_K;
            block_q5_k(raw, block * B_Q5K, &mut y);
            y[flat % QK_K]
        }
        14 => {
            let block = flat / QK_K;
            block_q6_k(raw, block * B_Q6K, &mut y);
            y[flat % QK_K]
        }
        15 => {
            let block = flat / QK_K;
            block_q8_k(raw, block * B_Q8K, &mut y);
            y[flat % QK_K]
        }
        _ => 0.0,
    }
}

#[spirv(compute(threads(256)))]
pub fn dequant(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] raw: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    let id = global_id.x as usize;
    let numel = params.out_rows as usize * params.in_cols as usize;
    if id >= numel {
        return;
    }

    // GGUF stores 2D weights column-major with dims `[in, out]`, i.e. every
    // output row is a contiguous run of `in_cols` elements — the same order as
    // the row-major `[out, in]` scratch the GEMM kernels read. So chunk element
    // `id` lives at global element `row_start * in_cols + id`.
    let flat = params.row_start as usize * params.in_cols as usize + id;

    out[id] = decode_elem(raw, params.kind, flat);
}

/// Block-parallel variant of [`dequant`] for the K-quants: one thread per
/// 256-element superblock. Each thread decodes its block once into registers
/// and scatters the 256 f32 values to their row-major output positions,
/// instead of one thread per element re-decoding the whole block (~256x less
/// redundant work than the element-parallel kernel).
///
/// Blocks are indexed in the column-major flat order, so `flat = blk*256 + e`
/// and the row-major position is recovered with one div/mod per element.
#[spirv(compute(threads(256)))]
pub fn dequant_blocks(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] raw: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
    #[spirv(push_constant)] params: &Params,
) {
    let blk = global_id.x as usize;
    let out_rows = params.out_rows as usize;
    let in_cols = params.in_cols as usize;
    let numel = out_rows * in_cols;
    let base = blk * QK_K;
    if base >= numel {
        return;
    }

    // Blocks are indexed in the full tensor's flat order (a chunk starts at
    // `row_start`); the scatter target stays chunk-local.
    let gblk = params.row_start as usize * in_cols / QK_K + blk;

    let mut y = [0.0f32; QK_K];
    match params.kind {
        10 => block_q2_k(raw, gblk * B_Q2K, &mut y),
        11 => block_q3_k(raw, gblk * B_Q3K, &mut y),
        12 => block_q4_k(raw, gblk * B_Q4K, &mut y),
        13 => block_q5_k(raw, gblk * B_Q5K, &mut y),
        14 => block_q6_k(raw, gblk * B_Q6K, &mut y),
        15 => block_q8_k(raw, gblk * B_Q8K, &mut y),
        _ => return,
    }

    for e in 0..QK_K {
        if base + e < numel {
            out[base + e] = y[e];
        }
    }
}

/// Gather and dequantize a single embedding row `[hidden]` (row-major
/// `[vocab, hidden]`) from raw `u32` bytes. Keeps the embedding table as
/// compact quantized data instead of resident f32.
#[spirv(compute(threads(256)))]
pub fn gather_embed_dequant(
    #[spirv(global_invocation_id)] global_id: UVec3,

    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] raw: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
    #[spirv(push_constant)] params: &GatherParams,
) {
    let c = global_id.x as usize;
    if c < params.hidden as usize {
        // GGUF dims `[hidden, vocab]` column-major: token `t`'s row is the
        // contiguous run at `t * hidden`.
        let flat = params.token as usize * params.hidden as usize + c;
        out[c] = decode_elem(raw, params.kind, flat);
    }
}
