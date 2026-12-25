#![feature(f16)]

use std::path::Path;

use anyhow::Context;
use gguf_rs::get_gguf_container;
use shimmytok::Tokenizer;

use crate::vulkan::{Backend, Device};

mod vulkan;

fn matmul_gemm_ref(a: &[f16], b: &[f16], rows_m: usize, cols_k: usize, cols_n: usize) -> Vec<f16> {
    (0..rows_m)
        .flat_map(|m| {
            (0..cols_n).map(move |n| {
                let mut sum = 0.0f32;
                for k in 0..cols_k {
                    sum += a[m * cols_k + k] as f32 * b[k * cols_n + n] as f32;
                }
                sum as f16
            })
        })
        .collect()
}

fn check_matmul_gemv(device: &Device) -> anyhow::Result<()> {
    let (rows, cols) = (37u32, 1000u32);

    let x: Vec<f16> = (0..cols as usize)
        .map(|i| ((i % 13) as f32 * 0.25 - 1.5) as f16)
        .collect();
    let w: Vec<f16> = (0..rows as usize * cols as usize)
        .map(|i| ((i % 7) as f32 * 0.5 - 1.0) as f16)
        .collect();

    let expected: Vec<f16> = (0..rows as usize)
        .map(|row| {
            let sum: f32 = (0..cols as usize)
                .map(|k| x[k] as f32 * w[row * cols as usize + k] as f32)
                .sum();
            sum as f16
        })
        .collect();

    let buf_x = device.create_buffer_from(&x)?;
    let buf_w = device.create_buffer_from(&w)?;

    // Probe: single row, first 8 elements, to see if the kernel sees the
    // same buffer contents.
    let probe_x = device.create_buffer_from(&x[..8])?;
    let probe_w = device.create_buffer_from(&w[..8])?;
    let probe_y = device.matmul_gemv(&probe_w, &probe_x, 1, 8)?;

    let probe_expect: f32 = (0..8).map(|k| x[k] as f32 * w[k] as f32).sum();
    log::info!(
        "debug probe1x8: x={:?} w={:?} y={:?} expect={probe_expect}",
        &x[..8],
        &w[..8],
        probe_y.as_slice()
    );

    let buf_y = device.matmul_gemv(&buf_w, &buf_x, rows, cols)?;
    let result = buf_y.as_slice();

    anyhow::ensure!(
        result.len() == expected.len(),
        "matmul_gemv length mismatch: got {} expected {}",
        result.len(),
        expected.len()
    );

    for (row, (&got, &want)) in result.iter().zip(expected.iter()).enumerate() {
        // f32 accumulation of f16 products drifts by a few ulps; scale the
        // tolerance with the row magnitude.
        let tol = 0.05 + want.abs() as f32 * 0.01;
        anyhow::ensure!(
            (got as f32 - want as f32).abs() < tol,
            "matmul_gemv mismatch at row {row}: got {got} expected {want}\nresult={result:?}\nexpected={expected:?}"
        );
    }

    log::info!(
        "matmul_gemv ok: rows={rows} cols={cols} firsts={:?}",
        &result[..4]
    );

    Ok(())
}

fn check_matmul_gemm(device: &Device) -> anyhow::Result<()> {
    let cases = [(16u32, 16u32, 16u32), (32, 48, 24), (100, 64, 100)];

    for &(rows_m, cols_k, cols_n) in &cases {
        let a: Vec<f16> = (0..rows_m as usize * cols_k as usize)
            .map(|i| ((i % 11) as f32 * 0.125 - 0.5) as f16)
            .collect();
        let b: Vec<f16> = (0..cols_k as usize * cols_n as usize)
            .map(|i| ((i % 5) as f32 * 0.25 - 0.5) as f16)
            .collect();

        let expected = matmul_gemm_ref(&a, &b, rows_m as usize, cols_k as usize, cols_n as usize);

        let buf_a = device.create_buffer_from(&a)?;
        let buf_b = device.create_buffer_from(&b)?;
        let buf_y = device.matmul_gemm(&buf_a, &buf_b, rows_m, cols_k, cols_n)?;
        let result = buf_y.as_slice();

        anyhow::ensure!(
            result.len() == expected.len(),
            "matmul_gemm length mismatch: got {} expected {}",
            result.len(),
            expected.len()
        );

        for (i, (&got, &want)) in result.iter().zip(expected.iter()).enumerate() {
            let tol = 0.05 + want.abs() as f32 * 0.02;
            anyhow::ensure!(
                (got as f32 - want as f32).abs() < tol,
                "matmul_gemm mismatch at {i}: got {got} expected {want}\nresult[0..8]={:?}\nexpected[0..8]={:?}",
                &result[..result.len().min(8)],
                &expected[..expected.len().min(8)]
            );
        }

        log::info!("matmul_gemm ok: {rows_m}x{cols_k}x{cols_n}");
    }

    Ok(())
}

fn check_argmax(device: &Device) -> anyhow::Result<()> {
    // Each case is one rectangular row block: the kernel sees a `[rows, cols]`
    // matrix and returns one index per row.
    let cases: [(usize, usize, Vec<f16>); 4] = [
        (
            1,
            1000,
            (0..1000).map(|i| ((i % 23) as f32 - 11.0) as f16).collect(),
        ),
        (1, 137, (0..137).map(|i| -(i as f32 * 0.5) as f16).collect()),
        // Tie: maximum appears three times, first occurrence must win.
        (1, 6, vec![1.0f16, -3.0, 1.0, 0.5, -3.0, 1.0]),
        (1, 1, vec![2.5]),
    ];

    for (rows, cols, x) in cases {
        let mut best_index = 0u32;
        let mut best_value = f32::NEG_INFINITY;

        for (k, &value) in x.iter().enumerate() {
            let value = value as f32;
            if value > best_value {
                best_value = value;
                best_index = k as u32;
            }
        }

        let buf_x = device.create_buffer_from(&x)?;
        let buf_y = device.argmax(&buf_x, rows as u32, cols as u32)?;
        let result = buf_y.as_slice();

        anyhow::ensure!(
            result.len() == rows,
            "argmax length mismatch: got {} expected {rows}",
            result.len()
        );

        for (row, (&got, &want)) in result.iter().zip([best_index].iter()).enumerate() {
            anyhow::ensure!(
                got == want,
                "argmax mismatch at row {row}: got {got} expected {want}: {result:?}"
            );
        }

        log::info!("argmax ok: rows={rows} cols={cols} -> {best_index}");
    }

    Ok(())
}

/// Host-side reference for `x[i] / sqrt(mean(x^2) + epsilon)`, computed in f32.
fn rms_norm_ref(x: &[f16], epsilon: f32) -> Vec<f16> {
    let mean_square = x.iter().map(|&v| (v as f32) * (v as f32)).sum::<f32>() / x.len() as f32;
    let rms = (mean_square + epsilon).sqrt();

    x.iter().map(|&v| (v as f32 / rms) as f16).collect()
}

/// Runs `rms_norm` on a few inputs and checks the result against the CPU
/// reference within a tolerance that accounts for f16 rounding.
fn check_rms_norm(device: &Device) -> anyhow::Result<()> {
    let cases: Vec<Vec<f16>> = vec![
        vec![2.0, -4.0, 4.0, 2.0],
        vec![0.5, -0.5, 0.5, -0.5],
        (0..10_000_000)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
            .map(|v| v as f16)
            .collect(),
    ];

    for x in cases {
        let expected = rms_norm_ref(&x, f32::EPSILON);
        let mut buf_x = device.create_buffer_from(&x)?;
        device.rms_norm(&mut buf_x, f32::EPSILON)?;
        let result = buf_x.as_slice();

        anyhow::ensure!(
            result.len() == expected.len(),
            "rms_norm length mismatch: got {} expected {}",
            result.len(),
            expected.len()
        );

        for (i, (&got, &want)) in result.iter().zip(expected.iter()).enumerate() {
            // f16 rounding of the quotient can drift by a few ulps; allow ~0.1.
            anyhow::ensure!(
                (got as f32 - want as f32).abs() < 0.05,
                "rms_norm mismatch at {i}: got {got} expected {want}\nresult[0..8]={:?}\nexpected[0..8]={:?}",
                &result[..result.len().min(8)],
                &expected[..expected.len().min(8)]
            );
        }

        log::info!("rms_norm ok: n={} firsts={:?}...", x.len(), &result[..4]);
    }

    Ok(())
}

pub fn main() -> anyhow::Result<()> {
    env_logger::try_init_from_env(
        env_logger::Env::new()
            .filter_or("LARMA_LOG", "info")
            .write_style("LARMA_LOG_STYLE"),
    )?;

    let mut arguments = std::env::args().skip(1);
    let gguf_filename = arguments.next().context("no gguf file provided")?;

    let devices = Backend::new()?.select_devices()?;
    let device = devices.first().context("no devices found")?;

    let mut gguf_container = get_gguf_container(&gguf_filename)?;
    let gguf_model = gguf_container.decode()?;

    log::info!("");
    log::info!("Model info:");
    log::info!(
        " - filename: {}",
        Path::new(&gguf_filename)
            .file_name()
            .and_then(|filename| filename.to_str())
            .unwrap_or(&gguf_filename)
    );
    log::info!(
        " - model: {}",
        gguf_model
            .metadata()
            .get("general.name")
            .and_then(|name| name.as_str())
            .unwrap_or("unknown")
    );
    log::info!(
        " - arch: {}-{} -> {}",
        gguf_model.model_family(),
        gguf_model.model_parameters(),
        gguf_model.file_type()
    );
    log::info!("");

    let tokenizer = Tokenizer::from_gguf_file(&gguf_filename)?;

    // test the `rms_norm` kernel: x[i] /= sqrt(mean(x^2) + epsilon)
    // check_rms_norm(device)?;

    // test the `matmul_gemv` kernel: y[row] = dot(x, w[row, :])
    // check_matmul_gemv(device)?;

    // test the `matmul_gemm` kernel: tiled y = a * b
    // check_matmul_gemm(device)?;

    // test the `argmax` kernel: per-row argmax with first-index tie-breaking
    check_argmax(device)?;

    Ok(())
}
