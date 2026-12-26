#![no_std]
#![feature(f16)]

pub mod add;
pub mod argmax;
pub mod attention;
pub mod dequant;
pub mod gather;
pub mod matmul_gemm;
pub mod matmul_gemv;
pub mod mul;
pub mod rms_norm;
pub mod rope;
pub mod sigmoid;
pub mod silu;

pub use add::add;
pub use mul::mul;
pub use rms_norm::{rms_norm_normalize, rms_norm_reduce};
pub use sigmoid::sigmoid;
pub use silu::silu;
