use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use anyhow::{Context, Result};
use gguf_rs::{GGUFModel, Tensor};

/// Read a tensor's raw bytes from the GGUF file.
pub fn read_tensor_raw(path: &str, model: &GGUFModel, tensor: &Tensor) -> Result<Vec<u8>> {
    let mut file = File::open(path).with_context(|| format!("open {}", path))?;
    let offset = model.data_offset() + tensor.offset;

    file.seek(SeekFrom::Start(offset))?;

    let mut buf = vec![0u8; tensor.size as usize];
    file.read_exact(&mut buf)
        .with_context(|| format!("read tensor {} ({} bytes)", tensor.name, tensor.size))?;

    Ok(buf)
}

/// Look up a tensor by name.
pub fn find_tensor<'a>(model: &'a GGUFModel, name: &str) -> Option<&'a Tensor> {
    model.tensors().iter().find(|t| t.name == name)
}

/// Pack raw bytes into `u32` words (little-endian, zero-padded) for upload
/// to a GPU buffer that the dequant kernel consumes.
pub fn words_from_bytes(bytes: &[u8]) -> Vec<u32> {
    let mut words = Vec::with_capacity(bytes.len().div_ceil(4));
    for chunk in bytes.chunks(4) {
        let mut w = 0u32;
        for (i, b) in chunk.iter().enumerate() {
            w |= (*b as u32) << (i * 8);
        }
        words.push(w);
    }
    words
}
