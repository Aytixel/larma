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
