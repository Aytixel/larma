use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, CString},
    time::Instant,
};

use anyhow::{Context, ensure};
use ash::vk;
use ash::vk::Handle;
use larma_shaders::{
    argmax, attention, conv1d, copy, delta_net, dequant, gated_attention, gather, matmul_gemm,
    matmul_gemv, qk_rope, rms_norm, rope,
};

use crate::{
    layout,
    vulkan::{
        SPV_BYTES,
        buffer::{Buffer, Staging},
        command::CommandPool,
        extensions::Extensions,
        features::Features,
        fence::Fence,
        layout::MemoryLayout,
    },
};

pub struct Device {
    device: ash::Device,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    layouts: Layouts,
    command_pool: CommandPool,
    fence: Fence,
    shader_module: vk::ShaderModule,
    pipeline_cache: RefCell<HashMap<(u64, String), vk::Pipeline>>,
}

impl Device {
    pub fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) -> anyhow::Result<Self> {
        let mut properties = vk::PhysicalDeviceProperties2::default();

        unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) }

        ensure!(
            properties.properties.api_version >= vk::API_VERSION_1_3,
            "minimum required version vulkan 1.3"
        );

        let vendor_id = properties.properties.vendor_id;
        let device_id = properties.properties.device_id;
        let device_type = properties.properties.device_type;
        let name = properties
            .properties
            .device_name_as_c_str()
            .map_or("?".to_string(), |name| name.to_string_lossy().to_string());

        log::info!("vulkan device: [{vendor_id:x}:{device_id:x}] {device_type:?} - {name}");

        let extensions =
            Extensions::new(instance, physical_device).context("vulkan device init")?;

        // extensions.add(ash::ext::memory_budget::NAME).ok();

        let mut features = Features::default();
        let mut features2 = features.features();

        // features.features.shader_int16 = vk::TRUE;
        // features.features.shader_int64 = vk::TRUE;
        // features.features.shader_float64 = vk::TRUE;

        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };

        let mut compute_queue_family = None;

        for (index, family) in queue_families.iter().enumerate() {
            let index = index as u32;
            let supports_compute = family.queue_flags.contains(vk::QueueFlags::COMPUTE);

            if supports_compute && compute_queue_family.is_none() {
                compute_queue_family = Some(index);
            }
        }

        let compute_queue_family = compute_queue_family.context("no compute queue family found")?;

        let mut queue_create_infos = Vec::new();
        queue_create_infos.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(compute_queue_family)
                .queue_priorities(&[1.0]),
        );

        let device = unsafe {
            instance.create_device(
                physical_device,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queue_create_infos)
                    .enabled_extension_names(&extensions)
                    .push_next(&mut features2),
                None,
            )
        }
        .context("vulkan device init")?;

        let mut memory_properties = vk::PhysicalDeviceMemoryProperties2::default();

        unsafe {
            instance.get_physical_device_memory_properties2(physical_device, &mut memory_properties)
        };

        let queue = unsafe { device.get_device_queue(compute_queue_family, 0) };

        let layouts = Layouts::new(&device)?;
        let command_pool = CommandPool::new(&device, compute_queue_family)?;
        let fence = Fence::new(&device)?;

        let spv_words = ash::util::read_spv(&mut std::io::Cursor::new(SPV_BYTES))?;
        let shader_module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spv_words),
                None,
            )
        }
        .context("shader module creation")?;

        Ok(Self {
            device,
            memory_properties: memory_properties.memory_properties,
            queue,
            layouts,
            command_pool,
            fence,
            shader_module,
            pipeline_cache: RefCell::new(HashMap::new()),
        })
    }

    fn create_compute_pipelines<const N: usize>(
        &self,
        layout: &impl MemoryLayout,
        functions: [&CStr; N],
    ) -> anyhow::Result<[vk::Pipeline; N]> {
        let keys: Vec<(u64, String)> = functions
            .iter()
            .map(|f| (layout.handle().as_raw(), f.to_string_lossy().into_owned()))
            .collect();

        {
            let cache = self.pipeline_cache.borrow();
            if keys.iter().all(|k| cache.contains_key(k)) {
                return Ok(keys
                    .iter()
                    .map(|k| cache[k])
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap());
            }
        }

        let pipelines_create_info: Vec<vk::ComputePipelineCreateInfo> = functions
            .into_iter()
            .map(|function| {
                vk::ComputePipelineCreateInfo::default()
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(self.shader_module)
                            .name(function),
                    )
                    .layout(layout.handle())
            })
            .collect();
        let pipelines = unsafe {
            self.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &pipelines_create_info,
                None,
            )
        };
        let pipelines: Vec<vk::Pipeline> = pipelines.map_err(|(_, result)| result)?;
        let pipelines: [vk::Pipeline; N] = pipelines.try_into().map_err(|_| {
            anyhow::anyhow!("the number of compute pipelines is not matching what is expected")
        })?;

        let mut cache = self.pipeline_cache.borrow_mut();
        for (key, pipeline) in keys.into_iter().zip(pipelines.iter()) {
            cache.insert(key, *pipeline);
        }

        Ok(pipelines)
    }

    pub fn create_device_buffer<T>(&self, len: usize) -> anyhow::Result<Buffer<T>> {
        Buffer::new(&self.device, &self.memory_properties, len)
    }

    #[allow(dead_code)]
    pub fn create_buffer<T>(&self, len: usize) -> anyhow::Result<Buffer<T>> {
        Buffer::new(&self.device, &self.memory_properties, len)
    }

    /// Stage `bytes` into a device-local `Buffer<T>` (one-time upload). Resident
    /// weights belong here so kernels read them from VRAM, not over PCIe.
    pub fn upload_to_gpu<T>(&self, bytes: &[u8]) -> anyhow::Result<Buffer<T>> {
        let word_len = bytes.len().div_ceil(size_of::<T>());
        let mut staging = Staging::<T>::new(&self.device, &self.memory_properties, word_len)?;
        staging.write_bytes(bytes);
        let gpu = self.create_device_buffer::<T>(word_len)?;
        self.copy_staging_to_device(&staging, 0, &gpu, 0, bytes.len() as u64)?;
        Ok(gpu)
    }

    /// Upload host `data` into the device-local buffer `dst` (overwriting it).
    pub fn write_buffer<T: Copy>(&self, dst: &mut Buffer<T>, data: &[T]) -> anyhow::Result<()> {
        let mut staging = Staging::<T>::new(&self.device, &self.memory_properties, data.len())?;
        staging.as_slice_mut().copy_from_slice(data);
        self.copy_staging_to_device(&staging, 0, dst, 0, (data.len() * size_of::<T>()) as u64)
    }

    /// Allocate a device-local buffer and fill it from a host slice.
    pub fn buffer_from_slice<T: Copy>(&self, slice: &[T]) -> anyhow::Result<Buffer<T>> {
        let mut buf = self.create_device_buffer::<T>(slice.len())?;
        self.write_buffer(&mut buf, slice)?;
        Ok(buf)
    }

    /// Download the contents of a device-local buffer to the host.
    pub fn download<T>(&self, src: &Buffer<T>) -> anyhow::Result<Vec<T>>
    where
        T: Copy,
    {
        let mut staging = Staging::<T>::new(&self.device, &self.memory_properties, src.len())?;
        self.copy_device_to_staging(src, 0, &mut staging, 0, src.size())?;
        Ok(staging.as_slice().to_vec())
    }

    fn copy_staging_to_device<T>(
        &self,
        src: &Staging<T>,
        src_offset: u64,
        dst: &Buffer<T>,
        dst_offset: u64,
        size: u64,
    ) -> anyhow::Result<()> {
        let command_buffer = self.command_pool.buffer()?;
        unsafe {
            self.device.cmd_copy_buffer(
                command_buffer.handle,
                src.handle(),
                dst.handle(),
                &[vk::BufferCopy {
                    src_offset,
                    dst_offset,
                    size,
                }],
            );
        }
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    fn copy_device_to_staging<T>(
        &self,
        src: &Buffer<T>,
        src_offset: u64,
        dst: &mut Staging<T>,
        dst_offset: u64,
        size: u64,
    ) -> anyhow::Result<()> {
        let command_buffer = self.command_pool.buffer()?;
        unsafe {
            self.device.cmd_copy_buffer(
                command_buffer.handle,
                src.handle(),
                dst.handle(),
                &[vk::BufferCopy {
                    src_offset,
                    dst_offset,
                    size,
                }],
            );
        }
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Copy a range of `f16` elements within/across device-local buffers
    /// (e.g. appending a token's K/V to the KV cache).
    pub fn copy_f16_region(
        &self,
        src: &Buffer<f16>,
        src_offset: usize,
        dst: &mut Buffer<f16>,
        dst_offset: usize,
        count: usize,
    ) -> anyhow::Result<()> {
        let command_buffer = self.command_pool.buffer()?;
        unsafe {
            self.device.cmd_copy_buffer(
                command_buffer.handle,
                src.handle(),
                dst.handle(),
                &[vk::BufferCopy {
                    src_offset: (src_offset * 2) as u64,
                    dst_offset: (dst_offset * 2) as u64,
                    size: (count * 2) as u64,
                }],
            );
        }
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    fn x_inplace_operation(&self, kernel_name: &str, x: &mut Buffer<f16>) -> anyhow::Result<()> {
        let n = x.len() as u32;

        let groups = n.div_ceil(256);
        let [pipeline] = self.create_compute_pipelines(
            &self.layouts.x_inplace_operation,
            [&CString::new(format!("{kernel_name}::{kernel_name}"))?],
        )?;

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts
            .x_inplace_operation
            .bind(&mut command_buffer, x, &n);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("{kernel_name}: n={n}");

        Ok(())
    }

    fn x_y_inplace_operation(
        &self,
        kernel_name: &str,
        x: &mut Buffer<f16>,
        y: &Buffer<f16>,
    ) -> anyhow::Result<()> {
        ensure!(
            !x.is_empty(),
            "{kernel_name} sizes mismatch: x={} y={}",
            x.len(),
            y.len()
        );

        let n = x.len() as u32;

        let groups = n.div_ceil(256);
        let [pipeline] = self.create_compute_pipelines(
            &self.layouts.x_y_inplace_operation,
            [&CString::new(format!("{kernel_name}::{kernel_name}"))?],
        )?;

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts
            .x_y_inplace_operation
            .bind(&mut command_buffer, x, y, &n);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("{kernel_name}: n={n}");

        Ok(())
    }

    pub fn add(&self, x: &mut Buffer<f16>, y: &Buffer<f16>) -> anyhow::Result<()> {
        self.x_y_inplace_operation("add", x, y)
    }

    pub fn mul(&self, x: &mut Buffer<f16>, y: &Buffer<f16>) -> anyhow::Result<()> {
        self.x_y_inplace_operation("mul", x, y)
    }

    /// `dst[i] = src[i]` for `i < src.len()`.
    pub fn copy_into(&self, src: &Buffer<f16>, dst: &mut Buffer<f16>) -> anyhow::Result<()> {
        let n = src.len() as u32;
        ensure!(dst.len() >= src.len(), "copy_into size mismatch");
        let params = copy::Params { n };
        let groups = (n as usize).div_ceil(256) as u32;
        let [pipeline] = self.create_compute_pipelines(&self.layouts.copy, [c"copy::copy"])?;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .copy
            .bind(&mut command_buffer, src, dst, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        log::debug!("copy: n={n}");
        Ok(())
    }

    pub fn rms_norm(&self, x: &mut Buffer<f16>, epsilon: f32) -> anyhow::Result<()> {
        ensure!(!x.is_empty(), "rms_norm requires at least one element");

        let params = rms_norm::Params {
            n: x.len() as u32,
            epsilon,
        };

        let groups = x.len().div_ceil(rms_norm::WORKGROUP_THREADS);
        let partials = self.create_device_buffer::<f16>(groups)?;

        let [reduce_pipeline, normalize_pipeline] = self.create_compute_pipelines(
            &self.layouts.rms_norm,
            [
                c"rms_norm::rms_norm_reduce",
                c"rms_norm::rms_norm_normalize",
            ],
        )?;

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts
            .rms_norm
            .bind(&mut command_buffer, x, &partials, &params);
        command_buffer.dispatch(reduce_pipeline, groups as u32, 1, 1)?;
        command_buffer.dispatch(normalize_pipeline, groups as u32, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("rms_norm: params={params:?}");

        Ok(())
    }

    /// In-place weighted RMSNorm: `x[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]`.
    /// Reuses the `rms_norm_reduce` pass; only the normalize stage differs.
    pub fn rms_norm_weighted(
        &self,
        x: &mut Buffer<f16>,
        w: &Buffer<f16>,
        epsilon: f32,
    ) -> anyhow::Result<()> {
        ensure!(
            !x.is_empty() && x.len() == w.len(),
            "rms_norm_weighted size mismatch"
        );

        let params = rms_norm::Params {
            n: x.len() as u32,
            epsilon,
        };
        let groups = x.len().div_ceil(rms_norm::WORKGROUP_THREADS);
        let partials = self.create_device_buffer::<f16>(groups)?;

        let [reduce_pipeline, normalize_pipeline] = self.create_compute_pipelines(
            &self.layouts.rms_norm_weighted,
            [
                c"rms_norm::rms_norm_reduce",
                c"rms_norm::rms_norm_weighted_normalize",
            ],
        )?;

        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .rms_norm_weighted
            .bind(&mut command_buffer, x, &partials, w, &params);
        command_buffer.dispatch(reduce_pipeline, groups as u32, 1, 1)?;
        command_buffer.dispatch(normalize_pipeline, groups as u32, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;

        log::debug!("rms_norm_weighted: n={}", x.len());
        Ok(())
    }

    pub fn sigmoid(&self, x: &mut Buffer<f16>) -> anyhow::Result<()> {
        self.x_inplace_operation("sigmoid", x)
    }

    pub fn silu(&self, x: &mut Buffer<f16>) -> anyhow::Result<()> {
        self.x_inplace_operation("silu", x)
    }

    pub fn rope(&self, x: &mut Buffer<f16>, params: &rope::Params) -> anyhow::Result<()> {
        let groups = x.len().div_ceil(256) as u32;
        let [pipeline] = self.create_compute_pipelines(&self.layouts.rope, [c"rope::rope"])?;

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts.rope.bind(&mut command_buffer, x, params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("rope: params={params:?}");

        Ok(())
    }

    pub fn attention(
        &self,
        q: &Buffer<f16>,
        k: &Buffer<f16>,
        v: &Buffer<f16>,
        out: &mut Buffer<f16>,
        params: &attention::Params,
    ) -> anyhow::Result<()> {
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.attention, [c"attention::attention"])?;

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts
            .attention
            .bind(&mut command_buffer, q, k, v, out, params);
        command_buffer.dispatch(pipeline, params.n_head, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("attention: params={params:?}");

        Ok(())
    }

    /// Fused per-head QK RMSNorm + RoPE for a full-attention layer. Reads
    /// `q_combined` (`[q | gate]` per head) and `k`, writes normalized+RoPE'd
    /// `q`/`k` and the extracted `gate` half.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        q_combined: &Buffer<f16>,
        q_norm_w: &Buffer<f16>,
        k: &mut Buffer<f16>,
        k_norm_w: &Buffer<f16>,
        q: &mut Buffer<f16>,
        gate: &mut Buffer<f16>,
        params: &qk_rope::Params,
    ) -> anyhow::Result<()> {
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.qk_rope, [c"qk_rope::qk_norm_rope"])?;

        let groups = (params.n_head + params.n_head_kv) as usize;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts.qk_rope.bind(
            &mut command_buffer,
            q_combined,
            q_norm_w,
            k,
            k_norm_w,
            q,
            gate,
            params,
        );
        command_buffer.dispatch(pipeline, groups as u32, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;

        log::debug!("qk_norm_rope: params={params:?}");
        Ok(())
    }

    /// `out[i] = attn[i] * sigmoid(gate[i])`.
    pub fn gated_attention(
        &self,
        attn: &Buffer<f16>,
        gate: &Buffer<f16>,
        out: &mut Buffer<f16>,
        n: u32,
    ) -> anyhow::Result<()> {
        let params = gated_attention::Params { n };
        let groups = (n as usize).div_ceil(256) as u32;
        let [pipeline] = self.create_compute_pipelines(
            &self.layouts.gated_attention,
            [c"gated_attention::gated_attention"],
        )?;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .gated_attention
            .bind(&mut command_buffer, attn, gate, out, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;

        log::debug!("gated_attention: n={n}");
        Ok(())
    }

    /// Copy one token's embedding row from `emb` into `out` (`[hidden]`).
    pub fn gather_embed_into(
        &self,
        emb: &Buffer<f16>,
        token: u32,
        hidden: u32,
        out: &mut Buffer<f16>,
    ) -> anyhow::Result<()> {
        let params = gather::Params { token, hidden };
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.gather, [c"gather::gather_embed"])?;
        let groups = hidden.div_ceil(256);
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .gather
            .bind(&mut command_buffer, emb, out, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Gather and dequantize one token's embedding row from raw `u32` bytes
    /// into `out` (`[hidden]`).
    pub fn gather_embed_dequant_into(
        &self,
        raw: &Buffer<u32>,
        kind: u32,
        token: u32,
        hidden: u32,
        vocab: u32,
        out: &mut Buffer<f16>,
    ) -> anyhow::Result<()> {
        let params = dequant::GatherParams {
            token,
            hidden,
            vocab,
            kind,
        };
        let [pipeline] = self.create_compute_pipelines(
            &self.layouts.gather_dequant,
            [c"dequant::gather_embed_dequant"],
        )?;
        let groups = hidden.div_ceil(256);
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .gather_dequant
            .bind(&mut command_buffer, raw, out, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Dequantize raw tensor bytes (as u32 words) into the preallocated `dst`
    /// `f16` buffer laid out row-major `[out_rows, in_cols]`. `dst` must have
    /// at least `out_rows * in_cols` elements (it may be larger and is
    /// reused across dequants to keep VRAM low).
    pub fn dequant_into(
        &self,
        raw: &Buffer<u32>,
        kind: u32,
        out_rows: u32,
        in_cols: u32,
        dst: &mut Buffer<f16>,
    ) -> anyhow::Result<()> {
        let numel = out_rows as usize * in_cols as usize;
        anyhow::ensure!(dst.len() >= numel, "dequant scratch too small");
        let params = dequant::Params {
            kind,
            out_rows,
            in_cols,
        };
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.dequant, [c"dequant::dequant"])?;
        let groups = (numel as u32).div_ceil(256);
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .dequant
            .bind(&mut command_buffer, raw, dst, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        log::debug!("dequant: kind={kind} {out_rows}x{in_cols}");
        Ok(())
    }

    /// Allocate a fresh `f16` buffer and dequantize `raw` into it. Intended for
    /// the large LM-head projection where a persistent scratch would be too big.
    pub fn dequant(
        &self,
        raw: &Buffer<u32>,
        kind: u32,
        out_rows: u32,
        in_cols: u32,
    ) -> anyhow::Result<Buffer<f16>> {
        let numel = out_rows as usize * in_cols as usize;
        let mut out = self.create_buffer(numel)?;
        self.dequant_into(raw, kind, out_rows, in_cols, &mut out)?;
        Ok(out)
    }

    /// Write the result of a matrix-vector multiply into the caller-provided
    /// `output` buffer (`[rows]`), reused across calls to avoid allocation churn.
    pub fn matmul_gemv_into(
        &self,
        a: &Buffer<f16>,
        x: &Buffer<f16>,
        rows: u32,
        cols: u32,
        output: &mut Buffer<f16>,
    ) -> anyhow::Result<()> {
        ensure!(
            a.len() >= rows as usize * cols as usize
                && x.len() >= cols as usize
                && output.len() >= rows as usize,
            "matmul_gemv_into buffer sizes mismatch: a={} x={} out={} rows={rows} cols={cols}",
            a.len(),
            x.len(),
            output.len()
        );

        let params = matmul_gemv::Params { rows, cols };
        let [pipeline] = self
            .create_compute_pipelines(&self.layouts.matmul_gemv, [c"matmul_gemv::matmul_gemv"])?;

        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .matmul_gemv
            .bind(&mut command_buffer, a, x, output, &params);
        command_buffer.dispatch(pipeline, rows, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;

        log::debug!("matmul_gemv_into: params={params:?}");
        Ok(())
    }

    /// Write the result of a matrix multiply into the caller-provided `output`
    /// buffer (`[rows_m * cols_n]`), reused across calls to avoid allocation churn.
    pub fn matmul_gemm_into(
        &self,
        a: &Buffer<f16>,
        b: &Buffer<f16>,
        rows_m: u32,
        cols_k: u32,
        cols_n: u32,
        output: &mut Buffer<f16>,
    ) -> anyhow::Result<()> {
        ensure!(
            a.len() >= rows_m as usize * cols_k as usize
                && b.len() >= cols_k as usize * cols_n as usize
                && output.len() >= rows_m as usize * cols_n as usize,
            "matmul_gemm_into buffer sizes mismatch: a={} b={} out={} m={rows_m} k={cols_k} n={cols_n}",
            a.len(),
            b.len(),
            output.len()
        );

        let params = matmul_gemm::Params {
            rows_m,
            cols_k,
            cols_n,
        };
        let [pipeline] = self
            .create_compute_pipelines(&self.layouts.matmul_gemm, [c"matmul_gemm::matmul_gemm"])?;

        let groups_x = cols_n.div_ceil(matmul_gemm::TILE);
        let groups_y = rows_m.div_ceil(matmul_gemm::TILE);

        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .matmul_gemm
            .bind(&mut command_buffer, a, b, output, &params);
        command_buffer.dispatch(pipeline, groups_x, groups_y, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;

        log::debug!("matmul_gemm_into: params={params:?}");
        Ok(())
    }

    /// Append the current `qkv` sample to a layer's conv history and advance the
    /// valid count. Then compute `conv_out = silu(conv(window))` from the layer's history.
    pub fn conv1d(
        &self,
        qkv: &Buffer<f16>,
        w: &Buffer<f16>,
        hist: &mut Buffer<f16>,
        count: &mut Buffer<u32>,
        out: &mut Buffer<f16>,
        params: &conv1d::ConvParams,
    ) -> anyhow::Result<()> {
        let [update_pipeline, compute_pipeline] = self.create_compute_pipelines(
            &self.layouts.conv1d,
            [c"conv1d::conv1d_update", c"conv1d::conv1d_compute"],
        )?;
        let groups = (params.channels as usize).div_ceil(256) as u32;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .conv1d
            .bind(&mut command_buffer, qkv, w, hist, count, out, params);
        command_buffer.dispatch(update_pipeline, groups, 1, 1)?;
        command_buffer.dispatch(compute_pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        log::debug!("conv1d: params={params:?}");
        Ok(())
    }

    /// Gated delta-net recurrence (one workgroup per value head).
    #[allow(clippy::too_many_arguments)]
    pub fn delta_net(
        &self,
        conv_out: &Buffer<f16>,
        state: &mut Buffer<f16>,
        z: &Buffer<f16>,
        ssm_norm: &Buffer<f16>,
        alpha: &Buffer<f16>,
        beta_raw: &Buffer<f16>,
        dt_bias: &Buffer<f16>,
        a: &Buffer<f16>,
        out: &mut Buffer<f16>,
        params: &delta_net::DeltaParams,
    ) -> anyhow::Result<()> {
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.delta_net, [c"delta_net::delta_net"])?;
        let groups = params.num_v_heads;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts.delta_net.bind(
            &mut command_buffer,
            conv_out,
            state,
            z,
            ssm_norm,
            alpha,
            beta_raw,
            dt_bias,
            a,
            out,
            params,
        );
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        log::debug!("delta_net: params={params:?}");
        Ok(())
    }

    pub fn argmax(&self, x: &Buffer<f16>, rows: u32, cols: u32) -> anyhow::Result<Buffer<u32>> {
        ensure!(
            x.len() >= rows as usize * cols as usize,
            "argmax buffer size mismatch: x={} rows={rows} cols={cols}",
            x.len()
        );

        let instant = Instant::now();

        let params = argmax::Params { rows, cols };

        let cols_groups = cols.div_ceil(argmax::WORKGROUP_THREADS as u32);
        let mut output = self.create_buffer(rows as usize)?;
        let partial_values = self.create_device_buffer::<f16>((cols_groups * rows) as usize)?;
        let partial_indexes = self.create_device_buffer::<u32>((cols_groups * rows) as usize)?;

        let [reduce_pipeline, select_pipeline] = self.create_compute_pipelines(
            &self.layouts.argmax,
            [c"argmax::argmax_reduce", c"argmax::argmax_select"],
        )?;

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts.argmax.bind(
            &mut command_buffer,
            x,
            &mut output,
            &partial_values,
            &partial_indexes,
            &params,
        );
        command_buffer.dispatch(reduce_pipeline, cols_groups, rows, 1)?;
        command_buffer.dispatch(select_pipeline, rows, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("argmax: params={params:?}");
        log::info!("argmax: time={:?}", instant.elapsed());

        Ok(output)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            for &pipeline in self.pipeline_cache.borrow().values() {
                self.device.destroy_pipeline(pipeline, None);
            }
            self.device.destroy_shader_module(self.shader_module, None);
        }
    }
}

struct Layouts {
    device: ash::Device,
    descriptor_pool: vk::DescriptorPool,
    x_inplace_operation: XInplaceOperation,
    x_y_inplace_operation: XYInplaceOperatrion,
    copy: CopyLayout,
    rms_norm: RmsNormLayout,
    rms_norm_weighted: RmsNormWeightedLayout,
    matmul_gemv: MatmulGemvLayout,
    matmul_gemm: MatmulGemmLayout,
    argmax: ArgmaxLayout,
    rope: RopeLayout,
    attention: AttentionLayout,
    qk_rope: QkRopeLayout,
    gated_attention: GatedAttentionLayout,
    conv1d: Conv1dLayout,
    delta_net: DeltaNetLayout,
    dequant: DequantLayout,
    gather: GatherLayout,
    gather_dequant: GatherDequantLayout,
}

impl Layouts {
    fn new(device: &ash::Device) -> anyhow::Result<Self> {
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(
                        XInplaceOperation::set_count()
                            + XYInplaceOperatrion::set_count()
                            + CopyLayout::set_count()
                            + RmsNormLayout::set_count()
                            + RmsNormWeightedLayout::set_count()
                            + MatmulGemvLayout::set_count()
                            + MatmulGemmLayout::set_count()
                            + ArgmaxLayout::set_count()
                            + RopeLayout::set_count()
                            + AttentionLayout::set_count()
                            + QkRopeLayout::set_count()
                            + GatedAttentionLayout::set_count()
                            + Conv1dLayout::set_count()
                            + DeltaNetLayout::set_count()
                            + DequantLayout::set_count()
                            + GatherLayout::set_count()
                            + GatherDequantLayout::set_count(),
                    )
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::STORAGE_BUFFER,
                        descriptor_count: XInplaceOperation::binding_count()
                            + XYInplaceOperatrion::binding_count()
                            + CopyLayout::binding_count()
                            + RmsNormLayout::binding_count()
                            + RmsNormWeightedLayout::binding_count()
                            + MatmulGemvLayout::binding_count()
                            + MatmulGemmLayout::binding_count()
                            + ArgmaxLayout::binding_count()
                            + RopeLayout::binding_count()
                            + AttentionLayout::binding_count()
                            + QkRopeLayout::binding_count()
                            + GatedAttentionLayout::binding_count()
                            + Conv1dLayout::binding_count()
                            + DeltaNetLayout::binding_count()
                            + DequantLayout::binding_count()
                            + GatherLayout::binding_count()
                            + GatherDequantLayout::binding_count(),
                    }]),
                None,
            )
        }
        .context("descriptor pool creation")?;

        Ok(Self {
            device: device.clone(),
            descriptor_pool,
            x_inplace_operation: XInplaceOperation::new(device, descriptor_pool)?,
            x_y_inplace_operation: XYInplaceOperatrion::new(device, descriptor_pool)?,
            copy: CopyLayout::new(device, descriptor_pool)?,
            rms_norm: RmsNormLayout::new(device, descriptor_pool)?,
            rms_norm_weighted: RmsNormWeightedLayout::new(device, descriptor_pool)?,
            matmul_gemv: MatmulGemvLayout::new(device, descriptor_pool)?,
            matmul_gemm: MatmulGemmLayout::new(device, descriptor_pool)?,
            argmax: ArgmaxLayout::new(device, descriptor_pool)?,
            rope: RopeLayout::new(device, descriptor_pool)?,
            attention: AttentionLayout::new(device, descriptor_pool)?,
            qk_rope: QkRopeLayout::new(device, descriptor_pool)?,
            gated_attention: GatedAttentionLayout::new(device, descriptor_pool)?,
            conv1d: Conv1dLayout::new(device, descriptor_pool)?,
            delta_net: DeltaNetLayout::new(device, descriptor_pool)?,
            dequant: DequantLayout::new(device, descriptor_pool)?,
            gather: GatherLayout::new(device, descriptor_pool)?,
            gather_dequant: GatherDequantLayout::new(device, descriptor_pool)?,
        })
    }
}

layout! {
    struct XInplaceOperation<const n: u32> {
        x: &'a mut Buffer<f16>
    },
    set = [
        [x]
    ]
}
layout! {
    struct XYInplaceOperatrion<const n: u32> {
        x: &'a mut Buffer<f16>,
        y: &'a Buffer<f16>
    },
    set = [
        [x, y]
    ]
}
layout! {
    struct CopyLayout<const params: copy::Params> {
        src: &'a Buffer<f16>,
        dst: &'a mut Buffer<f16>
    },
    set = [
        [src, dst]
    ]
}
layout! {
    struct RmsNormLayout<const params: rms_norm::Params> {
        x: &'a mut Buffer<f16>,
        partials: &'a Buffer<f16>
    },
    set = [
        [x, partials]
    ]
}
layout! {
    struct RmsNormWeightedLayout<const params: rms_norm::Params> {
        x: &'a mut Buffer<f16>,
        partials: &'a Buffer<f16>,
        w: &'a Buffer<f16>
    },
    set = [
        [x, partials, w]
    ]
}
layout! {
    struct QkRopeLayout<const params: qk_rope::Params> {
        q_combined: &'a Buffer<f16>,
        q_norm_w: &'a Buffer<f16>,
        k: &'a mut Buffer<f16>,
        k_norm_w: &'a Buffer<f16>,
        q: &'a mut Buffer<f16>,
        gate: &'a mut Buffer<f16>
    },
    set = [
        [q_combined, q_norm_w, k, k_norm_w, q, gate]
    ]
}
layout! {
    struct GatedAttentionLayout<const params: gated_attention::Params> {
        attn: &'a Buffer<f16>,
        gate: &'a Buffer<f16>,
        out: &'a mut Buffer<f16>
    },
    set = [
        [attn, gate, out]
    ]
}
layout! {
    struct MatmulGemvLayout<const params: matmul_gemv::Params> {
        a: &'a Buffer<f16>,
        x: &'a Buffer<f16>,
        output: &'a mut Buffer<f16>
    },
    set = [
        [a, x, output]
    ]
}
layout! {
    struct MatmulGemmLayout<const params: matmul_gemm::Params> {
        a: &'a Buffer<f16>,
        b: &'a Buffer<f16>,
        output: &'a mut Buffer<f16>
    },
    set = [
        [a, b, output]
    ]
}
layout! {
    struct ArgmaxLayout<const params: argmax::Params> {
        x: &'a Buffer<f16>,
        output: &'a mut Buffer<u32>,
        partial_values: &'a Buffer<f16>,
        partial_indexes: &'a Buffer<u32>
    },
    set = [
        [x, partial_values, partial_indexes],
        [output, partial_values, partial_indexes]
    ]
}
layout! {
    struct RopeLayout<const params: rope::Params> {
        x: &'a mut Buffer<f16>
    },
    set = [
        [x]
    ]
}
layout! {
    struct AttentionLayout<const params: attention::Params> {
        q: &'a Buffer<f16>,
        k: &'a Buffer<f16>,
        v: &'a Buffer<f16>,
        out: &'a mut Buffer<f16>
    },
    set = [
        [q, k, v, out]
    ]
}
layout! {
    struct Conv1dLayout<const params: conv1d::ConvParams> {
        qkv: &'a Buffer<f16>,
        w: &'a Buffer<f16>,
        hist: &'a mut Buffer<f16>,
        count: &'a mut Buffer<u32>,
        out: &'a mut Buffer<f16>
    },
    set = [
        [qkv, hist, count],
        [w, hist, count, out]
    ]
}
layout! {
    struct DeltaNetLayout<const params: delta_net::DeltaParams> {
        conv_out: &'a Buffer<f16>,
        state: &'a mut Buffer<f16>,
        z: &'a Buffer<f16>,
        ssm_norm: &'a Buffer<f16>,
        alpha: &'a Buffer<f16>,
        beta_raw: &'a Buffer<f16>,
        dt_bias: &'a Buffer<f16>,
        a: &'a Buffer<f16>,
        out: &'a mut Buffer<f16>
    },
    set = [
        [conv_out, state, z, ssm_norm, alpha, beta_raw, dt_bias, a, out]
    ]
}
layout! {
    struct DequantLayout<const params: dequant::Params> {
        raw: &'a Buffer<u32>,
        out: &'a mut Buffer<f16>
    },
    set = [
        [raw, out]
    ]
}
layout! {
    struct GatherLayout<const params: gather::Params> {
        emb: &'a Buffer<f16>,
        out: &'a mut Buffer<f16>
    },
    set = [
        [emb, out]
    ]
}
layout! {
    struct GatherDequantLayout<const params: dequant::GatherParams> {
        raw: &'a Buffer<u32>,
        out: &'a mut Buffer<f16>
    },
    set = [
        [raw, out]
    ]
}
