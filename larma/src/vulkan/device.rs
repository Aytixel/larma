use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, CString},
};

use anyhow::{Context, ensure};
use ash::vk;
use ash::vk::Handle;
use larma_shaders::{
    argmax, attention, conv1d, delta_net, dequant, gated_attention, gather, matmul_gemm,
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

/// Dequant workgroup size of the block-parallel kernel.
const DEQUANT_WG: u32 = 256;

/// Workgroup size shared by every compute kernel (fixed at compile time in
/// the shaders via `#[spirv(compute(threads(256)))]`).
const WG_SIZE: u32 = 256;

/// Query the physical device's subgroup size from the selected queue family's
/// per-family limits, so tile sizing follows the actual hardware (32 on Intel
/// Arc / Turing+, 64/128 on some AMD and older Intel).
fn query_subgroup_size(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> anyhow::Result<u32> {
    let mut limits = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);

    unsafe { instance.get_physical_device_properties2(physical_device, &mut props) };

    let supported = limits
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && (limits.supported_operations & vk::SubgroupFeatureFlags::ARITHMETIC)
            == vk::SubgroupFeatureFlags::ARITHMETIC;

    ensure!(
        supported && limits.subgroup_size > 0,
        "no compute subgroup support with arithmetic operations"
    );

    Ok(limits.subgroup_size)
}

pub struct Device {
    device: ash::Device,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    layouts: Layouts,
    command_pool: CommandPool,
    fence: Fence,
    shader_module: vk::ShaderModule,
    pipeline_cache: RefCell<HashMap<(u64, String), vk::Pipeline>>,
    /// Subgroup size reported by the physical device (32 on Arc B580, GTX 1650,
    /// and most modern GPUs; 64/128 on some AMD and older Intel). Used for
    /// host-side tile sizing of the GEMM kernel.
    pub subgroup_size: u32,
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

        // First family with compute support. (A transfer-only family used to
        // be requested for async dequant side-loading; the block kernel made
        // the compute-queue path fast enough on its own.)
        let compute_queue_family = queue_families
            .iter()
            .enumerate()
            .find(|(_, f)| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|(i, _)| i as u32)
            .context("no compute queue family found")?;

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

        log::info!("vulkan device: [{vendor_id:x}:{device_id:x}] {device_type:?} - {name}");

        // Subgroup size for host-side tile sizing. The shader kernels already
        // query it dynamically via `#[spirv(subgroup_size)]`; this lets the
        // dispatch geometry follow the hardware too. Subgroup size is a
        // device-wide property (not per queue family).
        let subgroup_size = query_subgroup_size(instance, physical_device).unwrap_or(32);
        log::info!("subgroup_size: {subgroup_size}");

        Ok(Self {
            device,
            memory_properties: memory_properties.memory_properties,
            queue,
            layouts,
            command_pool,
            fence,
            shader_module,
            subgroup_size,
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

    /// Copy a range of `f32` elements within/across device-local buffers
    /// (e.g. appending a token's K/V to the KV cache).
    pub fn copy_f32_region(
        &self,
        src: &Buffer<f32>,
        src_offset: usize,
        dst: &mut Buffer<f32>,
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
                    src_offset: (src_offset * 4) as u64,
                    dst_offset: (dst_offset * 4) as u64,
                    size: (count * 4) as u64,
                }],
            );
        }
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Zero-fill a device-local buffer. GPU allocations are uninitialized VRAM,
    /// so recurrent state (SSM matrices, conv sample counts) that must start at
    /// zero is cleared explicitly after allocation.
    pub fn clear_buffer<T>(&self, buf: &Buffer<T>) -> anyhow::Result<()> {
        let command_buffer = self.command_pool.buffer()?;
        unsafe {
            self.device
                .cmd_fill_buffer(command_buffer.handle, buf.handle(), 0, buf.size(), 0);
        }
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    fn x_inplace_operation(&self, kernel_name: &str, x: &mut Buffer<f32>) -> anyhow::Result<()> {
        let n = x.len() as u32;
        let groups = n.div_ceil(256);
        log::debug!("{kernel_name}: n={n}");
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
        Ok(())
    }

    fn x_y_inplace_operation(
        &self,
        kernel_name: &str,
        x: &mut Buffer<f32>,
        y: &Buffer<f32>,
    ) -> anyhow::Result<()> {
        ensure!(
            !x.is_empty(),
            "{kernel_name} sizes mismatch: x={} y={}",
            x.len(),
            y.len()
        );
        let n = x.len() as u32;
        let groups = n.div_ceil(256);
        log::debug!("{kernel_name}: n={n}");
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
        Ok(())
    }

    pub fn add(&self, x: &mut Buffer<f32>, y: &Buffer<f32>) -> anyhow::Result<()> {
        self.x_y_inplace_operation("add", x, y)
    }

    pub fn mul(&self, x: &mut Buffer<f32>, y: &Buffer<f32>) -> anyhow::Result<()> {
        self.x_y_inplace_operation("mul", x, y)
    }

    pub fn rms_norm(
        &self,
        x: &Buffer<f32>,
        out: &mut Buffer<f32>,
        epsilon: f32,
    ) -> anyhow::Result<()> {
        ensure!(!x.is_empty(), "rms_norm requires at least one element");
        let params = rms_norm::Params {
            n: x.len() as u32,
            epsilon,
        };
        let groups = x.len().div_ceil(rms_norm::WORKGROUP_THREADS);
        let mut partials = self.create_device_buffer::<f32>(groups)?;
        log::debug!("rms_norm: params={params:?}");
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
            .bind(&mut command_buffer, x, out, &mut partials, &params);
        command_buffer.dispatch(reduce_pipeline, groups as u32, 1, 1)?;
        command_buffer.dispatch(normalize_pipeline, groups as u32, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// In-place weighted RMSNorm: `x[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]`.
    /// Reuses the `rms_norm_reduce` pass; only the normalize stage differs.
    pub fn rms_norm_weighted(
        &self,
        x: &Buffer<f32>,
        w: &Buffer<f32>,
        out: &mut Buffer<f32>,
        epsilon: f32,
    ) -> anyhow::Result<()> {
        log::debug!("rms_norm_weighted: n={}", x.len());
        self.rms_norm(x, out, epsilon)?;
        self.mul(out, w)?;
        Ok(())
    }

    pub fn sigmoid(&self, x: &mut Buffer<f32>) -> anyhow::Result<()> {
        self.x_inplace_operation("sigmoid", x)
    }

    pub fn silu(&self, x: &mut Buffer<f32>) -> anyhow::Result<()> {
        self.x_inplace_operation("silu", x)
    }

    pub fn rope(&self, x: &mut Buffer<f32>, params: &rope::Params) -> anyhow::Result<()> {
        let groups = x.len().div_ceil(256) as u32;
        log::debug!("rope: params={params:?}");
        let [pipeline] = self.create_compute_pipelines(&self.layouts.rope, [c"rope::rope"])?;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts.rope.bind(&mut command_buffer, x, params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    pub fn attention(
        &self,
        q: &Buffer<f32>,
        k: &Buffer<f32>,
        v: &Buffer<f32>,
        out: &mut Buffer<f32>,
        params: &attention::Params,
    ) -> anyhow::Result<()> {
        log::debug!("attention: params={params:?}");
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.attention, [c"attention::attention"])?;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .attention
            .bind(&mut command_buffer, q, k, v, out, params);
        command_buffer.dispatch(pipeline, params.n_head, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Fused per-head QK RMSNorm + RoPE for a full-attention layer. Reads
    /// `q_combined` (`[q | gate]` per head) and `k`, writes normalized+RoPE'd
    /// `q`/`k` and the extracted `gate` half.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        q_combined: &Buffer<f32>,
        q_norm_w: &Buffer<f32>,
        k: &mut Buffer<f32>,
        k_norm_w: &Buffer<f32>,
        q: &mut Buffer<f32>,
        gate: &mut Buffer<f32>,
        params: &qk_rope::Params,
    ) -> anyhow::Result<()> {
        log::debug!("qk_norm_rope: params={params:?}");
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
        Ok(())
    }

    /// `out[i] = attn[i] * sigmoid(gate[i])`.
    pub fn gated_attention(
        &self,
        attn: &Buffer<f32>,
        gate: &Buffer<f32>,
        out: &mut Buffer<f32>,
        n: u32,
    ) -> anyhow::Result<()> {
        let params = gated_attention::Params { n };
        let groups = (n as usize).div_ceil(256) as u32;
        log::debug!("gated_attention: n={n}");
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
        Ok(())
    }

    /// Copy one token's embedding row from `emb` into `out` (`[hidden]`).
    pub fn gather_embed(
        &self,
        emb: &Buffer<f32>,
        token: u32,
        hidden: u32,
        out: &mut Buffer<f32>,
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
    pub fn gather_embed_dequant(
        &self,
        raw: &Buffer<u32>,
        kind: u32,
        token: u32,
        hidden: u32,
        vocab: u32,
        out: &mut Buffer<f32>,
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
    /// `f32` buffer laid out row-major `[out_rows, in_cols]`. `row_start` is
    /// the first output row within the full tensor (chunked LM head); `dst` must
    /// have at least `out_rows * in_cols` elements (it may be larger and is
    /// reused across dequants to keep VRAM low).
    ///
    /// K-quant types (block sizes 84..292 bytes) run the block-parallel
    /// kernel — one thread per 256-element block — which is orders of
    /// magnitude cheaper than one thread per element.
    pub fn dequant(
        &self,
        raw: &Buffer<u32>,
        kind: u32,
        out_rows: u32,
        in_cols: u32,
        row_start: u32,
        dst: &mut Buffer<f32>,
    ) -> anyhow::Result<()> {
        let numel = out_rows as usize * in_cols as usize;
        anyhow::ensure!(dst.len() >= numel, "dequant scratch too small");
        let params = dequant::Params {
            kind,
            out_rows,
            in_cols,
            row_start,
        };
        log::debug!("dequant: kind={kind} {out_rows}x{in_cols}");

        let block_parallel = matches!(kind, 10..=15);

        if block_parallel {
            let [pipeline] =
                self.create_compute_pipelines(&self.layouts.dequant, [c"dequant::dequant_blocks"])?;
            let blocks = numel.div_ceil(dequant::QK_K);
            let groups = (blocks as u32).div_ceil(DEQUANT_WG);

            let mut command_buffer = self.command_pool.buffer()?;
            self.layouts
                .dequant
                .bind(&mut command_buffer, raw, dst, &params);
            command_buffer.dispatch(pipeline, groups, 1, 1)?;
            command_buffer.submit(self.queue, &self.fence)?;
            self.fence.wait()?;
            return Ok(());
        }

        // Unquantized / Q8_0 fall-through: element-parallel kernel.
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.dequant, [c"dequant::dequant"])?;
        let groups = (numel.div_ceil(256)) as u32;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .dequant
            .bind(&mut command_buffer, raw, dst, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Dequant group count for the block kernel (blocks of `QK_K` elements,
    /// `DEQUANT_WG` blocks per workgroup).
    #[allow(dead_code)]
    pub fn dequant_groups(&self, numel: usize) -> u32 {
        let blocks = numel.div_ceil(dequant::QK_K);
        (blocks as u32).div_ceil(DEQUANT_WG)
    }

    /// No-op join kept for call sites: dequants are submitted synchronously
    /// on the compute queue now, so nothing is ever in flight when a GEMV
    /// reads the scratch.
    #[allow(dead_code)]
    pub fn dequant_join(&self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Write the result of a matrix-vector multiply into the caller-provided
    /// `output` buffer (`[rows]`), reused across calls to avoid allocation churn.
    pub fn matmul_gemv(
        &self,
        a: &Buffer<f32>,
        x: &Buffer<f32>,
        rows: u32,
        cols: u32,
        output: &mut Buffer<f32>,
    ) -> anyhow::Result<()> {
        ensure!(
            a.len() >= rows as usize * cols as usize
                && x.len() >= cols as usize
                && output.len() >= rows as usize,
            "matmul_gemv buffer sizes mismatch: a={} x={} out={} rows={rows} cols={cols}",
            a.len(),
            x.len(),
            output.len()
        );
        // Tile the cols in chunks sized to whole subgroups: each thread then
        // handles exactly one element per iteration with no idle lanes.
        let s = self.subgroup_size.max(1);
        let cols_per_iteration = (WG_SIZE / s).max(1) * s;
        let params = matmul_gemv::Params {
            rows,
            cols,
            cols_per_iteration,
        };
        log::debug!("matmul_gemv: params={params:?}");
        let [pipeline] = self
            .create_compute_pipelines(&self.layouts.matmul_gemv, [c"matmul_gemv::matmul_gemv"])?;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .matmul_gemv
            .bind(&mut command_buffer, a, x, output, &params);
        // One workgroup per output row; the kernel splits cols across its 256
        // threads (subgroup-sized tiles) and reduces internally.
        command_buffer.dispatch(pipeline, rows, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Write the result of a matrix multiply into the caller-provided `output`
    /// buffer (`[rows_m * cols_n]`), reused across calls to avoid allocation churn.
    ///
    /// Tile size is chosen dynamically based on the problem dimensions to
    /// balance workgroup occupancy and memory bandwidth utilization.
    pub fn matmul_gemm(
        &self,
        a: &Buffer<f32>,
        b: &Buffer<f32>,
        rows_m: u32,
        cols_k: u32,
        cols_n: u32,
        output: &mut Buffer<f32>,
    ) -> anyhow::Result<()> {
        ensure!(
            a.len() >= rows_m as usize * cols_k as usize
                && b.len() >= cols_k as usize * cols_n as usize
                && output.len() >= rows_m as usize * cols_n as usize,
            "matmul_gemm buffer sizes mismatch: a={} b={} out={} m={rows_m} k={cols_k} n={cols_n}",
            a.len(),
            b.len(),
            output.len()
        );

        // Dynamic tile sizing: tile_m * tile_n == WG_SIZE (256) so all threads
        // cooperate on one output tile. Align the tile height to the device's
        // subgroup size so each row of the tile maps to whole subgroups
        // (better load balance and shared-memory locality); never let tile_n
        // exceed the actual output width. Falls back to 16 when the subgroup
        // does not divide 256 evenly.
        let tile_m = {
            let s = self.subgroup_size;
            if s > 0 && WG_SIZE % s == 0 && (WG_SIZE / s) >= 1 {
                s
            } else {
                16
            }
        };
        let tile_n = (WG_SIZE / tile_m).min(cols_n.max(1));

        let params = matmul_gemm::Params {
            rows_m,
            cols_k,
            cols_n,
            tile_m,
            tile_n,
            num_subgroups: WG_SIZE / self.subgroup_size.max(1),
        };
        log::debug!("matmul_gemm: params={params:?}");

        let [pipeline] = self
            .create_compute_pipelines(&self.layouts.matmul_gemm, [c"matmul_gemm::matmul_gemm"])?;

        let groups_x = cols_n.div_ceil(tile_n);
        let groups_y = rows_m.div_ceil(tile_m);

        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .matmul_gemm
            .bind(&mut command_buffer, a, b, output, &params);
        command_buffer.dispatch(pipeline, groups_x, groups_y, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(())
    }

    /// Append the current `qkv` sample to a layer's conv history and advance the
    /// valid count. Then compute `conv_out = silu(conv(window))` from the layer's history.
    pub fn conv1d(
        &self,
        qkv: &Buffer<f32>,
        w: &Buffer<f32>,
        hist: &mut Buffer<f32>,
        count: &mut Buffer<u32>,
        out: &mut Buffer<f32>,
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
        conv_out: &Buffer<f32>,
        state: &mut Buffer<f32>,
        z: &Buffer<f32>,
        ssm_norm: &Buffer<f32>,
        alpha: &Buffer<f32>,
        beta_raw: &Buffer<f32>,
        dt_bias: &Buffer<f32>,
        a: &Buffer<f32>,
        out: &mut Buffer<f32>,
        params: &delta_net::DeltaParams,
    ) -> anyhow::Result<()> {
        log::debug!("delta_net: params={params:?}");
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
        Ok(())
    }

    pub fn argmax(&self, x: &Buffer<f32>, rows: u32, cols: u32) -> anyhow::Result<Buffer<u32>> {
        ensure!(
            x.len() >= rows as usize * cols as usize,
            "argmax buffer size mismatch: x={} rows={rows} cols={cols}",
            x.len()
        );
        let params = argmax::Params { rows, cols };
        let cols_groups = cols.div_ceil(argmax::WORKGROUP_THREADS as u32);
        let output = self.create_buffer(rows as usize)?;
        let partial_values = self.create_device_buffer::<f32>((cols_groups * rows) as usize)?;
        let partial_indexes = self.create_device_buffer::<u32>((cols_groups * rows) as usize)?;
        log::debug!("argmax: params={params:?}");
        let [reduce_pipeline, select_pipeline] = self.create_compute_pipelines(
            &self.layouts.argmax,
            [c"argmax::argmax_reduce", c"argmax::argmax_select"],
        )?;
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts.argmax.bind(
            &mut command_buffer,
            x,
            &output,
            &partial_values,
            &partial_indexes,
            &params,
        );
        command_buffer.dispatch(reduce_pipeline, cols_groups, rows, 1)?;
        command_buffer.dispatch(select_pipeline, rows, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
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
    rms_norm: RmsNormLayout,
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
                            + RmsNormLayout::set_count()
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
                            + RmsNormLayout::binding_count()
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
            rms_norm: RmsNormLayout::new(device, descriptor_pool)?,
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
        x: Buffer<f32>
    },
    set = [
        [x]
    ]
}
layout! {
    struct XYInplaceOperatrion<const n: u32> {
        x: Buffer<f32>,
        y: Buffer<f32>
    },
    set = [
        [x, y]
    ]
}
layout! {
    struct RmsNormLayout<const params: rms_norm::Params> {
        x: Buffer<f32>,
        out: Buffer<f32>,
        partials: Buffer<f32>
    },
    set = [
        [x, out, partials],
        [out, partials]
    ]
}
layout! {
    struct QkRopeLayout<const params: qk_rope::Params> {
        q_combined: Buffer<f32>,
        q_norm_w: Buffer<f32>,
        k: Buffer<f32>,
        k_norm_w: Buffer<f32>,
        q: Buffer<f32>,
        gate: Buffer<f32>
    },
    set = [
        [q_combined, q_norm_w, k, k_norm_w, q, gate]
    ]
}
layout! {
    struct GatedAttentionLayout<const params: gated_attention::Params> {
        attn: Buffer<f32>,
        gate: Buffer<f32>,
        out: Buffer<f32>
    },
    set = [
        [attn, gate, out]
    ]
}
layout! {
    struct MatmulGemvLayout<const params: matmul_gemv::Params> {
        a: Buffer<f32>,
        x: Buffer<f32>,
        output: Buffer<f32>
    },
    set = [
        [a, x, output]
    ]
}
layout! {
    struct MatmulGemmLayout<const params: matmul_gemm::Params> {
        a: Buffer<f32>,
        b: Buffer<f32>,
        output: Buffer<f32>
    },
    set = [
        [a, b, output]
    ]
}
layout! {
    struct ArgmaxLayout<const params: argmax::Params> {
        x: Buffer<f32>,
        output: Buffer<u32>,
        partial_values: Buffer<f32>,
        partial_indexes: Buffer<u32>
    },
    set = [
        [x, partial_values, partial_indexes],
        [output, partial_values, partial_indexes]
    ]
}
layout! {
    struct RopeLayout<const params: rope::Params> {
        x: Buffer<f32>
    },
    set = [
        [x]
    ]
}
layout! {
    struct AttentionLayout<const params: attention::Params> {
        q: Buffer<f32>,
        k: Buffer<f32>,
        v: Buffer<f32>,
        out: Buffer<f32>
    },
    set = [
        [q, k, v, out]
    ]
}
layout! {
    struct Conv1dLayout<const params: conv1d::ConvParams> {
        qkv: Buffer<f32>,
        w: Buffer<f32>,
        hist: Buffer<f32>,
        count: Buffer<u32>,
        out: Buffer<f32>
    },
    set = [
        [qkv, hist, count],
        [w, hist, count, out]
    ]
}
layout! {
    struct DeltaNetLayout<const params: delta_net::DeltaParams> {
        conv_out: Buffer<f32>,
        state: Buffer<f32>,
        z: Buffer<f32>,
        ssm_norm: Buffer<f32>,
        alpha: Buffer<f32>,
        beta_raw: Buffer<f32>,
        dt_bias: Buffer<f32>,
        a: Buffer<f32>,
        out: Buffer<f32>
    },
    set = [
        [conv_out, state, z, ssm_norm, alpha, beta_raw, dt_bias, a, out]
    ]
}
layout! {
    struct DequantLayout<const params: dequant::Params> {
        raw: Buffer<u32>,
        out: Buffer<f32>
    },
    set = [
        [raw, out]
    ]
}
layout! {
    struct GatherLayout<const params: gather::Params> {
        emb: Buffer<f32>,
        out: Buffer<f32>
    },
    set = [
        [emb, out]
    ]
}
layout! {
    struct GatherDequantLayout<const params: dequant::GatherParams> {
        raw: Buffer<u32>,
        out: Buffer<f32>
    },
    set = [
        [raw, out]
    ]
}
