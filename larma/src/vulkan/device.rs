use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, CString},
    time::Instant,
};

use anyhow::{Context, ensure};
use ash::vk;
use ash::vk::Handle;
use larma_shaders::{argmax, attention, dequant, gather, matmul_gemm, matmul_gemv, rms_norm, rope};

use crate::{
    layout,
    vulkan::{
        SPV_BYTES,
        buffer::{Buffer, GpuBuffer},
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

        let mut extensions =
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

    fn create_gpu_buffer<T>(&self, len: usize) -> anyhow::Result<GpuBuffer<T>> {
        GpuBuffer::new(&self.device, &self.memory_properties, len)
    }

    pub fn create_buffer<T>(&self, len: usize) -> anyhow::Result<Buffer<T>> {
        Buffer::new(&self.device, &self.memory_properties, len)
    }

    pub fn create_buffer_from<T: Clone>(&self, slice: &[T]) -> anyhow::Result<Buffer<T>> {
        let mut buffer = self.create_buffer(slice.len())?;

        buffer.as_slice_mut().clone_from_slice(slice);

        Ok(buffer)
    }

    /// Allocate a host-visible `u32` buffer and fill it by byte-copying `bytes`
    /// (little-endian `u32` words consumed by the dequant kernels), zero-padding
    /// the final partial word. Skips building an intermediate `Vec<u32>`.
    pub fn create_buffer_from_bytes(&self, bytes: &[u8]) -> anyhow::Result<Buffer<u32>> {
        let mut buf = self.create_buffer(bytes.len().div_ceil(4))?;
        buf.write_bytes(bytes);
        Ok(buf)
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

    pub fn rms_norm(&self, x: &mut Buffer<f16>, epsilon: f32) -> anyhow::Result<()> {
        ensure!(!x.is_empty(), "rms_norm requires at least one element");

        let params = rms_norm::Params {
            n: x.len() as u32,
            epsilon,
        };

        let groups = x.len().div_ceil(rms_norm::WORKGROUP_THREADS);
        let partials = self.create_gpu_buffer::<f16>(groups)?;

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

    /// Copy one token's embedding row from `emb` into a fresh `[hidden]` buffer.
    pub fn gather_embed(
        &self,
        emb: &Buffer<f16>,
        token: u32,
        hidden: u32,
    ) -> anyhow::Result<Buffer<f16>> {
        let mut out = self.create_buffer(hidden as usize)?;
        let params = gather::Params { token, hidden };
        let [pipeline] =
            self.create_compute_pipelines(&self.layouts.gather, [c"gather::gather_embed"])?;
        let groups = hidden.div_ceil(256);
        let mut command_buffer = self.command_pool.buffer()?;
        self.layouts
            .gather
            .bind(&mut command_buffer, emb, &mut out, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(out)
    }

    /// Gather and dequantize one token's embedding row from raw `u32` bytes.
    pub fn gather_embed_dequant(
        &self,
        raw: &Buffer<u32>,
        kind: u32,
        token: u32,
        hidden: u32,
        vocab: u32,
    ) -> anyhow::Result<Buffer<f16>> {
        let mut out = self.create_buffer(hidden as usize)?;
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
            .bind(&mut command_buffer, raw, &mut out, &params);
        command_buffer.dispatch(pipeline, groups, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;
        self.fence.wait()?;
        Ok(out)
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

    /// Dequantize raw tensor bytes (as u32 words) into an `f16` buffer laid
    /// out row-major `[out_rows, in_cols]`.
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

    pub fn matmul_gemv(
        &self,
        a: &Buffer<f16>,
        x: &Buffer<f16>,
        rows: u32,
        cols: u32,
    ) -> anyhow::Result<Buffer<f16>> {
        ensure!(
            a.len() >= rows as usize * cols as usize && x.len() >= cols as usize,
            "matmul_gemv buffer sizes mismatch: a={} x={} rows={rows} cols={cols}",
            a.len(),
            x.len()
        );

        let params = matmul_gemv::Params { rows, cols };

        let mut output = self.create_buffer(rows as usize)?;
        let [pipeline] = self
            .create_compute_pipelines(&self.layouts.matmul_gemv, [c"matmul_gemv::matmul_gemv"])?;

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts
            .matmul_gemv
            .bind(&mut command_buffer, a, x, &mut output, &params);
        command_buffer.dispatch(pipeline, rows, 1, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("matmul_gemv: params={params:?}");

        Ok(output)
    }

    pub fn matmul_gemm(
        &self,
        a: &Buffer<f16>,
        b: &Buffer<f16>,
        rows_m: u32,
        cols_k: u32,
        cols_n: u32,
    ) -> anyhow::Result<Buffer<f16>> {
        ensure!(
            a.len() >= rows_m as usize * cols_k as usize
                && b.len() >= cols_k as usize * cols_n as usize,
            "matmul_gemm buffer sizes mismatch: a={} b={} m={rows_m} k={cols_k} n={cols_n}",
            a.len(),
            b.len()
        );

        let params = matmul_gemm::Params {
            rows_m,
            cols_k,
            cols_n,
        };

        let mut output = self.create_buffer(rows_m as usize * cols_n as usize)?;
        let [pipeline] = self
            .create_compute_pipelines(&self.layouts.matmul_gemm, [c"matmul_gemm::matmul_gemm"])?;

        let groups_x = cols_n.div_ceil(matmul_gemm::TILE);
        let groups_y = rows_m.div_ceil(matmul_gemm::TILE);

        let mut command_buffer = self.command_pool.buffer()?;

        self.layouts
            .matmul_gemm
            .bind(&mut command_buffer, a, b, &mut output, &params);
        command_buffer.dispatch(pipeline, groups_x, groups_y, 1)?;
        command_buffer.submit(self.queue, &self.fence)?;

        self.fence.wait()?;

        log::debug!("matmul_gemm: params={params:?}");

        Ok(output)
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
        let partial_values = self.create_gpu_buffer::<f16>((cols_groups * rows) as usize)?;
        let partial_indexes = self.create_gpu_buffer::<u32>((cols_groups * rows) as usize)?;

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
    rms_norm: RmsNormLayout,
    matmul_gemv: MatmulGemvLayout,
    matmul_gemm: MatmulGemmLayout,
    argmax: ArgmaxLayout,
    rope: RopeLayout,
    attention: AttentionLayout,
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
    struct RmsNormLayout<const params: rms_norm::Params> {
        x: &'a mut Buffer<f16>,
        partials: &'a GpuBuffer<f16>
    },
    set = [
        [x, partials]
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
        partial_values: &'a GpuBuffer<f16>,
        partial_indexes: &'a GpuBuffer<u32>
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
