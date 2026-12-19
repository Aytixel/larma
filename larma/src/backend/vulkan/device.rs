use std::ffi::CStr;

use anyhow::{Context, ensure};
use ash::vk;
use larma_shaders::rms_norm;

use crate::backend::{
    self,
    vulkan::{
        SPV_BYTES,
        buffer::{Buffer, GpuBuffer},
        command::CommandPool,
        extensions::Extensions,
        features::Features,
    },
};

pub struct Device {
    device: ash::Device,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    tranfer_queue: vk::Queue,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    command_pool: CommandPool,
    shader_module: vk::ShaderModule,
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

        // queue families
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };

        let mut compute_queue_family = None;
        let mut transfer_queue_family = None;

        for (index, family) in queue_families.iter().enumerate() {
            let index = index as u32;
            let supports_compute = family.queue_flags.contains(vk::QueueFlags::COMPUTE);
            let supports_transfer = family.queue_flags.contains(vk::QueueFlags::TRANSFER);

            if supports_compute && compute_queue_family.is_none() {
                compute_queue_family = Some(index);
            }
            if supports_transfer && transfer_queue_family.is_none() {
                transfer_queue_family = Some(index);
            }
        }

        let compute_queue_family = compute_queue_family.context("no compute queue family found")?;
        let transfer_queue_family = transfer_queue_family.unwrap_or(compute_queue_family);

        // create one queue per unique family (the driver hands out queue 0 of each family)
        let mut queue_create_infos = Vec::new();
        queue_create_infos.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(compute_queue_family)
                .queue_priorities(&[1.0]),
        );
        if transfer_queue_family != compute_queue_family {
            queue_create_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(transfer_queue_family)
                    .queue_priorities(&[1.0]),
            );
        }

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
        let tranfer_queue = if transfer_queue_family != compute_queue_family {
            unsafe { device.get_device_queue(transfer_queue_family, 0) }
        } else {
            queue
        };

        // descriptor set layout: two storage buffers (x, y)
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];

        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .context("descriptor set layout creation")?;

        let push_constant_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(64 as u32)
            .offset(0)];

        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&push_constant_range),
                None,
            )
        }
        .context("pipeline layout creation")?;

        let max_sets = 8;
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: max_sets * 2,
        }];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(max_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .context("descriptor pool creation")?;

        let command_pool = CommandPool::new(&device, compute_queue_family)?;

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
            tranfer_queue,
            layout,
            set_layout,
            descriptor_pool,
            command_pool,
            shader_module,
        })
    }

    fn create_compute_pipelines<const N: usize>(
        &self,
        functions: [&'static CStr; N],
    ) -> anyhow::Result<[vk::Pipeline; N]> {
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
                    .layout(self.layout)
            })
            .collect();
        let pipelines = unsafe {
            self.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &pipelines_create_info,
                None,
            )
        };

        Ok(pipelines
            .map_err(|(_, result)| result)?
            .try_into()
            .map_err(|_| {
                anyhow::anyhow!("the number of compute pipelines is not matching what is expected")
            })?)
    }

    pub fn create_buffer<T>(&self, len: usize) -> anyhow::Result<Buffer<T>> {
        Buffer::new(&self.device, &self.memory_properties, len)
    }

    pub fn create_buffer_from<T: Clone>(&self, slice: &[T]) -> anyhow::Result<Buffer<T>> {
        let mut buffer = self.create_buffer(slice.len())?;

        buffer.as_slice_mut().clone_from_slice(slice);

        Ok(buffer)
    }

    pub fn run_add(&self, x: &mut Buffer<f16>, y: &Buffer<f16>) -> anyhow::Result<()> {
        let n = x.len() as u32;

        // compute pipeline
        let [pipeline] = self.create_compute_pipelines([c"add::add"])?;

        // descriptor set: binding 0 -> x, binding 1 -> y
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&[self.set_layout]),
            )
        }
        .context("descriptor set allocation")?[0];

        unsafe {
            self.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&[x.descriptor_buffer_info()]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&[y.descriptor_buffer_info()]),
                ],
                &[],
            );
        }

        // record: bind, upload barriers, dispatch, readback barrier
        let cb = self.command_pool.buffer();

        unsafe {
            self.device
                .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            self.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            self.device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &n.to_ne_bytes(),
            );

            // mapped writes must be made visible to the compute shader
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[
                    x.buffer_memory_barrier()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    y.buffer_memory_barrier()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                ],
                &[],
            );

            let groups = x.len().div_ceil(256) as u32;
            self.device.cmd_dispatch(cb, groups, 1, 1);

            // shader writes must be visible to the host
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[x.buffer_memory_barrier()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
            );

            self.device.end_command_buffer(cb)?;
        }

        // submit + wait
        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .context("fence creation")?;

        unsafe {
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cb])],
                fence,
            )?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .context("fence wait")?;
            self.device.destroy_fence(fence, None);
        }

        log::debug!("add dispatch: n={n} groups={}", x.len().div_ceil(256));

        Ok(())
    }

    pub fn run_rms_norm(&self, x: &mut Buffer<f16>, epsilon: f32) -> anyhow::Result<()> {
        ensure!(!x.is_empty(), "rms_norm requires at least one element");

        let params = rms_norm::Params {
            n: x.len() as u32,
            epsilon,
        };
        let groups = x.len().div_ceil(256);

        // buffers
        let partials: GpuBuffer<f16> =
            GpuBuffer::new(&self.device, &self.memory_properties, groups)?;

        // compute pipelines
        let [reduce_pipeline, normalize_pipeline] = self.create_compute_pipelines([
            c"rms_norm::rms_norm_reduce",
            c"rms_norm::rms_norm_normalize",
        ])?;

        // descriptor set: binding 0 -> x, binding 1 -> partials
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&[self.set_layout]),
            )
        }
        .context("descriptor set allocation")?[0];

        unsafe {
            self.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&[x.descriptor_buffer_info()]),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&[partials.descriptor_buffer_info()]),
                ],
                &[],
            );
        }

        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .context("fence creation")?;

        {
            let cb = self.command_pool.buffer();

            unsafe {
                self.device
                    .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
                self.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.layout,
                    0,
                    &[set],
                    &[],
                );
                self.device.cmd_push_constants(
                    cb,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&params),
                );
                self.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[x.buffer_memory_barrier()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    &[],
                );
                self.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, reduce_pipeline);
                self.device.cmd_dispatch(cb, groups as u32, 1, 1);
                self.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[partials
                        .buffer_memory_barrier()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    &[],
                );
                self.device.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    normalize_pipeline,
                );
                self.device.cmd_dispatch(cb, groups as u32, 1, 1);
                self.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[x.buffer_memory_barrier()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)],
                    &[],
                );
                self.device.end_command_buffer(cb)?;
            }

            unsafe {
                self.device.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cb])],
                    fence,
                )?;
                self.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .context("fence wait")?;
            }
        }

        log::debug!("rms_norm: n={} epsilon={epsilon} groups={groups}", params.n);

        Ok(())
    }
}

impl backend::Device for Device {}
