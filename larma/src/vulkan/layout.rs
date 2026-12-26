use ash::vk;

pub trait MemoryLayout {
    fn handle(&self) -> vk::PipelineLayout;

    fn set_count() -> u32;

    fn binding_count() -> u32;
}

#[macro_export]
macro_rules! layout {
    (
        struct $name:ident $(<const $constant_name:ident: $constant_ty:ty>)? {
            $($buffer_name:ident: $buffer_ty:ty),+
        },
        set = [$(
            [$($buffer:ident),*]
        ),*]
    ) => {
        struct $name {
            device: ash::Device,
            descriptor_pool: ash::vk::DescriptorPool,
            pipeline_layout: ash::vk::PipelineLayout,
            descriptor_sets: Vec<ash::vk::DescriptorSet>,
            descriptor_set_layouts: Vec<ash::vk::DescriptorSetLayout>,
        }

        impl $name {
            pub fn new(device: &ash::Device, descriptor_pool: ash::vk::DescriptorPool) -> anyhow::Result<Self> {
                use anyhow::Context;

                let mut descriptor_set_layouts = Vec::new();

                $(
                    let bindings: Vec<ash::vk::DescriptorSetLayoutBinding> = [$(
                        layout!(@descriptor_set_layout_binding $buffer)
                    ),*]
                        .into_iter()
                        .enumerate()
                        .map(|(index, binding)| binding.binding(index as u32))
                        .collect();

                    let descriptor_set_layout = unsafe {
                        device.create_descriptor_set_layout(
                            &ash::vk::DescriptorSetLayoutCreateInfo::default()
                                .bindings(&bindings),
                            None,
                        )
                    }
                    .context("descriptor set layout creation")?;

                    descriptor_set_layouts.push(descriptor_set_layout);
                )*

                let descriptor_sets = unsafe {
                    device.allocate_descriptor_sets(
                        &ash::vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(descriptor_pool)
                            .set_layouts(&descriptor_set_layouts),
                    )
                }
                .context("descriptor set allocation")?;

                let pipeline_layout = unsafe {
                    device.create_pipeline_layout(
                        &ash::vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&descriptor_set_layouts)
                            .push_constant_ranges(&[
                                $(layout!(@push_constant_range $constant_ty))?
                            ]),
                        None,
                    )
                }
                .context("pipeline layout creation")?;

                Ok(Self {
                    device: device.clone(),
                    descriptor_pool,
                    pipeline_layout,
                    descriptor_sets,
                    descriptor_set_layouts,
                })
            }

            #[allow(unused_assignments)]
            pub fn bind<'a>(
                &self,
                command_buffer: &mut super::command::CommandBuffer<'a>,
                $($buffer_name: &'a $buffer_ty,)+
                $($constant_name: &$constant_ty)?
            ) {
                use super::buffer::BufferTrait;

                // Barriers belong to *this* recording: round-robin command
                // buffers carry over whatever the previous (possibly longer)
                // submission of the same handle recorded, and stale ranges
                // past the current dispatch can fault on some drivers.
                command_buffer.buffer_memory_barriers.clear();
                command_buffer.buffer_memory_barriers.extend([$($buffer_name.buffer_memory_barrier()),+]);

                let mut descriptor_writes = Vec::new();
                let mut descriptor_set_index = 0;
                let mut binding_index;

                $(
                    binding_index = 0;

                    $(
                        let buffer_info = [$buffer.descriptor_buffer_info()];

                        descriptor_writes.push(
                            ash::vk::WriteDescriptorSet::default()
                                .dst_set(self.descriptor_sets[descriptor_set_index])
                                .dst_binding(binding_index as u32)
                                .descriptor_type(ash::vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(&buffer_info)
                        );

                        binding_index += 1;
                    )*

                    descriptor_set_index += 1;
                )*

                unsafe {
                    self.device.update_descriptor_sets(&descriptor_writes, &[]);
                    self.device.cmd_bind_descriptor_sets(
                        command_buffer.handle,
                        ash::vk::PipelineBindPoint::COMPUTE,
                        self.pipeline_layout,
                        0,
                        &self.descriptor_sets,
                        &[],
                    );
                    $(
                        self.device.cmd_push_constants(
                            command_buffer.handle,
                            self.pipeline_layout,
                            ash::vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of($constant_name),
                        );
                    )?
                }
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                unsafe {
                    self.device.destroy_pipeline_layout(self.pipeline_layout, None);
                    self.device.free_descriptor_sets(
                        self.descriptor_pool,
                        &self.descriptor_sets
                    ).ok();

                    for descriptor_set_layout in &self.descriptor_set_layouts {
                        self.device.destroy_descriptor_set_layout(
                            *descriptor_set_layout,
                            None
                        );
                    }
                }
            }
        }

        impl crate::vulkan::layout::MemoryLayout for $name {
            fn handle(&self) -> ash::vk::PipelineLayout {
                self.pipeline_layout
            }

            fn set_count() -> u32 {
                let mut count = 0;
                $(
                    count += 1;
                    $(
                        layout!(@count $buffer);
                    )*
                )*
                count
            }

            fn binding_count() -> u32 {
                let mut count = 0;
                $(
                    $(
                        count += 1;
                        layout!(@count $buffer);
                    )*
                )*
                count
            }
        }
    };
    (@descriptor_set_layout_binding $buffer:ident) => {
         ash::vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(ash::vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(ash::vk::ShaderStageFlags::COMPUTE)
    };
    (@push_constant_range $constant:ty) => {
        ash::vk::PushConstantRange::default()
            .stage_flags(ash::vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<$constant>() as u32)
            .offset(0)
    };
    (@count $tt:tt) => {};
}
