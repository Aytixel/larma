use std::marker::PhantomData;

use anyhow::Context;
use ash::vk;
use bytemuck::NoUninit;

use crate::backend::vulkan::{buffer::VulkanBuffer, fence::Fence};

/// A command pool owning a single primary command buffer.
pub struct CommandPool {
    handle: vk::CommandPool,
    buffer: vk::CommandBuffer,
    device: ash::Device,
}

impl CommandPool {
    pub fn new(device: &ash::Device, queue_family_index: u32) -> anyhow::Result<Self> {
        let handle = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family_index),
                None,
            )
        }
        .context("command pool creation")?;

        let buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(handle)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .context("command buffer allocation")?[0];

        Ok(Self {
            handle,
            buffer,
            device: device.clone(),
        })
    }

    pub fn buffer<'a>(&'a self) -> anyhow::Result<CommandBuffer<'a>> {
        CommandBuffer::new(self)
    }
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        unsafe { self.device.destroy_command_pool(self.handle, None) };
    }
}

pub struct CommandBuffer<'a> {
    handle: vk::CommandBuffer,
    device: ash::Device,
    buffers: Vec<&'a dyn VulkanBuffer>,
    is_dispatched: bool,
    phantom: PhantomData<&'a u8>,
}

impl<'a> CommandBuffer<'a> {
    fn new(command_pool: &'a CommandPool) -> anyhow::Result<Self> {
        unsafe {
            command_pool.device.begin_command_buffer(
                command_pool.buffer,
                &vk::CommandBufferBeginInfo::default(),
            )?;
        }

        Ok(Self {
            handle: command_pool.buffer,
            device: command_pool.device.clone(),
            buffers: Vec::new(),
            is_dispatched: false,
            phantom: PhantomData::default(),
        })
    }

    pub fn set_buffers(
        &mut self,
        layout: vk::PipelineLayout,
        descriptor_pool: vk::DescriptorPool,
        descriptor_set_layout: vk::DescriptorSetLayout,
        buffers: impl IntoIterator<Item = &'a dyn VulkanBuffer>,
    ) -> anyhow::Result<()> {
        self.buffers.extend(buffers);

        let set = unsafe {
            self.device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptor_pool)
                        .set_layouts(&[descriptor_set_layout]),
                )
                .context("descriptor set allocation")?[0]
        };

        let buffers_info: Vec<[vk::DescriptorBufferInfo; 1]> = self
            .buffers
            .iter()
            .map(|buffer| [buffer.descriptor_buffer_info()])
            .collect();
        let descriptor_writes: Vec<vk::WriteDescriptorSet> = buffers_info
            .iter()
            .enumerate()
            .map(|(index, buffer_info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(index as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(buffer_info)
            })
            .collect();

        unsafe {
            self.device.update_descriptor_sets(&descriptor_writes, &[]);
            self.device.cmd_bind_descriptor_sets(
                self.handle,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set],
                &[],
            );
        }

        Ok(())
    }

    pub fn set_constants<T: NoUninit>(
        &self,
        layout: vk::PipelineLayout,
        constants: &T,
    ) -> anyhow::Result<()> {
        unsafe {
            self.device.cmd_push_constants(
                self.handle,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(constants),
            );
        }

        Ok(())
    }

    fn barrier(&self) -> anyhow::Result<()> {
        let buffer_memory_barriers: Vec<vk::BufferMemoryBarrier2> = self
            .buffers
            .iter()
            .map(|buffer| {
                buffer
                    .buffer_memory_barrier()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
            })
            .collect();

        let dependency_info =
            vk::DependencyInfo::default().buffer_memory_barriers(&buffer_memory_barriers);

        unsafe {
            self.device
                .cmd_pipeline_barrier2(self.handle, &dependency_info);
        }

        Ok(())
    }

    pub fn dispatch(
        &mut self,
        pipeline: vk::Pipeline,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) -> anyhow::Result<()> {
        if self.is_dispatched {
            self.barrier()?;
        }

        unsafe {
            self.device
                .cmd_bind_pipeline(self.handle, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device
                .cmd_dispatch(self.handle, group_count_x, group_count_y, group_count_z);
        }

        self.is_dispatched = true;

        Ok(())
    }

    pub fn submit(self, queue: vk::Queue, fence: &Fence) -> anyhow::Result<()> {
        unsafe {
            self.device.end_command_buffer(self.handle)?;
            self.device.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[self.handle])],
                fence.handle(),
            )?;
        }

        Ok(())
    }
}
