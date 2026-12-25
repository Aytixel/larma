use std::marker::PhantomData;

use anyhow::Context;
use ash::vk;

use crate::vulkan::fence::Fence;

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
    pub(super) handle: vk::CommandBuffer,
    device: ash::Device,
    pub(super) buffer_memory_barriers: Vec<vk::BufferMemoryBarrier2<'a>>,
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
            buffer_memory_barriers: Vec::new(),
            is_dispatched: false,
            phantom: PhantomData::default(),
        })
    }

    fn barrier(&self) -> anyhow::Result<()> {
        let buffer_memory_barriers: Vec<vk::BufferMemoryBarrier2> = self
            .buffer_memory_barriers
            .iter()
            .map(|buffer_memory_barrier| {
                buffer_memory_barrier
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
