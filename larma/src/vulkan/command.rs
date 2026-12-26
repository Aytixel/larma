use std::sync::atomic::Ordering;

use anyhow::Context;
use ash::vk;

use crate::vulkan::fence::Fence;

/// A command pool owning a small set of primary command buffers handed out
/// round-robin, so a buffer can be re-recorded while an earlier submission
/// of *another* buffer is still in flight (paired with rotating fences).
pub struct CommandPool {
    handle: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    next: std::sync::atomic::AtomicU32,
    device: ash::Device,
}

impl CommandPool {
    pub fn new(device: &ash::Device, queue_family_index: u32) -> anyhow::Result<Self> {
        Self::with_count(device, queue_family_index, 1)
    }

    /// Create a pool with `count` primary command buffers.
    pub fn with_count(
        device: &ash::Device,
        queue_family_index: u32,
        count: u32,
    ) -> anyhow::Result<Self> {
        let handle = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .context("command pool creation")?;

        let buffers = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(handle)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(count.max(1)),
            )
        }
        .context("command buffer allocation")?;

        Ok(Self {
            handle,
            buffers,
            next: std::sync::atomic::AtomicU32::new(0),
            device: device.clone(),
        })
    }

    pub fn buffer<'a>(&'a self) -> anyhow::Result<CommandBuffer<'a>> {
        let idx = self.next.fetch_add(1, Ordering::Relaxed) as usize;
        CommandBuffer::new(self, self.buffers[idx % self.buffers.len()])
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
    submitted: bool,
}

impl<'a> CommandBuffer<'a> {
    fn new(command_pool: &'a CommandPool, buffer: vk::CommandBuffer) -> anyhow::Result<Self> {
        unsafe {
            command_pool.device.begin_command_buffer(
                buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }

        Ok(Self {
            handle: buffer,
            device: command_pool.device.clone(),
            buffer_memory_barriers: Vec::new(),
            is_dispatched: false,
            submitted: false,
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

    /// Record a device-side buffer copy.
    pub fn copy_buffer(
        &mut self,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        unsafe {
            self.device.cmd_copy_buffer(
                self.handle,
                src,
                dst,
                &[vk::BufferCopy {
                    src_offset,
                    dst_offset,
                    size,
                }],
            );
        }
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

    /// End recording and submit to `queue`, signalling `fence` when the
    /// submission completes. The caller does *not* wait — this is the
    /// fire-and-forget path used for transfer-queue dequantization, so the
    /// host can keep issuing GEMMs while the dequant runs.
    pub fn submit_async(&mut self, queue: vk::Queue, fence: &Fence) -> anyhow::Result<()> {
        unsafe {
            self.device.end_command_buffer(self.handle)?;
            self.device.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[self.handle])],
                fence.handle(),
            )?;
        }
        self.submitted = true;

        Ok(())
    }

    /// End recording without submitting.
    pub fn end(&mut self) -> anyhow::Result<()> {
        unsafe { self.device.end_command_buffer(self.handle)? };
        self.submitted = true;

        Ok(())
    }
}

impl<'a> Drop for CommandBuffer<'a> {
    fn drop(&mut self) {
        if self.submitted {
            return;
        }
        // Never submitted: the pool must be reset before the buffer can be
        // checked out again.
        let _ = unsafe {
            self.device
                .reset_command_buffer(self.handle, vk::CommandBufferResetFlags::empty());
        };
    }
}
