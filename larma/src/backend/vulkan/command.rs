use anyhow::Context;
use ash::vk;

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

    pub fn buffer(&self) -> vk::CommandBuffer {
        self.buffer
    }
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        unsafe { self.device.destroy_command_pool(self.handle, None) };
    }
}
