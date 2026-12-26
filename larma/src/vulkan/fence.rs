use anyhow::Context;
use ash::vk;

pub struct Fence {
    handle: vk::Fence,
    device: ash::Device,
}

impl Fence {
    pub fn new(device: &ash::Device) -> anyhow::Result<Self> {
        let handle = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .context("fence creation")?;

        Ok(Self {
            handle,
            device: device.clone(),
        })
    }

    pub(super) fn handle(&self) -> vk::Fence {
        self.handle
    }

    pub fn wait(&self) -> anyhow::Result<()> {
        unsafe {
            self.device
                .wait_for_fences(&[self.handle], true, u64::MAX)
                .context("fence wait")?;
        }

        Ok(())
    }

    /// Reset to unsignaled. Required before the fence can be associated
    /// with a new submission (a fence that is already signaled and has no
    /// pending submission is a validation error, and some drivers take the
    /// queue down with it).
    #[allow(dead_code)]
    pub fn reset(&self) -> anyhow::Result<()> {
        unsafe {
            self.device
                .reset_fences(&[self.handle])
                .context("fence reset")?;
        }

        Ok(())
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        unsafe { self.device.destroy_fence(self.handle, None) };
    }
}
