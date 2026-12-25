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
}

impl Drop for Fence {
    fn drop(&mut self) {
        unsafe { self.device.destroy_fence(self.handle, None) };
    }
}
