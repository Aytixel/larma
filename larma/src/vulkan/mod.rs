use anyhow::Context;
use ash::vk;

pub use crate::vulkan::{buffer::Buffer, device::Device};

mod buffer;
mod command;
mod device;
mod extensions;
mod features;
mod fence;
mod layout;

const SPV_BYTES: &[u8] = include_bytes!(env!("SHADER_SPV_PATH"));

pub struct Backend {
    _entry: ash::Entry,
    instance: ash::Instance,
}

impl Backend {
    pub fn new() -> anyhow::Result<Self> {
        let entry = unsafe { ash::Entry::load() }.context("vulkan init")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
        }
        .context("vulkan init")?;

        Ok(Self {
            _entry: entry,
            instance,
        })
    }

    pub fn select_devices(&self) -> anyhow::Result<Vec<Device>> {
        unsafe { self.instance.enumerate_physical_devices() }
            .context("vulkan device selection")?
            .into_iter()
            .map(|physical_device| Device::new(&self.instance, physical_device))
            .collect()
    }
}
