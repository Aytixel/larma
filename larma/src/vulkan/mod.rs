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

    /// Enumerate devices, sorted by available VRAM (largest heap first) so the
    /// caller's `first()` picks the GPU most likely to fit the model.
    pub fn select_devices(&self) -> anyhow::Result<Vec<Device>> {
        let mut devices: Vec<(u64, Device)> = unsafe { self.instance.enumerate_physical_devices() }
            .context("vulkan device selection")?
            .into_iter()
            .map(|physical_device| -> anyhow::Result<(u64, Device)> {
                let memory = unsafe {
                    self.instance
                        .get_physical_device_memory_properties(physical_device)
                };
                let heap_size = memory
                    .memory_heaps
                    .iter()
                    .map(|heap| heap.size)
                    .max()
                    .unwrap_or(0);
                let device = Device::new(&self.instance, physical_device)?;
                Ok((heap_size, device))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        devices.sort_by(|a, b| b.0.cmp(&a.0));

        Ok(devices.into_iter().map(|(_, device)| device).collect())
    }
}
