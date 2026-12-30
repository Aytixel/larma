use anyhow::Context;
use ash::vk;

pub mod device;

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

    pub fn list_devices(&self) -> anyhow::Result<Vec<device::Device<device::Uninit>>> {
        Ok(unsafe { self.instance.enumerate_physical_devices() }
            .context("vulkan device selection")?
            .into_iter()
            .filter_map(|physical_device| {
                device::Device::new(self.instance.clone(), physical_device).ok()
            })
            .collect())
    }
}
