use std::borrow::Cow;

use anyhow::{Context, ensure};
use ash::vk;
use bytesize::ByteSize;

pub struct Uninit {
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
}

pub struct Init {
    device: ash::Device,
    shader_module: vk::ShaderModule,
}

pub struct Device<State> {
    physical_device_properties: vk::PhysicalDeviceProperties,
    physical_device_subgroup_properties: vk::PhysicalDeviceSubgroupProperties<'static>,
    physical_device_memory_properties: vk::PhysicalDeviceMemoryProperties,
    state: State,
}

impl<State> Device<State> {
    pub fn vendor_id(&self) -> u32 {
        self.physical_device_properties.vendor_id
    }

    pub fn device_id(&self) -> u32 {
        self.physical_device_properties.device_id
    }

    pub fn device_type(&self) -> vk::PhysicalDeviceType {
        self.physical_device_properties.device_type
    }

    pub fn formatted_device_type(&self) -> String {
        format!("{:?}", self.device_type())
            .to_lowercase()
            .replace("_", " ")
            .to_string()
    }

    pub fn device_name<'a>(&'a self) -> Cow<'a, str> {
        self.physical_device_properties
            .device_name_as_c_str()
            .expect("expected a device name")
            .to_string_lossy()
    }

    pub fn driver_version(&self) -> u32 {
        self.physical_device_properties.driver_version
    }

    pub fn formatted_driver_version(&self) -> String {
        let driver_version = self.driver_version();

        match self.vendor_id() {
            0x10DE => {
                // NVIDIA: 10 | 8 | 8 | 6
                let major = (driver_version >> 22) & 0x3FF;
                let minor = (driver_version >> 14) & 0xFF;
                let sub = (driver_version >> 6) & 0xFF;
                let patch = driver_version & 0x3F;
                format!("{major}.{minor}.{sub}.{patch}")
            }
            0x8086 if cfg!(target_os = "windows") => {
                // Intel on Windows: 18 | 14
                let major = driver_version >> 14;
                let minor = driver_version & 0x3FFF;
                format!("{major}.{minor}")
            }
            _ => {
                // Standard Vulkan / Mesa (AMD, Intel on Linux, etc.): 10 | 10 | 12
                let major = (driver_version >> 22) & 0x3FF;
                let minor = (driver_version >> 12) & 0x3FF;
                let patch = driver_version & 0xFFF;
                format!("{major}.{minor}.{patch}")
            }
        }
    }

    pub fn subgroup_size(&self) -> u32 {
        self.physical_device_subgroup_properties.subgroup_size
    }

    pub fn memory_capacity(&self) -> u64 {
        self.physical_device_memory_properties
            .memory_heaps_as_slice()
            .iter()
            .filter(|memory_heap| {
                memory_heap
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .map(|memory_heap| memory_heap.size)
            .max()
            .unwrap_or_default()
    }

    pub fn formatted_memory_capacity(&self) -> String {
        ByteSize::b(self.memory_capacity()).to_string()
    }
}

impl Device<Uninit> {
    pub fn new(
        instance: ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) -> anyhow::Result<Device<Uninit>> {
        let mut physical_device_subgroup_properties =
            vk::PhysicalDeviceSubgroupProperties::default();
        let mut physical_device_properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut physical_device_subgroup_properties);

        unsafe {
            instance
                .get_physical_device_properties2(physical_device, &mut physical_device_properties)
        };

        let physical_device_properties = physical_device_properties.properties.clone();

        ensure!(
            physical_device_properties.api_version >= vk::API_VERSION_1_3,
            "minimum required version vulkan 1.3"
        );
        ensure!(
            physical_device_subgroup_properties
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE),
            "no compute subgroup support"
        );
        ensure!(
            physical_device_subgroup_properties
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC),
            "no compute subgroup with support for arithmetic operations"
        );
        ensure!(
            physical_device_subgroup_properties
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::SHUFFLE),
            "no compute subgroup with support for shuffle operations"
        );

        let mut physical_device_memory_properties = vk::PhysicalDeviceMemoryProperties2::default();

        unsafe {
            instance.get_physical_device_memory_properties2(
                physical_device,
                &mut physical_device_memory_properties,
            )
        }

        let physical_device_memory_properties = physical_device_memory_properties.memory_properties;

        Ok(Device {
            physical_device_properties,
            physical_device_subgroup_properties,
            physical_device_memory_properties,
            state: Uninit {
                instance,
                physical_device,
            },
        })
    }

    pub fn init(self) -> anyhow::Result<Device<Init>> {
        let device = unsafe {
            self.state.instance.create_device(
                self.state.physical_device,
                &vk::DeviceCreateInfo::default(),
                // .queue_create_infos(&queue_create_infos)
                // .enabled_extension_names(&extensions)
                // .push_next(&mut features2),
                None,
            )
        }
        .context("vulkan device init")?;

        let shader_module = load_shader_module(&device)?;

        Ok(Device {
            physical_device_properties: self.physical_device_properties,
            physical_device_subgroup_properties: self.physical_device_subgroup_properties,
            physical_device_memory_properties: self.physical_device_memory_properties,
            state: Init {
                device,
                shader_module,
            },
        })
    }
}

fn load_shader_module(device: &ash::Device) -> anyhow::Result<vk::ShaderModule> {
    let spv_words = ash::util::read_spv(&mut std::io::Cursor::new(include_bytes!(env!(
        "SHADER_SPV_PATH"
    ))))?;

    unsafe {
        device.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(&spv_words),
            None,
        )
    }
    .context("shader module creation")
}

impl Device<Init> {}
