use ash::vk;

#[derive(Default, Debug)]
pub struct Features<'a> {
    vulkan_1_1: vk::PhysicalDeviceVulkan11Features<'a>,
    vulkan_1_2: vk::PhysicalDeviceVulkan12Features<'a>,
    vulkan_1_3: vk::PhysicalDeviceVulkan13Features<'a>,
    pipeline_executable: vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR<'a>,
    cooperative_matrix: vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'a>,
}

impl<'a> Features<'a> {
    pub fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) -> anyhow::Result<Self> {
        let mut features = Self::default();

        unsafe {
            instance.get_physical_device_features2(physical_device, &mut features.features());
        }

        Ok(features)
    }

    pub fn features(&mut self) -> vk::PhysicalDeviceFeatures2<'_> {
        vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut self.vulkan_1_1)
            .push_next(&mut self.vulkan_1_2)
            .push_next(&mut self.vulkan_1_3)
            .push_next(&mut self.pipeline_executable)
            .push_next(&mut self.cooperative_matrix)
    }
}
