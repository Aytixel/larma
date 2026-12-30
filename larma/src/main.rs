use anyhow::Context;

use crate::vulkan::Backend;

mod vulkan;

pub fn main() -> anyhow::Result<()> {
    env_logger::try_init_from_env(
        env_logger::Env::new()
            .filter_or("LARMA_LOG", "info")
            .write_style("LARMA_LOG_STYLE"),
    )?;

    let backend = Backend::new()?;

    log::info!("Device list ('*' = selected):");
    log::info!("");

    let mut selected_device = None;

    for device in backend.list_devices()? {
        log::info!(
            " {} (vulkan {} - {}) [{:x}:{:x}] {} - v{}",
            if selected_device.is_none() { "*" } else { "-" },
            device.formatted_device_type(),
            device.formatted_memory_capacity(),
            device.vendor_id(),
            device.device_id(),
            device.device_name(),
            device.formatted_driver_version()
        );

        selected_device = Some(device);
    }

    log::info!("");

    let selected_device = selected_device.context("no device selected")?.init()?;

    Ok(())
}
