mod cpu;
mod vulkan;

pub use vulkan::{Backend as VulkanBackend, Buffer as VulkanBuffer, Device as VulkanDevice};

pub trait Device {}

pub trait Buffer {}
