use std::{
    ffi::{CStr, c_char},
    marker::PhantomData,
    ops::Deref,
};

use anyhow::ensure;
use ash::vk;

#[derive(Debug)]
pub struct Extensions<'a> {
    supported_extensions: Vec<vk::ExtensionProperties>,
    selected_extensions: Vec<*const c_char>,
    _lifetime: PhantomData<&'a u8>,
}

impl<'a> Extensions<'a> {
    pub fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            supported_extensions: unsafe {
                instance.enumerate_device_extension_properties(physical_device)
            }?,
            selected_extensions: Vec::new(),
            _lifetime: PhantomData::default(),
        })
    }

    pub fn has(&self, extension: &CStr) -> bool {
        self.supported_extensions.iter().any(|supported_extension| {
            supported_extension.extension_name_as_c_str() == Ok(extension)
        })
    }

    pub fn add(&mut self, extension: &'a CStr) -> anyhow::Result<()> {
        ensure!(self.has(extension), "extension {extension:?} not supported");

        self.selected_extensions.push(extension.as_ptr());

        Ok(())
    }
}

impl<'a> Deref for Extensions<'a> {
    type Target = [*const c_char];

    fn deref(&self) -> &Self::Target {
        &self.selected_extensions
    }
}
