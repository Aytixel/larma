use std::marker::PhantomData;

use anyhow::Context;
use ash::vk;

pub trait BufferTrait {
    fn descriptor_buffer_info(&self) -> vk::DescriptorBufferInfo;

    fn buffer_memory_barrier(&self) -> vk::BufferMemoryBarrier2<'_>;
}

pub struct Buffer<T> {
    handle: vk::Buffer,
    device: ash::Device,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    len: usize,
    ptr: *mut std::ffi::c_void,
    phantom: PhantomData<T>,
}

unsafe impl<T> Send for Buffer<T> {}
unsafe impl<T> Sync for Buffer<T> {}

impl<T> Buffer<T> {
    pub fn new(
        device: &ash::Device,
        memory_properties: &vk::PhysicalDeviceMemoryProperties,
        len: usize,
    ) -> anyhow::Result<Self> {
        let size = (len * size_of::<T>()) as vk::DeviceSize;
        let handle = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )
        }
        .context("buffer creation")?;

        let requirements = unsafe { device.get_buffer_memory_requirements(handle) };

        let memory_type_index = (0..memory_properties.memory_type_count)
            .find(|i| {
                requirements.memory_type_bits & (1u32 << *i) != 0
                    && memory_properties.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    && memory_properties.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                    && memory_properties.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            })
            .context("no suitable device-local host-visible memory type")?;

        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type_index),
                None,
            )
        }
        .context("memory allocation")?;

        unsafe { device.bind_buffer_memory(handle, memory, 0) }.context("buffer memory bind")?;

        let ptr = unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }
            .context("memory mapping")?;

        let flags = memory_properties.memory_types[memory_type_index as usize].property_flags;
        log::debug!("buffer created: size={size} mem_type={memory_type_index} flags={flags:?}");

        Ok(Self {
            handle,
            device: device.clone(),
            memory,
            size,
            len,
            ptr,
            phantom: PhantomData::default(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<T>(), self.len) }
    }

    /// Bulk-overwrite this buffer's storage from raw little-endian bytes,
    /// zero-padding the trailing bytes of the final partial `u32` word. The
    /// buffer must hold at least `bytes.len().div_ceil(4)` elements.
    ///
    /// This bypasses the intermediate `Vec<u32>` that `words_from_bytes`
    /// builds, so large tensors (e.g. the embedding table) are uploaded in one
    /// direct copy instead of two full passes.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        debug_assert!(self.len >= bytes.len().div_ceil(4));
        unsafe {
            let dst = self.ptr.cast::<u8>();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let rem = bytes.len() % 4;
            if rem != 0 {
                std::ptr::write_bytes(dst.add(bytes.len()), 0u8, 4 - rem);
            }
        }
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<T>(), self.len) }
    }
}

impl<T> BufferTrait for Buffer<T> {
    fn descriptor_buffer_info(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.handle)
            .offset(0)
            .range(self.size)
    }

    fn buffer_memory_barrier(&self) -> vk::BufferMemoryBarrier2<'_> {
        vk::BufferMemoryBarrier2::default()
            .buffer(self.handle)
            .offset(0)
            .size(self.size)
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.handle, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub struct GpuBuffer<T> {
    handle: vk::Buffer,
    device: ash::Device,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    phantom: PhantomData<T>,
}

unsafe impl<T> Send for GpuBuffer<T> {}
unsafe impl<T> Sync for GpuBuffer<T> {}

impl<T> GpuBuffer<T> {
    pub fn new(
        device: &ash::Device,
        memory_properties: &vk::PhysicalDeviceMemoryProperties,
        len: usize,
    ) -> anyhow::Result<Self> {
        let size = (len * size_of::<T>()) as vk::DeviceSize;
        let handle = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .context("buffer creation")?;

        let requirements = unsafe { device.get_buffer_memory_requirements(handle) };

        let memory_type_index = (0..memory_properties.memory_type_count as u32)
            .find(|i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && memory_properties.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    && !memory_properties.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .context("no suitable host-visible memory type")?;

        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type_index),
                None,
            )
        }
        .context("memory allocation")?;

        unsafe { device.bind_buffer_memory(handle, memory, 0) }.context("buffer memory bind")?;

        let flags = memory_properties.memory_types[memory_type_index as usize].property_flags;
        log::debug!("buffer created: size={size} mem_type={memory_type_index} flags={flags:?}");

        Ok(Self {
            handle,
            device: device.clone(),
            memory,
            size,
            phantom: PhantomData::default(),
        })
    }
}

impl<T> BufferTrait for GpuBuffer<T> {
    fn descriptor_buffer_info(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.handle)
            .offset(0)
            .range(self.size)
    }

    fn buffer_memory_barrier(&self) -> vk::BufferMemoryBarrier2<'_> {
        vk::BufferMemoryBarrier2::default()
            .buffer(self.handle)
            .offset(0)
            .size(self.size)
    }
}

impl<T> Drop for GpuBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.handle, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
