use std::marker::PhantomData;
use std::sync::Arc;

use anyhow::Context;
use ash::vk;

/// Shared interface for GPU buffers, used by the layout binder to build
/// descriptor writes and pipeline barriers.
pub trait BufferTrait {
    fn descriptor_buffer_info(&self) -> vk::DescriptorBufferInfo;
    fn buffer_memory_barrier(&self) -> vk::BufferMemoryBarrier2<'_>;
    fn len(&self) -> usize;
}

/// Reference-counted handle for one device allocation (buffer + memory).
/// The allocation is destroyed when the last [`Buffer`] view of it drops, so
/// a [`Buffer`] can be sliced/reinterpreted without any copies or reallocation.
#[derive(Clone)]
pub(crate) struct BufferHead {
    device: ash::Device,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
}

impl BufferHead {
    fn new(
        device: &ash::Device,
        handle: vk::Buffer,
        memory: vk::DeviceMemory,
        size: u64,
        memory_properties: &vk::PhysicalDeviceMemoryProperties,
    ) -> Self {
        Self {
            device: device.clone(),
            handle,
            memory,
            size,
            memory_properties: memory_properties.clone(),
        }
    }
}

impl Drop for BufferHead {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.handle, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// A storage buffer. Normally backed by its own device-local allocation, but
/// [`Buffer::reslice`] / [`Buffer::reinterpret`] can create additional views
/// over the same allocation with zero copies.
pub struct Buffer<T> {
    head: Arc<BufferHead>,
    /// Byte offset of this view within the shared allocation.
    offset: u64,
    len: usize,
    phantom: PhantomData<T>,
}

unsafe impl<T> Send for Buffer<T> {}
unsafe impl<T> Sync for Buffer<T> {}

impl<T> Buffer<T> {
    /// Allocate a device-local buffer holding `len` elements. The returned
    /// buffer is usable as a compute storage buffer and as a transfer source or
    /// destination (for staging uploads/downloads).
    pub fn new(
        device: &ash::Device,
        memory_properties: &vk::PhysicalDeviceMemoryProperties,
        len: usize,
    ) -> anyhow::Result<Self> {
        let size = (len * size_of::<T>()) as vk::DeviceSize;

        let handle = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                ),
                None,
            )
        }
        .context("buffer creation")?;

        let requirements = unsafe { device.get_buffer_memory_requirements(handle) };

        // Prefer a truly device-local allocation (not host-visible).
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
            .context("no suitable device-local memory type")?;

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

        Ok(Self {
            head: Arc::new(BufferHead::new(
                device,
                handle,
                memory,
                size,
                memory_properties,
            )),
            offset: 0,
            len,
            phantom: PhantomData::default(),
        })
    }

    fn with_offset(head: Arc<BufferHead>, offset: u64, len: usize) -> Self {
        Self {
            head,
            offset,
            len,
            phantom: PhantomData::default(),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// A zero-copy view of `rows` consecutive `row_elems`-element rows of this
    /// buffer (row-major), sharing the same device allocation.
    pub fn reslice(&self, row_start: usize, rows: usize, row_elems: usize) -> Buffer<T> {
        Buffer::with_offset(
            self.head.clone(),
            self.offset + (row_start * row_elems * size_of::<T>()) as u64,
            rows * row_elems,
        )
    }

    /// Reinterpret the first `elems` elements of this buffer as `Buffer<U>`
    /// (zero copy; the allocation must be at least `elems * size_of::<U>()`
    /// bytes). Used to move dequantized `f16` weights to a `u32` view for the
    /// fast host-side download path.
    pub fn reinterpret<U>(&self, elems: usize) -> Buffer<U> {
        Buffer::with_offset(self.head.clone(), self.offset, elems)
    }

    pub(crate) fn handle(&self) -> vk::Buffer {
        self.head.handle
    }

    pub(crate) fn size(&self) -> vk::DeviceSize {
        (self.len as u64 * size_of::<T>() as u64) as vk::DeviceSize
    }

    pub(crate) fn device(&self) -> &ash::Device {
        &self.head.device
    }

    pub(crate) fn memory_properties(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.head.memory_properties
    }
}

impl<T> BufferTrait for Buffer<T> {
    fn descriptor_buffer_info(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.head.handle)
            .offset(self.offset)
            .range(self.size())
    }

    fn buffer_memory_barrier(&self) -> vk::BufferMemoryBarrier2<'_> {
        vk::BufferMemoryBarrier2::default()
            .buffer(self.head.handle)
            .offset(self.offset)
            .size(self.size())
    }

    fn len(&self) -> usize {
        self.len
    }
}

/// A host-visible, mappable staging buffer used only to move data across the
/// host↔device boundary (uploads/downloads). Not meant for residency.
pub(crate) struct Staging<T> {
    handle: vk::Buffer,
    device: ash::Device,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    len: usize,
    ptr: *mut std::ffi::c_void,
    phantom: PhantomData<T>,
}

unsafe impl<T> Send for Staging<T> {}
unsafe impl<T> Sync for Staging<T> {}

impl<T> Staging<T> {
    pub(crate) fn new(
        device: &ash::Device,
        memory_properties: &vk::PhysicalDeviceMemoryProperties,
        len: usize,
    ) -> anyhow::Result<Self> {
        let size = (len * size_of::<T>()) as vk::DeviceSize;
        let handle = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
        }
        .context("staging buffer creation")?;

        let requirements = unsafe { device.get_buffer_memory_requirements(handle) };

        let memory_type_index = (0..memory_properties.memory_type_count as u32)
            .find(|i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && memory_properties.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                    && memory_properties.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            })
            .context("no suitable host-visible staging memory type")?;

        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type_index),
                None,
            )
        }
        .context("staging memory allocation")?;

        unsafe { device.bind_buffer_memory(handle, memory, 0) }.context("staging bind")?;

        let ptr = unsafe { device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }
            .context("staging memory mapping")?;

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

    pub(crate) fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<T>(), self.len) }
    }

    pub(crate) fn as_slice_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<T>(), self.len) }
    }

    /// Bulk-overwrite this buffer's storage from raw little-endian bytes,
    /// zero-padding the trailing bytes of the final partial `T` word.
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        let elem_size = size_of::<T>();
        debug_assert!(self.len >= bytes.len().div_ceil(elem_size));
        unsafe {
            let dst = self.ptr.cast::<u8>();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            let rem = bytes.len() % elem_size;
            if rem != 0 {
                std::ptr::write_bytes(dst.add(bytes.len()), 0u8, elem_size - rem);
            }
        }
    }

    pub(crate) fn handle(&self) -> vk::Buffer {
        self.handle
    }

    pub(crate) fn size(&self) -> vk::DeviceSize {
        self.size
    }
}

impl<T> Drop for Staging<T> {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.handle, None);
            self.device.free_memory(self.memory, None);
        }
    }
}
