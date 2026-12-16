//! GPU buffers, each with its own memory allocation.

use std::ptr::NonNull;
use std::sync::Arc;

use ash::vk;

use super::device::{Gpu, vk_err};
use crate::backend::gpu::{GpuBuffer, Placement};
use crate::error::{Error, Result};

pub struct Buffer {
    gpu: Arc<Gpu>,
    pub(crate) handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    mapped: Option<NonNull<u8>>,
}

// SAFETY: the mapped pointer refers to memory owned by this buffer; access goes through
// `&self`/`&mut self` methods that copy data in or out, so moving the buffer between threads
// or sharing references is sound as long as the GPU is not writing concurrently, which the
// backend guarantees by waiting for each submission before touching mapped memory.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// See [`Device::buffer`](crate::backend::gpu::Device::buffer).
    pub fn new(gpu: &Arc<Gpu>, size: u64, placement: Placement) -> Result<Self> {
        let size = size.max(4).next_multiple_of(4);
        if size > gpu.limits.max_storage_buffer_range as u64 {
            return Err(Error::Gpu(format!(
                "a {size}-byte buffer exceeds this device's storage buffer limit of {} bytes",
                gpu.limits.max_storage_buffer_range
            )));
        }
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info.
        let handle = unsafe { gpu.device.create_buffer(&info, None) }.map_err(vk_err("creating a buffer"))?;

        let finish = || -> Result<(vk::DeviceMemory, Option<NonNull<u8>>)> {
            // SAFETY: `handle` was just created on this device.
            let req = unsafe { gpu.device.get_buffer_memory_requirements(handle) };
            use vk::MemoryPropertyFlags as F;
            let preferences: &[F] = match placement {
                Placement::Device => &[F::DEVICE_LOCAL],
                // Cached memory first: reading results back from write-combined memory is slow.
                Placement::Host => &[
                    F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw() | F::HOST_CACHED.as_raw()),
                    F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw()),
                ],
            };
            let type_index = preferences
                .iter()
                .find_map(|&f| gpu.memory_type(req.memory_type_bits, f))
                .ok_or_else(|| Error::Gpu(format!("no suitable memory type for a {placement:?} buffer")))?;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(type_index);
            // SAFETY: valid allocation info for this device.
            let memory = unsafe { gpu.device.allocate_memory(&alloc, None) }.map_err(|e| {
                Error::Gpu(format!(
                    "allocating {:.1} MiB of {placement:?} memory failed: {e}",
                    req.size as f64 / (1 << 20) as f64
                ))
            })?;
            let bind_and_map = || -> Result<Option<NonNull<u8>>> {
                // SAFETY: `memory` is unbound, large enough and of an allowed type.
                unsafe { gpu.device.bind_buffer_memory(handle, memory, 0) }
                    .map_err(vk_err("binding buffer memory"))?;
                if placement == Placement::Device {
                    return Ok(None);
                }
                // SAFETY: the memory is host-visible and not mapped yet.
                let ptr = unsafe { gpu.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                    .map_err(vk_err("mapping buffer memory"))?;
                Ok(NonNull::new(ptr.cast()))
            };
            match bind_and_map() {
                Ok(mapped) => Ok((memory, mapped)),
                Err(e) => {
                    // SAFETY: the allocation is ours and unused.
                    unsafe { gpu.device.free_memory(memory, None) };
                    Err(e)
                }
            }
        };

        match finish() {
            Ok((memory, mapped)) => Ok(Self {
                gpu: gpu.clone(),
                handle,
                memory,
                size,
                mapped,
            }),
            Err(e) => {
                // SAFETY: the buffer is ours and unused.
                unsafe { gpu.device.destroy_buffer(handle, None) };
                Err(e)
            }
        }
    }

    fn mapped(&self) -> NonNull<u8> {
        self.mapped.expect("buffer is host-visible")
    }
}

impl GpuBuffer for Buffer {
    fn size(&self) -> u64 {
        self.size
    }

    fn host_visible(&self) -> bool {
        self.mapped.is_some()
    }

    fn write(&mut self, offset: usize, data: &[u8]) {
        assert!(offset + data.len() <= self.size as usize, "write past the end of the buffer");
        // SAFETY: the range was bounds-checked against the mapping, `data` cannot overlap
        // driver-owned memory, and `&mut self` excludes concurrent CPU access.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped().as_ptr().add(offset), data.len());
        }
    }

    fn read(&self, offset: usize, out: &mut [u8]) {
        assert!(offset + out.len() <= self.size as usize, "read past the end of the buffer");
        // SAFETY: as in `write`; the GPU is idle whenever the backend reads results.
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped().as_ptr().add(offset), out.as_mut_ptr(), out.len());
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the owner waits for the device to be idle before dropping buffers, so no
        // submitted work references them. Freeing mapped memory unmaps it implicitly.
        unsafe {
            self.gpu.device.destroy_buffer(self.handle, None);
            self.gpu.device.free_memory(self.memory, None);
        }
    }
}
