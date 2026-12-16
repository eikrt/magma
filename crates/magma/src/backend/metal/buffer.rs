//! Metal buffers. The CPU and the GPU share their memory, so all of them are host-visible.

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResidencySet, MTLResourceOptions};

use super::device::Gpu;
use crate::backend::gpu::{Device, GpuBuffer};
use crate::error::{Error, Result};

pub struct Buffer {
    pub(super) raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
    gpu: Arc<Gpu>,
}

// SAFETY: Metal's objects can be used from any thread. The contents are only accessed through
// `&self`/`&mut self` methods that copy data in or out, which is sound as long as the GPU does
// not use them at the same time; the backend waits for each submission before it touches them.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// See [`Device::buffer`](crate::backend::gpu::Device::buffer).
    pub fn new(gpu: &Arc<Gpu>, size: u64) -> Result<Self> {
        let size = (size.max(4) as usize).next_multiple_of(4);
        let limit = gpu.device.maxBufferLength();
        if size > limit {
            return Err(Error::Gpu(format!("a {size}-byte buffer exceeds this device's limit of {limit} bytes")));
        }
        let (used, usable) = (gpu.device.currentAllocatedSize() as u64, gpu.memory_limit().unwrap_or(u64::MAX));
        if used + size as u64 > usable {
            let mib = |b: u64| b as f64 / (1 << 20) as f64;
            return Err(Error::Gpu(format!(
                "a buffer of {:.1} MiB does not fit: {:.0} of the {:.0} MiB that the GPU can use are taken",
                mib(size as u64),
                mib(used),
                mib(usable)
            )));
        }
        let raw = gpu
            .device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Gpu(format!("allocating {:.1} MiB of memory failed", size as f64 / (1 << 20) as f64)))?;
        if let Some(set) = &gpu.resident {
            set.addAllocation(ProtocolObject::from_ref(&*raw));
            set.commit();
            set.requestResidency();
        }
        Ok(Self {
            raw,
            size,
            gpu: gpu.clone(),
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(set) = &self.gpu.resident {
            set.removeAllocation(ProtocolObject::from_ref(&*self.raw));
            set.commit();
        }
    }
}

impl GpuBuffer for Buffer {
    fn size(&self) -> u64 {
        self.size as u64
    }

    fn host_visible(&self) -> bool {
        true
    }

    fn write(&mut self, offset: usize, data: &[u8]) {
        assert!(offset + data.len() <= self.size, "write past the end of the buffer");
        // SAFETY: the range was checked against the buffer, `data` cannot overlap memory that
        // Metal allocated, and `&mut self` excludes concurrent CPU access.
        unsafe {
            let at = self.raw.contents().cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), at.as_ptr(), data.len());
        }
    }

    fn read(&self, offset: usize, out: &mut [u8]) {
        assert!(offset + out.len() <= self.size, "read past the end of the buffer");
        // SAFETY: as in `write`; the GPU is idle whenever the backend reads results.
        unsafe {
            let at = self.raw.contents().cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(at.as_ptr(), out.as_mut_ptr(), out.len());
        }
    }
}
