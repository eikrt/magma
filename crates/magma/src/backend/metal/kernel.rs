//! Compute pipelines and command recording.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck::Pod;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCommonCounterSetTimestamp,
    MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLComputePipelineState, MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor, MTLCounterSamplingPoint, MTLCounterSet, MTLDevice, MTLDispatchType, MTLLibrary, MTLSize,
    MTLStorageMode,
};

use super::buffer::Buffer;
use super::device::{Gpu, metal_err};
use crate::backend::gpu::{CommandRunner, Commands, GpuBuffer, KernelTimes};
use crate::error::{Error, Result};

/// Threads per simdgroup that the kernels are written for.
const SIMD_WIDTH: usize = 32;

/// One compute pipeline with `n_bindings` buffers, followed by a block of parameters.
pub struct Kernel {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    n_bindings: usize,
    push_size: usize,
    /// Threads per threadgroup.
    local: usize,
    name: Arc<str>,
}

impl Kernel {
    pub(super) fn new(gpu: &Gpu, name: &str, n_bindings: usize, push_size: usize, local: Option<u32>) -> Result<Self> {
        let function = gpu
            .library()?
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| Error::Gpu(format!("there is no Metal kernel `{name}`")))?;
        let pipeline = gpu
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(metal_err(&format!("creating the `{name}` pipeline")))?;
        let (width, most) = (pipeline.threadExecutionWidth(), pipeline.maxTotalThreadsPerThreadgroup());
        let local = local.map_or(most, |n| n as usize);
        if width != SIMD_WIDTH || local > most {
            return Err(Error::Gpu(format!(
                "the `{name}` kernel needs simdgroups of {SIMD_WIDTH} and threadgroups of {local} threads; this device \
                 offers {width} and {most}"
            )));
        }
        Ok(Self {
            pipeline,
            n_bindings,
            push_size,
            local,
            name: name.into(),
        })
    }
}

type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

/// Records commands into a command buffer of a [`Runner`].
pub struct Recorder<'a> {
    runner: &'a Runner,
    commands: &'a ProtocolObject<dyn MTLCommandBuffer>,
    /// Takes all commands, which may run at the same time but for the barriers between them.
    /// With a profile there is none: times can only be taken around whole encoders, so every
    /// command gets its own.
    encoder: Option<Encoder>,
    /// Inside [`Commands::together`]: barriers are put off until it ends.
    held: Cell<bool>,
    /// A barrier was put off.
    owed: Cell<bool>,
}

impl Recorder<'_> {
    /// Run `groups` threadgroups of `kernel` on `buffers`, each from a byte offset.
    fn encode(&self, kernel: &Kernel, buffers: &[(&Buffer, u64)], params: &[u8], groups: [u32; 3]) {
        let own = match &self.encoder {
            Some(_) => None,
            None => Some(self.runner.timed_encoder(self.commands, &kernel.name)),
        };
        let encoder = own.as_ref().or(self.encoder.as_ref()).expect("one of the two exists");
        encoder.setComputePipelineState(&kernel.pipeline);
        for (i, (buffer, offset)) in buffers.iter().enumerate() {
            // SAFETY: the offset is inside the buffer (`copy` and `zero` check theirs, the
            // others are zero). The command buffer keeps the buffer alive, and the checks of
            // the operations in `gpu::ops` keep the kernels inside it.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&buffer.raw), *offset as usize, i) };
        }
        let bytes = NonNull::from(params).cast::<c_void>();
        // SAFETY: `params` is a live slice of this length, which Metal copies.
        unsafe { encoder.setBytes_length_atIndex(bytes, params.len(), buffers.len()) };
        let size = |[width, height, depth]: [usize; 3]| MTLSize { width, height, depth };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups.map(|g| g as usize)), size([kernel.local, 1, 1]));
        match own {
            // Metal itself orders encoders that use the same buffers.
            Some(encoder) => encoder.endEncoding(),
            None => self.barrier(),
        }
    }

    /// Have later commands wait for all so far and see what they wrote.
    fn barrier(&self) {
        if self.held.get() {
            self.owed.set(true);
        } else if let Some(encoder) = &self.encoder {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }
}

impl Drop for Recorder<'_> {
    /// Also when recording panics: Metal insists that encoders are ended.
    fn drop(&mut self) {
        if let Some(encoder) = &self.encoder {
            encoder.endEncoding();
        }
    }
}

/// Threadgroups that `bytes` bytes take in the kernels that copy and clear words.
fn word_groups(kernel: &Kernel, bytes: u64) -> (u32, [u32; 3]) {
    let words = u32::try_from(bytes / 4).expect("a range of less than 16 GiB");
    (words, [words.div_ceil(kernel.local as u32), 1, 1])
}

impl Commands<Gpu> for Recorder<'_> {
    fn together(&self, record: impl FnOnce()) {
        assert!(!self.held.replace(true), "together: nested");
        record();
        self.held.set(false);
        if self.owed.replace(false) {
            self.barrier();
        }
    }

    fn dispatch<P: Pod>(&self, kernel: &Kernel, buffers: &[&Buffer], params: &P, groups: [u32; 3]) {
        assert_eq!(buffers.len(), kernel.n_bindings, "binding count");
        assert_eq!(size_of::<P>(), kernel.push_size, "parameter size");
        if groups.contains(&0) {
            return;
        }
        let mut bound = [(buffers[0], 0); 8];
        for (to, from) in bound.iter_mut().zip(buffers) {
            to.0 = from;
        }
        self.encode(kernel, &bound[..buffers.len()], bytemuck::bytes_of(params), groups);
    }

    fn copy(&self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
        assert!(src_offset + size <= src.size() && dst_offset + size <= dst.size(), "copy out of bounds");
        assert!((src_offset | dst_offset | size) % 4 == 0, "copy: unaligned range");
        if size == 0 {
            return;
        }
        let kernel = &self.runner.copy;
        let (words, groups) = word_groups(kernel, size);
        self.encode(kernel, &[(src, src_offset), (dst, dst_offset)], bytemuck::bytes_of(&words), groups);
    }

    fn zero(&self, dst: &Buffer, offset: u64, size: u64) {
        assert!(offset + size <= dst.size(), "zero out of bounds");
        assert!((offset | size) % 4 == 0, "zero: unaligned range");
        if size == 0 {
            return;
        }
        let kernel = &self.runner.zero;
        let (words, groups) = word_groups(kernel, size);
        self.encode(kernel, &[(dst, offset)], bytemuck::bytes_of(&words), groups);
    }
}

/// Owns a command queue and runs recorded work to completion.
pub struct Runner {
    gpu: Arc<Gpu>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    copy: Kernel,
    zero: Kernel,
    profile: Option<Profile>,
    /// Recording commands, and submitting and waiting for them.
    host_time: [Duration; 2],
}

/// Per-kernel GPU time, measured with timestamps around every command.
struct Profile {
    stamps: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    /// Kernel of each command recorded in the current command buffer.
    pending: RefCell<Vec<Arc<str>>>,
    totals: KernelTimes,
}

// SAFETY: the sample buffer is only used by the `Runner` that owns it, through `&mut self` or
// while one of its recorders (which stay on one thread) is alive.
unsafe impl Send for Profile {}

impl Profile {
    /// Commands that can be timed per submission; later ones go unmeasured. Two stamps of
    /// eight bytes for each make up the most that a sample buffer can hold.
    const CAPACITY: usize = 2048;
}

impl Runner {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let queue = gpu.device.newCommandQueue().ok_or_else(|| Error::Gpu("creating a command queue failed".into()))?;
        if let Some(set) = &gpu.resident {
            queue.addResidencySet(set);
        }
        Ok(Self {
            queue,
            copy: Kernel::new(gpu, "copy", 2, 4, None)?,
            zero: Kernel::new(gpu, "zero", 1, 4, None)?,
            gpu: gpu.clone(),
            profile: None,
            host_time: Default::default(),
        })
    }

    /// An encoder for one command of `kernel`, timed if there is room for its stamps.
    fn timed_encoder(&self, commands: &ProtocolObject<dyn MTLCommandBuffer>, kernel: &Arc<str>) -> Encoder {
        let pass = MTLComputePassDescriptor::computePassDescriptor();
        if let Some(p) = &self.profile {
            let mut pending = p.pending.borrow_mut();
            let slot = pending.len();
            if slot < Profile::CAPACITY {
                // SAFETY: there is an attachment 0, and the sample buffer has two stamps for
                // each of `CAPACITY` slots.
                unsafe {
                    let stamps = pass.sampleBufferAttachments().objectAtIndexedSubscript(0);
                    stamps.setSampleBuffer(Some(&p.stamps));
                    stamps.setStartOfEncoderSampleIndex(slot * 2);
                    stamps.setEndOfEncoderSampleIndex(slot * 2 + 1);
                }
                pending.push(kernel.clone());
            }
        }
        commands.computeCommandEncoderWithDescriptor(&pass).expect("a command buffer that is being recorded gives encoders")
    }
}

impl CommandRunner<Gpu> for Runner {
    fn run(&mut self, record: impl FnOnce(&Recorder<'_>)) -> Result<()> {
        // Command buffers and encoders are autoreleased.
        autoreleasepool(|_| {
            let started = Instant::now();
            let commands = self.queue.commandBuffer().ok_or_else(|| Error::Gpu("creating a command buffer failed".into()))?;
            let encoder = match &self.profile {
                Some(p) => {
                    p.pending.borrow_mut().clear();
                    None
                }
                None => Some(
                    commands
                        .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                        .ok_or_else(|| Error::Gpu("creating a command encoder failed".into()))?,
                ),
            };
            let recorder = Recorder {
                runner: self,
                commands: &commands,
                encoder,
                held: Cell::new(false),
                owed: Cell::new(false),
            };
            record(&recorder);
            drop(recorder);
            self.host_time[0] += started.elapsed();

            let started = Instant::now();
            commands.commit();
            commands.waitUntilCompleted();
            self.host_time[1] += started.elapsed();
            if commands.status() != MTLCommandBufferStatus::Completed {
                let reason = commands.error().map_or_else(|| "unknown error".into(), |e| e.localizedDescription().to_string());
                return Err(Error::Gpu(format!("running commands: {reason}")));
            }
            if let Some(p) = &mut self.profile {
                let names = p.pending.take();
                if names.is_empty() {
                    return Ok(());
                }
                // SAFETY: the range holds the stamps that the finished commands wrote.
                let data = unsafe { p.stamps.resolveCounterRange(NSRange::new(0, names.len() * 2)) }
                    .ok_or_else(|| Error::Gpu("reading timestamps failed".into()))?;
                let stamp = |b: &[u8]| u64::from_ne_bytes(b.try_into().expect("eight bytes"));
                for (name, pair) in names.iter().zip(data.to_vec().chunks_exact(16)) {
                    let (from, to) = (stamp(&pair[..8]), stamp(&pair[8..]));
                    // A stamp that could not be taken is all ones.
                    let ns = if from.max(to) == u64::MAX { 0 } else { to.saturating_sub(from) };
                    p.totals.add(name, ns as f64);
                }
            }
            Ok(())
        })
    }

    fn enable_profiling(&mut self) -> Result<()> {
        if self.profile.is_some() {
            return Ok(());
        }
        let device = &self.gpu.device;
        // SAFETY: a constant string of the framework.
        let wanted = unsafe { MTLCommonCounterSetTimestamp };
        let set = device.counterSets().and_then(|sets| sets.iter().find(|s| *s.name() == *wanted));
        let (Some(set), true) = (set, device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary)) else {
            return Err(Error::Gpu("this device does not support timestamps".into()));
        };
        let descriptor = MTLCounterSampleBufferDescriptor::new();
        descriptor.setCounterSet(Some(&set));
        descriptor.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: any count is fine; one that is too large makes the next call fail.
        unsafe { descriptor.setSampleCount(Profile::CAPACITY * 2) };
        let stamps = device
            .newCounterSampleBufferWithDescriptor_error(&descriptor)
            .map_err(metal_err("creating a buffer for timestamps"))?;
        self.profile = Some(Profile {
            stamps,
            pending: Default::default(),
            totals: KernelTimes::default(),
        });
        Ok(())
    }

    fn profile(&self) -> Vec<(String, u64, f64)> {
        self.profile.as_ref().map_or_else(Vec::new, |p| p.totals.rows())
    }

    fn host_time(&self) -> [Duration; 2] {
        self.host_time
    }

    fn reset_host_time(&mut self) {
        self.host_time = Default::default();
    }
}
