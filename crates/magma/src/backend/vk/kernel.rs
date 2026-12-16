//! Compute pipelines and command recording.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use bytemuck::Pod;

use super::buffer::Buffer;
use super::device::{Gpu, vk_err};
use crate::backend::gpu::{CommandRunner, Commands, GpuBuffer, KernelTimes};
use crate::error::{Error, Result};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

/// One compute pipeline with `n_bindings` storage-buffer bindings and a push-constant block.
pub struct Kernel {
    gpu: Arc<Gpu>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    n_bindings: usize,
    push_size: usize,
    name: Arc<str>,
}

impl Kernel {
    /// `spec0`, if given, sets specialization constant 0.
    pub(super) fn new(gpu: &Arc<Gpu>, name: &str, n_bindings: usize, push_size: usize, spec0: Option<u32>) -> Result<Self> {
        let spirv = SHADERS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, bytes)| *bytes)
            .ok_or_else(|| Error::Gpu(format!("shader `{name}` was not built")))?;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
            .map_err(|e| Error::Gpu(format!("shader `{name}` is not valid SPIR-V: {e}")))?;
        let device = &gpu.device;

        let mut k = Self {
            gpu: gpu.clone(),
            module: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            n_bindings,
            push_size,
            name: name.into(),
        };
        // Handles are stored in `k` as they are created so that an early return destroys them
        // through `Drop` (destroying null handles is a no-op).

        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: `code` is validated SPIR-V words that outlive the call.
        k.module = unsafe { device.create_shader_module(&info, None) }
            .map_err(vk_err("creating a shader module"))?;

        let bindings: Vec<_> = (0..n_bindings as u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: valid create info; the push-descriptor extension is enabled on the device.
        k.set_layout = unsafe { device.create_descriptor_set_layout(&info, None) }
            .map_err(vk_err("creating a descriptor set layout"))?;

        let set_layouts = [k.set_layout];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_size as u32)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&ranges);
        // SAFETY: valid create info referencing live handles.
        k.layout = unsafe { device.create_pipeline_layout(&info, None) }
            .map_err(vk_err("creating a pipeline layout"))?;

        let spec_data = spec0.unwrap_or(0).to_ne_bytes();
        let spec_entries = [vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4)];
        let spec = vk::SpecializationInfo::default()
            .map_entries(&spec_entries)
            .data(&spec_data);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(k.module)
            .name(c"main");
        if spec0.is_some() {
            stage = stage.specialization_info(&spec);
        }
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(k.layout)];
        // SAFETY: valid create info; all referenced data outlives the call.
        let pipelines = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
            .map_err(|(_, e)| Error::Gpu(format!("creating the `{name}` pipeline: {e}")))?;
        k.pipeline = pipelines[0];
        Ok(k)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: owners wait for the device to be idle before dropping kernels; destroying
        // null handles (after a failed construction) is permitted.
        unsafe {
            let d = &self.gpu.device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_shader_module(self.module, None);
        }
    }
}

/// Records commands into the command buffer of a [`Runner`].
pub struct Recorder<'a> {
    gpu: &'a Gpu,
    cmd: vk::CommandBuffer,
    profile: Option<&'a Profile>,
    /// Inside [`Recorder::together`]: barriers are put off until it ends.
    held: std::cell::Cell<bool>,
    /// A barrier was put off.
    owed: std::cell::Cell<bool>,
}

impl Recorder<'_> {
    /// Make all writes so far visible to every later compute or transfer command.
    fn barrier(&self) {
        if self.held.get() {
            self.owed.set(true);
            return;
        }
        use vk::AccessFlags as A;
        use vk::PipelineStageFlags as S;
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
            .dst_access_mask(A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE)];
        // SAFETY: recording state; the barrier structure outlives the call.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.cmd,
                S::COMPUTE_SHADER | S::TRANSFER,
                S::COMPUTE_SHADER | S::TRANSFER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }
}

impl Commands<Gpu> for Recorder<'_> {
    /// Without barriers between the commands, and with one after them.
    fn together(&self, record: impl FnOnce()) {
        assert!(!self.held.replace(true), "together: nested");
        record();
        self.held.set(false);
        if self.owed.replace(false) {
            self.barrier();
        }
    }

    /// Bind `buffers` to bindings `0..`, set the push constants and dispatch. Followed by a
    /// barrier so later commands see the results.
    fn dispatch<P: Pod>(&self, kernel: &Kernel, buffers: &[&Buffer], push: &P, groups: [u32; 3]) {
        assert_eq!(buffers.len(), kernel.n_bindings, "binding count");
        assert_eq!(size_of::<P>(), kernel.push_size, "push constant size");
        if groups.contains(&0) {
            return;
        }
        let max = self.gpu.limits.max_compute_work_group_count;
        assert!(
            groups.iter().zip(max).all(|(&g, m)| g <= m),
            "dispatch {groups:?} exceeds the device limit {max:?}"
        );
        let infos: Vec<_> = buffers
            .iter()
            .map(|b| [vk::DescriptorBufferInfo::default().buffer(b.handle).range(vk::WHOLE_SIZE)])
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let slot = self.profile.and_then(|p| p.begin(self, &kernel.name));
        // SAFETY: the command buffer is in the recording state (guaranteed by `Runner::run`),
        // all handles are alive, and the borrow of `buffers` in the caller keeps them alive
        // until the commands have executed (`run` waits for completion).
        unsafe {
            let d = &self.gpu.device;
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            self.gpu.push_descriptor.cmd_push_descriptor_set(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                kernel.layout,
                0,
                &writes,
            );
            d.cmd_push_constants(
                self.cmd,
                kernel.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(push),
            );
            d.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);
        }
        if let (Some(p), Some(slot)) = (self.profile, slot) {
            p.end(self, slot);
        }
        self.barrier();
    }

    fn copy(&self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
        assert!(src_offset + size <= src.size() && dst_offset + size <= dst.size(), "copy out of bounds");
        if size == 0 {
            return;
        }
        let region = [vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size)];
        // SAFETY: recording state, live handles, in-bounds region (checked above).
        unsafe {
            self.gpu.device.cmd_copy_buffer(self.cmd, src.handle, dst.handle, &region);
        }
        self.barrier();
    }

    fn zero(&self, dst: &Buffer, offset: u64, size: u64) {
        assert!(offset + size <= dst.size(), "zero out of bounds");
        assert!(offset % 4 == 0 && size % 4 == 0, "zero: unaligned range");
        if size == 0 {
            return;
        }
        // SAFETY: recording state, live handle, in-bounds aligned range (checked above).
        unsafe {
            self.gpu.device.cmd_fill_buffer(self.cmd, dst.handle, offset, size, 0);
        }
        self.barrier();
    }
}

/// Owns a command buffer and runs recorded work to completion.
pub struct Runner {
    gpu: Arc<Gpu>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    profile: Option<Profile>,
    /// Recording commands, and submitting and waiting for them.
    host_time: [Duration; 2],
}

/// Per-kernel GPU time, measured with timestamp queries around every dispatch.
struct Profile {
    pool: vk::QueryPool,
    /// Kernel of each dispatch recorded in the current command buffer.
    pending: std::cell::RefCell<Vec<Arc<str>>>,
    totals: KernelTimes,
}

impl Profile {
    /// Dispatches that can be timed per submission; later ones go unmeasured.
    const CAPACITY: u32 = 1024;

    fn begin(&self, rec: &Recorder<'_>, name: &Arc<str>) -> Option<u32> {
        let mut pending = self.pending.borrow_mut();
        let slot = pending.len() as u32;
        if slot >= Self::CAPACITY {
            return None;
        }
        pending.push(name.clone());
        // SAFETY: recording state; the query was reset at the start of this command buffer.
        unsafe {
            rec.gpu.device.cmd_write_timestamp(rec.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, slot * 2);
        }
        Some(slot)
    }

    fn end(&self, rec: &Recorder<'_>, slot: u32) {
        // SAFETY: as in `begin`.
        unsafe {
            rec.gpu.device.cmd_write_timestamp(rec.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.pool, slot * 2 + 1);
        }
    }
}

impl Runner {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: valid create info.
        let pool = unsafe { d.create_command_pool(&info, None) }.map_err(vk_err("creating a command pool"))?;
        let mut r = Self {
            gpu: gpu.clone(),
            pool,
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            profile: None,
            host_time: Default::default(),
        };
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is alive; on failure `r` is dropped and destroys it.
        r.cmd = unsafe { d.allocate_command_buffers(&info) }.map_err(vk_err("allocating a command buffer"))?[0];
        // SAFETY: valid create info.
        r.fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(vk_err("creating a fence"))?;
        Ok(r)
    }
}

impl CommandRunner<Gpu> for Runner {
    fn enable_profiling(&mut self) -> Result<()> {
        if self.profile.is_some() {
            return Ok(());
        }
        if self.gpu.limits.timestamp_compute_and_graphics == vk::FALSE {
            return Err(Error::Gpu("this device does not support timestamp queries".into()));
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(Profile::CAPACITY * 2);
        // SAFETY: valid create info.
        let pool = unsafe { self.gpu.device.create_query_pool(&info, None) }
            .map_err(vk_err("creating a query pool"))?;
        self.profile = Some(Profile {
            pool,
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

    fn run(&mut self, record: impl FnOnce(&Recorder<'_>)) -> Result<()> {
        let d = &self.gpu.device;
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer is not pending (every previous `run` waited for its
        // fence, and the pool allows per-buffer reset, which `begin` does implicitly).
        unsafe { d.begin_command_buffer(self.cmd, begin_ref(&begin)) }.map_err(vk_err("beginning a command buffer"))?;
        if let Some(p) = &self.profile {
            p.pending.borrow_mut().clear();
            // SAFETY: recording state; the pool is alive and not in use by pending work.
            unsafe { d.cmd_reset_query_pool(self.cmd, p.pool, 0, Profile::CAPACITY * 2) };
        }
        let started = Instant::now();
        record(&Recorder {
            gpu: &self.gpu,
            cmd: self.cmd,
            profile: self.profile.as_ref(),
            held: Default::default(),
            owed: Default::default(),
        });
        self.host_time[0] += started.elapsed();
        let started = Instant::now();
        let cmds = [self.cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        // SAFETY: the buffer was begun above; the fence is unsignaled (reset below after use);
        // buffers referenced by the commands are borrowed by the caller for the whole call.
        unsafe {
            d.end_command_buffer(self.cmd).map_err(vk_err("ending a command buffer"))?;
            d.queue_submit(self.gpu.queue, &submit, self.fence).map_err(vk_err("submitting work"))?;
            let waited = d.wait_for_fences(&[self.fence], true, u64::MAX);
            if waited.is_err() {
                // Device loss or similar: make sure nothing is still executing before the
                // caller's buffers can be released.
                let _ = d.device_wait_idle();
            }
            waited.map_err(vk_err("waiting for the GPU"))?;
            d.reset_fences(&[self.fence]).map_err(vk_err("resetting a fence"))?;
        }
        self.host_time[1] += started.elapsed();
        if let Some(p) = &mut self.profile {
            let names = std::mem::take(&mut *p.pending.borrow_mut());
            let mut stamps = vec![0u64; names.len() * 2];
            if !names.is_empty() {
                // SAFETY: the queries were written by the submission that just completed.
                unsafe {
                    d.get_query_pool_results(p.pool, 0, &mut stamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                }
                .map_err(vk_err("reading timestamps"))?;
            }
            let period = self.gpu.limits.timestamp_period as f64;
            for (name, pair) in names.iter().zip(stamps.chunks_exact(2)) {
                p.totals.add(name, pair[1].wrapping_sub(pair[0]) as f64 * period);
            }
        }
        Ok(())
    }
}

fn begin_ref<'a>(b: &'a vk::CommandBufferBeginInfo<'a>) -> &'a vk::CommandBufferBeginInfo<'a> {
    b
}

impl Drop for Runner {
    fn drop(&mut self) {
        // SAFETY: `run` never returns while work is pending, so the pool and fence are idle.
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            if let Some(p) = &self.profile {
                self.gpu.device.destroy_query_pool(p.pool, None);
            }
            self.gpu.device.destroy_fence(self.fence, None);
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
    }
}
