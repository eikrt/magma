//! Compute pipelines, command recording and the tensor operations built on them.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use super::buffer::{Buffer, Placement};
use super::device::{Gpu, vk_err};
use crate::error::{Error, Result};
use crate::gguf::GgmlType;
use crate::model::RopeKind;
use crate::quant::gpu::{GpuLayout, repack};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

/// Row groups handled along the x dimension of a matmul dispatch; further groups go along z.
/// Keeps group counts within the 65535 every implementation guarantees.
const MATMUL_GROUPS_X: u32 = 32768;

/// One compute pipeline with `n_bindings` storage-buffer bindings and a push-constant block.
pub struct Kernel {
    gpu: Arc<Gpu>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    n_bindings: usize,
    push_size: usize,
    name: &'static str,
}

impl Kernel {
    /// `spec0`, if given, sets specialization constant 0.
    fn new(gpu: &Arc<Gpu>, name: &'static str, n_bindings: usize, push_size: usize, spec0: Option<u32>) -> Result<Self> {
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
            name,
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
}

impl Recorder<'_> {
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
        let slot = self.profile.and_then(|p| p.begin(self, kernel.name));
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

    /// Copy `size` bytes between buffers.
    pub fn copy(&self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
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

    /// Make all writes so far visible to every later compute or transfer command.
    fn barrier(&self) {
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

/// Owns a command buffer and runs recorded work to completion.
pub struct Runner {
    gpu: Arc<Gpu>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    profile: Option<Profile>,
}

/// Per-kernel GPU time, measured with timestamp queries around every dispatch.
struct Profile {
    pool: vk::QueryPool,
    /// Kernel of each dispatch recorded in the current command buffer.
    pending: std::cell::RefCell<Vec<&'static str>>,
    /// Kernel name -> (dispatches, nanoseconds).
    totals: HashMap<&'static str, (u64, f64)>,
}

impl Profile {
    /// Dispatches that can be timed per submission; later ones go unmeasured.
    const CAPACITY: u32 = 1024;

    fn begin(&self, rec: &Recorder<'_>, name: &'static str) -> Option<u32> {
        let mut pending = self.pending.borrow_mut();
        let slot = pending.len() as u32;
        if slot >= Self::CAPACITY {
            return None;
        }
        pending.push(name);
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

    /// Start measuring GPU time per kernel. Fails if the device has no timestamp support.
    pub fn enable_profiling(&mut self) -> Result<()> {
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
            totals: HashMap::new(),
        });
        Ok(())
    }

    /// `(kernel, dispatches, total milliseconds)` measured so far, slowest first.
    pub fn profile(&self) -> Vec<(&'static str, u64, f64)> {
        let mut rows: Vec<_> = self
            .profile
            .iter()
            .flat_map(|p| p.totals.iter().map(|(&name, &(n, ns))| (name, n, ns / 1e6)))
            .collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        rows
    }

    /// Record commands with `record`, submit them and wait until the GPU has finished.
    pub fn run(&mut self, record: impl FnOnce(&Recorder<'_>)) -> Result<()> {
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
        record(&Recorder {
            gpu: &self.gpu,
            cmd: self.cmd,
            profile: self.profile.as_ref(),
        });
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
                let entry = p.totals.entry(name).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += pair[1].wrapping_sub(pair[0]) as f64 * period;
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

/// Copies CPU data into device buffers through a reusable staging buffer.
pub struct Uploader {
    staging: Buffer,
}

impl Uploader {
    const STAGING_BYTES: usize = 64 << 20;

    pub fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        Ok(Self {
            staging: Buffer::new(gpu, Self::STAGING_BYTES as u64, Placement::Host)?,
        })
    }

    /// Create a device buffer holding `bytes`.
    pub fn buffer(&mut self, gpu: &Arc<Gpu>, runner: &mut Runner, bytes: &[u8]) -> Result<Buffer> {
        let dst = Buffer::new(gpu, bytes.len() as u64, Placement::Device)?;
        let mut offset = 0u64;
        for chunk in bytes.chunks(Self::STAGING_BYTES) {
            self.staging.write(0, chunk);
            runner.run(|rec| rec.copy(&self.staging, 0, &dst, offset, chunk.len() as u64))?;
            offset += chunk.len() as u64;
        }
        Ok(dst)
    }

    pub fn buffer_f32(&mut self, gpu: &Arc<Gpu>, runner: &mut Runner, data: &[f32]) -> Result<Buffer> {
        self.buffer(gpu, runner, bytemuck::cast_slice(data))
    }

    /// Read `n` f32 elements back from the start of a device buffer.
    pub fn download_f32(&mut self, runner: &mut Runner, src: &Buffer, n: usize) -> Result<Vec<f32>> {
        assert!(n as u64 * 4 <= src.size(), "download past the end of the buffer");
        let mut out = vec![0f32; n];
        let mut done = 0;
        for chunk in out.chunks_mut(Self::STAGING_BYTES / 4) {
            let bytes = chunk.len() as u64 * 4;
            runner.run(|rec| rec.copy(src, done, &self.staging, 0, bytes))?;
            self.staging.read(0, bytemuck::cast_slice_mut(chunk));
            done += bytes;
        }
        Ok(out)
    }
}

/// A weight matrix in video memory.
pub struct Weight {
    pub buffer: Buffer,
    pub layout: GpuLayout,
    pub n_in: usize,
    pub n_out: usize,
}

impl Weight {
    /// Repack and upload a `[n_in, n_out]` tensor from its raw GGUF bytes.
    pub fn upload(
        gpu: &Arc<Gpu>,
        runner: &mut Runner,
        uploader: &mut Uploader,
        ty: GgmlType,
        data: &[u8],
        n_in: usize,
        n_out: usize,
    ) -> Result<Self> {
        let layout = GpuLayout::of(ty)
            .ok_or_else(|| Error::Unsupported(format!("tensor type {ty} has no GPU kernel yet")))?;
        if n_in == 0 || n_in % layout.block_elems != 0 {
            return Err(Error::Unsupported(format!(
                "{ty} weights need a row length that is a multiple of {}, got {n_in}",
                layout.block_elems
            )));
        }
        let n_blocks = n_in / layout.block_elems * n_out;
        if data.len() != n_blocks * layout.src_block_bytes {
            return Err(Error::InvalidModel(format!(
                "{ty} tensor of shape [{n_in}, {n_out}] should be {} bytes, found {}",
                n_blocks * layout.src_block_bytes,
                data.len()
            )));
        }
        let mut packed = vec![0u8; n_blocks * layout.block_bytes()];
        // Repack in parallel, a few thousand blocks per task.
        const BLOCKS_PER_TASK: usize = 4096;
        packed
            .par_chunks_mut(BLOCKS_PER_TASK * layout.block_bytes())
            .zip(data.par_chunks(BLOCKS_PER_TASK * layout.src_block_bytes))
            .for_each(|(dst, src)| repack(ty, src, dst));
        Ok(Self {
            buffer: uploader.buffer(gpu, runner, &packed)?,
            layout,
            n_in,
            n_out,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulParams {
    n_blocks: u32,
    n_out: u32,
    n_tok: u32,
    groups_x: u32,
    x_off: u32,
    x_stride: u32,
    y_off: u32,
    y_stride: u32,
    accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormParams {
    n: u32,
    x_off: u32,
    y_off: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    src_off: u32,
    src_stride: u32,
    dst_off: u32,
    dst_stride: u32,
    n_heads: u32,
    head_dim: u32,
    n_rot: u32,
    pos0: u32,
    adjacent: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BiasParams {
    n: u32,
    dst_off: u32,
    dst_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnScoresParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_past: u32,
    s_stride: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnSoftmaxParams {
    n_head: u32,
    n_past: u32,
    s_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnMixParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_past: u32,
    s_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwigluParams {
    n: u32,
}

/// Where a run of token rows lives inside a buffer of f32 elements.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub buffer: &'a Buffer,
    /// Element index of the first row.
    pub offset: usize,
    /// Elements between the starts of consecutive rows.
    pub stride: usize,
}

impl<'a> Rows<'a> {
    pub fn new(buffer: &'a Buffer, offset: usize, stride: usize) -> Self {
        Self {
            buffer,
            offset,
            stride,
        }
    }

    fn check(&self, n_rows: usize, width: usize, what: &str) {
        let end = if n_rows == 0 {
            0
        } else {
            self.offset + (n_rows - 1) * self.stride + width
        };
        assert!(
            end as u64 * 4 <= self.buffer.size(),
            "{what}: {n_rows} rows of {width} at offset {} stride {} exceed a buffer of {} elements",
            self.offset,
            self.stride,
            self.buffer.size() / 4
        );
    }
}

/// Attention geometry.
#[derive(Debug, Clone, Copy)]
pub struct Heads {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
}

/// All compute pipelines.
pub struct Kernels {
    /// Decode-shaped matmul kernels by layout kernel name.
    matmul: HashMap<&'static str, Kernel>,
    /// Batch-shaped matmul kernels, same keys.
    matmul_batch: HashMap<&'static str, Kernel>,
    rmsnorm: Kernel,
    rope: Kernel,
    attn_scores: Kernel,
    attn_softmax: Kernel,
    attn_mix: Kernel,
    swiglu: Kernel,
    bias: Kernel,
}

impl Kernels {
    /// Output dimensions per workgroup of the attention mixing kernel; `head_dim` must be a
    /// multiple of this.
    pub const ATTN_DIMS_PER_GROUP: usize = 16;
    /// Invocations per workgroup of the decode-shaped matmul kernels.
    pub const MATMUL_LOCAL: u32 = 64;
    /// Invocations per workgroup of the batch-shaped matmul kernels.
    pub const MATMUL_LOCAL_BATCH: u32 = 32;

    pub fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        // Each invocation below `rows * tokens` reduces one output of its workgroup.
        const _: () = assert!(MATMUL_DECODE.0 * MATMUL_DECODE.1 <= Kernels::MATMUL_LOCAL);
        const _: () = assert!(MATMUL_BATCH.0 * MATMUL_BATCH.1 <= Kernels::MATMUL_LOCAL_BATCH);
        let mut matmul = HashMap::new();
        let mut matmul_batch = HashMap::new();
        for (name, batch_name) in [
            ("matmul_f32", "matmul_f32_batch"),
            ("matmul_f16", "matmul_f16_batch"),
            ("matmul_q4_0", "matmul_q4_0_batch"),
            ("matmul_q5_0", "matmul_q5_0_batch"),
            ("matmul_q8_0", "matmul_q8_0_batch"),
            ("matmul_q3k", "matmul_q3k_batch"),
            ("matmul_q4k", "matmul_q4k_batch"),
            ("matmul_q5k", "matmul_q5k_batch"),
            ("matmul_q6k", "matmul_q6k_batch"),
        ] {
            let push = size_of::<MatmulParams>();
            matmul.insert(name, Kernel::new(gpu, name, 3, push, Some(Self::MATMUL_LOCAL))?);
            matmul_batch.insert(name, Kernel::new(gpu, batch_name, 3, push, Some(Self::MATMUL_LOCAL_BATCH))?);
        }
        Ok(Self {
            matmul,
            matmul_batch,
            rmsnorm: Kernel::new(gpu, "rmsnorm", 3, size_of::<RmsNormParams>(), None)?,
            rope: Kernel::new(gpu, "rope", 3, size_of::<RopeParams>(), None)?,
            attn_scores: Kernel::new(gpu, "attn_scores", 3, size_of::<AttnScoresParams>(), None)?,
            attn_softmax: Kernel::new(gpu, "attn_softmax", 1, size_of::<AttnSoftmaxParams>(), None)?,
            attn_mix: Kernel::new(gpu, "attn_mix", 3, size_of::<AttnMixParams>(), None)?,
            swiglu: Kernel::new(gpu, "swiglu", 2, size_of::<SwigluParams>(), None)?,
            bias: Kernel::new(gpu, "bias", 2, size_of::<BiasParams>(), None)?,
        })
    }

    /// `y[t] = W x[t]` (or `y[t] += W x[t]` with `accumulate`) for `n_tok` rows.
    pub fn matmul(&self, rec: &Recorder<'_>, w: &Weight, x: Rows<'_>, y: Rows<'_>, n_tok: usize, accumulate: bool) {
        x.check(n_tok, w.n_in, "matmul input");
        y.check(n_tok, w.n_out, "matmul output");
        assert!(
            x.offset % 4 == 0 && x.stride % 4 == 0,
            "matmul input rows must start at multiples of four elements"
        );
        if n_tok == 0 || w.n_out == 0 {
            return;
        }
        // Batches use the kernels that share weight decoding between tokens; single tokens
        // the ones that share activation loads between rows.
        let batch = n_tok as u32 >= MATMUL_BATCH.1;
        let ((rows, toks), kernel) = if batch {
            (MATMUL_BATCH, &self.matmul_batch[w.layout.kernel])
        } else {
            (MATMUL_DECODE, &self.matmul[w.layout.kernel])
        };
        let row_groups = (w.n_out as u32).div_ceil(rows);
        let groups_x = row_groups.min(MATMUL_GROUPS_X);
        let params = MatmulParams {
            n_blocks: (w.n_in / w.layout.block_elems) as u32,
            n_out: w.n_out as u32,
            n_tok: n_tok as u32,
            groups_x,
            x_off: x.offset as u32,
            x_stride: x.stride as u32,
            y_off: y.offset as u32,
            y_stride: y.stride as u32,
            accumulate: accumulate as u32,
        };
        rec.dispatch(
            kernel,
            &[&w.buffer, x.buffer, y.buffer],
            &params,
            [groups_x, (n_tok as u32).div_ceil(toks), row_groups.div_ceil(groups_x)],
        );
    }

    /// `dst[t] += bias` for `n_tok` rows of width `n`.
    pub fn add_bias(&self, rec: &Recorder<'_>, bias: &Buffer, dst: Rows<'_>, n: usize, n_tok: usize) {
        dst.check(n_tok, n, "bias destination");
        assert!(bias.size() >= n as u64 * 4, "bias too small");
        if n == 0 || n_tok == 0 {
            return;
        }
        let params = BiasParams {
            n: n as u32,
            dst_off: dst.offset as u32,
            dst_stride: dst.stride as u32,
        };
        rec.dispatch(&self.bias, &[bias, dst.buffer], &params, [(n as u32).div_ceil(64), n_tok as u32, 1]);
    }

    /// RMS normalisation of `n_tok` contiguous rows of width `n`, scaled by `weight`.
    pub fn rms_norm(
        &self,
        rec: &Recorder<'_>,
        x: Rows<'_>,
        weight: &Buffer,
        y: Rows<'_>,
        n: usize,
        n_tok: usize,
        eps: f32,
    ) {
        assert!(x.stride == n && y.stride == n, "rms_norm rows must be contiguous");
        assert!(
            n % 4 == 0 && x.offset % 4 == 0 && y.offset % 4 == 0,
            "rms_norm rows must be multiples of four elements wide and 4-aligned"
        );
        x.check(n_tok, n, "rms_norm input");
        y.check(n_tok, n, "rms_norm output");
        assert!(weight.size() >= n as u64 * 4, "rms_norm weight too small");
        let params = RmsNormParams {
            n: n as u32,
            x_off: x.offset as u32,
            y_off: y.offset as u32,
            eps,
        };
        rec.dispatch(&self.rmsnorm, &[x.buffer, weight, y.buffer], &params, [n_tok as u32, 1, 1]);
    }

    /// Copy `n_heads` heads per token from `src` to `dst`, rotating the first `n_rot`
    /// dimensions of each head by the position (`pos0 + token`). `n_rot = 0` is a plain copy.
    /// `table` is `[position][n_rot / 2][cos, sin]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        rec: &Recorder<'_>,
        src: Rows<'_>,
        table: &Buffer,
        dst: Rows<'_>,
        n_heads: usize,
        head_dim: usize,
        n_rot: usize,
        kind: RopeKind,
        pos0: usize,
        n_tok: usize,
    ) {
        let width = n_heads * head_dim;
        src.check(n_tok, width, "rope source");
        dst.check(n_tok, width, "rope destination");
        assert!(n_rot <= head_dim && n_rot % 2 == 0, "invalid rotation width");
        assert!(
            n_rot == 0 || n_tok == 0 || ((pos0 + n_tok) * n_rot) as u64 * 4 <= table.size(),
            "rope table too small for position {}",
            pos0 + n_tok
        );
        let params = RopeParams {
            src_off: src.offset as u32,
            src_stride: src.stride as u32,
            dst_off: dst.offset as u32,
            dst_stride: dst.stride as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            n_rot: n_rot as u32,
            pos0: pos0 as u32,
            adjacent: (kind == RopeKind::Norm) as u32,
        };
        rec.dispatch(
            &self.rope,
            &[src.buffer, table, dst.buffer],
            &params,
            [(width as u32).div_ceil(64), n_tok as u32, 1],
        );
    }

    /// Causal attention for `n_tok` new tokens at positions `n_past..`.
    ///
    /// * `q`: `[n_tok, n_head * head_dim]`
    /// * `k`, `v`: `[positions, n_head_kv * head_dim]`, already holding the new tokens
    /// * `scores`: scratch of at least `n_tok * n_head * s_stride` elements, `s_stride >= n_past + n_tok`
    /// * `out`: `[n_tok, n_head * head_dim]`
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        rec: &Recorder<'_>,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        scores: &Buffer,
        s_stride: usize,
        out: &Buffer,
        heads: Heads,
        n_past: usize,
        n_tok: usize,
    ) {
        let Heads {
            n_head,
            n_head_kv,
            head_dim,
        } = heads;
        let n_pos = n_past + n_tok;
        let elems = |b: &Buffer| b.size() as usize / 4;
        assert!(n_head % n_head_kv == 0, "head grouping");
        assert!(
            head_dim % Self::ATTN_DIMS_PER_GROUP == 0,
            "head_dim must be a multiple of {}",
            Self::ATTN_DIMS_PER_GROUP
        );
        assert!(s_stride >= n_pos, "score stride smaller than the visible positions");
        assert!(elems(q) >= n_tok * n_head * head_dim, "query buffer too small");
        assert!(elems(out) >= n_tok * n_head * head_dim, "attention output buffer too small");
        assert!(elems(k) >= n_pos * n_head_kv * head_dim, "key cache too small");
        assert!(elems(v) >= n_pos * n_head_kv * head_dim, "value cache too small");
        assert!(elems(scores) >= n_tok * n_head * s_stride, "score buffer too small");

        let params = AttnScoresParams {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            n_past: n_past as u32,
            s_stride: s_stride as u32,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        rec.dispatch(
            &self.attn_scores,
            &[q, k, scores],
            &params,
            [(n_pos as u32).div_ceil(64), n_head as u32, n_tok as u32],
        );
        let params = AttnSoftmaxParams {
            n_head: n_head as u32,
            n_past: n_past as u32,
            s_stride: s_stride as u32,
        };
        rec.dispatch(&self.attn_softmax, &[scores], &params, [n_head as u32, n_tok as u32, 1]);
        let params = AttnMixParams {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            n_past: n_past as u32,
            s_stride: s_stride as u32,
        };
        rec.dispatch(
            &self.attn_mix,
            &[scores, v, out],
            &params,
            [(n_head * head_dim / Self::ATTN_DIMS_PER_GROUP) as u32, n_tok as u32, 1],
        );
    }

    /// `act[t, e] = silu(up[t, e]) * up[t, n + e]` for contiguous rows.
    pub fn swiglu(&self, rec: &Recorder<'_>, up: &Buffer, act: &Buffer, n: usize, n_tok: usize) {
        assert!(up.size() as usize / 4 >= n_tok * 2 * n, "swiglu input too small");
        assert!(act.size() as usize / 4 >= n_tok * n, "swiglu output too small");
        let params = SwigluParams { n: n as u32 };
        rec.dispatch(&self.swiglu, &[up, act], &params, [(n as u32).div_ceil(64), n_tok as u32, 1]);
    }
}
