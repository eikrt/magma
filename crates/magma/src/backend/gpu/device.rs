//! What a graphics API has to provide to run the shared backend.
//!
//! An implementation consists of buffers, kernels and a way to record and run commands. The
//! kernels themselves are written in the API's own language, but each of them has the same
//! name, buffers, parameters and division into workgroups everywhere (see [`super::ops`]).

use std::sync::Arc;
use std::time::Duration;

use bytemuck::Pod;

use crate::error::Result;

/// Options for [`Device::new`].
#[derive(Debug, Clone, Default)]
pub struct GpuOptions {
    /// Index into the list of devices; `None` picks the best one.
    pub device_index: Option<usize>,
    /// Have the API check how it is used (fails if it cannot).
    pub validation: bool,
}

impl GpuOptions {
    /// Options from the environment: `MAGMA_DEVICE=<index>`, `MAGMA_VALIDATION=1`.
    pub fn from_env() -> Self {
        Self {
            device_index: std::env::var("MAGMA_DEVICE").ok().and_then(|v| v.parse().ok()),
            validation: std::env::var("MAGMA_VALIDATION").is_ok_and(|v| v != "0" && !v.is_empty()),
        }
    }
}

/// Where a buffer's memory lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// The GPU's memory; the CPU can only access it if the two share their memory.
    Device,
    /// Memory that the CPU can access.
    Host,
}

/// One of the shapes that every matmul kernel is built in.
#[derive(Debug, Clone, Copy)]
pub struct MatmulShape {
    /// Follows the name of the weight layout's kernel.
    pub suffix: &'static str,
    /// Used for at least this many tokens (and fewer than the next shape asks for).
    pub min_tokens: usize,
    /// A workgroup handles `sets` sets of `rows` rows for `tokens` tokens.
    pub rows: u32,
    pub tokens: u32,
    pub sets: u32,
    /// Invocations per workgroup.
    pub local: u32,
}

/// A GPU opened through some API. Shared by everything that owns objects on it.
pub trait Device: Sized + Send + Sync + 'static {
    /// Name of the backend.
    const NAME: &'static str;
    /// Name of the backend when other machines evaluate some of the layers.
    const PIPELINE_NAME: &'static str;
    /// The API's name in messages.
    const TITLE: &'static str;
    /// Shapes of the matmul kernels by increasing `min_tokens`, the first of which is 1.
    const MATMUL: &'static [MatmulShape];
    /// The kernels find the code book of weights that have a large one (see
    /// [`grid`](crate::quant::gpu::grid)) after them in their buffer, instead of knowing it.
    const GRID_AFTER_WEIGHTS: bool = false;
    /// The shape of the kernels for stacks of experts that multiply all tokens with the same
    /// expert at once, if there are any.
    const SHARED_EXPERTS: Option<MatmulShape> = None;
    /// A step costs about the same for any number of tokens up to the next multiple of this.
    const TOKEN_GROUP: usize;

    /// Tokens that a workgroup of the attention kernels for scores and mixing handles.
    const ATTN_TOKENS: usize;

    type Buffer: GpuBuffer;
    type Kernel: Send;
    type Recorder<'a>: Commands<Self>;
    type Runner: CommandRunner<Self>;

    fn new(options: &GpuOptions) -> Result<Self>;

    fn name(&self) -> &str;

    /// The memory that the GPU can use at full speed, in bytes.
    fn device_local_bytes(&self) -> u64;

    /// The most memory that buffers may take together, if the device has a firm limit.
    fn memory_limit(&self) -> Option<u64> {
        None
    }

    /// Whether a buffer of this size that could be done without leaves enough memory for
    /// everything else.
    fn can_spare(&self, _size: u64) -> bool {
        true
    }

    /// Number of validation warnings and errors reported so far (0 without validation).
    fn validation_issues(&self) -> usize;

    /// Create a storage buffer of `size` bytes (rounded up to a multiple of four, minimum 4)
    /// that can also be the source and destination of copies.
    fn buffer(self: &Arc<Self>, size: u64, placement: Placement) -> Result<Self::Buffer>;

    /// The kernel `name`, which has `n_bindings` storage buffers and `push_size` bytes of
    /// parameters. `local` is its number of invocations per workgroup, if that is up to the
    /// caller.
    fn kernel(self: &Arc<Self>, name: &str, n_bindings: usize, push_size: usize, local: Option<u32>) -> Result<Self::Kernel>;

    fn runner(self: &Arc<Self>) -> Result<Self::Runner>;
}

pub trait GpuBuffer: Send + Sync {
    /// In bytes.
    fn size(&self) -> u64;

    /// Whether [`GpuBuffer::write`] and [`GpuBuffer::read`] work on this buffer. They do on
    /// any [`Placement::Host`] buffer.
    fn host_visible(&self) -> bool;

    /// Copy `data` into the buffer at byte `offset`. Panics if it is not host-visible or on
    /// overflow.
    fn write(&mut self, offset: usize, data: &[u8]);

    /// Copy bytes out of the buffer at byte `offset`. Panics if it is not host-visible or on
    /// overflow.
    fn read(&self, offset: usize, out: &mut [u8]);

    fn write_f32(&mut self, offset_elems: usize, data: &[f32]) {
        self.write(offset_elems * 4, bytemuck::cast_slice(data));
    }

    fn read_f32(&self, offset_elems: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        self.read(offset_elems * 4, bytemuck::cast_slice_mut(&mut out));
        out
    }
}

/// Records commands. Each one sees the results of those before it.
pub trait Commands<G: Device> {
    /// Record the commands of `record` so that the GPU may run them at the same time. None
    /// of them may read or overwrite what another one writes. Later commands see the results
    /// of all of them.
    fn together(&self, record: impl FnOnce());

    /// Run `groups` workgroups of `kernel` on `buffers`, which go to its bindings in turn.
    fn dispatch<P: Pod>(&self, kernel: &G::Kernel, buffers: &[&G::Buffer], params: &P, groups: [u32; 3]);

    /// Copy `size` bytes between buffers. Offsets and size are multiples of four.
    fn copy(&self, src: &G::Buffer, src_offset: u64, dst: &G::Buffer, dst_offset: u64, size: u64);

    /// Set `size` bytes of a buffer to zero. `offset` and `size` are multiples of four.
    fn zero(&self, dst: &G::Buffer, offset: u64, size: u64);
}

/// Runs recorded commands to completion.
pub trait CommandRunner<G: Device>: Send {
    /// Record commands with `record`, submit them and wait until the GPU has finished.
    fn run(&mut self, record: impl FnOnce(&G::Recorder<'_>)) -> Result<()>;

    /// Start measuring GPU time per kernel. Fails if the device cannot.
    fn enable_profiling(&mut self) -> Result<()>;

    /// `(kernel, dispatches, total milliseconds)` measured so far, slowest first.
    fn profile(&self) -> Vec<(String, u64, f64)>;

    /// Host time spent recording commands, and submitting and waiting for them, since the
    /// last [`CommandRunner::reset_host_time`].
    fn host_time(&self) -> [Duration; 2];

    fn reset_host_time(&mut self);
}

/// Totals behind [`CommandRunner::profile`]: kernel -> (dispatches, nanoseconds).
#[derive(Default)]
pub(crate) struct KernelTimes(std::collections::HashMap<Arc<str>, (u64, f64)>);

impl KernelTimes {
    pub fn add(&mut self, kernel: &Arc<str>, ns: f64) {
        let entry = self.0.entry(kernel.clone()).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += ns;
    }

    pub fn rows(&self) -> Vec<(String, u64, f64)> {
        let mut rows: Vec<_> = self.0.iter().map(|(name, &(n, ns))| (name.to_string(), n, ns / 1e6)).collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        rows
    }
}
