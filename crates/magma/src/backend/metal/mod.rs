//! Metal compute on Apple silicon. The kernels are in `shaders/metal` and are compiled when
//! the backend starts, so that building needs no shader compiler.

mod buffer;
mod device;
mod kernel;

pub use buffer::Buffer;
pub use device::Gpu;
pub use kernel::{Recorder, Runner};

/// The shared backend on Metal.
pub type MetalBackend = super::gpu::GpuBackend<Gpu>;
