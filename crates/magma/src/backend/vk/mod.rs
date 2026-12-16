//! Vulkan compute, through `ash`. The kernels are the GLSL in `shaders/*.comp`, which
//! `build.rs` compiles.

mod buffer;
mod device;
mod kernel;

pub use buffer::Buffer;
pub use device::Gpu;
pub use kernel::{Recorder, Runner};

/// The shared backend on Vulkan.
pub type VkBackend = super::gpu::GpuBackend<Gpu>;
