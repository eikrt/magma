//! magma: a GGUF runtime on Vulkan and Metal.

pub mod backend;
pub mod batch;
pub mod config;
pub mod draft;
pub mod error;
pub mod gguf;
pub mod grammar;
pub mod model;
pub mod plan;
pub mod quant;
pub mod reasoning;
pub mod rpc;
pub mod sampler;
pub mod session;
pub mod template;
pub mod tokenizer;
pub mod tools;

pub use error::{Error, Result};
pub use model::Model;
pub use session::Session;
