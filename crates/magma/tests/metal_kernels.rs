//! The Metal kernels (see `kernels/mod.rs`).
#![cfg(target_os = "macos")]

mod kernels;

use magma::backend::metal::Gpu;
