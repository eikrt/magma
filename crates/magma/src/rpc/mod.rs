//! Running a model on the GPUs of several machines.
//!
//! The layers of the model are divided between workers (`magma rpc-server`), which take the
//! first ones, and the machine that generates, which takes the last ones and the output
//! head ([`PipelineBackend`]). Every step sends the token ids to the first worker and gets
//! back the residual after its layers, which goes to the next worker or into the local
//! layers: one exchange per worker and step, of a few kilobytes per token. The logits, which
//! are much larger, never cross the network.
//!
//! The protocol ([`proto`]) is plain binary frames over one TCP connection per worker. There
//! is no authentication or encryption: it is meant for a network whose machines are trusted.

mod client;
pub mod proto;
mod server;
mod weights;

pub use client::{PipelineBackend, RpcOptions, RpcTimes};
pub use server::{Loader, Worker};

/// The port a worker listens on unless told otherwise.
pub const DEFAULT_PORT: u16 = 50052;
