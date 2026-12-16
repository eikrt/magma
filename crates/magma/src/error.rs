//! Crate-wide error type.

use crate::gguf::GgufError;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Gguf(#[from] GgufError),
    /// The file is valid GGUF but describes something this runtime cannot run.
    #[error("unsupported model: {0}")]
    Unsupported(String),
    /// The model's metadata or tensors contradict each other.
    #[error("invalid model: {0}")]
    InvalidModel(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("{0}")]
    InvalidInput(String),
    /// A graphics API call failed or the device lacks something required.
    #[error("gpu: {0}")]
    Gpu(String),
    /// A worker on another machine failed or cannot be reached (see [`crate::rpc`]).
    #[error("remote worker: {0}")]
    Remote(String),
}

pub type Result<T> = std::result::Result<T, Error>;
