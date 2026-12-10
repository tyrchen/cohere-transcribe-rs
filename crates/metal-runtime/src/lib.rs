//! Zero-MLX native Apple Metal 4 AOT compute runtime for `cohere-transcribe-rs` (`clade:DES-405`).
//!
//! This crate is the **sole** `unsafe` FFI boundary (`objc2-metal`) in the entire workspace; all
//! upper crates (`cohere-transcribe-core`, `cohere-transcribe`, `cohere-transcribe-server`,
//! `cohere-transcribe-cli`) enforce `#![forbid(unsafe_code)]`.
#![allow(unsafe_code)]

pub mod context;
pub mod loader;
pub mod ops;

use thiserror::Error;

/// Portable AOT-compiled Apple Metal 3.1/3.2 shader library (`cohere_transcribe_metal3.metallib`),
/// compatible with M1–M5 Macs on macOS 14.4+.
pub const EMBEDDED_METALLIB_METAL3: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/cohere_transcribe_metal3.metallib"
));

/// Optional AOT-compiled Apple Metal 4 NAX shader library (`cohere_transcribe_metal4.metallib`),
/// embedded when built with a Metal 4 SDK.
#[cfg(has_metal4_metallib)]
pub const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/cohere_transcribe_metal4.metallib"
)));

/// Optional AOT-compiled Apple Metal 4 NAX shader library (unavailable when built without Metal 4
/// SDK).
#[cfg(not(has_metal4_metallib))]
pub const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = None;

/// Default embedded shader library (Metal 4 when present, otherwise portable Metal 3).
pub const EMBEDDED_METALLIB: &[u8] = match EMBEDDED_METALLIB_METAL4 {
    Some(bytes) => bytes,
    None => EMBEDDED_METALLIB_METAL3,
};

/// Errors produced by the Metal 4 runtime and safetensors loader.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Metal GPU device was available on this host.
    #[error("no Apple Metal GPU device found")]
    NoDevice,
    /// Failed to create a Metal object (queue, library, residency set, buffer).
    #[error("Metal initialization failed: {0}")]
    Init(String),
    /// Requested compute pipeline/kernel was not found in the embedded `.metallib`.
    #[error("missing Metal kernel '{0}'")]
    MissingKernel(String),
    /// Safetensors header or tensor lookup error.
    #[error("safetensors error: {0}")]
    Safetensors(String),
    /// Buffer bounds or shape mismatch.
    #[error("invalid buffer/tensor shape: {0}")]
    Shape(String),
    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub use context::{CommandBatch, MetalBuffer, MetalContext, MetalResidencySet, ScratchArena};
pub use loader::{SafetensorsReader, WeightMatrix};
pub use ops::MetalOps;
