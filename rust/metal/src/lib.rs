//! brisk-llm's Metal backend: the forward pass on an Apple GPU (`Session`, an
//! `Engine` like the CPU session), and a standalone matmul for the tests and
//! benchmarks (`matmul`, `matmul_seconds`, ...). The shaders are
//! `src/metal/kernels.metal`, embedded here and compiled by Metal when a
//! session starts; this crate is the host side: it builds the pipelines, wraps
//! the mapped weights in buffers without copying, allocates the K/V cache and
//! the scratch, and encodes each batch's dispatches.
//!
//! Metal exists on macOS only; elsewhere this crate is empty.
#![cfg(target_os = "macos")]
#![allow(clippy::too_many_arguments)] // the encoders pass shapes around as the kernels take them
#![allow(clippy::needless_range_loop)] // loops index several parallel arrays in step, as the C++ did

mod audio;
mod params;
mod q4g;
mod session;
mod standalone;
mod vision;

pub use audio::AudioEncoder;
pub use session::Session;
pub use standalone::{
    attention_round, gemv_cold_seconds, gemv_q4g_cold_seconds, gemv_tq2_0_seconds, grouped_seconds, matmul,
    matmul_q4_0_seconds, matmul_q4g, matmul_seconds, mm8,
};

/// For tests and benchmarks: a Q4_K matrix (`rows` x `cols`, GGUF blocks) repacked
/// as Q4G, the layout the GPU takes for one whose every super-block has one scale
/// and one minimum; None for any other.
pub fn q4g_repack(q4k: &[u8], rows: usize, cols: usize) -> Option<Vec<u8>> {
    let mut out = vec![0u8; q4g::row_bytes(cols) * rows];
    (cols % 256 == 0 && q4g::repack(q4k, rows, cols, &mut out)).then_some(out)
}
pub use vision::VisionEncoder;

use std::ffi::c_void;
use std::ptr::NonNull;

use brisk_engine::Error;
use brisk_kernels::WeightFormat;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues,
    MTLLibrary,
};

/// The shader source, compiled by Metal at run time.
const SHADER_SOURCE: &str = include_str!("../../../src/metal/kernels.metal");
/// Inkling 2's kernels, appended to SHADER_SOURCE for its sessions only.
const INKLING_SOURCE: &str = include_str!("../../../src/metal/inkling.metal");

type Device = ProtocolObject<dyn MTLDevice>;
type Library = ProtocolObject<dyn MTLLibrary>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

/// The error for `what`, prefixed as every message of the backend is.
fn fail(what: impl AsRef<str>) -> Error {
    Error(format!("metal: {}", what.as_ref()))
}

/// An NSError's localised description.
fn describe(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

/// Whether a Metal device exists.
pub fn available() -> bool {
    MTLCreateSystemDefaultDevice().is_some()
}

/// Tokens per tile of the grouped expert multiply (the kernel's thread layout
/// takes 32: four threads per token row of 128).
const EXPERT_TILE: u32 = 32;

/// matmul_k splits a row pair's columns over a threadgroup's four simdgroups when the
/// dispatch has fewer items than this (a few rows: Qwen4's mixer projections, router,
/// alpha/beta; otherwise a handful of simdgroups would stream whole rows alone).
const SPLIT_BELOW: usize = 512;

/// Threadgroups (128 threads) for `items` matmul_k items, split or not.
fn kquant_groups(items: usize) -> usize {
    if items < SPLIT_BELOW { items } else { items.div_ceil(4) }
}

/// matmul_k's tokens per item: a small batch (a speculative round's verification) in one,
/// so each weight row is read once for all of its tokens.
fn kquant_token_block(n: usize) -> u32 {
    if (2..=8).contains(&n) { n as u32 } else { 1 }
}

/// The format id the K-quant kernels take at run time (0 for the formats with their own kernels).
fn kquant_format_id(f: WeightFormat) -> u32 {
    match f {
        WeightFormat::Q4_K => 2,
        WeightFormat::Q5_K => 7,
        WeightFormat::Q6_K => 3,
        WeightFormat::Q4_1 => 4,
        WeightFormat::Q5_0 => 5,
        WeightFormat::Q8_0 => 6,
        WeightFormat::NVFP4 => 8,
        WeightFormat::F32 => 9,
        _ => 0,
    }
}

/// matmul_k, or with `one` its form for one token and matrices of that format
/// only (2: Q4_K, function constant 8; 10: Q4G, function constant 9; built
/// through the specialisation API either way).
fn kquant_gemv_pipeline(device: &Device, library: &Library, one: u32) -> Result<Retained<Pipeline>, Error> {
    let constants = MTLFunctionConstantValues::new();
    match one {
        2 => set_constant(&constants, &true, MTLDataType::Bool, 8),
        10 => set_constant(&constants, &true, MTLDataType::Bool, 9),
        _ => {}
    }
    let function = library
        .newFunctionWithName_constantValues_error(&NSString::from_str("matmul_k"), &constants)
        .map_err(|e| fail(format!("specialisation of matmul_k: {}", describe(&e))))?;
    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| fail(format!("pipeline for matmul_k: {}", describe(&e))))
}

/// Sets function constant `index` to `value` (of Metal type `ty`).
fn set_constant<T>(constants: &MTLFunctionConstantValues, value: &T, ty: MTLDataType, index: usize) {
    // SAFETY: `value` points to a live value of the type `ty` names; Metal copies it.
    unsafe { constants.setConstantValue_type_atIndex(NonNull::from(value).cast::<c_void>(), ty, index) };
}

/// The 64x64 tile kernel specialised for a weight format (0 = Q4_0, 1 = TQ2_0,
/// else a K-quant format id), or for a stack of expert matrices (`grouped`).
fn tile_pipeline(device: &Device, library: &Library, format: u32, grouped: bool) -> Result<Retained<Pipeline>, Error> {
    let constants = MTLFunctionConstantValues::new();
    set_constant(&constants, &format, MTLDataType::UInt, 0);
    // The grouped tile's token count is set for the plain tile too, unused, because Metal's
    // validation layer requires every constant the function declares (MTL_SHADER_VALIDATION).
    set_constant(&constants, &grouped, MTLDataType::Bool, 6);
    set_constant(&constants, &EXPERT_TILE, MTLDataType::UInt, 7);
    let what = if grouped { "grouped tile" } else { "tile" };
    let function = library
        .newFunctionWithName_constantValues_error(&NSString::from_str("matmul_q4_0_mm"), &constants)
        .map_err(|e| fail(format!("{what} specialisation: {}", describe(&e))))?;
    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| fail(format!("{what} pipeline: {}", describe(&e))))
}

/// A kernel specialised by one uint function constant.
fn specialised_pipeline(
    device: &Device,
    library: &Library,
    name: &str,
    index: usize,
    value: u32,
) -> Result<Retained<Pipeline>, Error> {
    let constants = MTLFunctionConstantValues::new();
    set_constant(&constants, &value, MTLDataType::UInt, index);
    let function = library
        .newFunctionWithName_constantValues_error(&NSString::from_str(name), &constants)
        .map_err(|e| fail(format!("specialisation of {name}: {}", describe(&e))))?;
    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| fail(format!("pipeline for {name}: {}", describe(&e))))
}
