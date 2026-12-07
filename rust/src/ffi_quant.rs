//! The C ABI of the quantised formats (`brisk_kernels`; declared in
//! src/rust_ffi_quant.h). `src/quant.h` wraps these as the C++ API. Block
//! pointers are the C++ structs, which have the same layout (asserted on both
//! sides); formats cross as their `WeightFormat` numbers. None of these can
//! fail or panic: the shapes are the caller's to get right, as in the C++.

use brisk_kernels::half;
use brisk_kernels::quant;
use brisk_kernels::{
    BlockQ4_0, BlockQ4_0x4, BlockQ4_1, BlockQ4_K, BlockQ4_Kx4, BlockQ5_0, BlockQ5_0x4, BlockQ5_K, BlockQ6_K,
    BlockQ6_Kx4, BlockQ8_0, BlockQ8_K, BlockTQ2_0, BlockTQ2_0x4, BlockTQ2_0x16, WeightFormat,
};

/// Weights per block (1 for F32 and for an unknown number).
#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_block_elements(format: u32) -> usize {
    WeightFormat::from_u32(format).map_or(1, WeightFormat::block_elements)
}

/// Bytes per block, per row for the grouped layouts (0 for an unknown number).
#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_block_bytes(format: u32) -> usize {
    WeightFormat::from_u32(format).map_or(0, WeightFormat::block_bytes)
}

#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_takes_q8_k(format: u32) -> bool {
    WeightFormat::from_u32(format).is_some_and(WeightFormat::takes_q8_k)
}

#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_activation_bits(format: u32) -> i32 {
    WeightFormat::from_u32(format).map_or(8, WeightFormat::activation_bits)
}

#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_half_to_float(h: u16) -> f32 {
    half::half_to_float(h)
}

#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_float_to_half(f: f32) -> u16 {
    half::float_to_half(f)
}

/// # Safety
/// `count` halves at `src` (any alignment) and `count` floats at `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_widen_f16(src: *const u8, out: *mut f32, count: usize) {
    unsafe { half::widen_f16(src, out, count) }
}

/// # Safety
/// `count` bfloat16 values at `src` (any alignment) and `count` floats at `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_widen_bf16(src: *const u8, out: *mut f32, count: usize) {
    unsafe { half::widen_bf16(src, out, count) }
}

/// # Safety
/// `count` (a multiple of 32) floats at `x`; `count / 32` blocks at `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_quantize_q8_0(x: *const f32, out: *mut BlockQ8_0, count: usize) {
    unsafe { quant::quantize_q8_0(x, out, count) }
}

/// # Safety
/// `count` (a multiple of 256) floats at `x`; `count / 256` blocks at `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_quantize_q8_k(x: *const f32, out: *mut BlockQ8_K, count: usize, bits: i32) {
    unsafe { quant::quantize_q8_k(x, out, count, bits) }
}

macro_rules! dequantize {
    ($($name:ident => $f:ident($block:ty);)*) => {$(
        /// # Safety
        /// `count` (a multiple of the block size) weights' blocks at `blocks`; `count` floats at `out`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(blocks: *const $block, out: *mut f32, count: usize) {
            unsafe { quant::$f(blocks, out, count) }
        }
    )*};
}

dequantize! {
    brisk_rs_dequantize_q4_0 => dequantize_q4_0(BlockQ4_0);
    brisk_rs_dequantize_iq4_nl => dequantize_iq4_nl(BlockQ4_0);
    brisk_rs_dequantize_q4_1 => dequantize_q4_1(BlockQ4_1);
    brisk_rs_dequantize_q5_0 => dequantize_q5_0(BlockQ5_0);
    brisk_rs_dequantize_q8_0 => dequantize_q8_0(BlockQ8_0);
    brisk_rs_dequantize_q4_k => dequantize_q4_k(BlockQ4_K);
    brisk_rs_dequantize_q5_k => dequantize_q5_k(BlockQ5_K);
    brisk_rs_dequantize_q6_k => dequantize_q6_k(BlockQ6_K);
    brisk_rs_dequantize_tq2_0 => dequantize_tq2_0(BlockTQ2_0);
}

macro_rules! repack {
    ($($name:ident => $f:ident($from:ty, $to:ty);)*) => {$(
        /// # Safety
        /// `rows` (a multiple of the group's rows) x `blocks` blocks at `input`; the grouped blocks at `out`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(input: *const $from, rows: usize, blocks: usize, out: *mut $to) {
            unsafe { quant::$f(input, rows, blocks, out) }
        }
    )*};
}

repack! {
    brisk_rs_repack_q4_0x4 => repack_q4_0x4(BlockQ4_0, BlockQ4_0x4);
    brisk_rs_repack_q5_0x4 => repack_q5_0x4(BlockQ5_0, BlockQ5_0x4);
    brisk_rs_repack_tq2_0x4 => repack_tq2_0x4(BlockTQ2_0, BlockTQ2_0x4);
    brisk_rs_repack_tq2_0x16 => repack_tq2_0x16(BlockTQ2_0, BlockTQ2_0x16);
    brisk_rs_repack_tq2_0x16_scalar => repack_tq2_0x16_scalar(BlockTQ2_0, BlockTQ2_0x16);
    brisk_rs_repack_q4_kx4 => repack_q4_kx4(BlockQ4_K, BlockQ4_Kx4);
    brisk_rs_repack_q6_kx4 => repack_q6_kx4(BlockQ6_K, BlockQ6_Kx4);
}

macro_rules! dequantize_row {
    ($($name:ident => $f:ident($group:ty);)*) => {$(
        /// # Safety
        /// The group's `count / block size` blocks at `group`, `row_in_group` within the group, `count` floats at `out`.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(group: *const $group, row_in_group: usize, out: *mut f32, count: usize) {
            unsafe { quant::$f(group, row_in_group, out, count) }
        }
    )*};
}

dequantize_row! {
    brisk_rs_dequantize_q4_0x4_row => dequantize_q4_0x4_row(BlockQ4_0x4);
    brisk_rs_dequantize_q5_0x4_row => dequantize_q5_0x4_row(BlockQ5_0x4);
    brisk_rs_dequantize_tq2_0x4_row => dequantize_tq2_0x4_row(BlockTQ2_0x4);
    brisk_rs_dequantize_tq2_0x16_row => dequantize_tq2_0x16_row(BlockTQ2_0x16);
    brisk_rs_dequantize_q4_kx4_row => dequantize_q4_kx4_row(BlockQ4_Kx4);
    brisk_rs_dequantize_q6_kx4_row => dequantize_q6_kx4_row(BlockQ6_Kx4);
}
