//! The generic kernels, for every format on every platform: the scalar dot
//! products of `quant` row by row (or four or sixteen rows at a time for the
//! grouped layouts).
#![allow(non_camel_case_types)] // markers named after the formats (Q4_0, ...)

use std::ffi::c_void;

use crate::dispatch::KernelSet;
use crate::quant::*;
use crate::{
    BLOCK_SIZE, BlockNVFP4, BlockQ4_0, BlockQ4_0x4, BlockQ4_1, BlockQ4_K, BlockQ4_Kx4, BlockQ5_0, BlockQ5_0x4,
    BlockQ5_K, BlockQ6_K, BlockQ6_Kx4, BlockQ8_0, BlockQ8_K, BlockTQ2_0, BlockTQ2_0x4, BlockTQ2_0x16, NVFP4_BLOCK_SIZE,
    SUPER_BLOCK_SIZE, WeightFormat,
};

/// A row-at-a-time format: its scalar dot product.
trait RowDot {
    type W;
    type X;
    const ELEMENTS: usize;
    /// Elements per activation block (two Q8_0 blocks per NVFP4 block).
    const X_ELEMENTS: usize = Self::ELEMENTS;
    unsafe fn dot(w: *const Self::W, x: *const Self::X, blocks: usize) -> f32;
}

/// A grouped format: the scalar dot product of a group's ROWS rows at once.
trait GroupDot {
    type W;
    type X;
    const ELEMENTS: usize;
    const ROWS: usize;
    unsafe fn dot(w: *const Self::W, x: *const Self::X, blocks: usize, out: *mut f32);
}

macro_rules! row_dot {
    ($name:ident, $w:ty, $x:ty, $elements:expr, $dot:ident) => {
        struct $name;
        impl RowDot for $name {
            type W = $w;
            type X = $x;
            const ELEMENTS: usize = $elements;
            #[inline(always)]
            unsafe fn dot(w: *const $w, x: *const $x, blocks: usize) -> f32 {
                // SAFETY: the caller's shapes.
                unsafe { $dot(w, x, blocks) }
            }
        }
    };
}

macro_rules! group_dot {
    ($name:ident, $w:ty, $x:ty, $elements:expr, $rows:expr, $dot:ident) => {
        struct $name;
        impl GroupDot for $name {
            type W = $w;
            type X = $x;
            const ELEMENTS: usize = $elements;
            const ROWS: usize = $rows;
            #[inline(always)]
            unsafe fn dot(w: *const $w, x: *const $x, blocks: usize, out: *mut f32) {
                // SAFETY: the caller's shapes.
                unsafe { $dot(w, x, blocks, out) }
            }
        }
    };
}

row_dot!(Q4_0, BlockQ4_0, BlockQ8_0, BLOCK_SIZE, dot_q4_0_q8_0);
row_dot!(Q4_1, BlockQ4_1, BlockQ8_0, BLOCK_SIZE, dot_q4_1_q8_0);
row_dot!(Q5_0, BlockQ5_0, BlockQ8_0, BLOCK_SIZE, dot_q5_0_q8_0);
row_dot!(Q8_0, BlockQ8_0, BlockQ8_0, BLOCK_SIZE, dot_q8_0_q8_0);
row_dot!(Q4K, BlockQ4_K, BlockQ8_K, SUPER_BLOCK_SIZE, dot_q4_k_q8_k);
row_dot!(Q5K, BlockQ5_K, BlockQ8_K, SUPER_BLOCK_SIZE, dot_q5_k_q8_k);
row_dot!(Q6K, BlockQ6_K, BlockQ8_K, SUPER_BLOCK_SIZE, dot_q6_k_q8_k);
row_dot!(TQ2_0, BlockTQ2_0, BlockQ8_K, SUPER_BLOCK_SIZE, dot_tq2_0_q8_k);
struct NVFP4;
impl RowDot for NVFP4 {
    type W = BlockNVFP4;
    type X = BlockQ8_0;
    const ELEMENTS: usize = NVFP4_BLOCK_SIZE;
    const X_ELEMENTS: usize = BLOCK_SIZE;
    #[inline(always)]
    unsafe fn dot(w: *const BlockNVFP4, x: *const BlockQ8_0, blocks: usize) -> f32 {
        // SAFETY: the caller's shapes.
        unsafe { dot_nvfp4_q8_0(w, x, blocks) }
    }
}
group_dot!(Q4_0x4, BlockQ4_0x4, BlockQ8_0, BLOCK_SIZE, 4, dot_q4_0x4_q8_0);
group_dot!(Q5_0x4, BlockQ5_0x4, BlockQ8_0, BLOCK_SIZE, 4, dot_q5_0x4_q8_0);
group_dot!(TQ2_0x4, BlockTQ2_0x4, BlockQ8_K, SUPER_BLOCK_SIZE, 4, dot_tq2_0x4_q8_k);
group_dot!(
    TQ2_0x16,
    BlockTQ2_0x16,
    BlockQ8_K,
    SUPER_BLOCK_SIZE,
    16,
    dot_tq2_0x16_q8_k
);
group_dot!(Q4Kx4, BlockQ4_Kx4, BlockQ8_K, SUPER_BLOCK_SIZE, 4, dot_q4_kx4_q8_k);
group_dot!(Q6Kx4, BlockQ6_Kx4, BlockQ8_K, SUPER_BLOCK_SIZE, 4, dot_q6_kx4_q8_k);

unsafe extern "C" fn matvec_rows<D: RowDot>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let (w, x) = (w.cast::<D::W>(), x.cast::<D::X>());
    let blocks = cols / D::ELEMENTS;
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = D::dot(w.add(r * blocks), x, blocks) };
    }
}

unsafe extern "C" fn matmul_rows<D: RowDot>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let (w, x) = (w.cast::<D::W>(), x.cast::<D::X>());
    let blocks = cols / D::ELEMENTS;
    let x_stride = cols / D::X_ELEMENTS;
    for r in 0..rows {
        for t in 0..n {
            // SAFETY: the caller's shapes.
            unsafe { *out.add(t * out_stride + r) = D::dot(w.add(r * blocks), x.add(t * x_stride), blocks) };
        }
    }
}

unsafe extern "C" fn matvec_groups<D: GroupDot>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let (w, x) = (w.cast::<D::W>(), x.cast::<D::X>());
    let blocks = cols / D::ELEMENTS;
    for g in 0..rows / D::ROWS {
        // SAFETY: the caller's shapes.
        unsafe { D::dot(w.add(g * blocks), x, blocks, out.add(D::ROWS * g)) };
    }
}

unsafe extern "C" fn matmul_groups<D: GroupDot>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let (w, x) = (w.cast::<D::W>(), x.cast::<D::X>());
    let blocks = cols / D::ELEMENTS;
    for g in 0..rows / D::ROWS {
        for t in 0..n {
            // SAFETY: the caller's shapes.
            unsafe {
                D::dot(
                    w.add(g * blocks),
                    x.add(t * blocks),
                    blocks,
                    out.add(t * out_stride + D::ROWS * g),
                )
            };
        }
    }
}

fn rows<D: RowDot>() -> KernelSet {
    KernelSet::new(matvec_rows::<D>, matmul_rows::<D>)
}

fn groups<D: GroupDot>() -> KernelSet {
    KernelSet::new(matvec_groups::<D>, matmul_groups::<D>)
}

/// The generic kernels for `format`; None for F32.
pub fn kernels(format: WeightFormat) -> Option<KernelSet> {
    Some(match format {
        WeightFormat::Q4_0x4 => groups::<Q4_0x4>(),
        WeightFormat::Q5_0x4 => groups::<Q5_0x4>(),
        WeightFormat::TQ2_0x4 => groups::<TQ2_0x4>(),
        WeightFormat::TQ2_0x16 => groups::<TQ2_0x16>(),
        WeightFormat::Q4_Kx4 => groups::<Q4Kx4>(),
        WeightFormat::Q6_Kx4 => groups::<Q6Kx4>(),
        WeightFormat::Q4_0 => rows::<Q4_0>(),
        WeightFormat::Q4_1 => rows::<Q4_1>(),
        WeightFormat::Q5_0 => rows::<Q5_0>(),
        WeightFormat::Q8_0 => rows::<Q8_0>(),
        WeightFormat::Q4_K => rows::<Q4K>(),
        WeightFormat::Q5_K => rows::<Q5K>(),
        WeightFormat::Q6_K => rows::<Q6K>(),
        WeightFormat::TQ2_0 => rows::<TQ2_0>(),
        WeightFormat::NVFP4 => rows::<NVFP4>(),
        WeightFormat::F32 => return None,
    })
}
