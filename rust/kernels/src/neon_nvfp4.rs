//! NVFP4 kernels (64-weight blocks of four 16-weight sub-blocks, each with an
//! unsigned E4M3 scale; see `BlockNVFP4`) against Q8_0 activations, two
//! activation blocks per weight block: baseline NEON and dotprod (the i8mm
//! set takes the dotprod kernels: a 2x2 smmla tile measured half their speed
//! on Inkling's prompt, its per-sub-block scales costing more than the
//! multiplies saved).
//!
//! The 4-bit codes become signed bytes by a table lookup (`tbl`) of the E2M1
//! values doubled, which are the integers {0, 1, 2, 3, 4, 6, 8, 12} and their
//! negations, so the products are 8-bit integer dot products like Q8_0's.
//! Each sub-block's integer sum is scaled by its weight scale (half the
//! UE4M3 value, as the values are doubled) times its activation block's
//! scale, and accumulated in its own float lane; the four lanes are summed
//! pairwise at the end. That is ggml's NEON kernel's arithmetic, and the
//! generic kernel's (`quant::dot_nvfp4_q8_0`).

use std::arch::aarch64::*;
use std::ffi::c_void;

use crate::arch::cvt_f32_f16;
use crate::neon::Mull16;
use crate::neon_common::Dot16;
use crate::neon_dotprod::Sdot;
use crate::quant::{E2M1_DOUBLED, UE4M3_HALF_BITS};
use crate::{BLOCK_SIZE, BlockNVFP4, BlockQ8_0, NVFP4_BLOCK_SIZE};

/// A block's 64 weights as four vectors of 16 signed values, sub-block by
/// sub-block in element order.
#[inline(always)]
unsafe fn unpack(block: *const BlockNVFP4, table: int8x16_t) -> [int8x16_t; 4] {
    // SAFETY: one block.
    unsafe {
        let mask = vdupq_n_u8(0x0F);
        let mut out = [vdupq_n_s8(0); 4];
        for h in 0..2 {
            // sub-blocks 2h and 2h + 1: bytes 0-7 and 8-15
            let packed = vld1q_u8((*block).qs.as_ptr().add(16 * h));
            let low = vreinterpretq_s64_s8(vqtbl1q_s8(table, vandq_u8(packed, mask)));
            let high = vreinterpretq_s64_s8(vqtbl1q_s8(table, vshrq_n_u8::<4>(packed)));
            out[2 * h] = vreinterpretq_s8_s64(vzip1q_s64(low, high));
            out[2 * h + 1] = vreinterpretq_s8_s64(vzip2q_s64(low, high));
        }
        out
    }
}

/// A block's four sub-block scales (half their UE4M3 values).
#[inline(always)]
unsafe fn weight_scales(block: *const BlockNVFP4) -> float32x4_t {
    // SAFETY: one block; the table has an entry for every byte.
    unsafe {
        let d = (*block).d;
        let bits = [
            UE4M3_HALF_BITS[d[0] as usize],
            UE4M3_HALF_BITS[d[1] as usize],
            UE4M3_HALF_BITS[d[2] as usize],
            UE4M3_HALF_BITS[d[3] as usize],
        ];
        vreinterpretq_f32_u32(vld1q_u32(bits.as_ptr()))
    }
}

/// [d0, d0, d1, d1]: the scales of the two activation blocks under a weight block.
#[inline(always)]
unsafe fn activation_scales(x: *const BlockQ8_0) -> float32x4_t {
    // SAFETY: two activation blocks.
    unsafe {
        let d = cvt_f32_f16(vset_lane_u16::<1>((*x.add(1)).d, vdup_n_u16((*x).d)));
        vzip1q_f32(d, d)
    }
}

/// The four sub-blocks' integer sums of a weight block against its two
/// activation blocks: lane s is sub-block s's.
#[inline(always)]
unsafe fn block_sums<D: Dot16>(w: &[int8x16_t; 4], x: *const BlockQ8_0) -> int32x4_t {
    // SAFETY: two activation blocks.
    unsafe {
        let x0 = (*x).qs.as_ptr();
        let x1 = (*x.add(1)).qs.as_ptr();
        let s0 = D::dot16(w[0], vld1q_s8(x0));
        let s1 = D::dot16(w[1], vld1q_s8(x0.add(16)));
        let s2 = D::dot16(w[2], vld1q_s8(x1));
        let s3 = D::dot16(w[3], vld1q_s8(x1.add(16)));
        vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3))
    }
}

/// One weight row against one activation row.
#[inline(always)]
unsafe fn dot_row<D: Dot16>(w: *const BlockNVFP4, x: *const BlockQ8_0, blocks: usize) -> f32 {
    // SAFETY: `blocks` weight blocks, 2 * blocks activation blocks.
    unsafe {
        let table = vld1q_s8(E2M1_DOUBLED.as_ptr());
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..blocks {
            let q = unpack(w.add(b), table);
            let xb = x.add(2 * b);
            let sums = block_sums::<D>(&q, xb);
            let scales = vmulq_f32(weight_scales(w.add(b)), activation_scales(xb));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), scales);
        }
        vaddvq_f32(acc)
    }
}

/// Tokens per tile of the batched dot-product kernels: a weight block is
/// unpacked once for this many activation rows.
const TOKENS: usize = 4;

/// Rows of weights handled per band in the batched kernels, so a band stays
/// in L1 while every token passes over it (16 rows of 2304: 20 KB).
const BAND: usize = 16;

/// One row against TOKENS activation rows (`x_stride` blocks apart).
#[inline(always)]
unsafe fn dot_row_tokens<D: Dot16>(
    w: *const BlockNVFP4,
    x: *const BlockQ8_0,
    x_stride: usize,
    blocks: usize,
) -> [f32; TOKENS] {
    // SAFETY: `blocks` weight blocks; TOKENS activation rows of 2 * blocks blocks.
    unsafe {
        let table = vld1q_s8(E2M1_DOUBLED.as_ptr());
        let mut acc = [vdupq_n_f32(0.0); TOKENS];
        for b in 0..blocks {
            let q = unpack(w.add(b), table);
            let ws = weight_scales(w.add(b));
            for t in 0..TOKENS {
                let xb = x.add(t * x_stride + 2 * b);
                let sums = block_sums::<D>(&q, xb);
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sums), vmulq_f32(ws, activation_scales(xb)));
            }
        }
        acc.map(|a| vaddvq_f32(a))
    }
}

#[inline(always)]
unsafe fn matvec<D: Dot16>(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    let blocks = cols / NVFP4_BLOCK_SIZE;
    let (w, x) = (w.cast::<BlockNVFP4>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = dot_row::<D>(w.add(r * blocks), x, blocks) };
    }
}

/// Bands of rows, each against tiles of TOKENS tokens, the rest one by one:
/// every output is the single-row kernel's value (the same operations per
/// row and token).
#[inline(always)]
unsafe fn matmul<D: Dot16>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let blocks = cols / NVFP4_BLOCK_SIZE;
    let x_stride = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<BlockNVFP4>(), x.cast::<BlockQ8_0>());
    let mut r0 = 0;
    while r0 < rows {
        let r1 = rows.min(r0 + BAND);
        let mut t = 0;
        // SAFETY: the caller's shapes.
        unsafe {
            while t + TOKENS <= n {
                for r in r0..r1 {
                    let v = dot_row_tokens::<D>(w.add(r * blocks), x.add(t * x_stride), x_stride, blocks);
                    for (i, &v) in v.iter().enumerate() {
                        *out.add((t + i) * out_stride + r) = v;
                    }
                }
                t += TOKENS;
            }
            while t < n {
                for r in r0..r1 {
                    *out.add(t * out_stride + r) = dot_row::<D>(w.add(r * blocks), x.add(t * x_stride), blocks);
                }
                t += 1;
            }
        }
        r0 = r1;
    }
}

pub unsafe extern "C" fn matvec_nvfp4_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // SAFETY: the caller's shapes.
    unsafe { matvec::<Mull16>(w, rows, cols, x, out) }
}

pub unsafe extern "C" fn matmul_nvfp4_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { matmul::<Mull16>(w, rows, cols, x, n, out, out_stride) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_nvfp4_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // SAFETY: the caller's shapes.
    unsafe { matvec::<Sdot>(w, rows, cols, x, out) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_nvfp4_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { matmul::<Sdot>(w, rows, cols, x, n, out, out_stride) }
}
