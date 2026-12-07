//! Shared by the NEON kernel variants. Each variant supplies the 8-bit block
//! dot product (`DotBlock`, `Dot16`, `Dot16Acc`); everything around it
//! (nibble unpacking, scales, accumulation) is the same. Everything here is
//! `#[inline(always)]`, so it is compiled into each variant's entry points
//! with that variant's target features.
#![allow(non_camel_case_types)] // markers named after the formats (Q4_0, ...)

use std::arch::aarch64::*;

use crate::arch::{cvt_f32_f16, half_to_f32, opaque};
use crate::quant::q4_k_scale_min;
use crate::{BLOCK_SIZE, BlockQ4_0, BlockQ4_1, BlockQ4_K, BlockQ5_0, BlockQ5_0x4, BlockQ5_K, BlockQ6_K, BlockQ8_0};
use crate::{BlockQ8_K, BlockTQ2_0, SUPER_BLOCK_SIZE, fmadd, neg_mul};

/// The 32 products of one block as four 32-bit partial sums.
pub trait DotBlock {
    /// Whether a caller reusing the weights across tokens must make them
    /// opaque once per token (see `arch::opaque`) and call `dot_block_raw`.
    const OPAQUE: bool = false;
    unsafe fn dot_block(w_low: int8x16_t, w_high: int8x16_t, x: *const BlockQ8_0) -> int32x4_t;
    /// `dot_block` without its own `opaque` (the caller has applied it).
    #[inline(always)]
    unsafe fn dot_block_raw(w_low: int8x16_t, w_high: int8x16_t, x: *const BlockQ8_0) -> int32x4_t {
        // SAFETY: as `dot_block`.
        unsafe { Self::dot_block(w_low, w_high, x) }
    }
}

/// The 16 products of two 8-bit vectors as four 32-bit partial sums.
pub trait Dot16 {
    /// Whether the weights must be made opaque once per token (see
    /// `arch::opaque`): for the vmull-based product, not for a dot instruction.
    const OPAQUE: bool = false;
    unsafe fn dot16(w: int8x16_t, x: int8x16_t) -> int32x4_t;
}

/// `acc` plus the 16 products of two 8-bit vectors.
pub trait Dot16Acc {
    unsafe fn dot16_acc(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t;
}

/// A 32-element block format with a half-precision scale `d`, unpacked to
/// its 32 weights as two signed 8-bit vectors (Q4_0, Q5_0, Q8_0).
pub trait Unpack {
    type Block;
    unsafe fn unpack(block: *const Self::Block) -> (int8x16_t, int8x16_t);
    unsafe fn d(block: *const Self::Block) -> u16;
}

pub struct Q4_0;
pub struct Q5_0;
pub struct Q8_0;

impl Unpack for Q4_0 {
    type Block = BlockQ4_0;
    #[inline(always)]
    unsafe fn unpack(block: *const BlockQ4_0) -> (int8x16_t, int8x16_t) {
        // SAFETY: one block.
        unsafe { unpack_q4_0(block) }
    }
    #[inline(always)]
    unsafe fn d(block: *const BlockQ4_0) -> u16 {
        // SAFETY: one block.
        unsafe { (*block).d }
    }
}

impl Unpack for Q5_0 {
    type Block = BlockQ5_0;
    #[inline(always)]
    unsafe fn unpack(block: *const BlockQ5_0) -> (int8x16_t, int8x16_t) {
        // SAFETY: one block.
        unsafe { unpack_q5_0(block) }
    }
    #[inline(always)]
    unsafe fn d(block: *const BlockQ5_0) -> u16 {
        // SAFETY: one block.
        unsafe { (*block).d }
    }
}

impl Unpack for Q8_0 {
    type Block = BlockQ8_0;
    #[inline(always)]
    unsafe fn unpack(block: *const BlockQ8_0) -> (int8x16_t, int8x16_t) {
        // SAFETY: one block.
        unsafe { unpack_q8_0(block) }
    }
    #[inline(always)]
    unsafe fn d(block: *const BlockQ8_0) -> u16 {
        // SAFETY: one block.
        unsafe { (*block).d }
    }
}

#[inline(always)]
pub unsafe fn unpack_q4_0(block: *const BlockQ4_0) -> (int8x16_t, int8x16_t) {
    // SAFETY: one block.
    unsafe {
        let packed = vld1q_u8((*block).qs.as_ptr());
        let eight = vdupq_n_s8(8);
        let low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0x0F))), eight);
        let high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)), eight);
        (low, high)
    }
}

#[inline(always)]
pub unsafe fn unpack_q8_0(block: *const BlockQ8_0) -> (int8x16_t, int8x16_t) {
    // SAFETY: one block.
    unsafe { (vld1q_s8((*block).qs.as_ptr()), vld1q_s8((*block).qs.as_ptr().add(16))) }
}

/// [w_b d * x_b d] for four consecutive blocks.
#[inline(always)]
pub unsafe fn scales4<U: Unpack>(w: *const U::Block, x: *const BlockQ8_0) -> float32x4_t {
    // SAFETY: four blocks of each.
    unsafe {
        let mut wd = vdup_n_u16(U::d(w));
        wd = vset_lane_u16::<1>(U::d(w.add(1)), wd);
        wd = vset_lane_u16::<2>(U::d(w.add(2)), wd);
        wd = vset_lane_u16::<3>(U::d(w.add(3)), wd);
        let mut xd = vdup_n_u16((*x).d);
        xd = vset_lane_u16::<1>((*x.add(1)).d, xd);
        xd = vset_lane_u16::<2>((*x.add(2)).d, xd);
        xd = vset_lane_u16::<3>((*x.add(3)).d, xd);
        vmulq_f32(cvt_f32_f16(wd), cvt_f32_f16(xd))
    }
}

#[inline(always)]
pub unsafe fn scale1(wd: u16, xd: u16) -> f32 {
    // SAFETY: register-only.
    unsafe { half_to_f32(wd) * half_to_f32(xd) }
}

/// One weight row against one activation row.
#[inline(always)]
pub unsafe fn dot_row_any<U: Unpack, D: DotBlock>(w: *const U::Block, x: *const BlockQ8_0, blocks: usize) -> f32 {
    // SAFETY: `blocks` blocks of each.
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        let mut b = 0;
        while b + 4 <= blocks {
            let (l0, h0) = U::unpack(w.add(b));
            let (l1, h1) = U::unpack(w.add(b + 1));
            let (l2, h2) = U::unpack(w.add(b + 2));
            let (l3, h3) = U::unpack(w.add(b + 3));
            let s0 = D::dot_block(l0, h0, x.add(b));
            let s1 = D::dot_block(l1, h1, x.add(b + 1));
            let s2 = D::dot_block(l2, h2, x.add(b + 2));
            let s3 = D::dot_block(l3, h3, x.add(b + 3));
            // One lane per block: [sum s0, sum s1, sum s2, sum s3]
            let sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), scales4::<U>(w.add(b), x.add(b)));
            b += 4;
        }
        let mut total = vaddvq_f32(acc);
        while b < blocks {
            let (l, h) = U::unpack(w.add(b));
            let dot = vaddvq_s32(D::dot_block(l, h, x.add(b))) as f32;
            total = fmadd(dot, scale1(U::d(w.add(b)), (*x.add(b)).d), total);
            b += 1;
        }
        total
    }
}

/// One weight row against four activation rows. The weights are unpacked once
/// per block and reused, which is what makes prompt processing compute-bound.
#[inline(always)]
pub unsafe fn dot_row_x4_any<U: Unpack, D: DotBlock>(
    w: *const U::Block,
    x: &[*const BlockQ8_0; 4],
    blocks: usize,
    out: &mut [f32; 4],
) {
    // SAFETY: `blocks` blocks of the row and of each activation row.
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut b = 0;
        while b + 4 <= blocks {
            let (l0, h0) = U::unpack(w.add(b));
            let (l1, h1) = U::unpack(w.add(b + 1));
            let (l2, h2) = U::unpack(w.add(b + 2));
            let (l3, h3) = U::unpack(w.add(b + 3));
            let mut wd = vdup_n_u16(U::d(w.add(b)));
            wd = vset_lane_u16::<1>(U::d(w.add(b + 1)), wd);
            wd = vset_lane_u16::<2>(U::d(w.add(b + 2)), wd);
            wd = vset_lane_u16::<3>(U::d(w.add(b + 3)), wd);
            let w_scales = cvt_f32_f16(wd);
            // One token; called four times rather than looped, as LLVM does
            // not unroll the loop (the C++'s was unrolled).
            let token = |xt: *const BlockQ8_0, acc: float32x4_t| -> float32x4_t {
                // Once per token rather than per product (see `arch::opaque`):
                // an `asm!` is a scheduling boundary.
                let [l0, h0, l1, h1, l2, h2, l3, h3] = if D::OPAQUE {
                    [l0, h0, l1, h1, l2, h2, l3, h3].map(|v| opaque(v))
                } else {
                    [l0, h0, l1, h1, l2, h2, l3, h3]
                };
                let s0 = D::dot_block_raw(l0, h0, xt);
                let s1 = D::dot_block_raw(l1, h1, xt.add(1));
                let s2 = D::dot_block_raw(l2, h2, xt.add(2));
                let s3 = D::dot_block_raw(l3, h3, xt.add(3));
                let sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                let mut xd = vdup_n_u16((*xt).d);
                xd = vset_lane_u16::<1>((*xt.add(1)).d, xd);
                xd = vset_lane_u16::<2>((*xt.add(2)).d, xd);
                xd = vset_lane_u16::<3>((*xt.add(3)).d, xd);
                let scales = vmulq_f32(w_scales, cvt_f32_f16(xd));
                vfmaq_f32(acc, vcvtq_f32_s32(sums), scales)
            };
            acc[0] = token(x[0].add(b), acc[0]);
            acc[1] = token(x[1].add(b), acc[1]);
            acc[2] = token(x[2].add(b), acc[2]);
            acc[3] = token(x[3].add(b), acc[3]);
            b += 4;
        }
        for t in 0..4 {
            out[t] = vaddvq_f32(acc[t]);
        }
        while b < blocks {
            let (l, h) = U::unpack(w.add(b));
            for t in 0..4 {
                let xb = x[t].add(b);
                let dot = vaddvq_s32(D::dot_block(l, h, xb)) as f32;
                out[t] = fmadd(dot, scale1(U::d(w.add(b)), (*xb).d), out[t]);
            }
            b += 1;
        }
    }
}

/// Rows handled together per token tile in the batched kernels, so that the
/// band's weights and one tile's activations both stay in L1 (the A72 has 32 KB).
pub const ROW_BAND: usize = 8;

#[inline(always)]
pub unsafe fn matmul_any<U: Unpack, D: DotBlock>(
    w: *const U::Block,
    rows: usize,
    cols: usize,
    x: *const BlockQ8_0,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let blocks = cols / BLOCK_SIZE;
    let mut r0 = 0;
    while r0 < rows {
        let r1 = rows.min(r0 + ROW_BAND);
        let mut t = 0;
        // SAFETY: the caller's shapes.
        unsafe {
            while t + 4 <= n {
                let xs = [
                    x.add(t * blocks),
                    x.add((t + 1) * blocks),
                    x.add((t + 2) * blocks),
                    x.add((t + 3) * blocks),
                ];
                for r in r0..r1 {
                    let mut result = [0.0f32; 4];
                    dot_row_x4_any::<U, D>(w.add(r * blocks), &xs, blocks, &mut result);
                    for (i, &v) in result.iter().enumerate() {
                        *out.add((t + i) * out_stride + r) = v;
                    }
                }
                t += 4;
            }
            while t < n {
                for r in r0..r1 {
                    *out.add(t * out_stride + r) = dot_row_any::<U, D>(w.add(r * blocks), x.add(t * blocks), blocks);
                }
                t += 1;
            }
        }
        r0 += ROW_BAND;
    }
}

// ---- Q4_1 -----------------------------------------------------------------
//
// weight = q * d + m, so dot = d_w d_x sum(q x) + m_w (d_x sum(x)). The
// nibbles stay unsigned; the DotBlock must treat them so (all of them do: the
// products fit).

#[inline(always)]
pub unsafe fn unpack_q4_1(block: *const BlockQ4_1) -> (int8x16_t, int8x16_t) {
    // SAFETY: one block.
    unsafe {
        let packed = vld1q_u8((*block).qs.as_ptr());
        (
            vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0x0F))),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed)),
        )
    }
}

#[inline(always)]
pub unsafe fn dot_row_q4_1<D: DotBlock>(w: *const BlockQ4_1, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        unsafe {
            let (wb, xb) = (w.add(b), x.add(b));
            let (l, h) = unpack_q4_1(wb);
            let dx = half_to_f32((*xb).d);
            let xsum =
                vaddlvq_s8(vld1q_s8((*xb).qs.as_ptr())) as i32 + vaddlvq_s8(vld1q_s8((*xb).qs.as_ptr().add(16))) as i32;
            let dot = vaddvq_s32(D::dot_block(l, h, xb)) as f32;
            total += fmadd(
                dot * half_to_f32((*wb).d),
                dx,
                half_to_f32((*wb).m) * (dx * xsum as f32),
            );
        }
    }
    total
}

// ---- Q5_0 and Q8_0 --------------------------------------------------------
//
// Both unpack to the signed (low, high) halves that Q4_0's dot_block takes;
// the scale is d_w d_x per block as for Q4_0.

/// The 16 fifth bits qh >> (16 half + lane), each moved to bit 4 of its lane.
#[inline(always)]
unsafe fn q5_high_bits(qh: *const u8, half: usize) -> uint8x16_t {
    const SHIFTS: [i8; 8] = [0, -1, -2, -3, -4, -5, -6, -7]; // right shifts by lane
    // SAFETY: the block's four qh bytes.
    unsafe {
        let shifts = vld1_s8(SHIFTS.as_ptr());
        let lo = vand_u8(vshl_u8(vdup_n_u8(*qh.add(2 * half)), shifts), vdup_n_u8(1));
        let hi = vand_u8(vshl_u8(vdup_n_u8(*qh.add(2 * half + 1)), shifts), vdup_n_u8(1));
        vshlq_n_u8::<4>(vcombine_u8(lo, hi))
    }
}

#[inline(always)]
pub unsafe fn unpack_q5_0(block: *const BlockQ5_0) -> (int8x16_t, int8x16_t) {
    // SAFETY: one block.
    unsafe {
        let packed = vld1q_u8((*block).qs.as_ptr());
        let offset = vdupq_n_u8(16);
        let qh = (*block).qh.as_ptr();
        let low = vsubq_u8(
            vorrq_u8(vandq_u8(packed, vdupq_n_u8(0x0F)), q5_high_bits(qh, 0)),
            offset,
        );
        let high = vsubq_u8(vorrq_u8(vshrq_n_u8::<4>(packed), q5_high_bits(qh, 1)), offset);
        (vreinterpretq_s8_u8(low), vreinterpretq_s8_u8(high))
    }
}

#[inline(always)]
pub unsafe fn dot_row_q5_0<D: DotBlock>(w: *const BlockQ5_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        unsafe {
            let (l, h) = unpack_q5_0(w.add(b));
            let dot = vaddvq_s32(D::dot_block(l, h, x.add(b))) as f32;
            total = fmadd(dot * half_to_f32((*w.add(b)).d), half_to_f32((*x.add(b)).d), total);
        }
    }
    total
}

#[inline(always)]
pub unsafe fn dot_row_q8_0<D: DotBlock>(w: *const BlockQ8_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut total = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        unsafe {
            let (l, h) = unpack_q8_0(w.add(b));
            let dot = vaddvq_s32(D::dot_block(l, h, x.add(b))) as f32;
            total = fmadd(dot * half_to_f32((*w.add(b)).d), half_to_f32((*x.add(b)).d), total);
        }
    }
    total
}

// ---- Q5_0x4 ---------------------------------------------------------------

/// The four 16-byte vectors of a Q5_0x4 block as unsigned 5-bit values
/// (0..31): for vector k, out[k][0] holds the low-nibble elements and
/// out[k][1] the high-nibble ones, each with its fifth bit in place. The
/// bits come from qh by a table lookup that spreads each byte over 8 lanes
/// and a bit test against the lane's mask.
#[inline(always)]
pub unsafe fn unpack_q5_0x4_u8(block: *const BlockQ5_0x4) -> [[uint8x16_t; 2]; 4] {
    const LANE_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const SPREAD: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    // SAFETY: one block.
    unsafe {
        let low_mask = vdupq_n_u8(0x0F);
        let lane_bits = vld1q_u8(LANE_BITS.as_ptr());
        let spread = vld1q_u8(SPREAD.as_ptr());
        let qh = vld1q_u8((*block).qh.as_ptr());
        let mut out = [[vdupq_n_u8(0); 2]; 4];
        for (k, o) in out.iter_mut().enumerate() {
            let v = vld1q_u8((*block).qs.as_ptr().add(16 * k));
            let idx_low = vaddq_u8(spread, vdupq_n_u8(4 * k as u8)); // [4k x 8, 4k + 1 x 8]
            let idx_high = vaddq_u8(idx_low, vdupq_n_u8(2));
            let fifth_low = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, idx_low), lane_bits), vdupq_n_u8(0x10));
            let fifth_high = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, idx_high), lane_bits), vdupq_n_u8(0x10));
            o[0] = vorrq_u8(vandq_u8(v, low_mask), fifth_low);
            o[1] = vorrq_u8(vshrq_n_u8::<4>(v), fifth_high);
        }
        out
    }
}

// ---- K-quants -------------------------------------------------------------

/// Decodes a Q6_K block into 16 vectors of 16 signed values, offset removed,
/// in weight order (so vector g holds the elements scaled by scales[g]).
#[inline(always)]
pub unsafe fn unpack_q6_k(block: *const BlockQ6_K) -> [int8x16_t; 16] {
    // SAFETY: one block.
    unsafe {
        let offset = vdupq_n_s8(32);
        let low_mask = vdupq_n_u8(0x0F);
        let three = vdupq_n_u8(3);
        let mut q = [vdupq_n_s8(0); 16];
        for half in 0..2 {
            let ql = (*block).ql.as_ptr().add(half * 64);
            let qh = (*block).qh.as_ptr().add(half * 32);
            for v in 0..2 {
                // elements l = 16v .. 16v+15 of this half
                let l0 = vld1q_u8(ql.add(16 * v));
                let l1 = vld1q_u8(ql.add(32 + 16 * v));
                let h = vld1q_u8(qh.add(16 * v));
                let q1 = vorrq_u8(vandq_u8(l0, low_mask), vshlq_n_u8::<4>(vandq_u8(h, three)));
                let q2 = vorrq_u8(
                    vandq_u8(l1, low_mask),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(h), three)),
                );
                let q3 = vorrq_u8(
                    vshrq_n_u8::<4>(l0),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(h), three)),
                );
                let q4 = vorrq_u8(vshrq_n_u8::<4>(l1), vshlq_n_u8::<4>(vshrq_n_u8::<6>(h)));
                let out = half * 8;
                q[out + v] = vsubq_s8(vreinterpretq_s8_u8(q1), offset); // elements l
                q[out + 2 + v] = vsubq_s8(vreinterpretq_s8_u8(q2), offset); // elements l + 32
                q[out + 4 + v] = vsubq_s8(vreinterpretq_s8_u8(q3), offset); // elements l + 64
                q[out + 6 + v] = vsubq_s8(vreinterpretq_s8_u8(q4), offset); // elements l + 96
            }
        }
        q
    }
}

/// A Q4_K-like block's nibbles as 16 vectors of 16 (vectors 2j and 2j+1 are
/// sub-block j), and its 8 scales and minimums.
pub type UnpackedK = ([int8x16_t; 16], [u8; 8], [u8; 8]);

/// A 256-element block that unpacks like Q4_K (Q4_K, Q5_K) and has d and dmin.
pub trait UnpackK {
    type Block;
    unsafe fn unpack(block: *const Self::Block) -> UnpackedK;
    unsafe fn d_dmin(block: *const Self::Block) -> (u16, u16);
}

pub struct Q4K;
pub struct Q5K;

#[inline(always)]
fn scales_mins(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        (sc[j], mn[j]) = q4_k_scale_min(scales, j);
    }
    (sc, mn)
}

impl UnpackK for Q4K {
    type Block = BlockQ4_K;
    /// Decodes a Q4_K block into 16 vectors of 16 unsigned nibbles in weight order.
    #[inline(always)]
    unsafe fn unpack(block: *const BlockQ4_K) -> UnpackedK {
        // SAFETY: one block.
        unsafe {
            let low_mask = vdupq_n_u8(0x0F);
            let mut q = [vdupq_n_s8(0); 16];
            for chunk in 0..4 {
                let c0 = vld1q_u8((*block).qs.as_ptr().add(chunk * 32));
                let c1 = vld1q_u8((*block).qs.as_ptr().add(chunk * 32 + 16));
                q[chunk * 4] = vreinterpretq_s8_u8(vandq_u8(c0, low_mask));
                q[chunk * 4 + 1] = vreinterpretq_s8_u8(vandq_u8(c1, low_mask));
                q[chunk * 4 + 2] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(c0));
                q[chunk * 4 + 3] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(c1));
            }
            let (sc, mn) = scales_mins(&(*block).scales);
            (q, sc, mn)
        }
    }
    #[inline(always)]
    unsafe fn d_dmin(block: *const BlockQ4_K) -> (u16, u16) {
        // SAFETY: one block.
        unsafe { ((*block).d, (*block).dmin) }
    }
}

impl UnpackK for Q5K {
    type Block = BlockQ5_K;
    /// Decodes a Q5_K block like a Q4_K one, with the fifth bits from qh folded in.
    #[inline(always)]
    unsafe fn unpack(block: *const BlockQ5_K) -> UnpackedK {
        // SAFETY: one block.
        unsafe {
            let low_mask = vdupq_n_u8(0x0F);
            let one = vdupq_n_u8(1);
            let mut h0 = vld1q_u8((*block).qh.as_ptr());
            let mut h1 = vld1q_u8((*block).qh.as_ptr().add(16));
            let mut q = [vdupq_n_s8(0); 16];
            for chunk in 0..4 {
                let c0 = vld1q_u8((*block).qs.as_ptr().add(chunk * 32));
                let c1 = vld1q_u8((*block).qs.as_ptr().add(chunk * 32 + 16));
                // The chunk's two sub-blocks take the low two bits of qh (shifted down two per chunk).
                let lo_bits0 = vshlq_n_u8::<4>(vandq_u8(h0, one));
                let lo_bits1 = vshlq_n_u8::<4>(vandq_u8(h1, one));
                let hi_bits0 = vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<1>(h0), one));
                let hi_bits1 = vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<1>(h1), one));
                q[chunk * 4] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c0, low_mask), lo_bits0));
                q[chunk * 4 + 1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c1, low_mask), lo_bits1));
                q[chunk * 4 + 2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(c0), hi_bits0));
                q[chunk * 4 + 3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(c1), hi_bits1));
                h0 = vshrq_n_u8::<2>(h0);
                h1 = vshrq_n_u8::<2>(h1);
            }
            let (sc, mn) = scales_mins(&(*block).scales);
            (q, sc, mn)
        }
    }
    #[inline(always)]
    unsafe fn d_dmin(block: *const BlockQ5_K) -> (u16, u16) {
        // SAFETY: one block.
        unsafe { ((*block).d, (*block).dmin) }
    }
}

/// Sum over one Q6_K block for one activation block, before the block scales.
/// `scales` are the 16 sub-block scales, each broadcast (once per block, by
/// the caller: the token loop would otherwise redo it per token).
#[inline(always)]
pub unsafe fn q6_k_block_sum<D: Dot16>(q: &[int8x16_t; 16], scales: &[int32x4_t; 16], x: *const BlockQ8_K) -> i32 {
    // SAFETY: one activation block.
    unsafe {
        let xq = (*x).qs.as_ptr();
        let opaqued: [int8x16_t; 16];
        let q = if D::OPAQUE {
            opaqued = core::array::from_fn(|i| opaque(q[i]));
            &opaqued
        } else {
            q
        };
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        for g in (0..16).step_by(2) {
            acc0 = vmlaq_s32(acc0, D::dot16(q[g], vld1q_s8(xq.add(16 * g))), scales[g]);
            acc1 = vmlaq_s32(acc1, D::dot16(q[g + 1], vld1q_s8(xq.add(16 * g + 16))), scales[g + 1]);
        }
        vaddvq_s32(vaddq_s32(acc0, acc1))
    }
}

#[inline(always)]
pub unsafe fn q4_k_block_value<D: Dot16>(
    q: &[int8x16_t; 16],
    scales: &[int32x4_t; 8],
    mins16: int16x8_t,
    d: u16,
    dmin: u16,
    x: *const BlockQ8_K,
) -> f32 {
    // SAFETY: one activation block.
    unsafe {
        let xq = (*x).qs.as_ptr();
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        for j in 0..8 {
            acc0 = vmlaq_s32(acc0, D::dot16(q[2 * j], vld1q_s8(xq.add(32 * j))), scales[j]);
            acc1 = vmlaq_s32(acc1, D::dot16(q[2 * j + 1], vld1q_s8(xq.add(32 * j + 16))), scales[j]);
        }
        // The minimums' term: sum over sub-blocks of min * sum(x), the 16 bsums
        // paired into 8 (exact integer sums, so in any order).
        let bsums = vpaddq_s16(vld1q_s16((*x).bsums.as_ptr()), vld1q_s16((*x).bsums.as_ptr().add(8)));
        let offsets = vaddvq_s32(vaddq_s32(
            vmull_s16(vget_low_s16(mins16), vget_low_s16(bsums)),
            vmull_s16(vget_high_s16(mins16), vget_high_s16(bsums)),
        ));
        let weighted = vaddvq_s32(vaddq_s32(acc0, acc1)) as f32;
        (*x).d * fmadd(half_to_f32(d), weighted, neg_mul(half_to_f32(dmin), offsets as f32))
    }
}

/// Weight row against up to 4 activation rows; each block is unpacked once.
#[inline(always)]
pub unsafe fn dot_rows_q6_k<D: Dot16>(
    w: *const BlockQ6_K,
    xs: &[*const BlockQ8_K],
    n: usize,
    blocks: usize,
    out: &mut [f32],
) {
    let mut sums = [0.0f32; 4];
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of the row and of each activation row.
        unsafe {
            let q = unpack_q6_k(w.add(b));
            let d = half_to_f32((*w.add(b)).d);
            let mut scales = [vdupq_n_s32(0); 16];
            for (v, &s) in scales.iter_mut().zip((*w.add(b)).scales.iter()) {
                *v = vdupq_n_s32(s as i32);
            }
            for (sum, &x) in sums.iter_mut().zip(xs).take(n) {
                let x = x.add(b);
                *sum = fmadd((*x).d * d, q6_k_block_sum::<D>(&q, &scales, x) as f32, *sum);
            }
        }
    }
    for (o, &s) in out.iter_mut().zip(sums.iter()).take(n) {
        *o = s;
    }
}

/// Without a dot instruction: a sub-block's 32 products summed in 16-bit lanes
/// (each lane takes 4 products of at most 15 x 127), widened and scaled once,
/// instead of per 16 values. `mins16` is the block's eight minimums widened to
/// int16 (once per block); d and dmin are its scales as floats, also hoisted
/// out of the token loop.
///
/// `FLIP_NAN`: clang compiled `-(dmin * offsets)` here as `fnmul` in the
/// batched kernel but negated `offsets` in the single-row one, which differ
/// only in the sign of the NaN a NaN `dmin` gives; this keeps each the same.
#[inline(always)]
pub unsafe fn q4_k_block_value_wide<const FLIP_NAN: bool>(
    q: &[int8x16_t; 16],
    scales: &[u8; 8],
    mins16: int16x8_t,
    d: f32,
    dmin: f32,
    x: *const BlockQ8_K,
) -> f32 {
    // SAFETY: one activation block.
    unsafe {
        let xq = (*x).qs.as_ptr();
        let q: [int8x16_t; 16] = core::array::from_fn(|i| opaque(q[i])); // see arch::opaque
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        for j in (0..8).step_by(2) {
            let xa = vld1q_s8(xq.add(32 * j));
            let xb = vld1q_s8(xq.add(32 * j + 16));
            let mut p = vmull_s8(vget_low_s8(q[2 * j]), vget_low_s8(xa));
            p = vmlal_s8(p, vget_high_s8(q[2 * j]), vget_high_s8(xa));
            p = vmlal_s8(p, vget_low_s8(q[2 * j + 1]), vget_low_s8(xb));
            p = vmlal_s8(p, vget_high_s8(q[2 * j + 1]), vget_high_s8(xb));
            acc0 = vmlaq_n_s32(acc0, vpaddlq_s16(p), scales[j] as i32);
            let xc = vld1q_s8(xq.add(32 * (j + 1)));
            let xd = vld1q_s8(xq.add(32 * (j + 1) + 16));
            let mut r = vmull_s8(vget_low_s8(q[2 * j + 2]), vget_low_s8(xc));
            r = vmlal_s8(r, vget_high_s8(q[2 * j + 2]), vget_high_s8(xc));
            r = vmlal_s8(r, vget_low_s8(q[2 * j + 3]), vget_low_s8(xd));
            r = vmlal_s8(r, vget_high_s8(q[2 * j + 3]), vget_high_s8(xd));
            acc1 = vmlaq_n_s32(acc1, vpaddlq_s16(r), scales[j + 1] as i32);
        }
        // The minimums' term: sum over sub-blocks of min * sum(x), the 16 bsums paired into 8.
        let bsums = vpaddq_s16(vld1q_s16((*x).bsums.as_ptr()), vld1q_s16((*x).bsums.as_ptr().add(8)));
        let offsets = vaddvq_s32(vaddq_s32(
            vmull_s16(vget_low_s16(mins16), vget_low_s16(bsums)),
            vmull_s16(vget_high_s16(mins16), vget_high_s16(bsums)),
        ));
        let weighted = vaddvq_s32(vaddq_s32(acc0, acc1)) as f32;
        let offsets = if FLIP_NAN {
            neg_mul(dmin, offsets as f32)
        } else {
            dmin * -(offsets as f32)
        };
        (*x).d * fmadd(d, weighted, offsets)
    }
}

/// Tokens per unpacked block in the wide kernels (the unpack and scale decode are the overhead).
pub const WIDE_TOKENS: usize = 8;

#[inline(always)]
pub unsafe fn dot_rows_k4_wide<U: UnpackK, const FLIP_NAN: bool>(
    w: *const U::Block,
    xs: &[*const BlockQ8_K],
    n: usize,
    blocks: usize,
    out: &mut [f32],
) {
    let mut sums = [0.0f32; WIDE_TOKENS];
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of the row and of each activation row.
        unsafe {
            let (q, scales, mins) = U::unpack(w.add(b));
            let mins16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mins.as_ptr())));
            let (d, dmin) = U::d_dmin(w.add(b));
            let (d, dmin) = (half_to_f32(d), half_to_f32(dmin));
            for (sum, &x) in sums.iter_mut().zip(xs).take(n) {
                *sum += q4_k_block_value_wide::<FLIP_NAN>(&q, &scales, mins16, d, dmin, x.add(b));
            }
        }
    }
    for (o, &s) in out.iter_mut().zip(sums.iter()).take(n) {
        *o = s;
    }
}

/// Weight row against up to 4 activation rows with a dot instruction (Q4_K, Q5_K).
#[inline(always)]
pub unsafe fn dot_rows_k4<U: UnpackK, D: Dot16>(
    w: *const U::Block,
    xs: &[*const BlockQ8_K],
    n: usize,
    blocks: usize,
    out: &mut [f32],
) {
    let mut sums = [0.0f32; 4];
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of the row and of each activation row.
        unsafe {
            let (q, sc, mins) = U::unpack(w.add(b));
            let mins16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mins.as_ptr())));
            let scales: [int32x4_t; 8] = core::array::from_fn(|j| vdupq_n_s32(sc[j] as i32));
            let (d, dmin) = U::d_dmin(w.add(b));
            for (sum, &x) in sums.iter_mut().zip(xs).take(n) {
                *sum += q4_k_block_value::<D>(&q, &scales, mins16, d, dmin, x.add(b));
            }
        }
    }
    for (o, &s) in out.iter_mut().zip(sums.iter()).take(n) {
        *o = s;
    }
}

/// Decodes a TQ2_0 block into 16 vectors of 16 values 0..2 in weight order.
#[inline(always)]
pub unsafe fn unpack_tq2_0(block: *const BlockTQ2_0) -> [int8x16_t; 16] {
    // SAFETY: one block.
    unsafe {
        let mask = vdupq_n_u8(3);
        let mut q = [vdupq_n_s8(0); 16];
        for j in 0..2 {
            let v0 = vld1q_u8((*block).qs.as_ptr().add(32 * j));
            let v1 = vld1q_u8((*block).qs.as_ptr().add(32 * j + 16));
            q[8 * j] = vreinterpretq_s8_u8(vandq_u8(v0, mask));
            q[8 * j + 1] = vreinterpretq_s8_u8(vandq_u8(v1, mask));
            q[8 * j + 2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(v0), mask));
            q[8 * j + 3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(v1), mask));
            q[8 * j + 4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(v0), mask));
            q[8 * j + 5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(v1), mask));
            q[8 * j + 6] = vreinterpretq_s8_u8(vshrq_n_u8::<6>(v0));
            q[8 * j + 7] = vreinterpretq_s8_u8(vshrq_n_u8::<6>(v1));
        }
        q
    }
}

/// Ternary rows against up to TERNARY_TOKENS activation rows. The codes are
/// 0..2, so 64 products fit an int16 lane with room to spare (64 * 2 * 127 =
/// 16256): each quarter of the block is multiplied-accumulated in 16 bits by
/// vmull/vmlal and widened to 32 bits once, instead of after every 16 values.
pub const TERNARY_TOKENS: usize = 8;

#[inline(always)]
unsafe fn ternary_quarter(q: &[int8x16_t], x: *const i8) -> int32x4_t {
    // SAFETY: 64 activations.
    unsafe {
        let (x0, x1, x2, x3) = (
            vld1q_s8(x),
            vld1q_s8(x.add(16)),
            vld1q_s8(x.add(32)),
            vld1q_s8(x.add(48)),
        );
        let q = [opaque(q[0]), opaque(q[1]), opaque(q[2]), opaque(q[3])]; // see arch::opaque
        // Two chains of four, so consecutive multiply-accumulates do not wait on each other.
        let mut p = vmull_s8(vget_low_s8(q[0]), vget_low_s8(x0));
        let mut r = vmull_s8(vget_high_s8(q[0]), vget_high_s8(x0));
        p = vmlal_s8(p, vget_low_s8(q[1]), vget_low_s8(x1));
        r = vmlal_s8(r, vget_high_s8(q[1]), vget_high_s8(x1));
        p = vmlal_s8(p, vget_low_s8(q[2]), vget_low_s8(x2));
        r = vmlal_s8(r, vget_high_s8(q[2]), vget_high_s8(x2));
        p = vmlal_s8(p, vget_low_s8(q[3]), vget_low_s8(x3));
        r = vmlal_s8(r, vget_high_s8(q[3]), vget_high_s8(x3));
        vpaddlq_s16(vaddq_s16(p, r))
    }
}

/// The dot-instruction variant: Dot16Acc accumulates 16 products at once.
#[inline(always)]
pub unsafe fn dot_rows_tq2_0<D: Dot16Acc>(
    w: *const BlockTQ2_0,
    xs: &[*const BlockQ8_K],
    n: usize,
    blocks: usize,
    out: &mut [f32],
) {
    let mut sums = [0.0f32; TERNARY_TOKENS];
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of the row and of each activation row.
        unsafe {
            let q = unpack_tq2_0(w.add(b));
            let d = half_to_f32((*w.add(b)).d);
            for (sum, &x) in sums.iter_mut().zip(xs).take(n) {
                let x = x.add(b);
                let xq = (*x).qs.as_ptr();
                let (mut acc0, mut acc1, mut acc2, mut acc3) =
                    (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                for g in (0..16).step_by(4) {
                    acc0 = D::dot16_acc(acc0, q[g], vld1q_s8(xq.add(16 * g)));
                    acc1 = D::dot16_acc(acc1, q[g + 1], vld1q_s8(xq.add(16 * g + 16)));
                    acc2 = D::dot16_acc(acc2, q[g + 2], vld1q_s8(xq.add(16 * g + 32)));
                    acc3 = D::dot16_acc(acc3, q[g + 3], vld1q_s8(xq.add(16 * g + 48)));
                }
                let acc = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
                let bsums = vaddq_s16(vld1q_s16((*x).bsums.as_ptr()), vld1q_s16((*x).bsums.as_ptr().add(8)));
                let xsum = vaddlvq_s16(bsums);
                *sum = fmadd((*x).d * d, (vaddvq_s32(acc) - xsum) as f32, *sum);
            }
        }
    }
    for (o, &s) in out.iter_mut().zip(sums.iter()).take(n) {
        *o = s;
    }
}

/// The baseline NEON variant: 16-bit accumulation per quarter block (above).
#[inline(always)]
pub unsafe fn dot_rows_tq2_0_wide(
    w: *const BlockTQ2_0,
    xs: &[*const BlockQ8_K],
    n: usize,
    blocks: usize,
    out: &mut [f32],
) {
    let mut sums = [0.0f32; TERNARY_TOKENS];
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of the row and of each activation row.
        unsafe {
            let q = unpack_tq2_0(w.add(b));
            let d = half_to_f32((*w.add(b)).d);
            for (sum, &x) in sums.iter_mut().zip(xs).take(n) {
                let x = x.add(b);
                let xq = (*x).qs.as_ptr();
                let a0 = ternary_quarter(&q[0..4], xq);
                let a1 = ternary_quarter(&q[4..8], xq.add(64));
                let a2 = ternary_quarter(&q[8..12], xq.add(128));
                let a3 = ternary_quarter(&q[12..16], xq.add(192));
                let acc = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
                // sum((q - 1) x) = sum(q x) - sum(x)
                let bsums = vaddq_s16(vld1q_s16((*x).bsums.as_ptr()), vld1q_s16((*x).bsums.as_ptr().add(8)));
                let xsum = vaddlvq_s16(bsums);
                *sum = fmadd((*x).d * d, (vaddvq_s32(acc) - xsum) as f32, *sum);
            }
        }
    }
    for (o, &s) in out.iter_mut().zip(sums.iter()).take(n) {
        *o = s;
    }
}

/// One weight row against `n` (at most the group size) activation rows.
pub trait DotRows {
    type Block;
    unsafe fn dot_rows(w: *const Self::Block, xs: &[*const BlockQ8_K], n: usize, blocks: usize, out: &mut [f32]);
}

/// Generic driver for the K-quant kernels. Tokens are taken in groups of
/// `GROUP` per unpacked weight block (4, or more for the kernels whose unpack
/// is the larger share).
#[inline(always)]
pub unsafe fn matmul_k<const GROUP: usize, R: DotRows>(
    w: *const R::Block,
    rows: usize,
    cols: usize,
    x: *const BlockQ8_K,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let blocks = cols / SUPER_BLOCK_SIZE;
    let mut r0 = 0;
    while r0 < rows {
        let r1 = rows.min(r0 + ROW_BAND);
        let mut t = 0;
        while t < n {
            let count = GROUP.min(n - t);
            let mut xs = [x; GROUP];
            // SAFETY: the caller's shapes; the clamped pointers past `count` are never read.
            unsafe {
                for (i, p) in xs.iter_mut().enumerate() {
                    *p = x.add((t + i.min(count - 1)) * blocks);
                }
                for r in r0..r1 {
                    let mut result = [0.0f32; GROUP];
                    R::dot_rows(w.add(r * blocks), &xs, count, blocks, &mut result);
                    for (i, &v) in result[..count].iter().enumerate() {
                        *out.add((t + i) * out_stride + r) = v;
                    }
                }
            }
            t += GROUP;
        }
        r0 += ROW_BAND;
    }
}
