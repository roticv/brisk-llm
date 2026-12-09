//! ARMv8.6 int8 matrix-multiply kernels (smmla, usmmla). Compiled with the
//! dotprod and i8mm target features; only called when `dispatch` has
//! detected both.
//!
//! smmla takes a as a 2x8 matrix (two weight rows, 8 elements each), b as an
//! 8x2 matrix (two tokens) and accumulates the 2x2 result, so one instruction
//! does 32 multiply-adds against sdot's 16. The tile here is 4 rows x 4 tokens,
//! which keeps 4 accumulators, 8 weight and 8 activation vectors live.

use std::arch::aarch64::*;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::addr_of;

use crate::arch::{cvt_f32_f16, half_to_f32, smmla4x2, usmmla, usmmla2x2, usmmla4x2};
use crate::neon_common::{self as nc, Q4_0, Q5_0, Q8_0, Unpack};
use crate::neon_dotprod::{
    Sdot, matmul_q4_k_dotprod, matvec_q4_0x4_dotprod, matvec_q4_k_dotprod, matvec_q4_kx4_dotprod,
    matvec_q5_0x4_dotprod, matvec_q6_kx4_dotprod, matvec_tq2_0x4_dotprod, unpack_q6_kx4_group,
};
use crate::{
    BLOCK_SIZE, BlockQ4_0, BlockQ4_0x4, BlockQ4_K, BlockQ4_Kx4, BlockQ5_0, BlockQ5_0x4, BlockQ6_Kx4, BlockQ8_0,
    BlockQ8_K, BlockTQ2_0x4, SUPER_BLOCK_SIZE,
};

/// Row groups (of 4 rows) handled together per token tile in the batched
/// kernels: 8 groups of a 2048-wide Q4_0 matrix are 37 KB, which with one
/// 8-token tile stays within L1.
const GROUP_BAND: usize = 8;

type Matvec = unsafe extern "C" fn(*const c_void, usize, usize, *const c_void, *mut f32);

/// The plain 32-element formats the 4x4 smmla tile takes, and their
/// dot-product row kernel for the rows and tokens left over.
trait PlainBlock: Unpack {
    unsafe fn dot_row(w: *const Self::Block, x: *const BlockQ8_0, blocks: usize) -> f32;
}

impl PlainBlock for Q4_0 {
    #[inline(always)]
    unsafe fn dot_row(w: *const BlockQ4_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_row_any::<Q4_0, Sdot>(w, x, blocks) }
    }
}

impl PlainBlock for Q5_0 {
    #[inline(always)]
    unsafe fn dot_row(w: *const BlockQ5_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_row_q5_0::<Sdot>(w, x, blocks) }
    }
}

impl PlainBlock for Q8_0 {
    #[inline(always)]
    unsafe fn dot_row(w: *const BlockQ8_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_row_q8_0::<Sdot>(w, x, blocks) }
    }
}

/// Rows r and r+1 of a block as four vectors, one per 8-element chunk, each
/// holding [row r chunk | row r+1 chunk], the layout smmla wants.
#[inline(always)]
unsafe fn zip_rows<U: Unpack>(r0: *const U::Block, r1: *const U::Block) -> [int8x16_t; 4] {
    // SAFETY: one block of each row.
    unsafe {
        let (l0, h0) = U::unpack(r0);
        let (l1, h1) = U::unpack(r1);
        [
            vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(l0), vreinterpretq_s64_s8(l1))),
            vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(l0), vreinterpretq_s64_s8(l1))),
            vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(h0), vreinterpretq_s64_s8(h1))),
            vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(h0), vreinterpretq_s64_s8(h1))),
        ]
    }
}

/// Tokens t and t+1 of a block in the same chunked pair layout.
#[inline(always)]
unsafe fn zip_tokens(t0: *const i8, t1: *const i8) -> [int8x16_t; 4] {
    // SAFETY: 32 activations of each.
    unsafe {
        [
            vcombine_s8(vld1_s8(t0), vld1_s8(t1)),
            vcombine_s8(vld1_s8(t0.add(8)), vld1_s8(t1.add(8))),
            vcombine_s8(vld1_s8(t0.add(16)), vld1_s8(t1.add(16))),
            vcombine_s8(vld1_s8(t0.add(24)), vld1_s8(t1.add(24))),
        ]
    }
}

/// [d0, d0, d1, d1]: the row scale pattern matching smmla's 2x2 output lanes (r0t0, r0t1, r1t0, r1t1).
#[inline(always)]
unsafe fn row_scales(d0: u16, d1: u16) -> float32x4_t {
    // SAFETY: register-only.
    unsafe {
        let d = cvt_f32_f16(vset_lane_u16::<1>(d1, vdup_n_u16(d0)));
        vzip1q_f32(d, d)
    }
}

/// [d0, d1, d0, d1]: the token scale pattern.
#[inline(always)]
unsafe fn token_scales(d0: u16, d1: u16) -> float32x4_t {
    // SAFETY: register-only.
    unsafe {
        let d = cvt_f32_f16(vset_lane_u16::<1>(d1, vdup_n_u16(d0)));
        vcombine_f32(vget_low_f32(d), vget_low_f32(d))
    }
}

/// Stores 2x2 tile results held in acc[rp][tp] lanes (r0t0, r0t1, r1t0, r1t1).
#[inline(always)]
unsafe fn store_tile<const PAIRS: usize>(acc: &[[float32x4_t; PAIRS]; 2], out: *mut f32, out_stride: usize) {
    // SAFETY: the tile's outputs.
    unsafe {
        for (rp, row) in acc.iter().enumerate() {
            for (tp, &v) in row.iter().enumerate() {
                let o = out.add(2 * tp * out_stride + 2 * rp);
                *o = vgetq_lane_f32::<0>(v);
                *o.add(out_stride) = vgetq_lane_f32::<1>(v);
                *o.add(1) = vgetq_lane_f32::<2>(v);
                *o.add(out_stride + 1) = vgetq_lane_f32::<3>(v);
            }
        }
    }
}

/// 4 weight rows x 4 tokens over a whole row; out[(t + i) * out_stride + r + j].
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn tile_4x4<U: Unpack>(
    w: *const U::Block,
    blocks: usize,
    x: *const BlockQ8_0,
    x_stride: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: four rows of `blocks` blocks, four tokens `x_stride` apart.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 2]; 2];
        let rows = [w, w.add(blocks), w.add(2 * blocks), w.add(3 * blocks)];
        let tokens = [x, x.add(x_stride), x.add(2 * x_stride), x.add(3 * x_stride)];
        for blk in 0..blocks {
            let a = [
                zip_rows::<U>(rows[0].add(blk), rows[1].add(blk)),
                zip_rows::<U>(rows[2].add(blk), rows[3].add(blk)),
            ];
            let t = [
                tokens[0].add(blk),
                tokens[1].add(blk),
                tokens[2].add(blk),
                tokens[3].add(blk),
            ];
            let b = [
                zip_tokens((*t[0]).qs.as_ptr(), (*t[1]).qs.as_ptr()),
                zip_tokens((*t[2]).qs.as_ptr(), (*t[3]).qs.as_ptr()),
            ];
            let rs = [
                row_scales(U::d(rows[0].add(blk)), U::d(rows[1].add(blk))),
                row_scales(U::d(rows[2].add(blk)), U::d(rows[3].add(blk))),
            ];
            let ts = [token_scales((*t[0]).d, (*t[1]).d), token_scales((*t[2]).d, (*t[3]).d)];
            for tp in 0..2 {
                let sums = smmla4x2(&a[0], &a[1], &b[tp]);
                for (rp, sum) in [sums.0, sums.1].into_iter().enumerate() {
                    acc[rp][tp] = vfmaq_f32(acc[rp][tp], vcvtq_f32_s32(sum), vmulq_f32(rs[rp], ts[tp]));
                }
            }
        }
        store_tile::<2>(&acc, out, out_stride);
    }
}

/// Batched multiply on plain 32-element blocks: 4x4 smmla tiles, with bands
/// of rows reused across the token tiles so the weights stay in L1.
#[inline(always)]
unsafe fn matmul_plain_i8mm<U: PlainBlock>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let weights = w.cast::<U::Block>();
    let activations = x.cast::<BlockQ8_0>();
    let blocks = cols / BLOCK_SIZE;
    const BAND: usize = 32; // rows per band: 32 rows of a 1152-wide Q8_0 matrix are 39 KB
    let mut r0 = 0;
    while r0 < rows {
        let r1 = rows.min(r0 + BAND);
        let mut t = 0;
        // SAFETY: the caller's shapes; i8mm per the module's contract.
        unsafe {
            while t + 4 <= n {
                let mut r = r0;
                while r + 4 <= r1 {
                    tile_4x4::<U>(
                        weights.add(r * blocks),
                        blocks,
                        activations.add(t * blocks),
                        blocks,
                        out.add(t * out_stride + r),
                        out_stride,
                    );
                    r += 4;
                }
                while r < r1 {
                    for i in 0..4 {
                        *out.add((t + i) * out_stride + r) =
                            U::dot_row(weights.add(r * blocks), activations.add((t + i) * blocks), blocks);
                    }
                    r += 1;
                }
                t += 4;
            }
            // Leftover tokens: one row at a time with the dot-product kernel.
            while t < n {
                for r in r0..r1 {
                    *out.add(t * out_stride + r) =
                        U::dot_row(weights.add(r * blocks), activations.add(t * blocks), blocks);
                }
                t += 1;
            }
        }
        r0 += BAND;
    }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q4_0_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { matmul_plain_i8mm::<Q4_0>(w, rows, cols, x, n, out, out_stride) }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q5_0_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { matmul_plain_i8mm::<Q5_0>(w, rows, cols, x, n, out, out_stride) }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q8_0_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { matmul_plain_i8mm::<Q8_0>(w, rows, cols, x, n, out, out_stride) }
}

// ---- Q4_0x4 and Q5_0x4 -----------------------------------------------------

/// A pair of tokens' block, pre-arranged for smmla: four chunk vectors of
/// [token a 8 elements | token b 8 elements], the pair's scales as
/// [da, db, da, db], and 8 * (da * sum qa, db * sum qb, ...) for removing the
/// Q4_0 offset of 8 after an unsigned multiply.
#[repr(C)]
struct TokenPairBlock {
    b: [int8x16_t; 4],
    scales: float32x4_t,
    offset: float32x4_t,
}
const _: () = assert!(size_of::<TokenPairBlock>() == 96);

// The prepared buffers are the caller's (malloc alignment, 16 bytes), but
// they are read and written through vector loads and stores of the fields'
// addresses, which need no alignment.

#[inline(always)]
unsafe fn pair_b(pair: *const TokenPairBlock) -> [int8x16_t; 4] {
    // SAFETY: one prepared pair block.
    unsafe {
        let b = addr_of!((*pair).b).cast::<i8>();
        [
            vld1q_s8(b),
            vld1q_s8(b.add(16)),
            vld1q_s8(b.add(32)),
            vld1q_s8(b.add(48)),
        ]
    }
}

pub unsafe extern "C" fn prepared_bytes_q4_0x4_i8mm(n: usize, blocks: usize) -> usize {
    (n / 2) * blocks * size_of::<TokenPairBlock>() + n * blocks * size_of::<BlockQ8_0>()
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn prepare_q4_0x4_i8mm(x_raw: *const c_void, n: usize, blocks: usize, out_raw: *mut c_void) {
    let x = x_raw.cast::<BlockQ8_0>();
    let prepared = out_raw.cast::<TokenPairBlock>();
    let pairs = n / 2;
    // SAFETY: n * blocks activation blocks; prepared_bytes_q4_0x4_i8mm(n, blocks) output bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(x, prepared.add(pairs * blocks).cast::<BlockQ8_0>(), n * blocks);
        for p in 0..pairs {
            let ta = x.add(2 * p * blocks);
            let tb = ta.add(blocks);
            for blk in 0..blocks {
                let out = prepared.add(p * blocks + blk);
                let (a, b) = (ta.add(blk), tb.add(blk));
                let zipped = zip_tokens((*a).qs.as_ptr(), (*b).qs.as_ptr());
                let ob = addr_of!((*out).b).cast::<i8>().cast_mut();
                for (k, &v) in zipped.iter().enumerate() {
                    vst1q_s8(ob.add(16 * k), v);
                }
                let scales = token_scales((*a).d, (*b).d);
                let qa = (*a).qs.as_ptr();
                let qb = (*b).qs.as_ptr();
                let sum_a = (vaddlvq_s8(vld1q_s8(qa)) as i32 + vaddlvq_s8(vld1q_s8(qa.add(16))) as i32) as f32;
                let sum_b = (vaddlvq_s8(vld1q_s8(qb)) as i32 + vaddlvq_s8(vld1q_s8(qb.add(16))) as i32) as f32;
                let sums = vset_lane_f32::<1>(sum_b, vdup_n_f32(sum_a));
                let offset = vmulq_n_f32(vmulq_f32(scales, vcombine_f32(sums, sums)), 8.0);
                vst1q_f32(addr_of!((*out).scales).cast::<f32>().cast_mut(), scales);
                vst1q_f32(addr_of!((*out).offset).cast::<f32>().cast_mut(), offset);
            }
        }
    }
}

/// The four-row interleaved 32-element formats: their unsigned chunk vectors
/// a[rp][c] (chunk c of rows 2rp, 2rp+1; Q4_0x4: nibbles 0..15, Q5_0x4:
/// 5-bit values 0..31) and the offset the activation sums must remove.
trait X4Block {
    const OFFSET: f32;
    const MATVEC: Matvec;
    unsafe fn unpack(wb: *const Self) -> [[uint8x16_t; 4]; 2];
    unsafe fn d(wb: *const Self) -> *const u16;
}

impl X4Block for BlockQ4_0x4 {
    const OFFSET: f32 = 8.0;
    const MATVEC: Matvec = matvec_q4_0x4_dotprod;
    #[inline(always)]
    unsafe fn unpack(wb: *const BlockQ4_0x4) -> [[uint8x16_t; 4]; 2] {
        // SAFETY: one block.
        unsafe {
            let low_mask = vdupq_n_u8(0x0F);
            let mut a = [[vdupq_n_u8(0); 4]; 2];
            for (rp, ar) in a.iter_mut().enumerate() {
                let v0 = vld1q_u8((*wb).qs.as_ptr().add(32 * rp));
                let v1 = vld1q_u8((*wb).qs.as_ptr().add(32 * rp + 16));
                ar[0] = vandq_u8(v0, low_mask); // chunk 0
                ar[1] = vandq_u8(v1, low_mask); // chunk 1
                ar[2] = vshrq_n_u8::<4>(v0); // chunk 2
                ar[3] = vshrq_n_u8::<4>(v1); // chunk 3
            }
            a
        }
    }
    #[inline(always)]
    unsafe fn d(wb: *const BlockQ4_0x4) -> *const u16 {
        // SAFETY: one block.
        unsafe { (*wb).d.as_ptr() }
    }
}

impl X4Block for BlockQ5_0x4 {
    const OFFSET: f32 = 16.0;
    const MATVEC: Matvec = matvec_q5_0x4_dotprod;
    #[inline(always)]
    unsafe fn unpack(wb: *const BlockQ5_0x4) -> [[uint8x16_t; 4]; 2] {
        // SAFETY: one block.
        unsafe {
            let u = nc::unpack_q5_0x4_u8(wb);
            let mut a = [[vdupq_n_u8(0); 4]; 2];
            for (rp, ar) in a.iter_mut().enumerate() {
                ar[0] = u[2 * rp][0];
                ar[1] = u[2 * rp + 1][0];
                ar[2] = u[2 * rp][1];
                ar[3] = u[2 * rp + 1][1];
            }
            a
        }
    }
    #[inline(always)]
    unsafe fn d(wb: *const BlockQ5_0x4) -> *const u16 {
        // SAFETY: one block.
        unsafe { (*wb).d.as_ptr() }
    }
}

/// 4 packed rows x (2 * PAIRS) tokens. Weights stay unsigned; the offset is
/// removed afterwards: sum((q - o) x) = sum(q x) - o sum(x). pair.offset holds
/// 8 * scales * sum(x), so a format with offset o scales it by o / 8.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn tile_x4<const PAIRS: usize, B: X4Block>(
    group: *const B,
    blocks: usize,
    pair_blocks: *const TokenPairBlock,
    out: *mut f32,
    out_stride: usize,
) {
    let offset_scale = B::OFFSET / 8.0;
    // SAFETY: the group's blocks, PAIRS token pairs' prepared blocks, the tile's outputs.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); PAIRS]; 2];
        for blk in 0..blocks {
            let wb = group.add(blk);
            let a = B::unpack(wb);
            let d = cvt_f32_f16(vld1_u16(B::d(wb)));
            let rs = [vzip1q_f32(d, d), vzip2q_f32(d, d)]; // [d0 d0 d1 d1], [d2 d2 d3 d3]
            for tp in 0..PAIRS {
                let pair = pair_blocks.add(tp * blocks + blk);
                let b = pair_b(pair);
                let scales = vld1q_f32(addr_of!((*pair).scales).cast());
                let offset = vld1q_f32(addr_of!((*pair).offset).cast());
                let sums = usmmla4x2(&a[0], &a[1], &b);
                for (rp, sum) in [sums.0, sums.1].into_iter().enumerate() {
                    let scaled = vmulq_f32(rs[rp], scales);
                    acc[rp][tp] = vfmaq_f32(acc[rp][tp], vcvtq_f32_s32(sum), scaled);
                    acc[rp][tp] = vfmsq_f32(acc[rp][tp], vmulq_n_f32(rs[rp], offset_scale), offset);
                }
            }
        }
        store_tile::<PAIRS>(&acc, out, out_stride);
    }
}

#[inline(always)]
unsafe fn matmul_x4_i8mm<B: X4Block>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let weights = w.cast::<B>();
    let blocks = cols / BLOCK_SIZE;
    let pairs = x.cast::<TokenPairBlock>();
    // SAFETY: the prepared buffer holds the pairs, then the raw rows.
    let activations = unsafe { pairs.add((n / 2) * blocks) }.cast::<BlockQ8_0>();
    // Blocked so that a band of row groups and one token tile both stay in L1:
    // for each band, every token tile is run against every group in the band.
    let groups = rows / 4;
    let mut g0 = 0;
    while g0 < groups {
        let g1 = groups.min(g0 + GROUP_BAND);
        let mut t = 0;
        // SAFETY: the caller's shapes; i8mm per the module's contract.
        unsafe {
            while t + 8 <= n {
                for g in g0..g1 {
                    tile_x4::<4, B>(
                        weights.add(g * blocks),
                        blocks,
                        pairs.add((t / 2) * blocks),
                        out.add(t * out_stride + 4 * g),
                        out_stride,
                    );
                }
                t += 8;
            }
            while t + 4 <= n {
                for g in g0..g1 {
                    tile_x4::<2, B>(
                        weights.add(g * blocks),
                        blocks,
                        pairs.add((t / 2) * blocks),
                        out.add(t * out_stride + 4 * g),
                        out_stride,
                    );
                }
                t += 4;
            }
            while t < n {
                for g in g0..g1 {
                    (B::MATVEC)(
                        weights.add(g * blocks).cast(),
                        4,
                        cols,
                        activations.add(t * blocks).cast(),
                        out.add(t * out_stride + 4 * g),
                    );
                }
                t += 1;
            }
        }
        g0 += GROUP_BAND;
    }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q4_0x4_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { matmul_x4_i8mm::<BlockQ4_0x4>(w, rows, cols, x, n, out, out_stride) }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q5_0x4_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { matmul_x4_i8mm::<BlockQ5_0x4>(w, rows, cols, x, n, out, out_stride) }
}

// ---- 256-element formats: TQ2_0x4, Q4_Kx4, Q6_Kx4 ------------------------------

/// A pair of tokens' 256-element block for the smmla tiles: 32 chunk vectors
/// of [token a 8 elements | token b 8 elements], the pair's scales
/// [da db da db], and each token's sums per 16 elements.
#[repr(C)]
struct KTokenPairBlock {
    b: [int8x16_t; 32],
    scales: float32x4_t,
    bsums: [[int16x8_t; 2]; 2], // [token][0: sub-blocks 0-7, 1: 8-15]
}
const _: () = assert!(size_of::<KTokenPairBlock>() == 592);

#[inline(always)]
unsafe fn k_pair_b(pair: *const KTokenPairBlock, first: usize) -> *const i8 {
    // SAFETY: one prepared pair block.
    unsafe { addr_of!((*pair).b).cast::<i8>().add(16 * first) }
}

#[inline(always)]
unsafe fn k_pair_scales(pair: *const KTokenPairBlock) -> float32x4_t {
    // SAFETY: one prepared pair block.
    unsafe { vld1q_f32(addr_of!((*pair).scales).cast()) }
}

/// bsums[token][half] of a prepared pair block.
#[inline(always)]
unsafe fn k_pair_bsums(pair: *const KTokenPairBlock, token: usize, half: usize) -> int16x8_t {
    // SAFETY: one prepared pair block.
    unsafe { vld1q_s16(addr_of!((*pair).bsums).cast::<i16>().add(16 * token + 8 * half)) }
}

/// [sum over token a, sum over token b, same, same] of a pair's 16-element sums.
#[inline(always)]
unsafe fn pair_totals(pair: *const KTokenPairBlock) -> int32x4_t {
    // SAFETY: one prepared pair block.
    unsafe {
        let a = vaddlvq_s16(vaddq_s16(k_pair_bsums(pair, 0, 0), k_pair_bsums(pair, 0, 1)));
        let b = vaddlvq_s16(vaddq_s16(k_pair_bsums(pair, 1, 0), k_pair_bsums(pair, 1, 1)));
        let v = [a, b, a, b];
        vld1q_s32(v.as_ptr())
    }
}

#[inline(always)]
unsafe fn ternary_layer_u8<const SHIFT: i32>(packed: uint8x16_t) -> uint8x16_t {
    // SAFETY: register-only.
    unsafe {
        match SHIFT {
            0 => vandq_u8(packed, vdupq_n_u8(3)),
            2 => vandq_u8(vshrq_n_u8::<2>(packed), vdupq_n_u8(3)),
            4 => vandq_u8(vshrq_n_u8::<4>(packed), vdupq_n_u8(3)),
            _ => vshrq_n_u8::<6>(packed),
        }
    }
}

/// The 256-element grouped formats: a 4-row x (2 * PAIRS)-token tile kernel
/// and the dot-product matvec for leftover tokens.
trait KGroupBlock: Sized {
    const MATVEC: Matvec;
    unsafe fn tile<const PAIRS: usize>(
        group: *const Self,
        blocks: usize,
        pair_blocks: *const KTokenPairBlock,
        out: *mut f32,
        out_stride: usize,
    );
}

impl KGroupBlock for BlockTQ2_0x4 {
    const MATVEC: Matvec = matvec_tq2_0x4_dotprod;
    #[inline(always)]
    unsafe fn tile<const PAIRS: usize>(
        group: *const Self,
        blocks: usize,
        pair_blocks: *const KTokenPairBlock,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: the caller's shapes.
        unsafe { ternary_tile::<PAIRS>(group, blocks, pair_blocks, out, out_stride) }
    }
}

impl KGroupBlock for BlockQ4_Kx4 {
    const MATVEC: Matvec = matvec_q4_kx4_dotprod;
    #[inline(always)]
    unsafe fn tile<const PAIRS: usize>(
        group: *const Self,
        blocks: usize,
        pair_blocks: *const KTokenPairBlock,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: the caller's shapes.
        unsafe { q4_k_tile::<PAIRS>(group, blocks, pair_blocks, out, out_stride) }
    }
}

impl KGroupBlock for BlockQ6_Kx4 {
    const MATVEC: Matvec = matvec_q6_kx4_dotprod;
    #[inline(always)]
    unsafe fn tile<const PAIRS: usize>(
        group: *const Self,
        blocks: usize,
        pair_blocks: *const KTokenPairBlock,
        out: *mut f32,
        out_stride: usize,
    ) {
        // SAFETY: the caller's shapes.
        unsafe { q6_k_tile::<PAIRS>(group, blocks, pair_blocks, out, out_stride) }
    }
}

/// 4 packed ternary rows x (2 * PAIRS) tokens over a whole row of blocks.
/// Weights stay 0..2; the offset of 1 is removed per block: sum((q-1) x) = sum(q x) - sum(x).
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn ternary_tile<const PAIRS: usize>(
    group: *const BlockTQ2_0x4,
    blocks: usize,
    pair_blocks: *const KTokenPairBlock,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the group's blocks, PAIRS token pairs' prepared blocks, the tile's outputs.
    unsafe {
        let mut accf = [[vdupq_n_f32(0.0); PAIRS]; 2];
        for blk in 0..blocks {
            let wb = group.add(blk);
            let mut acc = [[vdupq_n_s32(0); PAIRS]; 2];
            for v in 0..8 {
                let w0 = vld1q_u8((*wb).qs.as_ptr().add(16 * v));
                let w1 = vld1q_u8((*wb).qs.as_ptr().add(128 + 16 * v));
                let a = [
                    [
                        ternary_layer_u8::<0>(w0),
                        ternary_layer_u8::<2>(w0),
                        ternary_layer_u8::<4>(w0),
                        ternary_layer_u8::<6>(w0),
                    ],
                    [
                        ternary_layer_u8::<0>(w1),
                        ternary_layer_u8::<2>(w1),
                        ternary_layer_u8::<4>(w1),
                        ternary_layer_u8::<6>(w1),
                    ],
                ];
                for tp in 0..PAIRS {
                    let b = k_pair_b(pair_blocks.add(tp * blocks + blk), 4 * v);
                    for l in 0..4 {
                        let bl = vld1q_s8(b.add(16 * l));
                        acc[0][tp] = usmmla(acc[0][tp], a[0][l], bl);
                        acc[1][tp] = usmmla(acc[1][tp], a[1][l], bl);
                    }
                }
            }
            let d = cvt_f32_f16(vld1_u16((*wb).d.as_ptr()));
            let rs = [vzip1q_f32(d, d), vzip2q_f32(d, d)];
            for tp in 0..PAIRS {
                let pair = pair_blocks.add(tp * blocks + blk);
                let totals = pair_totals(pair);
                let scales = k_pair_scales(pair);
                for rp in 0..2 {
                    let corrected = vsubq_s32(acc[rp][tp], totals);
                    accf[rp][tp] = vfmaq_f32(accf[rp][tp], vcvtq_f32_s32(corrected), vmulq_f32(rs[rp], scales));
                }
            }
        }
        store_tile::<PAIRS>(&accf, out, out_stride);
    }
}

/// Per-pair dot of two int16x8 vectors, reduced.
#[inline(always)]
unsafe fn dot_s16x8(p: int16x8_t, q: int16x8_t) -> i32 {
    // SAFETY: register-only.
    unsafe {
        vaddvq_s32(vmlal_s16(
            vmull_s16(vget_low_s16(p), vget_low_s16(q)),
            vget_high_s16(p),
            vget_high_s16(q),
        ))
    }
}

/// A Q4_K block's eight 6-bit sub-block scales and minimums from its 12
/// scale bytes, as the bytes of two little-endian words (byte j: sub-block
/// j), decoded four at a time on 32-bit words: `q4_k_scale_min` for every j.
/// (Element by element, LLVM vectorised it into single-lane moves.)
#[inline(always)]
fn scales_mins_swar(s: &[u8; 12]) -> (u64, u64) {
    let word = |i: usize| u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]);
    let (lo, mid, hi) = (word(0), word(4), word(8));
    // j < 4: scale s[j] & 63, min s[j + 4] & 63.
    let (sc_lo, mn_lo) = (lo & 0x3F3F_3F3F, mid & 0x3F3F_3F3F);
    // j >= 4: scale (s[j + 4] & 15) | (s[j - 4] >> 6) << 4, min (s[j + 4] >> 4) | (s[j] >> 6) << 4.
    let sc_hi = (hi & 0x0F0F_0F0F) | ((lo >> 2) & 0x3030_3030);
    let mn_hi = ((hi >> 4) & 0x0F0F_0F0F) | ((mid >> 2) & 0x3030_3030);
    (
        u64::from(sc_lo) | (u64::from(sc_hi) << 32),
        u64::from(mn_lo) | (u64::from(mn_hi) << 32),
    )
}

/// 4 packed Q4_K rows x (2 * PAIRS) tokens. Sub-block scales are applied in
/// the integer domain; the per-block float step then needs only d and dmin.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q4_k_tile<const PAIRS: usize>(
    group: *const BlockQ4_Kx4,
    blocks: usize,
    pair_blocks: *const KTokenPairBlock,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the group's blocks, PAIRS token pairs' prepared blocks, the tile's outputs.
    unsafe {
        let low_mask = vdupq_n_u8(0x0F);
        let mut accf = [[vdupq_n_f32(0.0); PAIRS]; 2];
        for blk in 0..blocks {
            let wb = &*group.add(blk);
            let scales_mins = [
                scales_mins_swar(&wb.scales[0]),
                scales_mins_swar(&wb.scales[1]),
                scales_mins_swar(&wb.scales[2]),
                scales_mins_swar(&wb.scales[3]),
            ];
            let scale_of = |r: usize, sb: usize| ((scales_mins[r].0 >> (8 * sb)) & 0xFF) as i32;
            let mut acc = [[vdupq_n_s32(0); PAIRS]; 2];
            for sb in 0..8 {
                let mut a = [[vdupq_n_u8(0); 4]; 2];
                let mut scale = [vdupq_n_s32(0); 2];
                for rp in 0..2 {
                    let v0 = vld1q_u8(wb.qs.as_ptr().add(256 * rp + 32 * sb));
                    let v1 = vld1q_u8(wb.qs.as_ptr().add(256 * rp + 32 * sb + 16));
                    a[rp] = [
                        vandq_u8(v0, low_mask),
                        vandq_u8(v1, low_mask),
                        vshrq_n_u8::<4>(v0),
                        vshrq_n_u8::<4>(v1),
                    ];
                    let (s0, s1) = (scale_of(2 * rp, sb), scale_of(2 * rp + 1, sb));
                    scale[rp] = vcombine_s32(vdup_n_s32(s0), vdup_n_s32(s1));
                }
                for tp in 0..PAIRS {
                    let b = k_pair_b(pair_blocks.add(tp * blocks + blk), 4 * sb);
                    let bv = [
                        vld1q_s8(b),
                        vld1q_s8(b.add(16)),
                        vld1q_s8(b.add(32)),
                        vld1q_s8(b.add(48)),
                    ];
                    let sums = usmmla4x2(&a[0], &a[1], &bv);
                    for (rp, sum) in [sums.0, sums.1].into_iter().enumerate() {
                        acc[rp][tp] = vmlaq_s32(acc[rp][tp], sum, scale[rp]);
                    }
                }
            }
            let d = cvt_f32_f16(vld1_u16(wb.d.as_ptr()));
            let dmin = cvt_f32_f16(vld1_u16(wb.dmin.as_ptr()));
            let rs = [vzip1q_f32(d, d), vzip2q_f32(d, d)];
            let rmin = [vzip1q_f32(dmin, dmin), vzip2q_f32(dmin, dmin)];
            for tp in 0..PAIRS {
                let pair = pair_blocks.add(tp * blocks + blk);
                let scales = k_pair_scales(pair);
                // Sums per sub-block of 32 for each token, as int16x8.
                let bsum32 = [
                    vpaddq_s16(k_pair_bsums(pair, 0, 0), k_pair_bsums(pair, 0, 1)),
                    vpaddq_s16(k_pair_bsums(pair, 1, 0), k_pair_bsums(pair, 1, 1)),
                ];
                for rp in 0..2 {
                    // offsets lanes (r0 ta, r0 tb, r1 ta, r1 tb) = sum over sub-blocks of min * bsum32
                    let m0 = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(scales_mins[2 * rp].1)));
                    let m1 = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(scales_mins[2 * rp + 1].1)));
                    let o = [
                        dot_s16x8(m0, bsum32[0]),
                        dot_s16x8(m0, bsum32[1]),
                        dot_s16x8(m1, bsum32[0]),
                        dot_s16x8(m1, bsum32[1]),
                    ];
                    let offsets = vld1q_s32(o.as_ptr());
                    accf[rp][tp] = vfmaq_f32(accf[rp][tp], vcvtq_f32_s32(acc[rp][tp]), vmulq_f32(rs[rp], scales));
                    accf[rp][tp] = vfmsq_f32(accf[rp][tp], vcvtq_f32_s32(offsets), vmulq_f32(rmin[rp], scales));
                }
            }
        }
        store_tile::<PAIRS>(&accf, out, out_stride);
    }
}

/// 4 packed Q6_K rows x (2 * PAIRS) tokens. Values are 0..63 with the offset
/// of 32 still in; it is removed per block via the activation sums.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q6_k_tile<const PAIRS: usize>(
    group: *const BlockQ6_Kx4,
    blocks: usize,
    pair_blocks: *const KTokenPairBlock,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the group's blocks, PAIRS token pairs' prepared blocks, the tile's outputs.
    unsafe {
        let mut accf = [[vdupq_n_f32(0.0); PAIRS]; 2];
        for blk in 0..blocks {
            let wb = &*group.add(blk);
            let mut acc = [[vdupq_n_s32(0); PAIRS]; 2];
            for grp in 0..4 {
                let a = [
                    unpack_q6_kx4_group(wb.low[0][grp].as_ptr(), wb.high[0][grp].as_ptr()),
                    unpack_q6_kx4_group(wb.low[1][grp].as_ptr(), wb.high[1][grp].as_ptr()),
                ];
                for j in 0..4 {
                    let sb = 4 * grp + j;
                    let s = |r: usize| wb.scales[r][sb] as i32;
                    let sc = [[s(0), s(0), s(1), s(1)], [s(2), s(2), s(3), s(3)]];
                    let scale = [vld1q_s32(sc[0].as_ptr()), vld1q_s32(sc[1].as_ptr())];
                    for tp in 0..PAIRS {
                        let b = k_pair_b(pair_blocks.add(tp * blocks + blk), 8 * grp + 2 * j);
                        let (b0, b1) = (vld1q_s8(b), vld1q_s8(b.add(16)));
                        let sums = usmmla2x2([a[0][2 * j], a[0][2 * j + 1]], [a[1][2 * j], a[1][2 * j + 1]], [b0, b1]);
                        for (rp, sum) in [sums.0, sums.1].into_iter().enumerate() {
                            acc[rp][tp] = vmlaq_s32(acc[rp][tp], sum, scale[rp]);
                        }
                    }
                }
            }
            let d = cvt_f32_f16(vld1_u16(wb.d.as_ptr()));
            let rs = [vzip1q_f32(d, d), vzip2q_f32(d, d)];
            for tp in 0..PAIRS {
                let pair = pair_blocks.add(tp * blocks + blk);
                let scales = k_pair_scales(pair);
                // correction lanes = 32 * sum over sub-blocks of scale * bsum16, per (row, token)
                let dot = |r: usize, t: usize| {
                    let s0 = vmovl_s8(vld1_s8(wb.scales[r].as_ptr()));
                    let s1 = vmovl_s8(vld1_s8(wb.scales[r].as_ptr().add(8)));
                    let (h0, h1) = (k_pair_bsums(pair, t, 0), k_pair_bsums(pair, t, 1));
                    let mut v = vmull_s16(vget_low_s16(s0), vget_low_s16(h0));
                    v = vmlal_s16(v, vget_high_s16(s0), vget_high_s16(h0));
                    v = vmlal_s16(v, vget_low_s16(s1), vget_low_s16(h1));
                    v = vmlal_s16(v, vget_high_s16(s1), vget_high_s16(h1));
                    vaddvq_s32(v)
                };
                for rp in 0..2 {
                    let c = [dot(2 * rp, 0), dot(2 * rp, 1), dot(2 * rp + 1, 0), dot(2 * rp + 1, 1)];
                    let correction = vld1q_s32(c.as_ptr());
                    let corrected = vsubq_s32(acc[rp][tp], vshlq_n_s32::<5>(correction));
                    accf[rp][tp] = vfmaq_f32(accf[rp][tp], vcvtq_f32_s32(corrected), vmulq_f32(rs[rp], scales));
                }
            }
        }
        store_tile::<PAIRS>(&accf, out, out_stride);
    }
}

#[inline(always)]
unsafe fn grouped_k_matmul<B: KGroupBlock>(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let weights = w.cast::<B>();
    let blocks = cols / SUPER_BLOCK_SIZE;
    let pairs = x.cast::<KTokenPairBlock>();
    // SAFETY: the prepared buffer holds the pairs, then the raw rows.
    let activations = unsafe { pairs.add((n / 2) * blocks) }.cast::<BlockQ8_K>();
    let groups = rows / 4;
    let mut g0 = 0;
    while g0 < groups {
        let g1 = groups.min(g0 + GROUP_BAND);
        let mut t = 0;
        // SAFETY: the caller's shapes; i8mm per the module's contract.
        unsafe {
            while t + 8 <= n {
                for g in g0..g1 {
                    B::tile::<4>(
                        weights.add(g * blocks),
                        blocks,
                        pairs.add((t / 2) * blocks),
                        out.add(t * out_stride + 4 * g),
                        out_stride,
                    );
                }
                t += 8;
            }
            while t + 4 <= n {
                for g in g0..g1 {
                    B::tile::<2>(
                        weights.add(g * blocks),
                        blocks,
                        pairs.add((t / 2) * blocks),
                        out.add(t * out_stride + 4 * g),
                        out_stride,
                    );
                }
                t += 4;
            }
            while t < n {
                for g in g0..g1 {
                    (B::MATVEC)(
                        weights.add(g * blocks).cast(),
                        4,
                        cols,
                        activations.add(t * blocks).cast(),
                        out.add(t * out_stride + 4 * g),
                    );
                }
                t += 1;
            }
        }
        g0 += GROUP_BAND;
    }
}

pub unsafe extern "C" fn prepared_bytes_k_i8mm(n: usize, blocks: usize) -> usize {
    (n / 2) * blocks * size_of::<KTokenPairBlock>() + n * blocks * size_of::<BlockQ8_K>()
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn prepare_k_i8mm(x_raw: *const c_void, n: usize, blocks: usize, out_raw: *mut c_void) {
    let x = x_raw.cast::<BlockQ8_K>();
    let prepared = out_raw.cast::<KTokenPairBlock>();
    let pairs = n / 2;
    // SAFETY: n * blocks activation blocks; prepared_bytes_k_i8mm(n, blocks) output bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(x, prepared.add(pairs * blocks).cast::<BlockQ8_K>(), n * blocks);
        for p in 0..pairs {
            let ta = x.add(2 * p * blocks);
            let tb = ta.add(blocks);
            for blk in 0..blocks {
                let out = prepared.add(p * blocks + blk);
                let (a, b) = (ta.add(blk), tb.add(blk));
                let ob = addr_of!((*out).b).cast::<i8>().cast_mut();
                for c in 0..32 {
                    vst1q_s8(
                        ob.add(16 * c),
                        vcombine_s8(
                            vld1_s8((*a).qs.as_ptr().add(8 * c)),
                            vld1_s8((*b).qs.as_ptr().add(8 * c)),
                        ),
                    );
                }
                let d = vset_lane_f32::<1>((*b).d, vdup_n_f32((*a).d));
                vst1q_f32(addr_of!((*out).scales).cast::<f32>().cast_mut(), vcombine_f32(d, d));
                let bs = addr_of!((*out).bsums).cast::<i16>().cast_mut();
                vst1q_s16(bs, vld1q_s16((*a).bsums.as_ptr()));
                vst1q_s16(bs.add(8), vld1q_s16((*a).bsums.as_ptr().add(8)));
                vst1q_s16(bs.add(16), vld1q_s16((*b).bsums.as_ptr()));
                vst1q_s16(bs.add(24), vld1q_s16((*b).bsums.as_ptr().add(8)));
            }
        }
    }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_tq2_0x4_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { grouped_k_matmul::<BlockTQ2_0x4>(w, rows, cols, x, n, out, out_stride) }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q4_kx4_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { grouped_k_matmul::<BlockQ4_Kx4>(w, rows, cols, x, n, out, out_stride) }
}

// ---- Q4_K rows in place ----------------------------------------------------

/// 4 plain (not repacked) Q4_K rows x (2 * PAIRS) tokens: the smmla work of
/// `q4_k_tile`, with each row pair's chunk vectors zipped from the rows'
/// bytes, and per block the dot-product kernel's float step
/// (`q4_k_block_value`: x.d * fma(d, weighted, -dmin * offsets), summed over
/// the blocks in order). The integer sums are exact in any order, so every
/// output is bit-identical to `matmul_q4_k_dotprod`'s.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q4_k_plain_tile<const PAIRS: usize>(
    w: *const BlockQ4_K,
    blocks: usize,
    pair_blocks: *const KTokenPairBlock,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: 4 rows of `blocks` blocks from w, PAIRS token pairs' prepared blocks, the tile's outputs.
    unsafe {
        let low_mask = vdupq_n_u8(0x0F);
        let mut accf = [[vdupq_n_f32(0.0); PAIRS]; 2];
        for blk in 0..blocks {
            let wb: [&BlockQ4_K; 4] = core::array::from_fn(|r| &*w.add(r * blocks + blk));
            let scales_mins: [(u64, u64); 4] = core::array::from_fn(|r| scales_mins_swar(&wb[r].scales));
            let scale_of = |r: usize, sb: usize| ((scales_mins[r].0 >> (8 * sb)) & 0xFF) as i32;
            let mut acc = [[vdupq_n_s32(0); PAIRS]; 2];
            for j in 0..4 {
                // Bytes 32j.. of each row: low nibbles sub-block 2j, high nibbles 2j + 1.
                // z[rp][c]: [row 2rp chunk c | row 2rp+1 chunk c] of those bytes.
                let mut z = [[vdupq_n_u8(0); 4]; 2];
                for (rp, zr) in z.iter_mut().enumerate() {
                    let qa = wb[2 * rp].qs.as_ptr().add(32 * j);
                    let qb = wb[2 * rp + 1].qs.as_ptr().add(32 * j);
                    let (a0, a1) = (
                        vreinterpretq_u64_u8(vld1q_u8(qa)),
                        vreinterpretq_u64_u8(vld1q_u8(qa.add(16))),
                    );
                    let (b0, b1) = (
                        vreinterpretq_u64_u8(vld1q_u8(qb)),
                        vreinterpretq_u64_u8(vld1q_u8(qb.add(16))),
                    );
                    *zr = [
                        vreinterpretq_u8_u64(vzip1q_u64(a0, b0)),
                        vreinterpretq_u8_u64(vzip2q_u64(a0, b0)),
                        vreinterpretq_u8_u64(vzip1q_u64(a1, b1)),
                        vreinterpretq_u8_u64(vzip2q_u64(a1, b1)),
                    ];
                }
                for high in 0..2 {
                    let sb = 2 * j + high;
                    let a: [[uint8x16_t; 4]; 2] = core::array::from_fn(|rp| {
                        core::array::from_fn(|c| {
                            if high == 0 {
                                vandq_u8(z[rp][c], low_mask)
                            } else {
                                vshrq_n_u8::<4>(z[rp][c])
                            }
                        })
                    });
                    let scale = [
                        vcombine_s32(vdup_n_s32(scale_of(0, sb)), vdup_n_s32(scale_of(1, sb))),
                        vcombine_s32(vdup_n_s32(scale_of(2, sb)), vdup_n_s32(scale_of(3, sb))),
                    ];
                    for tp in 0..PAIRS {
                        let b = k_pair_b(pair_blocks.add(tp * blocks + blk), 4 * sb);
                        let bv = [
                            vld1q_s8(b),
                            vld1q_s8(b.add(16)),
                            vld1q_s8(b.add(32)),
                            vld1q_s8(b.add(48)),
                        ];
                        let sums = usmmla4x2(&a[0], &a[1], &bv);
                        for (rp, sum) in [sums.0, sums.1].into_iter().enumerate() {
                            acc[rp][tp] = vmlaq_s32(acc[rp][tp], sum, scale[rp]);
                        }
                    }
                }
            }
            let d: [f32; 4] = core::array::from_fn(|r| half_to_f32(wb[r].d));
            let dmin: [f32; 4] = core::array::from_fn(|r| half_to_f32(wb[r].dmin));
            let rd = [
                vld1q_f32([d[0], d[0], d[1], d[1]].as_ptr()),
                vld1q_f32([d[2], d[2], d[3], d[3]].as_ptr()),
            ];
            // -dmin, as neg_mul's (-a) * b
            let rmin = [
                vld1q_f32([-dmin[0], -dmin[0], -dmin[1], -dmin[1]].as_ptr()),
                vld1q_f32([-dmin[2], -dmin[2], -dmin[3], -dmin[3]].as_ptr()),
            ];
            for tp in 0..PAIRS {
                let pair = pair_blocks.add(tp * blocks + blk);
                let scales = k_pair_scales(pair);
                let bsum32 = [
                    vpaddq_s16(k_pair_bsums(pair, 0, 0), k_pair_bsums(pair, 0, 1)),
                    vpaddq_s16(k_pair_bsums(pair, 1, 0), k_pair_bsums(pair, 1, 1)),
                ];
                for rp in 0..2 {
                    let m0 = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(scales_mins[2 * rp].1)));
                    let m1 = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(scales_mins[2 * rp + 1].1)));
                    let o = [
                        dot_s16x8(m0, bsum32[0]),
                        dot_s16x8(m0, bsum32[1]),
                        dot_s16x8(m1, bsum32[0]),
                        dot_s16x8(m1, bsum32[1]),
                    ];
                    let offsets = vcvtq_f32_s32(vld1q_s32(o.as_ptr()));
                    let inner = vfmaq_f32(vmulq_f32(rmin[rp], offsets), rd[rp], vcvtq_f32_s32(acc[rp][tp]));
                    accf[rp][tp] = vaddq_f32(accf[rp][tp], vmulq_f32(scales, inner));
                }
            }
        }
        store_tile::<PAIRS>(&accf, out, out_stride);
    }
}

/// Q4_K rows as stored (Qwen4's experts, used in place from the mapping):
/// tiles of 4 rows by 8, 4 or 2 tokens; the rows and tokens left over take the
/// dot-product kernels. Bit-identical to `matmul_q4_k_dotprod`.
#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q4_k_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let weights = w.cast::<BlockQ4_K>();
    let blocks = cols / SUPER_BLOCK_SIZE;
    let pairs = x.cast::<KTokenPairBlock>();
    // SAFETY: the prepared buffer holds the pairs, then the raw rows.
    let activations = unsafe { pairs.add((n / 2) * blocks) }.cast::<BlockQ8_K>();
    let groups = rows / 4;
    let mut g0 = 0;
    // SAFETY: the caller's shapes; i8mm per the module's contract.
    unsafe {
        while g0 < groups {
            let g1 = groups.min(g0 + GROUP_BAND);
            let mut t = 0;
            while t + 8 <= n {
                for g in g0..g1 {
                    q4_k_plain_tile::<4>(
                        weights.add(4 * g * blocks),
                        blocks,
                        pairs.add((t / 2) * blocks),
                        out.add(t * out_stride + 4 * g),
                        out_stride,
                    );
                }
                t += 8;
            }
            if t + 4 <= n {
                for g in g0..g1 {
                    q4_k_plain_tile::<2>(
                        weights.add(4 * g * blocks),
                        blocks,
                        pairs.add((t / 2) * blocks),
                        out.add(t * out_stride + 4 * g),
                        out_stride,
                    );
                }
                t += 4;
            }
            if t + 2 <= n {
                for g in g0..g1 {
                    q4_k_plain_tile::<1>(
                        weights.add(4 * g * blocks),
                        blocks,
                        pairs.add((t / 2) * blocks),
                        out.add(t * out_stride + 4 * g),
                        out_stride,
                    );
                }
                t += 2;
            }
            if t < n {
                for g in g0..g1 {
                    matvec_q4_k_dotprod(
                        weights.add(4 * g * blocks).cast(),
                        4,
                        cols,
                        activations.add(t * blocks).cast(),
                        out.add(t * out_stride + 4 * g),
                    );
                }
            }
            g0 += GROUP_BAND;
        }
        if rows % 4 != 0 {
            let r = 4 * groups;
            matmul_q4_k_dotprod(
                weights.add(r * blocks).cast(),
                rows - r,
                cols,
                activations.cast(),
                n,
                out.add(r),
                out_stride,
            );
        }
    }
}

#[target_feature(enable = "dotprod,i8mm")]
pub unsafe extern "C" fn matmul_q6_kx4_i8mm(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { grouped_k_matmul::<BlockQ6_Kx4>(w, rows, cols, x, n, out, out_stride) }
}

#[cfg(test)]
mod tests {
    use super::scales_mins_swar;
    use crate::quant::q4_k_scale_min;

    #[test]
    fn swar_scales_and_mins_match_the_scalar_decode() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..10_000 {
            let mut s = [0u8; 12];
            for b in s.iter_mut() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (state >> 56) as u8;
            }
            let (sc, mn) = scales_mins_swar(&s);
            for j in 0..8 {
                let (want_sc, want_mn) = q4_k_scale_min(&s, j);
                assert_eq!(((sc >> (8 * j)) & 0xFF) as u8, want_sc, "scale {j} of {s:?}");
                assert_eq!(((mn >> (8 * j)) & 0xFF) as u8, want_mn, "min {j} of {s:?}");
            }
        }
    }
}
