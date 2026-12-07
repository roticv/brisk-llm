//! Baseline NEON (ARMv8.0) kernels: these run on the Raspberry Pi 4's
//! Cortex-A72, which has no 8-bit dot-product instruction, so the products are
//! widened to 16 bits and summed pairwise.

use std::arch::aarch64::*;
use std::ffi::c_void;

use crate::arch::{half4_to_float4, opaque};
use crate::neon_common::{
    self as nc, Dot16, DotBlock, DotRows, Q4_0, Q4K, Q5_0, Q5K, Q8_0, TERNARY_TOKENS, UnpackK, WIDE_TOKENS,
};
use crate::{BLOCK_SIZE, BlockQ4_1, BlockQ6_K, BlockQ8_0, BlockQ8_K, BlockTQ2_0, BlockTQ2_0x16, SUPER_BLOCK_SIZE};

/// The four products summed into each 16-bit lane are at most 8 * 127 each
/// (Q4_0 weights lie in [-8, 7]), so they cannot overflow before widening.
pub struct Mull;

impl DotBlock for Mull {
    const OPAQUE: bool = true;
    #[inline(always)]
    unsafe fn dot_block(w_low: int8x16_t, w_high: int8x16_t, x: *const BlockQ8_0) -> int32x4_t {
        // SAFETY: register-only, then as `dot_block_raw`.
        unsafe { Self::dot_block_raw(opaque(w_low), opaque(w_high), x) }
    }
    #[inline(always)]
    unsafe fn dot_block_raw(w_low: int8x16_t, w_high: int8x16_t, x: *const BlockQ8_0) -> int32x4_t {
        // SAFETY: one activation block.
        unsafe {
            let x_low = vld1q_s8((*x).qs.as_ptr());
            let x_high = vld1q_s8((*x).qs.as_ptr().add(16));
            let mut p = vmull_s8(vget_low_s8(w_low), vget_low_s8(x_low));
            p = vmlal_s8(p, vget_high_s8(w_low), vget_high_s8(x_low));
            p = vmlal_s8(p, vget_low_s8(w_high), vget_low_s8(x_high));
            p = vmlal_s8(p, vget_high_s8(w_high), vget_high_s8(x_high));
            vpaddlq_s16(p)
        }
    }
}

/// For 8-bit weights four products per 16-bit lane would overflow (4 * 127 * 127),
/// but two fit (2 * 127 * 127 = 32258; weights and activations are both within
/// +-127), so the block is two pairwise accumulations widened once each.
pub struct MullWide;

impl DotBlock for MullWide {
    const OPAQUE: bool = true;
    #[inline(always)]
    unsafe fn dot_block(w_low: int8x16_t, w_high: int8x16_t, x: *const BlockQ8_0) -> int32x4_t {
        // SAFETY: register-only, then as `dot_block_raw`.
        unsafe { Self::dot_block_raw(opaque(w_low), opaque(w_high), x) }
    }
    #[inline(always)]
    unsafe fn dot_block_raw(w_low: int8x16_t, w_high: int8x16_t, x: *const BlockQ8_0) -> int32x4_t {
        // SAFETY: one activation block.
        unsafe {
            let x_low = vld1q_s8((*x).qs.as_ptr());
            let x_high = vld1q_s8((*x).qs.as_ptr().add(16));
            let p0 = vmlal_s8(
                vmull_s8(vget_low_s8(w_low), vget_low_s8(x_low)),
                vget_high_s8(w_low),
                vget_high_s8(x_low),
            );
            let p1 = vmlal_s8(
                vmull_s8(vget_low_s8(w_high), vget_low_s8(x_high)),
                vget_high_s8(w_high),
                vget_high_s8(x_high),
            );
            vpadalq_s16(vpaddlq_s16(p0), p1)
        }
    }
}

pub struct Mull16;

impl Dot16 for Mull16 {
    const OPAQUE: bool = true;
    #[inline(always)]
    unsafe fn dot16(w: int8x16_t, x: int8x16_t) -> int32x4_t {
        // SAFETY: register-only.
        unsafe {
            vpaddlq_s16(vmlal_s8(
                vmull_s8(vget_low_s8(w), vget_low_s8(x)),
                vget_high_s8(w),
                vget_high_s8(x),
            ))
        }
    }
}

pub unsafe extern "C" fn matvec_q4_0_neon(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<crate::BlockQ4_0>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_any::<Q4_0, Mull>(w.add(r * blocks), x, blocks) };
    }
}

pub unsafe extern "C" fn matmul_q4_0_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_any::<Q4_0, Mull>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

pub unsafe extern "C" fn matvec_q4_1_neon(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<BlockQ4_1>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_q4_1::<Mull>(w.add(r * blocks), x, blocks) };
    }
}

pub unsafe extern "C" fn matmul_q4_1_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<BlockQ4_1>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        for t in 0..n {
            // SAFETY: the caller's shapes.
            unsafe {
                *out.add(t * out_stride + r) = nc::dot_row_q4_1::<Mull>(w.add(r * blocks), x.add(t * blocks), blocks);
            }
        }
    }
}

pub unsafe extern "C" fn matvec_q5_0_neon(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<crate::BlockQ5_0>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_any::<Q5_0, Mull>(w.add(r * blocks), x, blocks) };
    }
}

pub unsafe extern "C" fn matmul_q5_0_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_any::<Q5_0, Mull>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

pub unsafe extern "C" fn matvec_q8_0_neon(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<BlockQ8_0>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_any::<Q8_0, MullWide>(w.add(r * blocks), x, blocks) };
    }
}

pub unsafe extern "C" fn matmul_q8_0_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_any::<Q8_0, MullWide>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

/// Q4_K and Q5_K rows without a dot instruction (FLIP_NAN: see q4_k_block_value_wide).
struct K4Wide<U, const FLIP_NAN: bool>(std::marker::PhantomData<U>);

impl<U: UnpackK, const FLIP_NAN: bool> DotRows for K4Wide<U, FLIP_NAN> {
    type Block = U::Block;
    #[inline(always)]
    unsafe fn dot_rows(w: *const U::Block, xs: &[*const BlockQ8_K], n: usize, blocks: usize, out: &mut [f32]) {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_rows_k4_wide::<U, FLIP_NAN>(w, xs, n, blocks, out) }
    }
}

struct Q6KRows;

impl DotRows for Q6KRows {
    type Block = BlockQ6_K;
    #[inline(always)]
    unsafe fn dot_rows(w: *const BlockQ6_K, xs: &[*const BlockQ8_K], n: usize, blocks: usize, out: &mut [f32]) {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_rows_q6_k::<Mull16>(w, xs, n, blocks, out) }
    }
}

struct TernaryWide;

impl DotRows for TernaryWide {
    type Block = BlockTQ2_0;
    #[inline(always)]
    unsafe fn dot_rows(w: *const BlockTQ2_0, xs: &[*const BlockQ8_K], n: usize, blocks: usize, out: &mut [f32]) {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_rows_tq2_0_wide(w, xs, n, blocks, out) }
    }
}

pub unsafe extern "C" fn matvec_q5_k_neon(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, K4Wide<Q5K, false>>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

pub unsafe extern "C" fn matmul_q5_k_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<WIDE_TOKENS, K4Wide<Q5K, true>>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

pub unsafe extern "C" fn matvec_q4_k_neon(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, K4Wide<Q4K, false>>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

pub unsafe extern "C" fn matmul_q4_k_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<WIDE_TOKENS, K4Wide<Q4K, true>>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

pub unsafe extern "C" fn matvec_q6_k_neon(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, Q6KRows>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

pub unsafe extern "C" fn matmul_q6_k_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, Q6KRows>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

pub unsafe extern "C" fn matvec_tq2_0_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, TernaryWide>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

pub unsafe extern "C" fn matmul_tq2_0_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<TERNARY_TOKENS, TernaryWide>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

// ---- the lookup-table ternary kernel -------------------------------------
//
// bitnet.cpp's idea: for each column pair of the activation row, a 16-byte
// table of the nine sums w0 x0 + w1 x1 (w in -1, 0, 1), indexed by the pair's
// ternary code w0 * 3 + w1. A row group's 16 indices for a pair are one `tbl`
// away from 16 rows' partial sums, so the multiplier is never used; the bytes
// are summed in 16-bit lanes per 256-column block, then scaled. The
// activations are 7-bit so a pair's sum fits a byte (activation_bits).

/// The prepared form of one token's activation block: its scale, then the tables.
#[repr(C)]
struct PreparedBlock {
    d: f32,
    pad: [f32; 3],
    tables: [i8; 2048],
}
const _: () = assert!(std::mem::size_of::<PreparedBlock>() == 2064);

/// The tables for one activation block: 128 pairs x 16 bytes.
#[inline(always)]
fn ternary_tables(x: &BlockQ8_K, tables: &mut [i8; 2048]) {
    for (p, t) in tables.chunks_exact_mut(16).enumerate() {
        let (x0, x1) = (x.qs[2 * p] as i32, x.qs[2 * p + 1] as i32);
        let sums = [-x0 - x1, -x0, -x0 + x1, -x1, 0, x1, x0 - x1, x0, x0 + x1];
        for (v, s) in t.iter_mut().zip(sums.iter().chain(std::iter::repeat(&0))) {
            *v = *s as i8; // the C++ static_cast: wraps, though 7-bit activations never do
        }
    }
}

/// 16 rows of one block against one token's tables: the 16 sums as int32.
#[inline(always)]
unsafe fn ternary_lookup_block(qs: *const u8, tables: *const i8) -> [int32x4_t; 4] {
    // SAFETY: a block's 1024 index bytes and its 2048 table bytes.
    unsafe {
        let low_mask = vdupq_n_u8(0x0F);
        let mut lo = vdupq_n_s16(0);
        let mut hi = vdupq_n_s16(0);
        for k in 0..64 {
            // chunk k: pairs 2k (low nibbles) and 2k + 1 (high)
            let packed = vld1q_u8(qs.add(16 * k));
            let t0 = vld1q_s8(tables.add(32 * k));
            let t1 = vld1q_s8(tables.add(32 * k + 16));
            let v0 = vqtbl1q_s8(t0, vandq_u8(packed, low_mask));
            let v1 = vqtbl1q_s8(t1, vshrq_n_u8::<4>(packed));
            lo = vaddw_s8(lo, vget_low_s8(v0));
            hi = vaddw_s8(hi, vget_high_s8(v0));
            lo = vaddw_s8(lo, vget_low_s8(v1));
            hi = vaddw_s8(hi, vget_high_s8(v1));
        }
        [
            vmovl_s16(vget_low_s16(lo)),
            vmovl_s16(vget_high_s16(lo)),
            vmovl_s16(vget_low_s16(hi)),
            vmovl_s16(vget_high_s16(hi)),
        ]
    }
}

pub unsafe extern "C" fn prepared_bytes_tq2_0x16(n: usize, blocks: usize) -> usize {
    n * blocks * std::mem::size_of::<PreparedBlock>()
}

pub unsafe extern "C" fn prepare_tq2_0x16(x: *const c_void, n: usize, blocks: usize, out: *mut c_void) {
    let activations = x.cast::<BlockQ8_K>();
    let prepared = out.cast::<PreparedBlock>();
    for i in 0..n * blocks {
        // SAFETY: n * blocks activation blocks and prepared blocks (the buffer is the
        // C++ caller's allocation: malloc alignment, enough for the floats).
        unsafe {
            let p = &mut *prepared.add(i);
            p.d = (*activations.add(i)).d;
            ternary_tables(&*activations.add(i), &mut p.tables);
        }
    }
}

pub unsafe extern "C" fn matmul_tq2_0x16_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let weights = w.cast::<BlockTQ2_0x16>();
    let prepared = x.cast::<PreparedBlock>();
    let blocks = cols / SUPER_BLOCK_SIZE;
    // Per row group, the blocks outermost and the tile's tokens inner: one 1 KB
    // weight block and the tile's tables for it (2 KB per token) stay in L1
    // while the tile's sums wait in a small array. (Tables are eight times the
    // activations they stand for, so the working set, not the instruction count,
    // decides this kernel's speed on the A72.)
    const TILE: usize = 8;
    let mut t0 = 0;
    while t0 < n {
        let t1 = n.min(t0 + TILE);
        for g in 0..rows / 16 {
            // SAFETY: the caller's shapes.
            unsafe {
                let group = weights.add(g * blocks);
                let mut sums = [[vdupq_n_f32(0.0); 4]; TILE];
                for b in 0..blocks {
                    let gb = group.add(b);
                    let d = (*gb).d.as_ptr();
                    let wd = [
                        half4_to_float4(d),
                        half4_to_float4(d.add(4)),
                        half4_to_float4(d.add(8)),
                        half4_to_float4(d.add(12)),
                    ];
                    for (t, s) in (t0..t1).zip(sums.iter_mut()) {
                        let p = prepared.add(t * blocks + b);
                        let acc = ternary_lookup_block((*gb).qs.as_ptr(), (*p).tables.as_ptr());
                        let xd = vdupq_n_f32((*p).d);
                        for k in 0..4 {
                            s[k] = vfmaq_f32(s[k], vcvtq_f32_s32(acc[k]), vmulq_f32(xd, wd[k]));
                        }
                    }
                }
                for (t, s) in (t0..t1).zip(sums.iter()) {
                    let o = out.add(t * out_stride + 16 * g);
                    for (k, &v) in s.iter().enumerate() {
                        vst1q_f32(o.add(4 * k), v);
                    }
                }
            }
        }
        t0 += TILE;
    }
}

pub unsafe extern "C" fn matvec_tq2_0x16_neon(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // One token: blocks outermost so the block's 2 KB table stays in L1 while the
    // row groups' weights for that block stream past; the row sums live in `out`.
    let weights = w.cast::<BlockTQ2_0x16>();
    let prepared = x.cast::<PreparedBlock>();
    let blocks = cols / SUPER_BLOCK_SIZE;
    let groups = rows / 16;
    // SAFETY: the caller's shapes.
    unsafe {
        for g in 0..groups {
            for k in 0..4 {
                vst1q_f32(out.add(16 * g + 4 * k), vdupq_n_f32(0.0));
            }
        }
        for b in 0..blocks {
            let p = prepared.add(b);
            let xd = vdupq_n_f32((*p).d);
            for g in 0..groups {
                let block = weights.add(g * blocks + b);
                let acc = ternary_lookup_block((*block).qs.as_ptr(), (*p).tables.as_ptr());
                let o = out.add(16 * g);
                for (k, &a) in acc.iter().enumerate() {
                    let scale = vmulq_f32(xd, half4_to_float4((*block).d.as_ptr().add(4 * k)));
                    vst1q_f32(
                        o.add(4 * k),
                        vfmaq_f32(vld1q_f32(o.add(4 * k)), vcvtq_f32_s32(a), scale),
                    );
                }
            }
        }
    }
}
