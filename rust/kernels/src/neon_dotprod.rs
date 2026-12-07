//! ARMv8.2 dot-product kernels (sdot). Compiled with the dotprod target
//! feature; only called when `dispatch` has detected it.

use std::arch::aarch64::*;
use std::ffi::c_void;

use crate::arch::{cvt_f32_f16, half_to_f32, sdot};
use crate::neon_common::{
    self as nc, Dot16, Dot16Acc, DotBlock, DotRows, Q4_0, Q4K, Q5_0, Q5K, Q8_0, TERNARY_TOKENS, UnpackK,
};
use crate::quant::q4_k_scale_min;
use crate::{
    BLOCK_SIZE, BlockQ4_0x4, BlockQ4_1, BlockQ4_Kx4, BlockQ5_0x4, BlockQ6_K, BlockQ6_Kx4, BlockQ8_0, BlockQ8_K,
    BlockTQ2_0, BlockTQ2_0x4, SUPER_BLOCK_SIZE,
};

pub struct Sdot;

impl DotBlock for Sdot {
    #[inline(always)]
    unsafe fn dot_block(w_low: int8x16_t, w_high: int8x16_t, x: *const BlockQ8_0) -> int32x4_t {
        // SAFETY: one activation block; dotprod per the module's contract.
        unsafe {
            let acc = sdot(vdupq_n_s32(0), w_low, vld1q_s8((*x).qs.as_ptr()));
            sdot(acc, w_high, vld1q_s8((*x).qs.as_ptr().add(16)))
        }
    }
}

impl Dot16 for Sdot {
    #[inline(always)]
    unsafe fn dot16(w: int8x16_t, x: int8x16_t) -> int32x4_t {
        // SAFETY: dotprod per the module's contract.
        unsafe { sdot(vdupq_n_s32(0), w, x) }
    }
}

impl Dot16Acc for Sdot {
    #[inline(always)]
    unsafe fn dot16_acc(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
        // SAFETY: dotprod per the module's contract.
        unsafe { sdot(acc, w, x) }
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q4_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<crate::BlockQ4_0>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_any::<Q4_0, Sdot>(w.add(r * blocks), x, blocks) };
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_q4_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_any::<Q4_0, Sdot>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q4_1_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<BlockQ4_1>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_q4_1::<Sdot>(w.add(r * blocks), x, blocks) };
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_q4_1_dotprod(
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
                *out.add(t * out_stride + r) = nc::dot_row_q4_1::<Sdot>(w.add(r * blocks), x.add(t * blocks), blocks);
            }
        }
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q5_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<crate::BlockQ5_0>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_q5_0::<Sdot>(w.add(r * blocks), x, blocks) };
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_q5_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_any::<Q5_0, Sdot>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q8_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let blocks = cols / BLOCK_SIZE;
    let (w, x) = (w.cast::<BlockQ8_0>(), x.cast::<BlockQ8_0>());
    for r in 0..rows {
        // SAFETY: the caller's shapes.
        unsafe { *out.add(r) = nc::dot_row_q8_0::<Sdot>(w.add(r * blocks), x, blocks) };
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_q8_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_any::<Q8_0, Sdot>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

struct K4<U>(std::marker::PhantomData<U>);

impl<U: UnpackK> DotRows for K4<U> {
    type Block = U::Block;
    #[inline(always)]
    unsafe fn dot_rows(w: *const U::Block, xs: &[*const BlockQ8_K], n: usize, blocks: usize, out: &mut [f32]) {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_rows_k4::<U, Sdot>(w, xs, n, blocks, out) }
    }
}

struct Q6KRows;

impl DotRows for Q6KRows {
    type Block = BlockQ6_K;
    #[inline(always)]
    unsafe fn dot_rows(w: *const BlockQ6_K, xs: &[*const BlockQ8_K], n: usize, blocks: usize, out: &mut [f32]) {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_rows_q6_k::<Sdot>(w, xs, n, blocks, out) }
    }
}

struct Ternary;

impl DotRows for Ternary {
    type Block = BlockTQ2_0;
    #[inline(always)]
    unsafe fn dot_rows(w: *const BlockTQ2_0, xs: &[*const BlockQ8_K], n: usize, blocks: usize, out: &mut [f32]) {
        // SAFETY: the caller's shapes.
        unsafe { nc::dot_rows_tq2_0::<Sdot>(w, xs, n, blocks, out) }
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q5_k_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, K4<Q5K>>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_q5_k_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, K4<Q5K>>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q4_k_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, K4<Q4K>>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_q4_k_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, K4<Q4K>>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q6_k_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, Q6KRows>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_q6_k_dotprod(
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

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_tq2_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<4, Ternary>(w.cast(), rows, cols, x.cast(), 1, out, rows) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matmul_tq2_0_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
) {
    // SAFETY: the caller's shapes.
    unsafe { nc::matmul_k::<TERNARY_TOKENS, Ternary>(w.cast(), rows, cols, x.cast(), n, out, out_stride) }
}

// ---- four-row interleaved layouts ------------------------------------------

/// [x chunk c | x chunk c]: 8 activations duplicated, to dot two rows' chunk at once.
#[inline(always)]
pub(crate) unsafe fn chunk_dup(x: *const i8, c: usize) -> int8x16_t {
    // SAFETY: 8 activations.
    unsafe {
        let v = vld1_s8(x.add(8 * c));
        vcombine_s8(v, v)
    }
}

/// Four rows at once from a Q4_0x4/Q5_0x4 block's signed chunk vectors
/// a[k][0..1] (vector k: rows 2(k/2), 2(k/2)+1; low nibbles = chunk k%2,
/// high = chunk 2 + k%2): 8 sdots and one pairwise add give the four row sums.
#[inline(always)]
unsafe fn x4_row_sums(a: &[[int8x16_t; 2]; 4], x: *const i8) -> int32x4_t {
    // SAFETY: a block's 32 activations; dotprod per the module's contract.
    unsafe {
        // x chunk c duplicated into both halves, to multiply two rows' chunk c at once.
        let xc = [chunk_dup(x, 0), chunk_dup(x, 1), chunk_dup(x, 2), chunk_dup(x, 3)];
        let mut s01 = sdot(vdupq_n_s32(0), a[0][0], xc[0]);
        s01 = sdot(s01, a[1][0], xc[1]);
        s01 = sdot(s01, a[0][1], xc[2]);
        s01 = sdot(s01, a[1][1], xc[3]);
        let mut s23 = sdot(vdupq_n_s32(0), a[2][0], xc[0]);
        s23 = sdot(s23, a[3][0], xc[1]);
        s23 = sdot(s23, a[2][1], xc[2]);
        s23 = sdot(s23, a[3][1], xc[3]);
        // Lanes of s01: [r0 half, r0 half, r1 half, r1 half]; pairwise add gives [r0, r1, r2, r3].
        vpaddq_s32(s01, s23)
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q4_0x4_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let weights = w.cast::<BlockQ4_0x4>();
    let activations = x.cast::<BlockQ8_0>();
    let blocks = cols / BLOCK_SIZE;
    // SAFETY: the caller's shapes.
    unsafe {
        let low_mask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        for g in 0..rows / 4 {
            let group = weights.add(g * blocks);
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let xb = activations.add(b);
                let wb = group.add(b);
                let mut a = [[vdupq_n_s8(0); 2]; 4]; // [vector k][low, high]
                for (k, ak) in a.iter_mut().enumerate() {
                    let v = vld1q_u8((*wb).qs.as_ptr().add(16 * k));
                    ak[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, low_mask)), eight);
                    ak[1] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), eight);
                }
                let sums = x4_row_sums(&a, (*xb).qs.as_ptr());
                let scales = vmulq_n_f32(cvt_f32_f16(vld1_u16((*wb).d.as_ptr())), half_to_f32((*xb).d));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), scales);
            }
            vst1q_f32(out.add(4 * g), acc);
        }
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q5_0x4_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let weights = w.cast::<BlockQ5_0x4>();
    let activations = x.cast::<BlockQ8_0>();
    let blocks = cols / BLOCK_SIZE;
    // SAFETY: the caller's shapes.
    unsafe {
        let sixteen = vdupq_n_s8(16);
        for g in 0..rows / 4 {
            let group = weights.add(g * blocks);
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let xb = activations.add(b);
                let wb = group.add(b);
                let u = nc::unpack_q5_0x4_u8(wb);
                let mut a = [[vdupq_n_s8(0); 2]; 4];
                for (ak, uk) in a.iter_mut().zip(u.iter()) {
                    ak[0] = vsubq_s8(vreinterpretq_s8_u8(uk[0]), sixteen);
                    ak[1] = vsubq_s8(vreinterpretq_s8_u8(uk[1]), sixteen);
                }
                let sums = x4_row_sums(&a, (*xb).qs.as_ptr());
                let scales = vmulq_n_f32(cvt_f32_f16(vld1_u16((*wb).d.as_ptr())), half_to_f32((*xb).d));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), scales);
            }
            vst1q_f32(out.add(4 * g), acc);
        }
    }
}

// Four ternary rows at once from the interleaved layout. Each vector of the
// block unpacks into four [row a chunk | row b chunk] vectors (one per bit
// pair), each dotted with the matching activation chunk duplicated into both
// halves. sum((q - 1) x) = sum(q x) - sum(x).

#[inline(always)]
unsafe fn ternary_layer<const SHIFT: i32>(packed: uint8x16_t) -> int8x16_t {
    // SAFETY: register-only.
    unsafe {
        vreinterpretq_s8_u8(match SHIFT {
            0 => vandq_u8(packed, vdupq_n_u8(3)),
            2 => vandq_u8(vshrq_n_u8::<2>(packed), vdupq_n_u8(3)),
            4 => vandq_u8(vshrq_n_u8::<4>(packed), vdupq_n_u8(3)),
            _ => vshrq_n_u8::<6>(packed),
        })
    }
}

#[inline(always)]
unsafe fn ternary_dot_layer<const SHIFT: i32>(
    w0: uint8x16_t,
    w1: uint8x16_t,
    x_chunk: *const i8,
    s01: &mut int32x4_t,
    s23: &mut int32x4_t,
) {
    // SAFETY: 8 activations; dotprod per the module's contract.
    unsafe {
        let xc = vld1_s8(x_chunk);
        let xdup = vcombine_s8(xc, xc);
        *s01 = sdot(*s01, ternary_layer::<SHIFT>(w0), xdup);
        *s23 = sdot(*s23, ternary_layer::<SHIFT>(w1), xdup);
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_tq2_0x4_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let weights = w.cast::<BlockTQ2_0x4>();
    let activations = x.cast::<BlockQ8_K>();
    let blocks = cols / SUPER_BLOCK_SIZE;
    // SAFETY: the caller's shapes.
    unsafe {
        for g in 0..rows / 4 {
            let group = weights.add(g * blocks);
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let xb = activations.add(b);
                let wb = group.add(b);
                let (mut s01, mut s23) = (vdupq_n_s32(0), vdupq_n_s32(0));
                for v in 0..8 {
                    let w0 = vld1q_u8((*wb).qs.as_ptr().add(16 * v));
                    let w1 = vld1q_u8((*wb).qs.as_ptr().add(128 + 16 * v));
                    let xc = (*xb).qs.as_ptr().add(32 * v); // chunks 4v .. 4v+3
                    ternary_dot_layer::<0>(w0, w1, xc, &mut s01, &mut s23);
                    ternary_dot_layer::<2>(w0, w1, xc.add(8), &mut s01, &mut s23);
                    ternary_dot_layer::<4>(w0, w1, xc.add(16), &mut s01, &mut s23);
                    ternary_dot_layer::<6>(w0, w1, xc.add(24), &mut s01, &mut s23);
                }
                // Lanes [r0 half, r0 half, r1 half, r1 half] -> [r0, r1, r2, r3], minus sum(x) per row.
                let bsums = vaddq_s16(vld1q_s16((*xb).bsums.as_ptr()), vld1q_s16((*xb).bsums.as_ptr().add(8)));
                let sums = vsubq_s32(vpaddq_s32(s01, s23), vdupq_n_s32(vaddlvq_s16(bsums)));
                let scales = vmulq_n_f32(cvt_f32_f16(vld1_u16((*wb).d.as_ptr())), (*xb).d);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), scales);
            }
            vst1q_f32(out.add(4 * g), acc);
        }
    }
}

// ---- grouped K-quants ------------------------------------------------------

/// Per-row dot of N (8 or 16) int16 values with the matching activation sums.
#[inline(always)]
unsafe fn dot_s16<const N: usize>(a: *const i16, b: *const i16) -> i32 {
    // SAFETY: N values of each.
    unsafe {
        let mut acc = vmull_s16(vld1_s16(a), vld1_s16(b));
        acc = vmlal_s16(acc, vld1_s16(a.add(4)), vld1_s16(b.add(4)));
        if N == 16 {
            acc = vmlal_s16(acc, vld1_s16(a.add(8)), vld1_s16(b.add(8)));
            acc = vmlal_s16(acc, vld1_s16(a.add(12)), vld1_s16(b.add(12)));
        }
        vaddvq_s32(acc)
    }
}

#[inline(always)]
unsafe fn i32x4(v: [i32; 4]) -> int32x4_t {
    // SAFETY: four values.
    unsafe { vld1q_s32(v.as_ptr()) }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q4_kx4_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let weights = w.cast::<BlockQ4_Kx4>();
    let activations = x.cast::<BlockQ8_K>();
    let blocks = cols / SUPER_BLOCK_SIZE;
    // SAFETY: the caller's shapes.
    unsafe {
        let low_mask = vdupq_n_u8(0x0F);
        for g in 0..rows / 4 {
            let group = weights.add(g * blocks);
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let wb = &*group.add(b);
                let xb = activations.add(b);
                let mut scales = [[0i16; 8]; 4];
                let mut mins = [[0i16; 8]; 4];
                for r in 0..4 {
                    for sb in 0..8 {
                        let (sc, mn) = q4_k_scale_min(&wb.scales[r], sb);
                        scales[r][sb] = sc as i16;
                        mins[r][sb] = mn as i16;
                    }
                }
                // Activation sums per sub-block of 32, from the sums per 16.
                let mut bsum32 = [0i16; 8];
                vst1q_s16(
                    bsum32.as_mut_ptr(),
                    vpaddq_s16(vld1q_s16((*xb).bsums.as_ptr()), vld1q_s16((*xb).bsums.as_ptr().add(8))),
                );

                let mut weighted = vdupq_n_s32(0); // per row, scaled by the sub-block scales
                for sb in 0..8 {
                    let xs = (*xb).qs.as_ptr().add(32 * sb);
                    let (x0, x1, x2, x3) = (chunk_dup(xs, 0), chunk_dup(xs, 1), chunk_dup(xs, 2), chunk_dup(xs, 3));
                    let mut partial = [vdupq_n_s32(0); 2];
                    for (rp, p) in partial.iter_mut().enumerate() {
                        let v0 = vld1q_u8(wb.qs.as_ptr().add(256 * rp + 32 * sb));
                        let v1 = vld1q_u8(wb.qs.as_ptr().add(256 * rp + 32 * sb + 16));
                        let mut sum = sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(v0, low_mask)), x0);
                        sum = sdot(sum, vreinterpretq_s8_u8(vandq_u8(v1, low_mask)), x1);
                        sum = sdot(sum, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v0)), x2);
                        *p = sdot(sum, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v1)), x3);
                    }
                    let scale = i32x4([
                        scales[0][sb] as i32,
                        scales[1][sb] as i32,
                        scales[2][sb] as i32,
                        scales[3][sb] as i32,
                    ]);
                    weighted = vmlaq_s32(weighted, vpaddq_s32(partial[0], partial[1]), scale);
                }
                let offsets = i32x4([
                    dot_s16::<8>(mins[0].as_ptr(), bsum32.as_ptr()),
                    dot_s16::<8>(mins[1].as_ptr(), bsum32.as_ptr()),
                    dot_s16::<8>(mins[2].as_ptr(), bsum32.as_ptr()),
                    dot_s16::<8>(mins[3].as_ptr(), bsum32.as_ptr()),
                ]);
                let d = vmulq_n_f32(cvt_f32_f16(vld1_u16(wb.d.as_ptr())), (*xb).d);
                let dmin = vmulq_n_f32(cvt_f32_f16(vld1_u16(wb.dmin.as_ptr())), (*xb).d);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(weighted), d);
                acc = vfmsq_f32(acc, vcvtq_f32_s32(offsets), dmin);
            }
            vst1q_f32(out.add(4 * g), acc);
        }
    }
}

/// The eight 6-bit chunk vectors of one row pair's 64-element group, values 0..63.
#[inline(always)]
pub(crate) unsafe fn unpack_q6_kx4_group(low: *const u8, high: *const u8) -> [uint8x16_t; 8] {
    // SAFETY: 64 low and 32 high bytes.
    unsafe {
        let low_mask = vdupq_n_u8(0x0F);
        let two_bits = vdupq_n_u8(0x30);
        let mut a = [vdupq_n_u8(0); 8];
        for v in 0..4 {
            let l = vld1q_u8(low.add(16 * v));
            a[v] = vandq_u8(l, low_mask);
            a[v + 4] = vshrq_n_u8::<4>(l);
        }
        for v in 0..2 {
            let h = vld1q_u8(high.add(16 * v));
            a[4 * v] = vorrq_u8(a[4 * v], vandq_u8(vshlq_n_u8::<4>(h), two_bits));
            a[4 * v + 1] = vorrq_u8(a[4 * v + 1], vandq_u8(vshlq_n_u8::<2>(h), two_bits));
            a[4 * v + 2] = vorrq_u8(a[4 * v + 2], vandq_u8(h, two_bits));
            a[4 * v + 3] = vorrq_u8(a[4 * v + 3], vandq_u8(vshrq_n_u8::<2>(h), two_bits));
        }
        a
    }
}

#[target_feature(enable = "dotprod")]
pub unsafe extern "C" fn matvec_q6_kx4_dotprod(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    out: *mut f32,
) {
    let weights = w.cast::<BlockQ6_Kx4>();
    let activations = x.cast::<BlockQ8_K>();
    let blocks = cols / SUPER_BLOCK_SIZE;
    // SAFETY: the caller's shapes.
    unsafe {
        for g in 0..rows / 4 {
            let group = weights.add(g * blocks);
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let wb = &*group.add(b);
                let xb = activations.add(b);
                let mut weighted = vdupq_n_s32(0);
                for grp in 0..4 {
                    let a = [
                        unpack_q6_kx4_group(wb.low[0][grp].as_ptr(), wb.high[0][grp].as_ptr()),
                        unpack_q6_kx4_group(wb.low[1][grp].as_ptr(), wb.high[1][grp].as_ptr()),
                    ];
                    let xs = (*xb).qs.as_ptr().add(64 * grp);
                    for j in 0..4 {
                        // sub-blocks of 16 = chunk pairs
                        let (x0, x1) = (chunk_dup(xs, 2 * j), chunk_dup(xs, 2 * j + 1));
                        let mut partial = [vdupq_n_s32(0); 2];
                        for (p, ar) in partial.iter_mut().zip(a.iter()) {
                            let sum = sdot(vdupq_n_s32(0), vreinterpretq_s8_u8(ar[2 * j]), x0);
                            *p = sdot(sum, vreinterpretq_s8_u8(ar[2 * j + 1]), x1);
                        }
                        let sb = 4 * grp + j;
                        let scale = i32x4([
                            wb.scales[0][sb] as i32,
                            wb.scales[1][sb] as i32,
                            wb.scales[2][sb] as i32,
                            wb.scales[3][sb] as i32,
                        ]);
                        weighted = vmlaq_s32(weighted, vpaddq_s32(partial[0], partial[1]), scale);
                    }
                }
                // sum(scale (q - 32) x) = weighted - 32 sum(scale bsum16)
                let mut scales16 = [[0i16; 16]; 4];
                for (s16, s8) in scales16.iter_mut().zip(wb.scales.iter()) {
                    for (d, &s) in s16.iter_mut().zip(s8.iter()) {
                        *d = s as i16;
                    }
                }
                let bs = (*xb).bsums.as_ptr();
                let correction = i32x4([
                    dot_s16::<16>(scales16[0].as_ptr(), bs),
                    dot_s16::<16>(scales16[1].as_ptr(), bs),
                    dot_s16::<16>(scales16[2].as_ptr(), bs),
                    dot_s16::<16>(scales16[3].as_ptr(), bs),
                ]);
                weighted = vsubq_s32(weighted, vshlq_n_s32::<5>(correction));
                let d = vmulq_n_f32(cvt_f32_f16(vld1_u16(wb.d.as_ptr())), (*xb).d);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(weighted), d);
            }
            vst1q_f32(out.add(4 * g), acc);
        }
    }
}
