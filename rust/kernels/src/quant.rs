//! Quantising activations, dequantising weights, the repacked layouts, and
//! the scalar dot products the generic kernels are built from.

use crate::half::{float_to_half, half_to_float};
use crate::{
    BLOCK_SIZE, BlockNVFP4, BlockQ4_0, BlockQ4_0x4, BlockQ4_1, BlockQ4_K, BlockQ4_Kx4, BlockQ5_0, BlockQ5_0x4,
    BlockQ5_K, BlockQ6_K, BlockQ6_Kx4, BlockQ8_0, BlockQ8_K, BlockTQ2_0, BlockTQ2_0x4, BlockTQ2_0x16, NVFP4_BLOCK_SIZE,
    SUPER_BLOCK_SIZE, fmadd, neg_mul,
};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// `std::max(a, b)` as C++ defines it: `a < b ? b : a`.
#[inline(always)]
fn cxx_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// Quantises `count` floats (a multiple of 32) to Q8_0, as llama.cpp does:
/// the scale is stored as half, but the values come from the unrounded scale,
/// rounded to nearest even.
pub unsafe fn quantize_q8_0(x: *const f32, out: *mut BlockQ8_0, count: usize) {
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: block b of `count` floats and of the output.
        unsafe {
            let block = x.add(b * BLOCK_SIZE);
            let mut amax = 0.0f32;
            for i in 0..BLOCK_SIZE {
                amax = cxx_max(amax, (*block.add(i)).abs());
            }
            let d = amax / 127.0;
            let inverse = if d != 0.0 { 1.0 / d } else { 0.0 };
            let o = out.add(b);
            (*o).d = float_to_half(d);
            let qs = (*o).qs.as_mut_ptr();
            #[cfg(target_arch = "aarch64")]
            {
                let vinv = vdupq_n_f32(inverse);
                for i in (0..BLOCK_SIZE).step_by(16) {
                    let v0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(block.add(i)), vinv));
                    let v1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(block.add(i + 4)), vinv));
                    let v2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(block.add(i + 8)), vinv));
                    let v3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(block.add(i + 12)), vinv));
                    let lo = vcombine_s16(vmovn_s32(v0), vmovn_s32(v1));
                    let hi = vcombine_s16(vmovn_s32(v2), vmovn_s32(v3));
                    vst1q_s8(qs.add(i), vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)));
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for i in 0..BLOCK_SIZE {
                    *qs.add(i) = (*block.add(i) * inverse).round_ties_even() as i8;
                }
            }
        }
    }
}

/// Quantises `count` floats (a multiple of 256) to Q8_K with `bits` (8, or 7
/// for the lookup-table ternary kernel). As ggml does: the scale comes from
/// the signed extreme value, which maps to -127 (-63).
pub unsafe fn quantize_q8_k(x: *const f32, out: *mut BlockQ8_K, count: usize, bits: i32) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: block b of `count` floats and of the output.
        unsafe {
            let block = x.add(b * SUPER_BLOCK_SIZE);
            let y = out.add(b);
            let mut max = 0.0f32;
            let mut amax = 0.0f32;
            for i in 0..SUPER_BLOCK_SIZE {
                let ax = (*block.add(i)).abs();
                if ax > amax {
                    amax = ax;
                    max = *block.add(i);
                }
            }
            if amax == 0.0 {
                (*y).d = 0.0;
                (*y).qs = [0; SUPER_BLOCK_SIZE];
                (*y).bsums = [0; SUPER_BLOCK_SIZE / 16];
                continue;
            }
            let extreme = if bits == 7 { 63.0f32 } else { 127.0f32 };
            let inverse = -extreme / max;
            (*y).d = 1.0 / inverse;
            let qs = (*y).qs.as_mut_ptr();
            #[cfg(target_arch = "aarch64")]
            {
                let vinv = vdupq_n_f32(inverse);
                let cap = vdupq_n_s32(extreme as i32);
                for g in 0..SUPER_BLOCK_SIZE / 16 {
                    let p = block.add(g * 16);
                    let v0 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p), vinv)), cap);
                    let v1 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(4)), vinv)), cap);
                    let v2 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(8)), vinv)), cap);
                    let v3 = vminq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p.add(12)), vinv)), cap);
                    let lo = vcombine_s16(vmovn_s32(v0), vmovn_s32(v1));
                    let hi = vcombine_s16(vmovn_s32(v2), vmovn_s32(v3));
                    vst1q_s8(qs.add(g * 16), vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)));
                    (*y).bsums[g] = vaddvq_s16(vaddq_s16(lo, hi));
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for i in 0..SUPER_BLOCK_SIZE {
                    let v = (inverse * *block.add(i)).round_ties_even();
                    *qs.add(i) = (if v < 127.0 { v } else { 127.0 }) as i8; // std::min(127.0f, v)
                }
                for g in 0..SUPER_BLOCK_SIZE / 16 {
                    let mut sum = 0i32;
                    for i in 0..16 {
                        sum += *qs.add(g * 16 + i) as i32;
                    }
                    (*y).bsums[g] = sum as i16;
                }
            }
        }
    }
}

pub unsafe fn dequantize_q4_0(blocks: *const BlockQ4_0, out: *mut f32, count: usize) {
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: block b and its 32 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            let d = half_to_float(blk.d);
            let y = out.add(b * BLOCK_SIZE);
            for i in 0..BLOCK_SIZE / 2 {
                *y.add(i) = ((blk.qs[i] & 0x0F) as i32 - 8) as f32 * d;
                *y.add(i + BLOCK_SIZE / 2) = ((blk.qs[i] >> 4) as i32 - 8) as f32 * d;
            }
        }
    }
}

/// IQ4_NL: Q4_0's layout, each nibble an index into ggml's kvalues_iq4nl.
pub unsafe fn dequantize_iq4_nl(blocks: *const BlockQ4_0, out: *mut f32, count: usize) {
    const VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: block b and its 32 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            let d = half_to_float(blk.d);
            let y = out.add(b * BLOCK_SIZE);
            for i in 0..BLOCK_SIZE / 2 {
                *y.add(i) = VALUES[(blk.qs[i] & 0x0F) as usize] as f32 * d;
                *y.add(i + BLOCK_SIZE / 2) = VALUES[(blk.qs[i] >> 4) as usize] as f32 * d;
            }
        }
    }
}

pub unsafe fn dequantize_q4_1(blocks: *const BlockQ4_1, out: *mut f32, count: usize) {
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: block b and its 32 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            let d = half_to_float(blk.d);
            let m = half_to_float(blk.m);
            let y = out.add(b * BLOCK_SIZE);
            for i in 0..BLOCK_SIZE / 2 {
                *y.add(i) = fmadd((blk.qs[i] & 0x0F) as f32, d, m);
                *y.add(i + BLOCK_SIZE / 2) = fmadd((blk.qs[i] >> 4) as f32, d, m);
            }
        }
    }
}

pub unsafe fn dequantize_q5_0(blocks: *const BlockQ5_0, out: *mut f32, count: usize) {
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: block b and its 32 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            let d = half_to_float(blk.d);
            let qh = u32::from_le_bytes(blk.qh);
            let y = out.add(b * BLOCK_SIZE);
            for i in 0..BLOCK_SIZE / 2 {
                let lo = (blk.qs[i] & 0x0F) as i32 | (((qh >> i) & 1) << 4) as i32;
                let hi = (blk.qs[i] >> 4) as i32 | (((qh >> (i + 16)) & 1) << 4) as i32;
                *y.add(i) = (lo - 16) as f32 * d;
                *y.add(i + BLOCK_SIZE / 2) = (hi - 16) as f32 * d;
            }
        }
    }
}

pub unsafe fn dequantize_q8_0(blocks: *const BlockQ8_0, out: *mut f32, count: usize) {
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: block b and its 32 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            let d = half_to_float(blk.d);
            for i in 0..BLOCK_SIZE {
                *out.add(b * BLOCK_SIZE + i) = blk.qs[i] as f32 * d;
            }
        }
    }
}

/// The 6-bit scale and minimum of sub-block j (0-7) of a Q4_K block.
#[inline(always)]
pub(crate) fn q4_k_scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

pub unsafe fn dequantize_q4_k(blocks: *const BlockQ4_K, out: *mut f32, count: usize) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: block b and its 256 outputs.
        unsafe {
            let block = &*blocks.add(b);
            let d = half_to_float(block.d);
            let dmin = half_to_float(block.dmin);
            let y = out.add(b * SUPER_BLOCK_SIZE);
            // Each 64-weight chunk holds the low nibbles of one sub-block of 32, then the high nibbles of the next.
            for chunk in 0..4 {
                let (scale, min) = q4_k_scale_min(&block.scales, 2 * chunk);
                let (d1, m1) = (d * scale as f32, dmin * min as f32);
                let (scale, min) = q4_k_scale_min(&block.scales, 2 * chunk + 1);
                let (d2, m2) = (d * scale as f32, dmin * min as f32);
                let q = &block.qs[chunk * 32..chunk * 32 + 32];
                for (i, &q) in q.iter().enumerate() {
                    *y.add(chunk * 64 + i) = fmadd(d1, (q & 0xF) as f32, -m1);
                    *y.add(chunk * 64 + 32 + i) = fmadd(d2, (q >> 4) as f32, -m2);
                }
            }
        }
    }
}

pub unsafe fn dequantize_q5_k(blocks: *const BlockQ5_K, out: *mut f32, count: usize) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: block b and its 256 outputs.
        unsafe {
            let block = &*blocks.add(b);
            let d = half_to_float(block.d);
            let dmin = half_to_float(block.dmin);
            let y = out.add(b * SUPER_BLOCK_SIZE);
            for chunk in 0..4 {
                let (scale, min) = q4_k_scale_min(&block.scales, 2 * chunk);
                let (d1, m1) = (d * scale as f32, dmin * min as f32);
                let (scale, min) = q4_k_scale_min(&block.scales, 2 * chunk + 1);
                let (d2, m2) = (d * scale as f32, dmin * min as f32);
                let lo_bit = 1u8 << (2 * chunk);
                let hi_bit = lo_bit << 1;
                for i in 0..32 {
                    let q = block.qs[chunk * 32 + i];
                    let h = block.qh[i];
                    let lo = (q & 0xF) | if h & lo_bit != 0 { 16 } else { 0 };
                    let hi = (q >> 4) | if h & hi_bit != 0 { 16 } else { 0 };
                    *y.add(chunk * 64 + i) = fmadd(d1, lo as f32, -m1);
                    *y.add(chunk * 64 + 32 + i) = fmadd(d2, hi as f32, -m2);
                }
            }
        }
    }
}

/// The 256 6-bit values of a Q6_K block, offset removed, in weight order.
pub fn unpack_q6_k(block: &BlockQ6_K, q: &mut [i8; SUPER_BLOCK_SIZE]) {
    for half in 0..2 {
        let ql = &block.ql[half * 64..half * 64 + 64];
        let qh = &block.qh[half * 32..half * 32 + 32];
        let y = &mut q[half * 128..half * 128 + 128];
        for l in 0..32 {
            y[l] = ((ql[l] & 0xF) | (qh[l] & 3) << 4) as i8 - 32;
            y[l + 32] = ((ql[l + 32] & 0xF) | ((qh[l] >> 2) & 3) << 4) as i8 - 32;
            y[l + 64] = ((ql[l] >> 4) | ((qh[l] >> 4) & 3) << 4) as i8 - 32;
            y[l + 96] = ((ql[l + 32] >> 4) | ((qh[l] >> 6) & 3) << 4) as i8 - 32;
        }
    }
}

pub unsafe fn dequantize_q6_k(blocks: *const BlockQ6_K, out: *mut f32, count: usize) {
    let mut q = [0i8; SUPER_BLOCK_SIZE];
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: block b and its 256 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            let d = half_to_float(blk.d);
            unpack_q6_k(blk, &mut q);
            let y = out.add(b * SUPER_BLOCK_SIZE);
            for (i, &v) in q.iter().enumerate() {
                *y.add(i) = d * blk.scales[i / 16] as f32 * v as f32;
            }
        }
    }
}

pub unsafe fn dequantize_tq2_0(blocks: *const BlockTQ2_0, out: *mut f32, count: usize) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: block b and its 256 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            let d = half_to_float(blk.d);
            let mut y = out.add(b * SUPER_BLOCK_SIZE);
            for j in (0..64).step_by(32) {
                for l in 0..4 {
                    for m in 0..32 {
                        let q = (blk.qs[j + m] >> (2 * l)) & 3;
                        *y = (q as i32 - 1) as f32 * d;
                        y = y.add(1);
                    }
                }
            }
        }
    }
}

// ---- the scalar dot products (the generic kernels) ------------------------

pub unsafe fn dot_q4_0_q8_0(w: *const BlockQ4_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (w, x) = unsafe { (&*w.add(b), &*x.add(b)) };
        let mut acc = 0i32;
        for i in 0..BLOCK_SIZE / 2 {
            acc += ((w.qs[i] & 0x0F) as i32 - 8) * x.qs[i] as i32;
            acc += ((w.qs[i] >> 4) as i32 - 8) * x.qs[i + BLOCK_SIZE / 2] as i32;
        }
        sum = fmadd(acc as f32 * half_to_float(w.d), half_to_float(x.d), sum);
    }
    sum
}

pub unsafe fn dot_q5_0_q8_0(w: *const BlockQ5_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (w, x) = unsafe { (&*w.add(b), &*x.add(b)) };
        let qh = u32::from_le_bytes(w.qh);
        let mut acc = 0i32;
        for i in 0..BLOCK_SIZE / 2 {
            let lo = ((w.qs[i] & 0x0F) as i32 | (((qh >> i) & 1) << 4) as i32) - 16;
            let hi = ((w.qs[i] >> 4) as i32 | (((qh >> (i + 16)) & 1) << 4) as i32) - 16;
            acc += lo * x.qs[i] as i32 + hi * x.qs[i + BLOCK_SIZE / 2] as i32;
        }
        sum = fmadd(acc as f32 * half_to_float(w.d), half_to_float(x.d), sum);
    }
    sum
}

pub unsafe fn dot_q8_0_q8_0(w: *const BlockQ8_0, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (w, x) = unsafe { (&*w.add(b), &*x.add(b)) };
        let mut acc = 0i32;
        for i in 0..BLOCK_SIZE {
            acc += w.qs[i] as i32 * x.qs[i] as i32;
        }
        sum = fmadd(acc as f32 * half_to_float(w.d), half_to_float(x.d), sum);
    }
    sum
}

pub unsafe fn dot_q4_1_q8_0(w: *const BlockQ4_1, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (w, x) = unsafe { (&*w.add(b), &*x.add(b)) };
        let mut acc = 0i32;
        let mut xsum = 0i32;
        for i in 0..BLOCK_SIZE / 2 {
            acc += (w.qs[i] & 0x0F) as i32 * x.qs[i] as i32;
            acc += (w.qs[i] >> 4) as i32 * x.qs[i + BLOCK_SIZE / 2] as i32;
            xsum += x.qs[i] as i32 + x.qs[i + BLOCK_SIZE / 2] as i32;
        }
        let dx = half_to_float(x.d);
        sum += fmadd(
            acc as f32 * half_to_float(w.d),
            dx,
            half_to_float(w.m) * (dx * xsum as f32),
        );
    }
    sum
}

pub unsafe fn dot_q4_k_q8_k(w: *const BlockQ4_K, x: *const BlockQ8_K, blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
        let mut weighted = 0i32; // sum over sub-blocks of scale * dot
        let mut offsets = 0i32; // sum over sub-blocks of min * sum(x)
        for sb in 0..8 {
            let (scale, min) = q4_k_scale_min(&wb.scales, sb);
            // Sub-block sb lives in chunk sb/2: low nibbles if even, high if odd.
            let q = &wb.qs[(sb / 2) * 32..(sb / 2) * 32 + 32];
            let xq = &xb.qs[sb * 32..sb * 32 + 32];
            let mut dot = 0i32;
            for i in 0..32 {
                let v = if sb % 2 == 0 { q[i] & 0xF } else { q[i] >> 4 };
                dot += v as i32 * xq[i] as i32;
            }
            weighted += scale as i32 * dot;
            offsets += min as i32 * (xb.bsums[2 * sb] as i32 + xb.bsums[2 * sb + 1] as i32);
        }
        let inner = fmadd(
            half_to_float(wb.d),
            weighted as f32,
            neg_mul(half_to_float(wb.dmin), offsets as f32),
        );
        sum = fmadd(xb.d, inner, sum);
    }
    sum
}

pub unsafe fn dot_q5_k_q8_k(w: *const BlockQ5_K, x: *const BlockQ8_K, blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
        let mut weighted = 0i32;
        let mut offsets = 0i32;
        for sb in 0..8 {
            let (scale, min) = q4_k_scale_min(&wb.scales, sb);
            let q = &wb.qs[(sb / 2) * 32..(sb / 2) * 32 + 32];
            let bit = 1u8 << sb;
            let xq = &xb.qs[sb * 32..sb * 32 + 32];
            let mut dot = 0i32;
            for i in 0..32 {
                let v = (if sb % 2 == 0 { q[i] & 0xF } else { q[i] >> 4 }) | if wb.qh[i] & bit != 0 { 16 } else { 0 };
                dot += v as i32 * xq[i] as i32;
            }
            weighted += scale as i32 * dot;
            offsets += min as i32 * (xb.bsums[2 * sb] as i32 + xb.bsums[2 * sb + 1] as i32);
        }
        let inner = fmadd(
            half_to_float(wb.d),
            weighted as f32,
            neg_mul(half_to_float(wb.dmin), offsets as f32),
        );
        sum = fmadd(xb.d, inner, sum);
    }
    sum
}

pub unsafe fn dot_q6_k_q8_k(w: *const BlockQ6_K, x: *const BlockQ8_K, blocks: usize) -> f32 {
    let mut q = [0i8; SUPER_BLOCK_SIZE];
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
        unpack_q6_k(wb, &mut q);
        let mut weighted = 0i32;
        for g in 0..16 {
            let mut dot = 0i32;
            for i in 0..16 {
                dot += q[g * 16 + i] as i32 * xb.qs[g * 16 + i] as i32;
            }
            weighted += wb.scales[g] as i32 * dot;
        }
        sum = fmadd(xb.d * half_to_float(wb.d), weighted as f32, sum);
    }
    sum
}

pub unsafe fn dot_tq2_0_q8_k(w: *const BlockTQ2_0, x: *const BlockQ8_K, blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        // SAFETY: `blocks` blocks of each.
        let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
        // sum((q - 1) x) = sum(q x) - sum(x), with sum(x) from the block sums.
        let mut acc = 0i32;
        let mut i = 0;
        for j in (0..64).step_by(32) {
            for l in 0..4 {
                for m in 0..32 {
                    acc += ((wb.qs[j + m] >> (2 * l)) & 3) as i32 * xb.qs[i] as i32;
                    i += 1;
                }
            }
        }
        let xsum: i32 = xb.bsums.iter().map(|&s| s as i32).sum();
        sum = fmadd(xb.d * half_to_float(wb.d), (acc - xsum) as f32, sum);
    }
    sum
}

// ---- Q4_0x4 and Q5_0x4 ----------------------------------------------------

/// Where element e (0..31) of row r (0..3) of a Q4_0x4 block lives: byte, and whether in the high nibble.
#[inline(always)]
fn q4_0x4_position(r: usize, e: usize) -> (usize, bool) {
    let chunk = e / 8; // 0..3: elements 0-7, 8-15, 16-23, 24-31
    let k = (r / 2) * 2 + chunk % 2; // which 16-byte vector
    (k * 16 + (r % 2) * 8 + e % 8, chunk >= 2)
}

/// Where the fifth bit of element e of row r lives in a Q5_0x4 block: byte of qh and bit.
#[inline(always)]
fn q5_0x4_bit_position(r: usize, e: usize) -> (usize, usize) {
    let (nibble_byte, high) = q4_0x4_position(r, e);
    let (k, lane) = (nibble_byte / 16, nibble_byte % 16);
    (4 * k + if high { 2 } else { 0 } + lane / 8, lane % 8)
}

/// Repacks `rows` (a multiple of 4) rows of `blocks` Q4_0 blocks each.
pub unsafe fn repack_q4_0x4(input: *const BlockQ4_0, rows: usize, blocks: usize, out: *mut BlockQ4_0x4) {
    for g in 0..rows / 4 {
        for b in 0..blocks {
            // SAFETY: rows x blocks inputs, rows / 4 x blocks outputs.
            let packed = unsafe { &mut *out.add(g * blocks + b) };
            packed.qs = [0; 64];
            for r in 0..4 {
                let block = unsafe { &*input.add((g * 4 + r) * blocks + b) };
                packed.d[r] = block.d;
                for e in 0..BLOCK_SIZE {
                    let q = if e < 16 {
                        block.qs[e] & 0x0F
                    } else {
                        block.qs[e - 16] >> 4
                    };
                    let (byte, high) = q4_0x4_position(r, e);
                    packed.qs[byte] |= if high { q << 4 } else { q };
                }
            }
        }
    }
}

pub unsafe fn dequantize_q4_0x4_row(group: *const BlockQ4_0x4, row_in_group: usize, out: *mut f32, count: usize) {
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: the group's blocks and `count` outputs.
        unsafe {
            let blk = &*group.add(b);
            let d = half_to_float(blk.d[row_in_group]);
            for e in 0..BLOCK_SIZE {
                let (byte, high) = q4_0x4_position(row_in_group, e);
                let q = if high { blk.qs[byte] >> 4 } else { blk.qs[byte] & 0x0F };
                *out.add(b * BLOCK_SIZE + e) = (q as i32 - 8) as f32 * d;
            }
        }
    }
}

pub unsafe fn repack_q5_0x4(input: *const BlockQ5_0, rows: usize, blocks: usize, out: *mut BlockQ5_0x4) {
    for g in 0..rows / 4 {
        for b in 0..blocks {
            // SAFETY: rows x blocks inputs, rows / 4 x blocks outputs.
            let packed = unsafe { &mut *out.add(g * blocks + b) };
            packed.qs = [0; 64];
            packed.qh = [0; 16];
            for r in 0..4 {
                let block = unsafe { &*input.add((g * 4 + r) * blocks + b) };
                packed.d[r] = block.d;
                let qh = u32::from_le_bytes(block.qh);
                for e in 0..BLOCK_SIZE {
                    let q = if e < 16 {
                        block.qs[e] & 0x0F
                    } else {
                        block.qs[e - 16] >> 4
                    };
                    let (byte, high) = q4_0x4_position(r, e);
                    packed.qs[byte] |= if high { q << 4 } else { q };
                    let (hbyte, bit) = q5_0x4_bit_position(r, e);
                    packed.qh[hbyte] |= (((qh >> e) & 1) << bit) as u8;
                }
            }
        }
    }
}

#[inline(always)]
fn q5_0x4_value(blk: &BlockQ5_0x4, r: usize, e: usize) -> i32 {
    let (byte, high) = q4_0x4_position(r, e);
    let (hbyte, bit) = q5_0x4_bit_position(r, e);
    let q = if high { blk.qs[byte] >> 4 } else { blk.qs[byte] & 0x0F };
    (q | ((blk.qh[hbyte] >> bit) & 1) << 4) as i32
}

pub unsafe fn dequantize_q5_0x4_row(group: *const BlockQ5_0x4, row_in_group: usize, out: *mut f32, count: usize) {
    for b in 0..count / BLOCK_SIZE {
        // SAFETY: the group's blocks and `count` outputs.
        unsafe {
            let blk = &*group.add(b);
            let d = half_to_float(blk.d[row_in_group]);
            for e in 0..BLOCK_SIZE {
                *out.add(b * BLOCK_SIZE + e) = (q5_0x4_value(blk, row_in_group, e) - 16) as f32 * d;
            }
        }
    }
}

/// All four rows of a packed group at once: out[0..3].
pub unsafe fn dot_q5_0x4_q8_0(w: *const BlockQ5_0x4, x: *const BlockQ8_0, blocks: usize, out: *mut f32) {
    for r in 0..4 {
        let mut sum = 0.0f32;
        for b in 0..blocks {
            // SAFETY: `blocks` blocks of each.
            let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
            let mut acc = 0i32;
            for e in 0..BLOCK_SIZE {
                acc += (q5_0x4_value(wb, r, e) - 16) * xb.qs[e] as i32;
            }
            sum = fmadd(acc as f32 * half_to_float(wb.d[r]), half_to_float(xb.d), sum);
        }
        // SAFETY: four outputs.
        unsafe { *out.add(r) = sum };
    }
}

/// All four rows of a packed group at once: out[0..3].
pub unsafe fn dot_q4_0x4_q8_0(w: *const BlockQ4_0x4, x: *const BlockQ8_0, blocks: usize, out: *mut f32) {
    for r in 0..4 {
        let mut sum = 0.0f32;
        for b in 0..blocks {
            // SAFETY: `blocks` blocks of each.
            let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
            let mut acc = 0i32;
            for e in 0..BLOCK_SIZE {
                let (byte, high) = q4_0x4_position(r, e);
                let q = if high { wb.qs[byte] >> 4 } else { wb.qs[byte] & 0x0F };
                acc += (q as i32 - 8) * xb.qs[e] as i32;
            }
            sum = fmadd(acc as f32 * half_to_float(wb.d[r]), half_to_float(xb.d), sum);
        }
        // SAFETY: four outputs.
        unsafe { *out.add(r) = sum };
    }
}

// ---- TQ2_0x4 and TQ2_0x16 -------------------------------------------------

/// Value 0..2 of element e of a TQ2_0 block.
#[inline(always)]
fn tq2_0_value(block: &BlockTQ2_0, e: usize) -> u8 {
    let (j, l, m) = ((e / 128) * 32, (e / 32) % 4, e % 32);
    (block.qs[j + m] >> (2 * l)) & 3
}

/// Byte and bit shift of element e (0..255) of row r (0..3) in a TQ2_0x4 block.
#[inline(always)]
fn tq2_0x4_position(r: usize, e: usize) -> (usize, usize) {
    let chunk = e / 8; // 0..31
    let (v, l) = (chunk / 4, chunk % 4);
    (128 * (r / 2) + 16 * v + 8 * (r % 2) + e % 8, 2 * l)
}

/// Repacks `rows` (a multiple of 4) rows of `blocks` TQ2_0 blocks each.
pub unsafe fn repack_tq2_0x4(input: *const BlockTQ2_0, rows: usize, blocks: usize, out: *mut BlockTQ2_0x4) {
    for g in 0..rows / 4 {
        for b in 0..blocks {
            // SAFETY: rows x blocks inputs, rows / 4 x blocks outputs.
            let packed = unsafe { &mut *out.add(g * blocks + b) };
            packed.qs = [0; 256];
            for r in 0..4 {
                let block = unsafe { &*input.add((g * 4 + r) * blocks + b) };
                packed.d[r] = block.d;
                for e in 0..SUPER_BLOCK_SIZE {
                    let (byte, shift) = tq2_0x4_position(r, e);
                    packed.qs[byte] |= tq2_0_value(block, e) << shift;
                }
            }
        }
    }
}

pub unsafe fn dequantize_tq2_0x4_row(group: *const BlockTQ2_0x4, row_in_group: usize, out: *mut f32, count: usize) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: the group's blocks and `count` outputs.
        unsafe {
            let blk = &*group.add(b);
            let d = half_to_float(blk.d[row_in_group]);
            for e in 0..SUPER_BLOCK_SIZE {
                let (byte, shift) = tq2_0x4_position(row_in_group, e);
                *out.add(b * SUPER_BLOCK_SIZE + e) = (((blk.qs[byte] >> shift) & 3) as i32 - 1) as f32 * d;
            }
        }
    }
}

/// All four rows of a packed ternary group at once: out[0..3].
pub unsafe fn dot_tq2_0x4_q8_k(w: *const BlockTQ2_0x4, x: *const BlockQ8_K, blocks: usize, out: *mut f32) {
    for r in 0..4 {
        let mut sum = 0.0f32;
        for b in 0..blocks {
            // SAFETY: `blocks` blocks of each.
            let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
            let mut acc = 0i32;
            for e in 0..SUPER_BLOCK_SIZE {
                let (byte, shift) = tq2_0x4_position(r, e);
                acc += (((wb.qs[byte] >> shift) & 3) as i32 - 1) * xb.qs[e] as i32;
            }
            sum = fmadd(acc as f32 * half_to_float(wb.d[r]), xb.d, sum);
        }
        // SAFETY: four outputs.
        unsafe { *out.add(r) = sum };
    }
}

/// The 128 pair indices (w0 * 3 + w1) of one TQ2_0 block, in column order.
fn tq2_0_pair_indices(block: &BlockTQ2_0, idx: &mut [u8; 128]) {
    // Bytes j + m (j in {0, 32}) hold elements j * 4 + 32 l + m at bits 2l: 32 consecutive
    // elements per (j, l), so pairs are adjacent lanes of one decoded vector.
    for j in 0..2 {
        for l in 0..4 {
            let out = &mut idx[(j * 128 + 32 * l) / 2..]; // these 32 elements start at j * 128 + 32 l
            for m in (0..32).step_by(2) {
                let c0 = (block.qs[32 * j + m] >> (2 * l)) & 3;
                let c1 = (block.qs[32 * j + m + 1] >> (2 * l)) & 3;
                out[m / 2] = c0 * 3 + c1;
            }
        }
    }
}

/// The reference (scalar) repack to the 16-row lookup layout.
pub unsafe fn repack_tq2_0x16_scalar(input: *const BlockTQ2_0, rows: usize, blocks: usize, out: *mut BlockTQ2_0x16) {
    let mut idx = [0u8; 128];
    for g in 0..rows / 16 {
        for b in 0..blocks {
            // SAFETY: rows x blocks inputs, rows / 16 x blocks outputs.
            let packed = unsafe { &mut *out.add(g * blocks + b) };
            packed.qs = [0; 1024];
            for r in 0..16 {
                let block = unsafe { &*input.add((g * 16 + r) * blocks + b) };
                packed.d[r] = block.d;
                tq2_0_pair_indices(block, &mut idx);
                for p in (0..128).step_by(2) {
                    packed.qs[(p / 2) * 16 + r] = idx[p] | (idx[p + 1] << 4);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod tq2_0x16_neon {
    use super::*;

    /// The four bit-pair layers of a TQ2_0 vector (codes 0..2).
    #[inline(always)]
    unsafe fn layer(v: uint8x16_t, l: usize) -> uint8x16_t {
        // SAFETY: register-only.
        unsafe {
            let mask = vdupq_n_u8(3);
            match l {
                0 => vandq_u8(v, mask),
                1 => vandq_u8(vshrq_n_u8::<2>(v), mask),
                2 => vandq_u8(vshrq_n_u8::<4>(v), mask),
                _ => vandq_u8(vshrq_n_u8::<6>(v), mask),
            }
        }
    }

    /// A row's 64 nibble-packed pair indices (byte k = pair 2k | pair 2k+1 << 4)
    /// from its TQ2_0 block, 16 pairs per (j, l) group of 32 elements.
    #[inline(always)]
    unsafe fn packed_row(block: &BlockTQ2_0, out: *mut u8) {
        // SAFETY: the block's 64 bytes and 64 outputs.
        unsafe {
            let three = vdupq_n_u8(3);
            for j in 0..2 {
                let v0 = vld1q_u8(block.qs.as_ptr().add(32 * j));
                let v1 = vld1q_u8(block.qs.as_ptr().add(32 * j + 16));
                for l in 0..4 {
                    let c0 = layer(v0, l);
                    let c1 = layer(v1, l);
                    let pair = vmlaq_u8(vuzp2q_u8(c0, c1), vuzp1q_u8(c0, c1), three); // even * 3 + odd
                    let even = vget_low_u8(vuzp1q_u8(pair, pair));
                    let odd = vget_low_u8(vuzp2q_u8(pair, pair));
                    vst1_u8(out.add((j * 4 + l) * 8), vorr_u8(even, vshl_n_u8::<4>(odd)));
                }
            }
        }
    }

    /// Transposes 16 rows of 16 bytes into vectors that are the columns in a
    /// fixed permutation (`column_of`), by trn stages.
    #[inline(always)]
    unsafe fn transpose_raw(input: &[[u8; 16]; 16]) -> [uint8x16_t; 16] {
        // SAFETY: register work on the 256 input bytes.
        unsafe {
            let mut r = [vdupq_n_u8(0); 16];
            for (i, row) in input.iter().enumerate() {
                r[i] = vld1q_u8(row.as_ptr());
            }
            let mut a = [vdupq_n_u8(0); 16];
            for i in (0..16).step_by(2) {
                let t = vtrnq_u8(r[i], r[i + 1]);
                a[i] = t.0;
                a[i + 1] = t.1;
            }
            let mut b = [vdupq_n_u8(0); 16];
            for i in (0..16).step_by(4) {
                for k in 0..2 {
                    let t = vtrnq_u16(vreinterpretq_u16_u8(a[i + k]), vreinterpretq_u16_u8(a[i + 2 + k]));
                    b[i + k] = vreinterpretq_u8_u16(t.0);
                    b[i + 2 + k] = vreinterpretq_u8_u16(t.1);
                }
            }
            let mut c = [vdupq_n_u8(0); 16];
            for i in (0..16).step_by(8) {
                for k in 0..4 {
                    let t = vtrnq_u32(vreinterpretq_u32_u8(b[i + k]), vreinterpretq_u32_u8(b[i + 4 + k]));
                    c[i + k] = vreinterpretq_u8_u32(t.0);
                    c[i + 4 + k] = vreinterpretq_u8_u32(t.1);
                }
            }
            let mut v = [vdupq_n_u8(0); 16];
            for k in 0..8 {
                v[k] = vcombine_u8(vget_low_u8(c[k]), vget_low_u8(c[8 + k]));
                v[8 + k] = vcombine_u8(vget_high_u8(c[k]), vget_high_u8(c[8 + k]));
            }
            v
        }
    }

    /// The column each of transpose_raw's vectors holds: transpose the pattern in[r][c] = c.
    fn column_of() -> [usize; 16] {
        let mut pattern = [[0u8; 16]; 16];
        for row in pattern.iter_mut() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = c as u8;
            }
        }
        // SAFETY: register work.
        let v = unsafe { transpose_raw(&pattern) };
        let mut out = [0usize; 16];
        for (k, o) in out.iter_mut().enumerate() {
            // SAFETY: register work.
            *o = unsafe { vgetq_lane_u8::<0>(v[k]) } as usize;
        }
        out
    }

    /// Each row's packed bytes built in vectors, then the 16 x 64 bytes of a
    /// group's block transposed into the column-major qs with four 16 x 16
    /// transposes: no scattered byte stores.
    pub unsafe fn repack(input: *const BlockTQ2_0, rows: usize, blocks: usize, out: *mut BlockTQ2_0x16) {
        let column_of = column_of();
        let mut rowbytes = [[0u8; 64]; 16];
        let mut tile = [[0u8; 16]; 16];
        for g in 0..rows / 16 {
            for b in 0..blocks {
                // SAFETY: rows x blocks inputs, rows / 16 x blocks outputs.
                unsafe {
                    let packed = &mut *out.add(g * blocks + b);
                    for (r, bytes) in rowbytes.iter_mut().enumerate() {
                        let block = &*input.add((g * 16 + r) * blocks + b);
                        packed.d[r] = block.d;
                        packed_row(block, bytes.as_mut_ptr());
                    }
                    for chunk in 0..4 {
                        for (r, row) in tile.iter_mut().enumerate() {
                            row.copy_from_slice(&rowbytes[r][chunk * 16..chunk * 16 + 16]);
                        }
                        let v = transpose_raw(&tile);
                        let qs = packed.qs.as_mut_ptr().add(chunk * 256);
                        for k in 0..16 {
                            vst1q_u8(qs.add(column_of[k] * 16), v[k]);
                        }
                    }
                }
            }
        }
    }
}

/// Repacks `rows` (a multiple of 16) rows of `blocks` TQ2_0 blocks each to the lookup layout.
pub unsafe fn repack_tq2_0x16(input: *const BlockTQ2_0, rows: usize, blocks: usize, out: *mut BlockTQ2_0x16) {
    // SAFETY: the caller's contract.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        tq2_0x16_neon::repack(input, rows, blocks, out);
        #[cfg(not(target_arch = "aarch64"))]
        repack_tq2_0x16_scalar(input, rows, blocks, out);
    }
}

#[inline(always)]
fn tq2_0x16_pair_index(block: &BlockTQ2_0x16, r: usize, p: usize) -> i32 {
    ((block.qs[(p / 2) * 16 + r] >> (4 * (p % 2))) & 0xF) as i32
}

pub unsafe fn dequantize_tq2_0x16_row(group: *const BlockTQ2_0x16, row_in_group: usize, out: *mut f32, count: usize) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: the group's blocks and `count` outputs.
        unsafe {
            let blk = &*group.add(b);
            let d = half_to_float(blk.d[row_in_group]);
            for p in 0..128 {
                let idx = tq2_0x16_pair_index(blk, row_in_group, p);
                *out.add(b * SUPER_BLOCK_SIZE + 2 * p) = (idx / 3 - 1) as f32 * d;
                *out.add(b * SUPER_BLOCK_SIZE + 2 * p + 1) = (idx % 3 - 1) as f32 * d;
            }
        }
    }
}

/// The 16 rows of a lookup-layout group against one activation row: out[0..15].
pub unsafe fn dot_tq2_0x16_q8_k(w: *const BlockTQ2_0x16, x: *const BlockQ8_K, blocks: usize, out: *mut f32) {
    for r in 0..16 {
        let mut sum = 0.0f32;
        for b in 0..blocks {
            // SAFETY: `blocks` blocks of each.
            let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
            let mut acc = 0i32;
            for p in 0..128 {
                let idx = tq2_0x16_pair_index(wb, r, p);
                acc += (idx / 3 - 1) * xb.qs[2 * p] as i32 + (idx % 3 - 1) * xb.qs[2 * p + 1] as i32;
            }
            sum = fmadd(acc as f32 * half_to_float(wb.d[r]), xb.d, sum);
        }
        // SAFETY: sixteen outputs.
        unsafe { *out.add(r) = sum };
    }
}

// ---- Q4_Kx4 and Q6_Kx4 ----------------------------------------------------

/// Value 0..15 of element e of a Q4_K block.
#[inline(always)]
fn q4_k_value(block: &BlockQ4_K, e: usize) -> u8 {
    let (chunk64, within) = (e / 64, e % 64);
    let byte = block.qs[chunk64 * 32 + within % 32];
    if within < 32 { byte & 0x0F } else { byte >> 4 }
}

/// Where element e of row r lives in a Q4_Kx4 block: byte, and whether in the high nibble.
#[inline(always)]
fn q4_kx4_position(r: usize, e: usize) -> (usize, bool) {
    let (sb, c, k) = (e / 32, (e % 32) / 8, e % 8);
    (256 * (r / 2) + 32 * sb + 16 * (c % 2) + 8 * (r % 2) + k, c >= 2)
}

/// Where element e of row r lives in a Q6_Kx4 block: (low byte, in its high
/// nibble, high byte, bit shift), the bytes indexing `low` and `high` flat.
#[inline(always)]
fn q6_kx4_position(r: usize, e: usize) -> (usize, bool, usize, usize) {
    let (g, c, k) = (e / 64, (e % 64) / 8, e % 8);
    let (rp, half) = (r / 2, 8 * (r % 2));
    (
        (rp * 4 + g) * 64 + 16 * (c % 4) + half + k,
        c >= 4,
        (rp * 4 + g) * 32 + 16 * (c / 4) + half + k,
        2 * (c % 4),
    )
}

pub unsafe fn repack_q4_kx4(input: *const BlockQ4_K, rows: usize, blocks: usize, out: *mut BlockQ4_Kx4) {
    for g in 0..rows / 4 {
        for b in 0..blocks {
            // SAFETY: rows x blocks inputs, rows / 4 x blocks outputs.
            let packed = unsafe { &mut *out.add(g * blocks + b) };
            packed.qs = [0; 512];
            for r in 0..4 {
                let block = unsafe { &*input.add((g * 4 + r) * blocks + b) };
                packed.d[r] = block.d;
                packed.dmin[r] = block.dmin;
                packed.scales[r] = block.scales;
                for e in 0..SUPER_BLOCK_SIZE {
                    let (byte, high) = q4_kx4_position(r, e);
                    let q = q4_k_value(block, e);
                    packed.qs[byte] |= if high { q << 4 } else { q };
                }
            }
        }
    }
}

pub unsafe fn dequantize_q4_kx4_row(group: *const BlockQ4_Kx4, row_in_group: usize, out: *mut f32, count: usize) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: the group's blocks and `count` outputs.
        unsafe {
            let packed = &*group.add(b);
            let d = half_to_float(packed.d[row_in_group]);
            let dmin = half_to_float(packed.dmin[row_in_group]);
            for e in 0..SUPER_BLOCK_SIZE {
                let (scale, min) = q4_k_scale_min(&packed.scales[row_in_group], e / 32);
                let (byte, high) = q4_kx4_position(row_in_group, e);
                let q = if high {
                    packed.qs[byte] >> 4
                } else {
                    packed.qs[byte] & 0x0F
                };
                *out.add(b * SUPER_BLOCK_SIZE + e) = fmadd(d * scale as f32, q as f32, neg_mul(dmin, min as f32));
            }
        }
    }
}

/// All four rows of a packed group at once: out[0..3].
pub unsafe fn dot_q4_kx4_q8_k(w: *const BlockQ4_Kx4, x: *const BlockQ8_K, blocks: usize, out: *mut f32) {
    for r in 0..4 {
        let mut sum = 0.0f32;
        for b in 0..blocks {
            // SAFETY: `blocks` blocks of each.
            let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
            let (mut weighted, mut offsets) = (0i32, 0i32);
            for sb in 0..8 {
                let (scale, min) = q4_k_scale_min(&wb.scales[r], sb);
                let mut dot = 0i32;
                for i in 0..32 {
                    let e = sb * 32 + i;
                    let (byte, high) = q4_kx4_position(r, e);
                    let q = if high { wb.qs[byte] >> 4 } else { wb.qs[byte] & 0x0F };
                    dot += q as i32 * xb.qs[e] as i32;
                }
                weighted += scale as i32 * dot;
                offsets += min as i32 * (xb.bsums[2 * sb] as i32 + xb.bsums[2 * sb + 1] as i32);
            }
            let inner = fmadd(
                half_to_float(wb.d[r]),
                weighted as f32,
                neg_mul(half_to_float(wb.dmin[r]), offsets as f32),
            );
            sum = fmadd(xb.d, inner, sum);
        }
        // SAFETY: four outputs.
        unsafe { *out.add(r) = sum };
    }
}

pub unsafe fn repack_q6_kx4(input: *const BlockQ6_K, rows: usize, blocks: usize, out: *mut BlockQ6_Kx4) {
    let mut q = [0i8; SUPER_BLOCK_SIZE];
    for g in 0..rows / 4 {
        for b in 0..blocks {
            // SAFETY: rows x blocks inputs, rows / 4 x blocks outputs.
            let packed = unsafe { &mut *out.add(g * blocks + b) };
            packed.low = [[[0; 64]; 4]; 2];
            packed.high = [[[0; 32]; 4]; 2];
            for r in 0..4 {
                let block = unsafe { &*input.add((g * 4 + r) * blocks + b) };
                packed.d[r] = block.d;
                packed.scales[r] = block.scales;
                unpack_q6_k(block, &mut q); // values -32..31
                for (e, &v) in q.iter().enumerate() {
                    let v = (v as i32 + 32) as u8; // 0..63
                    let (low_byte, low_high, high_byte, high_shift) = q6_kx4_position(r, e);
                    let low = packed.low.as_flattened_mut().as_flattened_mut();
                    low[low_byte] |= if low_high { (v & 0xF) << 4 } else { v & 0xF };
                    let high = packed.high.as_flattened_mut().as_flattened_mut();
                    high[high_byte] |= (v >> 4) << high_shift;
                }
            }
        }
    }
}

#[inline(always)]
fn q6_kx4_value(packed: &BlockQ6_Kx4, r: usize, e: usize) -> i32 {
    let (low_byte, low_high, high_byte, high_shift) = q6_kx4_position(r, e);
    let lo = packed.low.as_flattened().as_flattened()[low_byte];
    let hi = packed.high.as_flattened().as_flattened()[high_byte];
    ((if low_high { lo >> 4 } else { lo & 0xF }) | ((hi >> high_shift) & 3) << 4) as i32 - 32
}

pub unsafe fn dequantize_q6_kx4_row(group: *const BlockQ6_Kx4, row_in_group: usize, out: *mut f32, count: usize) {
    for b in 0..count / SUPER_BLOCK_SIZE {
        // SAFETY: the group's blocks and `count` outputs.
        unsafe {
            let blk = &*group.add(b);
            let d = half_to_float(blk.d[row_in_group]);
            for e in 0..SUPER_BLOCK_SIZE {
                *out.add(b * SUPER_BLOCK_SIZE + e) =
                    d * blk.scales[row_in_group][e / 16] as f32 * q6_kx4_value(blk, row_in_group, e) as f32;
            }
        }
    }
}

/// All four rows of a packed group at once: out[0..3].
pub unsafe fn dot_q6_kx4_q8_k(w: *const BlockQ6_Kx4, x: *const BlockQ8_K, blocks: usize, out: *mut f32) {
    for r in 0..4 {
        let mut sum = 0.0f32;
        for b in 0..blocks {
            // SAFETY: `blocks` blocks of each.
            let (wb, xb) = unsafe { (&*w.add(b), &*x.add(b)) };
            let mut weighted = 0i32;
            for sb in 0..16 {
                let mut dot = 0i32;
                for i in 0..16 {
                    let e = sb * 16 + i;
                    dot += q6_kx4_value(wb, r, e) * xb.qs[e] as i32;
                }
                weighted += wb.scales[r][sb] as i32 * dot;
            }
            sum = fmadd(xb.d * half_to_float(wb.d[r]), weighted as f32, sum);
        }
        // SAFETY: four outputs.
        unsafe { *out.add(r) = sum };
    }
}

// ---- NVFP4 ------------------------------------------------------------------

/// The E2M1 values doubled (ggml's `kvalues_mxfp4`), by 4-bit code: the
/// magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 times two, then the same negated.
pub const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The bits of half the value of an unsigned E4M3 scale, as ggml decodes it
/// (`ggml_ue4m3_to_fp32`): 4 exponent bits (bias 7) and 3 mantissa bits, the
/// top bit ignored, subnormal below exponent 1, and the bytes 0 and 0x7F
/// (zero and NaN) zero. Every value is a small integer times a power of two,
/// exact in a float.
const fn ue4m3_half_bits(x: u8) -> u32 {
    if x == 0 || x == 0x7F {
        return 0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 7) as u32;
    // half the value: man * 2^-10 (subnormal) or (8 + man) * 2^(exp - 11)
    let (m, e) = if exp == 0 { (man, -10) } else { (8 + man, exp - 11) };
    if m == 0 {
        return 0;
    }
    let top = 31 - m.leading_zeros(); // m = 2^top * 1.f
    let fraction = (m << (23 - top)) & 0x7F_FFFF;
    (((e + top as i32 + 127) as u32) << 23) | fraction
}

const fn ue4m3_half_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = ue4m3_half_bits(i as u8);
        i += 1;
    }
    t
}

/// `ue4m3_half` for every byte, as float bits.
pub static UE4M3_HALF_BITS: [u32; 256] = ue4m3_half_table();

/// Half the value of an unsigned E4M3 scale (it multiplies doubled E2M1
/// values): ggml's `ggml_ue4m3_to_fp32`.
#[inline(always)]
pub fn ue4m3_half(x: u8) -> f32 {
    f32::from_bits(UE4M3_HALF_BITS[x as usize])
}

pub unsafe fn dequantize_nvfp4(blocks: *const BlockNVFP4, out: *mut f32, count: usize) {
    for b in 0..count / NVFP4_BLOCK_SIZE {
        // SAFETY: block b and its 64 outputs.
        unsafe {
            let blk = &*blocks.add(b);
            for s in 0..4 {
                let d = ue4m3_half(blk.d[s]);
                let y = out.add(b * NVFP4_BLOCK_SIZE + 16 * s);
                for j in 0..8 {
                    let q = blk.qs[8 * s + j];
                    *y.add(j) = E2M1_DOUBLED[(q & 0x0F) as usize] as f32 * d;
                    *y.add(j + 8) = E2M1_DOUBLED[(q >> 4) as usize] as f32 * d;
                }
            }
        }
    }
}

/// One NVFP4 row of `blocks` blocks against Q8_0 activations (2 * blocks
/// blocks). Sub-block s's integer sum is scaled by its weight scale times
/// its activation block's and accumulated in its own lane, the lanes summed
/// pairwise at the end: what the NEON kernels and ggml's compute.
pub unsafe fn dot_nvfp4_q8_0(w: *const BlockNVFP4, x: *const BlockQ8_0, blocks: usize) -> f32 {
    let mut lanes = [0.0f32; 4];
    for b in 0..blocks {
        // SAFETY: `blocks` weight blocks, twice as many activation blocks.
        let (w, x0, x1) = unsafe { (&*w.add(b), &*x.add(2 * b), &*x.add(2 * b + 1)) };
        for s in 0..4 {
            let xb = if s < 2 { x0 } else { x1 };
            let off = (s % 2) * 16;
            let mut acc = 0i32;
            for j in 0..8 {
                let q = w.qs[8 * s + j];
                acc += E2M1_DOUBLED[(q & 0x0F) as usize] as i32 * xb.qs[off + j] as i32;
                acc += E2M1_DOUBLED[(q >> 4) as usize] as i32 * xb.qs[off + 8 + j] as i32;
            }
            let scale = ue4m3_half(w.d[s]) * half_to_float(xb.d);
            lanes[s] = fmadd(acc as f32, scale, lanes[s]);
        }
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}
