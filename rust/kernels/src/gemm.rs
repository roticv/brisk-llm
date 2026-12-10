//! A float matrix product for the vision encoders, whose matrices are F32 or
//! F16 and whose batches are hundreds to thousands of patches: out = x w^T,
//! for n rows of x (the activations) against `rows` rows of w (the weights,
//! or in attention the keys and the transposed values), both `cols` long.
//!
//! Blocked as BLAS libraries do: the activations are packed by 8 rows and the
//! weights by 8 rows into k-major panels of `KC` columns, which an 8 x 8
//! register tile multiplies (NEON: 16 accumulators of 4 lanes, `vfmaq_laneq`);
//! F16 weights are widened as they are packed. One call is single-threaded:
//! callers split the rows and the batch over their threads. Sums are in float
//! with fused multiply-adds, in column order within each block of KC.

use crate::half::half_to_float;

/// Columns per packed panel (an 8 x KC panel of floats is 16 KB).
pub const KC: usize = 512;
/// Rows of x and of w per register tile.
const TILE: usize = 8;

/// The weight rows: `rows` rows of `cols` values, `stride` elements apart.
#[derive(Clone, Copy, Debug)]
pub enum Rows {
    F32(*const f32, usize),
    F16(*const u16, usize),
}

// SAFETY: a view of weights that nothing writes while products read them
// (the callers' threads each read the rows of their own tasks).
unsafe impl Send for Rows {}
// SAFETY: as above.
unsafe impl Sync for Rows {}

/// Packing space for one thread's calls (reused, so a call allocates nothing
/// once it has grown).
#[derive(Default)]
pub struct Scratch {
    x: Vec<f32>,
    w: Vec<f32>,
}

/// out[t * out_stride + r] = sum over k < cols of x[t * x_stride + k] * w(r, k),
/// for t < n and r < rows; with `accumulate`, added to what out holds.
///
/// # Safety
/// x readable for n rows of cols floats `x_stride` apart; w's pointer for
/// `rows` rows of `cols` values `stride` apart; out writable for n rows of
/// `rows` floats `out_stride` apart, not overlapping the inputs.
pub unsafe fn gemm(
    x: *const f32,
    x_stride: usize,
    n: usize,
    w: Rows,
    rows: usize,
    cols: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
    scratch: &mut Scratch,
) {
    if n == 0 || rows == 0 {
        return;
    }
    let x_panels = n.div_ceil(TILE);
    let w_panels = rows.div_ceil(TILE);
    let kc_max = KC.min(cols.max(1));
    scratch.x.resize(x_panels * TILE * kc_max, 0.0);
    scratch.w.resize(TILE * kc_max, 0.0);
    let mut k0 = 0;
    while k0 < cols || (cols == 0 && k0 == 0) {
        let kc = KC.min(cols - k0);
        // SAFETY: the caller's contract bounds every read and write below.
        unsafe {
            for p in 0..x_panels {
                pack_x(
                    x,
                    x_stride,
                    n,
                    p * TILE,
                    k0,
                    kc,
                    scratch.x.as_mut_ptr().add(p * TILE * kc),
                );
            }
            for q in 0..w_panels {
                let r0 = q * TILE;
                pack_w(w, rows, r0, k0, kc, scratch.w.as_mut_ptr());
                for p in 0..x_panels {
                    let t0 = p * TILE;
                    let tile_n = TILE.min(n - t0);
                    let tile_r = TILE.min(rows - r0);
                    tile(
                        scratch.x.as_ptr().add(p * TILE * kc),
                        scratch.w.as_ptr(),
                        kc,
                        out.add(t0 * out_stride + r0),
                        out_stride,
                        tile_n,
                        tile_r,
                        accumulate || k0 > 0,
                    );
                }
            }
        }
        if cols == 0 {
            break;
        }
        k0 += kc;
    }
}

/// Rows t0 .. t0 + 8 of x, columns k0 .. k0 + kc, as panel[k * 8 + i] (zero past n).
unsafe fn pack_x(x: *const f32, stride: usize, n: usize, t0: usize, k0: usize, kc: usize, panel: *mut f32) {
    for i in 0..TILE {
        let t = t0 + i;
        // SAFETY: the caller's contract (rows below n, columns below cols).
        unsafe {
            if t < n {
                let src = x.add(t * stride + k0);
                for k in 0..kc {
                    *panel.add(k * TILE + i) = *src.add(k);
                }
            } else {
                for k in 0..kc {
                    *panel.add(k * TILE + i) = 0.0;
                }
            }
        }
    }
}

/// Weight rows r0 .. r0 + 8, columns k0 .. k0 + kc, as panel[k * 8 + j] (zero past rows).
unsafe fn pack_w(w: Rows, rows: usize, r0: usize, k0: usize, kc: usize, panel: *mut f32) {
    for j in 0..TILE {
        let r = r0 + j;
        // SAFETY: the caller's contract.
        unsafe {
            if r >= rows {
                for k in 0..kc {
                    *panel.add(k * TILE + j) = 0.0;
                }
                continue;
            }
            match w {
                Rows::F32(p, stride) => {
                    let src = p.add(r * stride + k0);
                    for k in 0..kc {
                        *panel.add(k * TILE + j) = *src.add(k);
                    }
                }
                Rows::F16(p, stride) => {
                    let src = p.add(r * stride + k0);
                    widen_strided(src, kc, panel.add(j));
                }
            }
        }
    }
}

/// panel[k * 8] = f16 src[k] widened, for k < kc.
#[cfg(target_arch = "aarch64")]
unsafe fn widen_strided(src: *const u16, kc: usize, panel: *mut f32) {
    use std::arch::aarch64::*;
    // SAFETY: kc halves at src (any alignment), kc strided floats at panel.
    unsafe {
        let mut k = 0;
        while k + 4 <= kc {
            let h = vld1_u16(src.add(k));
            let f: float32x4_t;
            std::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) f, in(vreg) h, options(pure, nomem, nostack));
            *panel.add(k * TILE) = vgetq_lane_f32::<0>(f);
            *panel.add((k + 1) * TILE) = vgetq_lane_f32::<1>(f);
            *panel.add((k + 2) * TILE) = vgetq_lane_f32::<2>(f);
            *panel.add((k + 3) * TILE) = vgetq_lane_f32::<3>(f);
            k += 4;
        }
        while k < kc {
            *panel.add(k * TILE) = half_to_float(src.add(k).read_unaligned());
            k += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn widen_strided(src: *const u16, kc: usize, panel: *mut f32) {
    for k in 0..kc {
        // SAFETY: as above.
        unsafe { *panel.add(k * TILE) = half_to_float(src.add(k).read_unaligned()) };
    }
}

/// The 8 x 8 tile: out[i][j] (+)= sum over k of xp[k][i] * wp[k][j], stored for i < tile_n, j < tile_r.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn tile(
    xp: *const f32,
    wp: *const f32,
    kc: usize,
    out: *mut f32,
    out_stride: usize,
    tile_n: usize,
    tile_r: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    // SAFETY: the panels hold kc x 8 floats each; out as the caller's contract.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut a = [[z; 2]; TILE];
        for k in 0..kc {
            let w0 = vld1q_f32(wp.add(k * TILE));
            let w1 = vld1q_f32(wp.add(k * TILE + 4));
            let x0 = vld1q_f32(xp.add(k * TILE));
            let x1 = vld1q_f32(xp.add(k * TILE + 4));
            a[0][0] = vfmaq_laneq_f32::<0>(a[0][0], w0, x0);
            a[0][1] = vfmaq_laneq_f32::<0>(a[0][1], w1, x0);
            a[1][0] = vfmaq_laneq_f32::<1>(a[1][0], w0, x0);
            a[1][1] = vfmaq_laneq_f32::<1>(a[1][1], w1, x0);
            a[2][0] = vfmaq_laneq_f32::<2>(a[2][0], w0, x0);
            a[2][1] = vfmaq_laneq_f32::<2>(a[2][1], w1, x0);
            a[3][0] = vfmaq_laneq_f32::<3>(a[3][0], w0, x0);
            a[3][1] = vfmaq_laneq_f32::<3>(a[3][1], w1, x0);
            a[4][0] = vfmaq_laneq_f32::<0>(a[4][0], w0, x1);
            a[4][1] = vfmaq_laneq_f32::<0>(a[4][1], w1, x1);
            a[5][0] = vfmaq_laneq_f32::<1>(a[5][0], w0, x1);
            a[5][1] = vfmaq_laneq_f32::<1>(a[5][1], w1, x1);
            a[6][0] = vfmaq_laneq_f32::<2>(a[6][0], w0, x1);
            a[6][1] = vfmaq_laneq_f32::<2>(a[6][1], w1, x1);
            a[7][0] = vfmaq_laneq_f32::<3>(a[7][0], w0, x1);
            a[7][1] = vfmaq_laneq_f32::<3>(a[7][1], w1, x1);
        }
        for i in 0..tile_n {
            let row = out.add(i * out_stride);
            if tile_r == TILE {
                if accumulate {
                    vst1q_f32(row, vaddq_f32(vld1q_f32(row), a[i][0]));
                    vst1q_f32(row.add(4), vaddq_f32(vld1q_f32(row.add(4)), a[i][1]));
                } else {
                    vst1q_f32(row, a[i][0]);
                    vst1q_f32(row.add(4), a[i][1]);
                }
            } else {
                let mut v = [0.0f32; TILE];
                vst1q_f32(v.as_mut_ptr(), a[i][0]);
                vst1q_f32(v.as_mut_ptr().add(4), a[i][1]);
                for j in 0..tile_r {
                    *row.add(j) = if accumulate { *row.add(j) + v[j] } else { v[j] };
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn tile(
    xp: *const f32,
    wp: *const f32,
    kc: usize,
    out: *mut f32,
    out_stride: usize,
    tile_n: usize,
    tile_r: usize,
    accumulate: bool,
) {
    let mut a = [[0.0f32; TILE]; TILE];
    // SAFETY: as the AArch64 version.
    unsafe {
        for k in 0..kc {
            for i in 0..TILE {
                let xv = *xp.add(k * TILE + i);
                for j in 0..TILE {
                    a[i][j] = xv.mul_add(*wp.add(k * TILE + j), a[i][j]);
                }
            }
        }
        for i in 0..tile_n {
            let row = out.add(i * out_stride);
            for j in 0..tile_r {
                *row.add(j) = if accumulate { *row.add(j) + a[i][j] } else { a[i][j] };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::half::float_to_half;

    fn reference(x: &[f32], n: usize, w: &[f32], rows: usize, cols: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; n * rows];
        for t in 0..n {
            for r in 0..rows {
                out[t * rows + r] = (0..cols).map(|k| x[t * cols + k] as f64 * w[r * cols + k] as f64).sum();
            }
        }
        out
    }

    #[test]
    fn matches_a_double_reference() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        for &(n, rows, cols) in &[
            (1, 1, 1),
            (3, 5, 7),
            (8, 8, 512),
            (17, 13, 1031),
            (9, 24, 72),
            (40, 33, 4304),
        ] {
            let x: Vec<f32> = (0..n * cols).map(|_| next()).collect();
            let w: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
            let want = reference(&x, n, &w, rows, cols);
            let mut scratch = Scratch::default();
            let mut out = vec![0.0f32; n * rows];
            unsafe {
                gemm(
                    x.as_ptr(),
                    cols,
                    n,
                    Rows::F32(w.as_ptr(), cols),
                    rows,
                    cols,
                    out.as_mut_ptr(),
                    rows,
                    false,
                    &mut scratch,
                )
            };
            for i in 0..n * rows {
                assert!(
                    (out[i] as f64 - want[i]).abs() < 1e-4 * (cols as f64).sqrt(),
                    "{n} {rows} {cols} at {i}"
                );
            }
            // F16 weights, accumulating onto a first product
            let h: Vec<u16> = w.iter().map(|&v| float_to_half(v)).collect();
            let wh: Vec<f32> = h.iter().map(|&v| half_to_float(v)).collect();
            let want = reference(&x, n, &wh, rows, cols);
            let mut out = vec![1.0f32; n * rows];
            unsafe {
                gemm(
                    x.as_ptr(),
                    cols,
                    n,
                    Rows::F16(h.as_ptr(), cols),
                    rows,
                    cols,
                    out.as_mut_ptr(),
                    rows,
                    true,
                    &mut scratch,
                )
            };
            for i in 0..n * rows {
                assert!(
                    (out[i] as f64 - 1.0 - want[i]).abs() < 1e-4 * (cols as f64).sqrt(),
                    "f16 {n} {rows} {cols} at {i}"
                );
            }
        }
    }
}
