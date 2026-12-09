//! Float vector routines used by attention and the norms: NEON on AArch64,
//! plain loops elsewhere. The K/V cache holds half-precision values (IEEE
//! binary16 bits); the attention routines widen them as they read.

#[cfg(target_arch = "aarch64")]
pub use neon::*;
#[cfg(not(target_arch = "aarch64"))]
pub use portable::*;

/// `std::max(a, b)` as C++ defines it: `a < b ? b : a`.
#[inline(always)]
fn cxx_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::excessive_precision)] // the C++ constants, spelled as there
mod neon {
    use std::arch::aarch64::*;

    use super::cxx_max;
    use crate::arch::{cvt_f16_f32, half4_to_float4};
    use crate::fmadd;
    use crate::half::{float_to_half, half_to_float};

    /// exp(x) for four lanes, to about 2 ulp: x = n ln2 + r with |r| <= ln2/2,
    /// exp(r) by a degree-6 polynomial, then scale by 2^n through the exponent bits.
    #[inline(always)]
    unsafe fn exp_f32x4(x: float32x4_t) -> float32x4_t {
        // SAFETY: register-only.
        unsafe {
            let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(88.0));
            let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E)); // round(x / ln2): the C++ spelled out 1.44269504088896341f
            // r = x - n ln2, with ln2 split in two for precision.
            let mut r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125));
            r = vfmsq_f32(r, n, vdupq_n_f32(1.428606765330187e-06));
            let mut p = vdupq_n_f32(1.0 / 720.0);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
            p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
            p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
            let exponent = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
            vmulq_f32(p, vreinterpretq_f32_s32(exponent))
        }
    }

    pub unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
        // SAFETY: n values of each.
        unsafe {
            let (mut acc0, mut acc1, mut acc2, mut acc3) =
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut i = 0;
            while i + 16 <= n {
                acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
                acc2 = vfmaq_f32(acc2, vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
                acc3 = vfmaq_f32(acc3, vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
                i += 16;
            }
            while i + 4 <= n {
                acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
                i += 4;
            }
            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
            while i < n {
                sum = fmadd(*a.add(i), *b.add(i), sum);
                i += 1;
            }
            sum
        }
    }

    /// Four bfloat16 values (any alignment) widened to floats: exact.
    #[inline(always)]
    unsafe fn load_bf16x4(p: *const u16) -> float32x4_t {
        // SAFETY: four values.
        unsafe { vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p))) }
    }

    /// dot_f32 of a bfloat16 row (widened as it is read, which is exact) and a
    /// float vector: the same operations in the same order, so the result is
    /// bit-identical to dot_f32 of the widened row.
    pub unsafe fn dot_bf16_f32(a: *const u16, b: *const f32, n: usize) -> f32 {
        // SAFETY: n values of each.
        unsafe {
            let (mut acc0, mut acc1, mut acc2, mut acc3) =
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut i = 0;
            while i + 16 <= n {
                acc0 = vfmaq_f32(acc0, load_bf16x4(a.add(i)), vld1q_f32(b.add(i)));
                acc1 = vfmaq_f32(acc1, load_bf16x4(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
                acc2 = vfmaq_f32(acc2, load_bf16x4(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
                acc3 = vfmaq_f32(acc3, load_bf16x4(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
                i += 16;
            }
            while i + 4 <= n {
                acc0 = vfmaq_f32(acc0, load_bf16x4(a.add(i)), vld1q_f32(b.add(i)));
                i += 4;
            }
            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
            while i < n {
                sum = fmadd(crate::half::bfloat_to_float(a.add(i).read_unaligned()), *b.add(i), sum);
                i += 1;
            }
            sum
        }
    }

    /// out[i] += scale * x[i]
    pub unsafe fn axpy_f32(scale: f32, x: *const f32, out: *mut f32, n: usize) {
        // SAFETY: n values of each.
        unsafe {
            let s = vdupq_n_f32(scale);
            let mut i = 0;
            while i + 16 <= n {
                for k in (0..16).step_by(4) {
                    vst1q_f32(
                        out.add(i + k),
                        vfmaq_f32(vld1q_f32(out.add(i + k)), s, vld1q_f32(x.add(i + k))),
                    );
                }
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(out.add(i), vfmaq_f32(vld1q_f32(out.add(i)), s, vld1q_f32(x.add(i))));
                i += 4;
            }
            while i < n {
                *out.add(i) = fmadd(scale, *x.add(i), *out.add(i));
                i += 1;
            }
        }
    }

    /// x[i] = exp(x[i] - max(x)) / sum, in place.
    pub unsafe fn softmax_f32(p: *mut f32, n: usize) {
        // SAFETY: n values.
        unsafe {
            let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 4 <= n {
                vmax = vmaxq_f32(vmax, vld1q_f32(p.add(i)));
                i += 4;
            }
            let mut max = vmaxvq_f32(vmax);
            while i < n {
                max = cxx_max(max, *p.add(i));
                i += 1;
            }

            let vm = vdupq_n_f32(max);
            let mut vsum = vdupq_n_f32(0.0);
            i = 0;
            while i + 4 <= n {
                let e = exp_f32x4(vsubq_f32(vld1q_f32(p.add(i)), vm));
                vst1q_f32(p.add(i), e);
                vsum = vaddq_f32(vsum, e);
                i += 4;
            }
            let mut sum = vaddvq_f32(vsum) as f64;
            while i < n {
                *p.add(i) = (*p.add(i) - max).exp();
                sum += *p.add(i) as f64;
                i += 1;
            }
            let scale = (1.0 / sum) as f32;
            i = 0;
            while i + 4 <= n {
                vst1q_f32(p.add(i), vmulq_n_f32(vld1q_f32(p.add(i)), scale));
                i += 4;
            }
            while i < n {
                *p.add(i) *= scale;
                i += 1;
            }
        }
    }

    /// 4 queries x 4 keys: 16 vector accumulators, each reduced once at the end.
    #[inline(always)]
    unsafe fn score_block_4x4(
        q: &[*const f32; 4],
        k: &[*const u16; 4],
        dim: usize,
        scale: f32,
        out: &[*mut f32; 4],
        nq: usize,
        np: usize,
    ) {
        // SAFETY: four queries and keys of `dim` values; nq x np outputs.
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
            for d in (0..dim).step_by(4) {
                let kv = [
                    half4_to_float4(k[0].add(d)),
                    half4_to_float4(k[1].add(d)),
                    half4_to_float4(k[2].add(d)),
                    half4_to_float4(k[3].add(d)),
                ];
                for (acc_i, &qi) in acc.iter_mut().zip(q.iter()) {
                    let qv = vld1q_f32(qi.add(d));
                    for (a, &kj) in acc_i.iter_mut().zip(kv.iter()) {
                        *a = vfmaq_f32(*a, qv, kj);
                    }
                }
            }
            for (acc_i, &o) in acc.iter().zip(out.iter()).take(nq) {
                for (j, &a) in acc_i.iter().enumerate().take(np) {
                    *o.add(j) = vaddvq_f32(a) * scale;
                }
            }
        }
    }

    /// Writes `n` floats as halves.
    pub unsafe fn store_f16(x: *const f32, out: *mut u16, n: usize) {
        // SAFETY: n values of each.
        unsafe {
            let mut i = 0;
            while i + 4 <= n {
                vst1_u16(out.add(i), cvt_f16_f32(vld1q_f32(x.add(i))));
                i += 4;
            }
            while i < n {
                *out.add(i) = float_to_half(*x.add(i));
                i += 1;
            }
        }
    }

    pub unsafe fn load_f16(x: *const u16, out: *mut f32, n: usize) {
        // SAFETY: n values of each.
        unsafe {
            let mut i = 0;
            while i + 4 <= n {
                vst1q_f32(out.add(i), half4_to_float4(x.add(i)));
                i += 4;
            }
            while i < n {
                *out.add(i) = half_to_float(*x.add(i));
                i += 1;
            }
        }
    }

    /// Attention's score step: scores[q][p] = scale * dot(queries[q], keys[p]),
    /// register-blocked 4x4.
    pub unsafe fn scores_f32(
        queries: *const *const f32,
        nq: usize,
        keys: *const u16,
        key_stride: usize,
        np: usize,
        dim: usize,
        scale: f32,
        scores: *const *mut f32,
    ) {
        // SAFETY: nq queries and score rows, np keys of `dim` values `key_stride` apart.
        unsafe {
            let mut q0 = 0;
            while q0 < nq {
                let qn = 4.min(nq - q0);
                // Missing queries/keys in a partial block repeat the block's last one; their results are discarded.
                let mut q = [std::ptr::null(); 4];
                let mut out = [std::ptr::null_mut(); 4];
                for i in 0..4 {
                    q[i] = *queries.add(q0 + i.min(qn - 1));
                    out[i] = *scores.add(q0 + i.min(qn - 1));
                }
                let mut p0 = 0;
                while p0 < np {
                    let pn = 4.min(np - p0);
                    let mut k = [std::ptr::null(); 4];
                    for (j, kj) in k.iter_mut().enumerate() {
                        *kj = keys.add((p0 + j.min(pn - 1)) * key_stride);
                    }
                    let o = [out[0].add(p0), out[1].add(p0), out[2].add(p0), out[3].add(p0)];
                    score_block_4x4(&q, &k, dim, scale, &o, qn, pn);
                    p0 += 4;
                }
                q0 += 4;
            }
        }
    }

    /// Attention's value step for `heads` query heads sharing one cached value
    /// head. Positions are taken in chunks small enough that a chunk's value rows
    /// stay in L1 across the four 32-dim passes (on the A72, with 32 KB of L1, a
    /// pass over 500 positions would otherwise re-fetch every row from L2).
    /// Within a pass, 8 accumulator vectors per head, two heads at a time, live
    /// in registers; they are saved to `out` between chunks.
    pub unsafe fn weighted_sum_f32(
        values: *const u16,
        value_stride: usize,
        count: usize,
        weights: *const f32,
        stride: usize,
        heads: usize,
        dim: usize,
        out: *mut f32,
    ) {
        const POSITION_CHUNK: usize = 32;
        // SAFETY: the caller's shapes.
        unsafe {
            std::ptr::write_bytes(out, 0, heads * dim);
            let mut p0 = 0;
            while p0 < count {
                let p1 = count.min(p0 + POSITION_CHUNK);
                let mut h0 = 0;
                while h0 < heads {
                    let nh = 2.min(heads - h0);
                    let w0 = weights.add(h0 * stride);
                    let w1 = weights.add((h0 + nh - 1) * stride); // same as w0 when nh == 1
                    let o0 = out.add(h0 * dim);
                    let o1 = out.add((h0 + nh - 1) * dim);
                    for d in (0..dim).step_by(32) {
                        let mut a = [vdupq_n_f32(0.0); 8];
                        let mut b = [vdupq_n_f32(0.0); 8];
                        for i in 0..8 {
                            a[i] = vld1q_f32(o0.add(d + 4 * i));
                            b[i] = if nh == 2 {
                                vld1q_f32(o1.add(d + 4 * i))
                            } else {
                                vdupq_n_f32(0.0)
                            };
                        }
                        for p in p0..p1 {
                            let v = values.add(p * value_stride + d);
                            let s0 = vdupq_n_f32(*w0.add(p));
                            let s1 = vdupq_n_f32(*w1.add(p));
                            for i in 0..8 {
                                let vv = half4_to_float4(v.add(4 * i));
                                a[i] = vfmaq_f32(a[i], s0, vv);
                                b[i] = vfmaq_f32(b[i], s1, vv);
                            }
                        }
                        for (i, &v) in a.iter().enumerate() {
                            vst1q_f32(o0.add(d + 4 * i), v);
                        }
                        if nh == 2 {
                            for (i, &v) in b.iter().enumerate() {
                                vst1q_f32(o1.add(d + 4 * i), v);
                            }
                        }
                    }
                    h0 += 2;
                }
                p0 += POSITION_CHUNK;
            }
        }
    }

    /// gate[i] = silu(gate[i]) * up[i], in place.
    pub unsafe fn silu_mul_f32(gate: *mut f32, up: *const f32, n: usize) {
        // SAFETY: n values of each.
        unsafe {
            let mut i = 0;
            while i + 4 <= n {
                let g = vld1q_f32(gate.add(i));
                // g / (1 + exp(-g)), with the division by Newton-refined reciprocal estimate.
                let denom = vaddq_f32(vdupq_n_f32(1.0), exp_f32x4(vnegq_f32(g)));
                let mut inv = vrecpeq_f32(denom);
                inv = vmulq_f32(inv, vrecpsq_f32(denom, inv));
                inv = vmulq_f32(inv, vrecpsq_f32(denom, inv));
                vst1q_f32(gate.add(i), vmulq_f32(vmulq_f32(g, inv), vld1q_f32(up.add(i))));
                i += 4;
            }
            while i < n {
                let g = *gate.add(i);
                *gate.add(i) = g / (1.0 + (-g).exp()) * *up.add(i);
                i += 1;
            }
        }
    }

    /// gate[i] = gelu(gate[i]) * up[i] (the tanh approximation), in place.
    pub unsafe fn gelu_mul_f32(gate: *mut f32, up: *const f32, n: usize) {
        // 0.5 x (1 + tanh(z)) with z = sqrt(2/pi) (x + 0.044715 x^3), and
        // 1 + tanh(z) = 2 / (1 + exp(-2z)): gelu = x / (1 + exp(-2z)).
        // SAFETY: n values of each.
        unsafe {
            let mut i = 0;
            while i + 4 <= n {
                let x = vld1q_f32(gate.add(i));
                let x3 = vmulq_f32(vmulq_f32(x, x), x);
                let z = vmulq_n_f32(vfmaq_n_f32(x, x3, 0.044715), 0.7978845608);
                let denom = vaddq_f32(vdupq_n_f32(1.0), exp_f32x4(vmulq_n_f32(z, -2.0)));
                let mut inv = vrecpeq_f32(denom);
                inv = vmulq_f32(inv, vrecpsq_f32(denom, inv));
                inv = vmulq_f32(inv, vrecpsq_f32(denom, inv));
                vst1q_f32(gate.add(i), vmulq_f32(vmulq_f32(x, inv), vld1q_f32(up.add(i))));
                i += 4;
            }
            while i < n {
                let x = *gate.add(i);
                let inner = fmadd(0.044715 * x * x, x, x); // x + 0.044715 x x x, contracted as clang did
                *gate.add(i) = 0.5 * x * (1.0 + (0.7978845608 * inner).tanh()) * *up.add(i);
                i += 1;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::excessive_precision)] // the C++ constants, spelled as there
mod portable {
    use super::cxx_max;
    use crate::half::{float_to_half, half_to_float};

    pub unsafe fn dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
        const LANES: usize = 16;
        let mut lanes = [0.0f32; LANES];
        let mut i = 0;
        // SAFETY: n values of each.
        unsafe {
            while i + LANES <= n {
                for (j, lane) in lanes.iter_mut().enumerate() {
                    *lane += *a.add(i + j) * *b.add(i + j);
                }
                i += LANES;
            }
            let mut sum = 0.0f32;
            while i < n {
                sum += *a.add(i) * *b.add(i);
                i += 1;
            }
            for lane in lanes {
                sum += lane;
            }
            sum
        }
    }

    /// dot_f32 of a bfloat16 row, widened as it is read (exact): bit-identical
    /// to dot_f32 of the widened row.
    pub unsafe fn dot_bf16_f32(a: *const u16, b: *const f32, n: usize) -> f32 {
        const LANES: usize = 16;
        let mut lanes = [0.0f32; LANES];
        let mut i = 0;
        let w = |i: usize| crate::half::bfloat_to_float(unsafe { a.add(i).read_unaligned() });
        // SAFETY: n values of each.
        unsafe {
            while i + LANES <= n {
                for (j, lane) in lanes.iter_mut().enumerate() {
                    *lane += w(i + j) * *b.add(i + j);
                }
                i += LANES;
            }
            let mut sum = 0.0f32;
            while i < n {
                sum += w(i) * *b.add(i);
                i += 1;
            }
            for lane in lanes {
                sum += lane;
            }
            sum
        }
    }

    pub unsafe fn axpy_f32(scale: f32, x: *const f32, out: *mut f32, n: usize) {
        for i in 0..n {
            // SAFETY: n values of each.
            unsafe { *out.add(i) += scale * *x.add(i) };
        }
    }

    pub unsafe fn store_f16(x: *const f32, out: *mut u16, n: usize) {
        for i in 0..n {
            // SAFETY: n values of each.
            unsafe { *out.add(i) = float_to_half(*x.add(i)) };
        }
    }

    pub unsafe fn load_f16(x: *const u16, out: *mut f32, n: usize) {
        for i in 0..n {
            // SAFETY: n values of each.
            unsafe { *out.add(i) = half_to_float(*x.add(i)) };
        }
    }

    pub unsafe fn scores_f32(
        queries: *const *const f32,
        nq: usize,
        keys: *const u16,
        key_stride: usize,
        np: usize,
        dim: usize,
        scale: f32,
        scores: *const *mut f32,
    ) {
        let mut key = vec![0.0f32; dim];
        for p in 0..np {
            // SAFETY: the caller's shapes.
            unsafe {
                load_f16(keys.add(p * key_stride), key.as_mut_ptr(), dim);
                for i in 0..nq {
                    *(*scores.add(i)).add(p) = dot_f32(*queries.add(i), key.as_ptr(), dim) * scale;
                }
            }
        }
    }

    pub unsafe fn weighted_sum_f32(
        values: *const u16,
        value_stride: usize,
        count: usize,
        weights: *const f32,
        stride: usize,
        heads: usize,
        dim: usize,
        out: *mut f32,
    ) {
        let mut v = vec![0.0f32; dim];
        // SAFETY: the caller's shapes.
        unsafe {
            std::ptr::write_bytes(out, 0, heads * dim);
            for p in 0..count {
                load_f16(values.add(p * value_stride), v.as_mut_ptr(), dim);
                for h in 0..heads {
                    axpy_f32(*weights.add(h * stride + p), v.as_ptr(), out.add(h * dim), dim);
                }
            }
        }
    }

    pub unsafe fn softmax_f32(p: *mut f32, n: usize) {
        // SAFETY: n values.
        if n == 0 {
            return;
        }
        let x = unsafe { std::slice::from_raw_parts_mut(p, n) };
        // std::max_element: the first of the largest, compared with <.
        let mut max = x[0];
        for &v in x.iter() {
            max = cxx_max(max, v);
        }
        let mut sum = 0.0f64;
        for v in x.iter_mut() {
            *v = (*v - max).exp();
            sum += *v as f64;
        }
        let scale = (1.0 / sum) as f32;
        for v in x.iter_mut() {
            *v *= scale;
        }
    }

    pub unsafe fn silu_mul_f32(gate: *mut f32, up: *const f32, n: usize) {
        for i in 0..n {
            // SAFETY: n values of each.
            unsafe {
                let g = *gate.add(i);
                *gate.add(i) = g / (1.0 + (-g).exp()) * *up.add(i);
            }
        }
    }

    pub unsafe fn gelu_mul_f32(gate: *mut f32, up: *const f32, n: usize) {
        for i in 0..n {
            // SAFETY: n values of each.
            unsafe {
                let x = *gate.add(i);
                *gate.add(i) = 0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh()) * *up.add(i);
            }
        }
    }
}
