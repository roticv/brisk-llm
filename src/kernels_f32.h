#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "rust_ffi_kernels.h"

// Float vector routines used by attention and the norms: NEON on AArch64,
// plain loops elsewhere. In Rust (rust/kernels/src/f32.rs).

namespace brisk::kernels {

inline float dot_f32(const float* a, const float* b, std::size_t n) { return brisk_rs_dot_f32(a, b, n); }
// out[i] += scale * x[i]
inline void axpy_f32(float scale, const float* x, float* out, std::size_t n) { brisk_rs_axpy_f32(scale, x, out, n); }
// x[i] = exp(x[i] - max(x)) / sum, in place.
inline void softmax_f32(std::span<float> x) { brisk_rs_softmax_f32(x.data(), x.size()); }

// Gated activations, in place on `gate`: gate[i] = f(gate[i]) * up[i] with
// f = SiLU or the tanh-approximation GELU. Vectorised on NEON (about 1e-6
// absolute error from the polynomial exp).
inline void silu_mul_f32(float* gate, const float* up, std::size_t n) { brisk_rs_silu_mul_f32(gate, up, n); }
inline void gelu_mul_f32(float* gate, const float* up, std::size_t n) { brisk_rs_gelu_mul_f32(gate, up, n); }

// The K/V cache holds half-precision values (IEEE binary16 bits); the
// attention kernels widen them as they read. Writes `n` floats as halves.
inline void store_f16(const float* x, std::uint16_t* out, std::size_t n) { brisk_rs_store_f16(x, out, n); }
inline void load_f16(const std::uint16_t* x, float* out, std::size_t n) { brisk_rs_load_f16(x, out, n); }

// Attention's score step: scores[q][p] = scale * dot(queries[q], keys[p]) for
// `nq` query vectors against `np` half-precision key rows (stride key_stride
// elements), all of `dim` values (a multiple of 4). Query q's row of scores is
// written to scores[q]. Register-blocked 4x4 on NEON.
inline void scores_f32(const float* const* queries, std::size_t nq, const std::uint16_t* keys, std::size_t key_stride,
                       std::size_t np, std::size_t dim, float scale, float* const* scores) {
    brisk_rs_scores_f32(queries, nq, keys, key_stride, np, dim, scale, scores);
}

// Attention's value step for `heads` query heads sharing one cached value
// head: out[h] = sum over p < count of weights[h * stride + p] * v[p], where
// v[p] is at values + p * value_stride (half precision) and all vectors have
// `dim` values (a multiple of 32). `out` is overwritten.
inline void weighted_sum_f32(const std::uint16_t* values, std::size_t value_stride, std::size_t count,
                             const float* weights, std::size_t stride, std::size_t heads, std::size_t dim, float* out) {
    brisk_rs_weighted_sum_f32(values, value_stride, count, weights, stride, heads, dim, out);
}

}  // namespace brisk::kernels
