#pragma once
// The C ABI of the CPU kernels (rust/src/ffi_kernels.rs, over the
// brisk-kernels crate in rust/kernels). kernels.h and kernels_f32.h wrap these
// as the C++ API; include those instead. Conventions as in rust_ffi.h.
#include "rust_ffi.h"

namespace brisk::kernels {
struct KernelSet;  // kernels.h; the Rust side writes it field for field
}

extern "C" {

// The kernel function types (kernels.h documents them).
typedef void (*BriskMatvec)(const void* w, std::size_t rows, std::size_t cols, const void* x, float* out);
typedef void (*BriskMatmul)(const void* w, std::size_t rows, std::size_t cols, const void* x, std::size_t n, float* out,
                            std::size_t out_stride);
typedef void (*BriskPrepare)(const void* x, std::size_t n, std::size_t blocks, void* out);
typedef std::size_t (*BriskPreparedBytes)(std::size_t n, std::size_t blocks);

// False for F32 (no quantised kernels) or a number that is no format.
bool brisk_rs_kernels_for(std::uint32_t format, brisk::kernels::KernelSet* out);
bool brisk_rs_generic_kernels(std::uint32_t format, brisk::kernels::KernelSet* out);
struct RsNamedKernels;  // defined in kernels.h, after KernelSet
// Writes up to `cap` sets (best last) and returns how many the CPU has.
std::size_t brisk_rs_neon_kernels(std::uint32_t format, RsNamedKernels* out, std::size_t cap);
RsStr brisk_rs_kernel_set_name();  // static
bool brisk_rs_prefers_q4_0x4();

float brisk_rs_dot_f32(const float* a, const float* b, std::size_t n);
void brisk_rs_axpy_f32(float scale, const float* x, float* out, std::size_t n);
void brisk_rs_softmax_f32(float* x, std::size_t n);
void brisk_rs_silu_mul_f32(float* gate, const float* up, std::size_t n);
void brisk_rs_gelu_mul_f32(float* gate, const float* up, std::size_t n);
void brisk_rs_store_f16(const float* x, std::uint16_t* out, std::size_t n);
void brisk_rs_load_f16(const std::uint16_t* x, float* out, std::size_t n);
void brisk_rs_scores_f32(const float* const* queries, std::size_t nq, const std::uint16_t* keys, std::size_t key_stride,
                         std::size_t np, std::size_t dim, float scale, float* const* scores);
void brisk_rs_weighted_sum_f32(const std::uint16_t* values, std::size_t value_stride, std::size_t count,
                               const float* weights, std::size_t stride, std::size_t heads, std::size_t dim,
                               float* out);

}  // extern "C"
