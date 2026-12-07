#pragma once
// The C ABI of the quantised formats (rust/src/ffi_quant.rs, over the
// brisk-kernels crate in rust/kernels). quant.h wraps these as the C++ API;
// include that instead. Formats cross as their brisk::WeightFormat numbers.
#include <cstddef>
#include <cstdint>

namespace brisk {
struct BlockQ4_0;
struct BlockQ4_0x4;
struct BlockQ4_1;
struct BlockQ5_0;
struct BlockQ5_0x4;
struct BlockQ8_0;
struct BlockQ4_K;
struct BlockQ4_Kx4;
struct BlockQ5_K;
struct BlockQ6_K;
struct BlockQ6_Kx4;
struct BlockQ8_K;
struct BlockTQ2_0;
struct BlockTQ2_0x4;
struct BlockTQ2_0x16;
}  // namespace brisk

extern "C" {

std::size_t brisk_rs_block_elements(std::uint32_t format);
std::size_t brisk_rs_block_bytes(std::uint32_t format);
bool brisk_rs_takes_q8_k(std::uint32_t format);
std::int32_t brisk_rs_activation_bits(std::uint32_t format);

float brisk_rs_half_to_float(std::uint16_t h);
std::uint16_t brisk_rs_float_to_half(float f);
// `count` halves (bfloat16 values) at `src`, any alignment, widened to floats.
void brisk_rs_widen_f16(const void* src, float* out, std::size_t count);
void brisk_rs_widen_bf16(const void* src, float* out, std::size_t count);

void brisk_rs_quantize_q8_0(const float* x, brisk::BlockQ8_0* out, std::size_t count);
void brisk_rs_quantize_q8_k(const float* x, brisk::BlockQ8_K* out, std::size_t count, std::int32_t bits);

void brisk_rs_dequantize_q4_0(const brisk::BlockQ4_0* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_iq4_nl(const brisk::BlockQ4_0* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_q4_1(const brisk::BlockQ4_1* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_q5_0(const brisk::BlockQ5_0* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_q8_0(const brisk::BlockQ8_0* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_q4_k(const brisk::BlockQ4_K* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_q5_k(const brisk::BlockQ5_K* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_q6_k(const brisk::BlockQ6_K* blocks, float* out, std::size_t count);
void brisk_rs_dequantize_tq2_0(const brisk::BlockTQ2_0* blocks, float* out, std::size_t count);

void brisk_rs_repack_q4_0x4(const brisk::BlockQ4_0* in, std::size_t rows, std::size_t blocks, brisk::BlockQ4_0x4* out);
void brisk_rs_repack_q5_0x4(const brisk::BlockQ5_0* in, std::size_t rows, std::size_t blocks, brisk::BlockQ5_0x4* out);
void brisk_rs_repack_tq2_0x4(const brisk::BlockTQ2_0* in, std::size_t rows, std::size_t blocks,
                             brisk::BlockTQ2_0x4* out);
void brisk_rs_repack_tq2_0x16(const brisk::BlockTQ2_0* in, std::size_t rows, std::size_t blocks,
                              brisk::BlockTQ2_0x16* out);
void brisk_rs_repack_tq2_0x16_scalar(const brisk::BlockTQ2_0* in, std::size_t rows, std::size_t blocks,
                                     brisk::BlockTQ2_0x16* out);
void brisk_rs_repack_q4_kx4(const brisk::BlockQ4_K* in, std::size_t rows, std::size_t blocks, brisk::BlockQ4_Kx4* out);
void brisk_rs_repack_q6_kx4(const brisk::BlockQ6_K* in, std::size_t rows, std::size_t blocks, brisk::BlockQ6_Kx4* out);

void brisk_rs_dequantize_q4_0x4_row(const brisk::BlockQ4_0x4* group, std::size_t row_in_group, float* out,
                                    std::size_t count);
void brisk_rs_dequantize_q5_0x4_row(const brisk::BlockQ5_0x4* group, std::size_t row_in_group, float* out,
                                    std::size_t count);
void brisk_rs_dequantize_tq2_0x4_row(const brisk::BlockTQ2_0x4* group, std::size_t row_in_group, float* out,
                                     std::size_t count);
void brisk_rs_dequantize_tq2_0x16_row(const brisk::BlockTQ2_0x16* group, std::size_t row_in_group, float* out,
                                      std::size_t count);
void brisk_rs_dequantize_q4_kx4_row(const brisk::BlockQ4_Kx4* group, std::size_t row_in_group, float* out,
                                    std::size_t count);
void brisk_rs_dequantize_q6_kx4_row(const brisk::BlockQ6_Kx4* group, std::size_t row_in_group, float* out,
                                    std::size_t count);

}  // extern "C"
