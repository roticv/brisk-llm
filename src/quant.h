#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "rust_ffi_quant.h"

// Quantised block formats, laid out exactly as in GGUF/ggml so weights can be
// used straight from the file. The conversions are in Rust (rust/kernels:
// src/quant.rs, src/half.rs); the functions here forward to them. The Rust
// side mirrors these structs field for field and asserts the same sizes.

namespace brisk {

constexpr std::size_t kBlockSize = 32;  // weights per block for Q4_0 and Q8_0

// Storage formats of weight matrices that the engine can multiply by.
// Q4_0x4 is Q4_0 repacked at load time (see BlockQ4_0x4); it never appears in
// files. The numbers are the Rust WeightFormat's.
enum class WeightFormat : std::uint32_t {
    F32 = 0,
    Q4_0 = 1,
    Q4_1 = 2,
    Q5_0 = 3,
    Q8_0 = 4,
    Q4_K = 5,
    Q5_K = 6,
    Q6_K = 7,
    Q4_0x4 = 8,
    Q5_0x4 = 9,
    TQ2_0 = 10,
    TQ2_0x4 = 11,
    TQ2_0x16 = 12,
    Q4_Kx4 = 13,
    Q6_Kx4 = 14
};

// Weights per block and bytes per block (per row for the grouped layouts) of a quantised format.
inline std::size_t block_elements(WeightFormat format) {
    return brisk_rs_block_elements(static_cast<std::uint32_t>(format));
}
inline std::size_t block_bytes(WeightFormat format) { return brisk_rs_block_bytes(static_cast<std::uint32_t>(format)); }
// True when the format's kernels take Q8_K activations rather than Q8_0.
inline bool takes_q8_k(WeightFormat format) { return brisk_rs_takes_q8_k(static_cast<std::uint32_t>(format)); }

// 32 weights as 4-bit values in [0, 16) with a shared half-precision scale:
// weight = (q - 8) * d. The low nibbles hold weights 0-15, the high nibbles 16-31.
struct BlockQ4_0 {
    std::uint16_t d;
    std::uint8_t qs[kBlockSize / 2];
};
static_assert(sizeof(BlockQ4_0) == 18);

// One block from each of four consecutive rows, interleaved for the NEON
// kernels: 16-byte vector k (k = 0..3) covers rows 2(k/2) and 2(k/2)+1. Its
// bytes 0-7 hold row 2(k/2)'s elements 8(k%2)..+7 in the low nibbles and
// elements 16+8(k%2)..+7 in the high nibbles; bytes 8-15 the same for the
// next row. So one load, one AND and one shift give two vectors each holding
// [8 elements of row a | 8 elements of row b], the shape smmla and sdot want.
struct BlockQ4_0x4 {
    std::uint16_t d[4];
    std::uint8_t qs[64];
};
static_assert(sizeof(BlockQ4_0x4) == 72);

// Repacks `rows` (a multiple of 4) rows of `blocks` Q4_0 blocks each.
inline void repack_q4_0x4(const BlockQ4_0* in, std::size_t rows, std::size_t blocks, BlockQ4_0x4* out) {
    brisk_rs_repack_q4_0x4(in, rows, blocks, out);
}
inline void dequantize_q4_0x4_row(const BlockQ4_0x4* group, std::size_t row_in_group, float* out, std::size_t count) {
    brisk_rs_dequantize_q4_0x4_row(group, row_in_group, out, count);
}

// 32 values as signed 8-bit with a shared half-precision scale: value = q * d.
// Activations are quantised to this format before the integer dot products.
struct BlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[kBlockSize];
};
static_assert(sizeof(BlockQ8_0) == 34);

// 32 weights as 4-bit values with a scale and an offset: weight = q * d + m.
struct BlockQ4_1 {
    std::uint16_t d;
    std::uint16_t m;
    std::uint8_t qs[kBlockSize / 2];
};
static_assert(sizeof(BlockQ4_1) == 20);

// 32 weights as 5-bit values: the low 4 bits as in Q4_0, the fifth bit of
// weight i at bit i of qh (as a little-endian 32-bit word): weight = (q - 16) * d.
struct BlockQ5_0 {
    std::uint16_t d;
    std::uint8_t qh[4];
    std::uint8_t qs[kBlockSize / 2];
};
static_assert(sizeof(BlockQ5_0) == 22);

// Four Q5_0 rows' block: the low nibbles laid out as in Q4_0x4, and the
// fifth bits in qh, four bytes per 16-byte nibble vector k: byte 4k + i holds
// bit j for lane 8 (i % 2) + j of that vector's low-nibble (i < 2) or
// high-nibble (i >= 2) elements. weight = (q - 16) * d.
struct BlockQ5_0x4 {
    std::uint16_t d[4];
    std::uint8_t qs[64];
    std::uint8_t qh[16];
};
static_assert(sizeof(BlockQ5_0x4) == 88);

inline void repack_q5_0x4(const BlockQ5_0* in, std::size_t rows, std::size_t blocks, BlockQ5_0x4* out) {
    brisk_rs_repack_q5_0x4(in, rows, blocks, out);
}
inline void dequantize_q5_0x4_row(const BlockQ5_0x4* group, std::size_t row_in_group, float* out, std::size_t count) {
    brisk_rs_dequantize_q5_0x4_row(group, row_in_group, out, count);
}

constexpr std::size_t kSuperBlockSize = 256;  // weights per block for the K-quants

// 256 weights in 8 sub-blocks of 32. Each sub-block has a 6-bit scale and
// 6-bit minimum packed into `scales`; weight = d * scale * q - dmin * min.
struct BlockQ4_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[kSuperBlockSize / 2];
};
static_assert(sizeof(BlockQ4_K) == 144);

// Q4_K with a fifth bit per weight: bit j of qh[i] (j = 2 * chunk for the
// low-nibble sub-block of chunk, 2 * chunk + 1 for the high-nibble one)
// is the high bit of weight i of that sub-block.
struct BlockQ5_K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[kSuperBlockSize / 8];
    std::uint8_t qs[kSuperBlockSize / 2];
};
static_assert(sizeof(BlockQ5_K) == 176);

// 256 weights as 6-bit values (low 4 bits in ql, high 2 in qh) in 16
// sub-blocks of 16 with signed 8-bit scales: weight = d * scale * (q - 32).
struct BlockQ6_K {
    std::uint8_t ql[kSuperBlockSize / 2];
    std::uint8_t qh[kSuperBlockSize / 4];
    std::int8_t scales[kSuperBlockSize / 16];
    std::uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

// 256 ternary weights (-1, 0, 1) as 2-bit values 0..2 with a half-precision
// scale: weight = (q - 1) * d. Bytes j..j+31 (j = 0 or 32) hold, in bit pairs
// 2l..2l+1 (l = 0..3), elements 128(j/32) + 32l + m for byte j + m.
struct BlockTQ2_0 {
    std::uint8_t qs[kSuperBlockSize / 4];
    std::uint16_t d;
};
static_assert(sizeof(BlockTQ2_0) == 66);

// One TQ2_0 block from each of four consecutive rows, interleaved for smmla.
// For row pair rp (rows 2rp, 2rp+1), vector v (0..7) of qs[128 * rp ..] packs
// four chunks: bit pair 2l..2l+1 (l = 0..3) of its 16 bytes holds chunk
// c = 4v + l, i.e. [row 2rp elements 8c..8c+7 | row 2rp+1 elements 8c..8c+7].
struct BlockTQ2_0x4 {
    std::uint8_t qs[256];
    std::uint16_t d[4];
};
static_assert(sizeof(BlockTQ2_0x4) == 264);

// Repacks `rows` (a multiple of 4) rows of `blocks` TQ2_0 blocks each.
inline void repack_tq2_0x4(const BlockTQ2_0* in, std::size_t rows, std::size_t blocks, BlockTQ2_0x4* out) {
    brisk_rs_repack_tq2_0x4(in, rows, blocks, out);
}

// Ternary weights of 16 consecutive rows, one 256-column block each, for the
// lookup-table kernel: the block's 128 column pairs, taken two at a time, give
// 64 chunks of 16 bytes; byte i of chunk k holds row i's index for pair 2k in
// the low nibble and for pair 2k + 1 in the high, the index being w0 * 3 + w1
// with the codes 0..2. Then the 16 rows' scales. Same bytes per row as TQ2_0.
struct BlockTQ2_0x16 {
    std::uint8_t qs[1024];
    std::uint16_t d[16];
};
static_assert(sizeof(BlockTQ2_0x16) == 1056);

// Repacks `rows` (a multiple of 16) rows of `blocks` TQ2_0 blocks each.
inline void repack_tq2_0x16(const BlockTQ2_0* in, std::size_t rows, std::size_t blocks, BlockTQ2_0x16* out) {
    brisk_rs_repack_tq2_0x16(in, rows, blocks, out);
}
// The reference the vector repack must match byte for byte.
inline void repack_tq2_0x16_scalar(const BlockTQ2_0* in, std::size_t rows, std::size_t blocks, BlockTQ2_0x16* out) {
    brisk_rs_repack_tq2_0x16_scalar(in, rows, blocks, out);
}
inline void dequantize_tq2_0x16_row(const BlockTQ2_0x16* group, std::size_t row_in_group, float* out,
                                    std::size_t count) {
    brisk_rs_dequantize_tq2_0x16_row(group, row_in_group, out, count);
}

inline void dequantize_tq2_0x4_row(const BlockTQ2_0x4* group, std::size_t row_in_group, float* out, std::size_t count) {
    brisk_rs_dequantize_tq2_0x4_row(group, row_in_group, out, count);
}

// One Q4_K block from each of four consecutive rows, interleaved for the
// NEON kernels. A chunk is 8 consecutive elements of a row. For row pair rp
// (rows 2rp, 2rp+1) and sub-block sb (32 elements = chunks 0..3), the 32 bytes
// at qs[256 rp + 32 sb] are two 16-byte vectors v = 0, 1; byte k of vector v
// holds element k % 8 of chunk v (low nibble) and of chunk v + 2 (high
// nibble), of row 2rp for k < 8 and row 2rp+1 for k >= 8. So one load, one
// AND and one shift give two [row a chunk | row b chunk] vectors. Scales and
// minimums are copied per row unchanged.
struct BlockQ4_Kx4 {
    std::uint8_t qs[512];
    std::uint8_t scales[4][12];
    std::uint16_t d[4];
    std::uint16_t dmin[4];
};
static_assert(sizeof(BlockQ4_Kx4) == 576);

// One Q6_K block from each of four consecutive rows. Per row pair rp and
// 64-element group g (chunks 0..7): `low[rp][g]` holds the low four bits of
// each value as four vectors, vector v's low nibbles being chunk v and its
// high nibbles chunk v + 4, rows split by halves as above; `high[rp][g]`
// holds the top two bits as two vectors, bit pair l (0..3) of vector v
// being chunk 4v + l. Values are 0..63 with the offset of 32 still included.
struct BlockQ6_Kx4 {
    std::uint8_t low[2][4][64];
    std::uint8_t high[2][4][32];
    std::int8_t scales[4][16];
    std::uint16_t d[4];
};
static_assert(sizeof(BlockQ6_Kx4) == 512 + 256 + 64 + 8);

inline void repack_q4_kx4(const BlockQ4_K* in, std::size_t rows, std::size_t blocks, BlockQ4_Kx4* out) {
    brisk_rs_repack_q4_kx4(in, rows, blocks, out);
}
inline void dequantize_q4_kx4_row(const BlockQ4_Kx4* group, std::size_t row_in_group, float* out, std::size_t count) {
    brisk_rs_dequantize_q4_kx4_row(group, row_in_group, out, count);
}
inline void repack_q6_kx4(const BlockQ6_K* in, std::size_t rows, std::size_t blocks, BlockQ6_Kx4* out) {
    brisk_rs_repack_q6_kx4(in, rows, blocks, out);
}
inline void dequantize_q6_kx4_row(const BlockQ6_Kx4* group, std::size_t row_in_group, float* out, std::size_t count) {
    brisk_rs_dequantize_q6_kx4_row(group, row_in_group, out, count);
}

// Activations for the K-quants: 256 signed 8-bit values with a float scale,
// plus the sum of each group of 16, which the kernels need for the offsets.
struct BlockQ8_K {
    float d;
    std::int8_t qs[kSuperBlockSize];
    std::int16_t bsums[kSuperBlockSize / 16];
};
static_assert(sizeof(BlockQ8_K) == 292);

inline float half_to_float(std::uint16_t h) { return brisk_rs_half_to_float(h); }
inline std::uint16_t float_to_half(float f) { return brisk_rs_float_to_half(f); }  // round to nearest, ties to even
// `count` halves (bfloat16 values) at `src`, which need not be aligned (tensor bytes), as floats.
inline void widen_f16(const void* src, float* out, std::size_t count) { brisk_rs_widen_f16(src, out, count); }
inline void widen_bf16(const void* src, float* out, std::size_t count) { brisk_rs_widen_bf16(src, out, count); }

// `count` must be a multiple of the format's block size.
inline void quantize_q8_0(const float* x, BlockQ8_0* out, std::size_t count) { brisk_rs_quantize_q8_0(x, out, count); }
inline void quantize_q8_k(const float* x, BlockQ8_K* out, std::size_t count, int bits = 8) {
    brisk_rs_quantize_q8_k(x, out, count, bits);
}
inline void dequantize_q4_0(const BlockQ4_0* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_q4_0(blocks, out, count);
}
// IQ4_NL: Q4_0's block layout, each nibble an index into a fixed non-linear table
// (ggml's kvalues_iq4nl). Only rows are fetched (Qwen4's n-gram table); there is no kernel.
inline void dequantize_iq4_nl(const BlockQ4_0* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_iq4_nl(blocks, out, count);
}
inline void dequantize_q4_1(const BlockQ4_1* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_q4_1(blocks, out, count);
}
inline void dequantize_q5_0(const BlockQ5_0* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_q5_0(blocks, out, count);
}
inline void dequantize_q8_0(const BlockQ8_0* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_q8_0(blocks, out, count);
}
inline void dequantize_q4_k(const BlockQ4_K* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_q4_k(blocks, out, count);
}
inline void dequantize_q5_k(const BlockQ5_K* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_q5_k(blocks, out, count);
}
inline void dequantize_q6_k(const BlockQ6_K* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_q6_k(blocks, out, count);
}
inline void dequantize_tq2_0(const BlockTQ2_0* blocks, float* out, std::size_t count) {
    brisk_rs_dequantize_tq2_0(blocks, out, count);
}

// Activation bits a format's kernels take: 8, or 7 for the lookup-table ternary
// layout (a pair's partial sum must fit a byte; it costs BitNet 0.08% perplexity).
inline int activation_bits(WeightFormat format) { return brisk_rs_activation_bits(static_cast<std::uint32_t>(format)); }

// The scalar dot products the generic kernels are built from (src/quant_dot.cpp).

template <typename Block>
constexpr std::size_t block_elements_of() {
    return std::is_same_v<Block, BlockQ4_0> || std::is_same_v<Block, BlockQ4_1> || std::is_same_v<Block, BlockQ5_0> ||
                           std::is_same_v<Block, BlockQ8_0> || std::is_same_v<Block, BlockQ4_0x4> ||
                           std::is_same_v<Block, BlockQ5_0x4>
                   ? kBlockSize
                   : kSuperBlockSize;  // Q4_K, Q6_K, TQ2_0 and the grouped K-quant layouts
}

// Decodes the 256 6-bit values of a Q6_K block, offset removed, in weight order.
void unpack_q6_k(const BlockQ6_K& block, std::int8_t* q);

// Dot products of one weight row with quantised activations, over `blocks` blocks.
float dot_q4_0_q8_0(const BlockQ4_0* w, const BlockQ8_0* x, std::size_t blocks);
// All four rows of a packed group at once: out[0..3].
void dot_q4_0x4_q8_0(const BlockQ4_0x4* w, const BlockQ8_0* x, std::size_t blocks, float out[4]);
void dot_q5_0x4_q8_0(const BlockQ5_0x4* w, const BlockQ8_0* x, std::size_t blocks, float out[4]);
float dot_q4_1_q8_0(const BlockQ4_1* w, const BlockQ8_0* x, std::size_t blocks);
float dot_q5_0_q8_0(const BlockQ5_0* w, const BlockQ8_0* x, std::size_t blocks);
float dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks);
float dot_q4_k_q8_k(const BlockQ4_K* w, const BlockQ8_K* x, std::size_t blocks);
float dot_q5_k_q8_k(const BlockQ5_K* w, const BlockQ8_K* x, std::size_t blocks);
float dot_q6_k_q8_k(const BlockQ6_K* w, const BlockQ8_K* x, std::size_t blocks);
float dot_tq2_0_q8_k(const BlockTQ2_0* w, const BlockQ8_K* x, std::size_t blocks);
// All four rows of a packed ternary group at once: out[0..3].
void dot_tq2_0x4_q8_k(const BlockTQ2_0x4* w, const BlockQ8_K* x, std::size_t blocks, float out[4]);
// The 16 rows of a lookup-layout group against one activation row (exact, any activation width).
void dot_tq2_0x16_q8_k(const BlockTQ2_0x16* w, const BlockQ8_K* x, std::size_t blocks, float out[16]);
void dot_q4_kx4_q8_k(const BlockQ4_Kx4* w, const BlockQ8_K* x, std::size_t blocks, float out[4]);
void dot_q6_kx4_q8_k(const BlockQ6_Kx4* w, const BlockQ8_K* x, std::size_t blocks, float out[4]);

// Unpacks the 6-bit scale and minimum of sub-block j (0-7) of a Q4_K block.
inline void q4_k_scale_min(const std::uint8_t* scales, int j, std::uint8_t& scale, std::uint8_t& min) {
    if (j < 4) {
        scale = scales[j] & 63;
        min = scales[j + 4] & 63;
    } else {
        scale = static_cast<std::uint8_t>((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4));
        min = static_cast<std::uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

}  // namespace brisk
