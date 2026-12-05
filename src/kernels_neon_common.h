#pragma once

// Shared by the NEON kernel variants. Each variant supplies the 8-bit block
// dot product; everything around it (nibble unpacking, scales, accumulation)
// is the same.

#include <arm_neon.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "quant.h"

namespace brisk::kernels::neon {

inline void unpack_q4_0(const BlockQ4_0& block, int8x16_t& low, int8x16_t& high) {
    const uint8x16_t packed = vld1q_u8(block.qs);
    const int8x16_t eight = vdupq_n_s8(8);
    low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0x0F))), eight);
    high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
}

// Product of the four blocks' weight and activation scales, converted from
// half precision in hardware.
// DotBlock(w_low, w_high, x) returns the 32 products of one block as four
// 32-bit partial sums. Unpack(block, low, high) gives a block's 32 weights as
// two signed 8-bit vectors; the plain formats (Q4_0, Q5_0, Q8_0) share the
// row kernels below through it.
inline void unpack_q8_0(const BlockQ8_0& block, int8x16_t& low, int8x16_t& high) {
    low = vld1q_s8(block.qs);
    high = vld1q_s8(block.qs + 16);
}

template <typename Block>
inline float32x4_t scales4(const Block* w, const BlockQ8_0* x) {
    uint16x4_t wd = vdup_n_u16(w[0].d);
    wd = vset_lane_u16(w[1].d, wd, 1);
    wd = vset_lane_u16(w[2].d, wd, 2);
    wd = vset_lane_u16(w[3].d, wd, 3);
    uint16x4_t xd = vdup_n_u16(x[0].d);
    xd = vset_lane_u16(x[1].d, xd, 1);
    xd = vset_lane_u16(x[2].d, xd, 2);
    xd = vset_lane_u16(x[3].d, xd, 3);
    return vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(wd)), vcvt_f32_f16(vreinterpret_f16_u16(xd)));
}

template <typename Block>
inline float scale1(const Block& w, const BlockQ8_0& x) {
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(w.d))), 0) *
           vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(x.d))), 0);
}

template <typename Block, typename Unpack, typename DotBlock>
inline float dot_row_any(const Block* w, const BlockQ8_0* x, std::size_t blocks, Unpack unpack, DotBlock dot_block) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    std::size_t b = 0;
    for (; b + 4 <= blocks; b += 4) {
        int8x16_t l0, h0, l1, h1, l2, h2, l3, h3;
        unpack(w[b], l0, h0);
        unpack(w[b + 1], l1, h1);
        unpack(w[b + 2], l2, h2);
        unpack(w[b + 3], l3, h3);
        const int32x4_t s0 = dot_block(l0, h0, x[b]);
        const int32x4_t s1 = dot_block(l1, h1, x[b + 1]);
        const int32x4_t s2 = dot_block(l2, h2, x[b + 2]);
        const int32x4_t s3 = dot_block(l3, h3, x[b + 3]);
        // One lane per block: [sum s0, sum s1, sum s2, sum s3]
        const int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        acc = vmlaq_f32(acc, vcvtq_f32_s32(sums), scales4(w + b, x + b));
    }
    float total = vaddvq_f32(acc);
    for (; b < blocks; ++b) {
        int8x16_t l, h;
        unpack(w[b], l, h);
        total += static_cast<float>(vaddvq_s32(dot_block(l, h, x[b]))) * scale1(w[b], x[b]);
    }
    return total;
}

template <typename DotBlock>
inline float dot_row(const BlockQ4_0* w, const BlockQ8_0* x, std::size_t blocks, DotBlock dot_block) {
    return dot_row_any(
            w, x, blocks, [](const BlockQ4_0& b, int8x16_t& l, int8x16_t& h) { unpack_q4_0(b, l, h); }, dot_block);
}

// One weight row against four activation rows. The weights are unpacked once
// per block and reused, which is what makes prompt processing compute-bound.
template <typename Block, typename Unpack, typename DotBlock>
inline void dot_row_x4_any(const Block* w, const BlockQ8_0* const x[4], std::size_t blocks, float out[4], Unpack unpack,
                           DotBlock dot_block) {
    float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    std::size_t b = 0;
    for (; b + 4 <= blocks; b += 4) {
        int8x16_t l0, h0, l1, h1, l2, h2, l3, h3;
        unpack(w[b], l0, h0);
        unpack(w[b + 1], l1, h1);
        unpack(w[b + 2], l2, h2);
        unpack(w[b + 3], l3, h3);
        uint16x4_t wd = vdup_n_u16(w[b].d);
        wd = vset_lane_u16(w[b + 1].d, wd, 1);
        wd = vset_lane_u16(w[b + 2].d, wd, 2);
        wd = vset_lane_u16(w[b + 3].d, wd, 3);
        const float32x4_t w_scales = vcvt_f32_f16(vreinterpret_f16_u16(wd));
        for (int t = 0; t < 4; ++t) {
            const BlockQ8_0* xt = x[t] + b;
            const int32x4_t s0 = dot_block(l0, h0, xt[0]);
            const int32x4_t s1 = dot_block(l1, h1, xt[1]);
            const int32x4_t s2 = dot_block(l2, h2, xt[2]);
            const int32x4_t s3 = dot_block(l3, h3, xt[3]);
            const int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            uint16x4_t xd = vdup_n_u16(xt[0].d);
            xd = vset_lane_u16(xt[1].d, xd, 1);
            xd = vset_lane_u16(xt[2].d, xd, 2);
            xd = vset_lane_u16(xt[3].d, xd, 3);
            const float32x4_t scales = vmulq_f32(w_scales, vcvt_f32_f16(vreinterpret_f16_u16(xd)));
            acc[t] = vmlaq_f32(acc[t], vcvtq_f32_s32(sums), scales);
        }
    }
    for (int t = 0; t < 4; ++t) {
        out[t] = vaddvq_f32(acc[t]);
    }
    for (; b < blocks; ++b) {
        int8x16_t l, h;
        unpack(w[b], l, h);
        for (int t = 0; t < 4; ++t) {
            out[t] += static_cast<float>(vaddvq_s32(dot_block(l, h, x[t][b]))) * scale1(w[b], x[t][b]);
        }
    }
}

template <typename DotBlock>
inline void dot_row_x4(const BlockQ4_0* w, const BlockQ8_0* const x[4], std::size_t blocks, float out[4],
                       DotBlock dot_block) {
    dot_row_x4_any(
            w, x, blocks, out, [](const BlockQ4_0& b, int8x16_t& l, int8x16_t& h) { unpack_q4_0(b, l, h); }, dot_block);
}

// Rows handled together per token tile in the batched kernels, so that the
// band's weights and one tile's activations both stay in L1 (the A72 has 32 KB).
constexpr std::size_t kRowBand = 8;

template <typename Block, typename Unpack, typename DotBlock>
inline void matmul_any(const Block* w, std::size_t rows, std::size_t cols, const BlockQ8_0* x, std::size_t n,
                       float* out, std::size_t out_stride, Unpack unpack, DotBlock dot_block) {
    const std::size_t blocks = cols / kBlockSize;
    for (std::size_t r0 = 0; r0 < rows; r0 += kRowBand) {
        const std::size_t r1 = std::min(rows, r0 + kRowBand);
        std::size_t t = 0;
        for (; t + 4 <= n; t += 4) {
            const BlockQ8_0* const xs[4] = {x + t * blocks, x + (t + 1) * blocks, x + (t + 2) * blocks,
                                            x + (t + 3) * blocks};
            for (std::size_t r = r0; r < r1; ++r) {
                float result[4];
                dot_row_x4_any(w + r * blocks, xs, blocks, result, unpack, dot_block);
                for (int i = 0; i < 4; ++i) {
                    out[(t + static_cast<std::size_t>(i)) * out_stride + r] = result[i];
                }
            }
        }
        for (; t < n; ++t) {
            for (std::size_t r = r0; r < r1; ++r) {
                out[t * out_stride + r] = dot_row_any(w + r * blocks, x + t * blocks, blocks, unpack, dot_block);
            }
        }
    }
}

template <typename DotBlock>
inline void matmul(const BlockQ4_0* w, std::size_t rows, std::size_t cols, const BlockQ8_0* x, std::size_t n,
                   float* out, std::size_t out_stride, DotBlock dot_block) {
    matmul_any(
            w, rows, cols, x, n, out, out_stride,
            [](const BlockQ4_0& b, int8x16_t& l, int8x16_t& h) { unpack_q4_0(b, l, h); }, dot_block);
}

// ---- K-quants -------------------------------------------------------------
//
// Dot16(w, x) returns the 16 products of two 8-bit vectors as four 32-bit
// partial sums; the variants differ only in how they compute it.

// Four consecutive halves as floats.
inline float32x4_t half4_to_float4(const std::uint16_t* h) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h))); }

inline float32x4_t half4_to_float(std::uint16_t h) { return vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))); }

// ---- Q4_1 -----------------------------------------------------------------
//
// weight = q * d + m, so dot = d_w d_x sum(q x) + m_w (d_x sum(x)). The
// nibbles stay unsigned; DotBlockU(w_low, w_high, x) must treat them so.

inline void unpack_q4_1(const BlockQ4_1& block, int8x16_t& low, int8x16_t& high) {
    const uint8x16_t packed = vld1q_u8(block.qs);
    low = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0x0F)));
    high = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
}

template <typename DotBlock>
inline float dot_row_q4_1(const BlockQ4_1* w, const BlockQ8_0* x, std::size_t blocks, DotBlock dot_block) {
    float total = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t l, h;
        unpack_q4_1(w[b], l, h);
        const float dx = vgetq_lane_f32(half4_to_float(x[b].d), 0);
        const std::int32_t xsum = vaddlvq_s8(vld1q_s8(x[b].qs)) + vaddlvq_s8(vld1q_s8(x[b].qs + 16));
        total +=
                static_cast<float>(vaddvq_s32(dot_block(l, h, x[b]))) * vgetq_lane_f32(half4_to_float(w[b].d), 0) * dx +
                vgetq_lane_f32(half4_to_float(w[b].m), 0) * (dx * static_cast<float>(xsum));
    }
    return total;
}

// ---- Q5_0 and Q8_0 --------------------------------------------------------
//
// Both unpack to the signed (low, high) halves that Q4_0's dot_block takes;
// the scale is d_w d_x per block as for Q4_0.

// The 16 fifth bits qh >> (16 half + lane), each moved to bit 4 of its lane.
inline uint8x16_t q5_high_bits(const std::uint8_t* qh, int half) {
    const int8x8_t shifts = {0, -1, -2, -3, -4, -5, -6, -7};  // right shifts by lane
    const uint8x8_t lo = vand_u8(vshl_u8(vdup_n_u8(qh[2 * half]), shifts), vdup_n_u8(1));
    const uint8x8_t hi = vand_u8(vshl_u8(vdup_n_u8(qh[2 * half + 1]), shifts), vdup_n_u8(1));
    return vshlq_n_u8(vcombine_u8(lo, hi), 4);
}

inline void unpack_q5_0(const BlockQ5_0& block, int8x16_t& low, int8x16_t& high) {
    const uint8x16_t packed = vld1q_u8(block.qs);
    const uint8x16_t offset = vdupq_n_u8(16);
    low = vreinterpretq_s8_u8(
            vsubq_u8(vorrq_u8(vandq_u8(packed, vdupq_n_u8(0x0F)), q5_high_bits(block.qh, 0)), offset));
    high = vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(vshrq_n_u8(packed, 4), q5_high_bits(block.qh, 1)), offset));
}

template <typename DotBlock>
inline float dot_row_q5_0(const BlockQ5_0* w, const BlockQ8_0* x, std::size_t blocks, DotBlock dot_block) {
    float total = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t l, h;
        unpack_q5_0(w[b], l, h);
        total += static_cast<float>(vaddvq_s32(dot_block(l, h, x[b]))) * vgetq_lane_f32(half4_to_float(w[b].d), 0) *
                 vgetq_lane_f32(half4_to_float(x[b].d), 0);
    }
    return total;
}

template <typename DotBlock>
inline float dot_row_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks, DotBlock dot_block) {
    float total = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        total += static_cast<float>(vaddvq_s32(dot_block(vld1q_s8(w[b].qs), vld1q_s8(w[b].qs + 16), x[b]))) *
                 vgetq_lane_f32(half4_to_float(w[b].d), 0) * vgetq_lane_f32(half4_to_float(x[b].d), 0);
    }
    return total;
}

// ---- Q5_0x4 ---------------------------------------------------------------

// The four 16-byte vectors of a Q5_0x4 block as unsigned 5-bit values
// (0..31): for vector k, out[k][0] holds the low-nibble elements and
// out[k][1] the high-nibble ones, each with its fifth bit in place. The
// bits come from qh by a table lookup that spreads each byte over 8 lanes
// and a bit test against the lane's mask.
inline void unpack_q5_0x4_u8(const BlockQ5_0x4& block, uint8x16_t out[4][2]) {
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    const uint8x16_t lane_bits = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t qh = vld1q_u8(block.qh);
    for (int k = 0; k < 4; ++k) {
        const uint8x16_t v = vld1q_u8(block.qs + 16 * k);
        const auto b = static_cast<std::uint8_t>(4 * k);
        const uint8x16_t idx_low = {b,
                                    b,
                                    b,
                                    b,
                                    b,
                                    b,
                                    b,
                                    b,
                                    static_cast<std::uint8_t>(b + 1),
                                    static_cast<std::uint8_t>(b + 1),
                                    static_cast<std::uint8_t>(b + 1),
                                    static_cast<std::uint8_t>(b + 1),
                                    static_cast<std::uint8_t>(b + 1),
                                    static_cast<std::uint8_t>(b + 1),
                                    static_cast<std::uint8_t>(b + 1),
                                    static_cast<std::uint8_t>(b + 1)};
        const uint8x16_t idx_high = vaddq_u8(idx_low, vdupq_n_u8(2));
        const uint8x16_t fifth_low = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, idx_low), lane_bits), vdupq_n_u8(0x10));
        const uint8x16_t fifth_high = vandq_u8(vtstq_u8(vqtbl1q_u8(qh, idx_high), lane_bits), vdupq_n_u8(0x10));
        out[k][0] = vorrq_u8(vandq_u8(v, low_mask), fifth_low);
        out[k][1] = vorrq_u8(vshrq_n_u8(v, 4), fifth_high);
    }
}

// Decodes a Q6_K block into 16 vectors of 16 signed values, offset removed,
// in weight order (so vector g holds the elements scaled by scales[g]).
inline void unpack_q6_k(const BlockQ6_K& block, int8x16_t q[16]) {
    const int8x16_t offset = vdupq_n_s8(32);
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    for (int half = 0; half < 2; ++half) {
        const std::uint8_t* ql = block.ql + half * 64;
        const std::uint8_t* qh = block.qh + half * 32;
        int8x16_t* out = q + half * 8;
        for (int v = 0; v < 2; ++v) {  // elements l = 16v .. 16v+15 of this half
            const uint8x16_t l0 = vld1q_u8(ql + 16 * v);
            const uint8x16_t l1 = vld1q_u8(ql + 32 + 16 * v);
            const uint8x16_t h = vld1q_u8(qh + 16 * v);
            const uint8x16_t q1 = vorrq_u8(vandq_u8(l0, low_mask), vshlq_n_u8(vandq_u8(h, vdupq_n_u8(3)), 4));
            const uint8x16_t q2 =
                    vorrq_u8(vandq_u8(l1, low_mask), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), vdupq_n_u8(3)), 4));
            const uint8x16_t q3 = vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), vdupq_n_u8(3)), 4));
            const uint8x16_t q4 = vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4));
            out[0 + v] = vsubq_s8(vreinterpretq_s8_u8(q1), offset);  // elements l
            out[2 + v] = vsubq_s8(vreinterpretq_s8_u8(q2), offset);  // elements l + 32
            out[4 + v] = vsubq_s8(vreinterpretq_s8_u8(q3), offset);  // elements l + 64
            out[6 + v] = vsubq_s8(vreinterpretq_s8_u8(q4), offset);  // elements l + 96
        }
    }
}

// Decodes a Q4_K block into 16 vectors of 16 unsigned nibbles in weight order
// (vectors 2j and 2j+1 are sub-block j) and its 8 scales and minimums.
inline void unpack_q4_k(const BlockQ4_K& block, int8x16_t q[16], std::uint8_t scales[8], std::uint8_t mins[8]) {
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    for (int chunk = 0; chunk < 4; ++chunk) {
        const uint8x16_t c0 = vld1q_u8(block.qs + chunk * 32);
        const uint8x16_t c1 = vld1q_u8(block.qs + chunk * 32 + 16);
        q[chunk * 4 + 0] = vreinterpretq_s8_u8(vandq_u8(c0, low_mask));
        q[chunk * 4 + 1] = vreinterpretq_s8_u8(vandq_u8(c1, low_mask));
        q[chunk * 4 + 2] = vreinterpretq_s8_u8(vshrq_n_u8(c0, 4));
        q[chunk * 4 + 3] = vreinterpretq_s8_u8(vshrq_n_u8(c1, 4));
    }
    for (int j = 0; j < 8; ++j) {
        q4_k_scale_min(block.scales, j, scales[j], mins[j]);
    }
}

// Decodes a Q5_K block like a Q4_K one, with the fifth bits from qh folded in.
inline void unpack_q5_k(const BlockQ5_K& block, int8x16_t q[16], std::uint8_t scales[8], std::uint8_t mins[8]) {
    const uint8x16_t low_mask = vdupq_n_u8(0x0F);
    const uint8x16_t one = vdupq_n_u8(1);
    uint8x16_t h0 = vld1q_u8(block.qh), h1 = vld1q_u8(block.qh + 16);
    for (int chunk = 0; chunk < 4; ++chunk) {
        const uint8x16_t c0 = vld1q_u8(block.qs + chunk * 32);
        const uint8x16_t c1 = vld1q_u8(block.qs + chunk * 32 + 16);
        // The chunk's two sub-blocks take the low two bits of qh (shifted down two per chunk).
        const uint8x16_t lo_bits0 = vshlq_n_u8(vandq_u8(h0, one), 4);
        const uint8x16_t lo_bits1 = vshlq_n_u8(vandq_u8(h1, one), 4);
        const uint8x16_t hi_bits0 = vshlq_n_u8(vandq_u8(vshrq_n_u8(h0, 1), one), 4);
        const uint8x16_t hi_bits1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(h1, 1), one), 4);
        q[chunk * 4 + 0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c0, low_mask), lo_bits0));
        q[chunk * 4 + 1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(c1, low_mask), lo_bits1));
        q[chunk * 4 + 2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(c0, 4), hi_bits0));
        q[chunk * 4 + 3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(c1, 4), hi_bits1));
        h0 = vshrq_n_u8(h0, 2);
        h1 = vshrq_n_u8(h1, 2);
    }
    for (int j = 0; j < 8; ++j) {
        q4_k_scale_min(block.scales, j, scales[j], mins[j]);
    }
}

// Sum over one Q6_K block for one activation block, before the block scales.
template <typename Dot16>
inline std::int32_t q6_k_block_sum(const int8x16_t q[16], const std::int8_t* scales, const BlockQ8_K& x, Dot16 dot16) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (int g = 0; g < 16; g += 2) {
        acc0 = vmlaq_n_s32(acc0, dot16(q[g], vld1q_s8(x.qs + 16 * g)), scales[g]);
        acc1 = vmlaq_n_s32(acc1, dot16(q[g + 1], vld1q_s8(x.qs + 16 * g + 16)), scales[g + 1]);
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

template <typename Block, typename Dot16>
inline float q4_k_block_value(const int8x16_t q[16], const std::uint8_t scales[8], const std::uint8_t mins[8],
                              const Block& w, const BlockQ8_K& x, Dot16 dot16) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    std::int32_t offsets = 0;
    for (int j = 0; j < 8; ++j) {
        acc0 = vmlaq_n_s32(acc0, dot16(q[2 * j], vld1q_s8(x.qs + 32 * j)), scales[j]);
        acc1 = vmlaq_n_s32(acc1, dot16(q[2 * j + 1], vld1q_s8(x.qs + 32 * j + 16)), scales[j]);
        offsets += mins[j] * (x.bsums[2 * j] + x.bsums[2 * j + 1]);
    }
    const float weighted = static_cast<float>(vaddvq_s32(vaddq_s32(acc0, acc1)));
    return x.d * (vgetq_lane_f32(half4_to_float(w.d), 0) * weighted -
                  vgetq_lane_f32(half4_to_float(w.dmin), 0) * static_cast<float>(offsets));
}

// Weight row against up to 4 activation rows; each block is unpacked once.
template <typename Dot16>
inline void dot_rows_q6_k(const BlockQ6_K* w, const BlockQ8_K* const* xs, std::size_t n, std::size_t blocks, float* out,
                          Dot16 dot16) {
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t q[16];
        unpack_q6_k(w[b], q);
        const float d = vgetq_lane_f32(half4_to_float(w[b].d), 0);
        for (std::size_t t = 0; t < n; ++t) {
            sums[t] += xs[t][b].d * d * static_cast<float>(q6_k_block_sum(q, w[b].scales, xs[t][b], dot16));
        }
    }
    for (std::size_t t = 0; t < n; ++t) {
        out[t] = sums[t];
    }
}

// Without a dot instruction: a sub-block's 32 products summed in 16-bit lanes
// (each lane takes 4 products of at most 15 x 127), widened and scaled once,
// instead of per 16 values. Three instructions per 16 values instead of four.
// `mins16` is the block's eight minimums widened to int16 (once per block); d
// and dmin are its scales as floats, also hoisted out of the token loop.
inline float q4_k_block_value_wide(const int8x16_t q[16], const std::uint8_t scales[8], int16x8_t mins16, float d,
                                   float dmin, const BlockQ8_K& x) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (int j = 0; j < 8; j += 2) {
        const int8x16_t xa = vld1q_s8(x.qs + 32 * j), xb = vld1q_s8(x.qs + 32 * j + 16);
        int16x8_t p = vmull_s8(vget_low_s8(q[2 * j]), vget_low_s8(xa));
        p = vmlal_s8(p, vget_high_s8(q[2 * j]), vget_high_s8(xa));
        p = vmlal_s8(p, vget_low_s8(q[2 * j + 1]), vget_low_s8(xb));
        p = vmlal_s8(p, vget_high_s8(q[2 * j + 1]), vget_high_s8(xb));
        acc0 = vmlaq_n_s32(acc0, vpaddlq_s16(p), scales[j]);
        const int8x16_t xc = vld1q_s8(x.qs + 32 * (j + 1)), xd = vld1q_s8(x.qs + 32 * (j + 1) + 16);
        int16x8_t r = vmull_s8(vget_low_s8(q[2 * j + 2]), vget_low_s8(xc));
        r = vmlal_s8(r, vget_high_s8(q[2 * j + 2]), vget_high_s8(xc));
        r = vmlal_s8(r, vget_low_s8(q[2 * j + 3]), vget_low_s8(xd));
        r = vmlal_s8(r, vget_high_s8(q[2 * j + 3]), vget_high_s8(xd));
        acc1 = vmlaq_n_s32(acc1, vpaddlq_s16(r), scales[j + 1]);
    }
    // The minimums' term: sum over sub-blocks of min * sum(x), the 16 bsums paired into 8.
    const int16x8_t bsums = vpaddq_s16(vld1q_s16(x.bsums), vld1q_s16(x.bsums + 8));
    const std::int32_t offsets = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(mins16), vget_low_s16(bsums)),
                                                      vmull_s16(vget_high_s16(mins16), vget_high_s16(bsums))));
    const float weighted = static_cast<float>(vaddvq_s32(vaddq_s32(acc0, acc1)));
    return x.d * (d * weighted - dmin * static_cast<float>(offsets));
}

constexpr std::size_t kWideTokens =
        8;  // tokens per unpacked block in the wide kernels (the unpack and scale decode are the overhead)

template <typename Block, typename Unpack>
inline void dot_rows_k4_wide(const Block* w, const BlockQ8_K* const* xs, std::size_t n, std::size_t blocks, float* out,
                             Unpack unpack) {
    float sums[kWideTokens] = {};
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t q[16];
        std::uint8_t scales[8], mins[8];
        unpack(w[b], q, scales, mins);
        const int16x8_t mins16 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mins)));
        const float d = vgetq_lane_f32(half4_to_float(w[b].d), 0), dmin = vgetq_lane_f32(half4_to_float(w[b].dmin), 0);
        for (std::size_t t = 0; t < n; ++t) {
            sums[t] += q4_k_block_value_wide(q, scales, mins16, d, dmin, xs[t][b]);
        }
    }
    for (std::size_t t = 0; t < n; ++t) {
        out[t] = sums[t];
    }
}

template <typename Dot16>
inline void dot_rows_q4_k(const BlockQ4_K* w, const BlockQ8_K* const* xs, std::size_t n, std::size_t blocks, float* out,
                          Dot16 dot16) {
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t q[16];
        std::uint8_t scales[8], mins[8];
        unpack_q4_k(w[b], q, scales, mins);
        for (std::size_t t = 0; t < n; ++t) {
            sums[t] += q4_k_block_value(q, scales, mins, w[b], xs[t][b], dot16);
        }
    }
    for (std::size_t t = 0; t < n; ++t) {
        out[t] = sums[t];
    }
}

template <typename Dot16>
inline void dot_rows_q5_k(const BlockQ5_K* w, const BlockQ8_K* const* xs, std::size_t n, std::size_t blocks, float* out,
                          Dot16 dot16) {
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t q[16];
        std::uint8_t scales[8], mins[8];
        unpack_q5_k(w[b], q, scales, mins);
        for (std::size_t t = 0; t < n; ++t) {
            sums[t] += q4_k_block_value(q, scales, mins, w[b], xs[t][b], dot16);
        }
    }
    for (std::size_t t = 0; t < n; ++t) {
        out[t] = sums[t];
    }
}

// Decodes a TQ2_0 block into 16 vectors of 16 values 0..2 in weight order.
inline void unpack_tq2_0(const BlockTQ2_0& block, int8x16_t q[16]) {
    const uint8x16_t mask = vdupq_n_u8(3);
    for (int j = 0; j < 2; ++j) {
        const uint8x16_t v0 = vld1q_u8(block.qs + 32 * j);
        const uint8x16_t v1 = vld1q_u8(block.qs + 32 * j + 16);
        q[8 * j + 0] = vreinterpretq_s8_u8(vandq_u8(v0, mask));
        q[8 * j + 1] = vreinterpretq_s8_u8(vandq_u8(v1, mask));
        q[8 * j + 2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v0, 2), mask));
        q[8 * j + 3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v1, 2), mask));
        q[8 * j + 4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v0, 4), mask));
        q[8 * j + 5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(v1, 4), mask));
        q[8 * j + 6] = vreinterpretq_s8_u8(vshrq_n_u8(v0, 6));
        q[8 * j + 7] = vreinterpretq_s8_u8(vshrq_n_u8(v1, 6));
    }
}

// Weight row of TQ2_0 blocks against up to 4 activation rows.
// Dot16Acc(acc, w, x) adds the 16 products of w and x into acc's four lanes.
// Ternary rows against up to kTernaryTokens activation rows. The codes are
// 0..2, so 64 products fit an int16 lane with room to spare (64 * 2 * 127 =
// 16256): each quarter of the block is multiplied-accumulated in 16 bits by
// vmull/vmlal and widened to 32 bits once, instead of after every 16 values.
// Four independent chains keep the A72's multiplier busy.
constexpr std::size_t kTernaryTokens = 8;

inline int32x4_t ternary_quarter(const int8x16_t* q, const std::int8_t* x) {
    const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
    // Two chains of four, so consecutive multiply-accumulates do not wait on each other.
    int16x8_t p = vmull_s8(vget_low_s8(q[0]), vget_low_s8(x0));
    int16x8_t r = vmull_s8(vget_high_s8(q[0]), vget_high_s8(x0));
    p = vmlal_s8(p, vget_low_s8(q[1]), vget_low_s8(x1));
    r = vmlal_s8(r, vget_high_s8(q[1]), vget_high_s8(x1));
    p = vmlal_s8(p, vget_low_s8(q[2]), vget_low_s8(x2));
    r = vmlal_s8(r, vget_high_s8(q[2]), vget_high_s8(x2));
    p = vmlal_s8(p, vget_low_s8(q[3]), vget_low_s8(x3));
    r = vmlal_s8(r, vget_high_s8(q[3]), vget_high_s8(x3));
    return vpaddlq_s16(vaddq_s16(p, r));
}

// The dotprod variant: dot16(acc, w, x) accumulates 16 products with one 8-bit dot instruction.
template <typename Dot16Acc>
inline void dot_rows_tq2_0(const BlockTQ2_0* w, const BlockQ8_K* const* xs, std::size_t n, std::size_t blocks,
                           float* out, Dot16Acc dot16) {
    float sums[kTernaryTokens] = {};
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t q[16];
        unpack_tq2_0(w[b], q);
        const float d = vgetq_lane_f32(half4_to_float(w[b].d), 0);
        for (std::size_t t = 0; t < n; ++t) {
            const BlockQ8_K& x = xs[t][b];
            int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0), acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
            for (int g = 0; g < 16; g += 4) {
                acc0 = dot16(acc0, q[g], vld1q_s8(x.qs + 16 * g));
                acc1 = dot16(acc1, q[g + 1], vld1q_s8(x.qs + 16 * g + 16));
                acc2 = dot16(acc2, q[g + 2], vld1q_s8(x.qs + 16 * g + 32));
                acc3 = dot16(acc3, q[g + 3], vld1q_s8(x.qs + 16 * g + 48));
            }
            const int32x4_t acc = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
            const int16x8_t bsums = vaddq_s16(vld1q_s16(x.bsums), vld1q_s16(x.bsums + 8));
            const std::int32_t xsum = vaddlvq_s16(bsums);
            sums[t] += x.d * d * static_cast<float>(vaddvq_s32(acc) - xsum);
        }
    }
    for (std::size_t t = 0; t < n; ++t) {
        out[t] = sums[t];
    }
}

// The baseline NEON variant: 16-bit accumulation per quarter block (above).
inline void dot_rows_tq2_0_wide(const BlockTQ2_0* w, const BlockQ8_K* const* xs, std::size_t n, std::size_t blocks,
                                float* out) {
    float sums[kTernaryTokens] = {};
    for (std::size_t b = 0; b < blocks; ++b) {
        int8x16_t q[16];
        unpack_tq2_0(w[b], q);
        const float d = vgetq_lane_f32(half4_to_float(w[b].d), 0);
        for (std::size_t t = 0; t < n; ++t) {
            const BlockQ8_K& x = xs[t][b];
            const int32x4_t a0 = ternary_quarter(q, x.qs);
            const int32x4_t a1 = ternary_quarter(q + 4, x.qs + 64);
            const int32x4_t a2 = ternary_quarter(q + 8, x.qs + 128);
            const int32x4_t a3 = ternary_quarter(q + 12, x.qs + 192);
            const int32x4_t acc = vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3));
            // sum((q - 1) x) = sum(q x) - sum(x)
            const int16x8_t bsums = vaddq_s16(vld1q_s16(x.bsums), vld1q_s16(x.bsums + 8));
            const std::int32_t xsum = vaddlvq_s16(bsums);
            sums[t] += x.d * d * static_cast<float>(vaddvq_s32(acc) - xsum);
        }
    }
    for (std::size_t t = 0; t < n; ++t) {
        out[t] = sums[t];
    }
}

// Generic driver for the K-quant kernels: `dot_rows(w_row, xs, n, blocks, out)`.
// Tokens are taken in groups of `Group` per unpacked weight block (4, or
// kTernaryTokens for the ternary kernel, whose unpack is the larger share).
template <std::size_t Group = 4, typename Block, typename DotRows>
inline void matmul_k(const Block* w, std::size_t rows, std::size_t cols, const BlockQ8_K* x, std::size_t n, float* out,
                     std::size_t out_stride, DotRows dot_rows) {
    const std::size_t blocks = cols / kSuperBlockSize;
    for (std::size_t r0 = 0; r0 < rows; r0 += kRowBand) {
        const std::size_t r1 = std::min(rows, r0 + kRowBand);
        for (std::size_t t = 0; t < n; t += Group) {
            const std::size_t count = std::min<std::size_t>(Group, n - t);
            const BlockQ8_K* xs[Group];
            for (std::size_t i = 0; i < Group; ++i) {
                xs[i] = x + (t + std::min(i, count - 1)) * blocks;  // clamped, unused past count
            }
            for (std::size_t r = r0; r < r1; ++r) {
                float result[Group];
                dot_rows(w + r * blocks, xs, count, blocks, result);
                for (std::size_t i = 0; i < count; ++i) {
                    out[(t + i) * out_stride + r] = result[i];
                }
            }
        }
    }
}

}  // namespace brisk::kernels::neon
