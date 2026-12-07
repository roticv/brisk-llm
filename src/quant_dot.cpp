// The scalar dot products the generic kernels are built from, with the
// helpers they need: still C++ while the kernels are (the formats and their
// conversions are Rust, rust/kernels).
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "quant.h"

namespace brisk {

void unpack_q6_k(const BlockQ6_K& block, std::int8_t* q) {
    for (int half = 0; half < 2; ++half) {
        const std::uint8_t* ql = block.ql + half * 64;
        const std::uint8_t* qh = block.qh + half * 32;
        std::int8_t* y = q + half * 128;
        for (int l = 0; l < 32; ++l) {
            y[l] = static_cast<std::int8_t>(((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            y[l + 32] = static_cast<std::int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            y[l + 64] = static_cast<std::int8_t>(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            y[l + 96] = static_cast<std::int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
    }
}

// Where element e (0..31) of row r (0..3) of a Q4_0x4 block lives: byte index
// and whether it is the high nibble.
inline void q4_0x4_position(std::size_t r, std::size_t e, std::size_t& byte, bool& high) {
    const std::size_t chunk = e / 8;  // 0..3: elements 0-7, 8-15, 16-23, 24-31
    high = chunk >= 2;
    const std::size_t k = (r / 2) * 2 + (chunk % 2);  // which 16-byte vector
    byte = k * 16 + (r % 2) * 8 + (e % 8);
}

// Where the fifth bit of element e of row r lives in a Q5_0x4 block: byte of qh and bit.
inline void q5_0x4_bit_position(std::size_t r, std::size_t e, std::size_t& byte, int& bit) {
    std::size_t nibble_byte;
    bool high;
    q4_0x4_position(r, e, nibble_byte, high);
    const std::size_t k = nibble_byte / 16, lane = nibble_byte % 16;
    byte = 4 * k + (high ? 2 : 0) + lane / 8;
    bit = static_cast<int>(lane % 8);
}

void dot_q5_0x4_q8_0(const BlockQ5_0x4* w, const BlockQ8_0* x, std::size_t blocks, float out[4]) {
    for (std::size_t r = 0; r < 4; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            std::int32_t acc = 0;
            for (std::size_t e = 0; e < kBlockSize; ++e) {
                std::size_t byte, hbyte;
                bool high;
                int bit;
                q4_0x4_position(r, e, byte, high);
                q5_0x4_bit_position(r, e, hbyte, bit);
                const int q =
                        (high ? (w[b].qs[byte] >> 4) : (w[b].qs[byte] & 0x0F)) | (((w[b].qh[hbyte] >> bit) & 1) << 4);
                acc += (q - 16) * x[b].qs[e];
            }
            sum += static_cast<float>(acc) * half_to_float(w[b].d[r]) * half_to_float(x[b].d);
        }
        out[r] = sum;
    }
}

void dot_q4_0x4_q8_0(const BlockQ4_0x4* w, const BlockQ8_0* x, std::size_t blocks, float out[4]) {
    for (std::size_t r = 0; r < 4; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            std::int32_t acc = 0;
            for (std::size_t e = 0; e < kBlockSize; ++e) {
                std::size_t byte;
                bool high;
                q4_0x4_position(r, e, byte, high);
                const int q = high ? (w[b].qs[byte] >> 4) : (w[b].qs[byte] & 0x0F);
                acc += (q - 8) * x[b].qs[e];
            }
            sum += static_cast<float>(acc) * half_to_float(w[b].d[r]) * half_to_float(x[b].d);
        }
        out[r] = sum;
    }
}

float dot_q4_0_q8_0(const BlockQ4_0* w, const BlockQ8_0* x, std::size_t blocks) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::int32_t acc = 0;
        for (std::size_t i = 0; i < kBlockSize / 2; ++i) {
            acc += ((w[b].qs[i] & 0x0F) - 8) * x[b].qs[i];
            acc += ((w[b].qs[i] >> 4) - 8) * x[b].qs[i + kBlockSize / 2];
        }
        sum += static_cast<float>(acc) * half_to_float(w[b].d) * half_to_float(x[b].d);
    }
    return sum;
}

float dot_q5_0_q8_0(const BlockQ5_0* w, const BlockQ8_0* x, std::size_t blocks) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::uint32_t qh;
        std::memcpy(&qh, w[b].qh, 4);
        std::int32_t acc = 0;
        for (std::size_t i = 0; i < kBlockSize / 2; ++i) {
            const int lo = ((w[b].qs[i] & 0x0F) | static_cast<int>(((qh >> i) & 1) << 4)) - 16;
            const int hi = ((w[b].qs[i] >> 4) | static_cast<int>(((qh >> (i + 16)) & 1) << 4)) - 16;
            acc += lo * x[b].qs[i] + hi * x[b].qs[i + kBlockSize / 2];
        }
        sum += static_cast<float>(acc) * half_to_float(w[b].d) * half_to_float(x[b].d);
    }
    return sum;
}

float dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, std::size_t blocks) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::int32_t acc = 0;
        for (std::size_t i = 0; i < kBlockSize; ++i) {
            acc += w[b].qs[i] * x[b].qs[i];
        }
        sum += static_cast<float>(acc) * half_to_float(w[b].d) * half_to_float(x[b].d);
    }
    return sum;
}

float dot_q4_1_q8_0(const BlockQ4_1* w, const BlockQ8_0* x, std::size_t blocks) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        std::int32_t acc = 0;
        std::int32_t xsum = 0;
        for (std::size_t i = 0; i < kBlockSize / 2; ++i) {
            acc += (w[b].qs[i] & 0x0F) * x[b].qs[i];
            acc += (w[b].qs[i] >> 4) * x[b].qs[i + kBlockSize / 2];
            xsum += x[b].qs[i] + x[b].qs[i + kBlockSize / 2];
        }
        const float dx = half_to_float(x[b].d);
        sum += static_cast<float>(acc) * half_to_float(w[b].d) * dx +
               half_to_float(w[b].m) * (dx * static_cast<float>(xsum));
    }
    return sum;
}

float dot_q4_k_q8_k(const BlockQ4_K* w, const BlockQ8_K* x, std::size_t blocks) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        const BlockQ4_K& wb = w[b];
        const BlockQ8_K& xb = x[b];
        std::int32_t weighted = 0;  // sum over sub-blocks of scale * dot
        std::int32_t offsets = 0;   // sum over sub-blocks of min * sum(x)
        for (int sb = 0; sb < 8; ++sb) {
            std::uint8_t scale, min;
            q4_k_scale_min(wb.scales, sb, scale, min);
            // Sub-block sb lives in chunk sb/2: low nibbles if even, high if odd.
            const std::uint8_t* q = wb.qs + (sb / 2) * 32;
            const std::int8_t* xq = xb.qs + sb * 32;
            std::int32_t dot = 0;
            for (int i = 0; i < 32; ++i) {
                dot += ((sb % 2 == 0) ? (q[i] & 0xF) : (q[i] >> 4)) * xq[i];
            }
            weighted += scale * dot;
            offsets += min * (xb.bsums[2 * sb] + xb.bsums[2 * sb + 1]);
        }
        sum += xb.d * (half_to_float(wb.d) * static_cast<float>(weighted) -
                       half_to_float(wb.dmin) * static_cast<float>(offsets));
    }
    return sum;
}

float dot_q5_k_q8_k(const BlockQ5_K* w, const BlockQ8_K* x, std::size_t blocks) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        const BlockQ5_K& wb = w[b];
        const BlockQ8_K& xb = x[b];
        std::int32_t weighted = 0;
        std::int32_t offsets = 0;
        for (int sb = 0; sb < 8; ++sb) {
            std::uint8_t scale, min;
            q4_k_scale_min(wb.scales, sb, scale, min);
            const std::uint8_t* q = wb.qs + (sb / 2) * 32;
            const std::uint8_t bit = static_cast<std::uint8_t>(1u << sb);
            const std::int8_t* xq = xb.qs + sb * 32;
            std::int32_t dot = 0;
            for (int i = 0; i < 32; ++i) {
                const int v = ((sb % 2 == 0) ? (q[i] & 0xF) : (q[i] >> 4)) | ((wb.qh[i] & bit) ? 16 : 0);
                dot += v * xq[i];
            }
            weighted += scale * dot;
            offsets += min * (xb.bsums[2 * sb] + xb.bsums[2 * sb + 1]);
        }
        sum += xb.d * (half_to_float(wb.d) * static_cast<float>(weighted) -
                       half_to_float(wb.dmin) * static_cast<float>(offsets));
    }
    return sum;
}

float dot_q6_k_q8_k(const BlockQ6_K* w, const BlockQ8_K* x, std::size_t blocks) {
    std::int8_t q[kSuperBlockSize];
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        unpack_q6_k(w[b], q);
        std::int32_t weighted = 0;
        for (int g = 0; g < 16; ++g) {
            std::int32_t dot = 0;
            for (int i = 0; i < 16; ++i) {
                dot += q[g * 16 + i] * x[b].qs[g * 16 + i];
            }
            weighted += w[b].scales[g] * dot;
        }
        sum += x[b].d * half_to_float(w[b].d) * static_cast<float>(weighted);
    }
    return sum;
}

float dot_tq2_0_q8_k(const BlockTQ2_0* w, const BlockQ8_K* x, std::size_t blocks) {
    float sum = 0.0f;
    for (std::size_t b = 0; b < blocks; ++b) {
        // sum((q - 1) x) = sum(q x) - sum(x), with sum(x) from the block sums.
        std::int32_t acc = 0;
        std::size_t i = 0;
        for (std::size_t j = 0; j < 64; j += 32) {
            for (std::size_t l = 0; l < 4; ++l) {
                for (std::size_t m = 0; m < 32; ++m) {
                    acc += ((w[b].qs[j + m] >> (2 * l)) & 3) * x[b].qs[i++];
                }
            }
        }
        std::int32_t xsum = 0;
        for (const std::int16_t s : x[b].bsums) {
            xsum += s;
        }
        sum += x[b].d * half_to_float(w[b].d) * static_cast<float>(acc - xsum);
    }
    return sum;
}

// Value 0..2 of element e of a TQ2_0 block.

// Value 0..2 of element e of a TQ2_0 block.
inline int tq2_0_value(const BlockTQ2_0& block, std::size_t e) {
    const std::size_t j = (e / 128) * 32, l = (e / 32) % 4, m = e % 32;
    return (block.qs[j + m] >> (2 * l)) & 3;
}

// Byte and bit shift of element e (0..255) of row r (0..3) in a TQ2_0x4 block.

// Byte and bit shift of element e (0..255) of row r (0..3) in a TQ2_0x4 block.
inline void tq2_0x4_position(std::size_t r, std::size_t e, std::size_t& byte, unsigned& shift) {
    const std::size_t chunk = e / 8;  // 0..31
    const std::size_t v = chunk / 4, l = chunk % 4;
    byte = 128 * (r / 2) + 16 * v + 8 * (r % 2) + (e % 8);
    shift = static_cast<unsigned>(2 * l);
}

inline int tq2_0x16_pair_index(const BlockTQ2_0x16& block, std::size_t r, std::size_t p) {
    return (block.qs[(p / 2) * 16 + r] >> (4 * (p % 2))) & 0xF;
}

void dot_tq2_0x16_q8_k(const BlockTQ2_0x16* w, const BlockQ8_K* x, std::size_t blocks, float out[16]) {
    for (std::size_t r = 0; r < 16; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            std::int32_t acc = 0;
            for (std::size_t p = 0; p < 128; ++p) {
                const int idx = tq2_0x16_pair_index(w[b], r, p);
                acc += (idx / 3 - 1) * x[b].qs[2 * p] + (idx % 3 - 1) * x[b].qs[2 * p + 1];
            }
            sum += static_cast<float>(acc) * half_to_float(w[b].d[r]) * x[b].d;
        }
        out[r] = sum;
    }
}

void dot_tq2_0x4_q8_k(const BlockTQ2_0x4* w, const BlockQ8_K* x, std::size_t blocks, float out[4]) {
    for (std::size_t r = 0; r < 4; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            std::int32_t acc = 0;
            for (std::size_t e = 0; e < kSuperBlockSize; ++e) {
                std::size_t byte;
                unsigned shift;
                tq2_0x4_position(r, e, byte, shift);
                acc += (((w[b].qs[byte] >> shift) & 3) - 1) * x[b].qs[e];
            }
            sum += static_cast<float>(acc) * half_to_float(w[b].d[r]) * x[b].d;
        }
        out[r] = sum;
    }
}

// Value 0..15 of element e of a Q4_K block, and its sub-block.

// Value 0..15 of element e of a Q4_K block, and its sub-block.
inline int q4_k_value(const BlockQ4_K& block, std::size_t e) {
    const std::size_t chunk64 = e / 64, within = e % 64;
    const std::uint8_t byte = block.qs[chunk64 * 32 + within % 32];
    return within < 32 ? (byte & 0x0F) : (byte >> 4);
}

// Where element e of row r lives in a Q4_Kx4 block.

// Where element e of row r lives in a Q4_Kx4 block.
inline void q4_kx4_position(std::size_t r, std::size_t e, std::size_t& byte, bool& high) {
    const std::size_t sb = e / 32, c = (e % 32) / 8, k = e % 8;
    byte = 256 * (r / 2) + 32 * sb + 16 * (c % 2) + 8 * (r % 2) + k;
    high = c >= 2;
}

// Where element e of row r lives in a Q6_Kx4 block: the nibble and the bit pair.

// Where element e of row r lives in a Q6_Kx4 block: the nibble and the bit pair.
inline void q6_kx4_position(std::size_t r, std::size_t e, std::size_t& low_byte, bool& low_high, std::size_t& high_byte,
                            unsigned& high_shift) {
    const std::size_t g = e / 64, c = (e % 64) / 8, k = e % 8;
    const std::size_t rp = r / 2, half = 8 * (r % 2);
    low_byte = (rp * 4 + g) * 64 + 16 * (c % 4) + half + k;
    low_high = c >= 4;
    high_byte = (rp * 4 + g) * 32 + 16 * (c / 4) + half + k;
    high_shift = static_cast<unsigned>(2 * (c % 4));
}

void dot_q4_kx4_q8_k(const BlockQ4_Kx4* w, const BlockQ8_K* x, std::size_t blocks, float out[4]) {
    for (std::size_t r = 0; r < 4; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            std::int32_t weighted = 0, offsets = 0;
            for (int sb = 0; sb < 8; ++sb) {
                std::uint8_t scale, min;
                q4_k_scale_min(w[b].scales[r], sb, scale, min);
                std::int32_t dot = 0;
                for (std::size_t i = 0; i < 32; ++i) {
                    const std::size_t e = static_cast<std::size_t>(sb) * 32 + i;
                    std::size_t byte;
                    bool high;
                    q4_kx4_position(r, e, byte, high);
                    dot += (high ? (w[b].qs[byte] >> 4) : (w[b].qs[byte] & 0x0F)) * x[b].qs[e];
                }
                weighted += scale * dot;
                offsets += min * (x[b].bsums[2 * sb] + x[b].bsums[2 * sb + 1]);
            }
            sum += x[b].d * (half_to_float(w[b].d[r]) * static_cast<float>(weighted) -
                             half_to_float(w[b].dmin[r]) * static_cast<float>(offsets));
        }
        out[r] = sum;
    }
}

inline int q6_kx4_value(const BlockQ6_Kx4& packed, std::size_t r, std::size_t e) {
    std::size_t low_byte, high_byte;
    bool low_high;
    unsigned high_shift;
    q6_kx4_position(r, e, low_byte, low_high, high_byte, high_shift);
    const std::uint8_t lo = (&packed.low[0][0][0])[low_byte];
    const std::uint8_t hi = (&packed.high[0][0][0])[high_byte];
    return static_cast<int>((low_high ? (lo >> 4) : (lo & 0xF)) | (((hi >> high_shift) & 3) << 4)) - 32;
}

void dot_q6_kx4_q8_k(const BlockQ6_Kx4* w, const BlockQ8_K* x, std::size_t blocks, float out[4]) {
    for (std::size_t r = 0; r < 4; ++r) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < blocks; ++b) {
            std::int32_t weighted = 0;
            for (int sb = 0; sb < 16; ++sb) {
                std::int32_t dot = 0;
                for (std::size_t i = 0; i < 16; ++i) {
                    const std::size_t e = static_cast<std::size_t>(sb) * 16 + i;
                    dot += q6_kx4_value(w[b], r, e) * x[b].qs[e];
                }
                weighted += w[b].scales[r][sb] * dot;
            }
            sum += x[b].d * half_to_float(w[b].d[r]) * static_cast<float>(weighted);
        }
        out[r] = sum;
    }
}

}  // namespace brisk
