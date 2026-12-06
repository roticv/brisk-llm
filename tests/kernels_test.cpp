#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

#include "kernels.h"
#include "quant.h"

namespace {

using brisk::BlockQ4_0;
using brisk::BlockQ8_0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

void test_half_conversion_round_trips() {
    for (std::uint32_t h = 0; h < 0x10000; ++h) {
        const auto half = static_cast<std::uint16_t>(h);
        const float f = brisk::half_to_float(half);
        if (std::isnan(f)) {
            continue;
        }
        CHECK(brisk::float_to_half(f) == half);
    }
    // Rounding: 1 + 2^-11 lies exactly between two halves and rounds to the even one.
    CHECK(brisk::float_to_half(1.0f + 1.0f / 2048) == 0x3C00);
    CHECK(brisk::float_to_half(1.0f + 3.0f / 2048) == 0x3C02);
    CHECK(brisk::float_to_half(65520.0f) == 0x7C00);  // rounds up to infinity
    CHECK(brisk::float_to_half(1e-8f) == 0);
}

void test_quantize_q8_0() {
    float x[32];
    for (int i = 0; i < 32; ++i) {
        x[i] = static_cast<float>(i - 16) * 0.5f;  // amax 8 at i = 0
    }
    BlockQ8_0 q;
    brisk::quantize_q8_0(x, &q, 32);
    CHECK(q.d == brisk::float_to_half(8.0f / 127));
    CHECK(q.qs[0] == -127 && q.qs[16] == 0 && q.qs[31] == 119);  // 7.5 / (8/127) = 119.06
}

constexpr std::size_t kCols = 1024;
constexpr std::size_t kTokens = 7;

// Reference for one weight row: its dequantised values.
void dequantize_row(brisk::WeightFormat format, const std::uint8_t* w, std::size_t r, std::size_t blocks,
                    std::vector<float>& out) {
    const std::uint8_t* row = w + r * blocks * brisk::block_bytes(format);
    switch (format) {
        case brisk::WeightFormat::Q4_0:
            brisk::dequantize_q4_0(reinterpret_cast<const BlockQ4_0*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::Q4_1:
            brisk::dequantize_q4_1(reinterpret_cast<const brisk::BlockQ4_1*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::Q5_0:
            brisk::dequantize_q5_0(reinterpret_cast<const brisk::BlockQ5_0*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::Q8_0:
            brisk::dequantize_q8_0(reinterpret_cast<const brisk::BlockQ8_0*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::Q4_K:
            brisk::dequantize_q4_k(reinterpret_cast<const brisk::BlockQ4_K*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::Q5_K:
            brisk::dequantize_q5_k(reinterpret_cast<const brisk::BlockQ5_K*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::Q6_K:
            brisk::dequantize_q6_k(reinterpret_cast<const brisk::BlockQ6_K*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::TQ2_0:
            brisk::dequantize_tq2_0(reinterpret_cast<const brisk::BlockTQ2_0*>(row), out.data(), kCols);
            break;
        case brisk::WeightFormat::TQ2_0x16:
            brisk::dequantize_tq2_0x16_row(
                    reinterpret_cast<const brisk::BlockTQ2_0x16*>(w + (r / 16) * blocks * sizeof(brisk::BlockTQ2_0x16)),
                    r % 16, out.data(), kCols);
            break;
        case brisk::WeightFormat::TQ2_0x4:
            brisk::dequantize_tq2_0x4_row(
                    reinterpret_cast<const brisk::BlockTQ2_0x4*>(w + (r / 4) * blocks * sizeof(brisk::BlockTQ2_0x4)),
                    r % 4, out.data(), kCols);
            break;
        case brisk::WeightFormat::Q4_Kx4:
            brisk::dequantize_q4_kx4_row(
                    reinterpret_cast<const brisk::BlockQ4_Kx4*>(w + (r / 4) * blocks * sizeof(brisk::BlockQ4_Kx4)),
                    r % 4, out.data(), kCols);
            break;
        case brisk::WeightFormat::Q6_Kx4:
            brisk::dequantize_q6_kx4_row(
                    reinterpret_cast<const brisk::BlockQ6_Kx4*>(w + (r / 4) * blocks * sizeof(brisk::BlockQ6_Kx4)),
                    r % 4, out.data(), kCols);
            break;
        case brisk::WeightFormat::Q4_0x4:
            brisk::dequantize_q4_0x4_row(
                    reinterpret_cast<const brisk::BlockQ4_0x4*>(w + (r / 4) * blocks * sizeof(brisk::BlockQ4_0x4)),
                    r % 4, out.data(), kCols);
            break;
        case brisk::WeightFormat::Q5_0x4:
            brisk::dequantize_q5_0x4_row(
                    reinterpret_cast<const brisk::BlockQ5_0x4*>(w + (r / 4) * blocks * sizeof(brisk::BlockQ5_0x4)),
                    r % 4, out.data(), kCols);
            break;
        case brisk::WeightFormat::F32:
            break;
    }
}

// Every kernel for `format` (generic and NEON, single-row and batched) must
// land within 8-bit activation rounding of a float reference computed from
// the dequantised weights.
void check_format(brisk::WeightFormat format, std::size_t rows, const std::uint8_t* w, const std::vector<float>& x) {
    const std::size_t blocks = kCols / brisk::block_elements(format);

    std::vector<float> dequant(kCols);
    std::vector<float> reference(kTokens * rows);
    std::vector<float> row_norm(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        dequantize_row(format, w, r, blocks, dequant);
        double norm2 = 0.0;
        for (const float v : dequant) {
            norm2 += static_cast<double>(v) * v;
        }
        row_norm[r] = static_cast<float>(std::sqrt(norm2));
        for (std::size_t t = 0; t < kTokens; ++t) {
            double sum = 0.0;
            for (std::size_t i = 0; i < kCols; ++i) {
                sum += static_cast<double>(dequant[i]) * x[t * kCols + i];
            }
            reference[t * rows + r] = static_cast<float>(sum);
        }
    }
    std::vector<float> x_max(kTokens, 0.0f);
    for (std::size_t t = 0; t < kTokens; ++t) {
        for (std::size_t i = 0; i < kCols; ++i) {
            x_max[t] = std::max(x_max[t], std::fabs(x[t * kCols + i]));
        }
    }

    // Activations in the format the kernels take.
    std::vector<BlockQ8_0> q8_0(kTokens * blocks);
    std::vector<brisk::BlockQ8_K> q8_k(kTokens * blocks);
    const void* activations = nullptr;
    std::size_t activation_bytes = 0;
    if (brisk::takes_q8_k(format)) {
        for (std::size_t t = 0; t < kTokens; ++t) {
            brisk::quantize_q8_k(x.data() + t * kCols, q8_k.data() + t * blocks, kCols, brisk::activation_bits(format));
        }
        activations = q8_k.data();
        activation_bytes = blocks * sizeof(brisk::BlockQ8_K);
    } else {
        for (std::size_t t = 0; t < kTokens; ++t) {
            brisk::quantize_q8_0(x.data() + t * kCols, q8_0.data() + t * blocks, kCols);
        }
        activations = q8_0.data();
        activation_bytes = blocks * sizeof(BlockQ8_0);
    }

    struct Variant {
        std::string_view name;
        brisk::kernels::KernelSet kernels;
    };
    std::vector<Variant> variants{{"generic", brisk::kernels::generic_kernels(format)}};
#if defined(__aarch64__)
    for (const brisk::kernels::NamedKernels& k : brisk::kernels::neon_kernels(format)) {
        variants.push_back({k.name, k.kernels});
    }
#endif
    for (const Variant& v : variants) {
        std::vector<float> batched(kTokens * rows, 12345.0f);
        std::vector<std::uint8_t> prepared;
        const void* batched_input = activations;
        if (v.kernels.prepare != nullptr) {
            prepared.resize(v.kernels.prepared_bytes(kTokens, blocks));
            v.kernels.prepare(activations, kTokens, blocks, prepared.data());
            batched_input = prepared.data();
        }
        v.kernels.matmul(w, rows, kCols, batched_input, kTokens, batched.data(), rows);
        for (std::size_t t = 0; t < kTokens; ++t) {
            std::vector<float> single(rows, 12345.0f);
            const auto* xt = static_cast<const std::uint8_t*>(activations) + t * activation_bytes;
            if (v.kernels.prepared_matvec) {  // the lookup kernel's matvec takes one token's prepared form
                std::vector<std::uint8_t> one(v.kernels.prepared_bytes(1, blocks));
                v.kernels.prepare(xt, 1, blocks, one.data());
                v.kernels.matvec(w, rows, kCols, one.data(), single.data());
            } else {
                v.kernels.matvec(w, rows, kCols, xt, single.data());
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const float ref = reference[t * rows + r];
                // Each 8-bit activation is off by up to half a step (max|x| / 254); over a
                // row the errors add like a random walk, so the bound is the row's 2-norm
                // times that step, with a 4x margin.
                const float step = brisk::activation_bits(format) == 7 ? 126.0f : 254.0f;
                const float tolerance = 0.02f + 4.0f * row_norm[r] * x_max[t] / step;
                if (std::fabs(single[r] - ref) > tolerance ||
                    std::fabs(batched[t * rows + r] - single[r]) > 1e-4f * (1.0f + std::fabs(ref))) {
                    std::fprintf(stderr, "format %d %.*s token %zu row %zu: single %f batched %f reference %f\n",
                                 static_cast<int>(format), static_cast<int>(v.name.size()), v.name.data(), t, r,
                                 single[r], batched[t * rows + r], ref);
                    std::exit(1);
                }
            }
        }
        std::printf("kernels_test: format %d %.*s ok\n", static_cast<int>(format), static_cast<int>(v.name.size()),
                    v.name.data());
    }
}

void test_kernels_match_dequantised_reference() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto byte = [&] { return static_cast<std::uint8_t>(rng()); };

    std::vector<float> x(kTokens * kCols);
    for (float& v : x) {
        v = normal(rng);
    }

    const brisk::WeightFormat formats[] = {brisk::WeightFormat::Q4_0, brisk::WeightFormat::Q4_1,
                                           brisk::WeightFormat::Q5_0, brisk::WeightFormat::Q8_0,
                                           brisk::WeightFormat::Q4_K, brisk::WeightFormat::Q5_K,
                                           brisk::WeightFormat::Q6_K, brisk::WeightFormat::TQ2_0};
    for (const brisk::WeightFormat format : formats) {
        constexpr std::size_t rows = 37;
        const std::size_t blocks = kCols / brisk::block_elements(format);
        std::vector<std::uint8_t> w(rows * blocks * brisk::block_bytes(format));
        for (std::uint8_t& b : w) {
            b = byte();
        }
        // Keep the scales small and sane: overwrite each block's half-precision fields.
        for (std::size_t b = 0; b < rows * blocks; ++b) {
            std::uint8_t* block = w.data() + b * brisk::block_bytes(format);
            const std::uint16_t d = brisk::float_to_half(0.001f + 0.001f * std::fabs(normal(rng)));
            switch (format) {
                case brisk::WeightFormat::Q4_0:
                    std::memcpy(block, &d, 2);
                    break;
                case brisk::WeightFormat::Q4_1:
                    std::memcpy(block, &d, 2);
                    std::memcpy(block + 2, &d, 2);
                    break;
                case brisk::WeightFormat::Q5_0:
                    std::memcpy(block, &d, 2);
                    break;
                case brisk::WeightFormat::Q8_0:
                    std::memcpy(block, &d, 2);
                    break;
                case brisk::WeightFormat::Q4_K:
                case brisk::WeightFormat::Q5_K:
                    std::memcpy(block, &d, 2);
                    std::memcpy(block + 2, &d, 2);
                    break;
                case brisk::WeightFormat::Q6_K:
                    std::memcpy(block + 208, &d, 2);
                    break;
                case brisk::WeightFormat::TQ2_0:
                    std::memcpy(block + 64, &d, 2);
                    break;
                case brisk::WeightFormat::TQ2_0x4:
                case brisk::WeightFormat::TQ2_0x16:
                case brisk::WeightFormat::Q4_Kx4:
                case brisk::WeightFormat::Q6_Kx4:
                    break;
                case brisk::WeightFormat::Q4_0x4:
                case brisk::WeightFormat::Q5_0x4:
                case brisk::WeightFormat::F32:
                    break;
            }
        }
        check_format(format, rows, w.data(), x);
    }

    // Q4_Kx4 and Q6_Kx4 from repacked random rows; the repacked rows must dequantise identically.
    {
        constexpr std::size_t rows_k = 36;
        const std::size_t blocks_k = kCols / brisk::kSuperBlockSize;
        std::vector<brisk::BlockQ4_K> q4(rows_k * blocks_k);
        for (brisk::BlockQ4_K& b : q4) {
            b.d = brisk::float_to_half(0.001f + 0.001f * std::fabs(normal(rng)));
            b.dmin = b.d;
            for (std::uint8_t& v : b.scales) {
                v = byte();
            }
            for (std::uint8_t& v : b.qs) {
                v = byte();
            }
        }
        std::vector<brisk::BlockQ4_Kx4> packed4(rows_k / 4 * blocks_k);
        brisk::repack_q4_kx4(q4.data(), rows_k, blocks_k, packed4.data());
        std::vector<brisk::BlockQ6_K> q6(rows_k * blocks_k);
        for (brisk::BlockQ6_K& b : q6) {
            b.d = brisk::float_to_half(0.001f + 0.001f * std::fabs(normal(rng)));
            for (std::int8_t& v : b.scales) {
                v = static_cast<std::int8_t>(byte());
            }
            for (std::uint8_t& v : b.ql) {
                v = byte();
            }
            for (std::uint8_t& v : b.qh) {
                v = byte();
            }
        }
        std::vector<brisk::BlockQ6_Kx4> packed6(rows_k / 4 * blocks_k);
        brisk::repack_q6_kx4(q6.data(), rows_k, blocks_k, packed6.data());
        for (std::size_t r = 0; r < rows_k; ++r) {
            std::vector<float> a(kCols), b(kCols);
            brisk::dequantize_q4_k(q4.data() + r * blocks_k, a.data(), kCols);
            brisk::dequantize_q4_kx4_row(packed4.data() + (r / 4) * blocks_k, r % 4, b.data(), kCols);
            CHECK(a == b);
            brisk::dequantize_q6_k(q6.data() + r * blocks_k, a.data(), kCols);
            brisk::dequantize_q6_kx4_row(packed6.data() + (r / 4) * blocks_k, r % 4, b.data(), kCols);
            CHECK(a == b);
        }
        check_format(brisk::WeightFormat::Q4_Kx4, rows_k, reinterpret_cast<const std::uint8_t*>(packed4.data()), x);
        check_format(brisk::WeightFormat::Q6_Kx4, rows_k, reinterpret_cast<const std::uint8_t*>(packed6.data()), x);
    }

    // TQ2_0x4 from repacked random ternary rows (values 0..2 only, as the format defines).
    {
        constexpr std::size_t rows_t = 36;
        const std::size_t blocks_t = kCols / brisk::kSuperBlockSize;
        std::vector<brisk::BlockTQ2_0> plain(rows_t * blocks_t);
        for (brisk::BlockTQ2_0& b : plain) {
            b.d = brisk::float_to_half(0.001f + 0.001f * std::fabs(normal(rng)));
            for (std::uint8_t& q : b.qs) {
                std::uint8_t v = 0;
                for (int l = 0; l < 4; ++l) {
                    v = static_cast<std::uint8_t>(v | ((rng() % 3) << (2 * l)));
                }
                q = v;
            }
        }
        std::vector<brisk::BlockTQ2_0x4> packed(rows_t / 4 * blocks_t);
        brisk::repack_tq2_0x4(plain.data(), rows_t, blocks_t, packed.data());
        for (std::size_t r = 0; r < rows_t; ++r) {
            std::vector<float> a(kCols), b(kCols);
            brisk::dequantize_tq2_0(plain.data() + r * blocks_t, a.data(), kCols);
            brisk::dequantize_tq2_0x4_row(packed.data() + (r / 4) * blocks_t, r % 4, b.data(), kCols);
            CHECK(a == b);
        }
        check_format(brisk::WeightFormat::TQ2_0x4, rows_t, reinterpret_cast<const std::uint8_t*>(packed.data()), x);
        // ... and the 16-row lookup layout (48 rows: three groups).
        constexpr std::size_t rows_l = 48;
        std::vector<brisk::BlockTQ2_0> plain16(rows_l * blocks_t);
        for (std::size_t i = 0; i < plain16.size(); ++i) {
            plain16[i] = plain[i % plain.size()];
        }
        std::vector<brisk::BlockTQ2_0x16> packed16(rows_l / 16 * blocks_t);
        brisk::repack_tq2_0x16(plain16.data(), rows_l, blocks_t, packed16.data());
        {  // the vector repack is byte-identical to the scalar one
            std::vector<brisk::BlockTQ2_0x16> reference(packed16.size());
            brisk::repack_tq2_0x16_scalar(plain16.data(), rows_l, blocks_t, reference.data());
            if (std::memcmp(packed16.data(), reference.data(), packed16.size() * sizeof(brisk::BlockTQ2_0x16)) != 0) {
                std::printf("repack_tq2_0x16 differs from the scalar reference\n");
                std::exit(1);
            }
        }
        for (std::size_t r = 0; r < rows_l; ++r) {
            std::vector<float> a(kCols), b(kCols);
            brisk::dequantize_tq2_0(plain16.data() + r * blocks_t, a.data(), kCols);
            brisk::dequantize_tq2_0x16_row(packed16.data() + (r / 16) * blocks_t, r % 16, b.data(), kCols);
            CHECK(a == b);
        }
        check_format(brisk::WeightFormat::TQ2_0x16, rows_l, reinterpret_cast<const std::uint8_t*>(packed16.data()), x);
    }

    // Q4_0x4 is built by repacking random Q4_0 rows (a multiple of 4 of them); the
    // repacked rows must dequantise identically to the originals.
    constexpr std::size_t rows_x4 = 36;
    const std::size_t blocks = kCols / brisk::kBlockSize;
    std::vector<BlockQ4_0> plain(rows_x4 * blocks);
    for (BlockQ4_0& b : plain) {
        b.d = brisk::float_to_half(0.001f + 0.001f * std::fabs(normal(rng)));
        for (std::uint8_t& q : b.qs) {
            q = byte();
        }
    }
    std::vector<brisk::BlockQ4_0x4> packed(rows_x4 / 4 * blocks);
    brisk::repack_q4_0x4(plain.data(), rows_x4, blocks, packed.data());
    for (std::size_t r = 0; r < rows_x4; ++r) {
        std::vector<float> a(kCols), b(kCols);
        brisk::dequantize_q4_0(plain.data() + r * blocks, a.data(), kCols);
        brisk::dequantize_q4_0x4_row(packed.data() + (r / 4) * blocks, r % 4, b.data(), kCols);
        CHECK(a == b);
    }
    check_format(brisk::WeightFormat::Q4_0x4, rows_x4, reinterpret_cast<const std::uint8_t*>(packed.data()), x);

    // Q5_0x4 the same way from Q5_0 rows.
    std::vector<brisk::BlockQ5_0> plain5(rows_x4 * blocks);
    for (brisk::BlockQ5_0& b : plain5) {
        b.d = brisk::float_to_half(0.001f + 0.001f * std::fabs(normal(rng)));
        for (std::uint8_t& q : b.qh) {
            q = byte();
        }
        for (std::uint8_t& q : b.qs) {
            q = byte();
        }
    }
    std::vector<brisk::BlockQ5_0x4> packed5(rows_x4 / 4 * blocks);
    brisk::repack_q5_0x4(plain5.data(), rows_x4, blocks, packed5.data());
    for (std::size_t r = 0; r < rows_x4; ++r) {
        std::vector<float> a(kCols), b(kCols);
        brisk::dequantize_q5_0(plain5.data() + r * blocks, a.data(), kCols);
        brisk::dequantize_q5_0x4_row(packed5.data() + (r / 4) * blocks, r % 4, b.data(), kCols);
        CHECK(a == b);
    }
    check_format(brisk::WeightFormat::Q5_0x4, rows_x4, reinterpret_cast<const std::uint8_t*>(packed5.data()), x);
}

}  // namespace

// IQ4_NL: each nibble indexes ggml's kvalues_iq4nl table, scaled by the block's d;
// low nibbles are the first 16 weights, high nibbles the next 16.
void test_dequantize_iq4_nl() {
    BlockQ4_0 block{};
    block.d = 0x4000;    // 2.0 as a half
    block.qs[0] = 0x0F;  // weight 0: index 15 (113), weight 16: index 0 (-127)
    block.qs[1] = 0x78;  // weight 1: index 8 (1), weight 17: index 7 (-10)
    std::vector<float> out(32);
    brisk::dequantize_iq4_nl(&block, out.data(), 32);
    CHECK(out[0] == 226.0f && out[16] == -254.0f && out[1] == 2.0f && out[17] == -20.0f);
    CHECK(out[2] == -254.0f && out[18] == -254.0f);  // zero bytes: index 0 twice
}

int main() {
    test_half_conversion_round_trips();
    test_dequantize_iq4_nl();
    test_quantize_q8_0();
    test_kernels_match_dequantised_reference();
    std::printf("kernels_test: ok (selected: %.*s)\n", static_cast<int>(brisk::kernels::kernel_set_name().size()),
                brisk::kernels::kernel_set_name().data());
    return 0;
}
