#pragma once

// Helpers shared by the CPU forward passes (model.cpp, model_qwen4.cpp).

#include <chrono>
#include <cstddef>
#include <optional>
#include <span>
#include <string>

#include "gguf.h"
#include "model.h"

namespace brisk {

// The most tokens processed in one pass; bounds the scratch memory.
inline constexpr std::size_t kMaxBatch = 256;

// Adds the time from its construction to its destruction to a profile counter.
class Timed {
public:
    explicit Timed(double& counter) : counter_(counter), start_(std::chrono::steady_clock::now()) {}
    ~Timed() { counter_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count(); }

private:
    double& counter_;
    std::chrono::steady_clock::time_point start_;
};

namespace detail {

[[noreturn]] void fail(const std::string& what);
float bfloat_to_float(std::uint16_t b);
// Row r of a weight matrix as floats, in any format.
void embedding_row(const Matrix& m, std::size_t r, std::span<float> out);
std::optional<WeightFormat> weight_format(TensorType type);
// out = x / sqrt(mean(x^2) + epsilon) * weight (no weight: plain). `x` and `out` may alias.
void rms_norm(std::span<const float> x, std::span<const float> weight, float epsilon, std::span<float> out);
// Rotary embedding of the first rope.size() dimensions; rope holds cos, sin per pair.
void apply_rope(std::span<float> head, std::span<const float> rope, bool neox);
std::uint32_t require_u32(const GgufFile& file, const std::string& key);
float require_f32(const GgufFile& file, const std::string& key);

}  // namespace detail

// Qwen4's configuration (model_qwen4.cpp; Model::parse_config hands over to it).
ModelConfig parse_qwen4_config(const GgufFile& file);

}  // namespace brisk
