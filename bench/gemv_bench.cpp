// GPU gemv time on Qwen4-35B-A3B's one-token shapes with the weights cold (each
// multiply reads another copy of the matrix, as a token reads its matrices), and
// a sweep over rows, which separates a dispatch's fixed cost from its reading:
// on the M4 a gemv of about 2 MB takes 30-40 us against about 22 at bandwidth,
// and about the same 22 when its weights are already in the cache.
#include <cstdio>

#include "metal/metal_session.h"
#include "quant.h"

using brisk::WeightFormat;

namespace {

void run(const char* name, WeightFormat f, std::size_t rows, std::size_t cols) {
    const double mb = double(rows) * cols / brisk::block_elements(f) * brisk::block_bytes(f) / 1e6;
    const double secs = brisk::metal_gemv_cold_seconds(f, rows, cols, 1, mb > 100 ? 20 : 400);
    std::printf("%-28s %8.1f us  %6.1f GB/s  (%.2f MB)\n", name, secs * 1e6, mb / 1e3 / secs, mb);
}

}  // namespace

int main() {
    brisk::metal_gemv_cold_seconds(WeightFormat::Q8_0, 12288, 2048, 1, 200);  // the GPU clock ramps up first
    run("output 248320x2048 q8_0", WeightFormat::Q8_0, 248320, 2048);
    run("qkv+gate 12288x2048 q8_0", WeightFormat::Q8_0, 12288, 2048);
    run("attn q 8192x2048 q8_0", WeightFormat::Q8_0, 8192, 2048);
    run("ssm_out 2048x4096 q8_0", WeightFormat::Q8_0, 2048, 4096);
    run("mixer down 260x8192 q8_0", WeightFormat::Q8_0, 260, 8192);
    run("mixer up 8192x256 q8_0", WeightFormat::Q8_0, 8192, 256);
    run("shared gate 512x2048 q8_0", WeightFormat::Q8_0, 512, 2048);
    run("shared down 2048x512 q8_0", WeightFormat::Q8_0, 2048, 512);
    run("expert gate 512x2048 q4_k", WeightFormat::Q4_K, 512, 2048);
    run("expert down 2048x512 q4_k", WeightFormat::Q4_K, 2048, 512);
    for (const WeightFormat f : {WeightFormat::Q4_K, WeightFormat::Q8_0}) {
        for (std::size_t rows = 256; rows <= 32768; rows *= 2) {
            char name[64];
            std::snprintf(name, sizeof name, "%s %zux2048", f == WeightFormat::Q4_K ? "q4_k" : "q8_0", rows);
            run(name, f, rows, 2048);
        }
    }
}
