#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "quant.h"
#include "rust_ffi_kernels.h"

// The hot loops, with one implementation per instruction set. The best
// implementation the CPU supports is chosen the first time it is used. They
// are in Rust (rust/kernels: src/dispatch.rs and the neon*.rs files); the C++
// thread pool calls them through the function pointers here, on row ranges.
//
// Weights are `rows` rows of `cols` elements in a quantised format; `cols`
// must be a multiple of the format's block size. Activations are already
// quantised to the format the weights take (see takes_q8_k).

namespace brisk::kernels {

// out[r] = dot(row r of w, x).
using Matvec = BriskMatvec;

// The same for `n` activation rows at once: out[t * out_stride + r] = dot(row r of w, x row t).
// Each weight block is unpacked once and reused for every activation row, so
// this is compute-bound where the single-row version is memory-bound.
using Matmul = BriskMatmul;

// Some batched kernels want the activations rearranged first. `prepare`
// writes `prepared_bytes(n, blocks)` bytes that `matmul` then takes as `x`
// in place of the raw activation rows; both are null when not needed.
using Prepare = BriskPrepare;
using PreparedBytes = BriskPreparedBytes;

// Laid out as the Rust KernelSet (brisk_kernels::dispatch), which fills it.
struct KernelSet {
    Matvec matvec;
    Matmul matmul;
    Prepare prepare = nullptr;
    PreparedBytes prepared_bytes = nullptr;
    bool prepared_matvec = false;  // the matvec takes the prepared form too (the lookup-table ternary kernel)
};
static_assert(sizeof(KernelSet) == 5 * sizeof(void*) && offsetof(KernelSet, prepared_matvec) == 4 * sizeof(void*));

// The best kernels for `format` on this CPU. Throws std::runtime_error for F32.
inline KernelSet kernels_for(WeightFormat format) {
    KernelSet out{};
    if (!brisk_rs_kernels_for(static_cast<std::uint32_t>(format), &out)) {
        throw std::runtime_error("kernels: no quantised kernels for F32 weights");
    }
    return out;
}

// "generic", "neon", "dotprod" or "i8mm".
inline std::string_view kernel_set_name() { return rs_view(brisk_rs_kernel_set_name()); }

// True when Q4_0 (TQ2_0) matrices should be repacked to the four-row
// interleaved layout at load for this CPU.
inline bool prefers_q4_0x4() { return brisk_rs_prefers_q4_0x4(); }

// Implementations, for tests and benchmarks. Generic ones exist for every
// format on every platform; NEON ones only where listed.
inline KernelSet generic_kernels(WeightFormat format) {
    KernelSet out{};
    if (!brisk_rs_generic_kernels(static_cast<std::uint32_t>(format), &out)) {
        throw std::runtime_error("kernels: no quantised kernels for F32 weights");
    }
    return out;
}

}  // namespace brisk::kernels

// What brisk_rs_neon_kernels writes (declared in rust_ffi_kernels.h).
struct RsNamedKernels {
    RsStr name;
    brisk::kernels::KernelSet kernels;
};

namespace brisk::kernels {

#if defined(__aarch64__)
// Every NEON kernel set for `format` the CPU supports (as BRISK_KERNELS caps
// it), best last; empty where only the generic exists.
struct NamedKernels {
    std::string_view name;
    KernelSet kernels;
};
inline std::vector<NamedKernels> neon_kernels(WeightFormat format) {
    RsNamedKernels sets[4];
    const std::size_t count = brisk_rs_neon_kernels(static_cast<std::uint32_t>(format), sets, 4);
    std::vector<NamedKernels> out;
    for (std::size_t i = 0; i < count && i < 4; ++i) {
        out.push_back({rs_view(sets[i].name), sets[i].kernels});
    }
    return out;
}
#endif

}  // namespace brisk::kernels
