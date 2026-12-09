#pragma once
// The shared types of the C ABI through which the C++ tests and benchmarks reach
// the Rust library (rust/src/ffi.rs); the kernels and quantised formats have
// their own headers. Strings cross as (pointer, length).
#include <cstddef>
#include <cstdint>
#include <string_view>

extern "C" {

struct RsStr {
    const char* ptr;
    std::size_t len;
};

}  // extern "C"

namespace brisk {

inline std::string_view rs_view(RsStr s) { return {s.ptr, s.len}; }

}  // namespace brisk
