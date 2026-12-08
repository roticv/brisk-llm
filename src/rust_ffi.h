#pragma once
// The shared types of the C ABI between the Rust program and the C++ (rust/src/ffi.rs);
// the kernels, quantised formats, model view and entry point have their own headers.
// Strings cross as (pointer, length); a fallible function returns true or
// fills `err`, which rust_check turns into std::runtime_error.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

extern "C" {

struct RsStr {
    const char* ptr;
    std::size_t len;
};
struct RsBuf {
    char* ptr;
    std::size_t len;
};
void brisk_rs_buf_free(RsBuf buf);
// A copy of `len` bytes owned by Rust (for an error C++ hands to Rust).
RsBuf brisk_rs_buf_new(const char* data, std::size_t len);

}  // extern "C"

namespace brisk {

inline RsStr rs_str(std::string_view s) { return {s.data(), s.size()}; }
inline std::string_view rs_view(RsStr s) { return {s.ptr, s.len}; }

// Takes ownership of a buffer from Rust: its bytes as a string, the buffer freed.
inline std::string rs_take(RsBuf buf) {
    std::string out(buf.ptr, buf.len);
    brisk_rs_buf_free(buf);
    return out;
}

// Throws the error a fallible call reported, if it failed.
inline void rust_check(bool ok, RsBuf& err) {
    if (!ok) {
        throw std::runtime_error(rs_take(err));
    }
}

}  // namespace brisk
