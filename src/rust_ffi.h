#pragma once
// The C ABI of brisk's Rust half (rust/src/ffi.rs): the GGUF parser and model
// downloads (the model configuration, tokenizer, chat templates and server have their own headers). Strings cross as (pointer, length); a fallible function
// returns true or fills `err`, which rust_check turns into std::runtime_error.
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

struct RsGgufHandle;
struct RsGgufKv {
    RsStr key;
    std::uint32_t kind;
    std::uint64_t scalar_u;  // integers (signed ones sign-extended) and bools
    double scalar_f;         // floats
    RsStr text;              // strings
    std::uint32_t array_elem_type;
    std::uint64_t array_count;
    RsStr array_data;
};
struct RsGgufTensor {
    RsStr name;
    std::uint32_t n_dims;
    std::uint64_t dims[4];
    std::uint32_t kind;
    std::uint64_t offset;
    RsStr data;
};
bool brisk_rs_gguf_parse(const void* data, std::size_t len, RsGgufHandle** out, RsBuf* err);
void brisk_rs_gguf_free(RsGgufHandle* h);
std::uint32_t brisk_rs_gguf_version(const RsGgufHandle* h);
std::size_t brisk_rs_gguf_metadata_count(const RsGgufHandle* h);
void brisk_rs_gguf_metadata(const RsGgufHandle* h, std::size_t i, RsGgufKv* out);
std::size_t brisk_rs_gguf_tensor_count(const RsGgufHandle* h);
void brisk_rs_gguf_tensor(const RsGgufHandle* h, std::size_t i, RsGgufTensor* out);
bool brisk_rs_gguf_strings(const void* data, std::size_t len, std::uint64_t count, RsStr* out, RsBuf* err);

struct RsCatalogEntry {
    RsStr name, file, url;
    std::uint64_t bytes;
    RsStr note;
    const std::uint64_t* shard_bytes;
    std::size_t shard_count;
};
std::size_t brisk_rs_catalog_len();
void brisk_rs_catalog_entry(std::size_t i, RsCatalogEntry* out);
bool brisk_rs_shard_name(RsStr first, std::size_t index, RsBuf* out, RsBuf* err);
bool brisk_rs_pull(std::size_t i, RsStr dir, bool quiet, RsBuf* out, RsBuf* err);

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
