#pragma once
// The C ABI of the HTTP server (rust/src/ffi_server.rs), and the table of C++
// engine functions it drives (src/engine_ffi.cpp). The table is passed at run
// time rather than linked, so the Rust library has no link-time dependency on
// the C++ one. Conventions as in rust_ffi.h: a fallible function returns false
// and fills `err`; no C++ exception crosses into Rust.
#include "rust_ffi.h"

extern "C" {

struct BriskEngine;   // a model's files, the model and its session (CPU or GPU)
struct BriskSampler;  // brisk::Sampler

struct BriskEngineApi {
    // Opens the model's files (ModelFiles); the first shard's bytes are then readable.
    bool (*open)(RsStr path, BriskEngine** out, RsBuf* err);
    RsStr (*gguf_bytes)(const BriskEngine* engine);
    // Checks the memory, loads the model and starts the session; `context` gets the tokens it holds.
    bool (*load)(BriskEngine* engine, std::size_t threads, bool gpu, std::size_t max_context, std::size_t* context,
                 RsBuf* err);
    // Pages the weights in (and locks them with `lock`); `bytes` gets the bytes touched.
    bool (*prefetch)(const BriskEngine* engine, bool lock, std::size_t* bytes, RsBuf* err);
    // Appends tokens; the logits for the next token are kept for `sample`.
    bool (*eval)(BriskEngine* engine, const std::int32_t* tokens, std::size_t n, RsBuf* err);
    bool (*rollback)(BriskEngine* engine, std::size_t position, RsBuf* err);
    std::size_t (*position)(const BriskEngine* engine);
    void (*free)(BriskEngine* engine);
    bool (*sampler_new)(float temperature, std::uint32_t top_k, float top_p, std::uint64_t seed, BriskSampler** out,
                        RsBuf* err);
    // A token from the logits of the last eval.
    bool (*sample)(BriskSampler* sampler, const BriskEngine* engine, std::int32_t* out, RsBuf* err);
    void (*sampler_free)(BriskSampler* sampler);
};

struct RsServeOptions {
    RsStr model_path, host;
    std::int32_t port;
    std::size_t threads;
    bool gpu;
    std::size_t max_context;
    RsStr name;
    bool verbose, prefetch, lock;
    std::size_t max_queue;
};

// Serves until SIGINT or SIGTERM.
bool brisk_rs_serve(const RsServeOptions* options, const BriskEngineApi* engine, RsBuf* err);

}  // extern "C"
