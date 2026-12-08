#pragma once
// The program's entry point in Rust (rust/src/ffi_engine.rs), and what passes
// between it and the Metal backend: the loaded model as a view (rust/src/metal.rs
// builds it; model.h's Model is filled from it), and the table of functions
// that drive a MetalSession (src/metal/metal_engine.cpp defines it). The table
// is passed at run time rather than linked, so the Rust library has no
// link-time dependency on the C++ one. Conventions as in rust_ffi.h.
#include "rust_ffi.h"
#include "rust_ffi_model.h"

extern "C" {

struct RsFloatsView {
    const float* ptr;
    std::size_t len;
};
// A matrix: its format (WeightFormat's number), floats (F32) or bytes, and shape.
struct RsMatrixView {
    std::uint32_t format;
    RsFloatsView f32;
    const std::uint8_t* bytes;
    std::size_t bytes_len;
    std::size_t rows, cols;
};
struct RsMixerView {
    RsFloatsView norm;
    RsMatrixView down, inject, up;
};
// Model::Layer field for field.
struct RsLayerView {
    RsFloatsView attention_norm;
    RsMatrixView conv_in, conv_out;
    RsFloatsView conv_weight;
    RsMatrixView ssm_qkv, ssm_gate, ssm_alpha, ssm_beta, ssm_out;
    RsFloatsView ssm_a, ssm_dt_bias, ssm_conv_weight, ssm_norm;
    RsMatrixView query, key, value;
    RsFloatsView query_norm, key_norm, query_bias, key_bias, value_bias, attention_sub_norm, attention_post_norm,
            feed_forward_post_norm;
    RsMatrixView attention_output;
    RsFloatsView feed_forward_norm;
    RsMatrixView gate, up;
    RsFloatsView feed_forward_sub_norm;
    RsMatrixView down, ple_gate, ple_proj;
    RsFloatsView ple_post_norm;
    float out_scale;
    RsMixerView hc_attn, hc_ffn;
    RsMatrixView index_q, index_k;
    RsFloatsView index_q_norm, index_k_norm;
    RsMatrixView router;
    const RsMatrixView *gate_exps, *up_exps, *down_exps;  // `experts` each
    std::size_t experts;
    RsFloatsView shared_gate;
    RsMatrixView ngram_key, ngram_value;
    RsFloatsView ngram_norm_key, ngram_norm_query, ngram_norm_conv, ngram_conv;
};
// The model (valid for the call it is passed to; what it points to lives as long as the session).
struct RsModelView {
    RsModelConfig config;
    RsMatrixView token_embedding, output_projection, ple_token_embedding, ple_model_proj;
    RsFloatsView ple_proj_norm, output_norm;
    RsMixerView output_hc;
    RsMatrixView mtp_eh_proj;
    RsFloatsView mtp_enorm, mtp_hnorm;
    const std::uint8_t* ngram_table;
    std::size_t ngram_table_len, ngram_row_bytes;
    const RsLayerView* layers;
    std::size_t layer_count;
};
// These views are mirrored field for field in rust/src/metal.rs and
// rust/src/ffi_model.rs; the sizes are asserted on both sides so that a field
// added to one side only fails the build instead of shifting what follows.
static_assert(sizeof(RsModelConfig) == 360 && sizeof(RsMatrixView) == 56 && sizeof(RsMixerView) == 184 &&
                      sizeof(RsLayerView) == 1968 && sizeof(RsModelView) == 928,
              "keep in step with the Rust views");

// Logits as a session returns them: valid until its next call.
struct RsFloatSpan {
    const float* ptr;
    std::size_t len;
};

struct BriskMetal;  // a MetalSession and the model view it reads

// A hidden sink (Engine::HiddenSink) in Rust: the batch's tokens, the position of
// the first, its rows, and the session's position; false (with `err`) fails the eval.
typedef bool (*BriskHiddenSink)(void* ctx, const std::int32_t* tokens, std::size_t n, std::size_t position,
                                const float* rows, std::size_t len, std::size_t session_position, RsBuf* err);

struct BriskMetalApi {
    // A session over `model`; `shards` are the mapped files its weights point into.
    bool (*create)(const RsModelView* model, const RsStr* shards, std::size_t n_shards, std::size_t max_context,
                   BriskMetal** out, RsBuf* err);
    // eval, or eval_all with `all`.
    bool (*eval)(BriskMetal* session, const std::int32_t* tokens, std::size_t n, bool all, RsFloatSpan* logits,
                 RsBuf* err);
    bool (*eval_head)(BriskMetal* session, const std::int32_t* tokens, std::size_t n, const float* hidden,
                      std::size_t hidden_len, bool logits, RsFloatSpan* out, RsBuf* err);
    bool (*rollback)(BriskMetal* session, std::size_t position, RsBuf* err);
    std::size_t (*position)(const BriskMetal* session);
    // A null sink removes it.
    void (*set_hidden_sink)(BriskMetal* session, BriskHiddenSink sink, void* ctx);
    void (*free)(BriskMetal* session);
};

// The brisk command line; returns the exit status. `metal` is null in a build without the GPU backend.
int brisk_rs_main(int argc, const char* const* argv, const BriskMetalApi* metal);

}  // extern "C"
