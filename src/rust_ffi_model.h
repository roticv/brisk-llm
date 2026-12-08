#pragma once
// A model's configuration as the Rust side hands it over (rust/src/ffi_model.rs),
// part of the model view the Metal backend reads (rust_ffi_engine.h).
#include "rust_ffi.h"

extern "C" {

struct RsU32s {
    const std::uint32_t* ptr;
    std::size_t len;
};
struct RsU64s {
    const std::uint64_t* ptr;
    std::size_t len;
};
struct RsF32s {
    const float* ptr;
    std::size_t len;
};

// ModelConfig field by field (model.h documents them); the arrays are valid while the model lives.
struct RsModelConfig {
    std::uint32_t architecture;  // numbered as brisk::Architecture
    std::uint32_t vocab_size, embedding_dim, layer_count, head_count, kv_head_count, head_dim, feed_forward_dim,
            context_length;
    float rope_base, rms_epsilon;
    bool rope_neox;
    RsF32s rope_factors, rope_factors_short, rope_factors_long;
    std::uint32_t rope_original_context, rope_dim;
    float rope_attn_factor;
    std::uint32_t sliding_window;
    float rope_base_local, rope_scale, embedding_scale, final_softcap;
    bool gelu;
    RsStr sliding_pattern;  // one byte per layer
    RsU32s kv_head_counts;
    std::uint32_t head_dim_local, kv_from_start;
    RsU32s ff_dims;
    std::uint32_t ple_dim;
    float attention_scale;
    bool value_norm;
    std::uint32_t conv_taps, no_rope_step;
    bool attention_gate;
    std::uint32_t ssm_state, ssm_k_heads, ssm_v_heads, ssm_inner, ssm_conv;
    bool ssm_sigmoid_gate;
    std::uint32_t hc_count, hc_rank, expert_count, expert_used, expert_ff, shared_ff, indexer_heads, indexer_dim,
            qsa_budget, qsa_block, ngram_layer, ngram_size, ngram_heads, ngram_dim, ngram_conv;
    std::int32_t ngram_eos;
    RsU64s ngram_multipliers, ngram_offsets, ngram_vocab;
    bool mtp;
    std::uint32_t mtp_block;
};

}  // extern "C"
