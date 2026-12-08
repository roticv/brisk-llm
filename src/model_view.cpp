// The C++ view of the Rust model (model.h), for the Metal backend: copies the
// descriptors rust/src/metal.rs hands over into Model's fields.
#include "model.h"

#include "rust_ffi_engine.h"

namespace brisk {

namespace {

template <typename T>
std::vector<T> copy_of(const T* p, std::size_t n) {
    return n == 0 ? std::vector<T>() : std::vector<T>(p, p + n);
}

std::span<const float> floats(const RsFloatsView& f) {
    return f.len == 0 ? std::span<const float>() : std::span<const float>(f.ptr, f.len);
}

Matrix matrix(const RsMatrixView& m) {
    Matrix out;
    out.format = static_cast<WeightFormat>(m.format);
    out.f32 = floats(m.f32);
    if (m.bytes_len != 0) {
        out.bytes = {reinterpret_cast<const std::byte*>(m.bytes), m.bytes_len};
    }
    out.rows = m.rows;
    out.cols = m.cols;
    return out;
}

Model::Layer::HcMixer mixer(const RsMixerView& m) {
    return {floats(m.norm), matrix(m.down), matrix(m.inject), matrix(m.up)};
}

std::vector<Matrix> matrices(const RsMatrixView* m, std::size_t n) {
    std::vector<Matrix> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back(matrix(m[i]));
    }
    return out;
}

ModelConfig config_of(const RsModelConfig& r) {
    static_assert(static_cast<std::uint32_t>(Architecture::Qwen4) == 10, "numbered as rust/engine/src/config.rs");
    ModelConfig c;
    c.architecture = static_cast<Architecture>(r.architecture);
    c.vocab_size = r.vocab_size;
    c.embedding_dim = r.embedding_dim;
    c.layer_count = r.layer_count;
    c.head_count = r.head_count;
    c.kv_head_count = r.kv_head_count;
    c.head_dim = r.head_dim;
    c.feed_forward_dim = r.feed_forward_dim;
    c.context_length = r.context_length;
    c.rope_base = r.rope_base;
    c.rms_epsilon = r.rms_epsilon;
    c.rope_neox = r.rope_neox;
    c.rope_factors = copy_of(r.rope_factors.ptr, r.rope_factors.len);
    c.rope_factors_short = copy_of(r.rope_factors_short.ptr, r.rope_factors_short.len);
    c.rope_factors_long = copy_of(r.rope_factors_long.ptr, r.rope_factors_long.len);
    c.rope_original_context = r.rope_original_context;
    c.rope_dim = r.rope_dim;
    c.rope_attn_factor = r.rope_attn_factor;
    c.sliding_window = r.sliding_window;
    c.rope_base_local = r.rope_base_local;
    c.rope_scale = r.rope_scale;
    c.embedding_scale = r.embedding_scale;
    c.final_softcap = r.final_softcap;
    c.gelu = r.gelu;
    c.sliding_pattern = copy_of(reinterpret_cast<const std::uint8_t*>(r.sliding_pattern.ptr), r.sliding_pattern.len);
    c.kv_head_counts = copy_of(r.kv_head_counts.ptr, r.kv_head_counts.len);
    c.head_dim_local = r.head_dim_local;
    c.kv_from_start = r.kv_from_start;
    c.ff_dims = copy_of(r.ff_dims.ptr, r.ff_dims.len);
    c.ple_dim = r.ple_dim;
    c.attention_scale = r.attention_scale;
    c.value_norm = r.value_norm;
    c.conv_taps = r.conv_taps;
    c.no_rope_step = r.no_rope_step;
    c.attention_gate = r.attention_gate;
    c.ssm_state = r.ssm_state;
    c.ssm_k_heads = r.ssm_k_heads;
    c.ssm_v_heads = r.ssm_v_heads;
    c.ssm_inner = r.ssm_inner;
    c.ssm_conv = r.ssm_conv;
    c.ssm_sigmoid_gate = r.ssm_sigmoid_gate;
    c.hc_count = r.hc_count;
    c.hc_rank = r.hc_rank;
    c.expert_count = r.expert_count;
    c.expert_used = r.expert_used;
    c.expert_ff = r.expert_ff;
    c.shared_ff = r.shared_ff;
    c.indexer_heads = r.indexer_heads;
    c.indexer_dim = r.indexer_dim;
    c.qsa_budget = r.qsa_budget;
    c.qsa_block = r.qsa_block;
    c.ngram_layer = r.ngram_layer;
    c.ngram_size = r.ngram_size;
    c.ngram_heads = r.ngram_heads;
    c.ngram_dim = r.ngram_dim;
    c.ngram_conv = r.ngram_conv;
    c.ngram_eos = r.ngram_eos;
    c.ngram_multipliers = copy_of(r.ngram_multipliers.ptr, r.ngram_multipliers.len);
    c.ngram_offsets = copy_of(r.ngram_offsets.ptr, r.ngram_offsets.len);
    c.ngram_vocab = copy_of(r.ngram_vocab.ptr, r.ngram_vocab.len);
    c.mtp = r.mtp;
    c.mtp_block = r.mtp_block;
    return c;
}

}  // namespace

Model::Model(const RsModelView& v)
    : config_(config_of(v.config)),
      output_hc_(mixer(v.output_hc)),
      mtp_eh_proj_(matrix(v.mtp_eh_proj)),
      mtp_enorm_(floats(v.mtp_enorm)),
      mtp_hnorm_(floats(v.mtp_hnorm)),
      ngram_row_bytes_(v.ngram_row_bytes),
      token_embedding_(matrix(v.token_embedding)),
      output_projection_(matrix(v.output_projection)),
      ple_token_embedding_(matrix(v.ple_token_embedding)),
      ple_model_proj_(matrix(v.ple_model_proj)),
      ple_proj_norm_(floats(v.ple_proj_norm)),
      output_norm_(floats(v.output_norm)) {
    if (v.ngram_table_len != 0) {
        ngram_table_ = {reinterpret_cast<const std::byte*>(v.ngram_table), v.ngram_table_len};
    }
    layers_.reserve(v.layer_count);
    for (std::size_t i = 0; i < v.layer_count; ++i) {
        const RsLayerView& r = v.layers[i];
        Layer l;
        l.attention_norm = floats(r.attention_norm);
        l.conv_in = matrix(r.conv_in);
        l.conv_out = matrix(r.conv_out);
        l.conv_weight = floats(r.conv_weight);
        l.ssm_qkv = matrix(r.ssm_qkv);
        l.ssm_gate = matrix(r.ssm_gate);
        l.ssm_alpha = matrix(r.ssm_alpha);
        l.ssm_beta = matrix(r.ssm_beta);
        l.ssm_out = matrix(r.ssm_out);
        l.ssm_a = floats(r.ssm_a);
        l.ssm_dt_bias = floats(r.ssm_dt_bias);
        l.ssm_conv_weight = floats(r.ssm_conv_weight);
        l.ssm_norm = floats(r.ssm_norm);
        l.query = matrix(r.query);
        l.key = matrix(r.key);
        l.value = matrix(r.value);
        l.query_norm = floats(r.query_norm);
        l.key_norm = floats(r.key_norm);
        l.query_bias = floats(r.query_bias);
        l.key_bias = floats(r.key_bias);
        l.value_bias = floats(r.value_bias);
        l.attention_sub_norm = floats(r.attention_sub_norm);
        l.attention_post_norm = floats(r.attention_post_norm);
        l.feed_forward_post_norm = floats(r.feed_forward_post_norm);
        l.attention_output = matrix(r.attention_output);
        l.feed_forward_norm = floats(r.feed_forward_norm);
        l.gate = matrix(r.gate);
        l.up = matrix(r.up);
        l.feed_forward_sub_norm = floats(r.feed_forward_sub_norm);
        l.down = matrix(r.down);
        l.ple_gate = matrix(r.ple_gate);
        l.ple_proj = matrix(r.ple_proj);
        l.ple_post_norm = floats(r.ple_post_norm);
        l.out_scale = r.out_scale;
        l.hc_attn = mixer(r.hc_attn);
        l.hc_ffn = mixer(r.hc_ffn);
        l.index_q = matrix(r.index_q);
        l.index_k = matrix(r.index_k);
        l.index_q_norm = floats(r.index_q_norm);
        l.index_k_norm = floats(r.index_k_norm);
        l.router = matrix(r.router);
        l.gate_exps = matrices(r.gate_exps, r.experts);
        l.up_exps = matrices(r.up_exps, r.experts);
        l.down_exps = matrices(r.down_exps, r.experts);
        l.shared_gate = floats(r.shared_gate);
        l.ngram_key = matrix(r.ngram_key);
        l.ngram_value = matrix(r.ngram_value);
        l.ngram_norm_key = floats(r.ngram_norm_key);
        l.ngram_norm_query = floats(r.ngram_norm_query);
        l.ngram_norm_conv = floats(r.ngram_norm_conv);
        l.ngram_conv = floats(r.ngram_conv);
        layers_.push_back(std::move(l));
    }
}

}  // namespace brisk
