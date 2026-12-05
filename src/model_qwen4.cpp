// Qwen4 MoE (GGUF architecture "qwen4exp") on the CPU: loading and the forward pass.
//
// The layers are Qwen3.5's (Gated DeltaNet with every fourth layer gated full
// attention; Session::forward_recurrent and forward_attention), with four
// additions, each following llama.cpp's graph (src/models/qwen4exp.cpp):
//
// - Hyper-connections in place of the norms. The residual is hc_count streams
//   of embedding_dim. Before the token mixer and before the MoE, a mixer RMS-
//   normalises each stream with its own weight (the converter folded the
//   reference's 1 + w), takes a rank-hc_rank projection of all streams,
//   lo = SiLU(down(x) / hc), gates each normalised stream by sigmoid(up(lo))
//   and averages the streams: that is the block's input. The block's output o
//   goes back into stream s as h_s += 2 sigmoid(inject_s(x) / hc) o. The
//   output norm is one more mixer (no inject).
// - A mixture of experts in every layer: softmax over the experts, the top
//   expert_used renormalised to sum 1, each a SwiGLU of width expert_ff, plus a
//   shared SwiGLU expert scaled by sigmoid(shared_gate . x).
// - Qwen Sparse Attention: on the full-attention layers an indexer scores
//   blocks of qsa_block positions with a pooled key each, and a query attends to
//   its top qsa_budget / qsa_block complete blocks plus the incomplete one.
//   With no more complete blocks than that in view, it attends to everything.
// - An n-gram hash embedding added to the residual before one layer's mixer
//   (forward_ngram).

#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "kernels.h"
#include "kernels_f32.h"
#include "model_internal.h"

namespace brisk {

using namespace detail;

namespace {

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// An integer array of any width, as unsigned 64-bit values.
std::vector<std::uint64_t> integers(const GgufFile& file, const std::string& key) {
    const auto a = file.get<GgufArray>(key);
    if (!a) {
        fail("missing metadata '" + key + "'");
    }
    std::vector<std::uint64_t> out;
    auto take = [&](const auto& values) {
        for (const auto v : values) {
            if (v < 0) {
                fail("negative value in '" + key + "'");
            }
            out.push_back(static_cast<std::uint64_t>(v));
        }
    };
    switch (a->elem_type) {
        case GgufType::U64:
            return a->values<std::uint64_t>();
        case GgufType::I64:
            take(a->values<std::int64_t>());
            break;
        case GgufType::U32:
            for (const std::uint32_t v : a->values<std::uint32_t>()) {
                out.push_back(v);
            }
            break;
        case GgufType::I32:
            take(a->values<std::int32_t>());
            break;
        case GgufType::U8:
            for (const std::uint8_t v : a->values<std::uint8_t>()) {
                out.push_back(v);
            }
            break;
        case GgufType::Bool:
            for (std::size_t i = 0; i < a->count; ++i) {
                out.push_back(a->data[i] != std::byte{0} ? 1 : 0);
            }
            break;
        default:
            fail("'" + key + "' is not an integer array");
    }
    return out;
}

// cos, sin pairs for the first `dim` dimensions at `position`, built the way
// Session::eval_batch builds its table (repeated multiplication, as llama.cpp).
void rope_at(std::size_t position, std::size_t dim, float base, float* out) {
    const float theta_scale = std::pow(base, -2.0f / static_cast<float>(dim));
    float theta = static_cast<float>(position);
    for (std::size_t i = 0; i < dim / 2; ++i) {
        out[2 * i] = std::cos(theta);
        out[2 * i + 1] = std::sin(theta);
        theta *= theta_scale;
    }
}

constexpr std::size_t kMaxExpertsUsed = 32;

}  // namespace

ModelConfig parse_qwen4_config(const GgufFile& file) {
    ModelConfig c;
    c.architecture = Architecture::Qwen4;
    const std::string p = "qwen4exp.";
    c.embedding_dim = require_u32(file, p + "embedding_length");
    c.layer_count = require_u32(file, p + "block_count");
    // A multi-token prediction head comes as a file of its own whose block count
    // includes the trunk's layers but whose tensors are the head's block alone.
    const std::uint32_t nextn = file.get<std::uint32_t>(p + "nextn_predict_layers").value_or(0);
    if (nextn > c.layer_count) {
        fail("qwen4: more prediction-head layers than blocks");
    }
    c.layer_count -= nextn;  // the trunk's layers
    if (nextn != 0 && file.tensor("blk.0.hc_attn_norm.weight") == nullptr) {
        if (nextn != 1) {
            fail("qwen4: one prediction-head layer is supported");
        }
        c.mtp = true;
        c.mtp_block = c.layer_count;
        c.layer_count = 1;
    }
    // The file's index of layer l (the head's block for a head).
    const auto block_of = [&](std::size_t l) { return c.mtp ? c.mtp_block + l : l; };
    c.head_count = require_u32(file, p + "attention.head_count");
    c.kv_head_count = require_u32(file, p + "attention.head_count_kv");
    c.head_dim = require_u32(file, p + "attention.key_length");
    if (file.get<std::uint32_t>(p + "attention.value_length").value_or(c.head_dim) != c.head_dim) {
        fail("qwen4: key and value head sizes differ");
    }
    c.context_length = require_u32(file, p + "context_length");
    c.rope_base = require_f32(file, p + "rope.freq_base");
    c.rms_epsilon = require_f32(file, p + "attention.layer_norm_rms_epsilon");
    // The file's interleaved multi-section RoPE reduces to NeoX RoPE for text (all sections see the same position).
    c.rope_dim = require_u32(file, p + "rope.dimension_count");
    c.rope_neox = true;
    c.attention_gate = true;
    c.ssm_sigmoid_gate = true;
    if (c.embedding_dim == 0 || c.layer_count == 0 || c.head_count == 0 || c.kv_head_count == 0 ||
        c.context_length == 0) {
        fail("qwen4: a model dimension is zero");
    }
    if (c.head_dim == 0 || c.head_dim % 32 != 0 || c.rope_dim == 0 || c.rope_dim > c.head_dim || c.rope_dim % 2 != 0) {
        fail("qwen4: unsupported head or rotary size");
    }
    if (c.head_count % c.kv_head_count != 0 || c.head_count / c.kv_head_count > kMaxHeadsPerKv) {
        fail("qwen4: unsupported query heads per key/value head");
    }

    c.ssm_state = require_u32(file, p + "ssm.state_size");
    c.ssm_k_heads = require_u32(file, p + "ssm.group_count");
    c.ssm_v_heads = require_u32(file, p + "ssm.time_step_rank");
    c.ssm_inner = require_u32(file, p + "ssm.inner_size");
    c.ssm_conv = require_u32(file, p + "ssm.conv_kernel");
    if (c.ssm_k_heads == 0 || c.ssm_v_heads == 0 || c.ssm_v_heads % c.ssm_k_heads != 0 ||
        c.ssm_inner % c.ssm_v_heads != 0 || c.ssm_v_dim() != c.ssm_state || c.ssm_state > 256 || c.ssm_conv < 2 ||
        c.ssm_conv > 8) {
        fail("qwen4: unsupported DeltaNet shape");
    }
    const std::uint32_t interval = file.get<std::uint32_t>(p + "full_attention_interval").value_or(4);
    if (interval == 0) {
        fail("qwen4: full_attention_interval is zero");
    }
    c.kv_head_counts.assign(c.layer_count, 0);
    for (std::size_t l = 0; l < c.layer_count; ++l) {
        if (c.mtp || (l + 1) % interval == 0) {  // the head's layer is full attention
            c.kv_head_counts[l] = c.kv_head_count;
        }
    }
    if (file.get<GgufArray>(p + "attention.recurrent_layers")) {
        const std::vector<std::uint64_t> recurrent = integers(file, p + "attention.recurrent_layers");
        if (recurrent.size() < block_of(c.layer_count - 1) + 1) {
            fail("qwen4: recurrent_layers is too short");
        }
        for (std::size_t l = 0; l < c.layer_count; ++l) {
            if ((recurrent[block_of(l)] != 0) != c.layer_is_recurrent(l)) {
                fail("qwen4: recurrent_layers disagrees with full_attention_interval");
            }
        }
    }

    c.hc_count = require_u32(file, p + "hyper_connection.count");
    c.hc_rank = require_u32(file, p + "hyper_connection.low_rank");
    if (c.hc_count < 2 || c.hc_count > 16 || c.hc_rank == 0) {
        fail("qwen4: unsupported hyper-connection shape");
    }

    c.expert_count = require_u32(file, p + "expert_count");
    c.expert_used = require_u32(file, p + "expert_used_count");
    c.expert_ff = require_u32(file, p + "expert_feed_forward_length");
    c.shared_ff = require_u32(file, p + "expert_shared_feed_forward_length");
    if (c.expert_count == 0 || c.expert_used == 0 || c.expert_used > c.expert_count ||
        c.expert_used > kMaxExpertsUsed || c.expert_ff == 0 || c.shared_ff == 0) {
        fail("qwen4: unsupported expert shape");
    }
    c.feed_forward_dim = c.shared_ff;  // sizes the shared expert's scratch

    c.indexer_heads = require_u32(file, p + "attention.indexer.head_count");
    c.indexer_dim = require_u32(file, p + "attention.indexer.key_length");
    c.qsa_budget = require_u32(file, p + "attention.indexer.top_k");
    const std::vector<std::uint64_t> ratios = integers(file, p + "attention.compress_ratios");
    if (ratios.size() < block_of(c.layer_count - 1) + 1) {
        fail("qwen4: compress_ratios is too short");
    }
    for (std::size_t l = 0; l < c.layer_count; ++l) {
        const std::uint64_t ratio = ratios[block_of(l)];
        if ((ratio != 0) == c.layer_is_recurrent(l)) {
            fail("qwen4: sparse attention is expected on exactly the attention layers");
        }
        if (ratio == 0) {
            continue;
        }
        if (c.qsa_block != 0 && ratio != c.qsa_block) {
            fail("qwen4: the sparse attention layers' block sizes differ");
        }
        c.qsa_block = static_cast<std::uint32_t>(ratio);
    }
    // BRISK_QSA_BUDGET (testing): a smaller budget, so sparse selection engages within a short text.
    if (const char* budget = std::getenv("BRISK_QSA_BUDGET")) {
        c.qsa_budget = static_cast<std::uint32_t>(std::strtoul(budget, nullptr, 10));
    }
    if (c.indexer_heads == 0 || c.indexer_dim == 0 || c.indexer_dim % 32 != 0 || c.indexer_dim < c.rope_dim ||
        c.qsa_block < 2 || c.qsa_budget == 0 || c.qsa_budget % c.qsa_block != 0) {
        fail("qwen4: unsupported sparse attention shape");
    }

    if (!c.mtp && file.get<GgufArray>(p + "ple.layers")) {
        const std::vector<std::uint64_t> layers = integers(file, p + "ple.layers");
        if (layers.size() != 1 || layers[0] >= c.layer_count || !c.layer_is_recurrent(layers[0])) {
            fail("qwen4: one n-gram embedding layer, a linear-attention one, is supported");
        }
        c.ngram_layer = static_cast<std::uint32_t>(layers[0]);
        c.ngram_size = require_u32(file, p + "ple.ngram_size");
        const std::uint32_t per_gram = require_u32(file, p + "ple.heads_per_ngram");
        c.ngram_heads = (c.ngram_size - 1) * per_gram;
        c.ngram_dim = require_u32(file, p + "embedding_length_per_layer_input");
        c.ngram_conv = require_u32(file, p + "ple.conv_kernel");
        c.ngram_eos = static_cast<std::int32_t>(require_u32(file, p + "ple.eos_token_id"));
        c.ngram_multipliers = integers(file, p + "ple.layer_multipliers");
        c.ngram_offsets = integers(file, p + "ple.head_offsets");
        c.ngram_vocab = integers(file, p + "ple.head_vocab_sizes");
        if (c.ngram_size < 2 || c.ngram_size > 8 || per_gram == 0 || c.ngram_dim == 0 || c.ngram_dim % 32 != 0 ||
            std::size_t{c.ngram_heads} * c.ngram_dim != c.embedding_dim || c.ngram_conv == 0 || c.ngram_conv > 8 ||
            c.ngram_multipliers.size() < c.ngram_size || c.ngram_offsets.size() < c.ngram_heads ||
            c.ngram_vocab.size() < c.ngram_heads) {
            fail("qwen4: unsupported n-gram embedding shape");
        }
        for (std::size_t h = 0; h < c.ngram_heads; ++h) {
            if (c.ngram_vocab[h] == 0) {
                fail("qwen4: an n-gram head has no rows");
            }
        }
    }

    const TensorInfo* embedding = file.tensor("token_embd.weight");
    if (embedding == nullptr || embedding->dims.size() != 2 || embedding->dims[0] != c.embedding_dim ||
        embedding->dims[1] == 0 || embedding->dims[1] > 0x7FFFFFFF) {
        fail("qwen4: missing or misshapen token_embd.weight");
    }
    c.vocab_size = static_cast<std::uint32_t>(embedding->dims[1]);
    return c;
}

Model::Layer::HcMixer Model::load_mixer(const GgufFile& file, const std::string& prefix, bool inject) {
    const ModelConfig& c = config_;
    const std::size_t residual = c.residual_dim();
    Layer::HcMixer m;
    m.norm = load(file, prefix + "norm.weight", residual);
    if (inject && file.tensor(prefix + "down_inject.weight") != nullptr) {
        // One tensor: the hc_rank low-rank rows, then the hc_count inject rows.
        const std::size_t total = std::size_t{c.hc_rank} + c.hc_count;
        m.down = load_matrix_rows(file, prefix + "down_inject.weight", 0, c.hc_rank, total, residual);
        m.inject = load_matrix_rows(file, prefix + "down_inject.weight", c.hc_rank, c.hc_count, total, residual);
    } else {
        m.down = load_matrix(file, prefix + "down.weight", c.hc_rank, residual);
        if (inject) {
            m.inject = load_matrix(file, prefix + "inject.weight", c.hc_count, residual);
        }
    }
    m.up = load_matrix(file, prefix + "up.weight", residual, c.hc_rank);
    return m;
}

std::vector<Matrix> Model::load_experts(const GgufFile& file, std::string_view name, std::size_t count,
                                        std::size_t rows, std::size_t cols) {
    const TensorInfo* info = file.tensor(name);
    if (info == nullptr) {
        fail("missing tensor '" + std::string(name) + "'");
    }
    if (info->dims.size() != 3 || info->dims[0] != cols || info->dims[1] != rows || info->dims[2] != count) {
        fail("tensor '" + std::string(name) + "' has an unexpected shape");
    }
    const auto format = weight_format(info->type);
    if (!format || cols % block_elements(*format) != 0) {
        fail("tensor '" + std::string(name) + "' has type " + std::string(to_string(info->type)) +
             ", not a supported quantised one");
    }
    // Used in place, not repacked: the experts are most of the file, and a
    // copy would hold them in memory rather than in the page cache.
    Matrix m;
    m.format = *format;
    m.rows = rows;
    m.cols = cols;
    const std::size_t bytes = rows * m.row_bytes();
    if (info->data.size() != count * bytes || reinterpret_cast<std::uintptr_t>(info->data.data()) % 4 != 0) {
        fail("tensor '" + std::string(name) + "' has unexpected quantised data");
    }
    std::vector<Matrix> out(count, m);
    for (std::size_t e = 0; e < count; ++e) {
        out[e].bytes = info->data.subspan(e * bytes, bytes);
    }
    return out;
}

void Model::load_qwen4(const GgufFile& file) {
    const ModelConfig& c = config_;
    const std::size_t embd = c.embedding_dim;
    const std::size_t query_dim = std::size_t{c.head_count} * c.head_dim;
    const std::size_t kv_dim = std::size_t{c.kv_head_count} * c.head_dim;

    token_embedding_ = load_matrix(file, "token_embd.weight", c.vocab_size, embd);
    output_projection_ = file.tensor("output.weight") != nullptr
                                 ? load_matrix(file, "output.weight", c.vocab_size, embd)
                                 : token_embedding_;
    if (c.mtp) {  // the head's own output mixer, and its input projection
        const std::string head = "blk." + std::to_string(c.mtp_block) + ".nextn.";
        output_hc_ = load_mixer(file, head + "hc_head_", false);
        mtp_eh_proj_ = load_matrix(file, head + "eh_proj.weight", embd, 2 * embd);
        mtp_enorm_ = load(file, head + "enorm.weight", embd);
        mtp_hnorm_ = load(file, head + "hnorm.weight", c.residual_dim());
    } else {
        output_hc_ = load_mixer(file, "output_hc_", false);
    }

    if (c.has_ngram()) {
        const TensorInfo* table = file.tensor("per_layer_token_embd.weight");
        if (table == nullptr) {
            fail("missing tensor 'per_layer_token_embd.weight'");
        }
        if (table->type != TensorType::IQ4_NL || table->dims.size() != 2 || table->dims[0] != c.ngram_dim) {
            fail("qwen4: per_layer_token_embd.weight is expected as IQ4_NL rows of " + std::to_string(c.ngram_dim));
        }
        ngram_row_bytes_ = c.ngram_dim / 32 * 18;
        ngram_table_ = table->data;
        for (std::size_t h = 0; h < c.ngram_heads; ++h) {
            if (c.ngram_offsets[h] + c.ngram_vocab[h] > table->dims[1]) {
                fail("qwen4: an n-gram head's rows lie outside the table");
            }
        }
    }

    layers_.resize(c.layer_count);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const std::string block = "blk." + std::to_string(c.mtp ? c.mtp_block + i : i) + ".";
        Layer& layer = layers_[i];
        layer.hc_attn = load_mixer(file, block + "hc_attn_", true);
        layer.hc_ffn = load_mixer(file, block + "hc_ffn_", true);
        if (c.layer_is_recurrent(i)) {
            const std::size_t qkv = c.ssm_qkv_dim();
            if (file.tensor(block + "attn_qkv_gate.weight") != nullptr) {  // q|k|v rows, then the output gate's
                layer.ssm_qkv = load_matrix_rows(file, block + "attn_qkv_gate.weight", 0, qkv, qkv + c.ssm_inner, embd);
                layer.ssm_gate = load_matrix_rows(file, block + "attn_qkv_gate.weight", qkv, c.ssm_inner,
                                                  qkv + c.ssm_inner, embd);
            } else {
                layer.ssm_qkv = load_matrix(file, block + "attn_qkv.weight", qkv, embd);
                layer.ssm_gate = load_matrix(file, block + "attn_gate.weight", c.ssm_inner, embd);
            }
            if (file.tensor(block + "ssm_beta_alpha.weight") != nullptr) {  // beta rows, then alpha
                layer.ssm_beta = load_matrix_rows(file, block + "ssm_beta_alpha.weight", 0, c.ssm_v_heads,
                                                  2 * std::size_t{c.ssm_v_heads}, embd);
                layer.ssm_alpha = load_matrix_rows(file, block + "ssm_beta_alpha.weight", c.ssm_v_heads, c.ssm_v_heads,
                                                   2 * std::size_t{c.ssm_v_heads}, embd);
            } else {
                layer.ssm_beta = load_matrix(file, block + "ssm_beta.weight", c.ssm_v_heads, embd);
                layer.ssm_alpha = load_matrix(file, block + "ssm_alpha.weight", c.ssm_v_heads, embd);
            }
            layer.ssm_a = load(file, block + "ssm_a", c.ssm_v_heads);
            layer.ssm_dt_bias = load(file, block + "ssm_dt.bias", c.ssm_v_heads);
            layer.ssm_conv_weight = load(file, block + "ssm_conv1d.weight", std::size_t{c.ssm_conv} * qkv);
            layer.ssm_norm = load(file, block + "ssm_norm.weight", c.ssm_v_dim());
            layer.ssm_out = load_matrix(file, block + "ssm_out.weight", embd, c.ssm_inner);
        } else {
            layer.query = load_matrix(file, block + "attn_q.weight", 2 * query_dim,
                                      embd);  // each head's query, then its gate
            layer.key = load_matrix(file, block + "attn_k.weight", kv_dim, embd);
            layer.value = load_matrix(file, block + "attn_v.weight", kv_dim, embd);
            layer.query_norm = load(file, block + "attn_q_norm.weight", c.head_dim);
            layer.key_norm = load(file, block + "attn_k_norm.weight", c.head_dim);
            layer.attention_output = load_matrix(file, block + "attn_output.weight", embd, query_dim);
            layer.index_q = load_matrix(file, block + "indexer.q_proj.weight",
                                        std::size_t{c.indexer_heads} * c.indexer_dim, embd);
            layer.index_k = load_matrix(file, block + "indexer.k_proj.weight", c.indexer_dim, embd);
            layer.index_q_norm = load(file, block + "indexer.q_norm.weight", c.indexer_dim);
            layer.index_k_norm = load(file, block + "indexer.k_norm.weight", c.indexer_dim);
        }
        if (c.has_ngram() && i == c.ngram_layer) {
            const std::size_t residual = c.residual_dim();
            layer.ngram_key = load_matrix(file, block + "ple_key.weight", residual, embd);
            layer.ngram_value = load_matrix(file, block + "ple_value.weight", embd, embd);
            layer.ngram_norm_key = load(file, block + "ple_norm_key.weight", residual);
            layer.ngram_norm_query = load(file, block + "ple_norm_query.weight", residual);
            layer.ngram_norm_conv = load(file, block + "ple_norm_conv.weight", residual);
            layer.ngram_conv = load(file, block + "ple_conv1d.weight", std::size_t{c.ngram_conv} * residual);
        }
        layer.router = load_matrix(file, block + "ffn_gate_inp.weight", c.expert_count, embd);
        layer.gate_exps = load_experts(file, block + "ffn_gate_exps.weight", c.expert_count, c.expert_ff, embd);
        layer.up_exps = load_experts(file, block + "ffn_up_exps.weight", c.expert_count, c.expert_ff, embd);
        layer.down_exps = load_experts(file, block + "ffn_down_exps.weight", c.expert_count, embd, c.expert_ff);
        layer.gate = load_matrix(file, block + "ffn_gate_shexp.weight", c.shared_ff, embd);
        layer.up = load_matrix(file, block + "ffn_up_shexp.weight", c.shared_ff, embd);
        layer.down = load_matrix(file, block + "ffn_down_shexp.weight", embd, c.shared_ff);
        layer.shared_gate = load(file, block + "ffn_gate_inp_shexp.weight", embd);
    }
}

void Session::init_qwen4() {
    const ModelConfig& c = model_.config();
    const std::size_t embd = c.embedding_dim, residual = c.residual_dim();
    const std::size_t assignments = kMaxBatch * c.expert_used;
    hidden_.resize(kMaxBatch * residual);
    hc_xn_.resize(kMaxBatch * residual);
    hc_low_.resize(kMaxBatch * c.hc_rank);
    hc_gate_.resize(kMaxBatch * residual);
    hc_inject_.resize(kMaxBatch * c.hc_count);
    router_.resize(kMaxBatch * c.expert_count);
    moe_x_.resize(assignments * embd);
    moe_gate_.resize(assignments * c.expert_ff);
    moe_up_.resize(assignments * c.expert_ff);
    moe_out_.resize(assignments * embd);
    moe_token_.resize(assignments);
    moe_weight_.resize(assignments);
    shared_scale_.resize(kMaxBatch);
    history_.resize(max_context_);
    if (c.has_ngram()) {
        ngram_emb_.resize(kMaxBatch * embd);
        ngram_key_.resize(kMaxBatch * residual);
        ngram_value_.resize(kMaxBatch * embd);
        ngram_gated_.resize(kMaxBatch * residual);
        ngram_ring_.assign((c.ngram_conv - 1) * std::size_t{c.ngram_size} * residual, 0.0f);
    }
    index_raw_.resize(c.layer_count);
    index_pooled_.resize(c.layer_count);
    index_query_.resize(kMaxBatch * c.indexer_heads * c.indexer_dim);
    if (c.mtp) {
        head_x_.resize(kMaxBatch * 2 * embd);
        head_out_.resize(kMaxBatch * embd);
    }
}

std::span<const float> Session::eval_head(std::span<const Token> tokens, std::span<const float> hidden, bool logits) {
    const ModelConfig& c = model_.config();
    if (!c.mtp) {
        fail("eval_head needs a prediction head's model");
    }
    if (tokens.empty() || hidden.size() != tokens.size() * c.residual_dim()) {
        fail("eval_head takes one residual row per token");
    }
    for (const Token token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
            fail("token id out of range");
        }
    }
    if (tokens.size() > max_context_ - position_) {
        fail("context length exceeded");
    }
    for (std::size_t begin = 0; begin < tokens.size(); begin += kMaxBatch) {
        const std::size_t count = std::min(kMaxBatch, tokens.size() - begin);
        head_hidden_ = hidden.data() + begin * c.residual_dim();
        head_logits_ = logits && begin + count == tokens.size();
        eval_batch(tokens.subspan(begin, count), false);
    }
    head_hidden_ = nullptr;
    head_logits_ = true;
    return logits ? std::span<const float>(logits_.data(), c.vocab_size) : std::span<const float>();
}

// A prediction head's residual for the batch: per token and stream s,
// eh_proj [rms_norm(embedding) * enorm ; rms_norm(h_s) * hnorm_s], h being the
// row given with the token (llama.cpp's qwen4exp graph_mtp).
void Session::head_input(std::span<const Token> tokens) {
    const ModelConfig& c = model_.config();
    const std::size_t n = tokens.size(), embd = c.embedding_dim, streams = c.hc_count, residual = c.residual_dim();
    std::vector<float> e_norm(n * embd);
    pool_.run(n, [&](std::size_t t) {
        std::vector<float> e(embd);
        embedding_row(model_.token_embedding(), static_cast<std::size_t>(tokens[t]), e);
        rms_norm(e, model_.mtp_enorm(), c.rms_epsilon, {e_norm.data() + t * embd, embd});
    });
    for (std::size_t s = 0; s < streams; ++s) {
        pool_.run(n, [&](std::size_t t) {
            float* x = head_x_.data() + t * 2 * embd;
            std::copy_n(e_norm.data() + t * embd, embd, x);
            rms_norm({head_hidden_ + t * residual + s * embd, embd}, model_.mtp_hnorm().subspan(s * embd, embd),
                     c.rms_epsilon, {x + embd, embd});
        });
        multiply(model_.mtp_eh_proj(), head_x_.data(), n, head_out_.data());
        for (std::size_t t = 0; t < n; ++t) {
            std::copy_n(head_out_.data() + t * embd, embd, hidden_.data() + t * residual + s * embd);
        }
    }
}

// One hyper-connection mixer over the batch: hidden_ (residual_dim per token)
// to the block input in normed_ (embedding_dim), and the per-stream inject
// values in hc_inject_ if the mixer has them.
void Session::hc_mix(const Model::Layer::HcMixer& m, std::size_t n) {
    const ModelConfig& c = model_.config();
    const std::size_t embd = c.embedding_dim, streams = c.hc_count, residual = c.residual_dim(), rank = c.hc_rank;
    const float inv = 1.0f / static_cast<float>(streams);
    {
        const Timed timed(profile_.norm_rope);
        pool_.run(n, [&](std::size_t t) {
            for (std::size_t s = 0; s < streams; ++s) {
                rms_norm({hidden_.data() + t * residual + s * embd, embd}, m.norm.subspan(s * embd, embd),
                         c.rms_epsilon, {hc_xn_.data() + t * residual + s * embd, embd});
            }
        });
    }
    const bool inject = m.inject.rows != 0;
    if (inject) {
        const Target targets[2] = {{&m.down, hc_low_.data()}, {&m.inject, hc_inject_.data()}};
        multiply(targets, hc_xn_.data(), n);
    } else {
        multiply(m.down, hc_xn_.data(), n, hc_low_.data());
    }
    {
        const Timed timed(profile_.activation);
        pool_.run(n, [&](std::size_t t) {
            float* low = hc_low_.data() + t * rank;
            for (std::size_t i = 0; i < rank; ++i) {
                const float v = low[i] * inv;
                low[i] = v / (1.0f + std::exp(-v));
            }
            if (inject) {
                for (std::size_t s = 0; s < streams; ++s) {
                    hc_inject_[t * streams + s] *= inv;
                }
            }
        });
    }
    multiply(m.up, hc_low_.data(), n, hc_gate_.data());
    const Timed timed(profile_.activation);
    pool_.run(n, [&](std::size_t t) {
        float* out = normed_.data() + t * embd;
        const float* xn = hc_xn_.data() + t * residual;
        const float* gate = hc_gate_.data() + t * residual;
        for (std::size_t i = 0; i < embd; ++i) {
            out[i] = xn[i] * sigmoid(gate[i]);
        }
        for (std::size_t s = 1; s < streams; ++s) {
            for (std::size_t i = 0; i < embd; ++i) {
                out[i] += xn[s * embd + i] * sigmoid(gate[s * embd + i]);
            }
        }
        for (std::size_t i = 0; i < embd; ++i) {
            out[i] *= inv;
        }
    });
}

void Session::hc_combine(std::size_t n) {
    const ModelConfig& c = model_.config();
    const std::size_t embd = c.embedding_dim, streams = c.hc_count, residual = c.residual_dim();
    const Timed timed(profile_.norm_rope);
    pool_.run(n, [&](std::size_t t) {
        const float* o = projected_.data() + t * embd;
        for (std::size_t s = 0; s < streams; ++s) {
            const float w = 2.0f * sigmoid(hc_inject_[t * streams + s]);
            float* h = hidden_.data() + t * residual + s * embd;
            for (std::size_t i = 0; i < embd; ++i) {
                h[i] += o[i] * w;
            }
        }
    });
}

void Session::multiply_grouped(std::span<const GroupedTarget> targets) {
    const Timed timed(profile_.matmul);
    // The quantised (and, for batched kernels that want it, prepared)
    // activations of each target; targets sharing an input share them.
    struct Input {
        const void* activations = nullptr;
        kernels::KernelSet kernels{};
        std::size_t chunk = 0, first_task = 0;
    };
    std::vector<Input> inputs(targets.size());
    std::size_t buffers = 0;
    struct Quantise {
        std::size_t target, buffer;
    };
    std::vector<Quantise> quantise;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const Matrix& m = *targets[i].matrix;
        if (m.format == WeightFormat::F32) {
            continue;
        }
        inputs[i].kernels = kernels::kernels_for(m.format);
        bool shared = false;
        for (std::size_t j = 0; j < i && !shared; ++j) {
            const Matrix& o = *targets[j].matrix;
            if (targets[j].x == targets[i].x && targets[j].n == targets[i].n && o.format == m.format &&
                o.cols == m.cols) {
                inputs[i].activations = inputs[j].activations;
                shared = true;
            }
        }
        if (shared) {
            continue;
        }
        if (buffers == grouped_activations_.size()) {
            grouped_activations_.emplace_back();
        }
        std::vector<std::byte>& buffer = grouped_activations_[buffers];
        const std::size_t blocks = m.cols / block_elements(m.format);
        buffer.resize(targets[i].n * blocks * (takes_q8_k(m.format) ? sizeof(BlockQ8_K) : sizeof(BlockQ8_0)));
        inputs[i].activations = buffer.data();
        quantise.push_back({i, buffers++});
    }
    // All rows of all inputs in one dispatch.
    std::vector<std::size_t> row_start(quantise.size() + 1, 0);
    for (std::size_t q = 0; q < quantise.size(); ++q) {
        row_start[q + 1] = row_start[q] + targets[quantise[q].target].n;
    }
    pool_.run(row_start.back(), [&](std::size_t r) {
        const std::size_t q =
                static_cast<std::size_t>(std::upper_bound(row_start.begin(), row_start.end(), r) - row_start.begin()) -
                1;
        const GroupedTarget& t = targets[quantise[q].target];
        const Matrix& m = *t.matrix;
        const std::size_t row = r - row_start[q];
        const std::size_t blocks = m.cols / block_elements(m.format);
        std::byte* buffer = grouped_activations_[quantise[q].buffer].data();
        if (takes_q8_k(m.format)) {
            quantize_q8_k(t.x + row * m.cols, reinterpret_cast<BlockQ8_K*>(buffer) + row * blocks, m.cols,
                          activation_bits(m.format));
        } else {
            quantize_q8_0(t.x + row * m.cols, reinterpret_cast<BlockQ8_0*>(buffer) + row * blocks, m.cols);
        }
    });
    // Batched kernels that rearrange their activations first (not shared: rare here).
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const Matrix& m = *targets[i].matrix;
        if (m.format == WeightFormat::F32 || inputs[i].kernels.prepare == nullptr) {
            continue;
        }
        if (targets[i].n == 1 && !inputs[i].kernels.prepared_matvec) {
            continue;
        }
        if (buffers == grouped_activations_.size()) {
            grouped_activations_.emplace_back();
        }
        std::vector<std::byte>& buffer = grouped_activations_[buffers++];
        const std::size_t blocks = m.cols / block_elements(m.format);
        buffer.resize(inputs[i].kernels.prepared_bytes(targets[i].n, blocks));
        inputs[i].kernels.prepare(inputs[i].activations, targets[i].n, blocks, buffer.data());
        inputs[i].activations = buffer.data();
    }

    std::size_t total = 0;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const Matrix& m = *targets[i].matrix;
        const std::size_t group = m.format == WeightFormat::TQ2_0x16 ? 16 : 4;
        inputs[i].chunk = (targets[i].n == 1 ? std::clamp<std::size_t>(m.rows / (pool_.size() * 8), 16, 256)
                                             : std::clamp<std::size_t>(m.rows / (pool_.size() * 4), group, 64)) /
                          group * group;
        inputs[i].first_task = total;
        total += (m.rows + inputs[i].chunk - 1) / inputs[i].chunk;
    }
    pool_.run(total, [&](std::size_t task) {
        std::size_t i = targets.size() - 1;
        while (inputs[i].first_task > task) {
            --i;
        }
        const GroupedTarget& t = targets[i];
        const Matrix& m = *t.matrix;
        const std::size_t begin = (task - inputs[i].first_task) * inputs[i].chunk;
        const std::size_t end = std::min(m.rows, begin + inputs[i].chunk);
        if (m.format == WeightFormat::F32) {
            for (std::size_t r = begin; r < end; ++r) {
                for (std::size_t k = 0; k < t.n; ++k) {
                    t.out[k * m.rows + r] = kernels::dot_f32(m.f32.data() + r * m.cols, t.x + k * m.cols, m.cols);
                }
            }
        } else if (t.n == 1) {
            inputs[i].kernels.matvec(m.row(begin), end - begin, m.cols, inputs[i].activations, t.out + begin);
        } else {
            inputs[i].kernels.matmul(m.row(begin), end - begin, m.cols, inputs[i].activations, t.n, t.out + begin,
                                     m.rows);
        }
    });
}

// The MoE block for the batch: normed_ (the mixer's output) to projected_.
void Session::forward_moe(std::size_t l, std::size_t n) {
    const ModelConfig& c = model_.config();
    const Model::Layer& layer = model_.layers()[l];
    const std::size_t embd = c.embedding_dim, experts = c.expert_count, used = c.expert_used, ff = c.expert_ff;

    // Routing: softmax over the experts, the top `used`, renormalised.
    multiply(layer.router, normed_.data(), n, router_.data());
    std::vector<std::uint32_t> choice(n * used);
    std::vector<float> weight(n * used);
    {
        const Timed timed(profile_.activation);
        pool_.run(n, [&](std::size_t t) {
            const std::span<float> probs(router_.data() + t * experts, experts);
            kernels::softmax_f32(probs);
            std::vector<std::uint32_t> index(experts);
            std::iota(index.begin(), index.end(), 0u);
            std::partial_sort(index.begin(), index.begin() + static_cast<std::ptrdiff_t>(used), index.end(),
                              [&](std::uint32_t a, std::uint32_t b) {
                                  return probs[a] > probs[b] || (probs[a] == probs[b] && a < b);
                              });
            float sum = 0.0f;
            for (std::size_t k = 0; k < used; ++k) {
                sum += probs[index[k]];
            }
            sum = std::max(sum, 6.103515625e-5f);  // llama.cpp's clamp (the smallest normal half)
            for (std::size_t k = 0; k < used; ++k) {
                choice[t * used + k] = index[k];
                weight[t * used + k] = probs[index[k]] / sum;
            }
        });
    }

    // Assignments grouped by expert, their input rows gathered.
    std::vector<std::uint32_t> count(experts + 1, 0);
    for (const std::uint32_t e : choice) {
        ++count[e + 1];
    }
    std::partial_sum(count.begin(), count.end(), count.begin());  // count[e]: the first assignment of expert e
    std::vector<std::uint32_t> slot(n * used), fill(count.begin(), count.end() - 1);
    for (std::size_t a = 0; a < n * used; ++a) {
        const std::uint32_t pos = fill[choice[a]]++;
        slot[a] = pos;
        moe_token_[pos] = static_cast<std::uint32_t>(a / used);
        moe_weight_[pos] = weight[a];
    }
    pool_.run(n * used, [&](std::size_t pos) {
        std::copy_n(normed_.data() + moe_token_[pos] * embd, embd, moe_x_.data() + pos * embd);
    });

    std::vector<GroupedTarget> targets;
    targets.reserve(2 * n * used);
    for (std::size_t e = 0; e < experts; ++e) {
        const std::size_t first = count[e], rows = count[e + 1] - count[e];
        if (rows == 0) {
            continue;
        }
        targets.push_back({&layer.gate_exps[e], moe_x_.data() + first * embd, rows, moe_gate_.data() + first * ff});
        targets.push_back({&layer.up_exps[e], moe_x_.data() + first * embd, rows, moe_up_.data() + first * ff});
    }
    multiply_grouped(targets);
    {
        const Timed timed(profile_.activation);
        pool_.run(n * used, [&](std::size_t pos) {
            kernels::silu_mul_f32(moe_gate_.data() + pos * ff, moe_up_.data() + pos * ff, ff);
        });
    }
    targets.clear();
    for (std::size_t e = 0; e < experts; ++e) {
        const std::size_t first = count[e], rows = count[e + 1] - count[e];
        if (rows == 0) {
            continue;
        }
        targets.push_back({&layer.down_exps[e], moe_gate_.data() + first * ff, rows, moe_out_.data() + first * embd});
    }
    multiply_grouped(targets);

    // The shared expert, scaled by its gate.
    {
        const Target gate_up[2] = {{&layer.gate, gate_.data()}, {&layer.up, up_.data()}};
        multiply(gate_up, normed_.data(), n);
    }
    {
        const Timed timed(profile_.activation);
        pool_.run(n, [&](std::size_t t) {
            kernels::silu_mul_f32(gate_.data() + t * c.shared_ff, up_.data() + t * c.shared_ff, c.shared_ff);
            shared_scale_[t] = sigmoid(kernels::dot_f32(layer.shared_gate.data(), normed_.data() + t * embd, embd));
        });
    }
    multiply(layer.down, gate_.data(), n, projected_.data());

    const Timed timed(profile_.activation);
    pool_.run(n, [&](std::size_t t) {
        float* out = projected_.data() + t * embd;
        const float scale = shared_scale_[t];
        std::vector<float> routed(embd, 0.0f);
        for (std::size_t k = 0; k < used; ++k) {
            const std::uint32_t pos = slot[t * used + k];
            kernels::axpy_f32(moe_weight_[pos], moe_out_.data() + pos * embd, routed.data(), embd);
        }
        for (std::size_t i = 0; i < embd; ++i) {
            out[i] = routed[i] + out[i] * scale;
        }
    });
}

// The n-gram hash embedding, added to the residual before layer l's mixer.
// Per token, each n-gram of the token and the ones before it (n = 2 ..
// ngram_size, cut at an EOS or the sequence start, which read as EOS) hashes to
// one row per head of its order; the rows, concatenated, are e. Then
// key = W_k e (residual_dim), value = W_v e (embedding_dim); per stream s
// g_s = sigmoid(signed_sqrt(norm(key_s) . norm(h_s) / sqrt(embd))) and the
// stream receives value g_s plus a SiLU of a causal conv (ngram_conv taps,
// spaced ngram_size tokens apart) over the normalised gated values.
void Session::forward_ngram(std::size_t l, std::size_t n) {
    const ModelConfig& c = model_.config();
    const Model::Layer& layer = model_.layers()[l];
    const std::size_t embd = c.embedding_dim, streams = c.hc_count, residual = c.residual_dim();
    const std::size_t dim = c.ngram_dim, size = c.ngram_size, per_gram = c.ngram_heads / (size - 1);
    const std::uint64_t eos = static_cast<std::uint64_t>(c.ngram_eos);
    {
        const Timed timed(profile_.norm_rope);
        // A task per (token, row): the rows are scattered over a table larger than the page
        // cache, so most reads wait on the disk, and generation's one token has 16 of them.
        pool_.run(n * c.ngram_heads, [&](std::size_t task) {
            const std::size_t t = task / c.ngram_heads, h = task % c.ngram_heads;
            const std::size_t g = h / per_gram + 2;  // the n-gram's order
            const std::size_t pos = position_ + t;
            std::uint64_t context[8];
            context[0] = static_cast<std::uint64_t>(history_[pos]);
            bool cut = false;
            for (std::size_t s = 1; s < g; ++s) {
                const bool missing = cut || pos < s || history_[pos - s] < 0;
                cut = missing || static_cast<std::uint64_t>(history_[pos - s]) == eos;
                context[s] = cut ? eos : static_cast<std::uint64_t>(history_[pos - s]);
            }
            std::uint64_t mixed = context[0] * c.ngram_multipliers[0];
            for (std::size_t j = 1; j < g; ++j) {
                mixed ^= context[j] * c.ngram_multipliers[j];
            }
            const std::size_t row = static_cast<std::size_t>(mixed % c.ngram_vocab[h] + c.ngram_offsets[h]);
            dequantize_iq4_nl(reinterpret_cast<const BlockQ4_0*>(model_.ngram_row(row)),
                              ngram_emb_.data() + t * embd + h * dim, dim);
        });
    }
    {
        const Target targets[2] = {{&layer.ngram_key, ngram_key_.data()}, {&layer.ngram_value, ngram_value_.data()}};
        multiply(targets, ngram_emb_.data(), n);
    }
    // The gated values (ngram_gated_) and their normalised copy (hc_xn_, free until the mixer).
    {
        const Timed timed(profile_.activation);
        const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(embd));
        pool_.run(n, [&](std::size_t t) {
            std::vector<float> key(embd), query(embd);
            for (std::size_t s = 0; s < streams; ++s) {
                rms_norm({ngram_key_.data() + t * residual + s * embd, embd},
                         layer.ngram_norm_key.subspan(s * embd, embd), c.rms_epsilon, key);
                rms_norm({hidden_.data() + t * residual + s * embd, embd},
                         layer.ngram_norm_query.subspan(s * embd, embd), c.rms_epsilon, query);
                float dot = 0.0f;
                for (std::size_t i = 0; i < embd; ++i) {
                    dot += key[i] * query[i];
                }
                dot *= inv_sqrt;
                const float magnitude = std::sqrt(std::max(std::fabs(dot), 1e-6f));
                const float sign = dot > 0.0f ? 1.0f : dot < 0.0f ? -1.0f : 0.0f;
                const float gate = sigmoid(sign * magnitude);
                float* gated = ngram_gated_.data() + t * residual + s * embd;
                const float* value = ngram_value_.data() + t * embd;
                for (std::size_t i = 0; i < embd; ++i) {
                    gated[i] = value[i] * gate;
                }
                rms_norm({gated, embd}, layer.ngram_norm_conv.subspan(s * embd, embd), c.rms_epsilon,
                         {hc_xn_.data() + t * residual + s * embd, embd});
            }
        });
    }
    // The conv's input at offset o from position_: the batch's row, or for o < 0
    // the ring's (the last `history` inputs before the batch, oldest first;
    // zeros before the sequence start).
    const std::size_t taps = c.ngram_conv, spacing = size, history = (taps - 1) * spacing;
    auto input_row = [&](std::ptrdiff_t o) -> const float* {
        if (o >= 0) {
            return hc_xn_.data() + static_cast<std::size_t>(o) * residual;
        }
        return ngram_ring_.data() + static_cast<std::size_t>(o + static_cast<std::ptrdiff_t>(history)) * residual;
    };
    {
        const Timed timed(profile_.activation);
        pool_.run(n, [&](std::size_t t) {
            float* h = hidden_.data() + t * residual;
            const float* gated = ngram_gated_.data() + t * residual;
            std::vector<float> conv(residual, 0.0f);
            for (std::size_t k = 0; k < taps; ++k) {
                const float* in = input_row(static_cast<std::ptrdiff_t>(t) -
                                            static_cast<std::ptrdiff_t>((taps - 1 - k) * spacing));
                for (std::size_t ch = 0; ch < residual; ++ch) {
                    conv[ch] += layer.ngram_conv[ch * taps + k] * in[ch];
                }
            }
            for (std::size_t ch = 0; ch < residual; ++ch) {
                h[ch] += gated[ch] + conv[ch] / (1.0f + std::exp(-conv[ch]));
            }
        });
    }
    // The ring as it is before each of the batch's last tokens (the snapshots a
    // rollback steps back to, as forward_recurrent takes them), then after the
    // batch: the `history` inputs before offset `end`.
    auto ring_ending = [&](std::ptrdiff_t end, std::vector<float>& out) {
        std::vector<float> rows(history * residual);
        for (std::size_t i = 0; i < history; ++i) {
            std::copy_n(input_row(end - static_cast<std::ptrdiff_t>(history) + static_cast<std::ptrdiff_t>(i)),
                        residual, rows.data() + i * residual);
        }
        out.swap(rows);
    };
    const std::size_t first_snapshot = n - std::min(n, kSnapshotSteps);
    snapshot_.ngram_ring.resize(kSnapshotSteps);
    for (std::size_t t = first_snapshot; t < n; ++t) {
        ring_ending(static_cast<std::ptrdiff_t>(t), snapshot_.ngram_ring[t - first_snapshot]);
    }
    ring_ending(static_cast<std::ptrdiff_t>(n), ngram_ring_);
}

// The QSA indexer for the batch on attention layer l (reading normed_): the
// raw indexer keys go into the layer's cache; each block the batch completes
// gets its pooled key (mean of its raw keys, normalised, rotated to its first
// position); and where a token sees more complete blocks than the budget, its
// best blocks by sum over heads of ReLU(q_h . k_block) are marked in qsa_keep_.
void Session::qsa_select(std::size_t l, std::size_t n) {
    const ModelConfig& c = model_.config();
    const Model::Layer& layer = model_.layers()[l];
    const std::size_t dim = c.indexer_dim, heads = c.indexer_heads, block = c.qsa_block,
                      budget = c.qsa_budget / c.qsa_block;
    const std::size_t rope_dim = c.rope_dim_of();
    std::vector<float>& raw = index_raw_[l];
    std::vector<float>& pooled = index_pooled_[l];
    if (raw.empty()) {
        raw.resize(max_context_ * dim);
        pooled.resize((max_context_ / block + 1) * dim);
    }
    {
        const Target targets[2] = {{&layer.index_k, raw.data() + position_ * dim},
                                   {&layer.index_q, index_query_.data()}};
        multiply(targets, normed_.data(), n);
    }
    const Timed timed(profile_.attention);
    const std::size_t first_block =
            position_ / block;  // blocks before it were completed (and pooled) by earlier batches
    const std::size_t end_block = (position_ + n) / block;  // complete after this batch
    pool_.run(end_block > first_block ? end_block - first_block : 0, [&](std::size_t i) {
        const std::size_t b = first_block + i;
        float* k = pooled.data() + b * dim;
        std::fill_n(k, dim, 0.0f);
        for (std::size_t m = 0; m < block; ++m) {
            const float* r = raw.data() + (b * block + m) * dim;
            for (std::size_t j = 0; j < dim; ++j) {
                k[j] += r[j];
            }
        }
        for (std::size_t j = 0; j < dim; ++j) {
            k[j] *= 1.0f / static_cast<float>(block);
        }
        rms_norm({k, dim}, layer.index_k_norm, c.rms_epsilon, {k, dim});
        float rope[512];
        rope_at(b * block, rope_dim, c.rope_base, rope);
        apply_rope({k, dim}, {rope, rope_dim}, true);
    });
    qsa_sparse_ = end_block > budget;
    if (!qsa_sparse_) {
        return;
    }
    // Queries: per head normalised and rotated to the token's position.
    qsa_keep_.assign(n * end_block, 0);
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    pool_.run(n, [&](std::size_t t) {
        const std::size_t visible_blocks = (position_ + t + 1) / block;
        std::uint8_t* keep = qsa_keep_.data() + t * end_block;
        if (visible_blocks <= budget) {
            std::fill_n(keep, visible_blocks, 1);
            return;
        }
        float* q = index_query_.data() + t * heads * dim;
        const std::span<const float> rope(rope_.data() + t * rope_dim, rope_dim);
        for (std::size_t h = 0; h < heads; ++h) {
            rms_norm({q + h * dim, dim}, layer.index_q_norm, c.rms_epsilon, {q + h * dim, dim});
            apply_rope({q + h * dim, dim}, rope, true);
        }
        std::vector<float> score(visible_blocks);
        for (std::size_t b = 0; b < visible_blocks; ++b) {
            float s = 0.0f;
            for (std::size_t h = 0; h < heads; ++h) {
                s += std::max(kernels::dot_f32(q + h * dim, pooled.data() + b * dim, dim), 0.0f);
            }
            score[b] = s * scale;
        }
        std::vector<std::uint32_t> order(visible_blocks);
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(budget), order.end(),
                         [&](std::uint32_t a, std::uint32_t b) {
                             return score[a] > score[b] || (score[a] == score[b] && a < b);
                         });
        for (std::size_t i = 0; i < budget; ++i) {
            keep[order[i]] = 1;
        }
    });
}

void Session::eval_batch_qwen4(std::span<const Token> tokens, bool all_logits) {
    const ModelConfig& c = model_.config();
    const std::size_t n = tokens.size();
    const std::size_t embd = c.embedding_dim, residual = c.residual_dim(), streams = c.hc_count;
    for (std::size_t t = 0; t < n; ++t) {
        history_[position_ + t] = tokens[t];
    }

    // RoPE angles for the batch (the rotated part of a head), as eval_batch builds them.
    const std::size_t rope_dim = c.rope_dim_of();
    for (std::size_t t = 0; t < n; ++t) {
        rope_at(position_ + t, rope_dim, c.rope_base, rope_.data() + t * rope_dim);
    }
    scores_.resize(n * c.head_count * (position_ + n));

    if (c.mtp) {
        if (head_hidden_ == nullptr) {
            fail("a prediction head evaluates through eval_head");
        }
        head_input(tokens);
    } else {
        // The residual starts as copies of the embedding in every stream.
        pool_.run(n, [&](std::size_t t) {
            float* h = hidden_.data() + t * residual;
            embedding_row(model_.token_embedding(), static_cast<std::size_t>(tokens[t]), {h, embd});
            for (std::size_t s = 1; s < streams; ++s) {
                std::copy_n(h, embd, h + s * embd);
            }
        });
    }

    for (std::size_t l = 0; l < c.layer_count; ++l) {
        const Model::Layer& layer = model_.layers()[l];
        if (c.has_ngram() && l == c.ngram_layer) {
            forward_ngram(l, n);
        }
        hc_mix(layer.hc_attn, n);
        if (c.layer_is_recurrent(l)) {
            forward_recurrent(l, n);
        } else {
            forward_attention(l, n);
        }
        hc_combine(n);
        hc_mix(layer.hc_ffn, n);
        forward_moe(l, n);
        hc_combine(n);
        if (std::getenv("BRISK_CPU_DEBUG") != nullptr) {  // the last token's residual (stream 0) after each layer
            const float* h = hidden_.data() + (n - 1) * residual;
            double sum = 0.0;
            for (std::size_t i = 0; i < residual; ++i) {
                sum += std::fabs(h[i]);
            }
            std::fprintf(stderr, "layer %zu pos %zu: mean|h| %.6f  h[0..3] %.5f %.5f %.5f %.5f\n", l, position_ + n - 1,
                         sum / residual, h[0], h[1], h[2], h[3]);
        }
    }

    if (hidden_sink_) {
        hidden_sink_(tokens, position_, {hidden_.data(), n * residual});
    }
    if (c.mtp && !head_logits_) {
        position_ += n;
        return;
    }
    // The final mixer is the output norm.
    hc_mix(model_.output_hc(), n);
    if (all_logits) {
        logits_.resize(n * c.vocab_size);
        multiply(model_.output_projection(), normed_.data(), n, logits_.data());
    } else {
        multiply(model_.output_projection(), normed_.data() + (n - 1) * embd, 1, logits_.data());
    }
    position_ += n;
}

}  // namespace brisk
