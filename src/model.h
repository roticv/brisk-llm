#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <span>
#include <string_view>
#include <vector>

#include "engine.h"
#include "gguf.h"
#include "quant.h"
#include "thread_pool.h"
#include "tokenizer.h"

namespace brisk {

// The model families the engine can run. They share the Llama-style layer
// structure and differ in a few extra norms and the feed-forward activation.
enum class Architecture {
    Qwen3,    // RMS norms on Q and K per head, SiLU-gated feed-forward
    Qwen2,    // Qwen2/2.5 and the DeepSeek-R1 distils of them: Q/K/V biases, no Q/K norms
    Llama,    // Llama 3.x, Mistral, SmolLM2 and other Llama-shaped models: adjacent-pair RoPE
    Gemma3,   // Q/K norms, norms after attention and the feed-forward, GELU gating, sliding-window layers
    Gemma4,   // Gemma 3 plus per-layer embeddings, K/V sharing, wider global heads, no attention scaling
    BitNet,   // ternary weights, extra norms before the output projections, squared-ReLU feed-forward
    Phi3,     // Phi-3/4-mini: fused QKV and gate/up tensors, partial rotary with LongRoPE factors
    LFM2,     // Liquid LFM2: short-convolution layers (gated 3-tap causal conv) between attention layers
    SmolLM3,  // Llama-shaped, with every fourth layer attending without RoPE (NoPE)
    Qwen35,   // Qwen3.5: Gated DeltaNet (linear attention) layers with every fourth layer gated full attention
    Qwen4,    // Qwen4 MoE (qwen4exp): Qwen3.5's layers with mixture-of-experts feed-forwards, hyper-connections
              // in place of the norms, sparse attention (QSA) and an n-gram hash embedding
};

// Query heads per key/value head, at most (the attention tiles size their query arrays by it).
inline constexpr std::size_t kMaxHeadsPerKv = 16;

struct ModelConfig {
    Architecture architecture = Architecture::Qwen3;
    std::uint32_t vocab_size = 0;
    std::uint32_t embedding_dim = 0;
    std::uint32_t layer_count = 0;
    std::uint32_t head_count = 0;     // query heads
    std::uint32_t kv_head_count = 0;  // key/value heads, shared between query heads
    std::uint32_t head_dim = 0;
    std::uint32_t feed_forward_dim = 0;
    std::uint32_t context_length = 0;  // longest sequence the model was trained on
    float rope_base = 0.0f;
    float rms_epsilon = 0.0f;
    // RoPE pairs element i with i + head_dim/2 ("NeoX": Qwen, BitNet) or with
    // i + 1 for even i ("normal": Llama).
    bool rope_neox = true;
    // Per-frequency divisors of the RoPE angles (Llama 3's long-context
    // scaling, from rope_freqs.weight); empty when the angles are unscaled.
    std::vector<float> rope_factors;
    // LongRoPE (Phi): the factors for contexts up to rope_original_context
    // and beyond it; a session picks by its context length. rope_dim is how
    // many of a head's dimensions rotate (the rest pass through), and the
    // rotated values are multiplied by rope_attn_factor.
    std::vector<float> rope_factors_short, rope_factors_long;
    std::uint32_t rope_original_context = 0;
    std::uint32_t rope_dim = 0;  // 0: head_dim
    float rope_attn_factor = 1.0f;
    std::uint32_t rope_dim_of() const { return rope_dim != 0 ? rope_dim : head_dim; }
    // Gemma 3: every layer whose index is not 5 mod 6 attends only to the
    // last `sliding_window` positions and uses `rope_base_local`; the global
    // layers use rope_base scaled by `rope_scale`. 0 when no layer slides.
    std::uint32_t sliding_window = 0;
    float rope_base_local = 10000.0f;
    float rope_scale = 1.0f;
    float embedding_scale = 1.0f;  // Gemma: embeddings are multiplied by sqrt(embedding_dim)
    float final_softcap = 0.0f;    // logits = c * tanh(logits / c) when non-zero
    bool gelu = false;             // GELU (tanh approximation) gating instead of SiLU

    // Gemma 4: which layers slide comes from the file; the local layers' head
    // size may differ from the global ones' (head_dim); the last layers share
    // the K/V cache of the last layer of their kind before kv_from_start;
    // the feed-forward width varies per layer; per-layer embeddings of
    // ple_dim modulate the residual after each layer.
    std::vector<std::uint8_t> sliding_pattern;  // 1 = sliding, per layer (empty: every layer but each sixth)
    std::vector<std::uint32_t>
            kv_head_counts;              // per-layer key/value heads (Gemma 4 12B); empty: kv_head_count everywhere
    std::uint32_t head_dim_local = 0;    // 0: same as head_dim
    std::uint32_t kv_from_start = 0;     // 0: every layer has its own K/V
    std::vector<std::uint32_t> ff_dims;  // empty: feed_forward_dim for all
    std::uint32_t ple_dim = 0;
    float attention_scale = 0.0f;  // 0: 1 / sqrt(head size)
    bool value_norm = false;       // Gemma 4: V is RMS-normalised (no weight) before the cache

    bool layer_slides(std::size_t layer) const {
        if (!sliding_pattern.empty()) {
            return sliding_pattern[layer] != 0;
        }
        return sliding_window != 0 && layer % 6 != 5;
    }
    std::uint32_t kv_head_count_of(std::size_t layer) const {
        return kv_head_counts.empty() ? kv_head_count : kv_head_counts[layer];
    }
    // LFM2: a layer with no key/value heads is a short-convolution layer.
    bool layer_is_conv(std::size_t layer) const { return kv_head_count_of(layer) == 0; }
    std::uint32_t conv_taps = 0;  // LFM2's shortconv.l_cache: the conv kernel's width in tokens
    // SmolLM3: every fourth layer (the 4th, 8th, ...) has no positional rotation.
    std::uint32_t no_rope_step = 0;
    // Qwen3.5: a layer with no key/value heads is a Gated DeltaNet layer: a
    // fused q|k|v projection of ssm_k_heads * ssm_state * 2 + ssm_inner channels
    // through a causal conv of ssm_conv taps, then a delta-rule recurrence over
    // a per-head ssm_state x ssm_state matrix state (ssm_v_heads heads of
    // ssm_inner / ssm_v_heads values), gated by a SiLU of a second projection.
    // Its attention layers carry a sigmoid gate in the query projection.
    bool layer_is_recurrent(std::size_t layer) const { return has_recurrent() && kv_head_count_of(layer) == 0; }
    // A prediction head (mtp) is a single attention layer.
    bool has_recurrent() const {
        return (architecture == Architecture::Qwen35 || architecture == Architecture::Qwen4) && !mtp;
    }
    bool attention_gate = false;
    std::uint32_t ssm_state = 0, ssm_k_heads = 0, ssm_v_heads = 0, ssm_inner = 0, ssm_conv = 0;
    std::size_t ssm_qkv_dim() const { return 2 * std::size_t{ssm_k_heads} * ssm_state + ssm_inner; }
    std::size_t ssm_v_dim() const { return ssm_v_heads == 0 ? 0 : ssm_inner / ssm_v_heads; }
    // The DeltaNet output gate: SiLU (Qwen3.5) or sigmoid (Qwen4). Value head h
    // reads key head h % ssm_k_heads when there are fewer key heads (Qwen4: 16 for 32).
    bool ssm_sigmoid_gate = false;

    // Qwen4. Hyper-connections: the residual is hc_count streams of
    // embedding_dim; before each block a mixer normalises every stream, gates it
    // through a rank-hc_rank projection and averages the streams into the
    // block's input, and the block's output is added back to each stream with a
    // weight of its own. A final mixer stands in for the output norm.
    std::uint32_t hc_count = 0, hc_rank = 0;
    std::size_t residual_dim() const { return std::size_t{embedding_dim} * (hc_count == 0 ? 1 : hc_count); }
    // Every layer's feed-forward is a mixture of experts: softmax over
    // expert_count, the top expert_used renormalised, plus a shared expert with
    // a sigmoid gate of its own. Widths: expert_ff per expert, shared_ff shared.
    std::uint32_t expert_count = 0, expert_used = 0, expert_ff = 0, shared_ff = 0;
    // Qwen Sparse Attention on the full-attention layers: an indexer
    // (indexer_heads x indexer_dim) scores blocks of qsa_block positions, and
    // each query attends to its best qsa_budget / qsa_block complete blocks plus
    // the incomplete one. While the context holds no more complete blocks than
    // that, every position is kept and the attention is dense.
    std::uint32_t indexer_heads = 0, indexer_dim = 0, qsa_budget = 0, qsa_block = 0;
    // The n-gram hash embedding, before layer ngram_layer's mixer: per token the
    // 2- to ngram_size-grams of the token ids hash (ngram_multipliers, XOR, then
    // modulo each head's prime ngram_vocab) to ngram_heads rows of ngram_dim in
    // one table; an EOS (ngram_eos) or the sequence start cuts the window.
    std::uint32_t ngram_layer = 0, ngram_size = 0, ngram_heads = 0, ngram_dim = 0, ngram_conv = 0;
    std::int32_t ngram_eos = -1;
    std::vector<std::uint64_t> ngram_multipliers, ngram_offsets, ngram_vocab;
    bool has_ngram() const { return ngram_heads != 0; }
    // Qwen4's multi-token prediction head (a file of its own, mtp-*.gguf): one
    // layer, block mtp_block in the file, whose input is the token's embedding
    // and the trunk's residual from the position before (eh_proj), and whose
    // output mixer is the head's own. Its hidden rows feed its next step.
    bool mtp = false;
    std::uint32_t mtp_block = 0;
    bool layer_has_rope(std::size_t layer) const { return no_rope_step == 0 || (layer + 1) % no_rope_step != 0; }
    std::uint32_t head_dim_of(std::size_t layer) const {
        return head_dim_local != 0 && layer_slides(layer) ? head_dim_local : head_dim;
    }
    std::size_t kv_layer_of(std::size_t layer) const {
        if (kv_from_start == 0 || layer < kv_from_start) {
            return layer;
        }
        return kv_from_start - (layer_slides(layer) ? 2 : 1);
    }
    std::uint32_t ff_dim_of(std::size_t layer) const { return ff_dims.empty() ? feed_forward_dim : ff_dims[layer]; }
};

// A weight matrix stored row by row: `rows` outputs, each over `cols` inputs.
// Quantised formats point at the file's bytes; F32 may too.
struct Matrix {
    WeightFormat format = WeightFormat::F32;
    std::span<const float> f32;        // when format is F32
    std::span<const std::byte> bytes;  // the blocks, otherwise
    std::size_t rows = 0;
    std::size_t cols = 0;

    std::size_t row_bytes() const { return cols / block_elements(format) * block_bytes(format); }
    std::span<const float> f32_row(std::size_t r) const { return f32.subspan(r * cols, cols); }
    // Start of row r's data; for Q4_0x4, r must be a multiple of 4 (rows are grouped).
    const std::byte* row(std::size_t r) const { return bytes.data() + r * row_bytes(); }
};

// Weights of a Qwen3 model. Float32 and Q4_0 tensors are used directly from
// the file; 16-bit float tensors are widened into memory owned by the model.

class Model {
public:
    struct Layer {
        std::span<const float> attention_norm;
        // LFM2 short-convolution layers: in_proj gives [b | c | x] (3 x embd), the
        // conv kernel is `conv_taps` weights per channel (oldest first), out_proj follows.
        Matrix conv_in, conv_out;
        std::span<const float> conv_weight;
        // Qwen3.5 Gated DeltaNet layers (see ModelConfig::layer_is_recurrent).
        Matrix ssm_qkv, ssm_gate, ssm_alpha, ssm_beta, ssm_out;
        std::span<const float> ssm_a, ssm_dt_bias, ssm_conv_weight, ssm_norm;
        Matrix query;
        Matrix key;
        Matrix value;
        std::span<const float> query_norm;  // Qwen3: per-head norm of Q (empty otherwise)
        std::span<const float> key_norm;    // Qwen3: per-head norm of K
        std::span<const float> query_bias;  // Qwen2: biases added to the projections (empty otherwise)
        std::span<const float> key_bias;
        std::span<const float> value_bias;
        std::span<const float> attention_sub_norm;  // BitNet: norm of the attention result before the output projection
        std::span<const float> attention_post_norm;  // Gemma: norm of the projected attention before the residual add
        std::span<const float> feed_forward_post_norm;  // Gemma: the same after the down projection
        Matrix attention_output;
        std::span<const float> feed_forward_norm;
        Matrix gate;
        Matrix up;
        std::span<const float> feed_forward_sub_norm;  // BitNet: norm of gate*up before the down projection
        Matrix down;
        // Gemma 4: per-layer embedding gate (ple_dim x embd), projection (embd x
        // ple_dim) and the norm of its result; the layer output's scalar.
        Matrix ple_gate;
        Matrix ple_proj;
        std::span<const float> ple_post_norm;
        float out_scale = 1.0f;

        // Qwen4 (see ModelConfig). The mixers before the token mixer and the MoE.
        struct HcMixer {
            std::span<const float> norm;  // per stream, hc_count x embedding_dim
            Matrix down, inject, up;  // down: hc_rank x residual, inject: hc_count x residual, up: residual x hc_rank
        };
        HcMixer hc_attn, hc_ffn;
        Matrix index_q, index_k;  // the QSA indexer's projections
        std::span<const float> index_q_norm, index_k_norm;
        Matrix router;                                      // expert_count x embedding_dim
        std::vector<Matrix> gate_exps, up_exps, down_exps;  // per expert; `gate`, `up` and `down` are the shared expert
        std::span<const float> shared_gate;                 // the shared expert's gate vector (embedding_dim)
        Matrix ngram_key, ngram_value;                      // the n-gram embedding's projections (ngram layer only)
        std::span<const float> ngram_norm_key, ngram_norm_query, ngram_norm_conv, ngram_conv;
    };

    // The buffer `file` was parsed from must outlive the model. Throws
    // std::runtime_error if the architecture or a tensor type is unsupported.
    // With `repack`, quantised matrices are rearranged at load for the CPU
    // kernels where that helps; the Metal backend wants them as in the file.
    explicit Model(const GgufFile& file, bool repack = true);

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const ModelConfig& config() const { return config_; }
    const Matrix& token_embedding() const { return token_embedding_; }
    const Matrix& output_projection() const { return output_projection_; }
    // Gemma 4's per-layer embeddings: the table (vocab x ple_dim * layers), the
    // projection of the input embedding (ple_dim * layers x embd) and its norm (ple_dim).
    const Matrix& ple_token_embedding() const { return ple_token_embedding_; }
    const Matrix& ple_model_proj() const { return ple_model_proj_; }
    std::span<const float> ple_proj_norm() const { return ple_proj_norm_; }
    std::span<const float> output_norm() const { return output_norm_; }
    // Qwen4: the final hyper-connection mixer, and the n-gram table's rows
    // (IQ4_NL, ngram_dim values each), read in place.
    const Layer::HcMixer& output_hc() const { return output_hc_; }
    // A multi-token prediction head (config().mtp): [norm(embedding) ; norm(stream)] -> stream.
    const Matrix& mtp_eh_proj() const { return mtp_eh_proj_; }
    std::span<const float> mtp_enorm() const { return mtp_enorm_; }
    std::span<const float> mtp_hnorm() const { return mtp_hnorm_; }
    const std::byte* ngram_row(std::size_t row) const { return ngram_table_.data() + row * ngram_row_bytes_; }
    std::size_t ngram_rows() const { return ngram_table_.size() / (ngram_row_bytes_ == 0 ? 1 : ngram_row_bytes_); }
    const std::vector<Layer>& layers() const { return layers_; }

    // The configuration alone, before any weight is loaded (for the memory
    // estimate). Parsed and validated in Rust (rust/src/model_config.rs): a
    // file whose metadata breaks an assumption of the engine fails here.
    static ModelConfig parse_config(const GgufFile& file);

private:
    std::span<const float> load(const GgufFile& file, std::string_view name, std::size_t expected_elements);

    Matrix load_matrix(const GgufFile& file, std::string_view name, std::size_t rows, std::size_t cols);
    // Rows [row0, row0 + rows) of a tensor of total_rows rows (a fused QKV or gate/up tensor).
    Matrix load_matrix_rows(const GgufFile& file, std::string_view name, std::size_t row0, std::size_t rows,
                            std::size_t total_rows, std::size_t cols);

    void load_qwen4(const GgufFile& file);
    Layer::HcMixer load_mixer(const GgufFile& file, const std::string& prefix, bool inject);
    // Expert `count` slices of a [count][rows][cols] tensor, used in place.
    std::vector<Matrix> load_experts(const GgufFile& file, std::string_view name, std::size_t count, std::size_t rows,
                                     std::size_t cols);

    ModelConfig config_;
    Layer::HcMixer output_hc_;
    Matrix mtp_eh_proj_;
    std::span<const float> mtp_enorm_, mtp_hnorm_;
    std::span<const std::byte> ngram_table_;
    std::size_t ngram_row_bytes_ = 0;
    Matrix token_embedding_;
    Matrix output_projection_;
    Matrix ple_token_embedding_;
    Matrix ple_model_proj_;
    std::span<const float> ple_proj_norm_;
    std::span<const float> output_norm_;
    std::vector<Layer> layers_;
    bool repack_ = true;
    std::deque<std::vector<float>> owned_;  // widened tensors; deque keeps them at stable addresses
    std::unordered_map<std::string, std::span<const float>> widened_;  // by tensor name
    std::deque<std::vector<std::byte>> packed_;                        // repacked quantised tensors
};

// One sequence being generated on the CPU: the key/value cache plus scratch
// space. The model must outlive the session.
class Session : public Engine {
public:
    // `threads` is the number of CPU threads to use, the caller included.
    // `max_context` bounds the sequence length (and the cache memory); 0 means
    // the model's trained context length.
    Session(const Model& model, std::size_t threads, std::size_t max_context = 0);

    // Appends tokens to the sequence and returns the logits for the token
    // after the last one. Several tokens at once (a prompt) are processed in
    // batches, which is much faster than one at a time. The span is valid
    // until the next call. Throws std::runtime_error past the model's context
    // length.
    using Engine::eval;
    std::span<const float> eval(std::span<const Token> tokens) override;
    std::span<const float> eval_all(std::span<const Token> tokens) override;
    std::span<const float> eval_head(std::span<const Token> tokens, std::span<const float> hidden,
                                     bool logits) override;
    void rollback(std::size_t position) override;
    std::size_t position() const override { return position_; }

    // Seconds spent in each phase of the forward pass so far, for profiling.
    struct Profile {
        double matmul = 0, quantize = 0, attention = 0, norm_rope = 0, activation = 0;
    };
    const Profile& profile() const { return profile_; }

private:
    // Processes up to kMaxBatch tokens starting at position_. With
    // `all_logits` set, logits_ receives one row per token instead of only
    // the last token's.
    void eval_batch(std::span<const Token> tokens, bool all_logits);
    // The token mixers, reading their input from normed_ (already normalised)
    // and writing the projected output to projected_.
    void forward_recurrent(std::size_t layer, std::size_t n);  // Qwen3.5: a Gated DeltaNet layer's attention part
    void forward_attention(std::size_t layer, std::size_t n);
    // Qwen4: the whole forward pass, and its parts (model_qwen4.cpp).
    void init_qwen4();
    void eval_batch_qwen4(std::span<const Token> tokens, bool all_logits);
    void hc_mix(const Model::Layer::HcMixer& mixer,
                std::size_t n);                            // hidden_ -> normed_ (and hc_inject_ with an inject matrix)
    void hc_combine(std::size_t n);                        // hidden_ += 2 sigmoid(hc_inject_) projected_, per stream
    void forward_moe(std::size_t layer, std::size_t n);    // normed_ -> projected_
    void forward_ngram(std::size_t layer, std::size_t n);  // hidden_ += the n-gram embedding's contribution
    void head_input(std::span<const Token> tokens);        // a prediction head's hidden_ from head_hidden_
    void qsa_select(std::size_t layer, std::size_t n);     // fills qsa_keep_ for the batch, or leaves qsa_sparse_ false
    // Matrices each applied to their own activation rows, in one pool dispatch
    // (the experts). out has stride matrix->rows.
    struct GroupedTarget {
        const Matrix* matrix;
        const float* x;
        std::size_t n;
        float* out;
    };
    void multiply_grouped(std::span<const GroupedTarget> targets);
    static constexpr std::size_t kMaxSsmState = 256;
    // out = x * m^T for `n` rows of x (stride m.cols); out has stride m.rows.
    void multiply(const Matrix& m, const float* x, std::size_t n, float* out);
    // Several matrices applied to the same x in one pass (one activation
    // quantisation, one pool dispatch). All must have the same cols.
    struct Target {
        const Matrix* matrix;
        float* out;
    };
    void multiply(std::span<const Target> targets, const float* x, std::size_t n);

    const Model& model_;
    ThreadPool pool_;
    std::size_t position_ = 0;
    Profile profile_;

    // Per layer, head-major: [kv head][position][head_dim], so a head's rows
    // are contiguous and stream well. Allocated for max_context_ positions on
    // a layer's first use.
    std::size_t max_context_ = 0;
    // The caches hold half-precision values: half the bytes of float, and the
    // attention kernels widen as they read (llama.cpp's default too).
    std::vector<std::vector<std::uint16_t>> key_cache_;
    std::vector<std::vector<std::uint16_t>> value_cache_;
    std::vector<std::vector<std::uint16_t>> conv_cache_;  // LFM2: per conv layer, b*x per position (the conv's state)
    std::vector<float> conv_;                             // [token][3 * embd]: the in_proj output
    // Qwen3.5 recurrent layers: per layer the delta-rule state (v heads x state x
    // state) and the conv's last ssm_conv - 1 inputs; snapshots of both (and of
    // Qwen4's n-gram ring) from before each of the latest batch's last
    // kSnapshotSteps tokens, so a rollback can step back over them (a
    // speculative round's rejected guesses).
    std::vector<std::vector<float>> ssm_state_, ssm_ring_;
    static constexpr std::size_t kSnapshotSteps = 8;
    struct Snapshot {
        std::size_t first = 0;  // the position of snapshot 0 (the states before token `first`)
        std::size_t count = 0;  // snapshots held, for positions first .. first + count - 1
        std::vector<std::vector<std::vector<float>>> state, ring;  // [snapshot][layer]
        std::vector<std::vector<float>> ngram_ring;                // [snapshot] (Qwen4: the n-gram conv's inputs)
    } snapshot_;
    std::vector<float> ssm_qkv_, ssm_z_, ssm_ab_, ssm_conv_out_, attention_gate_, query_gate_;
    void reset_recurrent();
    // Qwen4 scratch and state.
    std::vector<float> hc_xn_, hc_low_, hc_gate_,
            hc_inject_;  // mixer: normalised streams, low-rank and inject rows, gates
    std::vector<float> router_, moe_x_, moe_gate_, moe_up_, moe_out_, shared_scale_;
    std::vector<std::uint32_t> moe_token_;  // the token of each (token, expert) assignment, grouped by expert
    std::vector<float> moe_weight_;
    std::vector<std::vector<std::byte>> grouped_activations_;  // per distinct input of multiply_grouped
    std::vector<Token> history_;  // every token of the sequence (the n-gram window looks back)
    std::vector<float> ngram_emb_, ngram_key_, ngram_value_, ngram_gated_, ngram_ring_;  // ring: the conv's last inputs
    std::vector<std::vector<float>> index_raw_,
            index_pooled_;  // per QSA layer: raw indexer keys per position, pooled keys per block
    std::vector<float> index_query_;
    // A prediction head's batch: the residual rows given with its tokens, whether
    // logits are wanted, and the [norm(embedding) ; norm(stream)] rows of one stream.
    const float* head_hidden_ = nullptr;
    bool head_logits_ = true;
    std::vector<float> head_x_, head_out_;
    std::vector<std::uint8_t> qsa_keep_;  // [token][block]: 1 where the token attends to the block
    bool qsa_sparse_ = false;             // some token of the batch attends sparsely
    std::vector<float> kv_staging_;       // this batch's new keys or values, [token][kv_dim], before copying in

    // Scratch, with one row per token of the current batch.
    std::vector<float> hidden_;
    std::vector<float> normed_;
    std::vector<float> query_;
    std::vector<float> attended_;
    std::vector<float> projected_;
    std::vector<float> gate_;
    std::vector<float> up_;
    std::vector<float> scores_;
    std::vector<float> rope_factors_;  // the RoPE angle divisors this session uses (see ModelConfig)
    std::vector<float> rope_;          // cos, sin pairs per position in the batch
    std::vector<float> rope_local_;    // the same with the sliding-window layers' base (Gemma)
    std::vector<float> ple_;           // Gemma 4: per-layer embedding inputs, [token][layer][ple_dim]
    std::vector<float> ple_gate_;      // and the gated values of one layer, [token][ple_dim]
    std::vector<float> logits_;
    std::vector<BlockQ8_0> q8_0_;         // activations quantised for the 32-block formats
    std::vector<BlockQ8_K> q8_k_;         // and for the K-quants
    std::vector<std::byte> prepared_[2];  // activations rearranged for a batched kernel, per kernel set
};

}  // namespace brisk
