#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

#include "metal_session.h"
#include "quant.h"

namespace brisk {

namespace {

// The embedded source is one literal past the 64K that C++ guarantees; clang takes it.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
const char* const kShaderSource =
#include "metal_shaders.inc"
        ;
#pragma clang diagnostic pop

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("metal: " + what); }

// Mirrors of the parameter structs in kernels.metal.
enum Mode : uint32_t { kStore = 0, kResidual = 1, kSiluMul = 2, kReluSqrMul = 3, kGeluMul = 4, kMulGelu = 5 };
struct MatmulParams {
    uint32_t rows, cols, n, mode, write_half, expert_bytes;
};
struct GemvParams {
    uint32_t rows[3];
    uint32_t cols, n, mode, paired;
    uint32_t formats[3];
    uint32_t interleave;
    uint32_t expert_bytes;
    uint32_t token_block;
    uint32_t split;
};
// matmul_k splits a row pair's columns over a threadgroup's four simdgroups when the
// dispatch has fewer items than this (a few rows: Qwen4's mixer projections, router,
// alpha/beta; otherwise a handful of simdgroups would stream whole rows alone).
constexpr std::size_t kSplitBelow = 512;
// Threadgroups (128 threads) for `items` matmul_k items, split or not.
std::size_t kquant_groups(std::size_t items) { return items < kSplitBelow ? items : (items + 3) / 4; }
// matmul_k's tokens per item: a small batch (a speculative round's verification) in one,
// so each weight row is read once for all of its tokens.
uint32_t kquant_token_block(std::size_t n) { return n >= 2 && n <= 8 ? static_cast<uint32_t>(n) : 1u; }
struct NormParams {
    uint32_t dim;
    float eps;
    uint32_t half_out, residual, then_norm;
    float out_scale;
    uint32_t residual_half;
};
struct RopeParams {
    uint32_t n, position0, head_count, kv_head_count, head_dim, max_context;
    float eps, rope_base, rope_scale;
    uint32_t has_qk_norm, neox, has_bias, has_factors, has_kv, value_norm, rope_dim;
    float attn_factor;
};
struct AttentionParams {
    uint32_t n, position0, head_count, kv_head_count, head_dim, max_context;
    float scale;
    uint32_t write_half, splits, chunk, block_tokens, window, head_blocks, heads;
    uint32_t qsa_blocks, qsa_block, mask_stride;
};
struct QsaParams {
    uint32_t n, position0, dim, heads, block, budget, rope_dim, mask_stride;
    float eps, rope_base, scale;
};
struct PleParams {
    uint32_t n, layers, dim;
    float table_scale;
};
struct GdnConvParams {
    uint32_t n, dim, taps, snap_first;
};
// Recurrent snapshots kept per batch (as the CPU Session's kSnapshotSteps): the
// states before each of its last tokens, so a rollback steps back over them.
constexpr std::size_t kSnapshotSteps = 8;
struct GdnStepParams {
    uint32_t n, qkv_dim, inner, heads, dim, k_off, v_off;
    float eps, q_scale;
    uint32_t k_heads, sigmoid_gate, snap_first, prepared;
};
struct GateParams {
    uint32_t n, heads, head_dim;
};
struct ConvParams {
    uint32_t n, dim, taps, position0, write_half;
};
struct HcParams {
    uint32_t n, dim, streams, first;
    float eps, inv;
};
struct MoeParams {
    uint32_t n, experts, used, dim, tile, direct;
};
// Tokens per tile of the grouped expert multiply (the kernel takes 16 or 32;
// on Qwen4's 497-token prompt the two were within 1%).
constexpr uint32_t kExpertTile = 32;
struct NgramConvParams {
    uint32_t n, dim, taps, spacing;
};
constexpr std::size_t kSmallChunk = 128;  // positions per split of a small batch's attention (as in the kernel)
constexpr std::size_t kSmallBatch = 8;    // rows that take the gemv and the split attention
constexpr std::size_t kTernaryRows = 8;   // row streams per simdgroup of the ternary gemv (as in the kernel)

// The 64x64 tile kernel specialised for a weight format (0 = Q4_0, 1 = TQ2_0).
id<MTLComputePipelineState> tile_pipeline(id<MTLDevice> device, id<MTLLibrary> library, uint32_t format) {
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&format type:MTLDataTypeUInt atIndex:0];
    // Not the grouped (expert) tile; its token count is set too, unused, because Metal's
    // validation layer requires every constant the function declares (MTL_SHADER_VALIDATION).
    const bool grouped = false;
    [constants setConstantValue:&grouped type:MTLDataTypeBool atIndex:6];
    [constants setConstantValue:&kExpertTile type:MTLDataTypeUInt atIndex:7];
    NSError* error = nil;
    id<MTLFunction> fn = [library newFunctionWithName:@"matmul_q4_0_mm" constantValues:constants error:&error];
    if (fn == nil) {
        fail(std::string("tile specialisation: ") + error.localizedDescription.UTF8String);
    }
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
    if (pso == nil) {
        fail(std::string("tile pipeline: ") + error.localizedDescription.UTF8String);
    }
    return pso;
}

// A kernel specialised by one uint function constant.
id<MTLComputePipelineState> specialised_pipeline(id<MTLDevice> device, id<MTLLibrary> library, const char* name,
                                                 NSUInteger index, uint32_t value) {
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&value type:MTLDataTypeUInt atIndex:index];
    NSError* error = nil;
    id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]
                                       constantValues:constants
                                                error:&error];
    if (fn == nil) {
        fail(std::string("specialisation of ") + name + ": " + error.localizedDescription.UTF8String);
    }
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
    if (pso == nil) {
        fail(std::string("pipeline for ") + name + ": " + error.localizedDescription.UTF8String);
    }
    return pso;
}

// The format id the K-quant kernels take at run time (0 for the formats with their own kernels).
uint32_t kquant_format_id(WeightFormat f) {
    switch (f) {
        case WeightFormat::Q4_K:
            return 2;
        case WeightFormat::Q5_K:
            return 7;
        case WeightFormat::Q6_K:
            return 3;
        case WeightFormat::Q4_1:
            return 4;
        case WeightFormat::Q5_0:
            return 5;
        case WeightFormat::Q8_0:
            return 6;
        default:
            return 0;
    }
}

// A tensor on the GPU: a buffer and a byte offset into it.
struct Buf {
    id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0;
    WeightFormat format = WeightFormat::Q4_0;  // for matrices
};

constexpr std::size_t kMaxBatch = 512;

}  // namespace

struct MetalSession::Impl {
    const Model& model;
    std::vector<std::span<const std::byte>> files;
    std::size_t max_context = 0;
    std::size_t position = 0;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> embed = nil, embed_q4k = nil, embed_q5k = nil, embed_q6k = nil, embed_q41 = nil,
                                embed_q50 = nil, embed_q80 = nil, rms_norm = nil, matmul_kq = nil, matmul_short = nil,
                                ple_combine = nil, to_half = nil, softcap = nil, shortconv = nil, gdn_conv = nil,
                                gdn_ring = nil, gdn_step = nil, gdn_prep = nil, gdn_scan = nil, gdn_norm = nil,
                                split_qgate = nil, sigmoid_mul = nil, attention_by_kind[2] = {nil, nil},
                                attention_small_by_kind[2] = {nil, nil}, matmul = nil, matmul_tq2 = nil,
                                matmul_q4k = nil, matmul_q6k = nil, matmul_q41 = nil, matmul_mm = nil,
                                matmul_mm_tq2 = nil, matmul_mm_q4k = nil, matmul_mm_q5k = nil, matmul_mm_q6k = nil,
                                matmul_mm_q41 = nil, matmul_mm_q50 = nil, matmul_mm_q80 = nil, rope = nil,
                                attention = nil, attention_small = nil, attention_combine = nil;
    static constexpr std::size_t kAttentionGroups = 256;  // threadgroups per batched-attention dispatch, at most
    // The batched attention's threadgroup shape for a layer: tokens, head blocks per kv head, heads per block.
    std::tuple<std::size_t, std::size_t, std::size_t> batched_shape(std::size_t l) const {
        const ModelConfig& c = model.config();
        const std::size_t rows = c.head_dim_of(l) > 256 ? 8 : 16;
        const std::size_t group = c.head_count / c.kv_head_count_of(l);
        const std::size_t heads = std::min(group, rows);
        return {std::max<std::size_t>(1, rows / heads), (group + heads - 1) / heads, heads};
    }
    id<MTLLibrary> library = nil;
    std::map<uint32_t, id<MTLComputePipelineState>> grouped_tiles;
    struct Qwen4Kernels {
        id<MTLComputePipelineState> hc_norm = nil, hc_low = nil, hc_merge = nil, hc_combine = nil, hc_spread = nil,
                                    head_concat = nil, moe_route = nil, moe_group = nil, moe_gather = nil,
                                    moe_combine = nil, ngram_gate = nil, ngram_conv = nil, qsa_store = nil,
                                    qsa_pool = nil, qsa_select = nil;
    } k4;
    // Qwen4 scratch: the residual's streams, the mixers' intermediates, the MoE's
    // routing and per-assignment rows, the n-gram embedding's rows, the token
    // history it hashes, and its conv ring (with the next one and the snapshot).
    id<MTLBuffer> hidden = nil, hc_xn = nil, hc_xn_h = nil, hc_low = nil, hc_low_h = nil, hc_gate = nil,
                  hc_inject = nil;
    id<MTLBuffer> router_out = nil, moe_choice = nil, moe_weight = nil, moe_shared = nil, moe_slot = nil,
                  moe_token = nil, moe_aweight = nil, moe_expert = nil, moe_tiles = nil, moe_tile_count = nil,
                  moe_x = nil, moe_x_h = nil, moe_gate = nil, moe_gate_h = nil, moe_out = nil;
    // Sparse attention: the indexer's keys and queries for the batch, each token's block
    // scores and its mask row (a byte per block: kept or not).
    id<MTLBuffer> idx_k = nil, idx_q = nil, qsa_scores = nil, qsa_mask = nil;
    std::size_t mask_stride = 0;  // blocks per mask row: the most a token can see
    id<MTLBuffer> ng_emb = nil, ng_emb_h = nil, ng_key = nil, ng_value = nil, ng_gated = nil, ng_conv_in = nil,
                  ng_ring = nil, ng_ring_next = nil, ng_ring_snap = nil;
    id<MTLBuffer> ple_proj_out = nil, ple_table_out = nil, ple_in = nil, ple_gate_out = nil, ple_gate_h = nil,
                  x_h = nil;       // Gemma 4
    id<MTLBuffer> conv_buf = nil;  // LFM2: [token][3 * embd] from in_proj
    id<MTLBuffer> qkv_buf = nil, qkv_conv = nil, z_buf = nil, alpha_buf = nil, beta_buf = nil, qgate = nil,
                  agate = nil;   // Qwen3.5
    std::size_t snap_first = 0;  // recurrent models: the position of snapshot slot 0
    std::size_t snap_count = 0;  // and the slots held
    bool tiles_fit = false;      // every matrix has rows and columns in multiples of 64, as the tiled kernel needs

    // The mapped files, wrapped without copying in windows of at most the
    // device's largest buffer (a shard can be larger), each tensor in one.
    struct Window {
        const std::byte* begin = nullptr;
        std::size_t length = 0;
        id<MTLBuffer> buffer = nil;
    };
    std::vector<Window> windows;
    // Qwen4's n-gram table: read on the CPU a few rows per token (it is larger
    // than the rest of the model, so the GPU must not pin it), never wrapped.
    std::span<const std::byte> cpu_table;
    std::vector<int32_t> token_history;  // the n-gram embedding hashes the tokens before each one
    std::vector<id<MTLBuffer>> owned;    // tensors that had to be copied (widened norms, quantised float matrices)

    // A Qwen4 hyper-connection mixer: per-stream norm weights, the low-rank
    // projection, the per-stream inject rows (none for the output mixer), the up projection.
    struct Mixer {
        Buf norm, down, inject, up;
    };
    struct Layer {
        Buf attn_norm, q, k, v, q_norm, k_norm, q_bias, k_bias, v_bias, attn_sub_norm, attn_post_norm, o, ffn_norm,
                gate, up, ffn_sub_norm, ffn_post_norm, down;
        Buf ple_gate, ple_proj, ple_post_norm;  // Gemma 4
        Buf conv_in, conv_out, conv_w;          // LFM2 short-convolution layers
        id<MTLBuffer> conv_cache = nil;         // [max_context][embd] of b*x
        // Qwen3.5 Gated DeltaNet layers: projections, the small per-head vectors, the
        // state (heads x dim x dim, key-major), the conv ring (taps - 1 inputs) and
        // the snapshots of both from before the latest batch's last token.
        Buf ssm_qkv, ssm_gate, ssm_alpha, ssm_beta, ssm_out, ssm_a, ssm_dt, ssm_conv_w, ssm_norm;
        id<MTLBuffer> ssm_state = nil, ssm_ring = nil, ssm_ring_next = nil, ssm_state_snap = nil, ssm_ring_snap = nil;
        // Qwen4: the hyper-connection mixers, the router, the shared expert's gate
        // vector (gate, up and down hold the shared expert), the experts (stacks
        // of expert matrices, each `*_stride` bytes) and the n-gram embedding's weights.
        Mixer hc_attn, hc_ffn;
        Buf router, shared_w, gate_exps, up_exps, down_exps;
        uint32_t gate_stride = 0, up_stride = 0, down_stride = 0;
        Buf ngram_key, ngram_value, ngram_norm_key, ngram_norm_query, ngram_norm_conv, ngram_conv;
        // Qwen4's sparse attention: the indexer's projections and norms, the raw key of every
        // position and the pooled key of every complete block.
        Buf index_q, index_k, index_q_norm, index_k_norm;
        id<MTLBuffer> index_raw = nil, index_pooled = nil;
        float out_scale = 1.0f;
        std::size_t cache_offset = 0;  // byte offset of this layer's (or its shared source's) K/V cache
        bool own_kv = true;
    };
    std::vector<Layer> layers;
    Mixer output_hc;  // Qwen4's output norm
    // A prediction head (ModelConfig::mtp): its input projection and norms, the
    // residual rows given with the batch, its input rows, and whether logits are wanted.
    Buf eh_proj, enorm, hnorm;
    id<MTLBuffer> head_h = nil, head_x = nil, head_x_h = nil;
    const float* head_rows = nullptr;
    bool head_logits = true;
    Buf ple_table, ple_model_proj, ple_proj_norm;  // Gemma 4's per-layer embeddings (the projection quantised to Q8_0)
    std::vector<std::byte> ple_proj_q8;
    Buf token_embd, output, output_norm, rope_factors;

    // Scratch, one row per token of the batch, and the caches.
    // Half copies of the activations the tiled matmul reads, written by their producers.
    id<MTLBuffer> normed_h = nil, attended_h = nil, gate_h = nil;
    id<MTLBuffer> tokens = nil, x = nil, normed = nil, q = nil, k_stage = nil, v_stage = nil, attended = nil,
                  gate = nil, proj = nil, scores = nil, partial = nil, logits = nil, k_cache = nil, v_cache = nil;
    std::vector<float> logits_out;

    Impl(const Model& m, std::vector<std::span<const std::byte>> f, std::size_t max_ctx)
        : model(m), files(std::move(f)) {
        const ModelConfig& c = model.config();
        max_context = max_ctx == 0 ? c.context_length : std::min<std::size_t>(max_ctx, c.context_length);
        max_context = (max_context + 7) / 8 * 8;  // the attention kernel reads keys in blocks of 8 positions

        device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            fail("no Metal device");
        }
        queue = [device newCommandQueue];
        if (validating) {
            placeholder = [device newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
        }
        if (c.has_ngram()) {
            cpu_table = {model.ngram_row(0), model.ngram_rows() * (c.ngram_dim / 32 * 18)};
        }
        compile();
        map_weights();
        allocate_scratch();
        keep_resident();
    }

    ~Impl() {
        if (@available(macOS 15.0, *)) {
            if (residency != nil) {
                [queue removeResidencySet:residency];
                [residency endResidency];
            }
        }
    }

    // Keeps the weights and the session's buffers resident for the queue's
    // lifetime (macOS 15 and later). Without it the driver pins what each
    // command buffer uses as it is submitted and may unpin it in between:
    // with large models under memory pressure, pages are read back in and
    // pinned again on every command buffer.
    id residency = nil;
    void keep_resident() {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
            d.initialCapacity = windows.size() + owned.size();
            NSError* error = nil;
            id<MTLResidencySet> set = [device newResidencySetWithDescriptor:d error:&error];
            if (set == nil) {
                return;  // best effort: command buffers still pin what they use
            }
            for (const Window& w : windows) {
                [set addAllocation:w.buffer];
            }
            for (id<MTLBuffer> b : owned) {
                [set addAllocation:b];
            }
            [set commit];
            [set requestResidency];
            [queue addResidencySet:set];
            residency = set;
        }
    }

    void compile() {
        NSError* error = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                       options:options
                                         error:&error];
        if (library == nil) {
            fail(std::string("shader compilation failed: ") + error.localizedDescription.UTF8String);
        }
        auto pipeline = [&](const char* name) {
            id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (fn == nil) {
                fail(std::string("missing kernel ") + name);
            }
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
            if (pso == nil) {
                fail(std::string("pipeline for ") + name + ": " + error.localizedDescription.UTF8String);
            }
            return pso;
        };
        embed = pipeline("embed_q4_0");
        rms_norm = pipeline("rms_norm");
        matmul = pipeline("matmul_q4_0");
        {
            // The ternary gemv references a benchmark-only function constant, so it is built
            // through the specialisation API, with no constants set.
            id<MTLFunction> fn = [library newFunctionWithName:@"matmul_tq2_0"
                                               constantValues:[MTLFunctionConstantValues new]
                                                        error:&error];
            if (fn == nil) {
                fail(std::string("ternary gemv: ") + error.localizedDescription.UTF8String);
            }
            matmul_tq2 = [device newComputePipelineStateWithFunction:fn error:&error];
            if (matmul_tq2 == nil) {
                fail(std::string("ternary gemv pipeline: ") + error.localizedDescription.UTF8String);
            }
        }
        matmul_mm = tile_pipeline(device, library, 0);
        matmul_mm_tq2 = tile_pipeline(device, library, 1);
        matmul_mm_q4k = tile_pipeline(device, library, 2);
        matmul_mm_q5k = tile_pipeline(device, library, 7);
        matmul_mm_q6k = tile_pipeline(device, library, 3);
        embed_q4k = specialised_pipeline(device, library, "embed_k", 3, 2);
        embed_q5k = specialised_pipeline(device, library, "embed_k", 3, 7);
        embed_q6k = specialised_pipeline(device, library, "embed_k", 3, 3);
        matmul_kq = pipeline("matmul_k");
        matmul_short = pipeline("matmul_short");
        matmul_mm_q41 = tile_pipeline(device, library, 4);
        embed_q41 = specialised_pipeline(device, library, "embed_k", 3, 4);
        matmul_mm_q50 = tile_pipeline(device, library, 5);
        matmul_mm_q80 = tile_pipeline(device, library, 6);
        embed_q50 = specialised_pipeline(device, library, "embed_k", 3, 5);
        embed_q80 = specialised_pipeline(device, library, "embed_k", 3, 6);
        rope = pipeline("qk_norm_rope");
        // The attention kernels are specialised per head size; a model with two
        // head sizes (Gemma 4) gets two of each.
        auto dim_class = [](std::uint32_t d) -> uint32_t { return d > 256 ? 512 : d > 128 ? 256 : 128; };
        const ModelConfig& mc = model.config();
        for (int kind = 0; kind < 2; ++kind) {
            const std::uint32_t d =
                    kind == 0 ? mc.head_dim : (mc.head_dim_local != 0 ? mc.head_dim_local : mc.head_dim);
            attention_by_kind[kind] = specialised_pipeline(device, library, "attention", 5, dim_class(d));
            attention_small_by_kind[kind] = specialised_pipeline(device, library, "attention_small", 5, dim_class(d));
        }
        ple_combine = pipeline("ple_combine");
        to_half = pipeline("to_half");
        shortconv = pipeline("shortconv");
        gdn_conv = pipeline("gdn_conv");
        gdn_ring = pipeline("gdn_ring");
        gdn_step = pipeline("gdn_step");
        gdn_prep = pipeline("gdn_prep");
        gdn_scan = pipeline("gdn_scan");
        gdn_norm = pipeline("gdn_norm");
        split_qgate = pipeline("split_qgate");
        sigmoid_mul = pipeline("sigmoid_mul");
        softcap = pipeline("softcap");
        attention_combine = pipeline("attention_combine");
        if (model.config().architecture == Architecture::Qwen4) {
            k4.hc_norm = pipeline("hc_norm");
            k4.hc_low = pipeline("hc_low");
            k4.hc_merge = pipeline("hc_merge");
            k4.hc_combine = pipeline("hc_combine");
            k4.hc_spread = pipeline("hc_spread");
            k4.head_concat = pipeline("head_concat");
            k4.moe_route = pipeline("moe_route");
            k4.moe_group = pipeline("moe_group");
            k4.moe_gather = pipeline("moe_gather");
            k4.moe_combine = pipeline("moe_combine");
            k4.ngram_gate = pipeline("ngram_gate");
            k4.qsa_store = pipeline("qsa_store");
            k4.qsa_pool = pipeline("qsa_pool");
            k4.qsa_select = pipeline("qsa_select");
            k4.ngram_conv = pipeline("ngram_conv");
        }
    }

    // The tile kernel for a stack of expert matrices (kGrouped), per weight format.
    id<MTLComputePipelineState> grouped_tile(WeightFormat f) {
        const uint32_t format = kquant_format_id(f);
        auto found = grouped_tiles.find(format);
        if (found != grouped_tiles.end()) {
            return found->second;
        }
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&format type:MTLDataTypeUInt atIndex:0];
        const bool grouped = true;
        [constants setConstantValue:&grouped type:MTLDataTypeBool atIndex:6];
        [constants setConstantValue:&kExpertTile type:MTLDataTypeUInt atIndex:7];
        NSError* error = nil;
        id<MTLFunction> fn = [library newFunctionWithName:@"matmul_q4_0_mm" constantValues:constants error:&error];
        if (fn == nil) {
            fail(std::string("grouped tile specialisation: ") + error.localizedDescription.UTF8String);
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
        if (pso == nil) {
            fail(std::string("grouped tile pipeline: ") + error.localizedDescription.UTF8String);
        }
        grouped_tiles[format] = pso;
        return pso;
    }

    // Wraps the mapped file in a buffer without copying: the mapping is
    // page-aligned and the pages past the end of the file read as zeros.
    void map_weights() {
        const ModelConfig& c = model.config();
        token_embd = matrix(model.token_embedding(), "token_embd.weight");
        // The embedding kernels have no ternary variant (embed_for would read TQ2_0 rows as Q4_0 ones).
        if (token_embd.format == WeightFormat::TQ2_0) {
            fail("the Metal backend needs a Q4_0 or K-quant token embedding");
        }
        if (c.architecture == Architecture::Qwen4) {
            map_qwen4();
            return;
        }
        if (c.ple_dim != 0) {
            ple_table = matrix(model.ple_token_embedding(), "per_layer_token_embd.weight");
            if (ple_table.format == WeightFormat::TQ2_0) {
                fail("the Metal backend needs a Q4_0 or K-quant per-layer embedding");
            }
            ple_proj_norm = floats(model.ple_proj_norm());
            // The projection is BF16 in the file (widened to float by the model); the GPU
            // has no float multiply, so it is quantised to Q8_0 once here.
            const Matrix& mp = model.ple_model_proj();
            if (mp.format != WeightFormat::F32) {
                fail("per_layer_model_proj: unexpected format");
            }
            const std::size_t blocks = mp.cols / 32;
            ple_proj_q8.resize(mp.rows * blocks * sizeof(BlockQ8_0));
            for (std::size_t r = 0; r < mp.rows; ++r) {
                quantize_q8_0(mp.f32_row(r).data(), reinterpret_cast<BlockQ8_0*>(ple_proj_q8.data()) + r * blocks,
                              mp.cols);
            }
            id<MTLBuffer> q8 = [device newBufferWithBytes:ple_proj_q8.data()
                                                   length:ple_proj_q8.size()
                                                  options:MTLResourceStorageModeShared];
            if (q8 == nil) {
                fail("cannot allocate a GPU buffer of " + std::to_string(ple_proj_q8.size()) + " bytes");
            }
            owned.push_back(q8);
            ple_model_proj = {q8, 0, WeightFormat::Q8_0};
        }
        output = matrix(model.output_projection(), "output.weight");
        output_norm = floats(model.output_norm());
        {
            // LongRoPE (Phi): the long-context factors past the original context, else the short ones.
            const bool long_ctx = !c.rope_factors_long.empty() && c.rope_original_context != 0 &&
                                  max_context > c.rope_original_context;
            const std::vector<float>& factors = long_ctx ? c.rope_factors_long : c.rope_factors;
            if (!factors.empty()) {
                rope_factors = floats(factors);
            }
        }
        for (std::size_t li = 0; li < model.layers().size(); ++li) {
            const Model::Layer& l = model.layers()[li];
            Layer g;
            g.own_kv = c.kv_layer_of(li) == li;
            g.attn_norm = floats(l.attention_norm);
            if (c.layer_is_recurrent(li)) {
                g.ssm_qkv = matrix(l.ssm_qkv, "attn_qkv");
                g.ssm_gate = matrix(l.ssm_gate, "attn_gate");
                g.ssm_alpha = matrix(l.ssm_alpha, "ssm_alpha");
                g.ssm_beta = matrix(l.ssm_beta, "ssm_beta");
                g.ssm_out = matrix(l.ssm_out, "ssm_out");
                g.ssm_a = floats(l.ssm_a);
                g.ssm_dt = floats(l.ssm_dt_bias);
                g.ssm_conv_w = floats(l.ssm_conv_weight);
                g.ssm_norm = floats(l.ssm_norm);
                g.ffn_norm = floats(l.feed_forward_norm);
                g.gate = matrix(l.gate, "ffn_gate");
                g.up = matrix(l.up, "ffn_up");
                g.down = matrix(l.down, "ffn_down");
                g.own_kv = false;
                layers.push_back(g);
                continue;
            }
            if (c.layer_is_conv(li)) {
                g.conv_in = matrix(l.conv_in, "shortconv.in_proj");
                g.conv_out = matrix(l.conv_out, "shortconv.out_proj");
                g.conv_w = floats(l.conv_weight);
                g.ffn_norm = floats(l.feed_forward_norm);
                g.gate = matrix(l.gate, "ffn_gate");
                g.up = matrix(l.up, "ffn_up");
                g.down = matrix(l.down, "ffn_down");
                g.own_kv = false;
                layers.push_back(g);
                continue;
            }
            g.q = matrix(l.query, "attn_q");
            if (g.own_kv) {
                g.k = matrix(l.key, "attn_k");
                g.v = matrix(l.value, "attn_v");
            }
            if (!l.ple_post_norm.empty()) {
                g.ple_gate = matrix(l.ple_gate, "inp_gate");
                g.ple_proj = matrix(l.ple_proj, "proj");
                g.ple_post_norm = floats(l.ple_post_norm);
            }
            g.out_scale = l.out_scale;
            if (!l.query_norm.empty()) {
                g.q_norm = floats(l.query_norm);
            }
            if (!l.key_norm.empty()) {
                g.k_norm = floats(l.key_norm);
            }
            if (!l.query_bias.empty()) {
                g.q_bias = floats(l.query_bias);
                g.k_bias = floats(l.key_bias);
                g.v_bias = floats(l.value_bias);
            }
            if (!l.attention_sub_norm.empty()) {
                g.attn_sub_norm = floats(l.attention_sub_norm);
            }
            if (!l.attention_post_norm.empty()) {
                g.attn_post_norm = floats(l.attention_post_norm);
            }
            if (!l.feed_forward_post_norm.empty()) {
                g.ffn_post_norm = floats(l.feed_forward_post_norm);
            }
            g.o = matrix(l.attention_output, "attn_output");
            g.ffn_norm = floats(l.feed_forward_norm);
            g.gate = matrix(l.gate, "ffn_gate");
            g.up = matrix(l.up, "ffn_up");
            if (!l.feed_forward_sub_norm.empty()) {
                g.ffn_sub_norm = floats(l.feed_forward_sub_norm);
            }
            g.down = matrix(l.down, "ffn_down");
            // Checked here, not where the layer is encoded: a throw there leaves the encoder open.
            if (g.out_scale != 1.0f && g.ple_gate.buffer == nil && g.ffn_post_norm.buffer == nil) {
                fail("a layer output scale without a post-FFN norm is not supported on the GPU");
            }
            layers.push_back(g);
        }
    }

    // Bytes [p, p + bytes) of a mapped file as a buffer and offset, wrapping a
    // new window of the file when no window holds them; false if they are not
    // in a mapped file.
    bool locate(const void* p, std::size_t bytes, Buf& out) {
        const auto* b = static_cast<const std::byte*>(p);
        for (const Window& w : windows) {
            if (b >= w.begin && b + bytes <= w.begin + w.length) {
                out = {w.buffer, static_cast<NSUInteger>(b - w.begin)};
                return true;
            }
        }
        for (const std::span<const std::byte> f : files) {
            if (b < f.data() || b + bytes > f.data() + f.size()) {
                continue;
            }
            // Mappings are page-aligned and the pages past the end of a file read as zeros.
            const auto page = static_cast<std::size_t>(getpagesize());
            const std::size_t end = (f.size() + page - 1) / page * page;
            const std::size_t limit = static_cast<std::size_t>(device.maxBufferLength) / page * page;
            const std::size_t at = static_cast<std::size_t>(b - f.data()) / page * page;
            // As much of the file as fits, from the tensor's page or earlier (the whole file when it
            // fits), but none of the table the CPU reads (the GPU pins what a command buffer uses).
            std::size_t start = end <= limit ? 0 : std::min(at, end - limit);
            std::size_t stop = std::min(end, start + limit);
            if (!cpu_table.empty() && cpu_table.data() >= f.data() && cpu_table.data() < f.data() + f.size()) {
                const auto offset = [&](const std::byte* q) { return static_cast<std::size_t>(q - f.data()); };
                const std::size_t t0 = offset(cpu_table.data()) / page * page;
                const std::size_t t1 = (offset(cpu_table.data() + cpu_table.size()) + page - 1) / page * page;
                const std::size_t tensor_end = (offset(b + bytes) + page - 1) / page * page;
                if (offset(b) < offset(cpu_table.data())) {  // before the table: stop at it
                    stop = std::max(std::min(stop, t0), tensor_end);
                } else {  // after it: start past it
                    start = std::min(std::max(start, t1), at);
                    stop = std::min(end, start + limit);
                }
            }
            const std::size_t length = stop - start;
            if (b + bytes > f.data() + start + length) {
                fail("a tensor is larger than the largest GPU buffer");
            }
            id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:const_cast<std::byte*>(f.data() + start)
                                                             length:length
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            if (buffer == nil) {
                fail("cannot wrap the model file in a GPU buffer");
            }
            windows.push_back({f.data() + start, length, buffer});
            out = {buffer, static_cast<NSUInteger>(b - (f.data() + start))};
            return true;
        }
        return false;
    }

    Buf matrix(const Matrix& m, const char* name) {
        const bool supported = m.format == WeightFormat::Q4_0 || m.format == WeightFormat::Q4_1 ||
                               m.format == WeightFormat::Q5_0 || m.format == WeightFormat::Q8_0 ||
                               m.format == WeightFormat::TQ2_0 || m.format == WeightFormat::Q4_K ||
                               m.format == WeightFormat::Q5_K || m.format == WeightFormat::Q6_K;
        Buf out;
        if (!supported || !locate(m.bytes.data(), m.bytes.size(), out)) {
            fail(std::string("the Metal backend needs ") + name +
                 " as Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K or TQ2_0 in the file (load the model without "
                 "repacking)");
        }
        const bool super_blocks = m.format == WeightFormat::TQ2_0 || m.format == WeightFormat::Q4_K ||
                                  m.format == WeightFormat::Q5_K || m.format == WeightFormat::Q6_K;
        if (super_blocks && m.cols % 256 != 0) {
            fail(std::string("columns not a multiple of 256: ") + name);
        }
        out.format = m.format;
        return out;
    }

    Buf floats(std::span<const float> v) {
        if (v.empty()) {
            return {};
        }
        Buf out;
        if (locate(v.data(), v.size_bytes(), out)) {
            return out;
        }
        id<MTLBuffer> copy = [device newBufferWithBytes:v.data()
                                                 length:v.size_bytes()
                                                options:MTLResourceStorageModeShared];
        if (copy == nil) {
            fail("cannot allocate a GPU buffer of " + std::to_string(v.size_bytes()) + " bytes");
        }
        owned.push_back(copy);
        return {copy, 0};
    }

    // A matrix the kernels can read: in place from the file, or, for a float
    // one (F32 in the file, or BF16 the model widened), quantised to Q8_0 into a
    // buffer of its own (the GPU has no float multiply).
    Buf readable(const Matrix& m, const std::string& name) {
        if (m.format != WeightFormat::F32) {
            return matrix(m, name.c_str());
        }
        if (m.cols % 32 != 0) {
            fail("columns not a multiple of 32: " + name);
        }
        const std::size_t blocks = m.cols / 32;
        std::vector<BlockQ8_0> quantised(m.rows * blocks);
        for (std::size_t r = 0; r < m.rows; ++r) {
            quantize_q8_0(m.f32_row(r).data(), quantised.data() + r * blocks, m.cols);
        }
        id<MTLBuffer> b = [device newBufferWithBytes:quantised.data()
                                              length:quantised.size() * sizeof(BlockQ8_0)
                                             options:MTLResourceStorageModeShared];
        if (b == nil) {
            fail("cannot allocate a GPU buffer for " + name);
        }
        owned.push_back(b);
        return {b, 0, WeightFormat::Q8_0};
    }

    // A stack of expert matrices, used in place: one buffer and offset for all
    // of them, and the bytes from one expert's matrix to the next.
    Buf experts(const std::vector<Matrix>& e, const std::string& name, uint32_t& stride) {
        const Matrix& first = e.front();
        const std::size_t bytes = first.bytes.size();
        for (std::size_t i = 1; i < e.size(); ++i) {
            if (e[i].format != first.format || e[i].bytes.data() != first.bytes.data() + i * bytes) {
                fail("the experts of " + name + " are not one stack");
            }
        }
        if (kquant_format_id(first.format) == 0 || first.cols % 256 != 0 || bytes > 0xFFFFFFFFu) {
            fail("the Metal backend needs " + name +
                 " as Q4_K, Q5_K, Q6_K, Q4_1, Q5_0 or Q8_0 with columns in "
                 "multiples of 256");
        }
        Buf out;
        if (!locate(first.bytes.data(), e.size() * bytes, out)) {
            fail(name + " is not in the model file");
        }
        out.format = first.format;
        stride = static_cast<uint32_t>(bytes);
        return out;
    }

    Mixer mixer(const Model::Layer::HcMixer& m, const std::string& name) {
        Mixer mx;
        mx.norm = floats(m.norm);
        mx.down = readable(m.down, name + "down");
        if (m.inject.rows != 0) {
            mx.inject = readable(m.inject, name + "inject");
        }
        mx.up = readable(m.up, name + "up");
        return mx;
    }

    void map_qwen4() {
        const ModelConfig& c = model.config();
        output = readable(model.output_projection(), "output.weight");
        output_hc = mixer(model.output_hc(), "output_hc_");
        if (c.mtp) {
            eh_proj = readable(model.mtp_eh_proj(), "nextn.eh_proj");
            enorm = floats(model.mtp_enorm());
            hnorm = floats(model.mtp_hnorm());
        }
        if (c.has_ngram()) {
            token_history.assign(max_context, 0);
        }
        for (std::size_t li = 0; li < model.layers().size(); ++li) {
            const Model::Layer& l = model.layers()[li];
            const std::string block = "blk." + std::to_string(li) + ".";
            Layer g;
            g.hc_attn = mixer(l.hc_attn, block + "hc_attn_");
            g.hc_ffn = mixer(l.hc_ffn, block + "hc_ffn_");
            if (c.layer_is_recurrent(li)) {
                g.ssm_qkv = readable(l.ssm_qkv, block + "attn_qkv");
                g.ssm_gate = readable(l.ssm_gate, block + "attn_gate");
                g.ssm_alpha = readable(l.ssm_alpha, block + "ssm_alpha");
                g.ssm_beta = readable(l.ssm_beta, block + "ssm_beta");
                g.ssm_out = readable(l.ssm_out, block + "ssm_out");
                g.ssm_a = floats(l.ssm_a);
                g.ssm_dt = floats(l.ssm_dt_bias);
                g.ssm_conv_w = floats(l.ssm_conv_weight);
                g.ssm_norm = floats(l.ssm_norm);
                g.own_kv = false;
            } else {
                g.q = readable(l.query, block + "attn_q");
                g.k = readable(l.key, block + "attn_k");
                g.v = readable(l.value, block + "attn_v");
                g.o = readable(l.attention_output, block + "attn_output");
                g.q_norm = floats(l.query_norm);
                g.k_norm = floats(l.key_norm);
                g.index_q = readable(l.index_q, block + "indexer.q_proj");
                g.index_k = readable(l.index_k, block + "indexer.k_proj");
                g.index_q_norm = floats(l.index_q_norm);
                g.index_k_norm = floats(l.index_k_norm);
            }
            if (c.has_ngram() && li == c.ngram_layer) {
                g.ngram_key = readable(l.ngram_key, block + "ple_key");
                g.ngram_value = readable(l.ngram_value, block + "ple_value");
                g.ngram_norm_key = floats(l.ngram_norm_key);
                g.ngram_norm_query = floats(l.ngram_norm_query);
                g.ngram_norm_conv = floats(l.ngram_norm_conv);
                g.ngram_conv = floats(l.ngram_conv);
            }
            g.router = readable(l.router, block + "ffn_gate_inp");
            g.shared_w = floats(l.shared_gate);
            g.gate_exps = experts(l.gate_exps, block + "ffn_gate_exps", g.gate_stride);
            g.up_exps = experts(l.up_exps, block + "ffn_up_exps", g.up_stride);
            g.down_exps = experts(l.down_exps, block + "ffn_down_exps", g.down_stride);
            // (Checked here too, for the same reason as the output scale above.)
            if (g.up_exps.format != g.gate_exps.format || g.up_stride != g.gate_stride) {
                fail("the gate and up experts differ in format");
            }
            g.gate = readable(l.gate, block + "ffn_gate_shexp");
            g.up = readable(l.up, block + "ffn_up_shexp");
            g.down = readable(l.down, block + "ffn_down_shexp");
            layers.push_back(g);
        }
    }

    id<MTLBuffer> make(std::size_t bytes) {
        id<MTLBuffer> b = [device newBufferWithLength:std::max<std::size_t>(bytes, 16)
                                              options:MTLResourceStorageModeShared];
        if (b == nil) {
            fail("cannot allocate a GPU buffer of " + std::to_string(bytes) + " bytes");
        }
        return b;
    }

    void allocate_scratch() {
        const ModelConfig& c = model.config();
        const std::size_t embd = c.embedding_dim, qdim = std::size_t{c.head_count} * c.head_dim,
                          kvdim = std::size_t{c.kv_head_count} * c.head_dim, ff = c.feed_forward_dim;
        tokens = make(kMaxBatch * sizeof(int32_t));
        if (c.architecture == Architecture::Qwen4) {
            if (c.expert_count > 1024 || c.expert_used > 32 || c.hc_count > 16) {
                fail("the Metal backend takes at most 1024 experts, 32 per token and 16 residual streams");
            }
            const std::size_t residual = c.residual_dim(), assignments = kMaxBatch * c.expert_used;
            hidden = make(kMaxBatch * residual * 4);
            hc_xn = make(kMaxBatch * residual * 4);
            hc_xn_h = make(kMaxBatch * residual * 2);
            hc_low = make(kMaxBatch * c.hc_rank * 4);
            hc_low_h = make(kMaxBatch * c.hc_rank * 2);
            hc_gate = make(kMaxBatch * residual * 4);
            hc_inject = make(kMaxBatch * c.hc_count * 4);
            router_out = make(kMaxBatch * c.expert_count * 4);
            moe_choice = make(assignments * 4);
            moe_weight = make(assignments * 4);
            moe_shared = make(kMaxBatch * 4);
            moe_slot = make(assignments * 4);
            moe_token = make(assignments * 4);
            moe_aweight = make(assignments * 4);
            moe_expert = make(assignments * 4);
            moe_tiles = make((assignments / kExpertTile + c.expert_count + 1) * 16);
            moe_tile_count = make(4);
            moe_x = make(assignments * embd * 4);
            moe_x_h = make(assignments * embd * 2);
            moe_gate = make(assignments * c.expert_ff * 4);
            moe_gate_h = make(assignments * c.expert_ff * 2);
            moe_out = make(assignments * embd * 4);
            if (std::size_t{c.indexer_heads} * c.indexer_dim > 8 * 256 || c.indexer_dim > 256 ||
                c.indexer_dim % 32 != 0) {
                fail("the Metal backend takes an indexer of at most 8 heads of at most 256");
            }
            mask_stride = max_context / c.qsa_block + 1;
            idx_k = make(kMaxBatch * c.indexer_dim * 4);
            idx_q = make(kMaxBatch * c.indexer_heads * c.indexer_dim * 4);
            qsa_scores = make(kMaxBatch * mask_stride * 4);
            qsa_mask = make(kMaxBatch * mask_stride);
            for (std::size_t l = 0; l < layers.size(); ++l) {
                if (layers[l].index_k.buffer != nil) {
                    layers[l].index_raw = make(max_context * c.indexer_dim * 4);
                    layers[l].index_pooled = make(mask_stride * c.indexer_dim * 4);
                }
            }
            if (c.has_ngram()) {
                const std::size_t ring = std::size_t{c.ngram_conv - 1} * c.ngram_size * residual * 4;
                ng_emb = make(kMaxBatch * embd * 4);
                ng_emb_h = make(kMaxBatch * embd * 2);
                ng_key = make(kMaxBatch * residual * 4);
                ng_value = make(kMaxBatch * embd * 4);
                ng_gated = make(kMaxBatch * residual * 4);
                ng_conv_in = make(kMaxBatch * residual * 4);
                ng_ring = make(ring);
                ng_ring_next = make(ring);
                ng_ring_snap = make(kSnapshotSteps * ring);
                std::memset(ng_ring.contents, 0, ng_ring.length);
            }
        }
        if (c.attention_gate) {  // the query projection carries each head's gate
            qgate = make(kMaxBatch * 2 * qdim * 4);
            agate = make(kMaxBatch * qdim * 4);
        }
        if (c.mtp) {  // a prediction head: the residual rows given, and its input rows
            head_h = make(kMaxBatch * c.residual_dim() * 4);
            head_x = make(kMaxBatch * c.hc_count * 2 * embd * 4);
            head_x_h = make(kMaxBatch * c.hc_count * 2 * embd * 2);
        }
        if (c.has_recurrent()) {
            const std::size_t qkv_dim = c.ssm_qkv_dim();
            qkv_buf = make(kMaxBatch * qkv_dim * 4);
            qkv_conv = make(kMaxBatch * qkv_dim * 4);
            z_buf = make(kMaxBatch * c.ssm_inner * 4);
            alpha_buf = make(kMaxBatch * c.ssm_v_heads * 4);
            beta_buf = make(kMaxBatch * c.ssm_v_heads * 4);
            for (std::size_t l = 0; l < layers.size(); ++l) {
                if (!c.layer_is_recurrent(l)) {
                    continue;
                }
                const std::size_t state_bytes = std::size_t{c.ssm_v_heads} * c.ssm_state * c.ssm_state * 4;
                const std::size_t ring_bytes = (c.ssm_conv - 1) * qkv_dim * 4;
                layers[l].ssm_state = make(state_bytes);
                layers[l].ssm_state_snap = make(kSnapshotSteps * state_bytes);
                layers[l].ssm_ring = make(ring_bytes);
                layers[l].ssm_ring_next = make(ring_bytes);
                layers[l].ssm_ring_snap = make(kSnapshotSteps * ring_bytes);
                std::memset(layers[l].ssm_state.contents, 0, state_bytes);
                std::memset(layers[l].ssm_ring.contents, 0, ring_bytes);
            }
        }
        if (c.conv_taps != 0) {
            conv_buf = make(kMaxBatch * 3 * embd * 4);
            for (std::size_t l = 0; l < layers.size(); ++l) {
                if (c.layer_is_conv(l)) {
                    layers[l].conv_cache = make(max_context * embd * 2);  // halves
                }
            }
        }
        if (c.ple_dim != 0) {
            const std::size_t all = static_cast<std::size_t>(c.ple_dim) * c.layer_count;
            ple_proj_out = make(kMaxBatch * all * 4);
            ple_table_out = make(kMaxBatch * all * 4);
            ple_in = make(kMaxBatch * all * 4);
            ple_gate_out = make(kMaxBatch * c.ple_dim * 4);
            ple_gate_h = make(kMaxBatch * c.ple_dim * 2);
            x_h = make(kMaxBatch * embd * 2);
        }
        x = make(kMaxBatch * embd * 4);
        normed = make(kMaxBatch * embd * 4);
        q = make(kMaxBatch * qdim * 4);
        k_stage = make(kMaxBatch * kvdim * 4);
        v_stage = make(kMaxBatch * kvdim * 4);
        const std::size_t attended_width =
                std::max<std::size_t>(qdim, c.ssm_inner);  // Qwen3.5's DeltaNet output shares it
        attended = make(kMaxBatch * attended_width * 4);
        gate = make(kMaxBatch * ff * 4);
        proj = make(kMaxBatch * embd * 4);  // projections that a post-norm reads before the residual add (Gemma)
        normed_h = make(kMaxBatch * embd * 2);
        attended_h = make(kMaxBatch * attended_width * 2);
        gate_h = make(kMaxBatch * ff * 2);
        tiles_fit = embd % 64 == 0 && qdim % 64 == 0 && kvdim % 64 == 0 && ff % 64 == 0 && c.vocab_size % 64 == 0 &&
                    (!c.has_recurrent() || (c.ssm_qkv_dim() % 64 == 0 && c.ssm_inner % 64 == 0)) &&
                    (c.architecture != Architecture::Qwen4 ||
                     (c.residual_dim() % 64 == 0 && c.hc_rank % 64 == 0 && c.expert_count % 64 == 0 &&
                      c.expert_ff % 64 == 0 && 2 * qdim % 64 == 0 && c.indexer_dim % 64 == 0 &&
                      std::size_t{c.indexer_heads} * c.indexer_dim % 64 == 0));
        // The tile kernels cover rows in multiples of 64: every layer's own row counts must be too.
        tiles_fit = tiles_fit && c.ple_dim % 64 == 0 && std::size_t{c.ple_dim} * c.layer_count % 64 == 0;
        for (std::size_t l = 0; l < c.layer_count && tiles_fit; ++l) {
            tiles_fit = c.ff_dim_of(l) % 64 == 0 && std::size_t{c.head_count} * c.head_dim_of(l) % 64 == 0 &&
                        std::size_t{c.kv_head_count_of(l)} * c.head_dim_of(l) % 64 == 0;
        }
        if (c.head_dim > 512 || c.head_dim % 8 != 0) {
            fail("attention kernel supports head_dim <= 512, a multiple of 8");
        }
        // Constraints of the GPU kernels beyond the CPU's (which the configuration's
        // validation, rust/src/model_config.rs, already covers), per attention layer.
        for (std::size_t l = 0; l < c.layer_count; ++l) {
            if (c.kv_head_count_of(l) == 0) {
                continue;  // a convolution or DeltaNet layer
            }
            // attention_small gives each lane 4 dimensions at lane * 4 + 128 j over the
            // kernel's whole size class, masked only by the head size: a head between
            // the classes would read and write past its rows.
            const std::uint32_t d = c.head_dim_of(l);
            if (d > 128 && d != 256 && d != 512) {
                fail("the attention kernels support head sizes up to 128, 256 and 512, not " + std::to_string(d));
            }
            // A batched-attention dispatch must fit the scores buffer's kAttentionGroups regions.
            if (c.kv_head_count_of(l) * std::get<1>(batched_shape(l)) > kAttentionGroups) {
                fail("the attention kernels support at most " + std::to_string(kAttentionGroups) +
                     " key/value head blocks per layer");
            }
        }
        // The batched kernel holds 16 query rows (8 at 512 wide): a threadgroup takes
        // as many of a kv head's query heads as fit (several threadgroups per kv head
        // when the group is larger) and as many tokens as fill the rows; the small
        // kernel takes 8 / (head size / 128) heads per threadgroup. Each threadgroup
        // scores its 16 rows over the whole context, so a batch's attention is
        // dispatched in token chunks of at most kAttentionGroups threadgroups and
        // the scores buffer is sized for one dispatch: 16 x context x 6 bytes per
        // threadgroup (float scores, half probabilities), 200 MB at 8192 tokens.
        scores = make(kAttentionGroups * 16 * max_context * 6);
        // Partials: kSmallBatch tokens x heads x splits, each head_dim + 2 floats.
        partial = make(kSmallBatch * c.head_count * ((max_context + kSmallChunk - 1) / kSmallChunk) * (c.head_dim + 2) *
                       4);
        logits = make(Engine::kMaxScoredTokens * c.vocab_size * 4);
        // One K/V region per layer that has its own cache, sized by that layer's head size.
        std::size_t cache = 0;
        for (std::size_t l = 0; l < layers.size(); ++l) {
            if (layers[l].own_kv) {
                layers[l].cache_offset = cache;
                cache += std::size_t{c.kv_head_count_of(l)} * max_context * c.head_dim_of(l) * 2;  // halves
            }
        }
        for (std::size_t l = 0; l < layers.size(); ++l) {
            if (!layers[l].own_kv && !c.layer_is_conv(l)) {
                layers[l].cache_offset = layers[c.kv_layer_of(l)].cache_offset;
            }
        }
        k_cache = make(cache);
        v_cache = make(cache);
        // The attention kernel multiplies whole 8-position blocks, so cache rows past
        // the sequence are read (with zero weights): they must hold finite values.
        std::memset(k_cache.contents, 0, cache);
        std::memset(v_cache.contents, 0, cache);
    }

    // ---- encoding helpers ----

    // A missing (nil) buffer is not bound: it fills a slot the kernel does
    // not read in this dispatch (an optional input), and binding nil would
    // only displace the placeholder `use` puts there under validation.
    static void set(id<MTLComputeCommandEncoder> enc, const Buf& b, NSUInteger index) {
        if (b.buffer != nil) {
            [enc setBuffer:b.buffer offset:b.offset atIndex:index];
        }
    }
    static void set(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> b, NSUInteger index) {
        if (b != nil) {
            [enc setBuffer:b offset:0 atIndex:index];
        }
    }
    template <typename T>
    static void bytes(id<MTLComputeCommandEncoder> enc, const T& v, NSUInteger index) {
        [enc setBytes:&v length:sizeof(T) atIndex:index];
    }
    static void groups(id<MTLComputeCommandEncoder> enc, NSUInteger count, NSUInteger size) {
        if (count == 0) {
            return;  // nothing to do (an empty grid is invalid)
        }
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(size, 1, 1)];
    }

    // An activation matrix: the float rows, and the half copy the tiled
    // matmul reads (written by whichever kernel produced the activation).
    struct Act {
        id<MTLBuffer> f = nil;
        id<MTLBuffer> h = nil;
    };

    bool tiled(std::size_t n) const { return tiles_fit && n > kSmallBatch; }

    id<MTLComputePipelineState> tile_for(WeightFormat f) const {
        switch (f) {
            case WeightFormat::TQ2_0:
                return matmul_mm_tq2;
            case WeightFormat::Q4_K:
                return matmul_mm_q4k;
            case WeightFormat::Q5_K:
                return matmul_mm_q5k;
            case WeightFormat::Q6_K:
                return matmul_mm_q6k;
            case WeightFormat::Q4_1:
                return matmul_mm_q41;
            case WeightFormat::Q5_0:
                return matmul_mm_q50;
            case WeightFormat::Q8_0:
                return matmul_mm_q80;
            default:
                return matmul_mm;
        }
    }
    id<MTLComputePipelineState> gemv_for(WeightFormat f) const {
        switch (f) {
            case WeightFormat::TQ2_0:
                return matmul_tq2;
            case WeightFormat::Q4_K:
            case WeightFormat::Q5_K:
            case WeightFormat::Q6_K:
            case WeightFormat::Q4_1:
            case WeightFormat::Q5_0:
            case WeightFormat::Q8_0:
                return matmul_kq;
            default:
                return matmul;
        }
    }

    // In a batch the norm writes the half copy the tiled matmuls read; with
    // `force_float` it writes the float rows instead (for a gemv that reads them).
    void encode_norm(id<MTLBuffer> in, const Buf& w, Act out, std::size_t rows, std::size_t dim,
                     NSUInteger in_offset = 0, NSUInteger out_offset = 0, bool force_float = false) {
        use(rms_norm);
        [enc setBuffer:in offset:in_offset atIndex:0];
        set(enc, w, 1);
        [enc setBuffer:out.f offset:out_offset atIndex:2];
        const NormParams p{static_cast<uint32_t>(dim),
                           model.config().rms_epsilon,
                           tiled(rows) && !force_float ? 1u : 0u,
                           0,
                           0,
                           1.0f,
                           0};
        bytes(enc, p, 3);
        [enc setBuffer:out.h offset:out_offset / 2 atIndex:4];
        [enc setBuffer:out.f offset:0 atIndex:5];
        set(enc, w, 6);
        groups(enc, rows, 256);
    }

    // residual += rms_norm(in) * w (Gemma's post-norms), and when `next` is
    // given, out = rms_norm(residual) * next in the same pass (the following
    // pre-norm).
    void encode_norm_add(id<MTLBuffer> in, const Buf& w, id<MTLBuffer> residual, std::size_t rows, std::size_t dim,
                         const Buf* next = nullptr, Act out = Act{nil, nil}, float out_scale = 1.0f,
                         id<MTLBuffer> residual_h = nil) {
        use(rms_norm);
        set(enc, in, 0);
        set(enc, w, 1);
        set(enc, next != nullptr ? out.f : in, 2);
        const NormParams p{static_cast<uint32_t>(dim),
                           model.config().rms_epsilon,
                           next != nullptr && tiled(rows) ? 1u : 0u,
                           1,
                           next != nullptr ? 1u : 0u,
                           out_scale,
                           residual_h != nil && tiled(rows) ? 1u : 0u};
        bytes(enc, p, 3);
        set(enc, next != nullptr && out.h != nil ? out.h : in, 4);
        set(enc, residual, 5);
        set(enc, next != nullptr ? *next : w, 6);
        set(enc, residual_h != nil ? residual_h : in, 7);
        groups(enc, rows, 256);
    }

    struct Target {
        const Buf* w;
        std::size_t rows;
        Act out;
    };

    // Multiplies up to three matrices (same column count) by the same `n`
    // input rows, with `mode` applied to the result (aux is its other
    // operand). Few rows: one fused gemv dispatch. Many: the tiled
    // simdgroup-matrix multiply per matrix. The result's half copy is written
    // when the target has one.
    // gate and up projections with the activation applied: out = f(gate) * up.
    // The gemv pairs the rows in one dispatch; the tiled path runs gate, then
    // up with the epilogue reading it.
    void encode_gated(const Buf& gate_w, const Buf& up_w, std::size_t rows, std::size_t cols, Act in, std::size_t n,
                      Mode mode, Act out) {
        if (tiled(n) || gate_w.format != up_w.format) {
            encode_matmul({Target{&gate_w, rows, Act{out.f, nil}}}, cols, in, n);
            encode_matmul({Target{&up_w, rows, out}}, cols, in, n, mode, out.f);
            return;
        }
        const bool ternary = gate_w.format == WeightFormat::TQ2_0;
        use(gemv_for(gate_w.format));
        set(enc, gate_w, 0);
        set(enc, up_w, 1);
        set(enc, up_w, 2);
        set(enc, in.f, 3);
        for (NSUInteger i = 4; i < 7; ++i) {
            set(enc, out.f, i);
        }
        const uint32_t fid = kquant_format_id(gate_w.format);
        const uint32_t tb = kquant_token_block(n);
        const GemvParams p{{static_cast<uint32_t>(rows), 0, 0},
                           static_cast<uint32_t>(cols),
                           static_cast<uint32_t>(n),
                           mode,
                           1,
                           {fid, fid, fid},
                           (cols / 32) % 32 != 0 ? 1u : 0u,
                           0,
                           tb,
                           rows * (n / tb) < kSplitBelow ? 1u : 0u};
        bytes(enc, p, 7);
        set(enc, in.f, 8);
        // Ternary and Q4_0: groups of (rows per simdgroup / 2) rows of both matrices, 2 simdgroups per threadgroup.
        if (ternary) {
            groups(enc, ((rows + kTernaryRows / 2 - 1) / (kTernaryRows / 2) * n + 1) / 2, 64);
        } else if (gate_w.format == WeightFormat::Q4_0) {
            groups(enc, ((rows + 1) / 2 * n + 1) / 2, 64);
        } else {
            groups(enc, kquant_groups(rows * (n / tb)), 128);
        }
    }

    id<MTLComputePipelineState> embed_for(WeightFormat f) const {
        switch (f) {
            case WeightFormat::Q4_K:
                return embed_q4k;
            case WeightFormat::Q5_K:
                return embed_q5k;
            case WeightFormat::Q6_K:
                return embed_q6k;
            case WeightFormat::Q4_1:
                return embed_q41;
            case WeightFormat::Q5_0:
                return embed_q50;
            case WeightFormat::Q8_0:
                return embed_q80;
            default:
                return embed;
        }
    }

    // `aux` is the epilogue's second operand (a residual or a gate), read at `aux_offset` bytes.
    void encode_matmul(std::initializer_list<Target> targets, std::size_t cols, Act in, std::size_t n,
                       Mode mode = kStore, id<MTLBuffer> aux = nil, std::size_t aux_offset = 0,
                       bool force_gemv = false) {
        if (tiled(n) && !force_gemv) {
            for (const Target& t : targets) {
                use(tile_for(t.w->format));
                set(enc, *t.w, 0);
                set(enc, in.h, 1);
                set(enc, t.out.f, 2);
                const MatmulParams p{static_cast<uint32_t>(t.rows), static_cast<uint32_t>(cols),
                                     static_cast<uint32_t>(n),      mode,
                                     t.out.h != nil ? 1u : 0u,      0};
                bytes(enc, p, 3);
                [enc setBuffer:aux != nil ? aux : t.out.f offset:aux_offset atIndex:4];
                set(enc, t.out.h != nil ? t.out.h : in.h, 5);
                [enc dispatchThreadgroups:MTLSizeMake(t.rows / 64, (n + 63) / 64, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        // One dispatch per kernel: the K-quant kernel takes a format per matrix
        // (a Q4_K_M file mixes Q4_K and Q6_K in a layer), the others one format.
        const WeightFormat format = targets.begin()->w->format;
        bool mixed = false;
        for (const Target& t : targets) {
            mixed |= gemv_for(t.w->format) != gemv_for(format);
        }
        if (mixed) {
            for (const Target& t : targets) {
                encode_matmul({t}, cols, in, n, mode, aux, aux_offset);
            }
            return;
        }
        const bool ternary = format == WeightFormat::TQ2_0;
        const uint32_t tb = kquant_token_block(n);
        if (targets.size() == 1 && short_rows(format, cols)) {
            const Target& t = *targets.begin();
            encode_short(*t.w, t.rows, cols, in.f, n, t.out.f, mode, aux != nil ? aux : t.out.f, aux_offset, tb, 0,
                         nil);
            return;
        }
        use(gemv_for(format));
        GemvParams p{{0, 0, 0},
                     static_cast<uint32_t>(cols),
                     static_cast<uint32_t>(n),
                     mode,
                     0,
                     {0, 0, 0},
                     (cols / 32) % 32 != 0 ? 1u : 0u,
                     0,
                     tb,
                     0};
        const bool q4 = format == WeightFormat::Q4_0;
        std::size_t pairs = 0, i = 0;  // row groups: kTernaryRows for TQ2_0, 4 for Q4_0, pairs for the K-quants
        for (const Target& t : targets) {
            set(enc, *t.w, i);
            set(enc, t.out.f, 4 + i);
            p.rows[i] = static_cast<uint32_t>(t.rows);
            p.formats[i] = kquant_format_id(t.w->format);
            pairs += ternary ? (t.rows + kTernaryRows - 1) / kTernaryRows : q4 ? (t.rows + 3) / 4 : (t.rows + 1) / 2;
            ++i;
        }
        for (; i < 3; ++i) {  // unused slots: bind something valid
            set(enc, *targets.begin()->w, i);
            set(enc, targets.begin()->out.f, 4 + i);
        }
        set(enc, in.f, 3);
        p.split = !ternary && !q4 && pairs * (n / tb) < kSplitBelow ? 1u : 0u;
        bytes(enc, p, 7);
        [enc setBuffer:aux != nil ? aux : in.f offset:aux_offset atIndex:8];
        if (ternary || q4) {
            groups(enc, (pairs * n + 1) / 2, 64);
        } else {
            groups(enc, kquant_groups(pairs * (n / tb)), 128);
        }
    }

    // matmul_short's case: a K-quant or Q8_0 matrix with 8 or 16 sub-blocks per row.
    static bool short_rows(WeightFormat f, std::size_t cols) {
        return kquant_format_id(f) != 0 && (cols == 256 || cols == 512);
    }
    // One matrix's gemv on matmul_short: out (n x rows) = w x, the epilogue's operand
    // aux (at aux_offset bytes); with expert_bytes, row t of x uses expert ids[t] (tb 1).
    void encode_short(const Buf& w, std::size_t rows, std::size_t cols, id<MTLBuffer> in, std::size_t n,
                      id<MTLBuffer> out, Mode mode, id<MTLBuffer> aux, std::size_t aux_offset, uint32_t tb,
                      uint32_t expert_bytes, id<MTLBuffer> ids) {
        const uint32_t fid = kquant_format_id(w.format);
        const GemvParams p{{static_cast<uint32_t>(rows), 0, 0},
                           static_cast<uint32_t>(cols),
                           static_cast<uint32_t>(n),
                           mode,
                           0,
                           {fid, fid, fid},
                           0,
                           expert_bytes,
                           tb,
                           0};
        use(matmul_short);
        set(enc, w, 0);
        set(enc, in, 3);
        set(enc, out, 4);
        bytes(enc, p, 7);
        [enc setBuffer:aux offset:aux_offset atIndex:8];
        set(enc, ids != nil ? ids : out, 9);
        const std::size_t per = 32 / (cols / 32);
        groups(enc, ((rows + per - 1) / per * (n / tb) + 3) / 4, 128);
    }

    // ---- the forward pass ----

    // With BRISK_GPU_PROFILE set, each kernel class is committed and timed
    // separately (slower overall; for finding what to tune).
    const bool profiling = std::getenv("BRISK_GPU_PROFILE") != nullptr;
    const bool timing = std::getenv("BRISK_GPU_TIME") != nullptr;  // GPU vs wall time per batch
    std::map<std::string, double> profile;

    // The batch's command buffer and encoder.
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;

    // Under Metal's API validation (MTL_DEBUG_LAYER=1) every buffer a kernel
    // declares must be bound, with access matching the declaration. Kernels
    // declare optional buffers (a fused residual, a half copy, a second
    // weight) that a dispatch binds only when its parameters enable them and
    // never reads otherwise; and bindings last across an encoder's
    // dispatches, so an unused slot can still hold an earlier kernel's
    // constant bytes. So when validating, `use` first rebinds every slot to a
    // small placeholder, which the dispatch's own bindings then replace.
    // Without validation it only sets the pipeline.
    const bool validating = [] {
        const char* v = std::getenv("MTL_DEBUG_LAYER");
        return v != nullptr && *v != '\0' && std::string_view(v) != "0";
    }();
    id<MTLBuffer> placeholder = nil;  // allocated when validating

    void use(id<MTLComputePipelineState> pipeline) {
        [enc setComputePipelineState:pipeline];
        if (!validating) {
            return;
        }
        constexpr NSUInteger kSlots = 16;  // the kernels use buffer indices up to 12
        id<MTLBuffer> buffers[kSlots];
        NSUInteger offsets[kSlots];
        for (NSUInteger i = 0; i < kSlots; ++i) {
            buffers[i] = placeholder;
            offsets[i] = 0;
        }
        [enc setBuffers:buffers offsets:offsets withRange:NSMakeRange(0, kSlots)];
    }

    // In profile mode, ends the current command buffer, waits, and charges its time to `name`.
    void checkpoint(const char* name) {
        if (!profiling) {
            return;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        profile[name] += cb.GPUEndTime - cb.GPUStartTime;
        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoder];
    }

    // A Gated DeltaNet layer's token mixer (Qwen3.5, Qwen4) for the batch, from
    // normed (float, and half in a batch) to attended (float and half): the
    // q|k|v, gate, alpha and beta projections; the conv (and the ring for the
    // next batch); the per-head recurrence with its gated norm.
    void encode_deltanet(std::size_t l, std::size_t n) {
        const ModelConfig& c = model.config();
        const Layer& g = layers[l];
        const std::size_t embd = c.embedding_dim, qkv_dim = c.ssm_qkv_dim();
        const std::size_t heads = c.ssm_v_heads, dim = c.ssm_state;
        const Act normed_a{normed, normed_h};
        encode_matmul(
                {Target{&g.ssm_qkv, qkv_dim, Act{qkv_buf, nil}}, Target{&g.ssm_gate, c.ssm_inner, Act{z_buf, nil}}},
                embd, normed_a, n);
        encode_matmul(
                {Target{&g.ssm_alpha, heads, Act{alpha_buf, nil}}, Target{&g.ssm_beta, heads, Act{beta_buf, nil}}},
                embd, normed_a, n, kStore, nil, 0, true);  // 16 rows: no tile
        checkpoint("matmul");
        const uint32_t snap_from = static_cast<uint32_t>(n - std::min(n, kSnapshotSteps));
        const GdnConvParams cp{static_cast<uint32_t>(n), static_cast<uint32_t>(qkv_dim), c.ssm_conv, snap_from};
        use(gdn_conv);
        set(enc, qkv_buf, 0);
        set(enc, g.ssm_conv_w, 1);
        set(enc, g.ssm_ring, 2);
        set(enc, qkv_conv, 3);
        bytes(enc, cp, 4);
        [enc dispatchThreads:MTLSizeMake(n * qkv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        use(gdn_ring);
        set(enc, qkv_buf, 0);
        set(enc, g.ssm_ring, 1);
        set(enc, g.ssm_ring_next, 2);
        set(enc, g.ssm_ring_snap, 3);
        bytes(enc, cp, 4);
        [enc dispatchThreads:MTLSizeMake((c.ssm_conv - 1) * qkv_dim * (1 + n - snap_from), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        const GdnStepParams sp{static_cast<uint32_t>(n),
                               static_cast<uint32_t>(qkv_dim),
                               c.ssm_inner,
                               static_cast<uint32_t>(heads),
                               static_cast<uint32_t>(dim),
                               static_cast<uint32_t>(std::size_t{c.ssm_k_heads} * dim),
                               static_cast<uint32_t>(2 * std::size_t{c.ssm_k_heads} * dim),
                               c.rms_epsilon,
                               1.0f / std::sqrt(static_cast<float>(dim)),
                               c.ssm_k_heads,
                               c.ssm_sigmoid_gate ? 1u : 0u,
                               snap_from,
                               n > kSmallBatch ? 1u : 0u};
        if (dim == 128) {
            // Columns in parallel: for a batch q/k normalised and the gates computed first (a
            // few tokens: in the scan), the scan, the gated norm.
            if (sp.prepared != 0) {
                use(gdn_prep);
                set(enc, qkv_conv, 0);
                set(enc, alpha_buf, 1);
                set(enc, beta_buf, 2);
                set(enc, g.ssm_a, 3);
                set(enc, g.ssm_dt, 4);
                bytes(enc, sp, 5);
                groups(enc, (n * c.ssm_k_heads * 2 + (n * heads + 31) / 32 + 3) / 4, 128);
            }
            use(gdn_scan);
            set(enc, qkv_conv, 0);
            set(enc, alpha_buf, 1);
            set(enc, beta_buf, 2);
            set(enc, g.ssm_state, 3);
            set(enc, g.ssm_state_snap, 4);
            set(enc, attended, 5);
            bytes(enc, sp, 6);
            set(enc, g.ssm_a, 7);
            set(enc, g.ssm_dt, 8);
            groups(enc, heads * dim / 4, 128);
            use(gdn_norm);
            set(enc, attended, 0);
            set(enc, attended_h, 1);
            set(enc, z_buf, 2);
            set(enc, g.ssm_norm, 3);
            bytes(enc, sp, 4);
            groups(enc, n * heads, dim);
            checkpoint("attention");
            return;
        }
        use(gdn_step);
        set(enc, qkv_conv, 0);
        set(enc, z_buf, 1);
        set(enc, alpha_buf, 2);
        set(enc, beta_buf, 3);
        set(enc, g.ssm_a, 4);
        set(enc, g.ssm_dt, 5);
        set(enc, g.ssm_norm, 6);
        set(enc, g.ssm_state, 7);
        set(enc, g.ssm_state_snap, 8);
        set(enc, attended, 9);
        set(enc, attended_h, 10);
        bytes(enc, sp, 11);
        [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
        checkpoint("attention");
    }

    // Qwen4's sparse attention indexer for attention layer l's batch (from
    // normed): the raw keys into the layer's cache, the pooled keys of the
    // blocks the batch completes, and, when a token of the batch sees more
    // complete blocks than the budget, each such token's mask row. Returns the
    // budget in blocks for the attention kernels, or 0 when the batch's
    // attention is dense.
    uint32_t encode_indexer(std::size_t l, std::size_t n) {
        const ModelConfig& c = model.config();
        const Layer& g = layers[l];
        if (g.index_k.buffer == nil) {
            return 0;
        }
        const Act normed_a{normed, normed_h};
        const std::size_t dim = c.indexer_dim, block = c.qsa_block, budget = c.qsa_budget / c.qsa_block;
        const QsaParams qp{static_cast<uint32_t>(n),
                           static_cast<uint32_t>(position),
                           c.indexer_dim,
                           c.indexer_heads,
                           c.qsa_block,
                           static_cast<uint32_t>(budget),
                           static_cast<uint32_t>(std::min<std::size_t>(c.rope_dim_of(), dim)),
                           static_cast<uint32_t>(mask_stride),
                           c.rms_epsilon,
                           c.rope_base,
                           1.0f / std::sqrt(static_cast<float>(dim))};
        encode_matmul({Target{&g.index_k, dim, Act{idx_k, nil}}}, c.embedding_dim, normed_a, n);
        use(k4.qsa_store);
        set(enc, idx_k, 0);
        set(enc, g.index_raw, 1);
        bytes(enc, qp, 2);
        dispatch(n * dim);
        const std::size_t first_block = position / block, end_block = (position + n) / block;
        if (end_block > first_block) {
            use(k4.qsa_pool);
            set(enc, g.index_raw, 0);
            set(enc, g.index_pooled, 1);
            set(enc, g.index_k_norm, 2);
            bytes(enc, qp, 3);
            groups(enc, end_block - first_block, dim);
        }
        if (end_block <= budget) {
            return 0;  // no token of the batch sees more complete blocks than the budget
        }
        encode_matmul({Target{&g.index_q, std::size_t{c.indexer_heads} * dim, Act{idx_q, nil}}}, c.embedding_dim,
                      normed_a, n);
        use(k4.qsa_select);
        set(enc, idx_q, 0);
        set(enc, g.index_pooled, 1);
        set(enc, g.index_q_norm, 2);
        set(enc, qsa_scores, 3);
        set(enc, qsa_mask, 4);
        bytes(enc, qp, 5);
        groups(enc, n, 256);
        checkpoint("indexer");
        return static_cast<uint32_t>(budget);
    }

    // An attention layer's token mixer for the batch, from normed (float, and
    // half in a batch) to attended (float, and half in a batch): the q, k, v
    // projections, per-head norms, RoPE and the cache write, the attention, and
    // BitNet's sub-norm or Qwen3.5's output gate.
    void encode_attention(std::size_t l, std::size_t n) {
        const ModelConfig& c = model.config();
        const Layer& g = layers[l];
        const bool bitnet = c.architecture == Architecture::BitNet;
        const std::size_t embd = c.embedding_dim;
        const Act normed_a{normed, normed_h}, attended_a{attended, attended_h};
        const Act q_a{q, nil}, k_a{k_stage, nil}, v_a{v_stage, nil};
        const std::size_t head_dim = c.head_dim_of(l);
        const std::size_t kv_head_count = c.kv_head_count_of(l);
        const std::size_t qdim = std::size_t{c.head_count} * head_dim, kvdim = kv_head_count * head_dim;
        const std::size_t cache_layer = g.cache_offset;
        const int kind = c.head_dim_of(l) == c.head_dim ? 0 : 1;  // attention pipelines by head size
        const auto [block_tokens_l, batched_head_blocks, batched_heads] = batched_shape(l);
        if (c.attention_gate) {
            // Qwen3.5: the query projection's rows alternate a head's query and its gate.
            encode_matmul({Target{&g.q, 2 * qdim, Act{qgate, nil}}, Target{&g.k, kvdim, k_a}, Target{&g.v, kvdim, v_a}},
                          embd, normed_a, n);
            const GateParams gp{static_cast<uint32_t>(n), c.head_count, static_cast<uint32_t>(head_dim)};
            use(split_qgate);
            set(enc, qgate, 0);
            set(enc, q, 1);
            set(enc, agate, 2);
            bytes(enc, gp, 3);
            [enc dispatchThreads:MTLSizeMake(n * qdim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (g.own_kv) {
            encode_matmul({Target{&g.q, qdim, q_a}, Target{&g.k, kvdim, k_a}, Target{&g.v, kvdim, v_a}}, embd, normed_a,
                          n);
        } else {
            encode_matmul({Target{&g.q, qdim, q_a}}, embd, normed_a, n);
        }
        checkpoint("matmul");

        use(rope);
        set(enc, q, 0);
        set(enc, k_stage, 1);
        set(enc, v_stage, 2);
        set(enc, g.q_norm.buffer != nil ? g.q_norm : g.attn_norm, 3);  // unused when has_qk_norm is 0
        set(enc, g.k_norm.buffer != nil ? g.k_norm : g.attn_norm, 4);
        [enc setBuffer:k_cache offset:cache_layer atIndex:5];
        [enc setBuffer:v_cache offset:cache_layer atIndex:6];
        const bool slides = c.layer_slides(l);
        // The per-frequency factors apply to the global layers only.
        const RopeParams rp{static_cast<uint32_t>(n),
                            static_cast<uint32_t>(position),
                            c.head_count,
                            static_cast<uint32_t>(kv_head_count),
                            static_cast<uint32_t>(head_dim),
                            static_cast<uint32_t>(max_context),
                            c.rms_epsilon,
                            slides ? c.rope_base_local : c.rope_base,
                            slides ? 1.0f : c.rope_scale,
                            g.q_norm.buffer != nil ? 1u : 0u,
                            c.rope_neox ? 1u : 0u,
                            g.q_bias.buffer != nil ? 1u : 0u,
                            rope_factors.buffer != nil && !slides ? 1u : 0u,
                            g.own_kv ? 1u : 0u,
                            c.value_norm ? 1u : 0u,
                            static_cast<uint32_t>(!c.layer_has_rope(l) ? 0
                                                  : slides ? head_dim
                                                           : std::min<std::size_t>(c.rope_dim_of(), head_dim)),
                            c.rope_attn_factor};
        bytes(enc, rp, 7);
        set(enc, g.q_bias.buffer != nil ? g.q_bias : g.attn_norm, 8);  // unused when has_bias is 0
        set(enc, g.k_bias.buffer != nil ? g.k_bias : g.attn_norm, 9);
        set(enc, g.v_bias.buffer != nil ? g.v_bias : g.attn_norm, 10);
        set(enc, rope_factors.buffer != nil ? rope_factors : g.attn_norm, 11);
        set(enc, v_stage, 12);
        groups(enc, (n * (c.head_count + (g.own_kv ? kv_head_count : 0)) + 3) / 4, 128);
        checkpoint("rope");

        // A small batch has too few (token, head) items to fill the GPU, so
        // the small kernel spreads each one's positions over splits of
        // kSmallChunk that a second kernel merges. Batches use the tiled kernel.
        const std::size_t visible = position + n;
        const bool small = n <= kSmallBatch;
        uint32_t splits = 1, chunk = static_cast<uint32_t>((max_context + 7) / 8 * 8);
        if (small) {
            splits = static_cast<uint32_t>((visible + kSmallChunk - 1) / kSmallChunk);
            chunk = static_cast<uint32_t>(kSmallChunk);
        }
        // BitNet normalises the attention output first, which rewrites the half copy.
        const std::size_t group = c.head_count / kv_head_count;
        const std::size_t max_group = 8 / (head_dim > 256   ? 4
                                           : head_dim > 128 ? 2
                                                            : 1);  // heads per small-kernel threadgroup
        const std::size_t head_blocks = small ? (group + max_group - 1) / max_group : batched_head_blocks;
        const uint32_t qsa_blocks = encode_indexer(l, n);
        const AttentionParams ap{
                static_cast<uint32_t>(n),
                static_cast<uint32_t>(position),
                c.head_count,
                static_cast<uint32_t>(kv_head_count),
                static_cast<uint32_t>(head_dim),
                static_cast<uint32_t>(max_context),
                c.attention_scale != 0.0f ? c.attention_scale : 1.0f / std::sqrt(static_cast<float>(head_dim)),
                tiled(n) && !bitnet ? 1u : 0u,
                splits,
                chunk,
                static_cast<uint32_t>(block_tokens_l),
                slides ? c.sliding_window : 0u,
                static_cast<uint32_t>(head_blocks),
                static_cast<uint32_t>(batched_heads),
                qsa_blocks,
                c.qsa_block,
                static_cast<uint32_t>(mask_stride)};
        if (small) {
            use(attention_small_by_kind[kind]);
            set(enc, q, 0);
            [enc setBuffer:k_cache offset:cache_layer atIndex:1];
            [enc setBuffer:v_cache offset:cache_layer atIndex:2];
            set(enc, partial, 3);
            bytes(enc, ap, 4);
            set(enc, qsa_mask != nil ? qsa_mask : partial, 5);
            groups(enc, n * kv_head_count * head_blocks * splits, 128);
        } else {
            // Token chunks of at most kAttentionGroups threadgroups, each reusing the scores buffer.
            const std::size_t per_block = kv_head_count * head_blocks;
            const std::size_t chunk_tokens = std::max<std::size_t>(1, kAttentionGroups / per_block) * block_tokens_l;
            for (std::size_t t0 = 0; t0 < n; t0 += chunk_tokens) {
                const std::size_t chunk_n = std::min(chunk_tokens, n - t0);
                AttentionParams cp = ap;
                cp.n = static_cast<uint32_t>(chunk_n);
                cp.position0 = static_cast<uint32_t>(position + t0);
                use(attention_by_kind[kind]);
                [enc setBuffer:q offset:t0 * qdim * 4 atIndex:0];
                [enc setBuffer:k_cache offset:cache_layer atIndex:1];
                [enc setBuffer:v_cache offset:cache_layer atIndex:2];
                [enc setBuffer:attended offset:t0 * qdim * 4 atIndex:3];
                set(enc, scores, 4);
                bytes(enc, cp, 5);
                [enc setBuffer:attended_h offset:t0 * qdim * 2 atIndex:6];
                if (qsa_mask != nil) {
                    [enc setBuffer:qsa_mask offset:t0 * mask_stride atIndex:7];
                } else {
                    set(enc, scores, 7);
                }
                groups(enc, ((chunk_n + block_tokens_l - 1) / block_tokens_l) * per_block, 128);
            }
        }
        if (small) {
            use(attention_combine);
            set(enc, partial, 0);
            set(enc, attended, 1);
            bytes(enc, ap, 2);
            set(enc, attended_h, 3);
            groups(enc, (n * c.head_count + 3) / 4, 128);
        }
        checkpoint("attention");

        if (bitnet) {
            encode_norm(attended, g.attn_sub_norm, attended_a, n, qdim);
        }
        if (c.attention_gate) {
            const uint32_t count = static_cast<uint32_t>(n * qdim);
            use(sigmoid_mul);
            set(enc, attended, 0);
            set(enc, agate, 1);
            set(enc, attended_h, 2);
            bytes(enc, count, 3);
            [enc dispatchThreads:MTLSizeMake(n * qdim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // ---- Qwen4 ----

    HcParams hc_params(std::size_t n) const {
        const ModelConfig& c = model.config();
        return {static_cast<uint32_t>(n),
                c.embedding_dim,
                c.hc_count,
                0,
                c.rms_epsilon,
                1.0f / static_cast<float>(c.hc_count)};
    }
    void dispatch(std::size_t threads) {
        if (threads == 0) {
            return;  // nothing to do (Qwen4's n-gram ring with a one-tap conv keeps no rows)
        }
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // A hyper-connection mixer over the batch's streams (hidden) into normed,
    // float and half; the inject values go to hc_inject when the mixer has
    // them. With `last_only` the merged output is the last token's, in row 0.
    void encode_mixer(const Mixer& m, std::size_t n, bool last_only = false) {
        const ModelConfig& c = model.config();
        const std::size_t streams = c.hc_count, residual = c.residual_dim(), rank = c.hc_rank;
        const Act xn{hc_xn, hc_xn_h};
        HcParams hp = hc_params(n);
        use(k4.hc_norm);
        set(enc, hidden, 0);
        set(enc, m.norm, 1);
        set(enc, hc_xn, 2);
        set(enc, hc_xn_h, 3);
        bytes(enc, hp, 4);
        groups(enc, n * streams, 256);
        if (m.inject.buffer != nil && !tiled(n)) {  // a few tokens: down and inject in one gemv dispatch
            encode_matmul({Target{&m.down, rank, Act{hc_low, nil}}, Target{&m.inject, streams, Act{hc_inject, nil}}},
                          residual, xn, n);
        } else {
            encode_matmul({Target{&m.down, rank, Act{hc_low, nil}}}, residual, xn, n);
            if (m.inject.buffer != nil) {  // a few rows: the gemv
                encode_matmul({Target{&m.inject, streams, Act{hc_inject, nil}}}, residual, xn, n, kStore, nil, 0, true);
            }
        }
        hp.dim = static_cast<uint32_t>(rank);
        use(k4.hc_low);
        set(enc, hc_low, 0);
        set(enc, hc_low_h, 1);
        bytes(enc, hp, 2);
        dispatch(n * rank);
        encode_matmul({Target{&m.up, residual, Act{hc_gate, nil}}}, rank, Act{hc_low, hc_low_h}, n);
        hp = hc_params(last_only ? 1 : n);
        hp.first = last_only ? static_cast<uint32_t>(n - 1) : 0;
        use(k4.hc_merge);
        set(enc, hc_xn, 0);
        set(enc, hc_gate, 1);
        set(enc, normed, 2);
        set(enc, normed_h, 3);
        bytes(enc, hp, 4);
        dispatch((last_only ? 1 : n) * c.embedding_dim);
    }

    // Every stream of hidden += 2 sigmoid(inject / streams) * proj.
    void encode_combine(std::size_t n) {
        use(k4.hc_combine);
        set(enc, hidden, 0);
        set(enc, hc_inject, 1);
        set(enc, proj, 2);
        bytes(enc, hc_params(n), 3);
        dispatch(n * model.config().residual_dim());
    }

    // A multiply by one matrix of each assignment's expert (a stack `stride`
    // bytes apart), the n_assign rows of `in` sorted by expert (moe_group's
    // order). With `up`, w is the gate stack and the result is silu(gate) *
    // up. Few rows: the gemv, each row picking its expert; a batch: the
    // grouped tile over moe_group's tiles.
    void encode_experts(const Buf& w, uint32_t stride, const Buf* up, uint32_t up_stride, std::size_t rows,
                        std::size_t cols, Act in, std::size_t n_tokens, Act out) {
        const ModelConfig& c = model.config();
        const std::size_t n_assign = n_tokens * c.expert_used;
        if (tiled(n_tokens)) {
            // moe_group's tiles: at most kExpertTile rows of one expert each.
            const std::size_t max_tiles =
                    (n_assign + kExpertTile - 1) / kExpertTile + std::min<std::size_t>(c.expert_count, n_assign);
            auto tile = [&](const Buf& m, uint32_t m_stride, Mode mode, Act o) {
                use(grouped_tile(m.format));
                set(enc, m, 0);
                set(enc, in.h, 1);
                set(enc, o.f, 2);
                const MatmulParams p{static_cast<uint32_t>(rows),
                                     static_cast<uint32_t>(cols),
                                     static_cast<uint32_t>(n_assign),
                                     mode,
                                     o.h != nil ? 1u : 0u,
                                     m_stride};
                bytes(enc, p, 3);
                set(enc, out.f, 4);  // the epilogue's operand: the gate's result
                set(enc, o.h != nil ? o.h : in.h, 5);
                set(enc, moe_tiles, 6);
                set(enc, moe_tile_count, 7);
                [enc dispatchThreadgroups:MTLSizeMake(rows / 64, max_tiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            if (up != nullptr) {
                tile(w, stride, kStore, Act{out.f, nil});
                tile(*up, up_stride, kSiluMul, out);
            } else {
                tile(w, stride, kStore, out);
            }
            return;
        }
        if (up == nullptr && short_rows(w.format, cols)) {
            encode_short(w, rows, cols, in.f, n_assign, out.f, kStore, out.f, 0, 1, stride, moe_expert);
            return;
        }
        use(matmul_kq);
        set(enc, w, 0);
        set(enc, up != nullptr ? *up : w, 1);
        set(enc, w, 2);
        set(enc, in.f, 3);
        for (NSUInteger i = 4; i < 7; ++i) {
            set(enc, out.f, i);
        }
        const uint32_t fid = kquant_format_id(w.format);
        if (up != nullptr && (up->format != w.format || up_stride != stride)) {
            fail("the gate and up experts differ in format");
        }
        const GemvParams p{{static_cast<uint32_t>(rows), 0, 0},
                           static_cast<uint32_t>(cols),
                           static_cast<uint32_t>(n_assign),
                           up != nullptr ? kSiluMul : kStore,
                           up != nullptr ? 1u : 0u,
                           {fid, fid, fid},
                           0,
                           stride,
                           0,
                           0};
        bytes(enc, p, 7);
        set(enc, in.f, 8);
        set(enc, moe_expert, 9);
        const std::size_t pairs = up != nullptr ? rows : (rows + 1) / 2;
        groups(enc, (pairs * n_assign + 3) / 4, 128);
    }

    // The MoE for the batch, normed to proj: routing, the assignments grouped
    // by expert, the experts' SwiGLUs, the shared expert, the weighted sum.
    void encode_moe(const Layer& g, std::size_t n) {
        const ModelConfig& c = model.config();
        const std::size_t embd = c.embedding_dim, n_assign = n * c.expert_used;
        const Act normed_a{normed, normed_h}, gate_a{gate, gate_h};
        // A few tokens take the per-row gemv, which reads the assignments in their own order:
        // moe_route lays them out directly, with no sort or gather.
        const bool direct = !tiled(n);
        const MoeParams mp{static_cast<uint32_t>(n), c.expert_count, c.expert_used,
                           c.embedding_dim,          kExpertTile,    direct ? 1u : 0u};
        encode_matmul({Target{&g.router, c.expert_count, Act{router_out, nil}}}, embd, normed_a, n);
        use(k4.moe_route);
        set(enc, router_out, 0);
        set(enc, normed, 1);
        set(enc, g.shared_w, 2);
        set(enc, moe_choice, 3);
        set(enc, moe_weight, 4);
        set(enc, moe_shared, 5);
        bytes(enc, mp, 6);
        set(enc, moe_expert, 7);
        set(enc, moe_aweight, 8);
        set(enc, moe_slot, 9);
        set(enc, moe_x, 10);
        groups(enc, n, 256);
        if (!direct) {
            use(k4.moe_group);
            set(enc, moe_choice, 0);
            set(enc, moe_weight, 1);
            set(enc, moe_token, 2);
            set(enc, moe_aweight, 3);
            set(enc, moe_slot, 4);
            set(enc, moe_expert, 5);
            set(enc, moe_tiles, 6);
            set(enc, moe_tile_count, 7);
            bytes(enc, mp, 8);
            groups(enc, 1, 256);
            use(k4.moe_gather);
            set(enc, normed, 0);
            set(enc, moe_token, 1);
            set(enc, moe_x, 2);
            set(enc, moe_x_h, 3);
            bytes(enc, mp, 4);
            dispatch(n_assign * embd);
        }
        checkpoint("moe_route");
        encode_experts(g.gate_exps, g.gate_stride, &g.up_exps, g.up_stride, c.expert_ff, embd, Act{moe_x, moe_x_h}, n,
                       Act{moe_gate, moe_gate_h});
        encode_experts(g.down_exps, g.down_stride, nullptr, 0, embd, c.expert_ff, Act{moe_gate, moe_gate_h}, n,
                       Act{moe_out, nil});
        checkpoint("moe_experts");
        encode_gated(g.gate, g.up, c.shared_ff, embd, normed_a, n, kSiluMul, gate_a);
        encode_matmul({Target{&g.down, embd, Act{proj, nil}}}, c.shared_ff, gate_a, n);
        use(k4.moe_combine);
        set(enc, proj, 0);
        set(enc, moe_shared, 1);
        set(enc, moe_slot, 2);
        set(enc, moe_aweight, 3);
        set(enc, moe_out, 4);
        bytes(enc, mp, 5);
        dispatch(n * embd);
        checkpoint("moe_shared");
    }

    // The n-gram embedding's rows for the batch, looked up on the CPU into
    // ng_emb (float and half): per token, each n-gram of the token and the ones
    // before it (cut at an EOS or the sequence start, which read as EOS) hashes
    // to one table row per head of its order, as Session::forward_ngram does.
    void ngram_rows(std::size_t n) {
        const ModelConfig& c = model.config();
        const std::size_t embd = c.embedding_dim, dim = c.ngram_dim, size = c.ngram_size;
        const std::size_t per_gram = c.ngram_heads / (size - 1);
        const auto eos = static_cast<std::uint64_t>(c.ngram_eos);
        auto* out = static_cast<float*>(ng_emb.contents);
        auto* out_h = static_cast<std::uint16_t*>(ng_emb_h.contents);
        // Row h of token t (task t * heads + h).
        auto lookup = [&](std::size_t task) {
            const std::size_t t = task / c.ngram_heads, head = task % c.ngram_heads;
            const std::size_t pos = position + t;
            std::uint64_t context[8];
            context[0] = static_cast<std::uint64_t>(token_history[pos]);
            bool cut = false;
            for (std::size_t s = 1; s < size; ++s) {
                const bool missing = cut || pos < s || token_history[pos - s] < 0;
                cut = missing || static_cast<std::uint64_t>(token_history[pos - s]) == eos;
                context[s] = cut ? eos : static_cast<std::uint64_t>(token_history[pos - s]);
            }
            for (std::size_t g = 2; g <= size; ++g) {
                std::uint64_t mixed = context[0] * c.ngram_multipliers[0];
                for (std::size_t j = 1; j < g; ++j) {
                    mixed ^= context[j] * c.ngram_multipliers[j];
                }
                for (std::size_t slot = 0; slot < per_gram; ++slot) {
                    const std::size_t h = (g - 2) * per_gram + slot;
                    if (h != head) {
                        continue;
                    }
                    const std::size_t row = static_cast<std::size_t>(mixed % c.ngram_vocab[h] + c.ngram_offsets[h]);
                    float* o = out + t * embd + h * dim;
                    dequantize_iq4_nl(reinterpret_cast<const BlockQ4_0*>(model.ngram_row(row)), o, dim);
                    for (std::size_t i = 0; i < dim; ++i) {
                        out_h[t * embd + h * dim + i] = float_to_half(o[i]);
                    }
                }
            }
        };
        // The rows are scattered over a table larger than the page cache holds, so most
        // reads fault from disk: many threads keep many reads in flight (one thread waited
        // about 0.2 ms a row, 1.6 s for a 512-token batch). A task is one row of one token.
        constexpr std::size_t kThreads = 32;
        const std::size_t tasks = n * c.ngram_heads, workers = std::min(kThreads, tasks);
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t w = 0; w < workers; ++w) {
            threads.emplace_back([&, w] {
                for (std::size_t task = w; task < tasks; task += workers) {
                    lookup(task);
                }
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
    }

    // The n-gram hash embedding (its rows already in ng_emb), added to every stream of hidden.
    void encode_ngram(const Layer& g, std::size_t n) {
        const ModelConfig& c = model.config();
        const std::size_t embd = c.embedding_dim, residual = c.residual_dim(), streams = c.hc_count;
        encode_matmul(
                {Target{&g.ngram_key, residual, Act{ng_key, nil}}, Target{&g.ngram_value, embd, Act{ng_value, nil}}},
                embd, Act{ng_emb, ng_emb_h}, n);
        HcParams hp = hc_params(n);
        hp.inv = 1.0f / std::sqrt(static_cast<float>(embd));
        use(k4.ngram_gate);
        set(enc, ng_key, 0);
        set(enc, hidden, 1);
        set(enc, ng_value, 2);
        set(enc, g.ngram_norm_key, 3);
        set(enc, g.ngram_norm_query, 4);
        set(enc, g.ngram_norm_conv, 5);
        set(enc, ng_gated, 6);
        set(enc, ng_conv_in, 7);
        bytes(enc, hp, 8);
        groups(enc, n * streams, 256);
        const NgramConvParams cp{static_cast<uint32_t>(n), static_cast<uint32_t>(residual), c.ngram_conv, c.ngram_size};
        use(k4.ngram_conv);
        set(enc, hidden, 0);
        set(enc, ng_gated, 1);
        set(enc, ng_conv_in, 2);
        set(enc, ng_ring, 3);
        set(enc, g.ngram_conv, 4);
        bytes(enc, cp, 5);
        dispatch(n * residual);
        // The ring for the next batch and the snapshot from before the last token.
        const std::size_t keep = std::size_t{c.ngram_conv - 1} * c.ngram_size;
        const uint32_t snap_from = static_cast<uint32_t>(n - std::min(n, kSnapshotSteps));
        const GdnConvParams rp{static_cast<uint32_t>(n), static_cast<uint32_t>(residual),
                               static_cast<uint32_t>(keep + 1), snap_from};
        use(gdn_ring);
        set(enc, ng_conv_in, 0);
        set(enc, ng_ring, 1);
        set(enc, ng_ring_next, 2);
        set(enc, ng_ring_snap, 3);
        bytes(enc, rp, 4);
        dispatch(keep * residual * (1 + n - snap_from));
        checkpoint("ngram");
    }

    void encode_qwen4_layer(std::size_t l, std::size_t n) {
        const ModelConfig& c = model.config();
        const Layer& g = layers[l];
        const std::size_t embd = c.embedding_dim;
        if (c.has_ngram() && l == c.ngram_layer) {
            encode_ngram(g, n);
        }
        encode_mixer(g.hc_attn, n);
        checkpoint("mixer");
        if (g.ssm_state != nil) {
            encode_deltanet(l, n);
            encode_matmul({Target{&g.ssm_out, embd, Act{proj, nil}}}, c.ssm_inner, Act{attended, attended_h}, n);
        } else {
            encode_attention(l, n);
            encode_matmul({Target{&g.o, embd, Act{proj, nil}}}, std::size_t{c.head_count} * c.head_dim,
                          Act{attended, attended_h}, n);
        }
        checkpoint("matmul_o");
        encode_combine(n);
        encode_mixer(g.hc_ffn, n);
        checkpoint("mixer");
        encode_moe(g, n);
        encode_combine(n);
    }

    void eval_batch(std::span<const Token> toks, bool all_logits) {
        const ModelConfig& c = model.config();
        const std::size_t n = toks.size();
        const std::size_t embd = c.embedding_dim;
        const bool bitnet = c.architecture == Architecture::BitNet;

        auto* ids = static_cast<int32_t*>(tokens.contents);
        for (std::size_t t = 0; t < n; ++t) {
            ids[t] = toks[t];
        }
        if (c.mtp) {
            if (head_rows == nullptr) {
                fail("a prediction head evaluates through eval_head");
            }
            std::memcpy(head_h.contents, head_rows, n * c.residual_dim() * sizeof(float));
        }
        if (!token_history.empty()) {
            for (std::size_t t = 0; t < n; ++t) {
                token_history[position + t] = toks[t];
            }
            const auto lookup_start = std::chrono::steady_clock::now();
            ngram_rows(n);
            if (timing) {
                std::fprintf(stderr, "gpu batch of %zu: n-gram rows on the CPU %.4f s\n", n,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - lookup_start).count());
            }
        }
        const Act normed_a{normed, normed_h}, attended_a{attended, attended_h}, gate_a{gate, gate_h};
        const Act x_a{x, nil}, q_a{q, nil}, k_a{k_stage, nil}, v_a{v_stage, nil}, logits_a{logits, nil};

        @autoreleasepool {
            const auto encode_start = std::chrono::steady_clock::now();
            cb = [queue commandBuffer];
            enc = [cb computeCommandEncoder];

            use(embed_for(token_embd.format));
            set(enc, token_embd, 0);
            set(enc, tokens, 1);
            set(enc, x, 2);
            const uint32_t embd32 = static_cast<uint32_t>(embd);
            bytes(enc, embd32, 3);
            bytes(enc, c.embedding_scale, 4);
            [enc dispatchThreads:MTLSizeMake(embd / 32, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (c.ple_dim != 0) {
                // Per-layer embedding inputs (Gemma 4): the projected input embedding, scaled and
                // normalised per layer slice, plus the token's table row, averaged.
                const std::size_t all = static_cast<std::size_t>(c.ple_dim) * c.layer_count;
                if (tiled(n)) {  // the tile path reads halves: convert the embeddings
                    use(to_half);
                    set(enc, x, 0);
                    set(enc, x_h, 1);
                    const uint32_t count = static_cast<uint32_t>(n * embd);
                    bytes(enc, count, 2);
                    [enc dispatchThreads:MTLSizeMake(n * embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_matmul({Target{&ple_model_proj, all, Act{ple_proj_out, nil}}}, embd, Act{x, x_h}, n);
                {
                    // x = proj / sqrt(embd), then rms_norm per 256-slice with ple_proj_norm, in place.
                    use(rms_norm);
                    set(enc, ple_proj_out, 0);
                    set(enc, ple_proj_norm, 1);
                    set(enc, ple_proj_out, 2);
                    // The 1/sqrt(embd) scale cancels in the normalisation (rms_norm is scale-invariant up to eps).
                    const NormParams np{c.ple_dim, c.rms_epsilon * static_cast<float>(embd), 0, 0, 0, 1.0f, 0};
                    bytes(enc, np, 3);
                    set(enc, ple_proj_out, 4);
                    set(enc, ple_proj_out, 5);
                    set(enc, ple_proj_norm, 6);
                    groups(enc, n * c.layer_count, 256);
                }
                {
                    use(embed_for(ple_table.format));
                    set(enc, ple_table, 0);
                    set(enc, tokens, 1);
                    set(enc, ple_table_out, 2);
                    const uint32_t all32 = static_cast<uint32_t>(all);
                    bytes(enc, all32, 3);
                    const float one = 1.0f;
                    bytes(enc, one, 4);
                    [enc dispatchThreads:MTLSizeMake(all / 32, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                use(ple_combine);
                set(enc, ple_proj_out, 0);
                set(enc, ple_table_out, 1);
                set(enc, ple_in, 2);
                const PleParams pp{static_cast<uint32_t>(n), c.layer_count, c.ple_dim,
                                   std::sqrt(static_cast<float>(c.ple_dim))};
                bytes(enc, pp, 3);
                [enc dispatchThreads:MTLSizeMake(n * all, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            checkpoint("embed");
            // BRISK_GPU_LAYERS caps the layers evaluated (debugging: the logits are then meaningless).
            static const std::size_t layer_cap = [] {
                const char* env = std::getenv("BRISK_GPU_LAYERS");
                return env != nullptr ? static_cast<std::size_t>(std::atoi(env)) : std::size_t(-1);
            }();
            bool next_prenormed = false;  // the previous layer's fused post-norm already wrote this layer's pre-norm
            if (c.mtp) {
                // The head's residual: eh_proj [norm(embedding) ; norm(given row's stream)], per stream.
                use(k4.head_concat);
                set(enc, x, 0);
                set(enc, head_h, 1);
                set(enc, enorm, 2);
                set(enc, hnorm, 3);
                set(enc, head_x, 4);
                set(enc, head_x_h, 5);
                bytes(enc, hc_params(n), 6);
                groups(enc, n * c.hc_count, 256);
                encode_matmul({Target{&eh_proj, embd, Act{hidden, nil}}}, 2 * embd, Act{head_x, head_x_h},
                              n * c.hc_count);
            } else if (c.architecture == Architecture::Qwen4) {
                use(k4.hc_spread);
                set(enc, x, 0);
                set(enc, hidden, 1);
                bytes(enc, hc_params(n), 2);
                dispatch(n * c.residual_dim());
            }
            for (std::size_t l = 0; l < std::min(layers.size(), layer_cap); ++l) {
                const Layer& g = layers[l];
                if (c.architecture == Architecture::Qwen4) {
                    encode_qwen4_layer(l, n);
                    continue;
                }
                if (g.ssm_state != nil) {
                    // Qwen3.5 Gated DeltaNet layer: norm; the q|k|v, gate, alpha and beta projections;
                    // the conv (and the ring for the next batch); the per-head recurrence with its
                    // gated norm; the output projection into the residual; then the FFN.
                    const std::size_t ff_l = c.ff_dim_of(l);
                    // The 16-row alpha/beta projections take the gemv, which reads the float norm; the
                    // tiled projections read its half copy, so in a batch both are written.
                    encode_norm(x, g.attn_norm, normed_a, n, embd);
                    if (tiled(n)) {
                        encode_norm(x, g.attn_norm, normed_a, n, embd, 0, 0, true);
                    }
                    encode_deltanet(l, n);
                    encode_matmul({Target{&g.ssm_out, embd, x_a}}, c.ssm_inner, attended_a, n, kResidual, x);
                    encode_norm(x, g.ffn_norm, normed_a, n, embd);
                    checkpoint("matmul_o");
                    encode_gated(g.gate, g.up, ff_l, embd, normed_a, n, kSiluMul, gate_a);
                    checkpoint("matmul_gateup");
                    encode_matmul({Target{&g.down, embd, x_a}}, ff_l, gate_a, n, kResidual, x);
                    checkpoint("matmul_down");
                    continue;
                }
                if (g.conv_in.buffer != nil) {
                    // LFM2 short-convolution layer: norm, in_proj, the conv, out_proj into the residual.
                    const std::size_t ff_l = c.ff_dim_of(l);
                    encode_norm(x, g.attn_norm, normed_a, n, embd);
                    encode_matmul({Target{&g.conv_in, 3 * embd, Act{conv_buf, nil}}}, embd, normed_a, n);
                    use(shortconv);
                    set(enc, conv_buf, 0);
                    set(enc, g.conv_w, 1);
                    set(enc, g.conv_cache, 2);
                    set(enc, attended, 3);
                    set(enc, attended_h, 4);
                    const ConvParams cp{static_cast<uint32_t>(n), static_cast<uint32_t>(embd), c.conv_taps,
                                        static_cast<uint32_t>(position), tiled(n) ? 1u : 0u};
                    bytes(enc, cp, 5);
                    [enc dispatchThreads:MTLSizeMake(n * embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    checkpoint("attention");
                    encode_matmul({Target{&g.conv_out, embd, x_a}}, embd, attended_a, n, kResidual, x);
                    encode_norm(x, g.ffn_norm, normed_a, n, embd);
                    checkpoint("matmul_o");
                    encode_gated(g.gate, g.up, ff_l, embd, normed_a, n, kSiluMul, gate_a);
                    checkpoint("matmul_gateup");
                    encode_matmul({Target{&g.down, embd, x_a}}, ff_l, gate_a, n, kResidual, x);
                    checkpoint("matmul_down");
                    continue;
                }
                const std::size_t qdim = std::size_t{c.head_count} * c.head_dim_of(l);
                const std::size_t ff = c.ff_dim_of(l);

                if (!next_prenormed) {
                    encode_norm(x, g.attn_norm, normed_a, n, embd);
                }
                next_prenormed = false;
                checkpoint("norm");
                encode_attention(l, n);
                checkpoint("norm");
                if (g.attn_post_norm.buffer != nil) {
                    // Gemma: x += post_norm(o(attended)), then the FFN's pre-norm in the same pass.
                    encode_matmul({Target{&g.o, embd, Act{proj, nil}}}, qdim, attended_a, n);
                    encode_norm_add(proj, g.attn_post_norm, x, n, embd, &g.ffn_norm, normed_a);
                } else {
                    encode_matmul({Target{&g.o, embd, x_a}}, qdim, attended_a, n, kResidual, x);
                    encode_norm(x, g.ffn_norm, normed_a, n, embd);
                }
                checkpoint("matmul_o");
                // gate, then up with the activation applied against it; BitNet
                // normalises the product afterwards (that norm writes the half copy).
                encode_gated(g.gate, g.up, ff, embd, normed_a, n,
                             bitnet   ? kReluSqrMul
                             : c.gelu ? kGeluMul
                                      : kSiluMul,
                             bitnet ? Act{gate, nil} : gate_a);
                if (bitnet) {
                    encode_norm(gate, g.ffn_sub_norm, gate_a, n, ff);
                }
                checkpoint("matmul_gateup");
                if (g.ple_gate.buffer != nil) {
                    // Gemma 4: x += post_ffn_norm(down(...)); then x += norm(proj(gelu(gate x) * ple[l])), scaled.
                    encode_matmul({Target{&g.down, embd, Act{proj, nil}}}, ff, gate_a, n);
                    // The gate reads x itself (its half copy, x_h, written here for the tile path).
                    encode_norm_add(proj, g.ffn_post_norm, x, n, embd, nullptr, Act{nil, nil}, 1.0f, x_h);
                    checkpoint("matmul_down");
                    encode_matmul({Target{&g.ple_gate, c.ple_dim, Act{ple_gate_out, ple_gate_h}}}, embd, Act{x, x_h}, n,
                                  kMulGelu, ple_in, l * n * c.ple_dim * 4);
                    encode_matmul({Target{&g.ple_proj, embd, Act{proj, nil}}}, c.ple_dim, Act{ple_gate_out, ple_gate_h},
                                  n);
                    checkpoint("matmul_ple");
                    const bool last = l + 1 == layers.size();
                    encode_norm_add(proj, g.ple_post_norm, x, n, embd, last ? nullptr : &layers[l + 1].attn_norm,
                                    normed_a, g.out_scale);
                    next_prenormed = !last;
                } else if (g.ffn_post_norm.buffer != nil) {
                    encode_matmul({Target{&g.down, embd, Act{proj, nil}}}, ff, gate_a, n);
                    // ... and the next layer's attention pre-norm in the same pass (Gemma 4's
                    // layer scalar, where the file has one, applies to the updated residual).
                    const bool last = l + 1 == layers.size();
                    encode_norm_add(proj, g.ffn_post_norm, x, n, embd, last ? nullptr : &layers[l + 1].attn_norm,
                                    normed_a, g.out_scale);
                    next_prenormed = !last;
                } else {
                    if (g.out_scale != 1.0f) {
                        fail("a layer output scale without a post-FFN norm is not supported on the GPU");
                    }
                    encode_matmul({Target{&g.down, embd, x_a}}, ff, gate_a, n, kResidual, x);
                }
                checkpoint("matmul");
            }

            if (c.mtp && !head_logits) {
                // A prediction head following the target: its residual is all that is wanted.
            } else if (c.architecture == Architecture::Qwen4) {
                // The final mixer is the output norm (of the last token alone unless every token's logits are wanted).
                encode_mixer(output_hc, n, !all_logits);
                encode_matmul({Target{&output, c.vocab_size, logits_a}}, embd, normed_a, all_logits ? n : 1);
            } else if (all_logits) {
                encode_norm(x, output_norm, normed_a, n, embd);
                encode_matmul({Target{&output, c.vocab_size, logits_a}}, embd, normed_a, n);
            } else {
                encode_norm(x, output_norm, normed_a, 1, embd, (n - 1) * embd * 4, 0);
                encode_matmul({Target{&output, c.vocab_size, logits_a}}, embd, normed_a, 1);
            }
            if (c.final_softcap != 0.0f) {
                use(softcap);
                set(enc, logits, 0);
                const uint32_t count = static_cast<uint32_t>((all_logits ? n : 1) * c.vocab_size);
                bytes(enc, count, 1);
                bytes(enc, c.final_softcap, 2);
                [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            checkpoint("output");
            [enc endEncoding];
            const auto commit_time = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error != nil) {
                fail(std::string("command buffer failed: ") + cb.error.localizedDescription.UTF8String);
            }
            if (timing) {
                const double wall =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - commit_time).count();
                const double encode = std::chrono::duration<double>(commit_time - encode_start).count();
                std::fprintf(stderr, "gpu batch of %zu: encode %.4f s, gpu %.4f s, commit-to-done %.4f s\n", n, encode,
                             cb.GPUEndTime - cb.GPUStartTime, wall);
            }
        }
        if (profiling) {
            std::string line = "gpu profile (s):";
            for (const auto& [name, secs] : profile) {
                line += " " + name + " " + std::to_string(secs).substr(0, 5);
            }
            std::fprintf(stderr, "%s\n", line.c_str());
        }

        if (std::getenv("BRISK_GPU_DEBUG") != nullptr) {
            auto report = [&](const char* name, id<MTLBuffer> b, std::size_t count) {
                const float* v = static_cast<const float*>(b.contents);
                float worst = 0.0f;
                std::size_t nans = 0;
                for (std::size_t i = 0; i < count; ++i) {
                    if (std::isnan(v[i]) || std::isinf(v[i])) {
                        ++nans;
                    } else {
                        worst = std::max(worst, std::fabs(v[i]));
                    }
                }
                std::fprintf(stderr, "  %-9s max %12.4f  non-finite %zu / %zu\n", name, worst, nans, count);
            };
            {  // the last token's residual, comparable with the CPU's BRISK_CPU_DEBUG line
                const float* v = static_cast<const float*>(x.contents) + (n - 1) * embd;
                double sum = 0.0;
                for (std::size_t i = 0; i < embd; ++i) {
                    sum += std::fabs(v[i]);
                }
                std::fprintf(stderr, "  last token: mean|h| %.6f  h[0..3] %.5f %.5f %.5f %.5f\n", sum / embd, v[0],
                             v[1], v[2], v[3]);
            }
            report("x", x, n * embd);
            report("normed", normed, n * embd);
            const std::size_t qdim = std::size_t{c.head_count} * c.head_dim,
                              kvdim = std::size_t{c.kv_head_count} * c.head_dim, ff = c.feed_forward_dim;
            report("q", q, n * qdim);
            report("k_stage", k_stage, n * kvdim);
            report("attended", attended, n * qdim);
            report("proj", proj, n * embd);
            report("gate", gate, n * ff);
        }
        if (!c.mtp || head_logits) {
            const std::size_t count = (all_logits ? n : 1) * c.vocab_size;
            logits_out.resize(count);
            std::memcpy(logits_out.data(), logits.contents, count * sizeof(float));
        }
        if (c.has_recurrent()) {
            for (Layer& g : layers) {
                if (g.ssm_state != nil) {
                    std::swap(g.ssm_ring, g.ssm_ring_next);  // the ring the conv wrote for the next batch
                }
            }
            if (ng_ring != nil) {
                std::swap(ng_ring, ng_ring_next);
            }
            snap_first = position + n - std::min(n, kSnapshotSteps);
            snap_count = std::min(n, kSnapshotSteps);
        }
        position += n;
    }
};

MetalSession::MetalSession(const Model& model, std::vector<std::span<const std::byte>> files, std::size_t max_context)
    : impl_(std::make_unique<Impl>(model, std::move(files), max_context)) {}

MetalSession::~MetalSession() = default;

std::span<const float> MetalSession::eval(std::span<const Token> tokens) {
    const ModelConfig& c = impl_->model.config();
    if (tokens.empty()) {
        fail("no tokens to evaluate");
    }
    for (const Token token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
            fail("token id out of range");
        }
    }
    if (tokens.size() > impl_->max_context - impl_->position) {
        fail("context length exceeded");
    }
    for (std::size_t begin = 0; begin < tokens.size(); begin += kMaxBatch) {
        batch(tokens.subspan(begin, std::min(kMaxBatch, tokens.size() - begin)), false);
    }
    return impl_->logits_out;
}

void MetalSession::batch(std::span<const Token> tokens, bool all_logits) {
    impl_->eval_batch(tokens, all_logits);
    if (hidden_sink_ && impl_->hidden != nil) {
        const std::size_t residual = impl_->model.config().residual_dim();
        hidden_sink_(tokens, impl_->position - tokens.size(),
                     {static_cast<const float*>(impl_->hidden.contents), tokens.size() * residual});
    }
}

std::span<const float> MetalSession::eval_head(std::span<const Token> tokens, std::span<const float> hidden,
                                               bool logits) {
    const ModelConfig& c = impl_->model.config();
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
    if (tokens.size() > impl_->max_context - impl_->position) {
        fail("context length exceeded");
    }
    for (std::size_t begin = 0; begin < tokens.size(); begin += kMaxBatch) {
        const std::size_t count = std::min(kMaxBatch, tokens.size() - begin);
        impl_->head_rows = hidden.data() + begin * c.residual_dim();
        impl_->head_logits = logits && begin + count == tokens.size();
        batch(tokens.subspan(begin, count), false);
    }
    impl_->head_rows = nullptr;
    impl_->head_logits = true;
    return logits ? std::span<const float>(impl_->logits_out) : std::span<const float>();
}

std::span<const float> MetalSession::eval_all(std::span<const Token> tokens) {
    const ModelConfig& c = impl_->model.config();
    if (tokens.empty() || tokens.size() > kMaxScoredTokens) {
        fail("eval_all takes 1 to 64 tokens");
    }
    for (const Token token : tokens) {
        if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
            fail("token id out of range");
        }
    }
    if (tokens.size() > impl_->max_context - impl_->position) {
        fail("context length exceeded");
    }
    batch(tokens, true);
    return impl_->logits_out;
}

void MetalSession::rollback(std::size_t position) {
    if (position > impl_->position) {
        fail("cannot roll forward");
    }
    const ModelConfig& c = impl_->model.config();
    if (c.has_recurrent() && position != impl_->position) {
        // As on the CPU: step back to a snapshot from the latest batch, or start over.
        const bool restore = position >= impl_->snap_first && position < impl_->snap_first + impl_->snap_count;
        const std::size_t slot = restore ? position - impl_->snap_first : 0;
        for (auto& g : impl_->layers) {
            if (g.ssm_state == nil) {
                continue;
            }
            if (restore) {
                std::memcpy(g.ssm_state.contents,
                            static_cast<const std::byte*>(g.ssm_state_snap.contents) + slot * g.ssm_state.length,
                            g.ssm_state.length);
                std::memcpy(g.ssm_ring.contents,
                            static_cast<const std::byte*>(g.ssm_ring_snap.contents) + slot * g.ssm_ring.length,
                            g.ssm_ring.length);
            } else {
                std::memset(g.ssm_state.contents, 0, g.ssm_state.length);
                std::memset(g.ssm_ring.contents, 0, g.ssm_ring.length);
            }
        }
        if (impl_->ng_ring != nil) {
            if (restore) {
                std::memcpy(impl_->ng_ring.contents,
                            static_cast<const std::byte*>(impl_->ng_ring_snap.contents) + slot * impl_->ng_ring.length,
                            impl_->ng_ring.length);
            } else {
                std::memset(impl_->ng_ring.contents, 0, impl_->ng_ring.length);
            }
        }
        impl_->snap_count = 0;
        if (!restore) {
            position = 0;
        }
    }
    impl_->position = position;
}

std::size_t MetalSession::position() const { return impl_->position; }

namespace {

// Everything the standalone matmul entry points share: a device, the
// pipelines, and the encoding of one multiply.
struct StandaloneMatmul {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> gemv = nil, mm = nil, short_rows = nil;
    uint32_t format = 0;  // the K-quant format id, when selected

    StandaloneMatmul() {
        device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            fail("no Metal device");
        }
        queue = [device newCommandQueue];
        NSError* error = nil;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                       options:[MTLCompileOptions new]
                                         error:&error];
        if (library == nil) {
            fail(std::string("shader compilation failed: ") + error.localizedDescription.UTF8String);
        }
        auto pipeline = [&](const char* name) {
            id<MTLComputePipelineState> pso = [device
                    newComputePipelineStateWithFunction:[library newFunctionWithName:[NSString
                                                                                             stringWithUTF8String:name]]
                                                  error:&error];
            if (pso == nil) {
                fail(std::string("pipeline for ") + name);
            }
            return pso;
        };
        gemv = pipeline("matmul_q4_0");
        mm = tile_pipeline(device, library, 0);
    }

    // Pipelines for a format other than Q4_0 (ternary not covered here).
    static uint32_t format_id(WeightFormat f) {
        switch (f) {
            case WeightFormat::Q4_K:
                return 2;
            case WeightFormat::Q5_K:
                return 7;
            case WeightFormat::Q6_K:
                return 3;
            case WeightFormat::Q4_1:
                return 4;
            case WeightFormat::Q5_0:
                return 5;
            case WeightFormat::Q8_0:
                return 6;
            default:
                return 0;
        }
    }
    void select(WeightFormat f) {
        if (f == WeightFormat::Q4_0) {
            return;
        }
        const uint32_t id = format_id(f);
        if (id == 0) {
            fail("the standalone matmul takes Q4_0, Q4_1, Q5_0, Q8_0, Q4_K or Q6_K");
        }
        NSError* error = nil;
        gemv = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"matmul_k"] error:&error];
        if (gemv == nil) {
            fail("K-quant gemv pipeline");
        }
        format = id;
        mm = tile_pipeline(device, library, id);
        short_rows = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"matmul_short"]
                                                           error:&error];
        if (short_rows == nil) {
            fail("short-row gemv pipeline");
        }
    }

    bool paired = false;
    void encode(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, id<MTLBuffer> in, id<MTLBuffer> half_in,
                id<MTLBuffer> out, std::size_t rows, std::size_t cols, std::size_t n, bool tiled) {
        if (tiled) {
            [enc setComputePipelineState:mm];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:half_in offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            const MatmulParams p{
                    static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), static_cast<uint32_t>(n), kStore, 0, 0};
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBuffer:half_in offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rows / 64, (n + 63) / 64, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (format != 0 && !paired && (cols == 256 || cols == 512)) {
            // Rows of 8 or 16 sub-blocks: the session takes matmul_short for them.
            const uint32_t tb = kquant_token_block(n);
            const GemvParams p{{static_cast<uint32_t>(rows), 0, 0},
                               static_cast<uint32_t>(cols),
                               static_cast<uint32_t>(n),
                               kStore,
                               0,
                               {format, format, format},
                               0,
                               0,
                               tb,
                               0};
            [enc setComputePipelineState:short_rows];
            [enc setBuffer:w offset:0 atIndex:0];
            [enc setBuffer:in offset:0 atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc setBuffer:out offset:0 atIndex:8];
            [enc setBuffer:out offset:0 atIndex:9];
            const std::size_t per = 32 / (cols / 32);
            [enc dispatchThreadgroups:MTLSizeMake(((rows + per - 1) / per * (n / tb) + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:gemv];
            for (NSUInteger i = 0; i < 3; ++i) {
                [enc setBuffer:w offset:0 atIndex:i];
                [enc setBuffer:out offset:0 atIndex:4 + i];
            }
            [enc setBuffer:in offset:0 atIndex:3];
            // paired: gate and up are the same matrix, out = silu(w x) * (w x).
            const uint32_t tb = format == 0 ? 1u : kquant_token_block(n);  // the K-quant kernel's token blocks
            const std::size_t items = (paired ? rows : (rows + 1) / 2) * (n / tb);
            const GemvParams p{{static_cast<uint32_t>(rows), 0, 0},
                               static_cast<uint32_t>(cols),
                               static_cast<uint32_t>(n),
                               paired ? kGeluMul : kStore,
                               paired ? 1u : 0u,
                               {format, format, format},
                               0,
                               0,
                               tb,
                               format != 0 && items < kSplitBelow ? 1u : 0u};
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc setBuffer:in offset:0 atIndex:8];
            if (format == 0 && paired) {
                [enc dispatchThreadgroups:MTLSizeMake(((rows + 1) / 2 * n + 1) / 2, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (format == 0) {  // Q4_0: groups of 4 rows, 2 simdgroups per threadgroup
                [enc dispatchThreadgroups:MTLSizeMake(((rows + 3) / 4 * n + 1) / 2, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {  // K-quants: an item per row pair (paired: per row of both matrices) and token block
                [enc dispatchThreadgroups:MTLSizeMake(kquant_groups(items), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
    }
};

}  // namespace

double metal_gemv_cold_seconds(WeightFormat format, std::size_t rows, std::size_t cols, std::size_t n, int iterations) {
    @autoreleasepool {
        StandaloneMatmul m;
        m.select(format);
        const std::size_t bytes = rows * cols / block_elements(format) * block_bytes(format);
        // Distinct copies over 1 GB, so every multiply reads its weights from memory, not the cache.
        const std::size_t copies = std::max<std::size_t>(2, (std::size_t{1} << 30) / bytes);
        std::vector<id<MTLBuffer>> ws;
        for (std::size_t i = 0; i < copies; ++i) {
            ws.push_back([m.device newBufferWithLength:bytes options:MTLResourceStorageModeShared]);
            std::memset(ws.back().contents, 0x37, bytes);
        }
        id<MTLBuffer> in = [m.device newBufferWithLength:n * cols * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> half_in = [m.device newBufferWithLength:n * cols * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [m.device newBufferWithLength:rows * n * 4 options:MTLResourceStorageModeShared];
        std::memset(in.contents, 0, in.length);
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < iterations; ++i) {
            m.encode(enc, ws[static_cast<std::size_t>(i) % copies], in, half_in, out, rows, cols, n, false);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) / iterations;
    }
}
std::vector<float> metal_matmul(WeightFormat format, std::span<const std::byte> weights, std::size_t rows,
                                std::size_t cols, std::span<const float> x, std::size_t n, bool tiled, bool paired) {
    @autoreleasepool {
        StandaloneMatmul m;
        m.select(format);
        m.paired = paired;
        id<MTLBuffer> w = [m.device newBufferWithBytes:weights.data()
                                                length:weights.size()
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> in = [m.device newBufferWithBytes:x.data()
                                                 length:x.size_bytes()
                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> half_in = [m.device newBufferWithLength:x.size() * 2 options:MTLResourceStorageModeShared];
        auto* halves = static_cast<std::uint16_t*>(half_in.contents);
        for (std::size_t i = 0; i < x.size(); ++i) {
            halves[i] = float_to_half(x[i]);
        }
        id<MTLBuffer> out = [m.device newBufferWithLength:rows * n * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        m.encode(enc, w, in, half_in, out, rows, cols, n, tiled);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<float> result(rows * n);
        std::memcpy(result.data(), out.contents, result.size() * sizeof(float));
        return result;
    }
}

double metal_matmul_q4_0_seconds(std::size_t rows, std::size_t cols, std::size_t n, bool tiled, int iterations) {
    return metal_matmul_seconds(WeightFormat::Q4_0, rows, cols, n, tiled, iterations);
}

double metal_matmul_seconds(WeightFormat format, std::size_t rows, std::size_t cols, std::size_t n, bool tiled,
                            int iterations) {
    @autoreleasepool {
        StandaloneMatmul m;
        m.select(format);
        id<MTLBuffer> w = [m.device newBufferWithLength:rows * cols / block_elements(format) * block_bytes(format)
                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> in = [m.device newBufferWithLength:n * cols * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> half_in = [m.device newBufferWithLength:n * cols * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [m.device newBufferWithLength:rows * n * 4 options:MTLResourceStorageModeShared];
        std::memset(w.contents, 0x37, w.length);
        std::memset(in.contents, 0, in.length);
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < iterations; ++i) {
            m.encode(enc, w, in, half_in, out, rows, cols, n, tiled);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) / iterations;
    }
}

double metal_gemv_tq2_0_seconds(std::size_t rows, std::size_t cols, int iterations, int variant) {
    @autoreleasepool {
        StandaloneMatmul m;
        NSError* error = nil;
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        const uint32_t v = static_cast<uint32_t>(variant);
        [constants setConstantValue:&v type:MTLDataTypeUInt atIndex:1];
        id<MTLFunction> fn = [m.library newFunctionWithName:@"matmul_tq2_0" constantValues:constants error:&error];
        if (fn == nil) {
            fail(std::string("ternary gemv specialisation: ") + error.localizedDescription.UTF8String);
        }
        id<MTLComputePipelineState> pso = [m.device newComputePipelineStateWithFunction:fn error:&error];
        if (pso == nil) {
            fail("ternary gemv pipeline");
        }
        id<MTLBuffer> w = [m.device newBufferWithLength:rows * cols / 256 * 66 options:MTLResourceStorageModeShared];
        id<MTLBuffer> in = [m.device newBufferWithLength:cols * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [m.device newBufferWithLength:rows * 4 options:MTLResourceStorageModeShared];
        std::memset(w.contents, 0x5A, w.length);
        std::memset(in.contents, 0, in.length);
        id<MTLCommandBuffer> cb = [m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (NSUInteger i = 0; i < 3; ++i) {
            [enc setBuffer:w offset:0 atIndex:i];
            [enc setBuffer:out offset:0 atIndex:4 + i];
        }
        [enc setBuffer:in offset:0 atIndex:3];
        [enc setBuffer:in offset:0 atIndex:8];
        const GemvParams p{
                {static_cast<uint32_t>(rows), 0, 0}, static_cast<uint32_t>(cols), 1, kStore, 0, {0, 0, 0}, 0, 0, 0, 0};
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        const std::size_t groups = (rows + kTernaryRows - 1) / kTernaryRows;
        for (int i = 0; i < iterations; ++i) {
            [enc dispatchThreadgroups:MTLSizeMake((groups + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) / iterations;
    }
}

bool MetalSession::available() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device != nil;
}

}  // namespace brisk
