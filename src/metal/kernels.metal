// Metal kernels for the GPU forward pass. Compiled at runtime from this
// source (embedded in the binary), so no Xcode toolchain is needed.
//
// Conventions: activations are float32 rows of `dim` values, token-major;
// Q4_0 weights are the GGUF blocks (half scale, 16 bytes of nibbles) read in
// place from the memory-mapped file; the K/V cache is head-major:
// [kv head][position][head_dim].

#include <metal_stdlib>
using namespace metal;

struct Q4Block {
    half d;
    ushort qs[8];  // 16 bytes of nibbles: low nibbles elements 0-15, high 16-31
};

// What a matmul does with its result, so the elementwise work that follows
// a projection rides along in the epilogue instead of in its own pass.
enum : uint {
    kStore = 0,       // out = acc
    kResidual = 1,    // out = aux + acc (aux is the residual stream; out may alias it)
    kSiluMul = 2,     // out = silu(aux) * acc (aux is the gate projection)
    kReluSqrMul = 3,  // out = relu(aux)^2 * acc
    kGeluMul = 4,     // out = gelu(aux) * acc (tanh approximation)
    kMulGelu = 5,     // out = gelu(acc) * aux (Gemma 4's per-layer embedding gate)
};

struct MatmulParams {
    uint rows;
    uint cols;
    uint n;  // activation rows
    uint mode;
    uint write_half;    // also write the result as half, for the next tiled multiply
    uint expert_bytes;  // grouped tile (kGrouped): bytes of one expert's matrix in the stacked tensor
    uint split;         // tiled, with kStore and no half copy: rows from `split` on go to out_half's buffer as floats,
                        // (rows - split) a token (Qwen4's mixer: its down projection, then its inject rows); 0: none
    uint gather;        // grouped: activation row t is row rows_of[t] of x (the assignment's token), not row t
};

// Up to three matrices sharing the same input, multiplied in one dispatch so
// that small matrices (k, v) still fill the GPU.
struct GemvParams {
    uint rows[3];
    uint cols;
    uint n;
    uint mode;
    uint paired;        // rows of w0 and w1 are paired (gate/up) and combined by the epilogue
    uint formats[3];    // matmul_k: each matrix's format (2 = Q4_K, 3 = Q6_K, 4 = Q4_1)
    uint interleave;    // unused (kept for layout)
    uint expert_bytes;  // matmul_k: nonzero for a mixture of experts, w0 and w1 being stacks of expert
                        // matrices this many bytes apart; activation row t uses expert ids[t]
    uint token_block;   // matmul_k: tokens per item (0 or 1: one; else up to 8, dividing n), each
                        // weight row read once for all of them
    uint split;         // matmul_k: nonzero, an item is a threadgroup whose 4 simdgroups take a
                        // quarter of the columns each (few rows: the pairs alone would leave the
                        // GPU mostly idle), their sums added in threadgroup memory
};

struct NormParams {
    uint dim;
    float eps;
    uint half_out;       // write the half buffer instead of the float one
    uint residual;       // add the normalised row to the residual buffer instead (Gemma's post-norms)
    uint then_norm;      // with residual: also write norm(residual) * w2 to out / out_half (the next pre-norm)
    float out_scale;     // with residual: the updated residual is multiplied by this (Gemma 4's layer scalar)
    uint residual_half;  // with residual: also write the updated residual as halves to residual_h (Gemma 4's gate input)
    float eps_next;      // with then_norm: the next pre-norm's epsilon (Muse Glimmer's post-norms take 1e-8)
};

inline float epilogue(uint mode, float acc, float aux) {
    switch (mode) {
        case kResidual:
            return aux + acc;
        case kSiluMul:
            return aux / (1.0f + exp(-aux)) * acc;
        case kReluSqrMul: {
            const float r = max(aux, 0.0f);
            return r * r * acc;
        }
        case kGeluMul: {
            // The argument is clamped: tanh is saturated by then, and the fast-math tanh overflows past it.
            const float z = clamp(0.7978845608f * (aux + 0.044715f * aux * aux * aux), -20.0f, 20.0f);
            return 0.5f * aux * (1.0f + tanh(z)) * acc;
        }
        case kMulGelu: {
            const float z = clamp(0.7978845608f * (acc + 0.044715f * acc * acc * acc), -20.0f, 20.0f);
            return 0.5f * acc * (1.0f + tanh(z)) * aux;
        }
        default:
            return acc;
    }
}

struct RopeParams {
    uint n;          // tokens in the batch
    uint position0;  // position of the batch's first token
    uint head_count;
    uint kv_head_count;
    uint head_dim;
    uint max_context;  // cache rows per kv head: position p at row p % max_context (a sliding layer's ring)
    float eps;
    float rope_base;
    float rope_scale;   // multiplies the position (Gemma's global layers)
    uint has_qk_norm;   // Qwen3: RMS norm per head before RoPE
    uint neox;          // pair element i with i + head_dim/2 (else 2i with 2i + 1)
    uint has_bias;      // Qwen2: biases added to the projections first
    uint has_factors;   // Llama 3: per-frequency divisors of the angles
    uint has_kv;        // 0: the layer shares another's cache; only the queries are processed (Gemma 4)
    uint value_norm;    // Gemma 4: V is RMS-normalised (no weight) before the cache copy
    uint rope_dim;      // dimensions rotated per head (head_dim, or fewer for Phi)
    float attn_factor;  // LongRoPE: the rotated values are scaled by this
    uint mrope_first;   // Qwen3.5/4 with an image: slots from here take rope_pos (0xFFFFFFFF: none)
    uint sections[4];   // the interleaved multi-section RoPE's sections
};

// A cache slot's rotary position (time, row, column, extra): from the table once
// an image is in the sequence (slot >= first), else the slot's own as text.
inline int4 rope_position(uint slot, uint first, device const int* table) {
    if (slot < first) {
        return int4(int(slot), int(slot), int(slot), 0);
    }
    return int4(table[slot * 4], table[slot * 4 + 1], table[slot * 4 + 2], table[slot * 4 + 3]);
}

// The position pair i rotates by (llama.cpp's IMROPE sections).
inline int rope_pick(int4 pos, uint i, constant uint* sections) {
    const uint dims = max(sections[0] + sections[1] + sections[2] + sections[3], 1u);
    const uint sector = i % dims;
    if (sector % 3 == 1 && sector < 3 * sections[1]) {
        return pos.y;
    }
    if (sector % 3 == 2 && sector < 3 * sections[2]) {
        return pos.z;
    }
    if (sector % 3 == 0 && sector < 3 * sections[0]) {
        return pos.x;
    }
    return pos.w;
}

struct AttentionParams {
    uint n;
    uint position0;
    uint head_count;
    uint kv_head_count;
    uint head_dim;
    uint max_context;  // cache rows per kv head: position p at row p % max_context (a sliding layer's ring)
    float scale;
    uint write_half;    // also write the output as half, for the tiled output projection
    uint splits;        // position ranges per (token block, kv head); > 1 writes partials for attention_combine
    uint chunk;         // positions per split, a multiple of 8
    uint block_tokens;  // tokens per threadgroup of the batched kernel: kMaxQueries / group
    uint window;        // a token sees only the last `window` positions (0: all)
    uint head_blocks;   // threadgroups per (token or token block, kv head, split): the kv head's query heads are
                        // taken kMaxGroup (small kernel) or `heads` (batched) at a time
    uint heads;         // batched kernel: query heads per threadgroup (the group, capped at kMaxQueries)
    // Sparse attention (Qwen4): a token that sees more than qsa_blocks complete
    // blocks of qsa_block positions sees only those its mask row keeps (one byte
    // per block, rows mask_stride apart, by the batch's token), plus its
    // incomplete block. qsa_blocks 0: dense.
    uint qsa_blocks;
    uint qsa_block;
    uint mask_stride;
    // A bidirectional image (Gemma 4's sliding layers): every query sees the
    // positions before span_end (its window start still its own); 0: causal.
    uint span_end;
    // The small kernel's sparse path (Qwen4): each token's positions are its
    // listed blocks (qsa_list: min(blocks, qsa_blocks) block indices, ascending,
    // a row of mask_stride per token) and then its incomplete block, numbered
    // 0.. in that order and split kSmallChunk at a time; 0: positions as they are.
    uint listed;
    // The small kernel's splits start here (a multiple of 8 no later than the
    // window start of the batch's first token; 0 without a window).
    uint base;
    // The batched kernel: a threadgroup's score rows are this many positions
    // apart (they hold the positions from its first, at most this many).
    uint score_stride;
};

// Whether sparse attention hides position `pos` from token t of the batch
// (`own` positions seen).
inline bool qsa_hidden(constant AttentionParams& p, device const uchar* mask, uint t, uint own, uint pos) {
    if (p.qsa_blocks == 0) {
        return false;
    }
    const uint blocks = own / p.qsa_block;
    return blocks > p.qsa_blocks && pos < blocks * p.qsa_block && mask[t * p.mask_stride + pos / p.qsa_block] == 0;
}

// ---- K/V cache rows: halves, or ggml's q8_0 (--kv q8) ------------------------
//
// A q8_0 block is ggml's block_q8_0: a half scale d = amax / 127, then 32
// signed bytes round(x / d) (34 bytes). A cache row of `dim` values is dim / 32
// blocks. The kernels that read or write the cache are templates over the row
// element (half or KvQ8), instantiated under their own names for q8_0; the
// half overloads below are the f16 kernels' original expressions.
struct KvQ8 {
    half d;
    char qs[32];
};

// Row `row` (cache rows of `dim` values) from `base`.
inline device half* kv_row(device half* base, ulong row, uint dim) { return base + row * dim; }
inline device KvQ8* kv_row(device KvQ8* base, ulong row, uint dim) { return base + row * (dim / 32); }
inline device const half* kv_row(device const half* base, ulong row, uint dim) { return base + row * dim; }
inline device const KvQ8* kv_row(device const KvQ8* base, ulong row, uint dim) { return base + row * (dim / 32); }
// The same with a 32-bit row index.
// A position's row in a cache of `rows` rows per kv head: itself, or in a
// sliding layer's ring (rows: the window and a batch) its remainder.
inline uint kv_slot(uint pos, uint rows) { return pos < rows ? pos : pos % rows; }
inline device const half* kv_at(device const half* base, uint pos, uint dim) { return base + pos * dim; }
inline device const KvQ8* kv_at(device const KvQ8* base, uint pos, uint dim) { return base + pos * (dim / 32); }

// Values d .. d + 3 of a row (d a multiple of 4).
inline float4 kv_get4(device const half* row, uint d) { return float4(*(device const half4*)(row + d)); }
inline float4 kv_get4(device const KvQ8* row, uint d) {
    device const KvQ8& b = row[d / 32];
    device const char* q = b.qs + d % 32;  // 2-byte aligned
    const char2 lo = *(device const char2*)q, hi = *(device const char2*)(q + 2);
    return float4(float(lo.x), float(lo.y), float(hi.x), float(hi.y)) * float(b.d);
}

// The quantisation is ggml's quantize_q8_0 (its Metal kernel's, in safe math):
// d = amax / 127, q = round(x * (1 / d)), d stored as half.
inline float q8_inverse(float d) { return d != 0.0f ? precise::divide(1.0f, d) : 0.0f; }

// Value i of a row, written by a whole simdgroup: lane l writes i = l + 32 k
// for each k at once (all 32 lanes active), so a q8_0 block is one simdgroup step.
inline void kv_put(device half* row, uint i, float x) { row[i] = half(x); }
inline void kv_put(device KvQ8* row, uint i, float x) {
    const float amax = simd_max(fabs(x));
    const float d = precise::divide(amax, 127.0f);
    const float id = q8_inverse(d);
    device KvQ8& b = row[i / 32];
    if (i % 32 == 0) {
        b.d = half(d);
    }
    b.qs[i % 32] = char(round(x * id));
}

// Values d0 .. d0 + 3 of a row from lane d0 / 4 of a simdgroup (all 32 lanes
// active, a 128-value row per simdgroup step): a q8_0 block is 8 lanes.
inline void kv_put4(device half* row, uint d0, float4 x) { *(device half4*)(row + d0) = half4(x); }
inline void kv_put4(device KvQ8* row, uint d0, float4 x) {
    float amax = max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w)));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    const float d = precise::divide(amax, 127.0f);
    const float id = q8_inverse(d);
    device KvQ8& b = row[d0 / 32];
    if (d0 % 32 == 0) {
        b.d = half(d);
    }
    device char* q = b.qs + d0 % 32;  // 2-byte aligned
    *(device char2*)q = char2(char(round(x.x * id)), char(round(x.y * id)));
    *(device char2*)(q + 2) = char2(char(round(x.z * id)), char(round(x.w * id)));
}

// ---- embedding ---------------------------------------------------------------

// One thread per (token, block of 32): dequantises the token's row.
kernel void embed_q4_0(device const uchar* table [[buffer(0)]], device const int* tokens [[buffer(1)]],
                       device float* out [[buffer(2)]], constant uint& dim [[buffer(3)]],
                       constant float& scale [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint block = gid.x, t = gid.y;
    const uint blocks = dim / 32;
    device const Q4Block* b = (device const Q4Block*)(table + ((ulong)tokens[t] * blocks + block) * 18);
    const float d = float(b->d) * scale;
    device float* o = out + t * dim + block * 32;
    for (uint i = 0; i < 8; ++i) {
        const ushort w = b->qs[i];
        o[2 * i] = float(int(w & 0xF) - 8) * d;
        o[2 * i + 1] = float(int((w >> 8) & 0xF) - 8) * d;
        o[16 + 2 * i] = float(int((w >> 4) & 0xF) - 8) * d;
        o[16 + 2 * i + 1] = float(int(w >> 12) - 8) * d;
    }
}

// ---- RMS norm ----------------------------------------------------------------

// One threadgroup (256 threads) per row: out = x / sqrt(mean(x^2) + eps) * w.
kernel void rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device float* out [[buffer(2)]], constant NormParams& p [[buffer(3)]],
                     device half* out_half [[buffer(4)]], device float* residual [[buffer(5)]],
                     device const float* w2 [[buffer(6)]], device half* residual_h [[buffer(7)]],
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    device const float* in = x + row * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        sum += in[i] * in[i];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        total += partial[i];
    }
    const float scale = rsqrt(total / float(p.dim) + p.eps);
    if (p.residual) {
        device float* r = residual + row * p.dim;
        float sum2 = 0.0f;
        device half* rh = residual_h + row * p.dim;
        for (uint i = tid; i < p.dim; i += 256) {
            const float v = (r[i] + in[i] * scale * w[i]) * p.out_scale;
            r[i] = v;
            if (p.residual_half) {
                rh[i] = half(v);
            }
            sum2 += v * v;
        }
        if (!p.then_norm) {
            return;
        }
        // The next sub-block's pre-norm of the updated residual, in the same pass.
        sum2 = simd_sum(sum2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            partial[sg] = sum2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total2 = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            total2 += partial[i];
        }
        const float scale2 = rsqrt(total2 / float(p.dim) + p.eps_next);
        if (p.half_out) {
            device half* o = out_half + row * p.dim;
            for (uint i = tid; i < p.dim; i += 256) {
                o[i] = half(r[i] * scale2 * w2[i]);
            }
        } else {
            device float* o = out + row * p.dim;
            for (uint i = tid; i < p.dim; i += 256) {
                o[i] = r[i] * scale2 * w2[i];
            }
        }
    } else if (p.half_out) {
        device half* o = out_half + row * p.dim;
        for (uint i = tid; i < p.dim; i += 256) {
            o[i] = half(in[i] * scale * w[i]);
        }
    } else {
        device float* o = out + row * p.dim;
        for (uint i = tid; i < p.dim; i += 256) {
            o[i] = in[i] * scale * w[i];
        }
    }
}

// Gemma's final logit softcap: x = cap * tanh(x / cap).
// Rows of `dim` floats into a wider row layout: dst[r * dst_stride + dst_offset + d]
// (a DFlash target's features: each tapped layer's residual at its slot of the row).
struct CopyRowsParams {
    uint rows;
    uint dim;
    uint dst_stride;
    uint dst_offset;
};

kernel void copy_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                      constant CopyRowsParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.dim) {
        return;
    }
    const uint r = i / p.dim, d = i % p.dim;
    dst[(ulong)r * p.dst_stride + p.dst_offset + d] = src[i];
}

// DFlash-2's dynamic convolution over the block (llama.cpp's build_dflash2_conv):
// out[t][d] = sum over taps k < kernel, k <= t of w[t][k][d] * x[t - k][d], where
// w = base[side][k][d] + coef[t][side][k][d / group] (coef: per token, [side][tap][group]);
// with `residual` the result is added to out. Both float and half copies are written.
struct DflashConvParams {
    uint n;
    uint dim;
    uint group;
    uint taps;
    uint side;
    uint residual;
};

kernel void dflash_conv(device const float* x [[buffer(0)]], device const float* coef [[buffer(1)]],
                        device const float* base [[buffer(2)]], device float* out [[buffer(3)]],
                        device half* out_h [[buffer(4)]], constant DflashConvParams& p [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const uint t = i / p.dim, d = i % p.dim;
    const uint groups = p.dim / p.group;
    float acc = 0.0f;
    for (uint tap = 0; tap < p.taps && tap <= t; ++tap) {
        const uint k = p.side * p.taps + tap;
        const float w = base[k * p.dim + d] + coef[(ulong)t * 2 * p.taps * groups + k * groups + d / p.group];
        acc += w * x[(ulong)(t - tap) * p.dim + d];
    }
    const float v = p.residual ? out[i] + acc : acc;
    out[i] = v;
    out_h[i] = half(v);
}

// The logits scaled (Muse Glimmer's logit scale), then soft-capped unless cap is 0.
kernel void softcap(device float* x [[buffer(0)]], constant uint& count [[buffer(1)]],
                    constant float& cap [[buffer(2)]], constant float& scale [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < count) {
        const float v = x[i] * scale;
        x[i] = cap != 0.0f ? cap * precise::tanh(v / cap) : v;
    }
}

kernel void to_half(device const float* in [[buffer(0)]], device half* out [[buffer(1)]],
                    constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) {
        out[i] = half(in[i]);
    }
}

// LFM2's short convolution. in = [b | c | x] per token (3 * dim); the state
// bx = b * x of every position is kept in `cache`; out = c * sum_k w[d][k] *
// bx[pos + k + 1 - taps] (zero before the start). In-batch positions take bx
// from `in` directly, so the cache writes need no ordering.
struct ConvParams {
    uint n, dim, taps, position0, write_half;
};

kernel void shortconv(device const float* in [[buffer(0)]], device const float* w [[buffer(1)]],
                      device half* cache [[buffer(2)]], device float* out [[buffer(3)]],
                      device half* out_half [[buffer(4)]], constant ConvParams& p [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const uint t = i / p.dim, d = i % p.dim;
    const uint pos = p.position0 + t;
    auto bx_at = [&](uint q) -> float {  // the state at position q
        if (q >= p.position0) {
            const uint tq = q - p.position0;
            return in[tq * 3 * p.dim + d] * in[tq * 3 * p.dim + 2 * p.dim + d];
        }
        return float(cache[q * p.dim + d]);
    };
    cache[pos * p.dim + d] = half(bx_at(pos));
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
        if (pos + k + 1 < p.taps) {
            continue;
        }
        sum += w[d * p.taps + k] * bx_at(pos + k + 1 - p.taps);
    }
    const float v = in[t * 3 * p.dim + p.dim + d] * sum;
    out[i] = v;
    if (p.write_half) {
        out_half[i] = half(v);
    }
}

// ---- Qwen3.5 Gated DeltaNet ---------------------------------------------------
//
// The conv over the fused q|k|v projection: out[t][ch] = silu(sum_k w[ch][k] *
// in(t - taps + 1 + k)[ch]); inputs before the batch come from the ring of the
// last taps - 1 inputs.
struct GdnConvParams {
    uint n, dim, taps;
    uint snap_first;  // gdn_ring: snapshots of the ring before tokens snap_first .. n - 1
};

kernel void gdn_conv(device const float* in [[buffer(0)]], device const float* w [[buffer(1)]],
                     device const float* ring [[buffer(2)]], device float* out [[buffer(3)]],
                     constant GdnConvParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const uint t = i / p.dim, ch = i % p.dim;
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
        const int tt = int(t) - int(p.taps - 1) + int(k);
        const float v = tt >= 0 ? in[uint(tt) * p.dim + ch] : ring[uint(tt + int(p.taps - 1)) * p.dim + ch];
        sum += w[ch * p.taps + k] * v;
    }
    out[i] = sum / (1.0f + exp(-sum));
}

// The ring after the batch (the last taps - 1 inputs) and the snapshot rings
// from before each of tokens snap_first .. n - 1 (slot t - snap_first), all
// written fresh (the old ring is read). Threads: ring size x (1 + snapshots).
kernel void gdn_ring(device const float* in [[buffer(0)]], device const float* ring_old [[buffer(1)]],
                     device float* ring_new [[buffer(2)]], device float* ring_snap [[buffer(3)]],
                     constant GdnConvParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint keep = p.taps - 1, size = keep * p.dim;
    if (i >= size * (1 + p.n - p.snap_first)) {
        return;
    }
    const uint slot = i / size, e = i % size, r = e / p.dim, ch = e % p.dim;
    auto input = [&](int tt) -> float {
        return tt >= 0 ? in[uint(tt) * p.dim + ch] : ring_old[uint(tt + int(keep)) * p.dim + ch];
    };
    if (slot == 0) {
        ring_new[e] = input(int(p.n) - int(keep) + int(r));
    } else {
        const uint t = p.snap_first + slot - 1;
        ring_snap[(ulong)(slot - 1) * size + e] = input(int(t) - int(keep) + int(r));
    }
}

// One threadgroup per head, dim threads (thread j owns value row j of the
// state, stored key-major S[i][j] so a step's reads coalesce), looping over the
// batch's tokens: q and k L2-normalised, S = exp(g) S + k (v - S k)^T beta,
// o = S q, then the gated RMS norm. The state before the last token is copied
// to the snapshot for a one-token rollback.
struct GdnStepParams {
    uint n, qkv_dim, inner, heads, dim, k_off, v_off;
    float eps, q_scale;
    uint k_heads;       // value head h reads key head h % k_heads
    uint sigmoid_gate;  // the output gate is sigmoid(z) (Qwen4), else silu(z)
    uint snap_first;    // the states before tokens snap_first .. n - 1 go to snapshot slots 0 ..
    uint prepared;      // gdn_scan: gdn_prep has normalised q and k and turned alpha and beta into the
                        // gates (a batch); else the scan does it per step (a few tokens: one pass fewer)
};

kernel void gdn_step(device const float* conv [[buffer(0)]], device const float* z [[buffer(1)]],
                     device const float* alpha [[buffer(2)]], device const float* beta [[buffer(3)]],
                     device const float* A [[buffer(4)]], device const float* dt_bias [[buffer(5)]],
                     device const float* norm_w [[buffer(6)]], device float* state [[buffer(7)]],
                     device float* snap [[buffer(8)]], device float* out [[buffer(9)]],
                     device half* out_h [[buffer(10)]], constant GdnStepParams& p [[buffer(11)]],
                     uint h [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float q[256], k[256], v[256], red[3 * 8];
    const uint dim = p.dim, groups = (dim + 31) / 32;
    device float* S = state + h * dim * dim;
    auto reduce = [&](float x, uint slot) -> float {  // the threadgroup's sum of x
        x = simd_sum(x);
        if (lane == 0) {
            red[slot * 8 + sg] = x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint g = 0; g < groups; ++g) {
            total += red[slot * 8 + g];
        }
        return total;
    };
    for (uint t = 0; t < p.n; ++t) {
        device const float* row = conv + t * p.qkv_dim;
        const uint kh = h % p.k_heads;
        q[j] = row[kh * dim + j];
        k[j] = row[p.k_off + kh * dim + j];
        v[j] = row[p.v_off + h * dim + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qq = reduce(q[j] * q[j], 0), kk = reduce(k[j] * k[j], 1);
        const float qs = p.q_scale * rsqrt(qq + p.eps), ks = rsqrt(kk + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every thread has read red before it is reused
        q[j] *= qs;
        k[j] *= ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float a = alpha[t * p.heads + h] + dt_bias[h];
        const float softplus = a > 20.0f ? a : log(1.0f + exp(a));
        const float decay = exp(softplus * A[h]);
        const float b = 1.0f / (1.0f + exp(-beta[t * p.heads + h]));
        if (t >= p.snap_first) {
            device float* Ss = snap + ((ulong)(t - p.snap_first) * p.heads + h) * dim * dim;
            for (uint i = 0; i < dim; ++i) {
                Ss[i * dim + j] = S[i * dim + j];
            }
        }
        float sk = 0.0f;
        for (uint i = 0; i < dim; ++i) {
            const float s = S[i * dim + j] * decay;
            S[i * dim + j] = s;
            sk += s * k[i];
        }
        const float d = (v[j] - sk) * b;
        float o = 0.0f;
        for (uint i = 0; i < dim; ++i) {
            const float s = S[i * dim + j] + k[i] * d;
            S[i * dim + j] = s;
            o += s * q[i];
        }
        const float oo = reduce(o * o, 2);
        const float rms = rsqrt(oo / float(dim) + p.eps);
        const float zz = z[t * p.inner + h * dim + j];
        const float gate = p.sigmoid_gate ? 1.0f / (1.0f + exp(-zz)) : zz / (1.0f + exp(-zz));
        const float val = o * rms * norm_w[j] * gate;
        out[t * p.inner + h * dim + j] = val;
        out_h[t * p.inner + h * dim + j] = half(val);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // before the next token's q/k/v loads
    }
}

// The same recurrence with the state's columns in parallel (state size 128):
// a value column j of a head's state evolves on its own (its update reads k,
// q, v_j, the decay and beta, never another column), so one simdgroup owns
// one column, four rows per lane in registers, and steps through the batch's
// tokens with simd sums. For a few tokens it normalises q and k and computes
// the gates itself; for a batch, gdn_prep does that first (a step of the scan
// is a step of a sequential loop: 6% of a 497-token prompt when it did it
// itself). Only the output norm couples the columns; it runs afterwards
// (gdn_norm). The state is value-major here: S[j][i], column j contiguous.
kernel void gdn_prep(device float* conv [[buffer(0)]], device float* alpha [[buffer(1)]],
                     device float* beta [[buffer(2)]], device const float* A [[buffer(3)]],
                     device const float* dt_bias [[buffer(4)]], constant GdnStepParams& p [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint item = tg * 4 + sg;
    const uint qk_items = p.n * p.k_heads * 2;
    if (item < qk_items) {  // one simdgroup per (token, key head, q or k)
        const uint t = item / (p.k_heads * 2), r = item % (p.k_heads * 2), kh = r / 2, is_k = r % 2;
        device float* v = conv + (ulong)t * p.qkv_dim + (is_k ? p.k_off : 0) + kh * p.dim;
        float sum = 0.0f;
        for (uint i = lane; i < p.dim; i += 32) {
            sum += v[i] * v[i];
        }
        const float scale = (is_k ? 1.0f : p.q_scale) * rsqrt(simd_sum(sum) + p.eps);
        for (uint i = lane; i < p.dim; i += 32) {
            v[i] *= scale;
        }
        return;
    }
    const uint i = (item - qk_items) * 32 + lane;  // then one thread per (token, value head)
    if (i >= p.n * p.heads) {
        return;
    }
    const uint h = i % p.heads;
    const float a = alpha[i] + dt_bias[h];
    const float softplus = a > 20.0f ? a : log(1.0f + exp(a));
    alpha[i] = exp(softplus * A[h]);
    beta[i] = 1.0f / (1.0f + exp(-beta[i]));
}

kernel void gdn_scan(device const float* conv [[buffer(0)]], device const float* alpha [[buffer(1)]],
                     device const float* beta [[buffer(2)]], device float* state [[buffer(3)]],
                     device float* snap [[buffer(4)]], device float* out [[buffer(5)]],
                     constant GdnStepParams& p [[buffer(6)]], device const float* A [[buffer(7)]],
                     device const float* dt_bias [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint item = tg * 4 + sg;  // (head, column)
    if (item >= p.heads * 128) {
        return;
    }
    const uint h = item / 128, j = item % 128, kh = h % p.k_heads;
    device float4* col = (device float4*)(state + (ulong)item * 128);
    float4 s = col[lane];
    const float a_h = A[h], dt_h = dt_bias[h];
    for (uint t = 0; t < p.n; ++t) {
        // q and k L2-normalised (q also scaled) and the gates, here rather than in a
        // pass of their own (each simdgroup holds its key head's q and k anyway).
        device const float* row = conv + (ulong)t * p.qkv_dim;
        float4 q = ((device const float4*)(row + kh * 128))[lane];
        float4 k = ((device const float4*)(row + p.k_off + kh * 128))[lane];
        const float v = row[p.v_off + h * 128 + j];
        float g, b;
        if (p.prepared) {
            g = alpha[t * p.heads + h];
            b = beta[t * p.heads + h];
        } else {
            q *= p.q_scale * rsqrt(simd_sum(dot(q, q)) + p.eps);
            k *= rsqrt(simd_sum(dot(k, k)) + p.eps);
            const float a = alpha[t * p.heads + h] + dt_h;
            g = exp((a > 20.0f ? a : log(1.0f + exp(a))) * a_h);
            b = 1.0f / (1.0f + exp(-beta[t * p.heads + h]));
        }
        if (t >= p.snap_first) {
            ((device float4*)(snap + ((ulong)(t - p.snap_first) * p.heads * 128 + item) * 128))[lane] = s;
        }
        s *= g;
        const float d = (v - simd_sum(dot(s, k))) * b;
        s += k * d;
        const float o = simd_sum(dot(s, q));
        if (lane == 0) {
            out[t * p.inner + h * 128 + j] = o;
        }
    }
    col[lane] = s;
}

// The gated RMS norm of each (token, head) of gdn_scan's output, in place,
// with the half copy: one threadgroup of dim threads per (token, head).
kernel void gdn_norm(device float* out [[buffer(0)]], device half* out_h [[buffer(1)]],
                     device const float* z [[buffer(2)]], device const float* norm_w [[buffer(3)]],
                     constant GdnStepParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                     uint j [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    const uint t = row / p.heads, h = row % p.heads;
    const uint at = t * p.inner + h * p.dim + j;
    const float o = out[at];
    float sum = simd_sum(o * o);
    if (lane == 0) {
        red[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint g = 0; g < (p.dim + 31) / 32; ++g) {
        sum += red[g];
    }
    const float rms = rsqrt(sum / float(p.dim) + p.eps);
    const float zz = z[at];
    const float gate = p.sigmoid_gate ? 1.0f / (1.0f + exp(-zz)) : zz / (1.0f + exp(-zz));
    const float val = o * rms * norm_w[j] * gate;
    out[at] = val;
    out_h[at] = half(val);
}

// Qwen3.5's gated attention: the query projection gives each head's query
// then its gate; the attention output is multiplied by the gate's sigmoid.
struct GateParams {
    uint n, heads, head_dim;
};

kernel void split_qgate(device const float* qg [[buffer(0)]], device float* q [[buffer(1)]],
                        device float* gate [[buffer(2)]], constant GateParams& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    const uint qdim = p.heads * p.head_dim;
    if (i >= p.n * qdim) {
        return;
    }
    const uint t = i / qdim, r = i % qdim, h = r / p.head_dim, d = r % p.head_dim;
    device const float* src = qg + t * 2 * qdim + h * 2 * p.head_dim;
    q[i] = src[d];
    gate[i] = src[p.head_dim + d];
}

kernel void sigmoid_mul(device float* a [[buffer(0)]], device const float* g [[buffer(1)]],
                        device half* a_h [[buffer(2)]], constant uint& count [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= count) {
        return;
    }
    const float v = a[i] / (1.0f + exp(-g[i]));
    a[i] = v;
    a_h[i] = half(v);
}

// Gemma 4's per-layer embedding inputs: ple[l][t][d] = (proj[t][l][d] + table[t][l][d] * table_scale) / sqrt(2),
// where proj has already been scaled and normalised per layer slice.
struct PleParams {
    uint n, layers, dim;
    float table_scale;
};

kernel void ple_combine(device const float* proj [[buffer(0)]], device const float* table [[buffer(1)]],
                        device float* out [[buffer(2)]], constant PleParams& p [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    const uint all = p.layers * p.dim;
    if (i >= p.n * all) {
        return;
    }
    const uint t = i / all, l = (i % all) / p.dim, d = i % p.dim;
    out[(l * p.n + t) * p.dim + d] = (proj[i] + table[i] * p.table_scale) * 0.70710678f;
}

// ---- Q4_0 matrix multiply ---------------------------------------------------

// Blocks are 18 bytes, so the nibble bytes are only 2-byte aligned: a uint
// load there would be rounded down to a 4-byte boundary. Read ushort pairs.
inline uint q4_word(device const Q4Block* blk, uint k) {
    return uint(blk->qs[2 * k]) | (uint(blk->qs[2 * k + 1]) << 16);
}

// Dequantises a block's 32 weights as eight float4s (elements 0-15 then 16-31),
// with the nibbles unpacked by vector shifts.
inline void q4_block_dequant(device const Q4Block* blk, thread float4 (&v)[8]) {
    const float d = float(blk->d);
    for (uint k = 0; k < 4; ++k) {
        const uint w = q4_word(blk, k);
        v[k] = (float4(uint4(w) >> uint4(0, 8, 16, 24) & 0xF) - 8.0f) * d;
        v[4 + k] = (float4(uint4(w) >> uint4(4, 12, 20, 28) & 0xF) - 8.0f) * d;
    }
}

// Q4_0 gemv structured after llama.cpp's mul_vec_q_n_f32: four row streams
// per simdgroup (rows r .. r + 3 of one matrix, or rows r, r + 1 of both the
// gate and up matrices when paired), two simdgroups per threadgroup, 16
// blocks in flight per simdgroup with two lanes per block, each lane taking
// half a block (8 bytes: elements il .. il + 7 and 16 + il .. 16 + il + 7).
// The nibbles are never shifted: the packed 16-bit words are masked and
// multiplied by activations pre-divided by 1, 256, 16 and 4096, and the -8
// offset is applied once per half block through the activations' sum. Rows
// past the end are clamped (read, not written).
constant uint kQ4Rows = 4;

// With p.expert_bytes, activation row t takes expert ids[t]'s matrix of the stack
// (Gemma 4's Q4_0 experts, a few tokens' assignments).
kernel void matmul_q4_0(device const uchar* w0 [[buffer(0)]], device const uchar* w1 [[buffer(1)]],
                        device const uchar* w2 [[buffer(2)]], device const float* x [[buffer(3)]],
                        device float* out0 [[buffer(4)]], device float* out1 [[buffer(5)]],
                        device float* out2 [[buffer(6)]], constant GemvParams& p [[buffer(7)]],
                        device const float* aux [[buffer(8)]], device const uint* ids [[buffer(9)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const bool paired = p.paired != 0;
    constexpr uint R = kQ4Rows, RM = kQ4Rows / 2;
    const uint groups0 = paired ? (p.rows[0] + RM - 1) / RM : (p.rows[0] + R - 1) / R;
    const uint groups1 = paired ? 0 : (p.rows[1] + R - 1) / R, groups2 = paired ? 0 : (p.rows[2] + R - 1) / R;
    const uint item = tg * 2 + sg;
    if (item >= (groups0 + groups1 + groups2) * p.n) {
        return;
    }
    uint group = item / p.n;
    const uint t = item % p.n;
    device const uchar* w;
    device float* out;
    uint rows;
    if (group < groups0) {
        w = w0;
        out = out0;
        rows = p.rows[0];
    } else if (group < groups0 + groups1) {
        group -= groups0;
        w = w1;
        out = out1;
        rows = p.rows[1];
    } else {
        group -= groups0 + groups1;
        w = w2;
        out = out2;
        rows = p.rows[2];
    }
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 18;
    const uint row0 = paired ? group * RM : group * R;
    const ulong expert = p.expert_bytes != 0 ? (ulong)ids[t] * p.expert_bytes : 0;
    device const uchar* stream[R];
    for (uint s = 0; s < R; ++s) {
        const uint r = paired ? row0 + s / 2 : row0 + s;
        device const uchar* base = (paired && (s % 2 == 1)) ? w1 : w;
        stream[s] = base + expert + min(r, rows - 1) * row_bytes;
    }
    const uint ix = lane / 2, il = (lane % 2) * 8;  // block in flight, half of it
    device const float* yb = x + t * p.cols + ix * 32 + il;

    float sumf[R];
    for (uint s = 0; s < R; ++s) {
        sumf[s] = 0.0f;
    }
    for (uint ib = ix; ib < blocks; ib += 16) {
        float yl[16];
        float sumy = 0.0f;
        for (uint i = 0; i < 8; i += 2) {
            sumy += (yb[i] + yb[i + 1]) + (yb[i + 16] + yb[i + 17]);
            yl[i] = yb[i];
            yl[i + 1] = yb[i + 1] / 256.0f;
            yl[i + 8] = yb[i + 16] / 16.0f;
            yl[i + 9] = yb[i + 17] / 4096.0f;
        }
        for (uint s = 0; s < R; ++s) {
            device const Q4Block* blk = (device const Q4Block*)(stream[s] + ib * 18);
            device const ushort* qs = blk->qs + il / 2;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint i = 0; i < 8; i += 2) {
                const uint q = qs[i / 2];
                acc0 += yl[i] * float(q & 0x000F);
                acc1 += yl[i + 1] * float(q & 0x0F00);
                acc2 += yl[i + 8] * float(q & 0x00F0);
                acc3 += yl[i + 9] * float(q & 0xF000);
            }
            sumf[s] += float(blk->d) * ((acc0 + acc1) + (acc2 + acc3) - 8.0f * sumy);
        }
        yb += 32 * 16;
    }
    float total[R];
    for (uint s = 0; s < R; ++s) {
        total[s] = simd_sum(sumf[s]);
    }
    if (lane == 0) {
        if (paired) {
            for (uint i = 0; i < RM; ++i) {
                if (row0 + i < rows) {
                    out[t * rows + row0 + i] = epilogue(p.mode, total[2 * i + 1], total[2 * i]);
                }
            }
        } else {
            for (uint s = 0; s < R; ++s) {
                if (row0 + s < rows) {
                    out[t * rows + row0 + s] = epilogue(p.mode, total[s], aux[t * rows + row0 + s]);
                }
            }
        }
    }
}

// ---- K-quants ----------------------------------------------------------------
//
// Q4_K: 256 values in 144 bytes: half d, half dmin, 12 bytes of 6-bit scales
// and minimums for 8 sub-blocks of 32, 128 bytes of nibbles (chunk c of 32
// bytes holds sub-block 2c in the low nibbles and 2c + 1 in the high).
// Q6_K: 256 values in 210 bytes: 128 bytes of low nibbles, 64 bytes of high
// bit pairs, 16 signed scales (one per 16 values), half d at byte 208.

// Scale and minimum of sub-block j of a Q4_K block.
inline void q4k_scale_min(device const uchar* scales, uint j, thread uint& scale, thread uint& min) {
    if (j < 4) {
        scale = scales[j] & 63;
        min = scales[j + 4] & 63;
    } else {
        scale = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        min = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

// Sub-block `sub` (32 values) of a Q4_K row, as eight float4s.
inline void q4k_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const uchar* blk = row + (sub / 8) * 144;
    const uint j = sub % 8;
    const float d = float(*(device const half*)blk), dmin = float(*(device const half*)(blk + 2));
    uint scale, min;
    q4k_scale_min(blk + 4, j, scale, min);
    const float ds = d * float(scale), dm = dmin * float(min);
    device const uint* q = (device const uint*)(blk + 16 + (j / 2) * 32);  // 4-byte aligned: 144 k + 16 + 32 c
    const uint shift = (j % 2) * 4;
    for (uint k = 0; k < 8; ++k) {
        v[k] = float4(uint4(q[k]) >> (uint4(0, 8, 16, 24) + shift) & 0xF) * ds - dm;
    }
}

// Q5_K: Q4_K with 32 bytes of high bits between the scales and the nibbles
// (bit j of byte i is the fifth bit of value i of sub-block j); 176 bytes.
inline void q5k_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const uchar* blk = row + (sub / 8) * 176;
    const uint j = sub % 8;
    const float d = float(*(device const half*)blk), dmin = float(*(device const half*)(blk + 2));
    uint scale, min;
    q4k_scale_min(blk + 4, j, scale, min);
    const float ds = d * float(scale), dm = dmin * float(min);
    device const uint* qh = (device const uint*)(blk + 16);  // 176 k + 16: 4-byte aligned
    device const uint* q = (device const uint*)(blk + 48 + (j / 2) * 32);
    const uint shift = (j % 2) * 4;
    for (uint k = 0; k < 8; ++k) {
        const uint4 lo = uint4(q[k]) >> (uint4(0, 8, 16, 24) + shift) & 0xF;
        const uint4 hi = (uint4(qh[k]) >> (uint4(0, 8, 16, 24) + j) & 1) << 4;
        v[k] = float4(lo | hi) * ds - dm;
    }
}

// Sub-block `sub` (32 values) of a Q6_K row, as eight float4s.
inline void q6k_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const uchar* blk = row + (sub / 8) * 210;
    const uint j = sub % 8, half_ = j / 4, m = j % 4;
    const float d = float(*(device const half*)(blk + 208));
    const float s0 = d * float(int(as_type<char>(blk[192 + 2 * j]))),
                s1 = d * float(int(as_type<char>(blk[192 + 2 * j + 1])));
    device const ushort* ql = (device const ushort*)(blk + half_ * 64 + (m % 2) * 32);  // 2-byte aligned
    device const ushort* qh = (device const ushort*)(blk + 128 + half_ * 32);
    const uint lshift = (m / 2) * 4, hshift = 2 * m;
    for (uint k = 0; k < 8; ++k) {
        const uint lo = uint(ql[2 * k]) | (uint(ql[2 * k + 1]) << 16);
        const uint hi = uint(qh[2 * k]) | (uint(qh[2 * k + 1]) << 16);
        const uint4 q = (uint4(lo) >> (uint4(0, 8, 16, 24) + lshift) & 0xF) |
                        ((uint4(hi) >> (uint4(0, 8, 16, 24) + hshift) & 3) << 4);
        v[k] = (float4(q) - 32.0f) * (k < 4 ? s0 : s1);
    }
}

// Block `sub` (32 values) of a Q4_1 row (20-byte blocks: half d, half m, 16
// bytes of nibbles; value = d q + m), as eight float4s.
inline void q4_1_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const uchar* blk = row + sub * 20;
    const float d = float(*(device const half*)blk), m = float(*(device const half*)(blk + 2));
    device const uint* q = (device const uint*)(blk + 4);  // 4-byte aligned: 20 k + 4
    for (uint k = 0; k < 4; ++k) {
        v[k] = float4(uint4(q[k]) >> uint4(0, 8, 16, 24) & 0xF) * d + m;
        v[4 + k] = float4(uint4(q[k]) >> uint4(4, 12, 20, 28) & 0xF) * d + m;
    }
}

// Block `sub` of a Q5_0 row (22-byte blocks: half d, 4 bytes holding bit 4 of
// each value, 16 nibble bytes; value = (q - 16) d), as eight float4s.
inline void q5_0_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const uchar* blk = row + sub * 22;
    device const ushort* u = (device const ushort*)blk;  // 2-byte aligned
    const float d = float(as_type<half>(u[0]));
    const uint qh = uint(u[1]) | (uint(u[2]) << 16);
    for (uint k = 0; k < 4; ++k) {
        const uint w = uint(u[3 + 2 * k]) | (uint(u[4 + 2 * k]) << 16);  // nibble bytes 4k .. 4k+3
        const uint4 lo = uint4(w) >> uint4(0, 8, 16, 24) & 0xF, hi = uint4(w) >> uint4(4, 12, 20, 28) & 0xF;
        const uint4 blo = (uint4(qh) >> (uint4(0, 1, 2, 3) + 4 * k) & 1) << 4;      // bits 4k .. 4k+3
        const uint4 bhi = (uint4(qh) >> (uint4(16, 17, 18, 19) + 4 * k) & 1) << 4;  // bits 16+4k ..
        v[k] = (float4(lo | blo) - 16.0f) * d;
        v[4 + k] = (float4(hi | bhi) - 16.0f) * d;
    }
}

// Block `sub` of a Q8_0 row (34-byte blocks: half d, 32 signed bytes), as eight float4s.
inline void q8_0_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const uchar* blk = row + sub * 34;
    device const ushort* u = (device const ushort*)blk;
    const float d = float(as_type<half>(u[0]));
    for (uint k = 0; k < 8; ++k) {
        const uint w = uint(u[1 + 2 * k]) | (uint(u[2 + 2 * k]) << 16);               // bytes 4k .. 4k+3
        const int4 q = (int4(uint4(w) >> uint4(0, 8, 16, 24) & 0xFF) ^ 0x80) - 0x80;  // sign-extend
        v[k] = float4(q) * d;
    }
}

// NVFP4 (format 8, Inkling's experts): 64 values per 36-byte block, four
// UE4M3 scales then 32 bytes of E2M1 codes; sub-block (of 16) s is bytes 8s ..
// 8s + 7, their low nibbles its values 0-7 and the high nibbles 8-15. Decoded
// as ggml's Metal backend does: the scale's top bit ignored, 0x7F reads as 0.
inline float ue4m3_to_float(uint x) {
    if (x == 0x7F) {
        return 0.0f;
    }
    const uint e = (x >> 3) & 0xF, m = x & 7;
    return e == 0 ? float(m) * (1.0f / 512.0f) : as_type<float>(((e + 120) << 23) | (m << 20));
}

// The E2M1 code in the low nibble of n times 2^-14, without a table: the
// magnitude bits land in a half's exponent and mantissa (ggml's Metal decode).
inline half e2m1_scaled(uint n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// The nibbles at `shift` (0: low, 4: high) of a word's four bytes, decoded: 0, 0.5, 1, 1.5, 2, 3, 4, 6, signed.
inline float4 e2m1x4(uint w, uint shift) {
    w >>= shift;
    return float4(half4(e2m1_scaled(w), e2m1_scaled(w >> 8), e2m1_scaled(w >> 16), e2m1_scaled(w >> 24))) * 16384.0f;
}

// Sub-block (of 32) `sub`: half a block, two scaled sub-blocks of 16.
inline void nvfp4_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const uchar* blk = row + (sub / 2) * 36;
    const uint h = sub % 2;
    device const uint* q = (device const uint*)(blk + 4 + 16 * h);
    for (uint s = 0; s < 2; ++s) {
        const float d = ue4m3_to_float(blk[2 * h + s]);
        const uint a = q[2 * s], b = q[2 * s + 1];
        v[4 * s + 0] = e2m1x4(a, 0) * d;
        v[4 * s + 1] = e2m1x4(b, 0) * d;
        v[4 * s + 2] = e2m1x4(a, 4) * d;
        v[4 * s + 3] = e2m1x4(b, 4) * d;
    }
}

// F32 rows (format 9: Inkling's router and loop controllers).
inline void f32_subblock(device const uchar* row, uint sub, thread float4 (&v)[8]) {
    device const float4* x = (device const float4*)(row + sub * 128);
    for (uint k = 0; k < 8; ++k) {
        v[k] = x[k];
    }
}

// Q4G (format 10): a Q4_K matrix whose every super-block has one scale and one minimum
// (Muse Glimmer's), repacked at load with its weights exact. A row: each super-block's 128
// nibble bytes as Q4_K holds them (byte i of 32-byte group g: column 64g + i in the low
// nibble, 64g + 32 + i in the high), then a float bias per super-block (-dmin * min), then
// a half scale (d * scale), padded to 16 bytes; weight = scale * q + bias. 134 bytes per 256
// weights against 144.
inline ulong q4g_row_bytes(uint cols) { return ((ulong)(cols / 2 + cols / 256 * 6) + 15) / 16 * 16; }
inline device const float* q4g_biases(device const uchar* row, uint cols) {
    return (device const float*)(row + cols / 2);
}
inline device const half* q4g_scales(device const uchar* row, uint cols) {
    return (device const half*)(row + cols / 2 + cols / 256 * 4);
}

inline void q4g_subblock(device const uchar* row, uint cols, uint sub, thread float4 (&v)[8]) {
    const uint s = sub / 8, j = sub % 8;
    const float ds = float(q4g_scales(row, cols)[s]), dm = -q4g_biases(row, cols)[s];
    device const uint* q = (device const uint*)(row + s * 128 + (j / 2) * 32);
    const uint shift = (j % 2) * 4;
    for (uint k = 0; k < 8; ++k) {
        v[k] = float4(uint4(q[k]) >> (uint4(0, 8, 16, 24) + shift) & 0xF) * ds - dm;
    }
}

// (the same halves as q4k_half16 gives the Q4_K original: dm is the bias exactly)
inline void q4g_half16(device const uchar* row, uint cols, uint sub, uint high, thread half4 (&v)[4]) {
    const uint s = sub / 8, j = sub % 8;
    const half ds = q4g_scales(row, cols)[s], dm = half(-q4g_biases(row, cols)[s]);
    device const uint* q = (device const uint*)(row + s * 128 + (j / 2) * 32) + high * 4;
    const uint shift = (j % 2) * 4;
    for (uint k = 0; k < 4; ++k) {
        v[k] = half4(uint4(q[k]) >> (uint4(0, 8, 16, 24) + shift) & 0xF) * ds - dm;
    }
}

// Row stride in bytes of a format with 32-value sub-blocks: 2 = Q4_K, 3 = Q6_K, 4 = Q4_1, 5 = Q5_0, 6 = Q8_0, 7 = Q5_K,
// 8 = NVFP4, 9 = F32, 10 = Q4G.
inline ulong subblock_row_bytes(uint format, uint cols) {
    switch (format) {
        case 10:
            return q4g_row_bytes(cols);
        case 2:
            return (ulong)(cols / 256) * 144;
        case 3:
            return (ulong)(cols / 256) * 210;
        case 7:
            return (ulong)(cols / 256) * 176;
        case 4:
            return (ulong)(cols / 32) * 20;
        case 5:
            return (ulong)(cols / 32) * 22;
        case 8:
            return (ulong)(cols / 64) * 36;
        case 9:
            return (ulong)cols * 4;
        default:
            return (ulong)(cols / 32) * 34;
    }
}

inline void subblock_dequant(uint format, device const uchar* row, uint cols, uint sub, thread float4 (&v)[8]) {
    switch (format) {
        case 10:
            q4g_subblock(row, cols, sub, v);
            break;
        case 2:
            q4k_subblock(row, sub, v);
            break;
        case 3:
            q6k_subblock(row, sub, v);
            break;
        case 7:
            q5k_subblock(row, sub, v);
            break;
        case 4:
            q4_1_subblock(row, sub, v);
            break;
        case 5:
            q5_0_subblock(row, sub, v);
            break;
        case 8:
            nvfp4_subblock(row, sub, v);
            break;
        case 9:
            f32_subblock(row, sub, v);
            break;
        default:
            q8_0_subblock(row, sub, v);
            break;
    }
}

// The 16 values [16 high, 16 high + 16) of sub-block `sub` of a Q4_K / Q6_K /
// Q4_1 row as four half4s: what one thread of the tile stages per step.
inline void q4k_half16(device const uchar* row, uint sub, uint high, thread half4 (&v)[4]) {
    device const uchar* blk = row + (sub / 8) * 144;
    const uint j = sub % 8;
    uint scale, min;
    q4k_scale_min(blk + 4, j, scale, min);
    const half ds = half(float(*(device const half*)blk) * float(scale));
    const half dm = half(float(*(device const half*)(blk + 2)) * float(min));
    device const uint* q = (device const uint*)(blk + 16 + (j / 2) * 32) + high * 4;
    const uint shift = (j % 2) * 4;
    for (uint k = 0; k < 4; ++k) {
        v[k] = half4(uint4(q[k]) >> (uint4(0, 8, 16, 24) + shift) & 0xF) * ds - dm;
    }
}

inline void q6k_half16(device const uchar* row, uint sub, uint high, thread half4 (&v)[4]) {
    device const uchar* blk = row + (sub / 8) * 210;
    const uint j = sub % 8, half_ = j / 4, m = j % 4;
    const half scale =
            half(float(*(device const half*)(blk + 208)) * float(int(as_type<char>(blk[192 + 2 * j + high]))));
    device const ushort* ql = (device const ushort*)(blk + half_ * 64 + (m % 2) * 32) + high * 8;
    device const ushort* qh = (device const ushort*)(blk + 128 + half_ * 32) + high * 8;
    const uint lshift = (m / 2) * 4, hshift = 2 * m;
    for (uint k = 0; k < 4; ++k) {
        const uint lo = uint(ql[2 * k]) | (uint(ql[2 * k + 1]) << 16);
        const uint hi = uint(qh[2 * k]) | (uint(qh[2 * k + 1]) << 16);
        const uint4 q = (uint4(lo) >> (uint4(0, 8, 16, 24) + lshift) & 0xF) |
                        ((uint4(hi) >> (uint4(0, 8, 16, 24) + hshift) & 3) << 4);
        v[k] = (half4(q) - 32.0h) * scale;
    }
}

inline void q41_half16(device const uchar* row, uint sub, uint high, thread half4 (&v)[4]) {
    device const uchar* blk = row + sub * 20;
    const half d = *(device const half*)blk, m = *(device const half*)(blk + 2);
    device const uint* q = (device const uint*)(blk + 4);
    const uint shift = high * 4;
    for (uint k = 0; k < 4; ++k) {
        v[k] = half4(uint4(q[k]) >> (uint4(0, 8, 16, 24) + shift) & 0xF) * d + m;
    }
}

inline void q80_half16(device const uchar* row, uint sub, uint high, thread half4 (&v)[4]) {
    device const uchar* blk = row + sub * 34;
    const half d = *(device const half*)blk;
    device const ushort* u = (device const ushort*)(blk + 2 + 16 * high);  // 2-byte aligned: ushort pairs
    for (uint k = 0; k < 4; ++k) {
        const uint w = uint(u[2 * k]) | (uint(u[2 * k + 1]) << 16);
        const int4 q = (int4(uint4(w) >> uint4(0, 8, 16, 24) & 0xFF) ^ 0x80) - 0x80;  // sign-extend
        v[k] = half4(q) * d;
    }
}

inline void subblock_half16(uint format, device const uchar* row, uint cols, uint sub, uint high,
                            thread half4 (&v)[4]) {
    if (format == 10) {
        q4g_half16(row, cols, sub, high, v);
    } else if (format == 6) {
        q80_half16(row, sub, high, v);
    } else if (format == 2) {
        q4k_half16(row, sub, high, v);
    } else if (format == 3) {
        q6k_half16(row, sub, high, v);
    } else if (format == 4) {
        q41_half16(row, sub, high, v);
    } else if (format == 8) {
        device const uchar* blk = row + (sub / 2) * 36;
        const uint h = sub % 2;
        device const uint* q = (device const uint*)(blk + 4 + 16 * h + 8 * high);
        const float d = ue4m3_to_float(blk[2 * h + high]);
        v[0] = half4(e2m1x4(q[0], 0) * d);
        v[1] = half4(e2m1x4(q[1], 0) * d);
        v[2] = half4(e2m1x4(q[0], 4) * d);
        v[3] = half4(e2m1x4(q[1], 4) * d);
    } else if (format == 9) {
        device const float4* x = (device const float4*)(row + sub * 128 + 64 * high);
        for (uint k = 0; k < 4; ++k) {
            v[k] = half4(x[k]);
        }
    } else {  // Q5_0: through the float sub-block (the tile is not its hot path)
        float4 full[8];
        subblock_dequant(format, row, 0, sub, full);  // (Q5_0 only)
        for (uint k = 0; k < 4; ++k) {
            v[k] = half4(full[high * 4 + k]);
        }
    }
}

// A small batch (at most 8 tokens: a speculative round's verification or a
// DFlash block) as one 8-token tile: 64 rows per threadgroup, each simdgroup
// 16 of them for all the tokens (where the 32-token tile would leave two
// simdgroups idle and give the others four times the multiplies). Each step's
// 32 columns: the weights dequantised to halves in threadgroup memory (as the
// tiles do), the tokens' activations (halves) beside them, 8x8 multiplies.
struct Mm8Params {
    uint rows;
    uint cols;
    uint n;
    uint mode;
    uint format;  // as subblock_half16's: 2 = Q4_K, 3 = Q6_K, 4 = Q4_1, 6 = Q8_0
    uint write_half;
};

// Without threadgroup-wide barriers: each simdgroup dequantises its own 16 rows
// into its own slice of threadgroup memory, loads the tokens' activations
// itself, and synchronises with itself only (8% faster than a shared tile with
// barriers; 32 rows a simdgroup was slower).
kernel void matmul_mm8(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                       device float* out [[buffer(2)]], constant Mm8Params& p [[buffer(3)]],
                       device const float* aux [[buffer(4)]], device half* out_half [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 shared4[4 * (16 * 32 + 8 * 32) / 4];
    // this simdgroup's slice: weights (block (kb, rb) at 64 * (kb * 2 + rb), [row % 8][k % 8]),
    // then activations (block kb at 64 * kb, [t % 8][k % 8])
    threadgroup half* sa = (threadgroup half*)shared4 + sg * (16 * 32 + 8 * 32);
    threadgroup half* sb = sa + 16 * 32;
    const uint row0 = tg * 64 + sg * 16;
    const uint blocks = p.cols / 32;
    const uint r = lane / 2, high = lane % 2;
    device const uchar* wrow = w + (ulong)min(row0 + r, p.rows - 1) * subblock_row_bytes(p.format, p.cols);
    threadgroup half4* wdst = (threadgroup half4*)(sa + 64 * ((high * 2) * 2 + r / 8) + 8 * (r % 8));
    const uint t = lane / 4, k0 = (lane % 4) * 8;
    const bool valid = t < p.n;
    device const half4* xsrc = (device const half4*)(x + (ulong)(valid ? t : 0) * p.cols + k0);
    threadgroup half4* xdst = (threadgroup half4*)(sb + 64 * (k0 / 8) + 8 * t);

    simdgroup_float8x8 acc[2] = {simdgroup_float8x8(0.0f), simdgroup_float8x8(0.0f)};
    for (uint b = 0; b < blocks; ++b) {
        half4 kv[4];
        subblock_half16(p.format, wrow, p.cols, b, high, kv);
        const half4 x0 = valid ? xsrc[b * 8] : half4(0.0h), x1 = valid ? xsrc[b * 8 + 1] : half4(0.0h);
        simdgroup_barrier(mem_flags::mem_threadgroup);  // the previous step's loads are done
        wdst[0] = kv[0];
        wdst[1] = kv[1];
        wdst[32] = kv[2];  // the next k block: 64 * 2 halves on
        wdst[33] = kv[3];
        xdst[0] = x0;
        xdst[1] = x1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0; kb < 4; ++kb) {
            simdgroup_half8x8 mb, ma0, ma1;
            simdgroup_load(mb, sb + 64 * kb, 8);
            simdgroup_load(ma0, sa + 64 * (kb * 2), 8, ulong2(0, 0), true);
            simdgroup_load(ma1, sa + 64 * (kb * 2 + 1), 8, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0], mb, ma0, acc[0]);
            simdgroup_multiply_accumulate(acc[1], mb, ma1, acc[1]);
        }
    }
    // [token][row] (8 x 16 floats) in this simdgroup's slice, then its outputs
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* tile = (threadgroup float*)sa;
    simdgroup_store(acc[0], tile, 16);
    simdgroup_store(acc[1], tile + 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 8 * 16; i += 32) {
        const uint tt = i / 16, rr = i % 16;
        if (tt < p.n && row0 + rr < p.rows) {
            const ulong at = (ulong)tt * p.rows + row0 + rr;
            const float v = epilogue(p.mode, tile[i], p.mode == kStore ? 0.0f : aux[at]);
            out[at] = v;
            if (p.write_half) {
                out_half[at] = half(v);
            }
        }
    }
}

// matmul_mm8 for Q4_K rows, after MLX's qmv_mma: no threadgroup staging. Each lane builds
// its own elements of 8 x 8 products from words it reads itself, its 32 weights of a
// 128-column step one 16-byte load: bytes 8 fn .. 8 fn + 15 of the step's 64 code bytes,
// whose low nibbles are 16 consecutive columns from base(fn) = 64 (fn / 4) + 16 ((fn / 2) % 2)
// (of one sub-block) and high nibbles the 16 columns 32 on (of the next). Sub-step
// f = 4w + 2h + j takes nibble h of bytes 4w + j (fragment column fn) and 4w + j + 2 (column
// fn + 1): one shift and mask give both, and one sub-block's scale and minimum. So fragment
// column c at sub-step f stands for column base(c) + 32h + 4w + j + 2 (c % 2), and a lane's
// activations are pairs of columns from base(fm) + 2 (fm % 2) and 32 on. MM8_WK simdgroups
// take every MM8_WK-th step and add their sums at the end; MM8_BN rows a threadgroup. Every
// inner loop must unroll: indexed, the register arrays spill (half the speed). Glimmer's
// gate/up on the M4: 0.82 ms against 0.96 for the staged tile it replaced (0.85 with a
// lane's 32 weights one sub-block, two 16-byte loads of which it used half the nibbles).
constant constexpr int MM8_WK = 4;
constant constexpr int MM8_BN = 32;

// The 8-token tiles' end: the other simdgroups' sums into the first's, which writes
// [token][row] through the epilogue.
template <int TN>
inline void mm8_finish(thread simdgroup_float8x8 (&acc)[TN], threadgroup float* partial, uint sg, uint lane, uint fm,
                       uint fn, uint y_col, constant Mm8Params& p, device const float* aux, device float* out,
                       device half* out_half) {
    if (sg > 0) {
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
            _Pragma("clang loop unroll(full)") for (int jj = 0; jj < 2; ++jj) {
                partial[(((sg - 1) * TN + t) * 2 + jj) * 32 + lane] = acc[t].thread_elements()[jj];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) {
        return;
    }
    _Pragma("clang loop unroll(full)") for (int s = 0; s < MM8_WK - 1; ++s) {
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
            _Pragma("clang loop unroll(full)") for (int jj = 0; jj < 2; ++jj) {
                acc[t].thread_elements()[jj] += partial[((s * TN + t) * 2 + jj) * 32 + lane];
            }
        }
    }
    _Pragma("clang loop unroll(full)") for (int jj = 0; jj < 2; ++jj) {
        if (fn + jj < p.n) {
            _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
                const ulong at = (ulong)(fn + jj) * p.rows + y_col + fm + 8 * t;
                const float v = epilogue(p.mode, acc[t].thread_elements()[jj], p.mode == kStore ? 0.0f : aux[at]);
                out[at] = v;
                if (p.write_half) {
                    out_half[at] = half(v);
                }
            }
        }
    }
}

kernel void matmul_mm8_q4k(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                           device float* out [[buffer(2)]], constant Mm8Params& p [[buffer(3)]],
                           device const float* aux [[buffer(4)]], device half* out_half [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TN = MM8_BN / 8;
    const uint K = p.cols;
    const uint row_bytes = K / 256 * 144;
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint y_col = tg * MM8_BN;
    device const uchar* wl = w + (ulong)(y_col + fm) * row_bytes;
    device const half* x0 = x + (ulong)fn * K + 64 * (fm / 4) + 16 * ((fm / 2) % 2) + 2 * (fm % 2);
    device const half* x1 = x0 + K;
    simdgroup_float8x8 acc[TN];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) { acc[t] = simdgroup_float8x8(0.0f); }
    for (uint k = sg * 128; k < K; k += MM8_WK * 128) {
        half xs0[16], xs1[16];
        _Pragma("clang loop unroll(full)") for (int w4 = 0; w4 < 4; ++w4) {
            const half2 a = *(device const half2*)(x0 + k + 4 * w4), ah = *(device const half2*)(x0 + k + 32 + 4 * w4);
            const half2 b = *(device const half2*)(x1 + k + 4 * w4), bh = *(device const half2*)(x1 + k + 32 + 4 * w4);
            xs0[4 * w4] = a[0];
            xs0[4 * w4 + 1] = a[1];
            xs0[4 * w4 + 2] = ah[0];
            xs0[4 * w4 + 3] = ah[1];
            xs1[4 * w4] = b[0];
            xs1[4 * w4 + 1] = b[1];
            xs1[4 * w4 + 2] = bh[0];
            xs1[4 * w4 + 3] = bh[1];
        }
        // the lane's 16 bytes: group j0 / 2 of the super-block, whose low nibbles are
        // sub-block j0 and high nibbles j0 + 1
        const uint j0 = 2 * ((k % 256) / 64 + fn / 4);
        uint4 ws[TN];
        float ds[TN][2], dm[TN][2];
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
            device const uchar* blk = wl + (ulong)8 * t * row_bytes + (k / 256) * 144;
            ws[t] = *(device const uint4*)(blk + 16 + 64 * ((k % 256) / 128) + 8 * fn);
            const float2 dd = float2(*(device const half2*)blk);
            _Pragma("clang loop unroll(full)") for (int h = 0; h < 2; ++h) {
                uint sc, mn;
                q4k_scale_min(blk + 4, j0 + h, sc, mn);
                ds[t][h] = dd.x * float(sc);
                dm[t][h] = -dd.y * float(mn);
            }
        }
        _Pragma("clang loop unroll(full)") for (int g = 0; g < 4; ++g) {
            simdgroup_half8x8 b[4];
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
                b[i].thread_elements()[0] = xs0[4 * g + i];
                b[i].thread_elements()[1] = xs1[4 * g + i];
            }
            _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
                // word g of the lane's 16 bytes; sub-step i: nibble i / 2 of bytes i % 2 and
                // i % 2 + 2, as halves 1024 + q
                const uint q = ws[t][g];
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
                    const uint pq = (q >> (4 * (i / 2) + 8 * (i % 2))) & 0x000F000F;
                    const half2 v = as_type<half2>(pq | 0x64006400) - half2(1024.0h);
                    simdgroup_half8x8 a;
                    a.thread_elements()[0] = half(fma(float(v.x), ds[t][i / 2], dm[t][i / 2]));
                    a.thread_elements()[1] = half(fma(float(v.y), ds[t][i / 2], dm[t][i / 2]));
                    simdgroup_multiply_accumulate(acc[t], a, b[i], acc[t]);
                }
            }
        }
    }
    threadgroup float partial[(MM8_WK - 1) * TN * 2 * 32];
    mm8_finish<TN>(acc, partial, sg, lane, fm, fn, y_col, p, aux, out, out_half);
}

// matmul_mm8_q4k for Q4G rows: the same lanes, loads and nibble pairs, a step's scale and
// bias from the row's tail.
kernel void matmul_mm8_q4g(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                           device float* out [[buffer(2)]], constant Mm8Params& p [[buffer(3)]],
                           device const float* aux [[buffer(4)]], device half* out_half [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TN = MM8_BN / 8;
    const uint K = p.cols;
    const ulong row_bytes = q4g_row_bytes(K);
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint y_col = tg * MM8_BN;
    device const uchar* wl = w + (ulong)(y_col + fm) * row_bytes;
    device const half* x0 = x + (ulong)fn * K + 64 * (fm / 4) + 16 * ((fm / 2) % 2) + 2 * (fm % 2);
    device const half* x1 = x0 + K;
    simdgroup_float8x8 acc[TN];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) { acc[t] = simdgroup_float8x8(0.0f); }
    for (uint k = sg * 128; k < K; k += MM8_WK * 128) {
        half xs0[16], xs1[16];
        _Pragma("clang loop unroll(full)") for (int w4 = 0; w4 < 4; ++w4) {
            const half2 a = *(device const half2*)(x0 + k + 4 * w4), ah = *(device const half2*)(x0 + k + 32 + 4 * w4);
            const half2 b = *(device const half2*)(x1 + k + 4 * w4), bh = *(device const half2*)(x1 + k + 32 + 4 * w4);
            xs0[4 * w4] = a[0];
            xs0[4 * w4 + 1] = a[1];
            xs0[4 * w4 + 2] = ah[0];
            xs0[4 * w4 + 3] = ah[1];
            xs1[4 * w4] = b[0];
            xs1[4 * w4 + 1] = b[1];
            xs1[4 * w4 + 2] = bh[0];
            xs1[4 * w4 + 3] = bh[1];
        }
        uint4 ws[TN];
        float ds[TN], dm[TN];
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
            device const uchar* wr = wl + 8 * t * row_bytes;
            ws[t] = *(device const uint4*)(wr + k / 2 + 8 * fn);
            ds[t] = float(q4g_scales(wr, K)[k / 256]);
            dm[t] = q4g_biases(wr, K)[k / 256];
        }
        _Pragma("clang loop unroll(full)") for (int g = 0; g < 4; ++g) {
            simdgroup_half8x8 b[4];
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
                b[i].thread_elements()[0] = xs0[4 * g + i];
                b[i].thread_elements()[1] = xs1[4 * g + i];
            }
            _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
                // word g of the lane's 16 bytes; sub-step i: nibble i / 2 of bytes i % 2 and
                // i % 2 + 2, as halves 1024 + q
                const uint q = ws[t][g];
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
                    const uint pq = (q >> (4 * (i / 2) + 8 * (i % 2))) & 0x000F000F;
                    const half2 v = as_type<half2>(pq | 0x64006400) - half2(1024.0h);
                    simdgroup_half8x8 a;
                    a.thread_elements()[0] = half(fma(float(v.x), ds[t], dm[t]));
                    a.thread_elements()[1] = half(fma(float(v.y), ds[t], dm[t]));
                    simdgroup_multiply_accumulate(acc[t], a, b[i], acc[t]);
                }
            }
        }
    }
    threadgroup float partial[(MM8_WK - 1) * TN * 2 * 32];
    mm8_finish<TN>(acc, partial, sg, lane, fm, fn, y_col, p, aux, out, out_half);
}

// matmul_mm8_q4k's design for Q4_0 rows: in a step of 128 columns a lane's 32 weights are
// one whole block of its row (fragment columns fn and fn + 1 at sub-step f: elements f and
// 16 + f, the low and high nibbles of byte f), read as ushorts (18-byte blocks).
kernel void matmul_mm8_q4_0(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                            device float* out [[buffer(2)]], constant Mm8Params& p [[buffer(3)]],
                            device const float* aux [[buffer(4)]], device half* out_half [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int TN = MM8_BN / 8;
    const uint K = p.cols;
    const uint row_bytes = K / 32 * 18;
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint y_col = tg * MM8_BN;
    device const uchar* wl = w + (ulong)(y_col + fm) * row_bytes;
    device const half* x0 = x + (ulong)fn * K + 16 * fm;
    device const half* x1 = x0 + K;
    simdgroup_float8x8 acc[TN];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) { acc[t] = simdgroup_float8x8(0.0f); }
    for (uint k = sg * 128; k < K; k += MM8_WK * 128) {
        half xs0[16], xs1[16];
        _Pragma("clang loop unroll(full)") for (int h = 0; h < 4; ++h) {
            const half4 a = *(device const half4*)(x0 + k + 4 * h);
            const half4 b = *(device const half4*)(x1 + k + 4 * h);
            _Pragma("clang loop unroll(full)") for (int e = 0; e < 4; ++e) {
                xs0[4 * h + e] = a[e];
                xs1[4 * h + e] = b[e];
            }
        }
        ushort qs[TN][8];
        half d[TN];
        _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
            device const Q4Block* blk = (device const Q4Block*)(wl + (ulong)8 * t * row_bytes) + k / 32 + fn / 2;
            d[t] = blk->d;
            _Pragma("clang loop unroll(full)") for (int u = 0; u < 8; ++u) { qs[t][u] = blk->qs[u]; }
        }
        _Pragma("clang loop unroll(full)") for (int g = 0; g < 4; ++g) {
            simdgroup_half8x8 b[4];
            _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
                b[i].thread_elements()[0] = xs0[4 * g + i];
                b[i].thread_elements()[1] = xs1[4 * g + i];
            }
            _Pragma("clang loop unroll(full)") for (int t = 0; t < TN; ++t) {
                _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) {
                    // byte 4g + i: its low nibble (element 4g + i) and high (16 + 4g + i),
                    // as halves 1024 + q, less 1032 (exact), times the scale (one rounding)
                    const uint byte = (uint(qs[t][2 * g + i / 2]) >> (8 * (i % 2))) & 0xFF;
                    const uint pq = (byte & 0xF) | ((byte >> 4) << 16);
                    const half2 v = (as_type<half2>(pq | 0x64006400) - half2(1032.0h)) * d[t];
                    simdgroup_half8x8 a;
                    a.thread_elements()[0] = v.x;
                    a.thread_elements()[1] = v.y;
                    simdgroup_multiply_accumulate(acc[t], a, b[i], acc[t]);
                }
            }
        }
    }
    threadgroup float partial[(MM8_WK - 1) * TN * 2 * 32];
    mm8_finish<TN>(acc, partial, sg, lane, fm, fn, y_col, p, aux, out, out_half);
}

// Embedding rows of a K-quant table: one thread per (token, sub-block of 32).
constant uint kEmbedFormat [[function_constant(3)]];  // 2 = Q4_K, 3 = Q6_K, 4 = Q4_1, 5 = Q5_0, 6 = Q8_0

kernel void embed_k(device const uchar* table [[buffer(0)]], device const int* tokens [[buffer(1)]],
                    device float* out [[buffer(2)]], constant uint& dim [[buffer(3)]],
                    constant float& scale [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint sub = gid.x, t = gid.y;
    device const uchar* row = table + (ulong)tokens[t] * subblock_row_bytes(kEmbedFormat, dim);
    float4 v[8];
    subblock_dequant(kEmbedFormat, row, dim, sub, v);
    device float4* o = (device float4*)(out + t * dim + sub * 32);
    for (uint k = 0; k < 8; ++k) {
        o[k] = v[k] * scale;
    }
}

// Gemv for K-quant matrices, each matrix's format given at run time (so a
// Q4_K q/k and a Q6_K v share one dispatch), with the dispatch shape of
// matmul_q4_0: one simdgroup per two rows and one activation row, 4
// simdgroups per threadgroup over consecutive row pairs, the lanes taking
// 32-value sub-blocks in turn.

// matmul_k compiled for one token and Q4_K matrices only (function constant 8
// set): the token loops and the other formats' path drop out, freeing
// registers (Glimmer's gate/up on the M4: 101 GB/s against 95).
constant bool kQ4kOneSet [[function_constant(8)]];
constant bool kQ4kOne = is_function_constant_defined(kQ4kOneSet) && kQ4kOneSet;
// and for one token of Q4G matrices only (function constant 9)
constant bool kQ4gOneSet [[function_constant(9)]];
constant bool kQ4gOne = is_function_constant_defined(kQ4gOneSet) && kQ4gOneSet;
constant bool kOne = kQ4kOne || kQ4gOne;
constant uint kTokens = kOne ? 1u : 8u;

kernel void matmul_k(device const uchar* w0 [[buffer(0)]], device const uchar* w1 [[buffer(1)]],
                     device const uchar* w2 [[buffer(2)]], device const float* x [[buffer(3)]],
                     device float* out0 [[buffer(4)]], device float* out1 [[buffer(5)]],
                     device float* out2 [[buffer(6)]], constant GemvParams& p [[buffer(7)]],
                     device const float* aux [[buffer(8)]], device const uint* ids [[buffer(9)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const bool paired = p.paired != 0;
    const uint pairs0 = paired ? p.rows[0] : (p.rows[0] + 1) / 2;
    const uint pairs1 = paired ? 0 : (p.rows[1] + 1) / 2, pairs2 = paired ? 0 : (p.rows[2] + 1) / 2;
    // An item is a row pair and a block of tb tokens (tb up to 8, dividing n): the
    // pair's weights are read once for all of the block's tokens.
    const uint tb = kOne ? 1u : max(p.token_block, 1u), blocks_t = p.n / tb;
    const bool split = p.split != 0;
    const uint item = split ? tg : tg * 4 + sg;
    const uint part_k = split ? sg : 0, parts_k = split ? 4 : 1;  // this simdgroup's share of the columns
    if (item >= (pairs0 + pairs1 + pairs2) * blocks_t) {
        return;  // (split: the whole threadgroup)
    }
    uint pair = item / blocks_t;
    const uint t0 = (item % blocks_t) * tb;
    // Experts: an item per assignment row (tb 1), each with its expert. (Grouping a
    // verification's rows by expert, so a shared expert is read once, measured no faster:
    // consecutive tokens share few of their experts.)
    const ulong expert = p.expert_bytes != 0 ? (ulong)ids[t0] * p.expert_bytes : 0;
    device const uchar* w;
    device float* out;
    uint rows, format;
    if (pair < pairs0) {
        w = w0;
        out = out0;
        rows = p.rows[0];
        format = p.formats[0];
    } else if (pair < pairs0 + pairs1) {
        pair -= pairs0;
        w = w1;
        out = out1;
        rows = p.rows[1];
        format = p.formats[1];
    } else {
        pair -= pairs0 + pairs1;
        w = w2;
        out = out2;
        rows = p.rows[2];
        format = p.formats[2];
    }
    const ulong row_bytes = subblock_row_bytes(format, p.cols);
    const uint row0 = paired ? pair : pair * 2;
    const bool two = paired || row0 + 1 < rows;
    device const uchar* wrow0 = w + expert + row0 * row_bytes;
    device const uchar* wrow1 = paired ? w1 + expert + row0 * row_bytes : wrow0 + (two ? row_bytes : 0);
    const uint subs = p.cols / 32;

    // Per token of the block (loops run to 8 and mask, so they unroll and the sums stay in registers).
    float acc0[8], acc1[8];
    for (uint j = 0; j < kTokens; ++j) {
        acc0[j] = 0.0f;
        acc1[j] = 0.0f;
    }
    if (kQ4gOne || (!kQ4kOne && format == 10)) {
        // Q4G: the Q4_K path's lanes and nibbles below, with one scale and a bias a block
        // (the bias multiplies the activations' sum).
        const uint ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
        const uint blocks = p.cols / 256;
        device const half* sc0 = q4g_scales(wrow0, p.cols);
        device const half* sc1 = q4g_scales(wrow1, p.cols);
        device const float* bs0 = q4g_biases(wrow0, p.cols);
        device const float* bs1 = q4g_biases(wrow1, p.cols);
        for (uint ib = ix + 4 * part_k; ib < blocks; ib += 4 * parts_k) {
            ushort wq1[2][4], wq2[2][4];
            for (uint r = 0; r < 2; ++r) {
                device const ushort* q1 =
                        (device const ushort*)((r == 0 ? wrow0 : wrow1) + ib * 128) + 16 * iq + 4 * ir;
                device const ushort* q2 = q1 + 32;
                for (uint i = 0; i < 4; ++i) {
                    wq1[r][i] = q1[i];
                    wq2[r][i] = q2[i];
                }
            }
            const float d[2] = {float(sc0[ib]), float(sc1[ib])}, bias[2] = {bs0[ib], bs1[ib]};
            for (uint j = 0; j < kTokens; ++j) {
                if (j >= tb) {
                    continue;
                }
                device const float* y4 = x + (t0 + j) * p.cols + 64 * iq + 8 * ir + ib * 256;
                float yl[16], yh[16];
                float sumy = 0.0f;
                for (uint i = 0; i < 8; ++i) {
                    yl[i] = y4[i];
                    yl[i + 8] = y4[i + 32];
                    yh[i] = y4[i + 128];
                    yh[i + 8] = y4[i + 160];
                    sumy += (yl[i] + yl[i + 8]) + (yh[i] + yh[i + 8]);
                }
                for (uint r = 0; r < 2; ++r) {
                    float4 lo = 0.0f, hi = 0.0f;
                    for (uint i = 0; i < 4; ++i) {
                        const uint a = wq1[r][i], b = wq2[r][i];
                        lo[0] += yl[2 * i] * float(a & 0x000F);
                        lo[1] += yl[2 * i + 1] * float(a & 0x0F00);
                        lo[2] += yl[2 * i + 8] * float(a & 0x00F0);
                        lo[3] += yl[2 * i + 9] * float(a & 0xF000);
                        hi[0] += yh[2 * i] * float(b & 0x000F);
                        hi[1] += yh[2 * i + 1] * float(b & 0x0F00);
                        hi[2] += yh[2 * i + 8] * float(b & 0x00F0);
                        hi[3] += yh[2 * i + 9] * float(b & 0xF000);
                    }
                    const float v = d[r] * ((lo[0] + hi[0]) + (lo[1] + hi[1]) * (1.0f / 256.0f) +
                                            ((lo[2] + hi[2]) + (lo[3] + hi[3]) * (1.0f / 256.0f)) * (1.0f / 16.0f)) +
                                    bias[r] * sumy;
                    if (r == 0) {
                        acc0[j] += v;
                    } else {
                        acc1[j] += v;
                    }
                }
            }
        }
    } else if (kQ4kOne || format == 2) {
        // Q4_K after llama.cpp's mul_mv_q4_K: four blocks in flight per simdgroup,
        // eight lanes per block. Lane (iq, ir) of a block takes 8-value slices at
        // elements 64 iq + 8 ir (+32, +128, +160): the low and high nibbles of
        // 4 words of chunk iq and of chunk iq + 2, so the nibbles are never
        // shifted (activations are pre-divided by 256 and 16 instead), and the
        // sub-block scales/mins come from 16-bit words of the scale bytes.
        const uint ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
        const uint blocks = p.cols / 256;
        for (uint ib = ix + 4 * part_k; ib < blocks; ib += 4 * parts_k) {
            // Both rows' weights for this lane, read once.
            ushort wq1[2][4], wq2[2][4];
            ushort sc16[2][4];
            float d[2], dmin[2];
            for (uint r = 0; r < 2; ++r) {
                device const uchar* blk = (r == 0 ? wrow0 : wrow1) + ib * 144;
                device const ushort* sc = (device const ushort*)(blk + 4) + iq;
                device const ushort* q1 = (device const ushort*)(blk + 16) + 16 * iq + 4 * ir;
                device const ushort* q2 = q1 + 32;
                // Scales and minimums of sub-blocks 2iq, 2iq+1 (low nibbles) and 2iq+4, 2iq+5 (high):
                // bytes 0,1 scales of 2iq..2iq+1, 2,3 their mins, 4,5 scales of 2iq+4.., 6,7 their mins.
                sc16[r][0] = sc[0] & 0x3f3f;
                sc16[r][1] = sc[2] & 0x3f3f;
                sc16[r][2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
                sc16[r][3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
                for (uint i = 0; i < 4; ++i) {
                    wq1[r][i] = q1[i];
                    wq2[r][i] = q2[i];
                }
                d[r] = float(*(device const half*)blk);
                dmin[r] = float(*(device const half*)(blk + 2));
            }
            for (uint j = 0; j < kTokens; ++j) {
                if (j >= tb) {
                    continue;
                }
                device const float* y4 = x + (t0 + j) * p.cols + 64 * iq + 8 * ir + ib * 256;
                float yl[16], yh[16];
                float4 sumy = 0.0f;
                for (uint i = 0; i < 8; ++i) {
                    yl[i] = y4[i];
                    yl[i + 8] = y4[i + 32];
                    yh[i] = y4[i + 128];
                    yh[i + 8] = y4[i + 160];
                    sumy += float4(yl[i], yl[i + 8], yh[i], yh[i + 8]);
                }
                for (uint r = 0; r < 2; ++r) {
                    thread const uchar* sc8 = (thread const uchar*)sc16[r];
                    float4 lo = 0.0f, hi = 0.0f;
                    for (uint i = 0; i < 4; ++i) {
                        const uint a = wq1[r][i], b = wq2[r][i];
                        lo[0] += yl[2 * i] * float(a & 0x000F);
                        lo[1] += yl[2 * i + 1] * float(a & 0x0F00);
                        lo[2] += yl[2 * i + 8] * float(a & 0x00F0);
                        lo[3] += yl[2 * i + 9] * float(a & 0xF000);
                        hi[0] += yh[2 * i] * float(b & 0x000F);
                        hi[1] += yh[2 * i + 1] * float(b & 0x0F00);
                        hi[2] += yh[2 * i + 8] * float(b & 0x00F0);
                        hi[3] += yh[2 * i + 9] * float(b & 0xF000);
                    }
                    const float v = d[r] * ((lo[0] + lo[1] * (1.0f / 256.0f)) * float(sc8[0]) +
                                            (lo[2] + lo[3] * (1.0f / 256.0f)) * float(sc8[1]) * (1.0f / 16.0f) +
                                            (hi[0] + hi[1] * (1.0f / 256.0f)) * float(sc8[4]) +
                                            (hi[2] + hi[3] * (1.0f / 256.0f)) * float(sc8[5]) * (1.0f / 16.0f)) -
                                    dmin[r] * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3]) +
                                               sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));
                    if (r == 0) {
                        acc0[j] += v;
                    } else {
                        acc1[j] += v;
                    }
                }
            }
        }
    }
    // The other formats: a sub-block per lane, or with fewer sub-blocks than
    // lanes (short rows), `parts` lanes per sub-block taking 8 / parts of its
    // float4s each; the dequantised sub-blocks serve every token of the block.
    const uint parts = subs >= 32 ? 1u : subs >= 16 ? 2u : subs >= 8 ? 4u : 8u, per = 8 / parts;
    for (uint sub = lane / parts + (32 / parts) * part_k; sub < (kOne || format == 2 || format == 10 ? 0u : subs);
         sub += (32 / parts) * parts_k) {
        float4 va[8], vb[8];
        subblock_dequant(format, wrow0, p.cols, sub, va);
        subblock_dequant(format, wrow1, p.cols, sub, vb);
        const uint part = lane % parts;
        for (uint j = 0; j < kTokens; ++j) {
            if (j >= tb) {
                continue;
            }
            device const float4* xrow = (device const float4*)(x + (t0 + j) * p.cols);
            float4 s0 = 0.0f, s1 = 0.0f;
            for (uint i = 0; i < 8; ++i) {  // unrolled; the float4s of other parts are masked out
                const float4 xv = i / per == part ? xrow[sub * 8 + i] : float4(0.0f);
                s0 += va[i] * xv;
                s1 += vb[i] * xv;
            }
            acc0[j] += s0.x + s0.y + s0.z + s0.w;
            acc1[j] += s1.x + s1.y + s1.z + s1.w;
        }
    }
    threadgroup float partial[4][2][8];  // split: each simdgroup's sums
    if (split) {
        for (uint j = 0; j < kTokens; ++j) {
            const float a0 = simd_sum(acc0[j]), a1 = simd_sum(acc1[j]);
            if (lane == 0) {
                partial[sg][0][j] = a0;
                partial[sg][1][j] = a1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) {
            return;
        }
        for (uint j = 0; j < kTokens; ++j) {
            acc0[j] = partial[0][0][j] + partial[1][0][j] + partial[2][0][j] + partial[3][0][j];
            acc1[j] = partial[0][1][j] + partial[1][1][j] + partial[2][1][j] + partial[3][1][j];
        }
    }
    for (uint j = 0; j < kTokens; ++j) {
        if (j >= tb) {
            continue;
        }
        const float a0 = split ? acc0[j] : simd_sum(acc0[j]), a1 = split ? acc1[j] : simd_sum(acc1[j]);
        const uint t = t0 + j;
        if (lane == 0) {
            if (paired) {
                out[t * rows + row0] = epilogue(p.mode, a1, a0);
            } else {
                out[t * rows + row0] = epilogue(p.mode, a0, aux[t * rows + row0]);
                if (two) {
                    out[t * rows + row0 + 1] = epilogue(p.mode, a1, aux[t * rows + row0 + 1]);
                }
            }
        }
    }
}

// Gemv for Q8_0 matrices and one activation row per grid row (tg.y), after
// llama.cpp's kernel_mul_mv_q8_0_f32: a threadgroup per pair of rows (of up to
// three matrices, as matmul_k), its 4 simdgroups taking every fourth group of
// 8 blocks, 4 lanes per block (8 values each), so 32 blocks are in flight and
// a lane's loads are short and contiguous with its neighbours'. The four
// simdgroups' sums are added in threadgroup memory.
kernel void matmul_q8(device const uchar* w0 [[buffer(0)]], device const uchar* w1 [[buffer(1)]],
                      device const uchar* w2 [[buffer(2)]], device const float* x [[buffer(3)]],
                      device float* out0 [[buffer(4)]], device float* out1 [[buffer(5)]],
                      device float* out2 [[buffer(6)]], constant GemvParams& p [[buffer(7)]],
                      device const float* aux [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pairs0 = (p.rows[0] + 1) / 2, pairs1 = (p.rows[1] + 1) / 2;
    uint pair = tg.x;
    const uint t = tg.y;
    device const uchar* w;
    device float* out;
    uint rows;
    if (pair < pairs0) {
        w = w0;
        out = out0;
        rows = p.rows[0];
    } else if (pair < pairs0 + pairs1) {
        pair -= pairs0;
        w = w1;
        out = out1;
        rows = p.rows[1];
    } else {
        pair -= pairs0 + pairs1;
        w = w2;
        out = out2;
        rows = p.rows[2];
    }
    const uint nb = p.cols / 32;
    const ulong row_bytes = (ulong)nb * 34;
    const uint row0 = pair * 2;
    const bool two = row0 + 1 < rows;
    device const uchar* a0 = w + row0 * row_bytes;
    device const uchar* a1 = two ? a0 + row_bytes : a0;
    const uint ix = lane / 4, il = lane % 4;
    device const float* y = x + (ulong)t * p.cols + il * 8;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ib = sg * 8 + ix; ib < nb; ib += 32) {
        device const float4* y4 = (device const float4*)(y + ib * 32);
        const float4 ya = y4[0], yb = y4[1];
        device const uchar* b0 = a0 + ib * 34;
        device const uchar* b1 = a1 + ib * 34;
        device const char* q0 = (device const char*)(b0 + 2 + il * 8);
        device const char* q1 = (device const char*)(b1 + 2 + il * 8);
        const float d0 = float(*(device const half*)b0), d1 = float(*(device const half*)b1);
        const float4 qa0 = float4(q0[0], q0[1], q0[2], q0[3]), qb0 = float4(q0[4], q0[5], q0[6], q0[7]);
        const float4 qa1 = float4(q1[0], q1[1], q1[2], q1[3]), qb1 = float4(q1[4], q1[5], q1[6], q1[7]);
        s0 += (dot(qa0, ya) + dot(qb0, yb)) * d0;
        s1 += (dot(qa1, ya) + dot(qb1, yb)) * d1;
    }
    threadgroup float partial[4][2];
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    if (lane == 0) {
        partial[sg][0] = s0;
        partial[sg][1] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        const float r0 = (partial[0][0] + partial[1][0]) + (partial[2][0] + partial[3][0]);
        out[t * rows + row0] = epilogue(p.mode, r0, aux[t * rows + row0]);
        if (two) {
            const float r1 = (partial[0][1] + partial[1][1]) + (partial[2][1] + partial[3][1]);
            out[t * rows + row0 + 1] = epilogue(p.mode, r1, aux[t * rows + row0 + 1]);
        }
    }
}

// The gemv for short rows (8 or 16 sub-blocks of 32: 256 or 512 columns, as
// Qwen4's mixer up projections and expert down projections), one matrix,
// formats as matmul_k: each lane takes one sub-block of one row, so a
// simdgroup covers 32 / subs rows, and a row's lanes add their sums with
// shuffles. (matmul_k gives a row pair a whole simdgroup, so at 256 columns
// four lanes shared each sub-block, each dequantising all of it.) Token blocks
// and per-row experts as in matmul_k.
kernel void matmul_short(device const uchar* w [[buffer(0)]], device const float* x [[buffer(3)]],
                         device float* out [[buffer(4)]], constant GemvParams& p [[buffer(7)]],
                         device const float* aux [[buffer(8)]], device const uint* ids [[buffer(9)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint rows = p.rows[0], format = p.formats[0];
    const uint subs = p.cols / 32, per = 32 / subs;  // sub-blocks per row (8 or 16), rows per simdgroup
    const uint tb = max(p.token_block, 1u), blocks_t = p.n / tb;
    const uint item = tg * 4 + sg;
    const uint groups = (rows + per - 1) / per;
    if (item >= groups * blocks_t) {
        return;
    }
    const uint t0 = (item % blocks_t) * tb;
    const uint row = (item / blocks_t) * per + lane / subs, sub = lane % subs;
    const bool valid = row < rows;
    const ulong expert = p.expert_bytes != 0 ? (ulong)ids[t0] * p.expert_bytes : 0;  // experts: tb is 1
    float4 v[8];
    subblock_dequant(format, w + expert + (ulong)(valid ? row : 0) * subblock_row_bytes(format, p.cols), p.cols, sub,
                     v);
    for (uint j = 0; j < 8; ++j) {
        if (j >= tb) {
            continue;
        }
        device const float4* xs = (device const float4*)(x + (t0 + j) * p.cols) + sub * 8;
        float4 acc = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            acc += v[i] * xs[i];
        }
        float sum = acc.x + acc.y + acc.z + acc.w;
        for (uint offset = subs / 2; offset > 0; offset /= 2) {  // the row's lanes, a power of two
            sum += simd_shuffle_xor(sum, offset);
        }
        if (sub == 0 && valid) {
            const uint o = (t0 + j) * rows + row;
            out[o] = epilogue(p.mode, sum, aux[o]);
        }
    }
}

// ---- TQ2_0 (ternary) ---------------------------------------------------------
//
// A block is 256 values in 64 bytes of 2-bit codes (0, 1, 2 for -1, 0, +1)
// followed by a half scale: 66 bytes. Byte j + m (j in {0, 32}, m < 32)
// holds, at bits 2l, element j * 4 + 32 * l + m. So 32 consecutive elements
// starting at a multiple of 32 are one bit pair of 32 consecutive bytes.

// Four consecutive ternary codes at bit pair l of a word's bytes, as float4
// in {0, 1, 2}; `bytes` is the word spread over the components (word >> 0,
// 8, 16, 24). The -1 offset is applied by the caller as a subtraction of the
// activations' sum: sum((q - 1) x) = sum(q x) - sum(x).
inline float4 tq2_codes(uint4 bytes, uint l) { return float4(extract_bits(bytes, 2 * l, 2)); }

// Gemv for TQ2_0 matrices, structured after llama.cpp's kernel_mul_mv_tq2_0:
// four row streams per simdgroup (rows r .. r + 3 of one matrix, or rows r,
// r + 1 of both the gate and up matrices when paired), two simdgroups per
// threadgroup, and within a simdgroup four blocks in flight with eight lanes
// per block, each lane taking 4 bytes of each 32-byte half of its block
// (elements 4 htg + 32 l + 128 h, l = 0..3). The decode is float: with v a
// byte as float and f_l = floor(v / 4^l) = q_l + 4 f_{l+1},
// sum_l q_l y_l = sum_l f_l (y_l - 4 y_{l-1}); the coefficients and the
// activation sum (for the -1 offset) are shared by the four rows. Rows past
// the end are clamped (read, not written).
constant uint kTernaryRows = 8;  // row streams per simdgroup (the host dispatches to match)
// Experiment switch for the standalone benchmark (unset in production): 1
// skips the decode and sums the raw bytes, to measure the access pattern's ceiling.
constant uint kTernaryVariant [[function_constant(1)]];
constant bool kTernaryHasVariant = is_function_constant_defined(kTernaryVariant);

kernel void matmul_tq2_0(device const uchar* w0 [[buffer(0)]], device const uchar* w1 [[buffer(1)]],
                         device const uchar* w2 [[buffer(2)]], device const float* x [[buffer(3)]],
                         device float* out0 [[buffer(4)]], device float* out1 [[buffer(5)]],
                         device float* out2 [[buffer(6)]], constant GemvParams& p [[buffer(7)]],
                         device const float* aux [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const bool paired = p.paired != 0;
    constexpr uint R = kTernaryRows;       // row streams per simdgroup
    constexpr uint RM = kTernaryRows / 2;  // rows per matrix when paired
    const uint groups0 = paired ? (p.rows[0] + RM - 1) / RM : (p.rows[0] + R - 1) / R;
    const uint groups1 = paired ? 0 : (p.rows[1] + R - 1) / R, groups2 = paired ? 0 : (p.rows[2] + R - 1) / R;
    const uint item = tg * 2 + sg;
    if (item >= (groups0 + groups1 + groups2) * p.n) {
        return;
    }
    uint group = item / p.n;
    const uint t = item % p.n;
    device const uchar* w;
    device float* out;
    uint rows;
    if (group < groups0) {
        w = w0;
        out = out0;
        rows = p.rows[0];
    } else if (group < groups0 + groups1) {
        group -= groups0;
        w = w1;
        out = out1;
        rows = p.rows[1];
    } else {
        group -= groups0 + groups1;
        w = w2;
        out = out2;
        rows = p.rows[2];
    }
    const uint blocks = p.cols / 256;
    const ulong row_bytes = (ulong)blocks * 66;
    const uint row0 = paired ? group * RM : group * R;
    device const uchar* stream[R];
    for (uint s = 0; s < R; ++s) {
        const uint r = paired ? row0 + s / 2 : row0 + s;
        device const uchar* base = (paired && (s % 2 == 1)) ? w1 : w;
        stream[s] = base + min(r, rows - 1) * row_bytes;
    }
    const uint blk = lane / 8, htg = lane % 8;  // block in flight, lane within it
    device const float4* yb4 = (device const float4*)(x + t * p.cols + 4 * htg + blk * 256);

    float sumf[R];
    for (uint s = 0; s < R; ++s) {
        sumf[s] = 0.0f;
    }
    for (uint ib = blk; ib < blocks; ib += 4) {
        for (uint h = 0; h < 2; ++h) {
            // y_l holds the activations of the lane's 4 bytes at bit pair l; the
            // coefficients are vectors over the 4 bytes, so the decode is 4-wide.
            const float4 y0 = yb4[0 + 32 * h], y1 = yb4[8 + 32 * h], y2 = yb4[16 + 32 * h], y3 = yb4[24 + 32 * h];
            const float4 c1 = y1 - 4.0f * y0, c2 = y2 - 4.0f * y1, c3 = y3 - 4.0f * y2;
            const float4 ysum = (y0 + y1) + (y2 + y3);
            const float sumy = (ysum.x + ysum.y) + (ysum.z + ysum.w);
            // The decode runs in half precision (bytes and their floor divisions
            // are exact in half; the activations lose their low bits, which the
            // perplexity check does not notice), which this GPU issues faster.
            const uint variant = kTernaryHasVariant ? kTernaryVariant : 0;
            // Scaled by 1/64 so that byte x coefficient products stay well inside half's range.
            const half4 hy0 = half4(y0 * (1.0f / 64)), hc1 = half4(c1 * (1.0f / 64)), hc2 = half4(c2 * (1.0f / 64)),
                        hc3 = half4(c3 * (1.0f / 64));
            for (uint s = 0; s < R; ++s) {
                device const uchar* b = stream[s] + ib * 66;
                const half4 v = half4(*(device const packed_uchar4*)(b + 4 * htg + 32 * h));
                if (variant == 1) {  // loads only
                    sumf[s] += float((v.x + v.y) + (v.z + v.w)) + float(*(device const half*)(b + 64));
                    continue;
                }
                half4 r = v * hy0;
                r = fma(floor(v * 0.25h), hc1, r);
                r = fma(floor(v * 0.0625h), hc2, r);
                r = fma(floor(v * 0.015625h), hc3, r);
                const float sum = float((r.x + r.y) + (r.z + r.w)) * 64.0f - sumy;
                sumf[s] += float(*(device const half*)(b + 64)) * sum;
            }
        }
        yb4 += 256;  // 4 blocks on
    }
    float total[R];
    for (uint s = 0; s < R; ++s) {
        total[s] = simd_sum(sumf[s]);
    }
    if (lane == 0) {
        if (paired) {
            for (uint i = 0; i < RM; ++i) {
                if (row0 + i < rows) {
                    out[t * rows + row0 + i] = epilogue(p.mode, total[2 * i + 1], total[2 * i]);
                }
            }
        } else {
            for (uint s = 0; s < R; ++s) {
                if (row0 + s < rows) {
                    out[t * rows + row0 + s] = epilogue(p.mode, total[s], aux[t * rows + row0 + s]);
                }
            }
        }
    }
}

// Batched multiply on simdgroup matrices: each threadgroup (128 threads, 4
// simdgroups) produces a 64-token x 64-row tile of out[t][row], computed as
// X (tokens x k) times W^T (k x rows) so the accumulators store straight to
// the output. Per 32-column step every thread dequantises half a weight
// block and copies 16 activations into threadgroup memory, both laid out as
// contiguous 8x8 blocks (weights [k][row], activations [token][k]) so the
// matrix loads are contiguous; each simdgroup then accumulates a 32-token x
// 32-row quarter with 8x8 matrix multiplies. Each step's loads are issued
// before the previous step's multiplies so they overlap.
// The tile's weight format: 0 = Q4_0, 1 = TQ2_0, 2 = Q4_K, 3 = Q6_K, 4 = Q4_1, 5 = Q5_0, 6 = Q8_0, 7 = Q5_K, 8 = NVFP4,
// 9 = F32 (rounded to half in the tile, as ggml's mul_mm does) (a function constant, so each is its own pipeline).
constant uint kTileFormat [[function_constant(0)]];
// Grouped (a mixture of experts): w is a stack of expert matrices
// p.expert_bytes apart and the activation rows are sorted by expert; tile y
// is entry y of `tiles` (expert, first row, row count <= 32; tile_count of
// them), taking that expert's matrix and those rows. An expert sees only a
// few of a batch's tokens (about 16 of 512 for 8 of 256 experts), so the
// grouped tile is 32 tokens x 64 rows, each simdgroup 16 tokens x 32 rows (as
// ggml's mul_mm_id).
constant bool kGrouped [[function_constant(6)]];
constant bool kIsGrouped = is_function_constant_defined(kGrouped) && kGrouped;
constant uint kGroupTokens [[function_constant(7)]];  // the grouped tile's tokens: 32 (EXPERT_TILE)

kernel void matmul_q4_0_mm(device const uchar* w [[buffer(0)]], device const half* x [[buffer(1)]],
                           device float* out [[buffer(2)]], constant MatmulParams& p [[buffer(3)]],
                           device const float* aux [[buffer(4)]], device half* out_half [[buffer(5)]],
                           device const uint4* tiles [[buffer(6)]], device const uint* tile_count [[buffer(7)]],
                           device const uint* rows_of [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4 shared4[2 * 64 * 32 / 4];  // declared as half4 for the alignment of the vector stores
    threadgroup half* sa =
            (threadgroup half*)shared4;   // weights: block (kb, rb) at 64 * (kb * 8 + rb), [k % 8][row % 8]
    threadgroup half* sb = sa + 64 * 32;  // activations: block (tb, kb) at 64 * (tb * 4 + kb), [t % 8][k % 8]
    uint t0 = tg.y * 64, t_end = p.n;
    ulong expert = 0;
    if (kIsGrouped) {
        if (tg.y >= *tile_count) {
            return;
        }
        const uint4 tile = tiles[tg.y];
        expert = (ulong)tile.x * p.expert_bytes;
        t0 = tile.y;
        t_end = tile.y + tile.z;
    }
    const uint row0 = tg.x * 64;
    const uint blocks = p.cols / 32;  // steps of 32 columns
    const bool ternary = kTileFormat == 1;
    const bool kquant = kTileFormat >= 2;

    simdgroup_float8x8 acc[4][4];  // [token block][row block]
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    const bool narrow = kIsGrouped;                         // kGroupTokens tokens (see above)
    const uint tokens = narrow ? kGroupTokens : 64;         // per tile
    const uint token_blocks = narrow ? tokens / 16 : 4;     // 8-token blocks per simdgroup
    const uint row_blocks = 4;                              // 8-row blocks per simdgroup
    const uint st = (sg / 2) * (narrow ? tokens / 2 : 32);  // this simdgroup's part of the tile: tokens
    const uint sr = (sg % 2) * 32;                          // and rows
    // A grouped tile's simdgroups whose 16 tokens are all past the tile's last do
    // nothing (as in ggml's mul_mm_id): an expert sees about 16 of a batch's tokens.
    const bool active = !narrow || t0 + st < t_end;
    // This thread's weights (row r, the low or high nibbles of the step's
    // block, i.e. k = 0-15 or 16-31) and activation span (token t, columns
    // k0 .. k0 + 15) in each step.
    const uint r = tid / 2, high = tid % 2;
    // (Grouped: token t = tid / 4, columns k0 .. k0 + 7, so 4 neighbouring threads read
    // a token's 32 columns together.)
    const uint t = narrow ? tid / 4 : tid % tokens, k0 = narrow ? (tid % 4) * 8 : (tid / tokens) * (32 * tokens / 128);
    const bool valid = t0 + t < t_end;
    const ulong row_bytes = kTileFormat == 0   ? (ulong)blocks * 18
                            : kTileFormat == 1 ? (ulong)(p.cols / 256) * 66
                                               : subblock_row_bytes(kTileFormat, p.cols);
    // (a last partial tile reads the last row again for the rows past the matrix)
    device const uchar* wrow = w + expert + (ulong)min(row0 + r, p.rows - 1) * row_bytes;
    const uint xrow = t0 + (valid ? t : 0);
    const uint xsource = kIsGrouped && p.gather != 0 ? rows_of[xrow] : xrow;
    device const half4* xsrc = (device const half4*)(x + (ulong)xsource * p.cols + k0);
    threadgroup half* wdst = sa + 64 * ((high * 2) * 8 + r / 8) + r % 8;  // k = high * 16, then + 8 per block
    threadgroup half4* xdst = (threadgroup half4*)(sb + 64 * ((t / 8) * 4 + k0 / 8) + 8 * (t % 8) + k0 % 8);
    const uint shift = high * 4;

    half wd;
    ushort wq[8];
    half4 xv[4];
    uint tl = 0;  // ternary: the bit pair of this step's 32 columns
    half4 kv[4];  // K-quants: this thread's 16 values of the step's sub-block, dequantised at load
    auto load = [&](uint b) {
        if (kquant) {
            subblock_half16(kTileFormat, wrow, p.cols, b, high, kv);
        } else if (ternary) {
            // Columns [32 b, + 32) are bit pair l of bytes j .. j + 31 of block 32 b / 256;
            // this thread's 16 columns are bytes j + 16 high .. + 15: 4 words.
            const uint c0 = b * 32;
            device const uchar* blk = wrow + (c0 / 256) * 66;
            const uint j = ((c0 % 256) / 128) * 32;
            tl = (c0 % 128) / 32;
            wd = *(device const half*)(blk + 64);
            device const ushort* u = (device const ushort*)(blk + j + 16 * high);
            for (uint i = 0; i < 8; ++i) {
                wq[i] = u[i];
            }
        } else {
            device const Q4Block* blk = (device const Q4Block*)(wrow + b * 18);
            wd = blk->d;
            for (uint i = 0; i < 8; ++i) {
                wq[i] = blk->qs[i];
            }
        }
        for (uint k = 0; k < tokens / 16; ++k) {
            xv[k] = valid ? xsrc[b * 8 + k] : half4(0.0h);
        }
    };
    auto store = [&]() {
        for (uint k = 0; k < 4; ++k) {
            const uint wv = uint(wq[2 * k]) | (uint(wq[2 * k + 1]) << 16);
            const half4 v = kquant    ? kv[k]
                            : ternary ? (half4(extract_bits(uint4(wv) >> uint4(0, 8, 16, 24), 2 * tl, 2)) - 1.0h) * wd
                                      : (half4(uint4(wv) >> (uint4(0, 8, 16, 24) + shift) & 0xF) - 8.0h) * wd;
            // Elements 4k .. 4k+3 of this half: k index 4k + j; block 4k/8, row within block 4k%8 + j.
            const uint kb = (4 * k) / 8, kr = (4 * k) % 8;
            wdst[64 * 8 * kb + 8 * kr] = v.x;
            wdst[64 * 8 * kb + 8 * (kr + 1)] = v.y;
            wdst[64 * 8 * kb + 8 * (kr + 2)] = v.z;
            wdst[64 * 8 * kb + 8 * (kr + 3)] = v.w;
        }
        xdst[0] = xv[0];
        if (tokens >= 32) {
            xdst[1] = xv[1];
        }
        if (!narrow) {
            xdst[16] = xv[2];  // next k block: 64 halves = 16 half4 further
            xdst[17] = xv[3];
        }
    };

    // (The grouped tile loads each step's values in the step: the registers the
    // prefetch holds cost it more than the overlap gains.)
    if (!narrow) {
        load(0);
    }
    for (uint b = 0; b < blocks; ++b) {
        if (narrow) {
            load(b);
        }
        store();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!narrow && b + 1 < blocks) {
            load(b + 1);
        }

        for (uint kb = 0; kb < 4; ++kb) {
            if (!active) {
                continue;
            }
            simdgroup_half8x8 ma[4], mb[4];
            for (uint i = 0; i < row_blocks; ++i) {
                simdgroup_load(ma[i], sa + 64 * (kb * 8 + sr / 8 + i), 8);
            }
            for (uint j = 0; j < token_blocks; ++j) {
                simdgroup_load(mb[j], sb + 64 * ((st / 8 + j) * 4 + kb), 8);
            }
            for (uint j = 0; j < token_blocks; ++j) {
                for (uint i = 0; i < row_blocks; ++i) {
                    simdgroup_multiply_accumulate(acc[j][i], mb[j], ma[i], acc[j][i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage through shared memory 32 tokens at a time, apply the epilogue and
    // write the tokens that exist.
    threadgroup float* tile = (threadgroup float*)shared4;  // [token][row], 32 x 64
    for (uint pass = 0; pass < (narrow ? 1u : 2u); ++pass) {
        if (narrow || sg / 2 == pass) {
            for (uint j = 0; j < token_blocks; ++j) {
                for (uint i = 0; i < row_blocks; ++i) {
                    simdgroup_store(acc[j][i], tile + ((narrow ? st : 0) + 8 * j) * 64 + sr + 8 * i, 64);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < (narrow ? tokens : 32u) * 64; i += 128) {
            const uint tt = pass * 32 + i / 64, rr = i % 64;
            if (t0 + tt < t_end && row0 + rr < p.rows) {
                if (p.split != 0 && row0 + rr >= p.split) {
                    device float* rest = (device float*)out_half;
                    rest[(ulong)(t0 + tt) * (p.rows - p.split) + row0 + rr - p.split] = tile[(i / 64) * 64 + rr];
                    continue;
                }
                const ulong o = (ulong)(t0 + tt) * (p.split != 0 ? p.split : p.rows) + row0 + rr;
                const float v = epilogue(p.mode, tile[(i / 64) * 64 + rr], p.mode == kStore ? 0.0f : aux[o]);
                out[o] = v;
                if (p.write_half) {
                    out_half[o] = half(v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- per-head norm, RoPE, cache write ----------------------------------------

// One simdgroup per (token, head). Heads 0 .. head_count-1 are query heads
// (normalised and rotated in place); the rest are key heads (normalised,
// rotated and written to the cache, with the matching value row copied).
template <typename KV>
kernel void qk_norm_rope_t(device float* q [[buffer(0)]], device float* k_stage [[buffer(1)]],
                           device const float* v_stage [[buffer(2)]], device const float* q_norm [[buffer(3)]],
                           device const float* k_norm [[buffer(4)]], device KV* k_cache [[buffer(5)]],
                           device KV* v_cache [[buffer(6)]], constant RopeParams& p [[buffer(7)]],
                           device const float* q_bias [[buffer(8)]], device const float* k_bias [[buffer(9)]],
                           device const float* v_bias [[buffer(10)]], device const float* factors [[buffer(11)]],
                           device float* v_stage_out [[buffer(12)]], device const int* rope_pos [[buffer(13)]],
                           uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint item = tg * 4 + sg;
    const uint heads = p.head_count + (p.has_kv ? p.kv_head_count : 0);
    if (item >= p.n * heads) {
        return;
    }
    const uint t = item / heads, h = item % heads;
    const bool is_query = h < p.head_count;
    const uint kv = h - p.head_count;
    const uint position = p.position0 + t;
    device float* vec =
            is_query ? q + (t * p.head_count + h) * p.head_dim : k_stage + (t * p.kv_head_count + kv) * p.head_dim;
    device const float* norm = is_query ? q_norm : k_norm;

    if (p.has_bias) {
        device const float* bias = is_query ? q_bias + h * p.head_dim : k_bias + kv * p.head_dim;
        for (uint i = lane; i < p.head_dim; i += 32) {
            vec[i] += bias[i];
        }
        if (!is_query) {  // the value head's bias, added in place before the cache copy below
            device float* vs = v_stage_out + (t * p.kv_head_count + kv) * p.head_dim;
            for (uint i = lane; i < p.head_dim; i += 32) {
                vs[i] += v_bias[kv * p.head_dim + i];
            }
        }
    }
    if (p.has_qk_norm) {
        float sum = 0.0f;
        for (uint i = lane; i < p.head_dim; i += 32) {
            sum += vec[i] * vec[i];
        }
        sum = simd_sum(sum);
        const float scale = rsqrt(sum / float(p.head_dim) + p.eps);
        for (uint i = lane; i < p.head_dim; i += 32) {
            vec[i] = vec[i] * scale * norm[i];
        }
    }
    // Only the first rope_dim dimensions rotate (all of them unless the model
    // rotates part of the head, as Phi does); the rotated values take attn_factor.
    const uint half_dim = p.rope_dim / 2;
    const bool mrope = position >= p.mrope_first;
    const int4 mpos = mrope ? rope_position(position, p.mrope_first, rope_pos) : int4(0);
    for (uint i = lane; i < half_dim; i += 32) {
        const float at = mrope ? float(rope_pick(mpos, i, p.sections)) : float(position);
        float theta = at * p.rope_scale * pow(p.rope_base, -2.0f * float(i) / float(p.rope_dim));
        if (p.has_factors) {
            theta /= factors[i];
        }
        const float c = cos(theta) * p.attn_factor, s = sin(theta) * p.attn_factor;
        const uint a = p.neox ? i : 2 * i, b = p.neox ? i + half_dim : 2 * i + 1;
        const float x0 = vec[a], x1 = vec[b];
        vec[a] = x0 * c - x1 * s;
        vec[b] = x0 * s + x1 * c;
    }
    if (!is_query) {
        const uint row = kv_slot(position, p.max_context);
        device KV* kc = kv_row(k_cache, (ulong)kv * p.max_context + row, p.head_dim);
        device KV* vc = kv_row(v_cache, (ulong)kv * p.max_context + row, p.head_dim);
        device const float* vs = v_stage + (t * p.kv_head_count + kv) * p.head_dim;
        float vscale = 1.0f;
        if (p.value_norm) {
            float sum = 0.0f;
            for (uint i = lane; i < p.head_dim; i += 32) {
                sum += vs[i] * vs[i];
            }
            sum = simd_sum(sum);
            vscale = rsqrt(sum / float(p.head_dim) + p.eps);
        }
        for (uint i = lane; i < p.head_dim; i += 32) {
            kv_put(kc, i, vec[i]);
            kv_put(vc, i, vs[i] * vscale);
        }
    }
}

typedef decltype(qk_norm_rope_t<half>) qk_norm_rope_f16_t;
typedef decltype(qk_norm_rope_t<KvQ8>) qk_norm_rope_q8_t;
template [[host_name("qk_norm_rope")]] kernel qk_norm_rope_f16_t qk_norm_rope_t<half>;
// --kv q8: the cache rows in q8_0 (the head size a multiple of 32).
template [[host_name("qk_norm_rope_q8")]] kernel qk_norm_rope_q8_t qk_norm_rope_t<KvQ8>;

// ---- attention --------------------------------------------------------------

// One threadgroup (128 threads) per (block of 8 tokens, key/value head): the
// block's queries for the heads sharing that key/value head are held in
// threadgroup memory, so each cached key and value row is read once for all
// of them. Scores go to a scratch region of 16 rows per threadgroup.
// Head-dimension capacity of the attention kernels: 128, 256 or 512 (a
// function constant, so models with small heads keep the smaller
// threadgroup memory). The batched kernel holds 16 query rows (tokens per
// block * query heads per key/value head, p.block_tokens * group) up to 256
// wide, 8 at 512: 16 KB of queries either way.
constant uint kAttnDim [[function_constant(5)]];
constant uint kMaxQueries = kAttnDim == 512 ? 8 : 16;

kernel void attention(device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]],
                      device const half* v_cache [[buffer(2)]], device float* out [[buffer(3)]],
                      device float* scores [[buffer(4)]], constant AttentionParams& p [[buffer(5)]],
                      device half* out_half [[buffer(6)]], device const uchar* mask [[buffer(7)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half qs[16 * 256];  // kMaxQueries rows of kAttnDim, in half for the matrix unit
    threadgroup float inv_sum[16];
    threadgroup float row_max[16];
    const uint kv_heads = p.kv_head_count;
    const uint all_heads = p.head_count / kv_heads;  // query heads per key/value head
    // Threadgroup: (token block, kv head, head block, split); it takes `group`
    // = p.heads of the kv head's query heads (all of them when they fit).
    const uint split = tg % p.splits;
    const uint hb = (tg / p.splits) % p.head_blocks;
    const uint item = (tg / p.splits) / p.head_blocks;
    const uint block = item / kv_heads, kv = item % kv_heads;
    const uint head0 = kv * all_heads + hb * p.heads;
    const uint group = min(p.heads, all_heads - hb * p.heads);
    const uint t0 = block * p.block_tokens;
    const uint tokens = min(p.block_tokens, p.n - t0);
    const uint queries = tokens * group;
    // This threadgroup's positions: [pos0, visible_last), a slice of what the block's last token sees,
    // from the window start of its first token on (8-aligned; a sliding layer's earlier positions
    // have no weight for any of its tokens).
    const uint first_own = p.position0 + t0 + 1;
    const uint window_start = (p.window != 0 && first_own > p.window) ? (first_own - p.window) / 8 * 8 : 0u;
    const uint pos0 = max(split * p.chunk, window_start);
    const uint visible_last = min(max(p.position0 + t0 + tokens, p.span_end), split * p.chunk + p.chunk);
    device const half* keys = k_cache + (ulong)kv * p.max_context * p.head_dim;
    device const half* values = v_cache + (ulong)kv * p.max_context * p.head_dim;
    // Score rows are indexed from pos0, score_stride apart: a split holds at most
    // SCORE_CHUNK positions (the host splits longer spans). Each
    // threadgroup's region holds the float scores, then the probabilities as
    // halves for the value pass (6 bytes per entry).
    const uint row_stride = p.score_stride;
    device uchar* region = (device uchar*)scores + (ulong)tg * kMaxQueries * row_stride * 6;
    device float* sc = (device float*)region - pos0;
    device half* sch = (device half*)(region + (ulong)kMaxQueries * row_stride * 4) - pos0;

    // Query i is token t0 + i / group, head kv * group + i % group; unused rows are zero.
    for (uint i = tid; i < kMaxQueries * kAttnDim; i += 128) {
        const uint qi = i / kAttnDim, d = i % kAttnDim;
        const uint t = t0 + qi / group, h = head0 + qi % group;
        qs[i] = (qi < queries && d < p.head_dim) ? half(q[(t * p.head_count + h) * p.head_dim + d]) : 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scores as matrix blocks: Q (16 x 128) times the transpose of 8 key rows
    // at a time, on the simdgroup matrix unit. Rows past `queries` and
    // positions past `visible_last` (up to the next multiple of 8) are
    // computed too; they are never read.
    for (uint pos = pos0 + sg * 8; pos < visible_last; pos += 32) {
        simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
        device const half* krows = keys + kv_slot(pos, p.max_context) * p.head_dim;  // 8 rows (a ring's 8 align)
        for (uint d = 0; d < p.head_dim; d += 8) {
            simdgroup_half8x8 kb, q0, q1;
            simdgroup_load(kb, krows + d, p.head_dim, ulong2(0, 0), true);  // transposed: [d][pos]
            simdgroup_load(q0, qs + d, kAttnDim);
            simdgroup_multiply_accumulate(acc0, q0, kb, acc0);
            if (kMaxQueries == 16) {
                simdgroup_load(q1, qs + 8 * kAttnDim + d, kAttnDim);
                simdgroup_multiply_accumulate(acc1, q1, kb, acc1);
            }
        }
        simdgroup_store(acc0, sc + pos, row_stride);
        if (kMaxQueries == 16) {
            simdgroup_store(acc1, sc + 8 * row_stride + pos, row_stride);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax per query row over the positions its token sees; the rest of
    // the row up to the padded end is zeroed (rows past `queries` too) so the
    // value pass can multiply whole 8-position blocks.
    const uint padded = (visible_last + 7) / 8 * 8;
    for (uint qi = sg; qi < kMaxQueries; qi += 4) {
        const uint own = p.position0 + t0 + qi / group + 1;  // positions the query's token has seen
        const uint visible = qi < queries ? min(max(own, p.span_end), visible_last) : 0;
        const uint start = (p.window != 0 && own > p.window) ? own - p.window : 0;  // sliding window
        device float* row = sc + qi * row_stride;
        device half* rowh = sch + qi * row_stride;
        const uint tq = t0 + qi / group;  // the query's token in the dispatch
        float m = -INFINITY;
        for (uint pos = pos0 + lane; pos < visible; pos += 32) {
            if (pos >= start && !qsa_hidden(p, mask, tq, own, pos)) {
                m = max(m, row[pos]);
            }
        }
        m = simd_max(m) * p.scale;  // the row's maximum in scaled units (-inf when it sees nothing here)
        float sum = 0.0f;
        for (uint pos = pos0 + lane; pos < padded; pos += 32) {
            const float e = (pos < visible && pos >= start && !qsa_hidden(p, mask, tq, own, pos))
                                    ? exp(row[pos] * p.scale - m)
                                    : 0.0f;
            rowh[pos] = half(e);
            sum += e;
        }
        sum = simd_sum(sum);
        if (lane == 0) {
            inv_sum[qi] = qi < queries && sum > 0.0f ? 1.0f / sum : 0.0f;
            row_max[qi] = m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted values on the matrix unit: P (16 queries x 8 positions) times
    // V (8 positions x 32 dimensions) per simdgroup, each simdgroup taking a
    // 32-dimension slice of a 128-dimension half (two halves for 256-wide
    // heads); rows past `queries` and positions past `visible_last` carry
    // zero weights.
    threadgroup float stage[16 * 128];  // kMaxQueries rows
    for (uint dbase = 0; dbase < p.head_dim; dbase += 128) {
        const uint d0 = dbase + sg * 32;
        simdgroup_float8x8 acc[2][4];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                acc[i][j] = simdgroup_float8x8(0.0f);
            }
        }
        if (d0 < p.head_dim) {
            for (uint pos = pos0; pos < visible_last; pos += 8) {
                simdgroup_half8x8 pb[2], vb[4];
                simdgroup_load(pb[0], sch + pos, row_stride);
                if (kMaxQueries == 16) {
                    simdgroup_load(pb[1], sch + 8 * row_stride + pos, row_stride);
                }
                device const half* vrows = values + kv_slot(pos, p.max_context) * p.head_dim + d0;
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(vb[j], vrows + j * 8, p.head_dim);
                }
                for (uint i = 0; i < (kMaxQueries == 16 ? 2u : 1u); ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], pb[i], vb[j], acc[i][j]);
                    }
                }
            }
        }
        // Stage [query][dim slice] and write the queries that exist, normalised.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], stage + (8 * i) * 128 + (sg * 32) + j * 8, 128);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint dims = min(128u, p.head_dim - dbase);
        if (p.splits > 1) {
            // Partial result for attention_combine: unnormalised sums with the
            // row's maximum and denominator, at [token][head][split].
            for (uint i = tid; i < queries * dims; i += 128) {
                const uint qi = i / dims, d = dbase + i % dims;
                const uint t = t0 + qi / group, h = head0 + qi % group;
                const ulong slot = ((ulong)t * p.head_count + h) * p.splits + split;
                out[slot * (p.head_dim + 2) + d] = stage[qi * 128 + d - dbase];
                if (d == 0) {
                    out[slot * (p.head_dim + 2) + p.head_dim] = row_max[qi];
                    out[slot * (p.head_dim + 2) + p.head_dim + 1] = inv_sum[qi] > 0.0f ? 1.0f / inv_sum[qi] : 0.0f;
                }
            }
            continue;
        }
        for (uint i = tid; i < queries * dims; i += 128) {
            const uint qi = i / dims, d = dbase + i % dims;
            const uint t = t0 + qi / group, h = head0 + qi % group;
            const float v = stage[qi * 128 + d - dbase] * inv_sum[qi];
            out[(t * p.head_count + h) * p.head_dim + d] = v;
            if (p.write_half) {
                out_half[(t * p.head_count + h) * p.head_dim + d] = half(v);
            }
        }
    }
}

// Attention for a few tokens: one threadgroup (4 simdgroups) per (token,
// key/value head, split). Each simdgroup walks a quarter of the split's
// positions; the lanes hold 4 dimensions each, so a key or value row is one
// coalesced 512-byte read serving every query head of the group. Writes the
// same partials as the batched kernel for attention_combine.
constant uint kSmallChunk = 128;  // positions per split (the host dispatches ceil((visible - base) / kSmallChunk))
// Query heads per key/value head the small kernel handles: 8 with 128-wide
// heads, 4 with 256-wide ones (the per-simdgroup sums must fit threadgroup memory).
constant uint kD4 = kAttnDim / 128;  // float4s per lane
constant uint kMaxGroup = 8 / kD4;   // query heads per threadgroup: 8, 4 or 2

template <typename KV>
kernel void attention_small_t(device const float* q [[buffer(0)]], device const KV* k_cache [[buffer(1)]],
                              device const KV* v_cache [[buffer(2)]], device float* partial [[buffer(3)]],
                              constant AttentionParams& p [[buffer(4)]], device const uchar* mask [[buffer(5)]],
                              device const uint* list [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[8 * kSmallChunk];
    // Per-simdgroup value sums: slot g * kD4 + j holds query g's float4 j of each lane (16 KB either way).
    threadgroup float4 part[4][8][32];
    threadgroup float stats[8][2];  // max, sum per query
    // Threadgroup: (token, kv head, head block, split); the head block takes
    // query heads hb * kMaxGroup .. of the kv head's group.
    const uint all_heads = p.head_count / p.kv_head_count;
    const uint split = tg % p.splits;
    const uint hb = (tg / p.splits) % p.head_blocks;
    const uint item = (tg / p.splits) / p.head_blocks;
    const uint t = item / p.kv_head_count, kv = item % p.kv_head_count;
    const uint head0 = kv * all_heads + hb * kMaxGroup;  // first query head of this threadgroup
    const uint group = min(kMaxGroup, all_heads - hb * kMaxGroup);
    const uint own = p.position0 + t + 1;
    // span_end: every query sees the positions before it (a DFlash block sees all of
    // itself); the sliding window still starts from the query's own position.
    const uint visible = max(own, p.span_end);
    const uint start = (p.window != 0 && own > p.window) ? own - p.window : 0;  // sliding window
    // Indices i in pos0 .. end, the split's, name positions at(i): themselves, or listed (see AttentionParams).
    const bool listed = p.listed != 0;
    const uint lblocks = listed ? visible / p.qsa_block : 0;
    const uint lcount = min(lblocks, p.qsa_blocks) * p.qsa_block;  // listed positions
    device const uint* own_list = list + (ulong)t * p.mask_stride;
    auto at = [&](uint i) -> uint {
        if (!listed) {
            return i;
        }
        return i < lcount ? own_list[i / p.qsa_block] * p.qsa_block + i % p.qsa_block
                          : lblocks * p.qsa_block + (i - lcount);
    };
    const uint count_all = listed ? lcount + (visible - lblocks * p.qsa_block) : visible;
    const uint pos0 = p.base + split * kSmallChunk, end = min(count_all, pos0 + kSmallChunk);
    const uint first = listed ? pos0 : max(pos0, start);  // first index this split scores
    device const KV* keys = kv_row(k_cache, (ulong)kv * p.max_context, p.head_dim);
    device const KV* values = kv_row(v_cache, (ulong)kv * p.max_context, p.head_dim);
    // Lane dimensions: 4 at lane * 4, and for 256-wide heads 4 more at 128 + lane * 4.
    const uint d4 = lane * 4;
    const bool has_dim = d4 < p.head_dim;

    float4 qv[8];  // slot g * kD4 + j
    for (uint g = 0; g < kMaxGroup; ++g) {
        for (uint j = 0; j < kD4; ++j) {
            qv[g * kD4 + j] =
                    (g < group && has_dim)
                            ? *(device const float4*)(q + (t * p.head_count + head0 + g) * p.head_dim + d4 + 128 * j)
                            : float4(0.0f);
        }
    }

    // Scores: this simdgroup's positions are first + sg, + 4, + 8, ...
    for (uint i = first + sg; i < end; i += 4) {
        const uint pos = at(i);
        if (!listed && qsa_hidden(p, mask, t, visible, pos)) {  // sparse attention: not read (its weight is 0)
            if (lane == 0) {
                for (uint g = 0; g < group; ++g) {
                    sc[g * kSmallChunk + i - pos0] = -INFINITY;
                }
            }
            continue;
        }
        float4 k[4];
        for (uint j = 0; j < kD4; ++j) {
            k[j] = has_dim ? kv_get4(kv_at(keys, kv_slot(pos, p.max_context), p.head_dim), d4 + 128 * j) : float4(0.0f);
        }
        for (uint g = 0; g < group; ++g) {
            float dotp = 0.0f;
            for (uint j = 0; j < kD4; ++j) {
                dotp += dot(qv[g * kD4 + j], k[j]);
            }
            const float s = simd_sum(dotp) * p.scale;
            if (lane == 0) {
                sc[g * kSmallChunk + i - pos0] = s;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax statistics per query over the split's scored positions (simdgroup sg handles queries sg, sg + 4).
    const uint lo = first < end ? first - pos0 : 0, count = first < end ? end - pos0 : 0;
    for (uint g = sg; g < group; g += 4) {
        float m = -INFINITY;
        for (uint i = lo + lane; i < count; i += 32) {
            m = max(m, sc[g * kSmallChunk + i]);
        }
        m = simd_max(m);
        float sum = 0.0f;
        for (uint i = lo + lane; i < count; i += 32) {
            const float e = m == -INFINITY ? 0.0f : exp(sc[g * kSmallChunk + i] - m);  // all hidden: no weight
            sc[g * kSmallChunk + i] = e;
            sum += e;
        }
        sum = simd_sum(sum);
        if (lane == 0) {
            stats[g][0] = m;
            stats[g][1] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted values over the same positions, then the 4 simdgroups' sums are added.
    float4 acc[8];  // slot g * kD4 + j
    for (uint i = 0; i < 8; ++i) {
        acc[i] = float4(0.0f);
    }
    for (uint i = first + sg; i < end; i += 4) {
        const uint pos = at(i);
        if (!listed && qsa_hidden(p, mask, t, visible, pos)) {
            continue;  // weight 0: adding 0 * v changes nothing
        }
        float4 v[4];
        for (uint j = 0; j < kD4; ++j) {
            v[j] = has_dim ? kv_get4(kv_at(values, kv_slot(pos, p.max_context), p.head_dim), d4 + 128 * j)
                           : float4(0.0f);
        }
        for (uint g = 0; g < group; ++g) {
            const float w = sc[g * kSmallChunk + i - pos0];
            for (uint j = 0; j < kD4; ++j) {
                acc[g * kD4 + j] += w * v[j];
            }
        }
    }
    for (uint g = 0; g < group; ++g) {
        for (uint j = 0; j < kD4; ++j) {
            part[sg][g * kD4 + j][lane] = acc[g * kD4 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = sg; g < group; g += 4) {
        if (!has_dim) {
            break;
        }
        const ulong slot = ((ulong)t * p.head_count + head0 + g) * p.splits + split;
        device float* o = partial + slot * (p.head_dim + 2);
        for (uint j = 0; j < kD4; ++j) {
            const uint e = g * kD4 + j;
            const float4 total = part[0][e][lane] + part[1][e][lane] + part[2][e][lane] + part[3][e][lane];
            *(device float4*)(o + d4 + 128 * j) = total;
        }
        if (lane == 0) {
            o[p.head_dim] = stats[g][0];
            o[p.head_dim + 1] = stats[g][1];
        }
    }
}

typedef decltype(attention_small_t<half>) attention_small_f16_t;
typedef decltype(attention_small_t<KvQ8>) attention_small_q8_t;
template [[host_name("attention_small")]] kernel attention_small_f16_t attention_small_t<half>;
template [[host_name("attention_small_q8")]] kernel attention_small_q8_t attention_small_t<KvQ8>;

// --kv q8, a batch: the batched kernel reads halves, so a layer's q8_0 rows
// (positions below p.end, every kv head) are first widened into half rows of
// the same layout. One thread per 4 values.
struct KvWidenParams {
    uint kv_heads;
    uint max_context;
    uint head_dim;
    uint end;
};

kernel void kv_widen_q8(device const KvQ8* k_cache [[buffer(0)]], device const KvQ8* v_cache [[buffer(1)]],
                        device half* k_out [[buffer(2)]], device half* v_out [[buffer(3)]],
                        constant KvWidenParams& p [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    const uint per_row = p.head_dim / 4;
    if (id >= p.kv_heads * p.end * per_row) {
        return;
    }
    const uint d = id % per_row * 4, r = id / per_row;
    const ulong row = (ulong)(r / p.end) * p.max_context + r % p.end;
    *(device half4*)(kv_row(k_out, row, p.head_dim) + d) = half4(kv_get4(kv_row(k_cache, row, p.head_dim), d));
    *(device half4*)(kv_row(v_out, row, p.head_dim) + d) = half4(kv_get4(kv_row(v_cache, row, p.head_dim), d));
}

// Attention for a drafted round (2 to 8 tokens) or a prompt, heads of D = 64 or 128: one
// threadgroup per (block of p.block_tokens tokens, key/value head, split of p.chunk positions
// from p.base) holding the block's queries of that head (at most 128 rows: row i token
// i / group and head i % group), one simdgroup per 8 rows, so each key and value row is read
// once a block (a drafted round is one block; the batched kernel reads a row once for 16
// query rows, the small one once a token and 8 heads). Per 32 positions the keys and values are staged
// in threadgroup memory; the scores and the weighted values are 8 x 8 products on the matrix
// unit and the softmax runs online in registers (a row's elements of a fragment sit on the 4
// lanes that differ in bits 0 and 3). Writes attention_combine's partials, or with one split
// the normalised result.
template <uint D>
kernel void attention_round(device const float* q [[buffer(0)]], device const half* k_cache [[buffer(1)]],
                            device const half* v_cache [[buffer(2)]], device float* partial [[buffer(3)]],
                            constant AttentionParams& p [[buffer(4)]], device float* result [[buffer(5)]],
                            device half* result_half [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
    constexpr uint DB = D / 8;
    threadgroup half ks[32 * D];
    threadgroup half vs[32 * D];
    const uint group = p.head_count / p.kv_head_count;
    const uint split = tg % p.splits, kv = (tg / p.splits) % p.kv_head_count;
    const uint t0 = tg / (p.splits * p.kv_head_count) * p.block_tokens;
    const uint tokens = min(p.block_tokens, p.n - t0);
    const uint rows = tokens * group;
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    // the lane's query row (fm of the simdgroup's 8), its token and head
    const uint row = sg * 8 + fm;
    const bool live = row < rows;
    const uint t = t0 + (live ? row / group : 0), h = kv * group + (live ? row % group : 0);
    const uint own = p.position0 + t + 1;
    const uint visible = live ? max(own, p.span_end) : 0;
    const uint start = (p.window != 0 && own > p.window) ? own - p.window : 0;  // sliding window
    // the block's positions: from its first token's window start (8-aligned) to its last token
    const uint first_own = p.position0 + t0 + 1;
    const uint block_start = (p.window != 0 && first_own > p.window) ? (first_own - p.window) / 8 * 8 : 0;
    const uint pos0 = max(p.base + split * p.chunk, block_start);
    const uint pos_end = min(p.base + split * p.chunk + p.chunk, max(p.position0 + t0 + tokens, p.span_end));
    device const half* keys = k_cache + (ulong)kv * p.max_context * D;
    device const half* values = v_cache + (ulong)kv * p.max_context * D;

    simdgroup_half8x8 qf[DB];
    device const float* qrow = q + ((ulong)t * p.head_count + h) * D;
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < DB; ++j) {
        qf[j].thread_elements()[0] = live ? half(qrow[8 * j + fn]) : 0.0h;
        qf[j].thread_elements()[1] = live ? half(qrow[8 * j + fn + 1]) : 0.0h;
    }
    simdgroup_float8x8 o[DB];
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < DB; ++j) { o[j] = simdgroup_float8x8(0.0f); }
    float m = -INFINITY, l = 0.0f;  // the row's running maximum (scaled scores) and sum

    for (uint b = pos0; b < pos_end; b += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous block's reads are done
        for (uint i = tid; i < 32 * D / 8; i += 32 * sgs) {
            const uint r = i / (D / 8), c = (i % (D / 8)) * 8;
            const bool ok = b + r < pos_end;
            const ulong slot = (ulong)kv_slot(ok ? b + r : b, p.max_context) * D + c;
            *(threadgroup uint4*)(ks + r * D + c) = ok ? *(device const uint4*)(keys + slot) : uint4(0);
            *(threadgroup uint4*)(vs + r * D + c) = ok ? *(device const uint4*)(values + slot) : uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg * 8 >= rows) {
            continue;
        }
        simdgroup_float8x8 sc[4];
        _Pragma("clang loop unroll(full)") for (uint c = 0; c < 4; ++c) {
            sc[c] = simdgroup_float8x8(0.0f);
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < DB; ++j) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, ks + c * 8 * D + 8 * j, D, ulong2(0, 0), true);  // [d][pos]
                simdgroup_multiply_accumulate(sc[c], qf[j], kb, sc[c]);
            }
        }
        // the lane's 8 scores: fragment c, element e is position b + 8c + fn + e
        float sv[8];
        float mx = -INFINITY;
        _Pragma("clang loop unroll(full)") for (uint c = 0; c < 4; ++c) {
            _Pragma("clang loop unroll(full)") for (uint e = 0; e < 2; ++e) {
                const uint pos = b + 8 * c + fn + e;
                const bool seen = pos < visible && pos >= start && pos < pos_end;
                sv[2 * c + e] = seen ? sc[c].thread_elements()[e] * p.scale : -INFINITY;
                mx = max(mx, sv[2 * c + e]);
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 8));
        const float mn = max(m, mx);
        const float alpha = mn == -INFINITY ? 1.0f : exp(m - mn);
        simdgroup_half8x8 pf[4];
        float ps = 0.0f;
        _Pragma("clang loop unroll(full)") for (uint c = 0; c < 4; ++c) {
            _Pragma("clang loop unroll(full)") for (uint e = 0; e < 2; ++e) {
                const float w = sv[2 * c + e] == -INFINITY ? 0.0f : exp(sv[2 * c + e] - mn);
                ps += w;
                pf[c].thread_elements()[e] = half(w);
            }
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * alpha + ps;
        m = mn;
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < DB; ++j) {
            o[j].thread_elements()[0] *= alpha;
            o[j].thread_elements()[1] *= alpha;
            _Pragma("clang loop unroll(full)") for (uint c = 0; c < 4; ++c) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, vs + c * 8 * D + 8 * j, D);  // [pos][d]
                simdgroup_multiply_accumulate(o[j], pf[c], vb, o[j]);
            }
        }
    }
    if (!live) {
        return;
    }
    if (p.splits == 1) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        device float* res = result + ((ulong)t * p.head_count + h) * D;
        device half* resh = result_half + ((ulong)t * p.head_count + h) * D;
        _Pragma("clang loop unroll(full)") for (uint j = 0; j < DB; ++j) {
            _Pragma("clang loop unroll(full)") for (uint e = 0; e < 2; ++e) {
                const float v = o[j].thread_elements()[e] * inv;
                res[8 * j + fn + e] = v;
                if (p.write_half) {
                    resh[8 * j + fn + e] = half(v);
                }
            }
        }
        return;
    }
    const ulong slot = ((ulong)t * p.head_count + h) * p.splits + split;
    device float* out = partial + slot * (D + 2);
    _Pragma("clang loop unroll(full)") for (uint j = 0; j < DB; ++j) {
        out[8 * j + fn] = o[j].thread_elements()[0];
        out[8 * j + fn + 1] = o[j].thread_elements()[1];
    }
    if (fn == 0) {
        out[D] = m;
        out[D + 1] = l;
    }
}

template [[host_name("attention_round_64")]] [[kernel]] decltype(attention_round<64>) attention_round<64>;
template [[host_name("attention_round_128")]] [[kernel]] decltype(attention_round<128>) attention_round<128>;

// Merges the splits' partial softmax sums: one simdgroup per (token, head).
kernel void attention_combine(device const float* partial [[buffer(0)]], device float* out [[buffer(1)]],
                              constant AttentionParams& p [[buffer(2)]], device half* out_half [[buffer(3)]],
                              uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint item = tg * 4 + sg;  // token * head_count + head
    if (item >= p.n * p.head_count) {
        return;
    }
    device const float* parts = partial + (ulong)item * p.splits * (p.head_dim + 2);
    float m = -INFINITY;
    for (uint s = 0; s < p.splits; ++s) {
        m = max(m, parts[s * (p.head_dim + 2) + p.head_dim]);
    }
    float denom = 0.0f;
    for (uint s = 0; s < p.splits; ++s) {
        const float ms = parts[s * (p.head_dim + 2) + p.head_dim];
        if (ms > -INFINITY) {
            denom += parts[s * (p.head_dim + 2) + p.head_dim + 1] * exp(ms - m);
        }
    }
    for (uint d = lane; d < p.head_dim; d += 32) {
        float acc = 0.0f;
        for (uint s = 0; s < p.splits; ++s) {
            const float ms = parts[s * (p.head_dim + 2) + p.head_dim];
            if (ms > -INFINITY) {
                acc += parts[s * (p.head_dim + 2) + d] * exp(ms - m);
            }
        }
        const float v = acc / denom;
        out[(ulong)item * p.head_dim + d] = v;
        if (p.write_half) {
            out_half[(ulong)item * p.head_dim + d] = half(v);
        }
    }
}

// ---- Qwen4 MoE --------------------------------------------------------------
//
// The residual is `streams` streams of `dim` per token ([token][stream][dim]).
// A hyper-connection mixer: each stream RMS-normalised with its own weight
// (hc_norm), a low-rank projection of all streams, SiLU of it over the stream
// count (hc_low), the up projection, then the streams gated by its sigmoid and
// averaged into the block input (hc_merge). The block's output goes back into
// every stream weighted by 2 sigmoid(inject / streams) (hc_combine).
struct HcParams {
    uint n;        // tokens (hc_merge: output rows, from token `first` on)
    uint dim;      // values per stream
    uint streams;  // streams per token
    uint first;    // hc_merge: the first source token
    float eps;
    float inv;  // 1 / streams (ngram_gate: 1 / sqrt(dim))
};

// The threadgroup's sum of x (256 threads, 8 simdgroups); `scratch` holds 8 floats.
inline float group_sum(float x, threadgroup float* scratch, uint lane, uint sg) {
    x = simd_sum(x);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // earlier readers of scratch are done
    if (lane == 0) {
        scratch[sg] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        total += scratch[i];
    }
    return total;
}

// One threadgroup (256 threads) per (token, stream) row.
kernel void hc_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device float* out [[buffer(2)]], device half* out_h [[buffer(3)]],
                    constant HcParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    device const float* in = x + (ulong)row * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        sum += in[i] * in[i];
    }
    const float scale = rsqrt(group_sum(sum, scratch, lane, sg) / float(p.dim) + p.eps);
    device const float* wr = w + (row % p.streams) * p.dim;
    for (uint i = tid; i < p.dim; i += 256) {
        const float v = in[i] * scale * wr[i];
        out[(ulong)row * p.dim + i] = v;
        out_h[(ulong)row * p.dim + i] = half(v);
    }
}

// Every stream of the residual starts as the token's embedding.
kernel void hc_spread(device const float* x [[buffer(0)]], device float* h [[buffer(1)]],
                      constant HcParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.streams * p.dim) {
        return;
    }
    h[i] = x[(i / (p.streams * p.dim)) * p.dim + i % p.dim];
}

// A prediction head's input rows, one threadgroup (256) per (token, stream):
// [rms_norm(e_t) * enorm ; rms_norm(h_ts) * hnorm_s], 2 dim wide, float and
// half, for the eh_proj multiply that makes the head's residual stream.
kernel void head_concat(device const float* e [[buffer(0)]], device const float* h [[buffer(1)]],
                        device const float* enorm [[buffer(2)]], device const float* hnorm [[buffer(3)]],
                        device float* out [[buffer(4)]], device half* out_h [[buffer(5)]],
                        constant HcParams& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint t = row / p.streams, s = row % p.streams;
    device const float* er = e + (ulong)t * p.dim;
    device const float* hr = h + (ulong)row * p.dim;
    float ee = 0.0f, hh = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        ee += er[i] * er[i];
        hh += hr[i] * hr[i];
    }
    const float es = rsqrt(group_sum(ee, scratch, lane, sg) / float(p.dim) + p.eps);
    const float hs = rsqrt(group_sum(hh, scratch, lane, sg) / float(p.dim) + p.eps);
    device float* o = out + (ulong)row * 2 * p.dim;
    device half* oh = out_h + (ulong)row * 2 * p.dim;
    for (uint i = tid; i < p.dim; i += 256) {
        const float a = er[i] * es * enorm[i], b = hr[i] * hs * hnorm[s * p.dim + i];
        o[i] = a;
        o[p.dim + i] = b;
        oh[i] = half(a);
        oh[p.dim + i] = half(b);
    }
}

// low = silu(low * inv), n x dim values, float and half.
kernel void hc_low(device float* low [[buffer(0)]], device half* low_h [[buffer(1)]],
                   constant HcParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const float v = low[i] * p.inv;
    const float s = v / (1.0f + exp(-v));
    low[i] = s;
    low_h[i] = half(s);
}

// out[t] = inv * sum_s xn[first + t][s] * sigmoid(gate[first + t][s]).
kernel void hc_merge(device const float* xn [[buffer(0)]], device const float* gate [[buffer(1)]],
                     device float* out [[buffer(2)]], device half* out_h [[buffer(3)]],
                     constant HcParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const uint t = i / p.dim, d = i % p.dim;
    const ulong base = (ulong)(p.first + t) * p.streams * p.dim + d;
    float sum = 0.0f;
    for (uint s = 0; s < p.streams; ++s) {
        sum += xn[base + s * p.dim] / (1.0f + exp(-gate[base + s * p.dim]));
    }
    const float v = sum * p.inv;
    out[i] = v;
    out_h[i] = half(v);
}

// h[t][s] += 2 sigmoid(inject[t][s] * inv) * o[t].
kernel void hc_combine(device float* h [[buffer(0)]], device const float* inject [[buffer(1)]],
                       device const float* o [[buffer(2)]], constant HcParams& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.streams * p.dim) {
        return;
    }
    const uint d = i % p.dim, ts = i / p.dim, t = ts / p.streams;
    const float w = 2.0f / (1.0f + exp(-inject[ts] * p.inv));
    h[i] += o[t * p.dim + d] * w;
}

// The mixture of experts. moe_route: per token, softmax over the router's
// logits, the top `used` renormalised (the sum clamped as llama.cpp does), and
// the shared expert's scale sigmoid(shared_w . x). moe_count, moe_place: the assignments
// (token, k) sorted by expert (stable), each one's position in that order
// (slot), and the tiles of at most 32 rows of one expert for the grouped tile
// multiply (which reads each assignment's token row in place); moe_combine sums
// the weighted expert outputs and the scaled shared expert into o.
struct MoeParams {
    uint n, experts, used, dim;
    uint tile;    // moe_place: rows per tile (the grouped tile's tokens)
    uint direct;  // moe_route: also lay the assignments out in their own order (token t's k-th
                  // at t * used + k: expert, weight, slot, input row), for the per-row gemv
                  // of a few tokens, which needs no grouping
};

// NaN by its bits: the library is compiled with fast math, under which isnan() and
// comparisons with NaN may be assumed away.
inline bool nan_bits(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }

kernel void moe_route(device const float* logits [[buffer(0)]], device const float* x [[buffer(1)]],
                      device const float* shared_w [[buffer(2)]], device uint* choice [[buffer(3)]],
                      device float* weight [[buffer(4)]], device float* shared_scale [[buffer(5)]],
                      constant MoeParams& p [[buffer(6)]], device uint* assign_expert [[buffer(7)]],
                      device float* assign_weight [[buffer(8)]], device uint* slot [[buffer(9)]],
                      device float* assign_x [[buffer(10)]], uint t [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float prob[1024];
    threadgroup float scratch[8];
    threadgroup float best_v[8];
    threadgroup uint best_i[8];
    threadgroup uint picked[32];
    device const float* row = logits + (ulong)t * p.experts;
    float m = -INFINITY;
    for (uint e = tid; e < p.experts; e += 256) {
        m = max(m, row[e]);
    }
    m = simd_max(m);
    if (lane == 0) {
        scratch[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = scratch[0];
    for (uint i = 1; i < 8; ++i) {
        mx = max(mx, scratch[i]);
    }
    float sum = 0.0f;
    for (uint e = tid; e < p.experts; e += 256) {
        const float v = exp(row[e] - mx);
        prob[e] = v;
        sum += v;
    }
    const float inv = 1.0f / group_sum(sum, scratch, lane, sg);
    for (uint e = tid; e < p.experts; e += 256) {
        prob[e] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Top `used`, one per round: the largest probability, the lowest index among equals. A
    // NaN probability (from non-finite router weights or activations) ranks below every real
    // one but above a taken expert (-2), so each round still picks an unused, valid expert:
    // the expert index sizes reads of the expert weights (and the pick is clamped as well).
    for (uint k = 0; k < p.used; ++k) {
        float v = -1.0f;
        uint idx = 0xFFFFFFFFu;
        for (uint e = tid; e < p.experts; e += 256) {
            const float pe = nan_bits(prob[e]) ? -0.5f : prob[e];
            if (pe > v) {
                v = pe;
                idx = e;
            }
        }
        const float sv = simd_max(v);
        const uint si = simd_min(v == sv ? idx : 0xFFFFFFFFu);
        if (lane == 0) {
            best_v[sg] = sv;
            best_i[sg] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float bv = best_v[0];
            uint bi = best_i[0];
            for (uint i = 1; i < 8; ++i) {
                if (best_v[i] > bv || (best_v[i] == bv && best_i[i] < bi)) {
                    bv = best_v[i];
                    bi = best_i[i];
                }
            }
            picked[k] = min(bi, p.experts - 1u);     // a valid expert whatever the scores were
            weight[t * p.used + k] = max(bv, 0.0f);  // a NaN's -0.5 weighs nothing
            prob[bi] = -2.0f;                        // taken
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float total = 0.0f;
        for (uint k = 0; k < p.used; ++k) {
            total += weight[t * p.used + k];
        }
        total = max(total, 6.103515625e-5f);
        for (uint k = 0; k < p.used; ++k) {
            choice[t * p.used + k] = picked[k];
            weight[t * p.used + k] /= total;
        }
    }
    float dot = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        dot += shared_w[i] * x[(ulong)t * p.dim + i];
    }
    dot = group_sum(dot, scratch, lane, sg);
    if (tid == 0) {
        shared_scale[t] = 1.0f / (1.0f + exp(-dot));
    }
    if (p.direct) {
        threadgroup_barrier(mem_flags::mem_device);  // thread 0's choice and weight writes
        if (tid < p.used) {
            const uint a = t * p.used + tid;
            assign_expert[a] = choice[a];
            assign_weight[a] = weight[a];
            slot[a] = a;
        }
        for (uint k = 0; k < p.used; ++k) {
            device float* row = assign_x + (ulong)(t * p.used + k) * p.dim;
            for (uint i = tid; i < p.dim; i += 256) {
                row[i] = x[(ulong)t * p.dim + i];
            }
        }
    }
}

// The assignments grouped by expert, in two passes of a threadgroup (256) per
// expert: moe_count counts each expert's, moe_place lays them out (by expert, then
// by assignment) with that expert's tiles of at most `tile` rows.
kernel void moe_count(device const uint* choice [[buffer(0)]], device uint* count [[buffer(1)]],
                      constant MoeParams& p [[buffer(2)]], uint e [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint total = p.n * p.used;
    uint c = 0;
    for (uint a = tid; a < total; a += 256) {
        c += choice[a] == e ? 1 : 0;
    }
    const float sum = group_sum(float(c), scratch, lane, sg);  // exact: below 2^24
    if (tid == 0) {
        count[e] = uint(sum);
    }
}

kernel void moe_place(device const uint* choice [[buffer(0)]], device const float* weight [[buffer(1)]],
                      device uint* assign_token [[buffer(2)]], device float* assign_weight [[buffer(3)]],
                      device uint* slot [[buffer(4)]], device uint* assign_expert [[buffer(5)]],
                      device uint4* tiles [[buffer(6)]], device uint* tile_count [[buffer(7)]],
                      constant MoeParams& p [[buffer(8)]], device const uint* count [[buffer(9)]],
                      uint e [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    threadgroup uint hits[8];
    const uint total = p.n * p.used;
    // The assignments and tiles of the experts before this one.
    uint before = 0, tiles_before = 0;
    for (uint f = tid; f < e; f += 256) {
        before += count[f];
        tiles_before += (count[f] + p.tile - 1) / p.tile;
    }
    const uint first = uint(group_sum(float(before), scratch, lane, sg));
    const uint first_tile = uint(group_sum(float(tiles_before), scratch, lane, sg));
    const uint c = count[e];
    if (e == p.experts - 1 && tid == 0) {
        *tile_count = first_tile + (c + p.tile - 1) / p.tile;
    }
    for (uint k = tid; k * p.tile < c; k += 256) {
        tiles[first_tile + k] = uint4(e, first + k * p.tile, min(p.tile, c - k * p.tile), 0);
    }
    if (c == 0) {
        return;  // the whole threadgroup
    }
    // In assignment order: 256 at a time, each hit placed after the earlier ones.
    uint base = first;
    for (uint a0 = 0; a0 < total; a0 += 256) {
        const uint a = a0 + tid;
        const uint hit = a < total && choice[a] == e ? 1 : 0;
        const uint in_sg = simd_prefix_exclusive_sum(hit);
        const uint sg_hits = simd_sum(hit);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous round's readers are done
        if (lane == 0) {
            hits[sg] = sg_hits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint earlier = 0, all = 0;
        for (uint i = 0; i < 8; ++i) {
            earlier += i < sg ? hits[i] : 0;
            all += hits[i];
        }
        if (hit) {
            const uint pos = base + earlier + in_sg;
            assign_token[pos] = a / p.used;
            assign_weight[pos] = weight[a];
            assign_expert[pos] = e;
            slot[a] = pos;
        }
        base += all;
    }
}

// Gemma 4's MoE (the 26B-A4B), per token (256 threads): the routed experts' sum,
// each weighted by its routing weight and its expert's weight scale, post-normed
// (moe_post), added to the dense MLP's output post-normed (mlp_post), in proj.
kernel void gemma_moe_combine(device float* proj [[buffer(0)]], device const float* expert_out [[buffer(1)]],
                              device const uint* slot [[buffer(2)]], device const float* assign_weight [[buffer(3)]],
                              device const uint* assign_expert [[buffer(4)]],
                              device const float* expert_scale [[buffer(5)]],
                              device const float* mlp_post [[buffer(6)]], device const float* moe_post [[buffer(7)]],
                              constant MoeParams& p [[buffer(8)]], constant float& eps [[buffer(9)]],
                              uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    float moe[16];  // dim <= 4096
    float moe_ss = 0.0f, mlp_ss = 0.0f;
    device float* pr = proj + (ulong)t * p.dim;
    for (uint k = 0, i = tid; i < p.dim; i += 256, ++k) {
        float acc = 0.0f;
        for (uint u = 0; u < p.used; ++u) {
            const uint pos = slot[t * p.used + u];
            acc += assign_weight[pos] * expert_scale[assign_expert[pos]] * expert_out[(ulong)pos * p.dim + i];
        }
        moe[k] = acc;
        moe_ss += acc * acc;
        mlp_ss += pr[i] * pr[i];
    }
    const float moe_scale = rsqrt(group_sum(moe_ss, scratch, lane, sg) / float(p.dim) + eps);
    const float mlp_scale = rsqrt(group_sum(mlp_ss, scratch, lane, sg) / float(p.dim) + eps);
    for (uint k = 0, i = tid; i < p.dim; i += 256, ++k) {
        pr[i] = pr[i] * mlp_scale * mlp_post[i] + moe[k] * moe_scale * moe_post[i];
    }
}

kernel void moe_combine(device float* o [[buffer(0)]], device const float* shared_scale [[buffer(1)]],
                        device const uint* slot [[buffer(2)]], device const float* assign_weight [[buffer(3)]],
                        device const float* expert_out [[buffer(4)]], constant MoeParams& p [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const uint t = i / p.dim, d = i % p.dim;
    float routed = 0.0f;
    for (uint k = 0; k < p.used; ++k) {
        const uint pos = slot[t * p.used + k];
        routed += assign_weight[pos] * expert_out[(ulong)pos * p.dim + d];
    }
    o[i] = routed + o[i] * shared_scale[t];
}

// The n-gram hash embedding (its rows looked up on the CPU).
// Per (token, stream) row, one threadgroup of 256: the gate
// sigmoid(signed_sqrt(norm(key_s) . norm(h_s) * inv)), gated = value * gate,
// and the conv's input, norm(gated).
kernel void ngram_gate(device const float* key [[buffer(0)]], device const float* hidden [[buffer(1)]],
                       device const float* value [[buffer(2)]], device const float* wk [[buffer(3)]],
                       device const float* wq [[buffer(4)]], device const float* wc [[buffer(5)]],
                       device float* gated [[buffer(6)]], device float* conv_in [[buffer(7)]],
                       constant HcParams& p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint t = row / p.streams, s = row % p.streams;
    device const float* k = key + (ulong)row * p.dim;
    device const float* h = hidden + (ulong)row * p.dim;
    device const float* v = value + (ulong)t * p.dim;
    float kk = 0.0f, hh = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        kk += k[i] * k[i];
        hh += h[i] * h[i];
    }
    const float ks = rsqrt(group_sum(kk, scratch, lane, sg) / float(p.dim) + p.eps);
    const float hs = rsqrt(group_sum(hh, scratch, lane, sg) / float(p.dim) + p.eps);
    float dot = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        dot += (k[i] * ks * wk[s * p.dim + i]) * (h[i] * hs * wq[s * p.dim + i]);
    }
    dot = group_sum(dot, scratch, lane, sg) * p.inv;
    const float magnitude = sqrt(max(fabs(dot), 1e-6f));
    const float sign = dot > 0.0f ? 1.0f : dot < 0.0f ? -1.0f : 0.0f;
    const float gate = 1.0f / (1.0f + exp(-sign * magnitude));
    float gg = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        const float g = v[i] * gate;
        gated[(ulong)row * p.dim + i] = g;
        gg += g * g;
    }
    const float gs = rsqrt(group_sum(gg, scratch, lane, sg) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256) {
        conv_in[(ulong)row * p.dim + i] = gated[(ulong)row * p.dim + i] * gs * wc[s * p.dim + i];
    }
}

// h += gated + silu(conv): a causal conv of `taps` taps spaced `spacing`
// tokens apart over conv_in, inputs before the batch from the ring (the last
// (taps - 1) * spacing inputs, oldest first). One thread per (token, channel).
struct NgramConvParams {
    uint n, dim, taps, spacing;
};

kernel void ngram_conv(device float* h [[buffer(0)]], device const float* gated [[buffer(1)]],
                       device const float* conv_in [[buffer(2)]], device const float* ring [[buffer(3)]],
                       device const float* w [[buffer(4)]], constant NgramConvParams& p [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const uint t = i / p.dim, ch = i % p.dim;
    const int history = int((p.taps - 1) * p.spacing);
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
        const int o = int(t) - int((p.taps - 1 - k) * p.spacing);
        const float in = o >= 0 ? conv_in[(ulong)o * p.dim + ch] : ring[(ulong)(o + history) * p.dim + ch];
        sum += w[ch * p.taps + k] * in;
    }
    h[i] += gated[i] + sum / (1.0f + exp(-sum));
}

// ---- Qwen4 sparse attention: the indexer -------------------------------------
//
// Per attention layer the raw indexer key of every position is kept
// (qsa_store), and each block of `block` positions, once complete, gets a
// pooled key: the mean of its raw keys, RMS-normalised with k_norm and rotated
// to the block's first position (qsa_pool). A token that sees more than
// `budget` complete blocks keeps the `budget` best by sum over the indexer
// heads of ReLU(q_h . pooled) (qsa_select, its query heads normalised and
// rotated to its position; ties to the lower block), as a mask row.
struct QsaParams {
    uint n, position0, dim, heads, block, budget, rope_dim, mask_stride;
    float eps, rope_base, scale;
    uint mrope_first;  // as RopeParams
    uint sections[4];
};

kernel void qsa_store(device const float* k [[buffer(0)]], device float* raw [[buffer(1)]],
                      constant QsaParams& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n * p.dim) {
        raw[(ulong)p.position0 * p.dim + i] = k[i];
    }
}

// RoPE (NeoX pairs i, i + rope_dim / 2) of a dim-vector in threadgroup memory at `position`; thread i < rope_dim / 2.
// With an image in the sequence, pair i turns by its section's coordinate of `mpos`.
inline void qsa_rope(threadgroup float* v, uint i, uint position, constant QsaParams& p, bool mrope, int4 mpos) {
    const uint half_dim = p.rope_dim / 2;
    if (i < half_dim) {
        const float at = mrope ? float(rope_pick(mpos, i, p.sections)) : float(position);
        const float theta = at * pow(p.rope_base, -2.0f * float(i) / float(p.rope_dim));
        const float c = cos(theta), s = sin(theta);
        const float x0 = v[i], x1 = v[i + half_dim];
        v[i] = x0 * c - x1 * s;
        v[i + half_dim] = x0 * s + x1 * c;
    }
}

// One threadgroup of dim (128) threads per block completed by the batch, from block first_block = position0 / block on.
kernel void qsa_pool(device const float* raw [[buffer(0)]], device float* pooled [[buffer(1)]],
                     device const float* k_norm [[buffer(2)]], constant QsaParams& p [[buffer(3)]],
                     device const int* rope_pos [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                     uint d [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float v[256];
    threadgroup float red[8];
    const uint b = p.position0 / p.block + tg;
    float mean = 0.0f;
    for (uint m = 0; m < p.block; ++m) {
        mean += raw[((ulong)b * p.block + m) * p.dim + d];
    }
    mean *= 1.0f / float(p.block);
    const float sum = simd_sum(mean * mean);
    if (lane == 0) {
        red[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < p.dim / 32; ++g) {
        total += red[g];
    }
    v[d] = mean * rsqrt(total / float(p.dim) + p.eps) * k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // a pool turns at its first member's position (llama.cpp's planes t, y, x, t)
    const uint first = b * p.block;
    const bool mrope = first >= p.mrope_first;
    int4 mpos = mrope ? rope_position(first, p.mrope_first, rope_pos) : int4(0);
    mpos.w = mpos.x;
    qsa_rope(v, d, first, p, mrope, mpos);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pooled[(ulong)b * p.dim + d] = v[d];
}

// Selection in three dispatches, so a token's blocks are scored by many
// threadgroups instead of one (a one-token step was ~0.3 ms per layer in the
// single threadgroup): qsa_qprep normalises and rotates each token's query
// heads in place (one threadgroup of 256 threads per token), qsa_score scores
// 64 blocks per threadgroup (one per thread, the same serial dot product), and
// qsa_select finds the budget-th score and writes the mask row (one
// threadgroup of 256 threads per token). Tokens that see no more than `budget`
// complete blocks are left alone (their attention is dense).
kernel void qsa_qprep(device float* q [[buffer(0)]], device const float* q_norm [[buffer(2)]],
                      constant QsaParams& p [[buffer(5)]], device const int* rope_pos [[buffer(7)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qn[8 * 256];
    threadgroup float scratch[8];
    const uint position = p.position0 + t;
    if ((position + 1) / p.block <= p.budget) {
        return;
    }
    for (uint h = 0; h < p.heads; ++h) {
        const float x = tid < p.dim ? q[((ulong)t * p.heads + h) * p.dim + tid] : 0.0f;
        const float ss = group_sum(x * x, scratch, lane, sg);
        if (tid < p.dim) {
            qn[h * p.dim + tid] = x * rsqrt(ss / float(p.dim) + p.eps) * q_norm[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool mrope = position >= p.mrope_first;
    const int4 mpos = mrope ? rope_position(position, p.mrope_first, rope_pos) : int4(0);
    for (uint h = 0; h < p.heads; ++h) {
        if (tid < p.rope_dim / 2) {
            qsa_rope(qn + h * p.dim, tid, position, p, mrope, mpos);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.dim) {
        for (uint h = 0; h < p.heads; ++h) {
            q[((ulong)t * p.heads + h) * p.dim + tid] = qn[h * p.dim + tid];
        }
    }
}

constant uint kQsaScoreBlocks = 64;  // blocks per qsa_score threadgroup (256 threads: 8 blocks a simdgroup)

// A token's score of each complete block: sum over heads of relu(q_h . pooled_b),
// one simdgroup per block, its lanes over the dimensions (dim a multiple of 4).
kernel void qsa_score(device const float* q [[buffer(0)]], device const float* pooled [[buffer(1)]],
                      device float* scores [[buffer(3)]], constant QsaParams& p [[buffer(5)]],
                      constant uint& chunks [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qn[8 * 256];
    const uint t = tg / chunks;
    const uint position = p.position0 + t;
    const uint blocks = (position + 1) / p.block;
    if (blocks <= p.budget) {
        return;
    }
    for (uint i = tid; i < p.heads * p.dim; i += 256) {
        qn[i] = q[(ulong)t * p.heads * p.dim + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint kPerGroup = kQsaScoreBlocks / 8;
    for (uint j = 0; j < kPerGroup; ++j) {
        const uint b = (tg % chunks) * kQsaScoreBlocks + sg * kPerGroup + j;
        if (b >= blocks) {
            break;
        }
        device const float* k = pooled + (ulong)b * p.dim;
        float s = 0.0f;
        for (uint h = 0; h < p.heads; ++h) {
            float dotp = 0.0f;
            for (uint i = lane * 4; i < p.dim; i += 128) {
                dotp += dot(*(threadgroup const float4*)(qn + h * p.dim + i), *(device const float4*)(k + i));
            }
            s += max(simd_sum(dotp), 0.0f);
        }
        if (lane == 0) {
            scores[(ulong)t * p.mask_stride + b] = s * p.scale;  // >= 0, so its bits order as unsigned integers
        }
    }
}

kernel void qsa_select(device const float* scores [[buffer(3)]], device uchar* mask [[buffer(4)]],
                       constant QsaParams& p [[buffer(5)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint count_scratch[8];
    const uint position = p.position0 + t;
    const uint blocks = (position + 1) / p.block;
    if (blocks <= p.budget) {
        return;
    }
    device const float* sc = scores + (ulong)t * p.mask_stride;
    // Up to 8,192 blocks the scores' bits are held in registers (32 a thread) for the 32 counting passes.
    constexpr uint kHeld = 32;
    const bool held = blocks <= kHeld * 256;
    uint bits_of[kHeld];
    for (uint i = 0; i < kHeld; ++i) {
        const uint b = tid + 256 * i;
        bits_of[i] = held && b < blocks ? as_type<uint>(sc[b]) : 0u;
    }
    // The budget-th largest score's bits, a bit at a time from the top.
    auto count_at_least = [&](uint bits) -> uint {
        uint c = 0;
        if (held) {
            for (uint i = 0; i < kHeld; ++i) {
                c += tid + 256 * i < blocks && bits_of[i] >= bits ? 1 : 0;
            }
        } else {
            for (uint b = tid; b < blocks; b += 256) {
                c += as_type<uint>(sc[b]) >= bits ? 1 : 0;
            }
        }
        c = simd_sum(c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            count_scratch[sg] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = 0;
        for (uint g = 0; g < 8; ++g) {
            total += count_scratch[g];
        }
        return total;
    };
    uint threshold = 0;
    for (int bit = 30; bit >= 0; --bit) {
        const uint candidate = threshold | (1u << bit);
        if (count_at_least(candidate) >= p.budget) {
            threshold = candidate;
        }
    }
    const uint above = count_at_least(threshold + 1);  // strictly greater than the threshold
    device uchar* row = mask + (ulong)t * p.mask_stride;
    for (uint b = tid; b < blocks; b += 256) {
        row[b] = as_type<uint>(sc[b]) > threshold ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {  // ties at the threshold: the lowest blocks, up to the budget
        uint left = p.budget - above;
        for (uint b = 0; b < blocks && left > 0; ++b) {
            if (as_type<uint>(sc[b]) == threshold) {
                row[b] = 1;
                --left;
            }
        }
    }
}

// The small attention kernel's list (AttentionParams::listed): token t's kept
// complete blocks in ascending order, all of them while it sees no more than the
// budget. One threadgroup (256 threads) a token; written over its scores row.
kernel void qsa_list(device const uchar* mask [[buffer(4)]], constant QsaParams& p [[buffer(5)]],
                     device uint* list [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint before_group[8];
    const uint blocks = (p.position0 + t + 1) / p.block;
    device uint* out = list + (ulong)t * p.mask_stride;
    if (blocks <= p.budget) {
        for (uint b = tid; b < blocks; b += 256) {
            out[b] = b;
        }
        return;
    }
    device const uchar* row = mask + (ulong)t * p.mask_stride;
    // Thread tid takes blocks tid * per .. : its kept count, then its offset among all.
    const uint per = (blocks + 255) / 256;
    const uint lo = min(tid * per, blocks), hi = min(lo + per, blocks);
    uint kept = 0;
    for (uint b = lo; b < hi; ++b) {
        kept += row[b] != 0 ? 1 : 0;
    }
    const uint in_group = simd_prefix_exclusive_sum(kept);
    if (lane == 31) {
        before_group[sg] = in_group + kept;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = in_group;
    for (uint g = 0; g < sg; ++g) {
        at += before_group[g];
    }
    for (uint b = lo; b < hi; ++b) {
        if (row[b] != 0) {
            out[at++] = b;
        }
    }
}
