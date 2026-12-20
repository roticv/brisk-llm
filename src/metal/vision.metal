// Vision encoder kernels (brisk-metal's vision.rs): a float matrix product for
// every projection and for attention's two products (exact-erf GELU and the residual add
// fused into it), LayerNorm, RMS norm, GELU (tanh, gated), the residual add, per-channel scales, the 2D
// rotary positions, a row softmax, and Gemma 4's pooling and Inkling's patch
// merge. Compiled on its own when a GPU image encoder starts.

#include <metal_stdlib>
using namespace metal;

// c[i * ldc + r] (+)= alpha * sum_k a[i * lda + k] * w(r, k) + bias[r], for i < n, r < rows, over
// `batches` independent products (grid z) whose operands are batch_* elements apart.
// w(r, k): w[r * ldw + k] (rows), or w[k * ldw + r] (transposed); F32, F16, or Q8_0 / Q4_1 rows
// of k / 32 blocks (ldw in blocks; not transposed).
// With act, the exact-erf GELU of each result; a and c may be half (a_half, c_half).
struct GemmParams {
    uint n, rows, k;
    uint lda, ldw, ldc;
    uint w_kind;  // 0 F32, 1 F16, 2 Q8_0, 3 Q4_1
    uint w_transposed;
    uint has_bias;
    uint accumulate;
    float alpha;
    uint batch_a, batch_w, batch_c;
    // Gemma 4's clippable projections: a clamped to [in_lo, in_hi], the product to [out_lo, out_hi].
    uint clamp;
    float in_lo, in_hi, out_lo, out_hi;
    uint act;             // 1: the exact-erf GELU of the product (with its bias), before accumulating
    uint a_half, c_half;  // a, or c (not accumulated), as half
};

constant uint BM = 64;  // rows of a (tokens) per threadgroup
constant uint BN = 64;  // rows of w (outputs) per threadgroup
constant uint BK = 32;

// The weights' type, fixed per pipeline: 0 F32, 1 F16, 2 Q8_0, 3 Q4_1 (ldw in blocks for both).
constant uint W_KIND [[function_constant(0)]];

struct BlockQ8_0 {
    half d;
    char qs[32];
};

// 32 values: d q + m, the low nibbles values 0-15, the high ones 16-31.
struct BlockQ4_1 {
    half d;
    half m;
    uchar qs[16];
};

inline float weight_at(device const uchar* w, constant GemmParams& p, uint r, uint k) {
    if (W_KIND == 2) {
        device const BlockQ8_0* row = (device const BlockQ8_0*)w + (ulong)r * p.ldw;
        device const BlockQ8_0& b = row[k / 32];
        return float(b.d) * float(b.qs[k % 32]);
    }
    if (W_KIND == 3) {
        device const BlockQ4_1& b = ((device const BlockQ4_1*)w + (ulong)r * p.ldw)[k / 32];
        const uint j = k % 32;
        const uint q = j < 16 ? (b.qs[j] & 0xF) : (b.qs[j - 16] >> 4);
        return float(b.d) * float(q) + float(b.m);
    }
    const ulong at = p.w_transposed ? (ulong)k * p.ldw + r : (ulong)r * p.ldw + k;
    if (W_KIND == 1) {
        return float(((device const half*)w)[at]);
    }
    return ((device const float*)w)[at];
}

constant float kErfP = 0.3275911f;
constant float kErfA1 = 0.254829592f;
constant float kErfA2 = -0.284496736f;
constant float kErfA3 = 1.421413741f;
constant float kErfA4 = -1.453152027f;
constant float kErfA5 = 1.061405429f;

// erf as llama.cpp's Metal kernels approximate it (Abramowitz and Stegun 7.1.26).
inline float erf_approx(float x) {
    const float s = sign(x);
    x = fabs(x);
    const float t = 1.0f / (1.0f + kErfP * x);
    const float y = 1.0f - (((((kErfA5 * t + kErfA4) * t) + kErfA3) * t + kErfA2) * t + kErfA1) * t * exp(-x * x);
    return s * y;
}

// 128 threads: four simdgroups, each a 32 x 32 quarter of the 64 x 64 tile (4 x 4 blocks of 8 x 8).
// The tiles are held in half precision (as llama.cpp's Metal matmul does), the sums in float.
// Each thread loads 16 consecutive k of one row of a and of w per step (vector loads where the
// row lies wholly inside), and writes its simdgroup's results through an 8 x 8 staging tile.
kernel void vit_gemm(device const float* a [[buffer(0)]], device const uchar* w [[buffer(1)]],
                     device float* c [[buffer(2)]], device const float* bias [[buffer(3)]],
                     constant GemmParams& p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half as[BM * BK];  // [i][k]
    threadgroup half bs[BK * BN];  // [k][r]
    threadgroup float stage[4 * 64];
    const uint i0 = tg.y * BM, r0 = tg.x * BN;
    a += (ulong)tg.z * p.batch_a;
    c += (ulong)tg.z * p.batch_c;
    device const uchar* wb = w + (ulong)tg.z * p.batch_w *
                                         (W_KIND == 0   ? 4
                                          : W_KIND == 1 ? 2
                                          : W_KIND == 2 ? sizeof(BlockQ8_0)
                                                        : sizeof(BlockQ4_1));
    const uint si = (sg / 2) * 32, sr = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint x = 0; x < 4; ++x) {
        for (uint y = 0; y < 4; ++y) {
            acc[x][y] = simdgroup_float8x8(0.0f);
        }
    }
    const uint lr = tid / 2, lk = (tid % 2) * 16;  // the row and the 16 k this thread loads
    const bool vec_a = p.lda % 4 == 0;
    const bool vec_w = !p.w_transposed && (W_KIND >= 2 || p.ldw % 4 == 0);
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        {
            const uint gi = i0 + lr, gk = k0 + lk;
            threadgroup half* dst = as + lr * BK + lk;
            device const float* src = a + (ulong)gi * p.lda + gk;
            device const half* src_h = (device const half*)a + (ulong)gi * p.lda + gk;
            if (p.a_half && vec_a && gi < p.n && gk + 16 <= p.k) {
                for (uint q = 0; q < 4; ++q) {
                    *((threadgroup half4*)dst + q) = *((device const half4*)src_h + q);
                }
            } else if (p.a_half) {
                for (uint q = 0; q < 16; ++q) {
                    dst[q] = gi < p.n && gk + q < p.k ? src_h[q] : 0.0h;
                }
            } else if (vec_a && gi < p.n && gk + 16 <= p.k) {
                for (uint q = 0; q < 4; ++q) {
                    float4 v = *((device const float4*)src + q);
                    if (p.clamp) {
                        v = min(max(v, p.in_lo), p.in_hi);
                    }
                    *((threadgroup half4*)dst + q) = half4(v);
                }
            } else {
                for (uint q = 0; q < 16; ++q) {
                    float v = gi < p.n && gk + q < p.k ? src[q] : 0.0f;
                    if (p.clamp) {
                        v = min(max(v, p.in_lo), p.in_hi);
                    }
                    dst[q] = half(v);
                }
            }
        }
        {
            const uint gr = r0 + lr, gk = k0 + lk;
            if (vec_w && gr < p.rows && gk + 16 <= p.k) {
                if (W_KIND == 2) {
                    device const BlockQ8_0& b = ((device const BlockQ8_0*)wb)[(ulong)gr * p.ldw + gk / 32];
                    const float d = float(b.d);
                    for (uint q = 0; q < 16; ++q) {
                        bs[(lk + q) * BN + lr] = half(d * float(b.qs[gk % 32 + q]));
                    }
                } else if (W_KIND == 3) {
                    // this thread's 16 values: the block's low nibbles (gk % 32 == 0) or its high ones
                    device const BlockQ4_1& b = ((device const BlockQ4_1*)wb)[(ulong)gr * p.ldw + gk / 32];
                    const float d = float(b.d), m = float(b.m);
                    const uint shift = gk % 32 == 0 ? 0 : 4;
                    for (uint q = 0; q < 16; ++q) {
                        bs[(lk + q) * BN + lr] = half(d * float((b.qs[q] >> shift) & 0xF) + m);
                    }
                } else if (W_KIND == 1) {
                    device const half4* src = (device const half4*)((device const half*)wb + (ulong)gr * p.ldw + gk);
                    for (uint q = 0; q < 4; ++q) {
                        const half4 v = src[q];
                        bs[(lk + 4 * q) * BN + lr] = v.x;
                        bs[(lk + 4 * q + 1) * BN + lr] = v.y;
                        bs[(lk + 4 * q + 2) * BN + lr] = v.z;
                        bs[(lk + 4 * q + 3) * BN + lr] = v.w;
                    }
                } else {
                    device const float4* src = (device const float4*)((device const float*)wb + (ulong)gr * p.ldw + gk);
                    for (uint q = 0; q < 4; ++q) {
                        const float4 v = src[q];
                        bs[(lk + 4 * q) * BN + lr] = half(v.x);
                        bs[(lk + 4 * q + 1) * BN + lr] = half(v.y);
                        bs[(lk + 4 * q + 2) * BN + lr] = half(v.z);
                        bs[(lk + 4 * q + 3) * BN + lr] = half(v.w);
                    }
                }
            } else if (p.w_transposed) {
                for (uint e = tid; e < BN * BK; e += 128) {
                    const uint r = e % BN, k = e / BN;  // consecutive threads take consecutive rows
                    const uint g_r = r0 + r, g_k = k0 + k;
                    bs[k * BN + r] = half(g_r < p.rows && g_k < p.k ? weight_at(wb, p, g_r, g_k) : 0.0f);
                }
            } else {
                for (uint q = 0; q < 16; ++q) {
                    bs[(lk + q) * BN + lr] = half(gr < p.rows && gk + q < p.k ? weight_at(wb, p, gr, gk + q) : 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 av[4], bv[4];
            for (uint x = 0; x < 4; ++x) {
                simdgroup_load(av[x], as + (si + x * 8) * BK + kk, BK);
                simdgroup_load(bv[x], bs + kk * BN + sr + x * 8, BN);
            }
            for (uint x = 0; x < 4; ++x) {
                for (uint y = 0; y < 4; ++y) {
                    simdgroup_multiply_accumulate(acc[x][y], av[x], bv[y], acc[x][y]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* st = stage + sg * 64;
    for (uint x = 0; x < 4; ++x) {
        for (uint y = 0; y < 4; ++y) {
            simdgroup_store(acc[x][y], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64; e += 32) {
                const uint gi = i0 + si + x * 8 + e / 8, gr = r0 + sr + y * 8 + e % 8;
                if (gi < p.n && gr < p.rows) {
                    float v = st[e] * p.alpha;
                    if (p.clamp) {
                        v = min(max(v, p.out_lo), p.out_hi);
                    }
                    if (p.has_bias) {
                        v += bias[gr];
                    }
                    if (p.act == 1) {
                        v = 0.5f * v * (1.0f + erf_approx(v * 0.70710678118654752f));
                    }
                    if (p.c_half) {
                        ((device half*)c)[(ulong)gi * p.ldc + gr] = half(v);
                        continue;
                    }
                    device float* dst = c + (ulong)gi * p.ldc + gr;
                    *dst = p.accumulate ? *dst + v : v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Attention over every patch, flash-style: one threadgroup (QB / 8 simdgroups) per block of QB
// queries and a head; keys and values stream through in blocks of KB with a running softmax, so
// no n x n scores are stored. q is read from the rows' [q | k | v] (row stride ld), k and v from
// their half copies (vit_kv_half: [head][key][d]); heads of d, a multiple of 8, at most 128. The
// queries are scaled first; Q, K, V and the probabilities are held in half precision (as
// llama.cpp's flash attention holds K and V), the sums in float. QB (32 or 64) and KB (16 or 32)
// are chosen by the host so that the threadgroup memory (carved from `mem`) fits.
struct AttnParams {
    uint n, heads, d, ld, out_ld;
    float scale;
    uint qb, kb;
};

constant uint DMAX = 128;
// The attention kernel is specialised per head size and blocks, so its loops unroll and its
// accumulators stay in registers.
constant uint ATT_D [[function_constant(1)]];
constant uint ATT_QB [[function_constant(2)]];
constant uint ATT_KB [[function_constant(3)]];

// k and v of every row as half, [head][key][d].
kernel void vit_kv_half(device const float* qkv [[buffer(0)]], device half* kh [[buffer(1)]],
                        device half* vh [[buffer(2)]], constant AttnParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint embd = p.heads * p.d;
    if (gid >= p.n * embd) {
        return;
    }
    const uint t = gid / embd, rest = gid % embd, h = rest / p.d, c = rest % p.d;
    const ulong at = ((ulong)h * p.n + t) * p.d + c;
    kh[at] = half(qkv[(ulong)t * p.ld + embd + rest]);
    vh[at] = half(qkv[(ulong)t * p.ld + 2 * embd + rest]);
}

kernel void vit_attention(device const float* qkv [[buffer(0)]], device float* out [[buffer(1)]],
                          constant AttnParams& p [[buffer(2)]], device const half* kh [[buffer(3)]],
                          device const half* vh [[buffer(4)]], threadgroup uchar* mem [[threadgroup(0)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    const uint d = ATT_D, qb = ATT_QB, kb = ATT_KB, q0 = tg.x * qb, h = tg.y;
    const uint threads = qb * 4;  // qb / 8 simdgroups of 32
    // The queries pass through the start of mem into registers; K and V blocks then reuse it.
    threadgroup half* qs = (threadgroup half*)mem;                                    // [i][c]
    threadgroup half* kt = qs;                                                        // [j][c]
    threadgroup half* vs = kt + d * kb;                                               // [j][c]
    threadgroup float* ss = (threadgroup float*)(mem + max(qb * d, 2 * kb * d) * 2);  // scores [i][j]
    threadgroup half* ps = (threadgroup half*)(ss + qb * kb);                         // probabilities [i][j]
    threadgroup float* diag = (threadgroup float*)(ps + qb * kb);                     // per simdgroup an 8 x 8 diagonal
    device const half* kh_h = kh + (ulong)h * p.n * d;
    device const half* vh_h = vh + (ulong)h * p.n * d;
    for (uint e = tid; e < qb * d; e += threads) {
        const uint i = e / d, c = e % d;
        qs[e] = half(q0 + i < p.n ? qkv[(ulong)(q0 + i) * p.ld + h * d + c] * p.scale : 0.0f);
    }
    for (uint e = lane; e < 64; e += 32) {
        diag[sg * 64 + e] = 0.0f;
    }
    simdgroup_float8x8 o[DMAX / 8];
    for (uint t = 0; t < d / 8; ++t) {
        o[t] = simdgroup_float8x8(0.0f);
    }
    const uint r0 = sg * 8;                 // this simdgroup's query rows
    float m_run = -INFINITY, l_run = 0.0f;  // the running max and sum of row r0 + lane / 4
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qa[DMAX / 8];
    for (uint t = 0; t < d / 8; ++t) {
        simdgroup_load(qa[t], qs + r0 * d + t * 8, d);
    }
    for (uint k0 = 0; k0 < p.n; k0 += kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint keys = min(kb, p.n - k0);
        // K and V rows as they lie ([key][c]), four halves at a time (d is a multiple of 8).
        for (uint e = tid * 4; e < kb * d; e += threads * 4) {
            const uint j = e / d;
            const half4 zero = half4(0.0h);
            ((threadgroup half4*)kt)[e / 4] = j < keys ? *(device const half4*)(kh_h + (ulong)k0 * d + e) : zero;
            ((threadgroup half4*)vs)[e / 4] = j < keys ? *(device const half4*)(vh_h + (ulong)k0 * d + e) : zero;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[4];
        for (uint t = 0; t < kb / 8; ++t) {
            s[t] = simdgroup_float8x8(0.0f);
        }
        for (uint c8 = 0; c8 < d; c8 += 8) {
            for (uint t = 0; t < kb / 8; ++t) {
                simdgroup_half8x8 kk;  // K^T: the 8 keys' columns c8 .. c8 + 8, transposed on load
                simdgroup_load(kk, kt + t * 8 * d + c8, d, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[t], qa[c8 / 8], kk, s[t]);
            }
        }
        for (uint t = 0; t < kb / 8; ++t) {
            simdgroup_store(s[t], ss + r0 * kb + t * 8, kb);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // The running softmax: four lanes per row, each over kb / 4 of its keys.
        {
            const uint row = r0 + lane / 4, part = kb / 4, c0 = (lane % 4) * part;
            float v[8];
            float mx = -INFINITY;
            for (uint q = 0; q < part; ++q) {
                v[q] = c0 + q < keys ? ss[row * kb + c0 + q] : -INFINITY;
                mx = max(mx, v[q]);
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 2));
            const float m_new = max(m_run, mx);
            const float alpha = exp(m_run - m_new);
            float sum = 0.0f;
            for (uint q = 0; q < part; ++q) {
                const half e = half(c0 + q < keys ? exp(v[q] - m_new) : 0.0f);
                ps[row * kb + c0 + q] = e;
                sum += float(e);  // as the products weigh it
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            m_run = m_new;
            l_run = l_run * alpha + sum;
            if (lane % 4 == 0) {
                diag[sg * 64 + (lane / 4) * 9] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm;
        simdgroup_load(dm, diag + sg * 64, 8);
        for (uint t = 0; t < d / 8; ++t) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, dm, o[t]);
            o[t] = scaled;
        }
        for (uint jj = 0; jj < kb; jj += 8) {
            simdgroup_half8x8 pa;
            simdgroup_load(pa, ps + r0 * kb + jj, kb);
            for (uint t = 0; t < d / 8; ++t) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, vs + jj * d + t * 8, d);
                simdgroup_multiply_accumulate(o[t], pa, vb, o[t]);
            }
        }
    }
    // Divide each row by its sum, then store the rows that exist, 8 columns at a time.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane % 4 == 0) {
        diag[sg * 64 + (lane / 4) * 9] = 1.0f / l_run;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_load(dm, diag + sg * 64, 8);
    threadgroup float* stage = ss + r0 * kb;  // 8 x kb floats of this simdgroup's rows (kb >= 8)
    for (uint t = 0; t < d / 8; ++t) {
        simdgroup_float8x8 scaled;
        simdgroup_multiply(scaled, dm, o[t]);
        simdgroup_store(scaled, stage, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32) {
            const uint r = e / 8, cc = e % 8;
            if (q0 + r0 + r < p.n) {
                out[(ulong)(q0 + r0 + r) * p.out_ld + h * d + t * 8 + cc] = stage[e];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NormParams {
    uint dim;
    float eps;
    uint half_out;  // vit_layer_norm: out as half
};

// One threadgroup (256 threads) per row: (x - mean) / sqrt(var + eps) * w + b.
kernel void vit_layer_norm(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                           device const float* w [[buffer(2)]], device const float* b [[buffer(3)]],
                           constant NormParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    device const float* v = x + (ulong)row * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        sum += v[i];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < 8; ++g) {
        total += partial[g];
    }
    const float mean = total / float(p.dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        const float d = v[i] - mean;
        var += d * d;
    }
    var = simd_sum(var);
    if (lane == 0) {
        partial[sg] = var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0.0f;
    for (uint g = 0; g < 8; ++g) {
        total += partial[g];
    }
    const float scale = rsqrt(total / float(p.dim) + p.eps);
    if (p.half_out) {
        device half* o = (device half*)out + (ulong)row * p.dim;
        for (uint i = tid; i < p.dim; i += 256) {
            o[i] = half((v[i] - mean) * scale * w[i] + b[i]);
        }
        return;
    }
    device float* o = out + (ulong)row * p.dim;
    for (uint i = tid; i < p.dim; i += 256) {
        o[i] = (v[i] - mean) * scale * w[i] + b[i];
    }
}

// GELU (tanh approximation), in place.
kernel void vit_gelu(device float* x [[buffer(0)]], constant uint& count [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < count) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + precise::tanh(0.7978845608f * v * (1.0f + 0.044715f * v * v)));
    }
}

// x += y.
kernel void vit_add(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                    constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) {
        x[i] += y[i];
    }
}

// The 2D rotary positions of q and k in place: qkv rows of [q | k | v], heads of d, pairs (i, i + d/2);
// angles[t][i] = (cos, sin) precomputed per token and pair. One thread per (token, q or k head, pair).
struct RopeParams {
    uint n, heads, d;
    // Which dimensions pair j rotates: 0 (Qwen) j, j + d/2; 1 (Gemma 4) NeoX within each half;
    // 2 (Inkling) adjacent pairs within each half (the first d/4 pairs in the first half).
    uint mode;
};

kernel void vit_rope(device float* qkv [[buffer(0)]], device const float2* angles [[buffer(1)]],
                     constant RopeParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint pairs = p.d / 2;
    const uint per_token = 2 * p.heads * pairs;
    if (gid >= p.n * per_token) {
        return;
    }
    const uint t = gid / per_token, rest = gid % per_token;
    const uint h = rest / pairs, i = rest % pairs;
    device float* v = qkv + (ulong)t * 3 * p.heads * p.d + h * p.d;
    const float2 cs = angles[(ulong)t * pairs + i];
    uint a = i, b = i + pairs;
    if (p.mode != 0) {
        const uint q = p.d / 4;
        const uint base = i < q ? 0 : p.d / 2, j = i < q ? i : i - q;
        a = p.mode == 1 ? base + j : base + 2 * j;
        b = p.mode == 1 ? base + j + q : base + 2 * j + 1;
    }
    const float x0 = v[a], x1 = v[b];
    v[a] = x0 * cs.x - x1 * cs.y;
    v[b] = x0 * cs.y + x1 * cs.x;
}

// Row softmax in place, one threadgroup (256 threads) per row (the scores already scaled).
kernel void vit_softmax(device float* x [[buffer(0)]], constant uint& cols [[buffer(1)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    device float* v = x + (ulong)row * cols;
    float m = -INFINITY;
    for (uint i = tid; i < cols; i += 256) {
        m = max(m, v[i]);
    }
    m = simd_max(m);
    if (lane == 0) {
        partial[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = partial[0];
    for (uint g = 1; g < 8; ++g) {
        mx = max(mx, partial[g]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint i = tid; i < cols; i += 256) {
        const float e = exp(v[i] - mx);
        v[i] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < 8; ++g) {
        total += partial[g];
    }
    const float inv = 1.0f / total;
    for (uint i = tid; i < cols; i += 256) {
        v[i] *= inv;
    }
}

// RMS norm of rows of `dim` into out (may be x; one threadgroup per row, of 256 threads or,
// for a head, 32), as
// ggml's: x / sqrt(mean(x^2) + eps), times w where has_w. Row r lies at
// (r / per) * ld + (r % per) * dim: whole rows (per 1, ld = dim), or each of a
// token's `per` heads within rows ld apart.
struct RmsParams {
    uint dim, per, ld, has_w;
    float eps;
};

kernel void vit_rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         constant RmsParams& p [[buffer(2)]], device float* out [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[8];
    const ulong at = (ulong)(row / p.per) * p.ld + (row % p.per) * p.dim;
    device const float* v = x + at;
    device float* o = out + at;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += threads) {
        sum += v[i] * v[i];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < threads / 32; ++g) {
        total += partial[g];
    }
    const float scale = 1.0f / sqrt(total / float(p.dim) + p.eps);
    // every thread has read its values into the sum before any writes (o may be v)
    threadgroup_barrier(mem_flags::mem_device);
    for (uint i = tid; i < p.dim; i += threads) {
        o[i] = p.has_w ? v[i] * scale * w[i] : v[i] * scale;
    }
}

// Gemma 4's gated MLP: gate = gelu(gate) * up.
kernel void vit_geglu(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                      constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) {
        const float v = gate[i];
        gate[i] = 0.5f * v * (1.0f + precise::tanh(0.7978845608f * v * (1.0f + 0.044715f * v * v))) * up[i];
    }
}

// x[i] *= w[i % dim] (Inkling's layer scales).
kernel void vit_mul_rows(device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         constant uint2& dc [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < dc.y) {
        x[i] *= w[i % dc.x];
    }
}

// Gemma 4's pooling: each k x k block of a px x py grid of rows averaged (summed
// in ggml's order, then divided), times `scale`; then (x - bias) * std where has_std.
struct PoolParams {
    uint px, py, k, dim;
    float scale;
    uint has_std;
};

kernel void vit_pool(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                     constant PoolParams& p [[buffer(2)]], device const float* bias [[buffer(3)]],
                     device const float* std_scale [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint ox = p.px / p.k, oy = p.py / p.k;
    if (gid >= ox * oy * p.dim) {
        return;
    }
    const uint e = gid % p.dim, o = gid / p.dim, bx = o % ox, by = o / ox;
    float res = 0.0f;
    for (uint ky = 0; ky < p.k; ++ky) {
        for (uint kx = 0; kx < p.k; ++kx) {
            res += x[((ulong)(by * p.k + ky) * p.px + bx * p.k + kx) * p.dim + e];
        }
    }
    float v = res / float(p.k * p.k) * p.scale;
    if (p.has_std) {
        v = (v - bias[e]) * std_scale[e];
    }
    out[gid] = v;
}

// Muse Glimmer's merge: each k x k block of a px x py grid (raster order)
// into one row of dim x k^2, channel c's k^2 values together (block rows in
// order, each row's columns in order); the grid's rows are read through
// `rows` (raster index -> row of x: the blocks ran in window order).
kernel void vit_merge_channels(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                               constant PoolParams& p [[buffer(2)]], device const uint* rows [[buffer(3)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint ox = p.px / p.k, oy = p.py / p.k, kk = p.k * p.k;
    if (gid >= ox * oy * kk * p.dim) {
        return;
    }
    const uint part = gid % kk, c = (gid / kk) % p.dim, o = gid / (kk * p.dim);
    const uint bx = o % ox, by = o / ox, dy = part / p.k, dx = part % p.k;
    const uint raster = (by * p.k + dy) * p.px + bx * p.k + dx;
    out[gid] = x[(ulong)rows[raster] * p.dim + c];
}

// Inkling's merge: each k x k block of a px x py grid of rows concatenated
// (the block's rows in order, each row's columns in order).
kernel void vit_merge(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                      constant PoolParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint ox = p.px / p.k, oy = p.py / p.k, kk = p.k * p.k;
    if (gid >= ox * oy * kk * p.dim) {
        return;
    }
    const uint e = gid % p.dim, rest = gid / p.dim, part = rest % kk, o = rest / kk;
    const uint bx = o % ox, by = o / ox, dy = part / p.k, dx = part % p.k;
    out[gid] = x[((ulong)(by * p.k + dy) * p.px + bx * p.k + dx) * p.dim + e];
}
