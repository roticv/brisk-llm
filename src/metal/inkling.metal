// Thinking Machines' Inkling 2 (GGUF "inkling2_loop") on the GPU: the
// kernels of its bespoke layer, after the CPU's rust/engine/src/inkling2.rs
// and llama.cpp's graph (src/models/inkling2.cpp). Appended to kernels.metal
// (whose helpers it uses) and compiled only for an Inkling session. Its
// matrices go through the shared gemv and tile kernels (NVFP4 and F32 are
// formats 8 and 9 there).

// ---- norms -------------------------------------------------------------------

struct InkNormParams {
    uint dim;
    uint in_stride;   // floats from one input row to the next
    uint out_stride;  // and output row (float and half alike)
    float eps;
    uint has_weight;
    uint write_half;  // also write the half copy (the tiled matmuls' input)
};

// One threadgroup (256 threads) per row: out = x / sqrt(mean(x^2) + eps) (* w). In place is fine.
kernel void ink_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device float* out [[buffer(2)]], device half* out_h [[buffer(3)]],
                     constant InkNormParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    device const float* in = x + (ulong)row * p.in_stride;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        sum += in[i] * in[i];
    }
    const float scale = rsqrt(group_sum(sum, scratch, lane, sg) / float(p.dim) + p.eps);
    device float* o = out + (ulong)row * p.out_stride;
    device half* oh = out_h + (ulong)row * p.out_stride;
    for (uint i = tid; i < p.dim; i += 256) {
        const float v = p.has_weight ? in[i] * scale * w[i] : in[i] * scale;
        o[i] = v;
        if (p.write_half) {
            oh[i] = half(v);
        }
    }
}

kernel void ink_copy(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                     constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) {
        out[i] = x[i];
    }
}

// ---- depth attention (block attention residuals, loop messages) ---------------

struct InkMixParams {
    uint dim;
    uint states;       // normalised states (at most 8), slot slots[s] of the states buffer
    uint queries;      // learned queries (rows of `query`), one output each
    uint first;        // output row t reads state row t + first
    uint slot_stride;  // floats per slot of the states buffer
    uint out_stride;   // floats from output j to output j + 1
    float scale;       // 1 / sqrt(dim)
    uint pad;
    uint slots[8];
};

// One threadgroup (256 threads) per token: per query j, the softmax of
// (state . q_j) * scale over the states, and out_j = the weighted sum of the states.
kernel void ink_mix(device const float* states [[buffer(0)]], device const float* query [[buffer(1)]],
                    device float* out [[buffer(2)]], constant InkMixParams& p [[buffer(3)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8][8];
    device const float* st[8];
    for (uint s = 0; s < 8; ++s) {
        st[s] = states + (ulong)p.slots[s < p.states ? s : 0] * p.slot_stride + (ulong)(t + p.first) * p.dim;
    }
    for (uint j = 0; j < p.queries; ++j) {
        device const float* q = query + j * p.dim;
        float part[8];
        for (uint s = 0; s < 8; ++s) {
            part[s] = 0.0f;
        }
        for (uint i = tid; i < p.dim; i += 256) {
            const float qv = q[i];
            for (uint s = 0; s < 8; ++s) {
                if (s < p.states) {
                    part[s] += st[s][i] * qv;
                }
            }
        }
        for (uint s = 0; s < 8; ++s) {
            const float v = simd_sum(part[s]);
            if (lane == 0) {
                red[s][sg] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc[8];
        float mx = -INFINITY;
        for (uint s = 0; s < 8; ++s) {
            float v = 0.0f;
            for (uint k = 0; k < 8; ++k) {
                v += red[s][k];
            }
            sc[s] = v * p.scale;
            if (s < p.states) {
                mx = max(mx, sc[s]);
            }
        }
        float sum = 0.0f;
        for (uint s = 0; s < 8; ++s) {
            sc[s] = s < p.states ? exp(sc[s] - mx) : 0.0f;
            sum += sc[s];
        }
        const float inv = 1.0f / sum;
        for (uint s = 0; s < 8; ++s) {
            sc[s] *= inv;
        }
        device float* o = out + (ulong)j * p.out_stride + (ulong)t * p.dim;
        for (uint i = tid; i < p.dim; i += 256) {
            float acc = 0.0f;
            for (uint s = 0; s < 8; ++s) {
                if (s < p.states) {
                    acc = fma(sc[s], st[s][i], acc);
                }
            }
            o[i] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // red is reused
    }
}

// A loop controller's update: x = (x - tanh(forget) x) + tanh(gain) m.
kernel void ink_control(device float* x [[buffer(0)]], device const float* m [[buffer(1)]],
                        device const float* gain [[buffer(2)]], device const float* forget [[buffer(3)]],
                        constant uint& count [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) {
        return;
    }
    const float xv = x[i];
    const float kept = xv - precise::tanh(forget[i]) * xv;
    x[i] = kept + precise::tanh(gain[i]) * m[i];
}

// ---- short convolutions ------------------------------------------------------

struct InkConvParams {
    uint n;
    uint cols;      // channels convolved here
    uint taps;      // at most 8
    uint position;  // of the batch's first token
    uint hist;      // rows of the history (a ring by position)
    uint channels;  // floats per history row
    uint offset;    // of these channels in a history row
    uint heads;     // dynamic taps per head (0: none)
    float scale;    // 1 / sqrt(taps (2 with dynamic taps) + 1)
    uint mode;      // 0: out = result; 1: out += result
};

// One thread per channel, over the batch's tokens in order: out[t] = (x[t] +
// sum_k w[k] x[t - taps + 1 + k] (+ sum_lag dyn[t][lag] x[t - lag])) * scale,
// the inputs before the batch from the history (0 before the sequence). Then
// the history takes the batch's last inputs (the thread's own channel only, so
// its reads are done first).
kernel void ink_conv(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device const float* dyn [[buffer(2)]], device float* history [[buffer(3)]],
                     device float* out [[buffer(4)]], constant InkConvParams& p [[buffer(5)]],
                     uint c [[thread_position_in_grid]]) {
    if (c >= p.cols) {
        return;
    }
    float win[8];  // the inputs of positions t - 7 .. t
    for (uint i = 0; i < 8; ++i) {
        win[i] = 0.0f;
    }
    for (uint i = 1; i < p.taps; ++i) {  // position - i into win[8 - i]
        const int pos = int(p.position) - int(i);
        win[8 - i] = pos < 0 ? 0.0f : history[(ulong)(uint(pos) % p.hist) * p.channels + p.offset + c];
    }
    float wk[8];
    for (uint k = 0; k < 8; ++k) {
        wk[k] = k < p.taps ? w[k + p.taps * c] : 0.0f;
    }
    const uint per = p.heads != 0 ? p.cols / p.heads : 1;
    const uint head = c / per;
    for (uint t = 0; t < p.n; ++t) {
        const float xt = x[(ulong)t * p.cols + c];
        for (uint i = 0; i < 7; ++i) {
            win[i] = win[i + 1];
        }
        win[7] = xt;
        float sum = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            if (k < p.taps) {
                sum = fma(win[8 - p.taps + k], wk[k], sum);
            }
        }
        if (p.heads != 0) {
            device const float* d = dyn + (ulong)t * p.heads * p.taps + head * p.taps;
            for (uint lag = 0; lag < 8; ++lag) {
                if (lag < p.taps) {
                    sum += win[7 - lag] * d[lag];
                }
            }
        }
        const float r = (xt + sum) * p.scale;
        device float* o = out + (ulong)t * p.cols + c;
        if (p.mode == 1) {
            *o += r;
        } else {
            *o = r;
        }
    }
    const uint keep = min(p.n, p.hist);
    for (uint t = p.n - keep; t < p.n; ++t) {
        history[(ulong)((p.position + t) % p.hist) * p.channels + p.offset + c] = x[(ulong)t * p.cols + c];
    }
}

// ---- Q, K, V, R before the attention -----------------------------------------

struct InkQkvParams {
    uint n;
    uint position;
    uint heads;
    uint kv_heads;
    uint dim;   // head size: 128 (4 per lane)
    uint rel;   // bias features per head: at most 32
    uint rows;  // cache rows of the slot (position p at row p % rows)
    uint full;  // a full-attention layer: Q and R scaled by the log-scaled position
    float qk_clip;
    float rel_clip;
    float eps;
    float inv_floor;
    float alpha;
};

// x * min(1, t / |x|) as llama.cpp computes it: x / max(|x|, t), times t.
inline float clip_scale(float sumsq, float t) { return 1.0f / max(sqrt(sumsq), t); }

// One simdgroup per (unit, token): units 0 .. heads-1 clip query head h (after
// its channel scales) and its bias features; then a key head each (clipped,
// into the cache) and a value head each (RMS-normalised, into the cache).
template <typename KV>
kernel void ink_qkv_t(device float* q [[buffer(0)]], device float* r [[buffer(1)]], device const float* k [[buffer(2)]],
                      device const float* v [[buffer(3)]], device const float* q_clip [[buffer(4)]],
                      device const float* rel_clip [[buffer(5)]], device KV* k_cache [[buffer(6)]],
                      device KV* v_cache [[buffer(7)]], constant InkQkvParams& p [[buffer(8)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint unit = tg.x, t = tg.y;
    const uint pos = p.position + t;
    const uint d0 = lane * 4;
    if (unit < p.heads) {
        float factor = 1.0f;
        if (p.full) {
            const float x = max((float(pos) + 1.0f) * p.inv_floor, 1.0f);
            factor = fma(precise::log(x), p.alpha, 1.0f);
        }
        const uint h = unit;
        device float4* qh = (device float4*)(q + ((ulong)t * p.heads + h) * p.dim + d0);
        float4 qv = *qh * *(device const float4*)(q_clip + h * p.dim + d0);
        const float qs = clip_scale(simd_sum(dot(qv, qv)), p.qk_clip);
        qv = qv * qs * p.qk_clip;
        if (p.full) {
            qv *= factor;
        }
        *qh = qv;
        device float* rh = r + ((ulong)t * p.heads + h) * p.rel;
        const bool mine = lane < p.rel;
        float rv = mine ? rh[lane] * rel_clip[h * p.rel + lane] : 0.0f;
        const float rs = clip_scale(simd_sum(rv * rv), p.rel_clip);
        rv = rv * rs * p.rel_clip;
        if (p.full) {
            rv *= factor;
        }
        if (mine) {
            rh[lane] = rv;
        }
        return;
    }
    const uint row = pos % p.rows;
    if (unit < p.heads + p.kv_heads) {
        const uint g = unit - p.heads;
        float4 kv = *(device const float4*)(k + ((ulong)t * p.kv_heads + g) * p.dim + d0);
        const float ks = clip_scale(simd_sum(dot(kv, kv)), p.qk_clip);
        kv = kv * ks * p.qk_clip;
        kv_put4(kv_row(k_cache, (ulong)g * p.rows + row, p.dim), d0, kv);
        return;
    }
    const uint g = unit - p.heads - p.kv_heads;
    float4 vv = *(device const float4*)(v + ((ulong)t * p.kv_heads + g) * p.dim + d0);
    const float vs = rsqrt(simd_sum(dot(vv, vv)) / float(p.dim) + p.eps);
    kv_put4(kv_row(v_cache, (ulong)g * p.rows + row, p.dim), d0, vv * vs);
}

typedef decltype(ink_qkv_t<half>) ink_qkv_f16_t;
typedef decltype(ink_qkv_t<KvQ8>) ink_qkv_q8_t;
template [[host_name("ink_qkv")]] kernel ink_qkv_f16_t ink_qkv_t<half>;
template [[host_name("ink_qkv_q8")]] kernel ink_qkv_q8_t ink_qkv_t<KvQ8>;

// ---- attention ---------------------------------------------------------------

struct InkAttnParams {
    uint n;
    uint position;
    uint heads;
    uint kv_heads;
    uint dim;     // 128
    uint rows;    // cache rows of the slot
    uint window;  // a token sees its last `window` positions (0: all)
    uint extent;  // distances with a bias row (past it the bias is 0)
    uint rel;     // bias features per head (at most 32)
    uint splits;  // position ranges per (token, kv head); > 1 writes partials for ink_attn_combine
    uint chunk;   // positions per split, a multiple of 128
    uint write_half;
    float scale;
};

constant uint kInkGroup = 4;  // query heads per kv head, at most

// The scores' dot products q . k of one 128-value key row with the group's
// query heads (staged in threadgroup memory as float4s).
inline void ink_key_dots(device const half* kr, threadgroup float4 (&qs)[kInkGroup][32], uint group,
                         thread float (&d)[kInkGroup]) {
    for (uint h = 0; h < kInkGroup; ++h) {
        d[h] = 0.0f;
    }
    for (uint i = 0; i < 32; ++i) {
        const float4 kv = kv_get4(kr, 4 * i);
        for (uint h = 0; h < kInkGroup; ++h) {
            if (h < group) {
                d[h] += dot(kv, qs[h][i]);
            }
        }
    }
}

// q8_0: the row's 4 blocks (136 bytes, 8-byte aligned) read as 17 uint2s; a
// block's bytes start at 34 b, so the odd blocks' values are word-aligned and
// the even blocks' straddle words (rejoined by shifts). Each block's sums are
// scaled once.
inline void ink_key_dots(device const KvQ8* kr, threadgroup float4 (&qs)[kInkGroup][32], uint group,
                         thread float (&d)[kInkGroup]) {
    uint w[34];
    device const uint2* r2 = (device const uint2*)kr;
    for (uint i = 0; i < 17; ++i) {
        const uint2 x = r2[i];
        w[2 * i] = x.x;
        w[2 * i + 1] = x.y;
    }
    for (uint h = 0; h < kInkGroup; ++h) {
        d[h] = 0.0f;
    }
    for (uint b = 0; b < 4; ++b) {
        const uint first = (34 * b) / 4;  // the word holding the scale
        const bool odd = b % 2 == 1;
        const float scale = float(as_type<half2>(w[first])[odd ? 1 : 0]);
        float bd[kInkGroup];
        for (uint h = 0; h < kInkGroup; ++h) {
            bd[h] = 0.0f;
        }
        for (uint i = 0; i < 8; ++i) {
            const uint word = odd ? w[first + 1 + i] : (w[first + i] >> 16) | (w[first + i + 1] << 16);
            const float4 kv = float4(as_type<char4>(word));
            for (uint h = 0; h < kInkGroup; ++h) {
                if (h < group) {
                    bd[h] += dot(kv, qs[h][8 * b + i]);
                }
            }
        }
        for (uint h = 0; h < kInkGroup; ++h) {
            d[h] = fma(bd[h], scale, d[h]);
        }
    }
}

// Threadgroup (split, kv head g, token t), 4 simdgroups taking 32 positions at
// a time, a lane per position: scores q . k * scale + bias(d) - sink with
// bias(d) = table[d] . r for distance d < extent, an online softmax that
// starts from the zero sink logit (m = 0, l = 1 in split 0), and the weighted
// values (a lane per 4 dimensions). The simdgroups merge in threadgroup
// memory; with one split the output is normalised and gated (x sigmoid(gate)).
template <typename KV>
kernel void ink_attention_t(device const float* q [[buffer(0)]], device const KV* k_cache [[buffer(1)]],
                            device const KV* v_cache [[buffer(2)]], device const float* r [[buffer(3)]],
                            device const float* sinks [[buffer(4)]], device const float* table [[buffer(5)]],
                            device const float* gate [[buffer(6)]], device float* out [[buffer(7)]],
                            device half* out_h [[buffer(8)]], device float* partial [[buffer(9)]],
                            constant InkAttnParams& p [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 qs[kInkGroup][32];
    threadgroup float rs[kInkGroup][32];
    threadgroup float ms[4][kInkGroup], ls[4][kInkGroup];
    threadgroup float4 accs[4][kInkGroup][32];
    const uint split = tg.x, g = tg.y, t = tg.z;
    const uint group = p.heads / p.kv_heads;
    const uint pos = p.position + t;
    const uint start = (p.window != 0 && pos + 1 > p.window) ? pos + 1 - p.window : 0;
    const uint lo = start + split * p.chunk, hi = min(lo + p.chunk, pos + 1);
    for (uint i = tid; i < group * 32; i += 128) {
        const uint h = i / 32, j = i % 32;
        qs[h][j] = *(device const float4*)(q + ((ulong)t * p.heads + g * group + h) * p.dim + 4 * j);
        rs[h][j] = j < p.rel ? r[((ulong)t * p.heads + g * group + h) * p.rel + j] : 0.0f;
    }
    float sink[kInkGroup];
    for (uint h = 0; h < kInkGroup; ++h) {
        sink[h] = h < group ? sinks[(ulong)t * p.heads + g * group + h] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m[kInkGroup], l[kInkGroup];
    float4 acc[kInkGroup];
    for (uint h = 0; h < kInkGroup; ++h) {
        m[h] = 0.0f;                                   // the sink logit, 0, takes part in the maximum ...
        l[h] = (split == 0 && sg == 0) ? 1.0f : 0.0f;  // ... and once in the sum
        acc[h] = 0.0f;
    }
    device const KV* kbase = kv_row(k_cache, (ulong)g * p.rows, p.dim);
    device const KV* vbase = kv_row(v_cache, (ulong)g * p.rows, p.dim);
    for (uint j0 = lo + sg * 32; j0 < hi; j0 += 128) {
        const uint j = j0 + lane;
        const bool valid = j < hi;
        device const KV* kr = kv_row(kbase, (ulong)((valid ? j : j0) % p.rows), p.dim);
        float d[kInkGroup];
        ink_key_dots(kr, qs, group, d);
        const uint dist = pos - (valid ? j : j0);
        const bool biased = dist < p.extent;
        device const float* tb = table + (ulong)(biased ? dist : 0) * p.rel;
        float pl[kInkGroup];
        for (uint h = 0; h < kInkGroup; ++h) {
            if (h >= group) {
                pl[h] = 0.0f;
                continue;
            }
            float b = 0.0f;
            if (biased) {
                for (uint i = 0; i < p.rel; ++i) {
                    b = fma(tb[i], rs[h][i], b);
                }
            }
            const float s = valid ? d[h] * p.scale + (b - sink[h]) : -1.0e30f;
            const float mnew = max(m[h], simd_max(s));
            const float corr = exp(m[h] - mnew);
            pl[h] = valid ? exp(s - mnew) : 0.0f;
            l[h] = l[h] * corr + simd_sum(pl[h]);
            acc[h] *= corr;
            m[h] = mnew;
        }
        const uint count = min(32u, hi - j0);
        for (uint u = 0; u < count; ++u) {
            const float4 vv = kv_get4(kv_row(vbase, (ulong)((j0 + u) % p.rows), p.dim), 4 * lane);
            for (uint h = 0; h < kInkGroup; ++h) {
                if (h < group) {
                    acc[h] += simd_shuffle(pl[h], u) * vv;
                }
            }
        }
    }
    for (uint h = 0; h < kInkGroup; ++h) {
        if (lane == 0) {
            ms[sg][h] = m[h];
            ls[sg][h] = l[h];
        }
        accs[sg][h][lane] = acc[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* af = (threadgroup const float*)accs;
    for (uint h = 0; h < group; ++h) {
        float mx = ms[0][h];
        for (uint s = 1; s < 4; ++s) {
            mx = max(mx, ms[s][h]);
        }
        float L = 0.0f, O = 0.0f;
        for (uint s = 0; s < 4; ++s) {
            const float f = exp(ms[s][h] - mx);
            L += ls[s][h] * f;
            O += af[(s * kInkGroup + h) * 128 + tid] * f;
        }
        const uint head = g * group + h;
        if (p.splits == 1) {
            const ulong o = ((ulong)t * p.heads + head) * p.dim + tid;
            const float gv = gate[o];
            const float v = O / L * (1.0f / (1.0f + exp(-gv)));
            out[o] = v;
            if (p.write_half) {
                out_h[o] = half(v);
            }
        } else {
            device float* part = partial + (((ulong)t * p.heads + head) * p.splits + split) * (p.dim + 2);
            if (tid == 0) {
                part[0] = mx;
                part[1] = L;
            }
            part[2 + tid] = O;
        }
    }
}

typedef decltype(ink_attention_t<half>) ink_attention_f16_t;
typedef decltype(ink_attention_t<KvQ8>) ink_attention_q8_t;
template [[host_name("ink_attention")]] kernel ink_attention_f16_t ink_attention_t<half>;
template [[host_name("ink_attention_q8")]] kernel ink_attention_q8_t ink_attention_t<KvQ8>;

// One threadgroup (128 threads, a dimension each) per (token, head): the splits merged, normalised and gated.
kernel void ink_attn_combine(device const float* partial [[buffer(0)]], device const float* gate [[buffer(1)]],
                             device float* out [[buffer(2)]], device half* out_h [[buffer(3)]],
                             constant InkAttnParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    device const float* part = partial + (ulong)row * p.splits * (p.dim + 2);
    float mx = part[0];
    for (uint s = 1; s < p.splits; ++s) {
        mx = max(mx, part[s * (p.dim + 2)]);
    }
    float L = 0.0f, O = 0.0f;
    for (uint s = 0; s < p.splits; ++s) {
        device const float* ps = part + s * (p.dim + 2);
        const float f = exp(ps[0] - mx);
        L += ps[1] * f;
        O += ps[2 + tid] * f;
    }
    const ulong o = (ulong)row * p.dim + tid;
    const float gv = gate[o];
    const float v = O / L * (1.0f / (1.0f + exp(-gv)));
    out[o] = v;
    if (p.write_half) {
        out_h[o] = half(v);
    }
}

// ---- MoE -----------------------------------------------------------------------

struct InkRouteParams {
    uint n;
    uint experts;  // at most 1024
    uint used;     // at most 32
    uint dim;
    uint direct;  // also lay the assignments out in their own order (as moe_route) for the per-row gemv
    uint has_bias;
    float w_scale;  // the routed weights' scale (0 or 1: none)
};

// One threadgroup (256 threads) per token: sigmoid probabilities, the top
// `used` by probability + selection bias (the lower index among equals, NaN
// last), their probabilities renormalised (sum + 1e-20) and scaled.
kernel void ink_route(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                      device uint* choice [[buffer(2)]], device float* weight [[buffer(3)]],
                      constant InkRouteParams& p [[buffer(4)]], device uint* assign_expert [[buffer(5)]],
                      device float* assign_weight [[buffer(6)]], device uint* slot [[buffer(7)]],
                      device const float* x [[buffer(8)]], device float* assign_x [[buffer(9)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float prob[1024];
    threadgroup float sel[1024];
    threadgroup float best_v[8];
    threadgroup uint best_i[8];
    threadgroup uint picked[32];
    device const float* row = logits + (ulong)t * p.experts;
    for (uint e = tid; e < p.experts; e += 256) {
        const float pr = 1.0f / (1.0f + exp(-row[e]));
        prob[e] = pr;
        const float s = p.has_bias ? pr + bias[e] : pr;
        sel[e] = nan_bits(s) ? -1.0e38f : s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < p.used; ++k) {
        float v = -3.0e38f;
        uint idx = 0xFFFFFFFFu;
        for (uint e = tid; e < p.experts; e += 256) {
            if (sel[e] > v) {
                v = sel[e];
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
            bi = min(bi, p.experts - 1u);
            picked[k] = bi;
            sel[bi] = -3.4e38f;  // taken
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float total = 0.0f;
        for (uint k = 0; k < p.used; ++k) {
            total += prob[picked[k]];
        }
        total += 1e-20f;
        for (uint k = 0; k < p.used; ++k) {
            float w = prob[picked[k]] / total;
            if (p.w_scale != 0.0f && p.w_scale != 1.0f) {
                w *= p.w_scale;
            }
            choice[t * p.used + k] = picked[k];
            weight[t * p.used + k] = w;
            if (p.direct) {
                assign_expert[t * p.used + k] = picked[k];
                assign_weight[t * p.used + k] = w;
                slot[t * p.used + k] = t * p.used + k;
            }
        }
    }
    if (p.direct) {
        for (uint k = 0; k < p.used; ++k) {
            device float* o = assign_x + (ulong)(t * p.used + k) * p.dim;
            for (uint i = tid; i < p.dim; i += 256) {
                o[i] = x[(ulong)t * p.dim + i];
            }
        }
    }
}

struct InkSituParams {
    uint count;  // assignments x ff
    uint ff;
    float beta;
    float linear_beta;  // 0: the up projection passes unchanged
    uint write_half;
};

// The SITU activation of each assignment's gate/up product (scaled by its
// expert's weight scale first): beta tanh(g / beta) sigmoid(g) lb tanh(u / lb).
kernel void ink_situ(device const float* gate_up [[buffer(0)]], device const uint* expert [[buffer(1)]],
                     device const float* scale [[buffer(2)]], device float* act [[buffer(3)]],
                     device half* act_h [[buffer(4)]], constant InkSituParams& p [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.count) {
        return;
    }
    const uint a = i / p.ff, c = i % p.ff;
    const float s = scale[expert[a]];
    const float g = gate_up[(ulong)a * 2 * p.ff + c] * s;
    const float u = gate_up[(ulong)a * 2 * p.ff + p.ff + c] * s;
    const float sig = 1.0f / (1.0f + exp(-g));
    const float av = precise::tanh(g * (1.0f / p.beta)) * p.beta * sig;
    const float up = p.linear_beta > 0.0f ? precise::tanh(u * (1.0f / p.linear_beta)) * p.linear_beta : u;
    const float v = av * up;
    act[i] = v;
    if (p.write_half) {
        act_h[i] = half(v);
    }
}

struct InkCombineParams {
    uint n;
    uint used;
    uint dim;
};

// out[t] = the weighted expert outputs (each times its expert's scale), summed in selection order.
kernel void ink_moe_combine(device const float* expert_out [[buffer(0)]], device const uint* slot [[buffer(1)]],
                            device const float* assign_weight [[buffer(2)]],
                            device const uint* assign_expert [[buffer(3)]], device const float* scale [[buffer(4)]],
                            device float* out [[buffer(5)]], constant InkCombineParams& p [[buffer(6)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.dim) {
        return;
    }
    const uint t = i / p.dim, d = i % p.dim;
    float o = 0.0f;
    for (uint k = 0; k < p.used; ++k) {
        const uint pos = slot[t * p.used + k];
        const float e = expert_out[(ulong)pos * p.dim + d] * scale[assign_expert[pos]];
        if (k == 0) {
            o = e * assign_weight[pos];
        } else {
            o += e * assign_weight[pos];
        }
    }
    out[i] = o;
}

// ---- NVFP4 expert gemv -------------------------------------------------------

// The E2M1 code in the low nibble of n, times 2^-14, without a table: the
// magnitude bits land in a half's exponent and mantissa (as ggml's Metal
// backend and MLX decode it).
inline half ink_e2m1(uint n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

inline float4 ink_e2m1_lo4(uint w) {
    return float4(ink_e2m1(w), ink_e2m1(w >> 8), ink_e2m1(w >> 16), ink_e2m1(w >> 24));
}

inline float4 ink_e2m1_hi4(uint w) {
    return float4(ink_e2m1(w >> 4), ink_e2m1(w >> 12), ink_e2m1(w >> 20), ink_e2m1(w >> 28));
}

struct InkGemvParams {
    uint rows;
    uint cols;
    uint n;             // activation rows (assignments)
    uint expert_bytes;  // row t uses the matrix at ids[t] * expert_bytes (0: one matrix)
};

// out[t][row] = w_e[row] . x[t] for NVFP4 rows, after ggml's
// kernel_mul_mv_nvfp4_f32 (lane pairs take a block each, each lane half a
// block: two scaled sub-blocks of 16), but with R rows per simdgroup (R times
// the blocks of a row a multiple of 16 where it can be, up to 8) and the lane
// pairs taking the (row, block) units in turn, so a row of few blocks (the
// experts' down projection: 18) leaves no lane pair idle. A unit's sum goes
// to its row's accumulator by selects (the row varies with the lane, and
// registers cannot be indexed).
inline uint ink_fp4_rows(uint nb) {
    const uint g = min(nb & (~nb + 1), 16u);  // gcd(nb, 16)
    return min(16u / g, 8u);
}

kernel void ink_gemv_nvfp4(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                           device float* out [[buffer(2)]], constant InkGemvParams& p [[buffer(3)]],
                           device const uint* ids [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.y;
    const uint nb = p.cols / 64;
    const uint R = ink_fp4_rows(nb);
    const uint first = (tg.x * 2 + sg) * R;
    if (first >= p.rows) {
        return;
    }
    const ulong row_bytes = (ulong)nb * 36;
    device const uchar* base = w + (p.expert_bytes != 0 ? (ulong)ids[t] * p.expert_bytes : 0) + first * row_bytes;
    const uint ix = lane / 2, it = lane % 2;
    device const float* xt = x + (ulong)t * p.cols + it * 32;
    float sumf[8];
    for (uint r = 0; r < 8; ++r) {
        sumf[r] = 0.0f;
    }
    const uint units = R * nb;
    for (uint u = ix; u < units; u += 16) {
        const uint r = u / nb, ib = u - r * nb;
        if (first + r >= p.rows) {
            break;  // units run row by row: the rest are past the end too
        }
        device const float4* y4 = (device const float4*)(xt + ib * 64);
        float4 yl[8];
        yl[0] = y4[0];
        yl[1] = y4[2];
        yl[2] = y4[1];
        yl[3] = y4[3];
        yl[4] = y4[4];
        yl[5] = y4[6];
        yl[6] = y4[5];
        yl[7] = y4[7];
        device const uchar* blk = base + r * row_bytes + ib * 36;
        device const uint* pw = (device const uint*)(blk + 4 + 16 * it);
        const uint w0 = pw[0], w1 = pw[1], w2 = pw[2], w3 = pw[3];
        float4 a1 = yl[0] * ink_e2m1_lo4(w0);
        float4 a2 = yl[1] * ink_e2m1_hi4(w0);
        float4 a3 = yl[2] * ink_e2m1_lo4(w1);
        float4 a4 = yl[3] * ink_e2m1_hi4(w1);
        float4 a5 = yl[4] * ink_e2m1_lo4(w2);
        float4 a6 = yl[5] * ink_e2m1_hi4(w2);
        float4 a7 = yl[6] * ink_e2m1_lo4(w3);
        float4 a8 = yl[7] * ink_e2m1_hi4(w3);
        a1 = (a1 + a3) + (a2 + a4);
        a5 = (a5 + a7) + (a6 + a8);
        // 16384 undoes the decode's 2^-14
        const float v = ue4m3_to_float(blk[2 * it]) * 16384.0f * ((a1[0] + a1[1]) + (a1[2] + a1[3])) +
                        ue4m3_to_float(blk[2 * it + 1]) * 16384.0f * ((a5[0] + a5[1]) + (a5[2] + a5[3]));
        for (uint k = 0; k < 8; ++k) {
            sumf[k] += k == r ? v : 0.0f;
        }
    }
    for (uint k = 0; k < 8; ++k) {
        if (k >= R) {
            break;
        }
        const float s = simd_sum(sumf[k]);
        if (lane == 0 && first + k < p.rows) {
            out[(ulong)t * p.rows + first + k] = s;
        }
    }
}

// ---- a few tokens' loop controllers, all of a layer's at once ------------------
//
// For controllers j < count: x_j (inputs region src[j]) and the message m_j
// (messages region msg[j]) give g = down_j [norm(x_j); norm(m_j)] (rank
// values), and the updated input (x - tanh(forget_j g) x) + tanh(gain_j g) m
// goes to inputs region dst[j]. Three kernels instead of five per
// controller: decode is bound by the dispatches' serial chain.

struct InkCtrlParams {
    uint n;  // tokens (at most 8)
    uint dim;
    uint rank;
    uint count;   // controllers (at most 3)
    uint region;  // floats per inputs / messages / ctrl_x region
    float eps;
    uint src[3];
    uint dst[3];
    uint msg[3];
};

// Threadgroup (token t, controller j), 256 threads: ctrl_x[j][t] = [norm(x); norm(m)].
kernel void ink_ctrl_norm(device const float* inputs [[buffer(0)]], device const float* messages [[buffer(1)]],
                          device float* ctrl_x [[buffer(2)]], constant InkCtrlParams& p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint t = tg.x, j = tg.y;
    device const float* x = inputs + (ulong)p.src[j] * p.region + (ulong)t * p.dim;
    device const float* m = messages + (ulong)p.msg[j] * p.region + (ulong)t * p.dim;
    device float* o = ctrl_x + (ulong)j * p.region + (ulong)t * 2 * p.dim;
    float sx = 0.0f, sm = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        sx += x[i] * x[i];
        sm += m[i] * m[i];
    }
    const float ax = rsqrt(group_sum(sx, scratch, lane, sg) / float(p.dim) + p.eps);
    const float am = rsqrt(group_sum(sm, scratch, lane, sg) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256) {
        o[i] = x[i] * ax;
        o[p.dim + i] = m[i] * am;
    }
}

// Threadgroup (row r, controller j), 128 threads: low[j][t][r] = down_j[r] . ctrl_x[j][t] (F32 rows).
kernel void ink_ctrl_down(device const float* w0 [[buffer(0)]], device const float* w1 [[buffer(1)]],
                          device const float* w2 [[buffer(2)]], device const float* ctrl_x [[buffer(3)]],
                          device float* low [[buffer(4)]], constant InkCtrlParams& p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[4][8];
    const uint r = tg.x, j = tg.y;
    const uint cols = 2 * p.dim;
    device const float4* w = (device const float4*)((j == 0 ? w0 : j == 1 ? w1 : w2) + (ulong)r * cols);
    device const float4* xs = (device const float4*)(ctrl_x + (ulong)j * p.region);
    float acc[8];
    for (uint t = 0; t < 8; ++t) {
        acc[t] = 0.0f;
    }
    for (uint i = tid; i < cols / 4; i += 128) {
        const float4 wv = w[i];
        for (uint t = 0; t < 8; ++t) {
            if (t < p.n) {
                acc[t] += dot(wv, xs[t * (cols / 4) + i]);
            }
        }
    }
    for (uint t = 0; t < 8; ++t) {
        const float s = simd_sum(acc[t]);
        if (lane == 0) {
            partial[sg][t] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.n) {
        low[((ulong)j * 8 + tid) * p.rank + r] = partial[0][tid] + partial[1][tid] + partial[2][tid] + partial[3][tid];
    }
}

// Thread (channel e), over the controllers and tokens: gain and forget rows e
// against low[j][t], and the update (every input read before any is written:
// a destination may be another controller's source).
kernel void ink_ctrl_apply(device const float* g0 [[buffer(0)]], device const float* g1 [[buffer(1)]],
                           device const float* g2 [[buffer(2)]], device const float* f0 [[buffer(3)]],
                           device const float* f1 [[buffer(4)]], device const float* f2 [[buffer(5)]],
                           device const float* low [[buffer(6)]], device float* inputs [[buffer(7)]],
                           device const float* messages [[buffer(8)]], constant InkCtrlParams& p [[buffer(9)]],
                           uint e [[thread_position_in_grid]]) {
    if (e >= p.dim) {
        return;
    }
    float res[3][8];
    for (uint j = 0; j < 3; ++j) {
        if (j >= p.count) {
            break;
        }
        device const float4* gr = (device const float4*)((j == 0 ? g0 : j == 1 ? g1 : g2) + (ulong)e * p.rank);
        device const float4* fr = (device const float4*)((j == 0 ? f0 : j == 1 ? f1 : f2) + (ulong)e * p.rank);
        for (uint t = 0; t < 8; ++t) {
            if (t >= p.n) {
                break;
            }
            device const float4* lw = (device const float4*)(low + ((ulong)j * 8 + t) * p.rank);
            float g = 0.0f, f = 0.0f;
            for (uint i = 0; i < p.rank / 4; ++i) {
                const float4 l = lw[i];
                g += dot(gr[i], l);
                f += dot(fr[i], l);
            }
            const float xv = inputs[(ulong)p.src[j] * p.region + (ulong)t * p.dim + e];
            const float mv = messages[(ulong)p.msg[j] * p.region + (ulong)t * p.dim + e];
            const float kept = xv - precise::tanh(f) * xv;
            res[j][t] = kept + precise::tanh(g) * mv;
        }
    }
    for (uint j = 0; j < 3; ++j) {
        if (j >= p.count) {
            break;
        }
        for (uint t = 0; t < 8; ++t) {
            if (t >= p.n) {
                break;
            }
            inputs[(ulong)p.dst[j] * p.region + (ulong)t * p.dim + e] = res[j][t];
        }
    }
}

// ---- up to three norms of the same rows at once (Q, K, V inputs) --------------

struct InkNorm3Params {
    uint dim;
    uint region;  // floats from one input region to the next
    float eps;
    uint write_half;
    uint src[3];  // input region of norm j
};

// Threadgroup (row, j), 256 threads: out_j = norm(inputs region src[j]) * w_j (and its half copy).
kernel void ink_norm3(device const float* inputs [[buffer(0)]], device const float* w0 [[buffer(1)]],
                      device const float* w1 [[buffer(2)]], device const float* w2 [[buffer(3)]],
                      device float* o0 [[buffer(4)]], device float* o1 [[buffer(5)]], device float* o2 [[buffer(6)]],
                      device half* h0 [[buffer(7)]], device half* h1 [[buffer(8)]], device half* h2 [[buffer(9)]],
                      constant InkNorm3Params& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    const uint row = tg.x, j = tg.y;
    device const float* in = inputs + (ulong)p.src[j] * p.region + (ulong)row * p.dim;
    device const float* w = j == 0 ? w0 : j == 1 ? w1 : w2;
    device float* o = (j == 0 ? o0 : j == 1 ? o1 : o2) + (ulong)row * p.dim;
    device half* oh = (j == 0 ? h0 : j == 1 ? h1 : h2) + (ulong)row * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        sum += in[i] * in[i];
    }
    const float scale = rsqrt(group_sum(sum, scratch, lane, sg) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256) {
        const float v = in[i] * scale * w[i];
        o[i] = v;
        if (p.write_half) {
            oh[i] = half(v);
        }
    }
}
