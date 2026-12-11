// Audio encoder kernels (brisk-metal's audio.rs), compiled after vision.metal
// (whose matrix product and RMS norm they share) when a GPU audio encoder
// starts: gemma4a's subsampling convolution columns, LayerNorm + ReLU over
// channels, SiLU, scaled residual adds, the q/k scales, the local attention
// with relative positions and soft cap, the GLU and the causal depthwise
// convolution.

// The columns of a 3 x 3 stride-2 convolution (padded by one on each side in
// time and frequency): row (t, f) of the output, (channel, time tap,
// frequency tap) values from x (frames x freq x channels). One thread per value.
struct ColumnParams {
    uint frames, freq, channels, out_frames, out_freq;
};

kernel void aud_columns(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                        constant ColumnParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint k = p.channels * 9;
    const uint total = p.out_frames * p.out_freq * k;
    if (gid >= total) {
        return;
    }
    const uint row = gid / k, e = gid % k;
    const uint to = row / p.out_freq, fo = row % p.out_freq;
    const uint c = e / 9, kt = (e / 3) % 3, kf = e % 3;
    const int ti = int(2 * to + kt) - 1, fi = int(2 * fo + kf) - 1;
    const bool inside = ti >= 0 && ti < int(p.frames) && fi >= 0 && fi < int(p.freq);
    out[gid] = inside ? x[((ulong)ti * p.freq + (ulong)fi) * p.channels + c] : 0.0f;
}

// LayerNorm over each row of `dim` (weight, no bias), then ReLU, in place. One simdgroup per row.
kernel void aud_norm_relu(device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          constant uint& dim [[buffer(2)]], constant float& eps [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float* v = x + (ulong)row * dim;
    float sum = 0.0f;
    for (uint i = lane; i < dim; i += 32) {
        sum += v[i];
    }
    const float mean = simd_sum(sum) / float(dim);
    float var = 0.0f;
    for (uint i = lane; i < dim; i += 32) {
        const float d = v[i] - mean;
        var += d * d;
    }
    const float scale = 1.0f / sqrt(simd_sum(var) / float(dim) + eps);
    for (uint i = lane; i < dim; i += 32) {
        v[i] = max((v[i] - mean) * scale * w[i], 0.0f);
    }
}

// SiLU in place: x / (1 + e^-x).
kernel void aud_silu(device float* x [[buffer(0)]], constant uint& count [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < count) {
        const float v = x[i];
        x[i] = v / (1.0f + exp(-v));
    }
}

// x += alpha * y.
kernel void aud_add_scaled(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                           constant uint& count [[buffer(2)]], constant float& alpha [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < count) {
        x[i] += y[i] * alpha;
    }
}

// The query and key scales: rows of [q | k | v]; q = (q * qs) * pds[dim in head], k *= ks.
struct ScaleParams {
    uint n, embd, d;
    float qs, ks;
};

kernel void aud_qk_scale(device float* qkv [[buffer(0)]], device const float* pds [[buffer(1)]],
                         constant ScaleParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n * 2 * p.embd) {
        return;
    }
    const uint t = gid / (2 * p.embd), j = gid % (2 * p.embd);
    device float* v = qkv + (ulong)t * 3 * p.embd + j;
    if (j < p.embd) {
        *v = (*v * p.qs) * pds[j % p.d];
    } else {
        *v *= p.ks;
    }
}

// Local causal attention with relative positions: query row i of head h sees keys i-11..i;
// score = q.k_j + q.rel[i-j] (rel rows of the width, distance d at row d), soft-capped,
// softmaxed; out = sum p v. One simdgroup per (row, head), each lane d / 32 dimensions.
struct LocalParams {
    uint n, heads, d, embd;
    float softcap;
};

kernel void aud_attention(device const float* qkv [[buffer(0)]], device const float* rel [[buffer(1)]],
                          device float* out [[buffer(2)]], constant LocalParams& p [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint i = group / p.heads, h = group % p.heads;
    if (i >= p.n) {
        return;
    }
    const uint ld = 3 * p.embd;
    device const float* q = qkv + (ulong)i * ld + h * p.d;
    const uint first = i >= 11 ? i - 11 : 0;
    float scores[12];
    float best = -INFINITY;
    for (uint j = first; j <= i; ++j) {
        device const float* k = qkv + (ulong)j * ld + p.embd + h * p.d;
        device const float* r = rel + (ulong)(i - j) * p.embd + h * p.d;
        float ac = 0.0f, bd = 0.0f;
        for (uint x = lane; x < p.d; x += 32) {
            ac += q[x] * k[x];
            bd += q[x] * r[x];
        }
        const float s = precise::tanh((simd_sum(ac) + simd_sum(bd)) * (1.0f / p.softcap)) * p.softcap;
        scores[j - first] = s;
        best = max(best, s);
    }
    float sum = 0.0f;
    for (uint j = first; j <= i; ++j) {
        scores[j - first] = exp(scores[j - first] - best);
        sum += scores[j - first];
    }
    const float inv = 1.0f / sum;
    device float* o = out + (ulong)i * p.embd + h * p.d;
    for (uint x = lane; x < p.d; x += 32) {
        float acc = 0.0f;
        for (uint j = first; j <= i; ++j) {
            acc += scores[j - first] * inv * qkv[(ulong)j * ld + 2 * p.embd + h * p.d + x];
        }
        o[x] = acc;
    }
}

// GLU: out[t][j] = wide[t][j] * sigmoid(wide[t][embd + j]).
kernel void aud_glu(device const float* wide [[buffer(0)]], device float* out [[buffer(1)]],
                    constant uint2& ne [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint embd = ne.x;
    if (gid >= ne.y) {
        return;
    }
    const uint t = gid / embd, j = gid % embd;
    device const float* row = wide + (ulong)t * 2 * embd;
    out[gid] = row[j] * (1.0f / (1.0f + exp(-row[embd + j])));
}

// The causal depthwise convolution: out[t][j] = sum_k x[t - (K-1) + k][j] w[j][k].
struct DwParams {
    uint n, embd, taps;
};

kernel void aud_dwconv(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                       device float* out [[buffer(2)]], constant DwParams& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n * p.embd) {
        return;
    }
    const uint t = gid / p.embd, j = gid % p.embd;
    float acc = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
        const int at = int(t + k) - int(p.taps - 1);
        if (at >= 0) {
            acc += x[(ulong)at * p.embd + j] * w[j * p.taps + k];
        }
    }
    out[gid] = acc;
}
