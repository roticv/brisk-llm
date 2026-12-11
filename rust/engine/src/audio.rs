//! Audio encoders: an audio clip, preprocessed into features (`brisk::audio`:
//! log-mel frames, or raw sample frames), becomes rows in the language model's
//! embedding space, which the sessions take in place of the clip's
//! placeholder tokens (`Engine::eval_audio`). Gemma 4's two kinds, as
//! llama.cpp's tools/mtmd/models/{gemma4a,gemma4ua}.cpp build them:
//!
//! - **gemma4a** (Gemma 4 E2B, E4B): a conformer over 128-bin log-mel frames
//!   (10 ms apart). Two 3 x 3 convolutions of stride 2 (time and frequency,
//!   the frequency padded by one on both sides, the time by one zero frame on
//!   each: a stream's cold start), each followed by a LayerNorm over its
//!   channels and a ReLU, shrink time and frequency by four (a row per 40 ms);
//!   the channels and remaining frequencies (32 x 32) are flattened channel
//!   fastest and projected. Then conformer blocks: a half-step SiLU MLP
//!   (RMS norms before and after, half its output added); local causal
//!   self-attention (each row sees itself and the 11 before it; queries scaled
//!   by 1/sqrt(d)/ln 2 and a learned per-dimension scale, keys by
//!   ln(1 + e)/ln 2; a relative position term: the query times a projection
//!   of a sinusoid of the distance; scores soft-capped at 50) with an RMS norm
//!   of its output; a convolution module (RMS norm, a pointwise projection to
//!   twice the width, a GLU, a causal depthwise convolution of 5, an RMS norm,
//!   SiLU, a pointwise projection); a second half-step MLP; an RMS norm. The
//!   block matrices are Gemma 4's clippable projections (input and product
//!   clamped). Then a projection (with a bias), an RMS norm (no weight) and
//!   the projection into the model.
//! - **gemma4ua** (Gemma 4 12B): no encoder. Each frame of 640 raw samples
//!   (40 ms) RMS-normalised and projected into the model.
//!
//! The CPU encoder follows ggml's CPU arithmetic where it can (the F16
//! columns of ggml_conv_2d, ggml_vec_dot_f32's and tinyBLAS's accumulation
//! orders, its vectorised exp in SiLU and softmax, fused multiply-adds where
//! clang fuses them): the 8-bit quantisation of the activations before each
//! product turns any rounding difference into a different integer, and those
//! grow over the blocks. On llama.cpp's Apple build the two subsampling
//! LayerNorms go through vDSP, which is not reproduced; everything else is.
//!
//! `brisk::projector` loads and validates the weights; this module trusts the shapes.

use std::sync::Arc;

use brisk_kernels::half;

use crate::Shared;
use crate::model::Floats;
use crate::vision::{Embeddings, Encoder, Linear};
use crate::{Result, fail};

/// The audio projector families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioKind {
    /// Gemma 4 E2B/E4B: a conformer over log-mel frames.
    Gemma4A,
    /// Gemma 4 12B: raw sample frames, normalised and projected.
    Gemma4UA,
}

impl AudioKind {
    /// The GGUF name (`clip.audio.projector_type`).
    pub fn name(self) -> &'static str {
        match self {
            AudioKind::Gemma4A => "gemma4a",
            AudioKind::Gemma4UA => "gemma4ua",
        }
    }
}

/// gemma4a's attention: a row attends to itself and the MAX_PAST - 1 rows
/// before it (llama.cpp's chunk_size 12 and max_past 12: keys at distances
/// 0..=11).
pub const MAX_PAST: usize = 12;
/// gemma4a's attention logit soft cap.
pub const SOFTCAP: f32 = 50.0;

/// An audio encoder's shape (validated by `brisk::projector`).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioConfig {
    pub kind: AudioKind,
    /// The feature width: mel bins (gemma4a) or samples per frame (gemma4ua).
    pub feature_dim: u32,
    /// The conformer's width, heads, MLP width and depth (gemma4a).
    pub embedding_dim: u32,
    pub head_count: u32,
    pub feed_forward_dim: u32,
    pub layer_count: u32,
    /// The subsampling convolutions' output channels (gemma4a).
    pub conv_channels: [u32; 2],
    /// The depthwise convolution's kernel (gemma4a).
    pub conv_kernel: u32,
    /// The width after the conformer's output projection (gemma4a), the
    /// projection into the model's input.
    pub hidden_dim: u32,
    /// The output rows' width (the language model's embedding width).
    pub output_dim: u32,
    pub eps: f32,
}

impl AudioConfig {
    pub fn head_dim(&self) -> usize {
        (self.embedding_dim / self.head_count.max(1)) as usize
    }

    /// The rows `frames` feature frames encode to: a quarter (two stride-2
    /// convolutions) for gemma4a, one each for gemma4ua.
    pub fn rows_for(&self, frames: usize) -> usize {
        match self.kind {
            AudioKind::Gemma4A => conv_out(conv_out(frames)),
            AudioKind::Gemma4UA => frames,
        }
    }
}

/// The length a 3-tap stride-2 convolution padded by one on each side leaves.
pub fn conv_out(n: usize) -> usize {
    if n == 0 { 0 } else { (n - 1) / 2 + 1 }
}

#[derive(Clone, Debug)]
pub struct AudioLayer {
    /// The first half-step MLP: norm, up, down, post-norm.
    pub ffn_norm: Floats,
    pub ffn_up: Linear,
    pub ffn_down: Linear,
    pub ffn_post_norm: Floats,
    /// Attention: the pre-norm, q, k, v, the per-dimension query scale (head_dim),
    /// the relative position projection, out, the post-norm.
    pub attn_pre_norm: Floats,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub per_dim_scale: Floats,
    pub k_rel: Linear,
    pub out: Linear,
    pub attn_post_norm: Floats,
    /// The convolution module: the pre-norm (GGUF `conv_norm`), the pointwise
    /// projection to 2 x width, the depthwise kernel (width x conv_kernel, the
    /// taps of a channel together, oldest first), the norm after it (GGUF
    /// `norm_conv`), the pointwise projection back.
    pub conv_pre_norm: Floats,
    pub conv_pw1: Linear,
    pub conv_dw: Floats,
    pub conv_post_norm: Floats,
    pub conv_pw2: Linear,
    /// The second half-step MLP.
    pub ffn_norm_1: Floats,
    pub ffn_up_1: Linear,
    pub ffn_down_1: Linear,
    pub ffn_post_norm_1: Floats,
    /// The block's output norm.
    pub ln2: Floats,
}

/// An audio encoder's weights. The views point into the projector's mapped
/// file or into `owned`; `keep_alive` holds the mapping.
pub struct AudioModel {
    pub config: AudioConfig,
    /// gemma4a: the two subsampling convolutions' kernels (out channels x in
    /// channels x 3 (time) x 3 (frequency)) and their LayerNorms' weights.
    pub conv: [Floats; 2],
    pub conv_norm: [Floats; 2],
    /// gemma4a: the projection of the flattened convolution output.
    pub input_projection: Linear,
    pub layers: Vec<AudioLayer>,
    /// gemma4a: the conformer's output projection (a bias).
    pub output_projection: Linear,
    /// The weight of the RMS norm before the projection into the model (empty: none).
    pub soft_emb_norm: Floats,
    /// The projection into the model.
    pub projection: Linear,
    pub owned: Vec<Box<[f32]>>,
    pub keep_alive: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

// SAFETY: the views are of immutable memory kept alive by the model itself.
unsafe impl Send for AudioModel {}
// SAFETY: as above.
unsafe impl Sync for AudioModel {}

/// One segment's features: `frames` rows of `config.feature_dim` floats.
pub struct Features<'a> {
    pub data: &'a [f32],
    pub frames: usize,
}

/// An encoder bound to its model: the CPU's (`CpuAudioEncoder`) or the GPU's.
pub trait AudioEncoder {
    /// One segment's rows (`config.rows_for(frames)` of `output_dim`; width
    /// the row count, height 1).
    fn encode(&mut self, features: &Features) -> Result<Embeddings>;
}

/// The CPU encoder of an audio model.
pub struct CpuAudioEncoder {
    pub model: Arc<AudioModel>,
    pub encoder: Encoder,
}

impl AudioEncoder for CpuAudioEncoder {
    fn encode(&mut self, features: &Features) -> Result<Embeddings> {
        self.encoder.encode_audio(&self.model, features)
    }
}

/// The sinusoid gemma4a's relative positions are projected from, for the
/// distances 0..=MAX_PAST (row d: distance d), as llama.cpp computes it in
/// float: sin then cos of d * exp(-i ln(1e4) / (width/2 - 1)).
pub fn position_sinusoid(width: usize) -> Vec<f32> {
    let half = width / 2;
    let increment = 10000.0f32.ln() / (half.max(2) - 1) as f32;
    let mut out = vec![0.0f32; (MAX_PAST + 1) * width];
    for d in 0..=MAX_PAST {
        let row = &mut out[d * width..(d + 1) * width];
        for i in 0..half {
            let scaled = d as f32 * (-(i as f32) * increment).exp();
            row[i] = scaled.sin();
            row[i + half] = scaled.cos();
        }
    }
    out
}

/// The query scale before the per-dimension one: 1/sqrt(d) / ln 2.
pub fn query_scale(d: usize) -> f32 {
    (1.0 / (d as f32).sqrt()) / 2.0f32.ln()
}

/// The key scale: ln(1 + e) / ln 2.
pub fn key_scale() -> f32 {
    (1.0f32 + 1.0f32.exp()).ln() / 2.0f32.ln()
}

/// ggml's vectorised e^x on NEON (ggml_v_expf, after ARM's optimized
/// routines: at most 1.5 ulp off), lane by lane: llama.cpp's CPU SiLU and
/// softmax use it, and the products after them quantise their inputs to 8
/// bits, so its exact values matter.
#[inline]
pub fn ggml_expf(x: f32) -> f32 {
    let r = f32::from_bits(0x4b40_0000); // 0x1.8p23
    let z = x.mul_add(f32::from_bits(0x3fb8_aa3b), r); // 0x1.715476p+0
    let n = z - r;
    let b = (-n).mul_add(
        f32::from_bits(0x35bf_be8e),
        (-n).mul_add(f32::from_bits(0x3f31_7200), x),
    );
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    let c = n.abs() > 126.0;
    let u = b * b;
    let p1 = f32::from_bits(0x3e2a_af33).mul_add(b, f32::from_bits(0x3eff_fedb)); // 0x1.555e66p-3, 0x1.fffdb6p-2
    let p2 = f32::from_bits(0x3c07_2010).mul_add(b, f32::from_bits(0x3d2b_9f17)); // 0x1.0e4020p-7, 0x1.573e2ep-5
    let j = p2.mul_add(u, p1).mul_add(u, f32::from_bits(0x3f7f_fff6) * b); // 0x1.ffffecp-1
    if !c {
        return j.mul_add(k, k);
    }
    let d: u32 = if n <= 0.0 { 0x8200_0000 } else { 0 };
    let s1 = f32::from_bits(d.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(d));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        s2.mul_add(j, s2) * s1
    }
}

/// ggml's SiLU on NEON: x / (1 + e^-x) with ggml_expf.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + ggml_expf(0.0 - x))
}

/// ggml_vec_dot_f32 on NEON: four accumulators of four lanes over steps of 16
/// (fused multiply-adds), reduced (0 + 2, 1 + 3, then 0 + 1, then the lanes
/// pairwise), the rest fused on in order.
#[inline]
pub fn dot_vec16(a: &[f32], b: &[f32]) -> f32 {
    let np = a.len() & !15;
    let mut acc = [[0.0f32; 4]; 4];
    for (ca, cb) in a[..np].chunks_exact(16).zip(b[..np].chunks_exact(16)) {
        for (j, s) in acc.iter_mut().enumerate() {
            for l in 0..4 {
                s[l] = ca[4 * j + l].mul_add(cb[4 * j + l], s[l]);
            }
        }
    }
    for l in 0..4 {
        acc[0][l] += acc[2][l];
        acc[1][l] += acc[3][l];
    }
    for l in 0..4 {
        acc[0][l] += acc[1][l];
    }
    let mut sum = (acc[0][0] + acc[0][1]) + (acc[0][2] + acc[0][3]);
    for i in np..a.len().min(b.len()) {
        sum = a[i].mul_add(b[i], sum);
    }
    sum
}

/// ggml_vec_dot_f16_f32 on NEON (`a` already rounded to half): chunks of 64
/// by ggml_vec_dot_f32, their sums added in double.
#[inline]
pub fn dot_f16_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for (ca, cb) in a.chunks(64).zip(b.chunks(64)) {
        sum += dot_vec16(ca, cb) as f64;
    }
    sum as f32
}

/// ggml's tinyBLAS dot on NEON: lane l sums the products at l mod 4 (fused),
/// then (l0 + l1) + (l2 + l3). tinyBLAS takes lengths that are multiples of 4;
/// for others ggml falls back to ggml_vec_dot_f32, and so does this.
#[inline]
pub fn dot_lanes4(a: &[f32], b: &[f32]) -> f32 {
    if a.len() % 4 != 0 {
        return dot_vec16(a, b);
    }
    let mut lane = [0.0f32; 4];
    for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for l in 0..4 {
            lane[l] = ca[l].mul_add(cb[l], lane[l]);
        }
    }
    (lane[0] + lane[1]) + (lane[2] + lane[3])
}

/// ggml's sigmoid: 1 / (1 + e^-x).
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One subsampling convolution's input columns (im2col) for output frames
/// [t0, t0 + count): rows (frame, frequency) of (channel, time tap, frequency
/// tap) values, zero outside the input. `x` is frames x freq x channels.
pub fn conv_columns(
    x: &[f32],
    frames: usize,
    freq: usize,
    channels: usize,
    t0: usize,
    count: usize,
    out: &mut [f32],
) -> usize {
    let fo = conv_out(freq);
    let k = channels * 9;
    for t in 0..count {
        let to = t0 + t;
        for f in 0..fo {
            let row = &mut out[(t * fo + f) * k..(t * fo + f + 1) * k];
            for kt in 0..3 {
                let ti = (2 * to + kt) as isize - 1;
                for kf in 0..3 {
                    let fi = (2 * f + kf) as isize - 1;
                    let inside = ti >= 0 && (ti as usize) < frames && fi >= 0 && (fi as usize) < freq;
                    for c in 0..channels {
                        row[c * 9 + kt * 3 + kf] = if inside {
                            x[((ti as usize) * freq + fi as usize) * channels + c]
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
    }
    count * fo
}

/// LayerNorm over each row's `dim` values (weight, no bias), then ReLU, as
/// ggml_norm (the mean and variance summed in double) and ggml_relu.
pub fn norm_relu_row(row: &mut [f32], w: &[f32], eps: f32) {
    let dim = row.len();
    let mut sum = 0.0f64;
    for &v in row.iter() {
        sum += v as f64;
    }
    let mean = (sum / dim as f64) as f32;
    let mut var = 0.0f64;
    for v in row.iter_mut() {
        *v -= mean;
        var += (*v * *v) as f64;
    }
    let scale = 1.0 / ((var / dim as f64) as f32 + eps).sqrt();
    for (v, &wi) in row.iter_mut().zip(w) {
        *v = (*v * scale * wi).max(0.0);
    }
}

/// Local attention for query row i over keys max(0, i-11)..=i of one head:
/// scores q.k_j + q.rel[i-j], soft-capped, softmaxed; returns the weighted sum
/// of the values into `out`. q is already scaled, the keys too.
#[allow(clippy::too_many_arguments)]
pub fn local_attention_row(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    rel: &[f32],
    i: usize,
    ld: usize,
    rel_ld: usize,
    out: &mut [f32],
) {
    // As llama.cpp's CPU graph: q.k by tinyBLAS (24 keys a block), q.rel by
    // ggml_vec_dot_f32 (13 positions); the softmax over the block's keys in
    // groups of four (a key's group: its index mod 4, the blocks being 12
    // apart), ggml_expf, the group sums pairwise into a double; p.v by tinyBLAS
    // over the keys (lane: the key's index mod 4). Masked keys add zeros.
    let d = q.len();
    let first = i.saturating_sub(MAX_PAST - 1);
    let mut scores = [0.0f32; MAX_PAST];
    let mut max = f32::NEG_INFINITY;
    for (slot, j) in (first..=i).enumerate() {
        let k = &keys[j * ld..j * ld + d];
        let r = &rel[(i - j) * rel_ld..(i - j) * rel_ld + d];
        let ac = dot_lanes4(k, q);
        let bd = dot_vec16(r, q);
        // ggml_scale multiplies by the reciprocal.
        let s = ((ac + bd) * (1.0 / SOFTCAP)).tanh() * SOFTCAP;
        scores[slot] = s;
        max = max.max(s);
    }
    let count = i - first + 1;
    let mut group = [0.0f32; 4];
    let mut sum = 0.0f64;
    for (slot, j) in (first..=i).enumerate() {
        let e = ggml_expf(scores[slot] - max);
        scores[slot] = e;
        group[j % 4] = e;
        if j % 4 == 3 || slot + 1 == count {
            sum += ((group[0] + group[1]) + (group[2] + group[3])) as f64;
            group = [0.0; 4];
        }
    }
    let inv = (1.0 / sum) as f32;
    for x in 0..d {
        let mut lane = [0.0f32; 4];
        for (slot, j) in (first..=i).enumerate() {
            lane[j % 4] = (scores[slot] * inv).mul_add(values[j * ld + x], lane[j % 4]);
        }
        out[x] = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    }
}

/// The conformer's working buffers for n rows.
struct Scratch {
    normed: Vec<f32>,
    /// q | k | v per row (3 x width).
    qkv: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    /// The MLP's hidden rows, or the convolution module's 2 x width.
    wide: Vec<f32>,
}

impl Encoder {
    /// Encodes one segment's features into rows of the model's width.
    pub fn encode_audio(&self, model: &AudioModel, features: &Features) -> Result<Embeddings> {
        let c = &model.config;
        let dim = c.feature_dim as usize;
        if features.frames == 0 || features.data.len() != features.frames * dim {
            return fail("audio: the features are not whole frames");
        }
        let hidden = match c.kind {
            AudioKind::Gemma4A => self.conformer(model, features),
            AudioKind::Gemma4UA => {
                let mut x = features.data.to_vec();
                self.rms_rows(&mut x, features.frames, dim, &Floats::EMPTY, c.eps);
                (x, features.frames)
            }
        };
        let (x, n) = hidden;
        let out_dim = c.output_dim as usize;
        let mut data = vec![0.0f32; n * out_dim];
        self.linear(&model.projection, &x, n, &mut data);
        Ok(Embeddings {
            data,
            width: n,
            height: 1,
            dim: out_dim,
            bidirectional: false,
        })
    }

    /// The subsampling convolutions: frames x bins -> rows x (channels x freq).
    pub fn audio_subsample(&self, model: &AudioModel, features: &Features) -> (Vec<f32>, usize) {
        let c = &model.config;
        let eps = c.eps;
        let mut x = features.data.to_vec();
        let (mut frames, mut freq, mut channels) = (features.frames, c.feature_dim as usize, 1usize);
        for i in 0..2 {
            let out_ch = c.conv_channels[i] as usize;
            let (fo, to) = (conv_out(freq), conv_out(frames));
            let k = channels * 9;
            let kernel = model.conv[i].as_slice();
            let mut y = vec![0.0f32; to * fo * out_ch];
            // The columns a block of output frames at a time (the second's are channels x 9 wide).
            let block = (1 << 20) / (fo * k).max(1);
            let block = block.clamp(1, to);
            let mut cols = vec![0.0f32; block * fo * k];
            let mut t0 = 0;
            while t0 < to {
                let count = block.min(to - t0);
                let xs = Shared::of(&mut cols);
                let src = &x;
                // SAFETY: task t fills its own frame's rows of the columns.
                self.pool.run(count, &|t| unsafe {
                    let row = std::slice::from_raw_parts_mut(xs.at(t * fo * k), fo * k);
                    conv_columns(src, frames, freq, channels, t0 + t, 1, row);
                    // ggml_conv_2d's columns are half precision.
                    for v in row.iter_mut() {
                        *v = half::half_to_float(half::float_to_half(*v));
                    }
                });
                let ys = Shared::of(&mut y[t0 * fo * out_ch..]);
                let cols = &cols;
                // SAFETY: task r its own output row.
                self.pool.run(count * fo, &|r| unsafe {
                    let x = &cols[r * k..(r + 1) * k];
                    for o in 0..out_ch {
                        *ys.at(r * out_ch + o) = dot_f16_f32(x, &kernel[o * k..(o + 1) * k]);
                    }
                });
                t0 += count;
            }
            let w = model.conv_norm[i].as_slice();
            let ys = Shared::of(&mut y);
            // SAFETY: task r its own row.
            self.pool.run(to * fo, &|r| unsafe {
                norm_relu_row(std::slice::from_raw_parts_mut(ys.at(r * out_ch), out_ch), w, eps);
            });
            x = y;
            frames = to;
            freq = fo;
            channels = out_ch;
        }
        (x, frames)
    }

    fn conformer(&self, model: &AudioModel, features: &Features) -> (Vec<f32>, usize) {
        let c = &model.config;
        let (sub, n) = self.audio_subsample(model, features);
        let embd = c.embedding_dim as usize;
        let mut x = vec![0.0f32; n * embd];
        self.exact_f32_linear(&model.input_projection, &sub, n, &mut x);
        drop(sub);
        let ff = c.feed_forward_dim as usize;
        let mut s = Scratch {
            normed: vec![0.0; n * embd],
            qkv: vec![0.0; n * 3 * embd],
            attended: vec![0.0; n * embd],
            projected: vec![0.0; n * embd],
            wide: vec![0.0; n * ff.max(2 * embd)],
        };
        let sinusoid = position_sinusoid(embd);
        for layer in &model.layers {
            self.conformer_block(model, layer, &mut x, n, &sinusoid, &mut s);
        }
        drop(s);
        let hidden = c.hidden_dim as usize;
        let mut out = vec![0.0f32; n * hidden];
        self.linear(&model.output_projection, &x, n, &mut out);
        // The embedder's RMS norm (gemma4ua's frames were normalised once already).
        self.rms_rows(&mut out, n, hidden, &model.soft_emb_norm, c.eps);
        (out, n)
    }

    /// A half-step MLP: x += 0.5 * post(down(silu(up(norm(x))))).
    #[allow(clippy::too_many_arguments)]
    fn half_mlp(
        &self,
        x: &mut [f32],
        n: usize,
        embd: usize,
        norm: &Floats,
        up: &Linear,
        down: &Linear,
        post: &Floats,
        eps: f32,
        s: &mut Scratch,
    ) {
        s.normed[..n * embd].copy_from_slice(&x[..n * embd]);
        self.rms_rows(&mut s.normed, n, embd, norm, eps);
        let ff = up.rows;
        self.linear(up, &s.normed, n, &mut s.wide);
        self.map(&mut s.wide[..n * ff], silu);
        self.linear(down, &s.wide, n, &mut s.projected);
        self.rms_rows(&mut s.projected, n, embd, post, eps);
        self.map(&mut s.projected[..n * embd], |v| v * 0.5);
        self.add_into(&mut x[..n * embd], &s.projected[..n * embd]);
    }

    /// A float projection with ggml's CPU arithmetic (tinyBLAS from 4 rows,
    /// ggml_vec_dot_f32 below); other weight types go through `linear`.
    fn exact_f32_linear(&self, l: &Linear, x: &[f32], n: usize, out: &mut [f32]) {
        let crate::vision::Weight::F32(w) = l.weight else {
            return self.linear(l, x, n, out);
        };
        if l.clamp.is_some() || !l.bias.is_empty() || l.cols % 4 != 0 {
            return self.linear(l, x, n, out);
        }
        let (w, cols, rows) = (w.as_slice(), l.cols, l.rows);
        let dot: fn(&[f32], &[f32]) -> f32 = if n >= 4 { dot_lanes4 } else { dot_vec16 };
        let os = Shared::of(out);
        // SAFETY: task t its own output row.
        self.pool.run(n, &|t| unsafe {
            let xr = &x[t * cols..(t + 1) * cols];
            for r in 0..rows {
                *os.at(t * rows + r) = dot(&w[r * cols..(r + 1) * cols], xr);
            }
        });
    }

    fn map(&self, x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
        let n = x.len();
        let xs = Shared::of(x);
        let chunk = 4096;
        // SAFETY: task i its own chunk.
        self.pool.run(n.div_ceil(chunk), &|i| unsafe {
            let begin = i * chunk;
            for v in std::slice::from_raw_parts_mut(xs.at(begin), chunk.min(n - begin)) {
                *v = f(*v);
            }
        });
    }

    fn conformer_block(
        &self,
        model: &AudioModel,
        layer: &AudioLayer,
        x: &mut [f32],
        n: usize,
        sinusoid: &[f32],
        s: &mut Scratch,
    ) {
        let c = &model.config;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let d = c.head_dim();
        let eps = c.eps;
        self.half_mlp(
            x,
            n,
            embd,
            &layer.ffn_norm,
            &layer.ffn_up,
            &layer.ffn_down,
            &layer.ffn_post_norm,
            eps,
            s,
        );

        // Attention.
        s.normed[..n * embd].copy_from_slice(&x[..n * embd]);
        self.rms_rows(&mut s.normed, n, embd, &layer.attn_pre_norm, eps);
        for (i, l) in [&layer.q, &layer.k, &layer.v].into_iter().enumerate() {
            self.linear_to(l, &s.normed, n, &mut s.qkv[i * embd..], 3 * embd);
        }
        let mut rel = vec![0.0f32; (MAX_PAST + 1) * embd];
        self.linear(&layer.k_rel, sinusoid, MAX_PAST + 1, &mut rel);
        {
            let (qs, ks) = (query_scale(d), key_scale());
            let pds = layer.per_dim_scale.as_slice();
            let qkv = Shared::of(&mut s.qkv);
            // SAFETY: task t its own row.
            self.pool.run(n, &|t| unsafe {
                let row = std::slice::from_raw_parts_mut(qkv.at(t * 3 * embd), 2 * embd);
                for h in 0..heads {
                    for (v, &p) in row[h * d..(h + 1) * d].iter_mut().zip(pds) {
                        *v = (*v * qs) * p;
                    }
                }
                for v in row[embd..2 * embd].iter_mut() {
                    *v *= ks;
                }
            });
        }
        {
            let qkv = &s.qkv;
            let rel = &rel;
            let out = Shared::of(&mut s.attended);
            // SAFETY: task (i, h) writes head h of row i.
            self.pool.run(n * heads, &|task| unsafe {
                let (i, h) = (task / heads, task % heads);
                let q = &qkv[i * 3 * embd + h * d..i * 3 * embd + (h + 1) * d];
                let o = std::slice::from_raw_parts_mut(out.at(i * embd + h * d), d);
                local_attention_row(
                    q,
                    &qkv[embd + h * d..],
                    &qkv[2 * embd + h * d..],
                    &rel[h * d..],
                    i,
                    3 * embd,
                    embd,
                    o,
                );
            });
        }
        self.linear(&layer.out, &s.attended, n, &mut s.projected);
        self.rms_rows(&mut s.projected, n, embd, &layer.attn_post_norm, eps);
        self.add_into(&mut x[..n * embd], &s.projected[..n * embd]);

        // The convolution module.
        s.normed[..n * embd].copy_from_slice(&x[..n * embd]);
        self.rms_rows(&mut s.normed, n, embd, &layer.conv_pre_norm, eps);
        self.linear(&layer.conv_pw1, &s.normed, n, &mut s.wide);
        {
            // GLU into `normed`: a * sigmoid(b), a the first half of the row.
            let wide = &s.wide;
            let out = Shared::of(&mut s.normed);
            // SAFETY: task t its own row.
            self.pool.run(n, &|t| unsafe {
                let row = &wide[t * 2 * embd..(t + 1) * 2 * embd];
                let o = std::slice::from_raw_parts_mut(out.at(t * embd), embd);
                for j in 0..embd {
                    o[j] = row[j] * sigmoid(row[embd + j]);
                }
            });
        }
        {
            // The causal depthwise convolution into `attended`.
            let kernel = c.conv_kernel as usize;
            let w = layer.conv_dw.as_slice();
            let src = &s.normed;
            let out = Shared::of(&mut s.attended);
            // SAFETY: task t its own row.
            self.pool.run(n, &|t| unsafe {
                let o = std::slice::from_raw_parts_mut(out.at(t * embd), embd);
                for (j, v) in o.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for k in 0..kernel {
                        // tap k reads frame t - (kernel - 1) + k
                        // ggml_ssm_conv: the taps in order, fused (the zero state adds nothing)
                        if let Some(at) = (t + k).checked_sub(kernel - 1) {
                            acc = src[at * embd + j].mul_add(w[j * kernel + k], acc);
                        }
                    }
                    *v = acc;
                }
            });
        }
        self.rms_rows(&mut s.attended, n, embd, &layer.conv_post_norm, eps);
        self.map(&mut s.attended[..n * embd], silu);
        self.linear(&layer.conv_pw2, &s.attended, n, &mut s.projected);
        self.add_into(&mut x[..n * embd], &s.projected[..n * embd]);

        self.half_mlp(
            x,
            n,
            embd,
            &layer.ffn_norm_1,
            &layer.ffn_up_1,
            &layer.ffn_down_1,
            &layer.ffn_post_norm_1,
            eps,
            s,
        );
        self.rms_rows(x, n, embd, &layer.ln2, eps);
    }
}

/// A tiny random audio model (gemma4a: 16 mel bins, convolutions of 4 and 3
/// channels, width 12 with 2 heads of 6, MLP 20, 2 blocks, depthwise kernel 5,
/// hidden 10, output 6, clamps that act; gemma4ua: frames of 20, output 6), for
/// the reference test here and the GPU encoder's against the CPU one in
/// brisk-metal's tests. With `half` the projections are F16.
pub fn test_model(kind: AudioKind, half: bool, seed: u64) -> AudioModel {
    use crate::model::Bytes;
    use crate::vision::{Clamp, Weight};
    struct Gen {
        state: u64,
        half: bool,
        owned: Vec<Box<[f32]>>,
        halves: Vec<Box<[u16]>>,
    }
    impl Gen {
        fn next(&mut self) -> f32 {
            self.state ^= self.state << 13;
            self.state ^= self.state >> 7;
            self.state ^= self.state << 17;
            ((self.state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        }
        fn floats(&mut self, n: usize, scale: f32, offset: f32) -> Floats {
            let v: Box<[f32]> = (0..n).map(|_| self.next() * scale + offset).collect();
            // SAFETY: the box is kept in the model.
            let view = unsafe { Floats::new(v.as_ptr(), v.len()) };
            self.owned.push(v);
            view
        }
        fn linear(&mut self, rows: usize, cols: usize, bias: bool, clamp: Option<Clamp>) -> Linear {
            let w = self.floats(rows * cols, 2.0 / (cols as f32).sqrt(), 0.0);
            let weight = if self.half {
                let h: Box<[u16]> = w.as_slice().iter().map(|&v| half::float_to_half(v)).collect();
                // SAFETY: the box is kept in the model (keep_alive).
                let view = unsafe { Bytes::new(h.as_ptr().cast(), h.len() * 2) };
                self.halves.push(h);
                Weight::F16(view)
            } else {
                Weight::F32(w)
            };
            Linear {
                weight,
                bias: if bias {
                    self.floats(rows, 0.2, 0.0)
                } else {
                    Floats::EMPTY
                },
                rows,
                cols,
                clamp,
            }
        }
    }
    let mut g = Gen {
        state: seed | 1,
        half,
        owned: Vec::new(),
        halves: Vec::new(),
    };
    let a = kind == AudioKind::Gemma4A;
    let (embd, ff, heads) = (12usize, 20usize, 2usize);
    let config = AudioConfig {
        kind,
        feature_dim: if a { 16 } else { 20 },
        embedding_dim: if a { embd as u32 } else { 20 },
        head_count: if a { heads as u32 } else { 0 },
        feed_forward_dim: if a { ff as u32 } else { 0 },
        layer_count: if a { 2 } else { 0 },
        conv_channels: if a { [4, 3] } else { [0, 0] },
        conv_kernel: if a { 5 } else { 0 },
        hidden_dim: if a { 10 } else { 20 },
        output_dim: 6,
        eps: 1e-6,
    };
    let clamp = |i: f32, o: f32| {
        Some(Clamp {
            in_min: -i,
            in_max: i * 0.9,
            out_min: -o,
            out_max: o * 1.1,
        })
    };
    let mut m = AudioModel {
        conv: [Floats::EMPTY; 2],
        conv_norm: [Floats::EMPTY; 2],
        input_projection: Linear::NONE,
        layers: Vec::new(),
        output_projection: Linear::NONE,
        soft_emb_norm: Floats::EMPTY,
        projection: Linear::NONE,
        owned: Vec::new(),
        keep_alive: None,
        config: config.clone(),
    };
    if a {
        m.conv = [g.floats(4 * 9, 0.6, 0.0), g.floats(3 * 4 * 9, 0.4, 0.0)];
        m.conv_norm = [g.floats(4, 0.5, 1.0), g.floats(3, 0.5, 1.0)];
        m.input_projection = g.linear(embd, 12, false, None);
        for _ in 0..2 {
            let d = embd / heads;
            m.layers.push(AudioLayer {
                ffn_norm: g.floats(embd, 0.4, 1.0),
                ffn_up: g.linear(ff, embd, false, clamp(2.0, 1.5)),
                ffn_down: g.linear(embd, ff, false, clamp(1.0, 2.0)),
                ffn_post_norm: g.floats(embd, 0.4, 1.0),
                attn_pre_norm: g.floats(embd, 0.4, 1.0),
                q: g.linear(embd, embd, false, clamp(2.0, 2.0)),
                k: g.linear(embd, embd, false, None),
                v: g.linear(embd, embd, false, None),
                per_dim_scale: g.floats(d, 0.5, 1.0),
                k_rel: g.linear(embd, embd, false, None),
                out: g.linear(embd, embd, false, None),
                attn_post_norm: g.floats(embd, 0.4, 1.0),
                conv_pre_norm: g.floats(embd, 0.4, 1.0),
                conv_pw1: g.linear(2 * embd, embd, false, None),
                conv_dw: g.floats(embd * 5, 0.8, 0.0),
                conv_post_norm: g.floats(embd, 0.4, 1.0),
                conv_pw2: g.linear(embd, embd, false, clamp(1.5, 1.0)),
                ffn_norm_1: g.floats(embd, 0.4, 1.0),
                ffn_up_1: g.linear(ff, embd, false, None),
                ffn_down_1: g.linear(embd, ff, false, None),
                ffn_post_norm_1: g.floats(embd, 0.4, 1.0),
                ln2: g.floats(embd, 0.4, 1.0),
            });
        }
        m.output_projection = g.linear(10, embd, true, None);
        m.soft_emb_norm = g.floats(10, 0.4, 1.0);
        m.projection = g.linear(6, 10, false, None);
    } else {
        m.projection = g.linear(6, 20, false, None);
    }
    m.owned = std::mem::take(&mut g.owned);
    m.keep_alive = Some(std::sync::Arc::new(std::mem::take(&mut g.halves)));
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::Weight;

    fn weight(l: &Linear, r: usize, k: usize) -> f64 {
        match l.weight {
            Weight::F32(w) => w.as_slice()[r * l.cols + k] as f64,
            Weight::F16(w) => {
                // SAFETY: rows x cols halves.
                let h = unsafe { w.as_ptr().cast::<u16>().add(r * l.cols + k).read_unaligned() };
                half::half_to_float(h) as f64
            }
            Weight::Quant(_) => unreachable!(),
        }
    }

    fn apply(l: &Linear, x: &[f64]) -> Vec<f64> {
        let x: Vec<f64> = match l.clamp {
            Some(c) => x.iter().map(|v| v.max(c.in_min as f64).min(c.in_max as f64)).collect(),
            None => x.to_vec(),
        };
        (0..l.rows)
            .map(|r| {
                let mut s: f64 = (0..l.cols).map(|k| weight(l, r, k) * x[k]).sum();
                if let Some(c) = l.clamp {
                    s = s.max(c.out_min as f64).min(c.out_max as f64);
                }
                s + if l.bias.is_empty() {
                    0.0
                } else {
                    l.bias.as_slice()[r] as f64
                }
            })
            .collect()
    }

    fn rms(x: &[f64], w: &Floats, eps: f64) -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let s = 1.0 / (ms + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, v)| v * s * if w.is_empty() { 1.0 } else { w.as_slice()[i] as f64 })
            .collect()
    }

    fn silu64(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    /// The encoder in double, written from llama.cpp's graph (gemma4a.cpp), with
    /// the convolution columns rounded to half as ggml_conv_2d's im2col holds them.
    fn reference(m: &AudioModel, f: &[f32], frames: usize) -> Vec<Vec<f64>> {
        let c = &m.config;
        let eps = c.eps as f64;
        if c.kind == AudioKind::Gemma4UA {
            let dim = c.feature_dim as usize;
            return (0..frames)
                .map(|t| {
                    let x: Vec<f64> = f[t * dim..(t + 1) * dim].iter().map(|&v| v as f64).collect();
                    apply(&m.projection, &rms(&x, &Floats::EMPTY, eps))
                })
                .collect();
        }
        // x[t][f][ch]
        let (mut t_n, mut f_n, mut ch) = (frames, c.feature_dim as usize, 1usize);
        let mut x: Vec<f64> = f.iter().map(|&v| v as f64).collect();
        for i in 0..2 {
            let out = c.conv_channels[i] as usize;
            let (to, fo) = (conv_out(t_n), conv_out(f_n));
            let w = m.conv[i].as_slice();
            let mut y = vec![0.0f64; to * fo * out];
            for t in 0..to {
                for fr in 0..fo {
                    let mut row = vec![0.0f64; out];
                    for (o, r) in row.iter_mut().enumerate() {
                        for ci in 0..ch {
                            for kt in 0..3 {
                                for kf in 0..3 {
                                    let (ti, fi) = ((2 * t + kt) as isize - 1, (2 * fr + kf) as isize - 1);
                                    if ti < 0 || fi < 0 || ti as usize >= t_n || fi as usize >= f_n {
                                        continue;
                                    }
                                    let v = x[((ti as usize) * f_n + fi as usize) * ch + ci] as f32;
                                    let v = half::half_to_float(half::float_to_half(v)) as f64;
                                    *r += v * w[o * ch * 9 + ci * 9 + kt * 3 + kf] as f64;
                                }
                            }
                        }
                    }
                    let mean = row.iter().sum::<f64>() / out as f64;
                    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / out as f64;
                    for (o, r) in row.iter().enumerate() {
                        let v = (r - mean) / (var + eps).sqrt() * m.conv_norm[i].as_slice()[o] as f64;
                        y[(t * fo + fr) * out + o] = v.max(0.0);
                    }
                }
            }
            x = y;
            t_n = to;
            f_n = fo;
            ch = out;
        }
        let n = t_n;
        let embd = c.embedding_dim as usize;
        let (heads, d) = (c.head_count as usize, c.head_dim());
        let mut h: Vec<Vec<f64>> = (0..n)
            .map(|t| apply(&m.input_projection, &x[t * f_n * ch..(t + 1) * f_n * ch]))
            .collect();
        let sinusoid = position_sinusoid(embd);
        for l in &m.layers {
            let mlp = |h: &mut Vec<Vec<f64>>, norm: &Floats, up: &Linear, down: &Linear, post: &Floats| {
                for row in h.iter_mut() {
                    let u: Vec<f64> = apply(up, &rms(row, norm, eps)).into_iter().map(silu64).collect();
                    let o = rms(&apply(down, &u), post, eps);
                    for (a, b) in row.iter_mut().zip(o) {
                        *a += 0.5 * b;
                    }
                }
            };
            mlp(&mut h, &l.ffn_norm, &l.ffn_up, &l.ffn_down, &l.ffn_post_norm);
            let normed: Vec<Vec<f64>> = h.iter().map(|r| rms(r, &l.attn_pre_norm, eps)).collect();
            let (qs, ks) = (query_scale(d) as f64, key_scale() as f64);
            let pds = l.per_dim_scale.as_slice();
            let q: Vec<Vec<f64>> = normed
                .iter()
                .map(|r| {
                    apply(&l.q, r)
                        .iter()
                        .enumerate()
                        .map(|(i, v)| v * qs * pds[i % d] as f64)
                        .collect()
                })
                .collect();
            let k: Vec<Vec<f64>> = normed
                .iter()
                .map(|r| apply(&l.k, r).iter().map(|v| v * ks).collect())
                .collect();
            let v: Vec<Vec<f64>> = normed.iter().map(|r| apply(&l.v, r)).collect();
            let rel: Vec<Vec<f64>> = (0..=MAX_PAST)
                .map(|dd| {
                    let s: Vec<f64> = sinusoid[dd * embd..(dd + 1) * embd].iter().map(|&x| x as f64).collect();
                    apply(&l.k_rel, &s)
                })
                .collect();
            let mut att = vec![vec![0.0f64; embd]; n];
            for i in 0..n {
                for hh in 0..heads {
                    let r = hh * d..(hh + 1) * d;
                    let js: Vec<usize> = (i.saturating_sub(MAX_PAST - 1)..=i).collect();
                    let s: Vec<f64> = js
                        .iter()
                        .map(|&j| {
                            let dot: f64 = r.clone().map(|x| q[i][x] * (k[j][x] + rel[i - j][x])).sum();
                            (dot / SOFTCAP as f64).tanh() * SOFTCAP as f64
                        })
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                    let tot: f64 = e.iter().sum();
                    for (p, &j) in e.iter().zip(&js) {
                        for x in r.clone() {
                            att[i][x] += p / tot * v[j][x];
                        }
                    }
                }
            }
            for i in 0..n {
                let o = rms(&apply(&l.out, &att[i]), &l.attn_post_norm, eps);
                for (a, b) in h[i].iter_mut().zip(o) {
                    *a += b;
                }
            }
            let glu: Vec<Vec<f64>> = h
                .iter()
                .map(|r| {
                    let w = apply(&l.conv_pw1, &rms(r, &l.conv_pre_norm, eps));
                    (0..embd).map(|j| w[j] / (1.0 + (-w[embd + j]).exp())).collect()
                })
                .collect();
            let kk = c.conv_kernel as usize;
            let dw = l.conv_dw.as_slice();
            for t in 0..n {
                let y: Vec<f64> = (0..embd)
                    .map(|j| {
                        (0..kk)
                            .filter_map(|tap| {
                                (t + tap)
                                    .checked_sub(kk - 1)
                                    .map(|at| glu[at][j] * dw[j * kk + tap] as f64)
                            })
                            .sum()
                    })
                    .collect();
                let y: Vec<f64> = rms(&y, &l.conv_post_norm, eps).into_iter().map(silu64).collect();
                let o = apply(&l.conv_pw2, &y);
                for (a, b) in h[t].iter_mut().zip(o) {
                    *a += b;
                }
            }
            mlp(&mut h, &l.ffn_norm_1, &l.ffn_up_1, &l.ffn_down_1, &l.ffn_post_norm_1);
            for row in h.iter_mut() {
                *row = rms(row, &l.ln2, eps);
            }
        }
        h.iter()
            .map(|r| {
                apply(
                    &m.projection,
                    &rms(&apply(&m.output_projection, r), &m.soft_emb_norm, eps),
                )
            })
            .collect()
    }

    fn features(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 5.0
            })
            .collect()
    }

    #[test]
    fn cpu_encoders_match_a_double_reference() {
        for kind in [AudioKind::Gemma4A, AudioKind::Gemma4UA] {
            for half in [false, true] {
                let m = test_model(kind, half, 7);
                let dim = m.config.feature_dim as usize;
                // 37 frames: 19, then 10 rows, a partial attention block; 1 frame: one row
                for frames in [37, 1] {
                    let f = features(frames * dim, 3);
                    let want = reference(&m, &f, frames);
                    for threads in [1, 3] {
                        let got = Encoder::new(threads)
                            .encode_audio(&m, &Features { data: &f, frames })
                            .unwrap();
                        assert_eq!((got.width, got.height, got.dim), (want.len(), 1, 6));
                        assert_eq!(got.width, m.config.rows_for(frames));
                        for (i, (g, w)) in got.data.iter().zip(want.iter().flatten()).enumerate() {
                            assert!(
                                (*g as f64 - w).abs() < 2e-3 * (1.0 + w.abs()),
                                "{kind:?} half {half} frames {frames} at {i}: {g} vs {w}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ggml_expf_is_close_to_exp() {
        for i in -1600..1700 {
            let x = i as f32 * 0.05;
            let (a, b) = (ggml_expf(x) as f64, (x as f64).exp());
            assert!((a - b).abs() <= 3e-7 * b, "{x}: {a} vs {b}");
        }
        assert_eq!(ggml_expf(-1e9), 0.0);
        assert!(ggml_expf(100.0).is_infinite());
    }

    #[test]
    fn dots_follow_ggml_orders() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 * 0.11).cos()).collect();
        let exact: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
        assert!((dot_vec16(&a, &b) as f64 - exact).abs() < 1e-5);
        assert!((dot_lanes4(&a[..36], &b[..36]) as f64 - (exact - a[36] as f64 * b[36] as f64)).abs() < 1e-5);
        // not a multiple of 4: ggml_vec_dot_f32's order
        assert_eq!(dot_lanes4(&a, &b), dot_vec16(&a, &b));
        assert!((dot_f16_f32(&a, &b) as f64 - exact).abs() < 1e-5);
        // the reduction order: four lanes of four accumulators
        let ones = vec![1.0f32; 16];
        assert_eq!(dot_vec16(&ones, &ones), 16.0);
    }
}
