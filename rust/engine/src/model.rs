//! A loaded model: its configuration and weights, as the forward passes and
//! the Metal backend read them. `brisk::model` fills it from a model's files
//! (checking every tensor against the configuration); this crate only reads it.
//!
//! Weights are used in place from the memory-mapped files where their layout
//! allows: matrices and float vectors here are raw views (pointer and length)
//! into the mapping, or into buffers the model owns (16-bit floats widened,
//! matrices repacked for the CPU kernels). The model keeps both alive: the
//! owned buffers in its fields, the mapping through `keep_alive`.

use std::any::Any;
use std::sync::Arc;

use brisk_kernels::quant;
use brisk_kernels::{
    BlockNVFP4, BlockQ4_0, BlockQ4_0x4, BlockQ4_1, BlockQ4_K, BlockQ4_Kx4, BlockQ5_0, BlockQ5_0x4, BlockQ5_K,
    BlockQ6_K, BlockQ6_Kx4, BlockQ8_0, BlockTQ2_0, BlockTQ2_0x4, BlockTQ2_0x16, WeightFormat,
};

use crate::config::ModelConfig;

/// A view of `len` floats in memory the model keeps alive.
#[derive(Clone, Copy, Debug)]
pub struct Floats {
    ptr: *const f32,
    len: usize,
}

impl Floats {
    pub const EMPTY: Floats = Floats {
        ptr: std::ptr::null(),
        len: 0,
    };

    /// # Safety
    /// `ptr` must be valid for reads of `len` floats, aligned, for as long as
    /// the model this view is stored in lives (the model's own buffers or its
    /// mapped files).
    pub unsafe fn new(ptr: *const f32, len: usize) -> Floats {
        Floats { ptr, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const f32 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[f32] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: the constructor's contract; the view lives in the model.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Floats [offset, offset + len) of this view.
    pub fn sub(&self, offset: usize, len: usize) -> Floats {
        assert!(
            offset <= self.len && len <= self.len - offset,
            "Floats::sub out of range"
        );
        Floats {
            ptr: self.ptr.wrapping_add(offset),
            len,
        }
    }
}

// SAFETY: a view of immutable memory (weights are never written after load).
unsafe impl Send for Floats {}
// SAFETY: as above.
unsafe impl Sync for Floats {}

/// A view of `len` bytes in memory the model keeps alive.
#[derive(Clone, Copy, Debug)]
pub struct Bytes {
    ptr: *const u8,
    len: usize,
}

impl Bytes {
    pub const EMPTY: Bytes = Bytes {
        ptr: std::ptr::null(),
        len: 0,
    };

    /// # Safety
    /// As `Floats::new`, for bytes.
    pub unsafe fn new(ptr: *const u8, len: usize) -> Bytes {
        Bytes { ptr, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `new`'s contract: len readable bytes that outlive self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

// SAFETY: as Floats.
unsafe impl Send for Bytes {}
// SAFETY: as Floats.
unsafe impl Sync for Bytes {}

/// A weight matrix stored row by row: `rows` outputs, each over `cols`
/// inputs. Quantised formats are `bytes`; F32 is `f32`, or `bf16` (bfloat16
/// values used in place from the file, widened as they are read).
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    pub format: WeightFormat,
    pub f32: Floats,
    pub bf16: Bytes,
    pub bytes: Bytes,
    pub rows: usize,
    pub cols: usize,
    /// Multiplies every product (ggml's per-tensor or per-expert weight scale:
    /// Inkling's NVFP4 experts); 1 elsewhere.
    pub scale: f32,
}

impl Default for Matrix {
    fn default() -> Matrix {
        Matrix {
            format: WeightFormat::F32,
            f32: Floats::EMPTY,
            bf16: Bytes::EMPTY,
            bytes: Bytes::EMPTY,
            rows: 0,
            cols: 0,
            scale: 1.0,
        }
    }
}

impl Matrix {
    pub fn row_bytes(&self) -> usize {
        self.cols / self.format.block_elements() * self.format.block_bytes()
    }

    /// Start of row r's data; for the grouped layouts r must be a multiple of
    /// the group (rows are interleaved).
    pub fn row(&self, r: usize) -> *const u8 {
        self.bytes.ptr.wrapping_add(r * self.row_bytes())
    }

    /// Row r of an F32 matrix (a bfloat16 one's widened).
    pub fn f32_row(&self, r: usize) -> std::borrow::Cow<'_, [f32]> {
        if !self.bf16.is_empty() {
            assert!(r < self.rows && self.bf16.len() >= self.rows * self.cols * 2);
            let mut row = vec![0.0f32; self.cols];
            // SAFETY: row r's cols bfloat16 values are within bf16 (checked above).
            unsafe {
                brisk_kernels::half::widen_bf16(self.bf16.as_ptr().add(r * self.cols * 2), row.as_mut_ptr(), self.cols)
            };
            return std::borrow::Cow::Owned(row);
        }
        std::borrow::Cow::Borrowed(&self.f32.as_slice()[r * self.cols..(r + 1) * self.cols])
    }
}

/// A Qwen4 hyper-connection mixer (see `ModelConfig`).
#[derive(Clone, Copy, Debug, Default)]
pub struct HcMixer {
    /// Per stream, hc_count x embedding_dim.
    pub norm: Floats,
    /// down: hc_rank x residual, inject: hc_count x residual, up: residual x hc_rank.
    pub down: Matrix,
    pub inject: Matrix,
    pub up: Matrix,
}

impl Default for Floats {
    fn default() -> Floats {
        Floats::EMPTY
    }
}

/// Inkling 2's own weights of a layer (see the engine's `inkling2` module).
/// The layer's query, key, value, attention output, norms, router and down
/// experts are `Layer`'s.
#[derive(Clone, Debug, Default)]
pub struct InklingLayer {
    /// The full-attention layers' separate Q, K and V input norms (the sliding
    /// ones have `Layer::attention_norm`).
    pub q_input_norm: Floats,
    pub k_input_norm: Floats,
    pub v_input_norm: Floats,
    /// Full-attention layers: the input-dependent taps of the K and V convolutions
    /// (conv_taps per key/value head).
    pub k_conv_proj: Matrix,
    pub v_conv_proj: Matrix,
    /// The attention output's sigmoid gate (query_dim x embd).
    pub gate: Matrix,
    /// Per head: the query's channel scales before the clip (head_dim each), the
    /// relative-position features' projection and clip scales (rel_length each),
    /// and the bias table (rel_length per distance).
    pub q_clip: Floats,
    pub rel: Matrix,
    pub rel_clip: Floats,
    pub rel_bias: Floats,
    /// The attention sinks' projection (one logit per head).
    pub sink: Matrix,
    /// The short convolutions' taps per channel, oldest first: on K, V, the
    /// attention output and the MoE output.
    pub k_conv: Floats,
    pub v_conv: Floats,
    pub attn_post_conv: Floats,
    pub ffn_post_conv: Floats,
    /// The attention residuals' learned queries: one (sliding layers) or three
    /// (full ones: Q, K, V) before the attention, empty on layer 0; one before the MoE.
    pub attn_res_query: Floats,
    pub ffn_res_query: Floats,
    /// The router's selection bias (may be empty).
    pub expert_bias: Floats,
    /// Per expert, the gate rows then the up rows (2 x expert_ff).
    pub gate_up_exps: Vec<Matrix>,
    /// Loop core layers: the message queries (q, k, v, ffn) and, per input,
    /// the controller's down (gate_rank x 2 embd), gain and forget (embd x gate_rank).
    pub msg_query: Floats,
    pub ctrl_down: [Matrix; 4],
    pub ctrl_gain: [Matrix; 4],
    pub ctrl_forget: [Matrix; 4],
}

/// One layer's weights; which are present depends on the architecture and the
/// layer's kind (empty views and zero-row matrices otherwise).
#[derive(Clone, Debug)]
pub struct Layer {
    pub attention_norm: Floats,
    /// LFM2 short-convolution layers: in_proj gives [b | c | x] (3 x embd), the
    /// conv kernel is `conv_taps` weights per channel (oldest first), out_proj follows.
    pub conv_in: Matrix,
    pub conv_out: Matrix,
    pub conv_weight: Floats,
    /// Qwen3.5 Gated DeltaNet layers (see `ModelConfig::layer_is_recurrent`).
    pub ssm_qkv: Matrix,
    pub ssm_gate: Matrix,
    pub ssm_alpha: Matrix,
    pub ssm_beta: Matrix,
    pub ssm_out: Matrix,
    pub ssm_a: Floats,
    pub ssm_dt_bias: Floats,
    pub ssm_conv_weight: Floats,
    pub ssm_norm: Floats,
    pub query: Matrix,
    pub key: Matrix,
    pub value: Matrix,
    /// Per-head norms of Q and K (Qwen3, Gemma, ...).
    pub query_norm: Floats,
    pub key_norm: Floats,
    /// Qwen2: biases added to the projections.
    pub query_bias: Floats,
    pub key_bias: Floats,
    pub value_bias: Floats,
    /// BitNet: norm of the attention result before the output projection.
    pub attention_sub_norm: Floats,
    /// Gemma: norm of the projected attention before the residual add.
    pub attention_post_norm: Floats,
    /// Gemma: the same after the down projection.
    pub feed_forward_post_norm: Floats,
    pub attention_output: Matrix,
    /// Muse Glimmer: the attention output gate's projection (sigmoid, before the output projection).
    pub attention_gate: Matrix,
    /// DFlash-2: each side's dynamic convolution, its base taps ([side][tap][embd]) and the
    /// projection of the normed input to its per-token coefficients ([side][tap][group]).
    pub conv_attn_base: Floats,
    pub conv_attn_proj: Matrix,
    pub conv_ffn_base: Floats,
    pub conv_ffn_proj: Matrix,
    pub feed_forward_norm: Floats,
    pub gate: Matrix,
    pub up: Matrix,
    /// BitNet: norm of gate*up before the down projection.
    pub feed_forward_sub_norm: Floats,
    pub down: Matrix,
    /// Gemma 4: per-layer embedding gate (ple_dim x embd), projection (embd x
    /// ple_dim) and the norm of its result; the layer output's scalar.
    pub ple_gate: Matrix,
    pub ple_proj: Matrix,
    pub ple_post_norm: Floats,
    pub out_scale: f32,
    /// Qwen4: the mixers before the token mixer and the MoE.
    pub hc_attn: HcMixer,
    pub hc_ffn: HcMixer,
    /// The QSA indexer's projections and norms.
    pub index_q: Matrix,
    pub index_k: Matrix,
    pub index_q_norm: Floats,
    pub index_k_norm: Floats,
    /// expert_count x embedding_dim.
    pub router: Matrix,
    /// Per expert; `gate`, `up` and `down` are the shared expert.
    pub gate_exps: Vec<Matrix>,
    pub up_exps: Vec<Matrix>,
    pub down_exps: Vec<Matrix>,
    /// The shared expert's gate vector (embedding_dim).
    pub shared_gate: Floats,
    /// Gemma 4's MoE (`ModelConfig::gemma_moe`): per expert, gate's rows then up's
    /// (2 expert_ff x embedding_dim); the router input's per-channel scale; the
    /// routed branch's pre-norm and the two branches' post-norms (the dense MLP is
    /// gate/up/down, its pre-norm feed_forward_norm).
    pub gate_up_exps: Vec<Matrix>,
    pub router_scale: Floats,
    pub moe_pre_norm: Floats,
    pub mlp_post_norm: Floats,
    pub moe_post_norm: Floats,
    /// The n-gram embedding's projections and norms (the n-gram layer only).
    pub ngram_key: Matrix,
    pub ngram_value: Matrix,
    pub ngram_norm_key: Floats,
    pub ngram_norm_query: Floats,
    pub ngram_norm_conv: Floats,
    pub ngram_conv: Floats,
    /// Inkling 2's own.
    pub inkling: InklingLayer,
}

impl Default for Layer {
    fn default() -> Layer {
        Layer {
            attention_norm: Floats::EMPTY,
            conv_in: Matrix::default(),
            conv_out: Matrix::default(),
            conv_weight: Floats::EMPTY,
            ssm_qkv: Matrix::default(),
            ssm_gate: Matrix::default(),
            ssm_alpha: Matrix::default(),
            ssm_beta: Matrix::default(),
            ssm_out: Matrix::default(),
            ssm_a: Floats::EMPTY,
            ssm_dt_bias: Floats::EMPTY,
            ssm_conv_weight: Floats::EMPTY,
            ssm_norm: Floats::EMPTY,
            query: Matrix::default(),
            key: Matrix::default(),
            value: Matrix::default(),
            query_norm: Floats::EMPTY,
            key_norm: Floats::EMPTY,
            query_bias: Floats::EMPTY,
            key_bias: Floats::EMPTY,
            value_bias: Floats::EMPTY,
            attention_sub_norm: Floats::EMPTY,
            attention_post_norm: Floats::EMPTY,
            feed_forward_post_norm: Floats::EMPTY,
            attention_output: Matrix::default(),
            attention_gate: Matrix::default(),
            conv_attn_base: Floats::EMPTY,
            conv_attn_proj: Matrix::default(),
            conv_ffn_base: Floats::EMPTY,
            conv_ffn_proj: Matrix::default(),
            feed_forward_norm: Floats::EMPTY,
            gate: Matrix::default(),
            up: Matrix::default(),
            feed_forward_sub_norm: Floats::EMPTY,
            down: Matrix::default(),
            ple_gate: Matrix::default(),
            ple_proj: Matrix::default(),
            ple_post_norm: Floats::EMPTY,
            out_scale: 1.0,
            hc_attn: HcMixer::default(),
            hc_ffn: HcMixer::default(),
            index_q: Matrix::default(),
            index_k: Matrix::default(),
            index_q_norm: Floats::EMPTY,
            index_k_norm: Floats::EMPTY,
            router: Matrix::default(),
            gate_exps: Vec::new(),
            up_exps: Vec::new(),
            down_exps: Vec::new(),
            shared_gate: Floats::EMPTY,
            gate_up_exps: Vec::new(),
            router_scale: Floats::EMPTY,
            moe_pre_norm: Floats::EMPTY,
            mlp_post_norm: Floats::EMPTY,
            moe_post_norm: Floats::EMPTY,
            ngram_key: Matrix::default(),
            ngram_value: Matrix::default(),
            ngram_norm_key: Floats::EMPTY,
            ngram_norm_query: Floats::EMPTY,
            ngram_norm_conv: Floats::EMPTY,
            ngram_conv: Floats::EMPTY,
            inkling: InklingLayer::default(),
        }
    }
}

/// A buffer of bytes aligned for any block type (a repacked matrix).
#[derive(Default)]
pub struct AlignedBytes {
    words: Vec<u64>,
    len: usize,
}

impl AlignedBytes {
    /// `len` zero bytes.
    pub fn zeroed(len: usize) -> AlignedBytes {
        AlignedBytes {
            words: crate::filled(len.div_ceil(8), 0),
            len,
        }
    }

    /// Resizes to `len` bytes (the contents of a grown buffer are unspecified, as
    /// the callers overwrite them).
    pub fn resize(&mut self, len: usize) {
        self.words.resize(len.div_ceil(8), 0);
        self.len = len;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.words.as_ptr().cast()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.words.as_mut_ptr().cast()
    }
}

/// A model's weights.
pub struct Model {
    pub config: ModelConfig,
    pub token_embedding: Matrix,
    pub output_projection: Matrix,
    /// Gemma 4's per-layer embeddings: the table (vocab x ple_dim * layers), the
    /// projection of the input embedding (ple_dim * layers x embd) and its norm (ple_dim).
    pub ple_token_embedding: Matrix,
    pub ple_model_proj: Matrix,
    pub ple_proj_norm: Floats,
    pub output_norm: Floats,
    /// Inkling 2: the norm of the token embeddings, and the output's attention-residual query.
    pub embedding_norm: Floats,
    pub output_res_query: Floats,
    /// Qwen4: the final hyper-connection mixer (the head's own for a prediction head).
    pub output_hc: HcMixer,
    /// A multi-token prediction head (config.mtp): [norm(embedding) ; norm(stream)] -> stream.
    pub mtp_eh_proj: Matrix,
    pub mtp_enorm: Floats,
    pub mtp_hnorm: Floats,
    /// Qwen4's n-gram table: IQ4_NL rows of ngram_dim values, read in place.
    pub ngram_table: Bytes,
    pub ngram_row_bytes: usize,
    pub layers: Vec<Layer>,
    /// DFlash-2: the target features' projection (the concatenated layer inputs to
    /// the drafter's width) and its norm; the selector's gate projection of the
    /// drafter's normed hidden state, and its tables of each token's predecessor
    /// and successor vectors (BF16 rows of `rank`).
    pub dflash_fc: Matrix,
    pub dflash_enc_norm: Floats,
    pub selector_hidden: Matrix,
    pub selector_prev: Bytes,
    pub selector_next: Bytes,
    /// Whether quantised matrices were rearranged for the CPU kernels (the GPU
    /// wants them as in the file).
    pub repacked: bool,
    /// Widened and copied float tensors, and repacked matrices, which the views
    /// above point into. The boxes do not move when the vectors grow.
    pub owned_floats: Vec<Box<[f32]>>,
    pub owned_bytes: Vec<AlignedBytes>,
    /// What keeps the mapped files alive.
    pub keep_alive: Option<Arc<dyn Any + Send + Sync>>,
}

impl Model {
    /// Start of row `row` of the n-gram table.
    pub fn ngram_row(&self, row: usize) -> *const u8 {
        self.ngram_table.ptr.wrapping_add(row * self.ngram_row_bytes)
    }

    pub fn ngram_rows(&self) -> usize {
        self.ngram_table.len
            / if self.ngram_row_bytes == 0 {
                1
            } else {
                self.ngram_row_bytes
            }
    }
}

/// Row `r` of a weight matrix as floats, in any format.
pub fn embedding_row(m: &Matrix, r: usize, out: &mut [f32]) {
    let o = out.as_mut_ptr();
    let group_start = |g: usize| m.bytes.ptr.wrapping_add((r / g) * g * m.row_bytes());
    // SAFETY: the loader checked each matrix's bytes against its shape, and `out`
    // holds a row (cols values); r < rows is the caller's.
    unsafe {
        match m.format {
            WeightFormat::F32 => out[..m.cols].copy_from_slice(&m.f32_row(r)),
            WeightFormat::Q4_0 => quant::dequantize_q4_0(m.row(r).cast::<BlockQ4_0>(), o, m.cols),
            WeightFormat::Q4_0x4 => {
                quant::dequantize_q4_0x4_row(group_start(4).cast::<BlockQ4_0x4>(), r % 4, o, m.cols)
            }
            WeightFormat::Q4_1 => quant::dequantize_q4_1(m.row(r).cast::<BlockQ4_1>(), o, m.cols),
            WeightFormat::Q5_0 => quant::dequantize_q5_0(m.row(r).cast::<BlockQ5_0>(), o, m.cols),
            WeightFormat::Q5_0x4 => {
                quant::dequantize_q5_0x4_row(group_start(4).cast::<BlockQ5_0x4>(), r % 4, o, m.cols)
            }
            WeightFormat::Q8_0 => quant::dequantize_q8_0(m.row(r).cast::<BlockQ8_0>(), o, m.cols),
            WeightFormat::Q4_K => quant::dequantize_q4_k(m.row(r).cast::<BlockQ4_K>(), o, m.cols),
            WeightFormat::Q5_K => quant::dequantize_q5_k(m.row(r).cast::<BlockQ5_K>(), o, m.cols),
            WeightFormat::Q6_K => quant::dequantize_q6_k(m.row(r).cast::<BlockQ6_K>(), o, m.cols),
            WeightFormat::TQ2_0 => quant::dequantize_tq2_0(m.row(r).cast::<BlockTQ2_0>(), o, m.cols),
            WeightFormat::TQ2_0x16 => {
                quant::dequantize_tq2_0x16_row(group_start(16).cast::<BlockTQ2_0x16>(), r % 16, o, m.cols)
            }
            WeightFormat::TQ2_0x4 => {
                quant::dequantize_tq2_0x4_row(group_start(4).cast::<BlockTQ2_0x4>(), r % 4, o, m.cols)
            }
            WeightFormat::Q4_Kx4 => {
                quant::dequantize_q4_kx4_row(group_start(4).cast::<BlockQ4_Kx4>(), r % 4, o, m.cols)
            }
            WeightFormat::Q6_Kx4 => {
                quant::dequantize_q6_kx4_row(group_start(4).cast::<BlockQ6_Kx4>(), r % 4, o, m.cols)
            }
            WeightFormat::NVFP4 => quant::dequantize_nvfp4(m.row(r).cast::<BlockNVFP4>(), o, m.cols),
        }
    }
}

/// out = x / sqrt(mean(x^2) + epsilon) * weight (an empty weight: plain), over
/// `n` values. `x` and `out` may be the same row.
///
/// # Safety
/// `x` readable and `out` writable for `n` floats; `weight` empty or `n` long.
#[inline]
pub unsafe fn rms_norm_raw(x: *const f32, n: usize, weight: &[f32], epsilon: f32, out: *mut f32) {
    // SAFETY: the caller's contract; each out[i] is written after x[i] is read.
    unsafe {
        let mut sum = 0.0f64;
        for i in 0..n {
            let v = *x.add(i);
            sum += (v * v) as f64; // squared in float, as llama.cpp does
        }
        let mean = (sum / n as f64) as f32;
        let scale = 1.0f32 / (mean + epsilon).sqrt();
        if weight.is_empty() {
            // no weight: plain normalisation (Gemma 4's V)
            for i in 0..n {
                *out.add(i) = *x.add(i) * scale;
            }
            return;
        }
        let weight = &weight[..n];
        for i in 0..n {
            *out.add(i) = *x.add(i) * scale * weight[i];
        }
    }
}

/// `rms_norm_raw` from one slice into another of the same length.
pub fn rms_norm(x: &[f32], weight: &[f32], epsilon: f32, out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    // SAFETY: both hold x.len() floats.
    unsafe { rms_norm_raw(x.as_ptr(), x.len(), weight, epsilon, out.as_mut_ptr()) }
}

/// `rms_norm_raw` in place.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], epsilon: f32) {
    let p = x.as_mut_ptr();
    // SAFETY: x.len() floats, read before written index by index.
    unsafe { rms_norm_raw(p, x.len(), weight, epsilon, p) }
}

/// Rotary position embedding. `rope` holds cos, sin for each pair; in the
/// "NeoX" layout element i is paired with element i + dim/2, in the "normal"
/// one element 2i with 2i + 1. Only the first `rope.len()` dimensions rotate
/// (all of them unless the model rotates part of the head, as Phi does).
///
/// # Safety
/// `head` must hold at least `rope.len()` floats.
#[inline]
pub unsafe fn apply_rope_raw(head: *mut f32, rope: &[f32], neox: bool) {
    let half = rope.len() / 2;
    for i in 0..half {
        let c = rope[2 * i];
        let s = rope[2 * i + 1];
        let (ai, bi) = if neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
        // SAFETY: both indices are below rope.len().
        unsafe {
            let a = head.add(ai);
            let b = head.add(bi);
            let (x0, x1) = (*a, *b);
            // Clang fused the first product of each: fma(x0, c, -(x1 s)), fma(x0, s, x1 c).
            *a = crate::fmadd(x0, c, -(x1 * s));
            *b = crate::fmadd(x0, s, x1 * c);
        }
    }
}

pub fn apply_rope(head: &mut [f32], rope: &[f32], neox: bool) {
    assert!(head.len() >= rope.len());
    // SAFETY: checked above.
    unsafe { apply_rope_raw(head.as_mut_ptr(), rope, neox) }
}
