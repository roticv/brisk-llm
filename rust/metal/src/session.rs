//! The forward pass on an Apple GPU. The model's quantised weights are used
//! in place from the memory-mapped files (unified memory), the K/V cache lives
//! on the GPU, and each batch of tokens is one command buffer.

use std::any::Any;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::io::Write;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use brisk_engine::config::{Architecture, KvType, ModelConfig};
use brisk_engine::engine::{AudioInput, Engine, HiddenSink, ImageInput, MAX_SCORED_TOKENS};
use brisk_engine::model::{Floats, HcMixer, Matrix, Model};
use brisk_engine::mrope::Positions;
use brisk_engine::session::ink_window_held;
use brisk_engine::{Result, Token};
use brisk_kernels::half::float_to_half;
use brisk_kernels::{BlockQ4_0, BlockQ8_0, WeightFormat, quant};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLFunctionConstantValues, MTLLibrary, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions, MTLSize,
};

use crate::params::*;
use crate::{
    Device, EXPERT_TILE, INKLING_SOURCE, Library, Pipeline, SHADER_SOURCE, SPLIT_BELOW, describe, fail,
    kquant_format_id, kquant_groups, kquant_token_block, q4g, specialised_pipeline, tile_pipeline,
};

#[path = "inkling.rs"]
mod inkling;

#[path = "dflash.rs"]
mod dflash;

type Buffer = ProtocolObject<dyn MTLBuffer>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
type CommandBuffer = ProtocolObject<dyn MTLCommandBuffer>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;
type ResidencySet = ProtocolObject<dyn MTLResidencySet>;

/// Recurrent snapshots kept per batch (as the CPU Session's SNAPSHOT_STEPS): the
/// states before each of its last tokens, so a rollback steps back over them.
const SNAPSHOT_STEPS: usize = brisk_engine::session::SNAPSHOT_STEPS;
/// Checkpoints of the recurrent states kept (`Engine::checkpoint`), as on the CPU.
const CHECKPOINTS: usize = brisk_engine::session::CHECKPOINTS;
/// A buffer the model may not need.
type MaybeBuffer = Option<Retained<Buffer>>;
/// Positions per split of a small batch's attention (as in the kernel).
const SMALL_CHUNK: usize = 128;
/// Rows that take the gemv and the split attention.
const SMALL_BATCH: usize = 8;
/// Row streams per simdgroup of the ternary gemv (as in the kernel).
const TERNARY_ROWS: usize = 8;
const MAX_BATCH: usize = 512;
/// Threadgroups per batched-attention dispatch, at most.
const ATTENTION_GROUPS: usize = 256;
/// The most positions a batched-attention threadgroup scores: a longer span is
/// split into chunks of this many, their partial sums merged by attention_combine,
/// so the scores buffer is sized by this rather than by the context.
const SCORE_CHUNK: usize = 4096;

/// A tensor on the GPU: a buffer and a byte offset into it.
#[derive(Clone)]
struct Buf {
    buffer: Option<Retained<Buffer>>,
    offset: usize,
    /// For matrices.
    format: WeightFormat,
    /// A Q4_K matrix repacked as Q4G (`q4g::repack`).
    q4g: bool,
}

impl Default for Buf {
    fn default() -> Buf {
        Buf {
            buffer: None,
            offset: 0,
            format: WeightFormat::Q4_0,
            q4g: false,
        }
    }
}

impl Buf {
    fn is_some(&self) -> bool {
        self.buffer.is_some()
    }

    /// The kernels' format id: `kquant_format_id`'s, or 10 for Q4G.
    fn fid(&self) -> u32 {
        if self.q4g { 10 } else { kquant_format_id(self.format) }
    }
}

/// An activation matrix: the float rows, and the half copy the tiled matmul
/// reads (written by whichever kernel produced the activation).
#[derive(Clone, Copy)]
struct Act<'a> {
    f: Option<&'a Buffer>,
    h: Option<&'a Buffer>,
}

fn act<'a>(f: &'a Option<Retained<Buffer>>, h: &'a Option<Retained<Buffer>>) -> Act<'a> {
    Act {
        f: f.as_deref(),
        h: h.as_deref(),
    }
}

fn act_f(f: &Option<Retained<Buffer>>) -> Act<'_> {
    Act {
        f: f.as_deref(),
        h: None,
    }
}

#[derive(Clone, Copy)]
struct Target<'a> {
    w: &'a Buf,
    rows: usize,
    out: Act<'a>,
}

/// Bytes of a `cols`-wide row of a weight format.
fn w_row_bytes(f: WeightFormat, cols: usize) -> usize {
    cols / f.block_elements() * f.block_bytes()
}

/// Whether Q8_0 matrix `b` follows matrix `a` (of `a_m`'s shape) in the same
/// buffer, so one multiply of a's rows and b's covers both.
fn follows(a: &Buf, a_m: &Matrix, b: &Buf) -> bool {
    let same = match (&a.buffer, &b.buffer) {
        (Some(x), Some(y)) => Retained::as_ptr(x) == Retained::as_ptr(y),
        _ => false,
    };
    same && a.format == WeightFormat::Q8_0
        && b.format == WeightFormat::Q8_0
        && b.offset == a.offset + a_m.rows * (a_m.cols / 32) * size_of::<BlockQ8_0>()
}

/// A Qwen4 hyper-connection mixer: per-stream norm weights, the low-rank
/// projection, the per-stream inject rows (none for the output mixer), the up projection.
#[derive(Clone, Default)]
struct Mixer {
    norm: Buf,
    down: Buf,
    inject: Buf,
    up: Buf,
    /// The inject rows follow the down rows in one Q8_0 buffer (the file's fused
    /// tensor): a batch's tiled multiply takes them together.
    fused: bool,
}

#[derive(Clone)]
struct Layer {
    attn_norm: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    q_norm: Buf,
    k_norm: Buf,
    q_bias: Buf,
    k_bias: Buf,
    v_bias: Buf,
    attn_sub_norm: Buf,
    attn_post_norm: Buf,
    /// Muse Glimmer: the attention output gate's projection.
    attn_gate: Buf,
    o: Buf,
    ffn_norm: Buf,
    gate: Buf,
    up: Buf,
    ffn_sub_norm: Buf,
    ffn_post_norm: Buf,
    down: Buf,
    /// Gemma 4.
    ple_gate: Buf,
    ple_proj: Buf,
    ple_post_norm: Buf,
    /// LFM2 short-convolution layers, and the cache: [max_context][embd] of b*x.
    conv_in: Buf,
    conv_out: Buf,
    conv_w: Buf,
    conv_cache: Option<Retained<Buffer>>,
    /// Qwen3.5 Gated DeltaNet layers: projections, the small per-head vectors, the
    /// state (heads x dim x dim, key-major), the conv ring (taps - 1 inputs) and
    /// the snapshots of both from before the latest batch's last tokens.
    ssm_qkv: Buf,
    ssm_gate: Buf,
    ssm_alpha: Buf,
    ssm_beta: Buf,
    /// Qwen4: alpha's rows follow beta's in one Q8_0 buffer (the file's fused
    /// ssm_beta_alpha): a batch's tiled multiply takes them together.
    beta_alpha: bool,
    ssm_out: Buf,
    ssm_a: Buf,
    ssm_dt: Buf,
    ssm_conv_w: Buf,
    ssm_norm: Buf,
    ssm_state: Option<Retained<Buffer>>,
    ssm_ring: Option<Retained<Buffer>>,
    ssm_ring_next: Option<Retained<Buffer>>,
    ssm_state_snap: Option<Retained<Buffer>>,
    ssm_ring_snap: Option<Retained<Buffer>>,
    /// Qwen4: the hyper-connection mixers, the router, the shared expert's gate
    /// vector (gate, up and down hold the shared expert), the experts (stacks
    /// of expert matrices, each `*_stride` bytes) and the n-gram embedding's weights.
    hc_attn: Mixer,
    hc_ffn: Mixer,
    router: Buf,
    shared_w: Buf,
    gate_exps: Buf,
    up_exps: Buf,
    down_exps: Buf,
    gate_stride: u32,
    up_stride: u32,
    down_stride: u32,
    /// Gemma 4's MoE (`ModelConfig::gemma_moe`): the experts' fused gate|up stack
    /// (down_exps, down_stride and router as Qwen4's; the router's rows carry its input
    /// scale and 1 / sqrt(embd)), the experts' weight scales, the routed branch's
    /// pre-norm and the two branches' post-norms.
    gate_up_exps: Buf,
    gate_up_stride: u32,
    expert_scale: Buf,
    moe_pre_norm: Buf,
    mlp_post_norm: Buf,
    moe_post_norm: Buf,
    ngram_key: Buf,
    ngram_value: Buf,
    ngram_norm_key: Buf,
    ngram_norm_query: Buf,
    ngram_norm_conv: Buf,
    ngram_conv: Buf,
    /// Qwen4's sparse attention: the indexer's projections and norms, the raw key of every
    /// position and the pooled key of every complete block.
    index_q: Buf,
    index_k: Buf,
    index_q_norm: Buf,
    index_k_norm: Buf,
    index_raw: Option<Retained<Buffer>>,
    index_pooled: Option<Retained<Buffer>>,
    out_scale: f32,
    /// Byte offset of this layer's (or its shared source's) K/V cache.
    cache_offset: usize,
    /// Rows per kv head of that cache: the context, or a sliding layer's ring
    /// (`ModelConfig::kv_ring_rows`; position p at row p % rows).
    cache_rows: usize,
    own_kv: bool,
}

impl Default for Layer {
    fn default() -> Layer {
        Layer {
            attn_norm: Buf::default(),
            q: Buf::default(),
            k: Buf::default(),
            v: Buf::default(),
            q_norm: Buf::default(),
            k_norm: Buf::default(),
            q_bias: Buf::default(),
            k_bias: Buf::default(),
            v_bias: Buf::default(),
            attn_sub_norm: Buf::default(),
            attn_post_norm: Buf::default(),
            attn_gate: Buf::default(),
            o: Buf::default(),
            ffn_norm: Buf::default(),
            gate: Buf::default(),
            up: Buf::default(),
            ffn_sub_norm: Buf::default(),
            ffn_post_norm: Buf::default(),
            down: Buf::default(),
            ple_gate: Buf::default(),
            ple_proj: Buf::default(),
            ple_post_norm: Buf::default(),
            conv_in: Buf::default(),
            conv_out: Buf::default(),
            conv_w: Buf::default(),
            conv_cache: None,
            ssm_qkv: Buf::default(),
            ssm_gate: Buf::default(),
            ssm_alpha: Buf::default(),
            ssm_beta: Buf::default(),
            beta_alpha: false,
            ssm_out: Buf::default(),
            ssm_a: Buf::default(),
            ssm_dt: Buf::default(),
            ssm_conv_w: Buf::default(),
            ssm_norm: Buf::default(),
            ssm_state: None,
            ssm_ring: None,
            ssm_ring_next: None,
            ssm_state_snap: None,
            ssm_ring_snap: None,
            hc_attn: Mixer::default(),
            hc_ffn: Mixer::default(),
            router: Buf::default(),
            shared_w: Buf::default(),
            gate_exps: Buf::default(),
            up_exps: Buf::default(),
            down_exps: Buf::default(),
            gate_up_exps: Buf::default(),
            gate_up_stride: 0,
            expert_scale: Buf::default(),
            moe_pre_norm: Buf::default(),
            mlp_post_norm: Buf::default(),
            moe_post_norm: Buf::default(),
            gate_stride: 0,
            up_stride: 0,
            down_stride: 0,
            ngram_key: Buf::default(),
            ngram_value: Buf::default(),
            ngram_norm_key: Buf::default(),
            ngram_norm_query: Buf::default(),
            ngram_norm_conv: Buf::default(),
            ngram_conv: Buf::default(),
            index_q: Buf::default(),
            index_k: Buf::default(),
            index_q_norm: Buf::default(),
            index_k_norm: Buf::default(),
            index_raw: None,
            index_pooled: None,
            out_scale: 1.0,
            cache_offset: 0,
            cache_rows: 0,
            own_kv: true,
        }
    }
}

/// The compiled kernels.
struct Kernels {
    embed: Retained<Pipeline>,
    embed_q4k: Retained<Pipeline>,
    embed_q5k: Retained<Pipeline>,
    embed_q6k: Retained<Pipeline>,
    embed_q41: Retained<Pipeline>,
    embed_q50: Retained<Pipeline>,
    embed_q80: Retained<Pipeline>,
    rms_norm: Retained<Pipeline>,
    matmul_kq: Retained<Pipeline>,
    /// matmul_k for one token and Q4_K matrices only.
    matmul_kq_q4k1: Retained<Pipeline>,
    /// matmul_k for one token and Q4G matrices only.
    matmul_kq_q4g1: Retained<Pipeline>,
    matmul_q8: Retained<Pipeline>,
    matmul_short: Retained<Pipeline>,
    ple_combine: Retained<Pipeline>,
    to_half: Retained<Pipeline>,
    softcap: Retained<Pipeline>,
    /// DFlash: a target's feature rows, and the drafter's dynamic convolution.
    copy_rows: Retained<Pipeline>,
    dflash_conv: Retained<Pipeline>,
    /// A batch of at most 8 tokens as one 8-token tile (`Session::dense_small_tiles`).
    matmul_mm8: Retained<Pipeline>,
    matmul_mm8_q4k: Retained<Pipeline>,
    matmul_mm8_q4g: Retained<Pipeline>,
    matmul_mm8_q4_0: Retained<Pipeline>,
    shortconv: Retained<Pipeline>,
    gdn_conv: Retained<Pipeline>,
    gdn_ring: Retained<Pipeline>,
    gdn_step: Retained<Pipeline>,
    gdn_prep: Retained<Pipeline>,
    gdn_scan: Retained<Pipeline>,
    gdn_norm: Retained<Pipeline>,
    split_qgate: Retained<Pipeline>,
    sigmoid_mul: Retained<Pipeline>,
    /// By head size class (a model with two head sizes, Gemma 4, gets two of each).
    attention_by_kind: [Retained<Pipeline>; 2],
    attention_small_by_kind: [Retained<Pipeline>; 2],
    /// attention_round for heads of 64 and of 128.
    attention_round: [Retained<Pipeline>; 2],
    /// --kv q8: widens a layer's q8_0 rows into halves for the batched kernel.
    kv_widen: Option<Retained<Pipeline>>,
    matmul: Retained<Pipeline>,
    matmul_tq2: Retained<Pipeline>,
    matmul_mm: Retained<Pipeline>,
    matmul_mm_tq2: Retained<Pipeline>,
    matmul_mm_q4k: Retained<Pipeline>,
    matmul_mm_q4g: Retained<Pipeline>,
    matmul_mm_q5k: Retained<Pipeline>,
    matmul_mm_q6k: Retained<Pipeline>,
    matmul_mm_q41: Retained<Pipeline>,
    matmul_mm_q50: Retained<Pipeline>,
    matmul_mm_q80: Retained<Pipeline>,
    rope: Retained<Pipeline>,
    attention_combine: Retained<Pipeline>,
    /// Qwen4's.
    k4: Option<Qwen4Kernels>,
    /// Inkling 2's.
    ink: Option<inkling::InkKernels>,
}

struct Qwen4Kernels {
    hc_norm: Retained<Pipeline>,
    hc_low: Retained<Pipeline>,
    hc_merge: Retained<Pipeline>,
    hc_combine: Retained<Pipeline>,
    hc_spread: Retained<Pipeline>,
    head_concat: Retained<Pipeline>,
    moe_route: Retained<Pipeline>,
    moe_count: Retained<Pipeline>,
    moe_place: Retained<Pipeline>,
    moe_combine: Retained<Pipeline>,
    gemma_moe_combine: Retained<Pipeline>,
    ngram_gate: Retained<Pipeline>,
    ngram_conv: Retained<Pipeline>,
    qsa_store: Retained<Pipeline>,
    qsa_pool: Retained<Pipeline>,
    qsa_qprep: Retained<Pipeline>,
    qsa_score: Retained<Pipeline>,
    qsa_select: Retained<Pipeline>,
    qsa_list: Retained<Pipeline>,
}

/// A window of a mapped file, wrapped without copying.
struct Window {
    begin: usize,
    length: usize,
    buffer: Retained<Buffer>,
}

/// The scratch buffers, one row per token of the batch.
#[derive(Default)]
struct Scratch {
    /// Qwen4: the residual's streams, the mixers' intermediates, the MoE's
    /// routing and per-assignment rows, the n-gram embedding's rows, and its
    /// conv ring (with the next one and the snapshots).
    hidden: Option<Retained<Buffer>>,
    hc_xn: Option<Retained<Buffer>>,
    hc_xn_h: Option<Retained<Buffer>>,
    hc_low: Option<Retained<Buffer>>,
    hc_low_h: Option<Retained<Buffer>>,
    hc_gate: Option<Retained<Buffer>>,
    hc_inject: Option<Retained<Buffer>>,
    router_out: Option<Retained<Buffer>>,
    moe_choice: Option<Retained<Buffer>>,
    moe_weight: Option<Retained<Buffer>>,
    moe_shared: Option<Retained<Buffer>>,
    moe_slot: Option<Retained<Buffer>>,
    moe_token: Option<Retained<Buffer>>,
    moe_aweight: Option<Retained<Buffer>>,
    moe_expert: Option<Retained<Buffer>>,
    moe_tiles: Option<Retained<Buffer>>,
    moe_tile_count: Option<Retained<Buffer>>,
    /// A small dense batch on the grouped tile (Muse Glimmer): entry n is one tile of
    /// tokens 0..n (n <= EXPERT_TILE), and a tile count of 1.
    dense_tiles: Option<Retained<Buffer>>,
    dense_tile_count: Option<Retained<Buffer>>,
    /// moe_count: assignments per expert.
    moe_counts: Option<Retained<Buffer>>,
    moe_x: Option<Retained<Buffer>>,
    moe_gate: Option<Retained<Buffer>>,
    moe_gate_h: Option<Retained<Buffer>>,
    moe_out: Option<Retained<Buffer>>,
    /// Gemma 4's MoE: the router's input, then the experts' (float and half); ones (embd),
    /// the router input norm's weight.
    moe_xn: Option<Retained<Buffer>>,
    moe_xn_h: Option<Retained<Buffer>>,
    ones: Option<Retained<Buffer>>,
    /// Sparse attention: the indexer's keys and queries for the batch, each token's block
    /// scores and its mask row (a byte per block: kept or not).
    idx_k: Option<Retained<Buffer>>,
    idx_q: Option<Retained<Buffer>>,
    qsa_scores: Option<Retained<Buffer>>,
    qsa_mask: Option<Retained<Buffer>>,
    ng_emb: Option<Retained<Buffer>>,
    ng_emb_h: Option<Retained<Buffer>>,
    ng_key: Option<Retained<Buffer>>,
    ng_value: Option<Retained<Buffer>>,
    ng_gated: Option<Retained<Buffer>>,
    ng_conv_in: Option<Retained<Buffer>>,
    ng_ring: Option<Retained<Buffer>>,
    ng_ring_next: Option<Retained<Buffer>>,
    ng_ring_snap: Option<Retained<Buffer>>,
    /// Gemma 4.
    ple_proj_out: Option<Retained<Buffer>>,
    ple_table_out: Option<Retained<Buffer>>,
    ple_in: Option<Retained<Buffer>>,
    ple_gate_out: Option<Retained<Buffer>>,
    ple_gate_h: Option<Retained<Buffer>>,
    x_h: Option<Retained<Buffer>>,
    /// LFM2: [token][3 * embd] from in_proj.
    conv_buf: Option<Retained<Buffer>>,
    /// Qwen3.5.
    qkv_buf: Option<Retained<Buffer>>,
    qkv_conv: Option<Retained<Buffer>>,
    z_buf: Option<Retained<Buffer>>,
    alpha_buf: Option<Retained<Buffer>>,
    beta_buf: Option<Retained<Buffer>>,
    qgate: Option<Retained<Buffer>>,
    agate: Option<Retained<Buffer>>,
    /// A prediction head: the residual rows given with the batch, and its input rows.
    head_h: Option<Retained<Buffer>>,
    head_x: Option<Retained<Buffer>>,
    head_x_h: Option<Retained<Buffer>>,
    /// Half copies of the activations the tiled matmul reads, written by their producers.
    normed_h: Option<Retained<Buffer>>,
    attended_h: Option<Retained<Buffer>>,
    gate_h: Option<Retained<Buffer>>,
    tokens: Option<Retained<Buffer>>,
    x: Option<Retained<Buffer>>,
    normed: Option<Retained<Buffer>>,
    q: Option<Retained<Buffer>>,
    k_stage: Option<Retained<Buffer>>,
    v_stage: Option<Retained<Buffer>>,
    attended: Option<Retained<Buffer>>,
    gate: Option<Retained<Buffer>>,
    proj: Option<Retained<Buffer>>,
    scores: Option<Retained<Buffer>>,
    partial: Option<Retained<Buffer>>,
    logits: Option<Retained<Buffer>>,
    k_cache: Option<Retained<Buffer>>,
    v_cache: Option<Retained<Buffer>>,
    /// --kv q8: one layer's cache widened to halves (kv_widen), for the batched kernel.
    k_wide: Option<Retained<Buffer>>,
    v_wide: Option<Retained<Buffer>>,
    /// Qwen3.5/4: every slot's rotary position (t, y, x, e) once an image is in the sequence.
    rope_pos: Option<Retained<Buffer>>,
}

/// A buffer's contents as a pointer to `T`.
fn contents<T>(b: &Option<Retained<Buffer>>) -> *mut T {
    b.as_deref()
        .expect("an allocated buffer")
        .contents()
        .as_ptr()
        .cast::<T>()
}

fn length(b: &Option<Retained<Buffer>>) -> usize {
    b.as_deref().map_or(0, |b| b.length())
}

/// The bytes of a mapped file: [ptr, ptr + len).
#[derive(Clone, Copy)]
struct Span {
    ptr: usize,
    len: usize,
}

/// One batch's command buffer and encoder, and what the encoding helpers need.
struct Pass<'a> {
    queue: &'a Queue,
    cb: Retained<CommandBuffer>,
    enc: Retained<Encoder>,
    /// Bound to every slot before each dispatch under validation (see `pipeline`).
    placeholder: Option<&'a Buffer>,
    /// With BRISK_GPU_PROFILE: the GPU seconds per kernel class.
    profile: Option<&'a mut BTreeMap<&'static str, f64>>,
}

impl<'a> Pass<'a> {
    fn new(
        queue: &'a Queue,
        placeholder: Option<&'a Buffer>,
        profile: Option<&'a mut BTreeMap<&'static str, f64>>,
    ) -> Pass<'a> {
        let (cb, enc) = Self::begin(queue);
        Pass {
            queue,
            cb,
            enc,
            placeholder,
            profile,
        }
    }

    fn begin(queue: &Queue) -> (Retained<CommandBuffer>, Retained<Encoder>) {
        let cb = queue.commandBuffer().expect("metal: no command buffer");
        let enc = cb.computeCommandEncoder().expect("metal: no compute encoder");
        (cb, enc)
    }

    /// Sets the pipeline. Under Metal's API validation (MTL_DEBUG_LAYER=1) every
    /// buffer a kernel declares must be bound, with access matching the
    /// declaration. Kernels declare optional buffers (a fused residual, a half
    /// copy, a second weight) that a dispatch binds only when its parameters
    /// enable them and never reads otherwise; and bindings last across an
    /// encoder's dispatches, so an unused slot can still hold an earlier
    /// kernel's constant bytes. So when validating, every slot is first rebound
    /// to a small placeholder, which the dispatch's own bindings then replace.
    #[inline]
    fn pipeline(&self, pipeline: &Pipeline) {
        self.enc.setComputePipelineState(pipeline);
        let Some(placeholder) = self.placeholder else {
            return;
        };
        const SLOTS: usize = 16; // the kernels use buffer indices up to 12
        let buffers = [placeholder as *const Buffer; SLOTS];
        let offsets = [0usize; SLOTS];
        // SAFETY: arrays of SLOTS live buffers and offsets; the placeholder outlives the pass.
        unsafe {
            self.enc.setBuffers_offsets_withRange(
                NonNull::from(&buffers).cast(),
                NonNull::from(&offsets).cast(),
                NSRange::new(0, SLOTS),
            )
        };
    }

    /// Binds `b` at `offset` to slot `index` (none unbinds it; when validating,
    /// binds the placeholder instead, as `pipeline` does).
    #[inline]
    fn set_at(&self, b: Option<&Buffer>, offset: usize, index: usize) {
        let (b, offset) = match (b, self.placeholder) {
            (None, Some(placeholder)) => (Some(placeholder), 0),
            _ => (b, offset),
        };
        // SAFETY: the session's buffers outlive the command buffer (each batch waits for
        // it), and every offset is within its buffer, as the kernels read it.
        unsafe { self.enc.setBuffer_offset_atIndex(b, offset, index) };
    }

    /// A missing buffer is not bound: it fills a slot the kernel does not read in
    /// this dispatch (an optional input), and binding nothing would only displace
    /// the placeholder `pipeline` puts there under validation.
    #[inline]
    fn set(&self, b: &Buf, index: usize) {
        if let Some(buffer) = &b.buffer {
            self.set_at(Some(buffer), b.offset, index);
        }
    }

    #[inline]
    fn set_b(&self, b: Option<&Buffer>, index: usize) {
        if b.is_some() {
            self.set_at(b, 0, index);
        }
    }

    #[inline]
    fn bytes<T: Copy>(&self, v: &T, index: usize) {
        // SAFETY: `v` is readable for its size; Metal copies the bytes.
        unsafe {
            self.enc
                .setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), size_of::<T>(), index)
        };
    }

    #[inline]
    fn groups(&self, count: usize, size: usize) {
        if count == 0 {
            return; // nothing to do (an empty grid is invalid)
        }
        self.groups_2d(count, 1, size);
    }

    #[inline]
    fn groups_2d(&self, x: usize, y: usize, size: usize) {
        self.groups_3d(x, y, 1, size);
    }

    #[inline]
    fn groups_3d(&self, x: usize, y: usize, z: usize, size: usize) {
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: x,
                height: y,
                depth: z,
            },
            MTLSize {
                width: size,
                height: 1,
                depth: 1,
            },
        );
    }

    /// dispatchThreads over a grid of x by y, `size` threads per threadgroup.
    #[inline]
    fn threads_2d(&self, x: usize, y: usize, size: usize) {
        self.enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: x,
                height: y,
                depth: 1,
            },
            MTLSize {
                width: size,
                height: 1,
                depth: 1,
            },
        );
    }

    #[inline]
    fn threads(&self, count: usize) {
        self.threads_2d(count, 1, 256);
    }

    #[inline]
    fn dispatch(&self, threads: usize) {
        if threads == 0 {
            return; // nothing to do (Qwen4's n-gram ring with a one-tap conv keeps no rows)
        }
        self.threads(threads);
    }

    /// In profile mode, ends the current command buffer, waits, and charges its time to `name`.
    fn checkpoint(&mut self, name: &'static str) {
        let Some(profile) = self.profile.as_deref_mut() else {
            return;
        };
        self.enc.endEncoding();
        self.cb.commit();
        self.cb.waitUntilCompleted();
        *profile.entry(name).or_insert(0.0) += self.cb.GPUEndTime() - self.cb.GPUStartTime();
        let (cb, enc) = Self::begin(self.queue);
        self.cb = cb;
        self.enc = enc;
    }
}

/// What tells a session's variants of a kernel apart.
#[derive(PartialEq, Eq, Clone, Copy)]
enum Gemv {
    Q4_0,
    Ternary,
    KQuant,
}

fn gemv_kind(f: WeightFormat) -> Gemv {
    match f {
        WeightFormat::TQ2_0 => Gemv::Ternary,
        WeightFormat::Q4_K
        | WeightFormat::Q5_K
        | WeightFormat::Q6_K
        | WeightFormat::Q4_1
        | WeightFormat::Q5_0
        | WeightFormat::Q8_0
        | WeightFormat::NVFP4
        | WeightFormat::F32 => Gemv::KQuant,
        _ => Gemv::Q4_0,
    }
}

/// matmul_short's case: a K-quant or Q8_0 matrix with 8 or 16 sub-blocks per row.
fn short_rows(f: WeightFormat, cols: usize) -> bool {
    kquant_format_id(f) != 0 && (cols == 256 || cols == 512)
}

/// Whether the environment variable is set (to anything).
fn env_set(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

/// `std::atoi` of an environment value.
fn env_atoi(value: &std::ffi::OsStr) -> i32 {
    use std::os::unix::ffi::OsStrExt;
    let mut bytes = value.as_bytes().to_vec();
    bytes.push(0);
    // SAFETY: a NUL-terminated string (an environment value has no interior NUL).
    unsafe { libc::atoi(bytes.as_ptr().cast()) }
}

/// snprintf's text for a format and its arguments (the diagnostics print as the C++ did).
macro_rules! cformat {
    ($fmt:literal $(, $arg:expr)* $(,)?) => {{
        let mut buf = [0u8; 512];
        // SAFETY: a NUL-terminated format whose conversions match the arguments' C types;
        // snprintf writes at most buf.len() bytes.
        let n = unsafe {
            libc::snprintf(buf.as_mut_ptr().cast(), buf.len(), concat!($fmt, "\0").as_ptr().cast() $(, $arg)*)
        };
        String::from_utf8_lossy(&buf[..(n.max(0) as usize).min(buf.len() - 1)]).into_owned()
    }};
}

/// Writes a diagnostic line to stderr (unbuffered, as the C++ fprintf was).
fn diagnostic(line: &str) {
    let _ = std::io::stderr().write_all(line.as_bytes());
}

/// A raw pointer the n-gram lookup's threads share: each task writes its own rows.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
// SAFETY: the tasks' writes are disjoint, and the scope joins every thread before the rows are read.
unsafe impl<T> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// The pointer (a method, so a closure captures the whole wrapper, not its field).
    fn get(self) -> *mut T {
        self.0
    }
}

/// The forward pass on an Apple GPU (`Engine`).
///
/// Fails (as `metal: ...`) for a model or weight format it does not support.
pub struct Session {
    model: Arc<Model>,
    files: Vec<Span>,
    /// What keeps the mapped files alive.
    _keep_alive: Arc<dyn Any + Send + Sync>,
    max_context: usize,
    position: usize,
    /// The K/V cache's element type (--kv).
    kv: KvType,

    device: Retained<Device>,
    queue: Retained<Queue>,
    library: Retained<Library>,
    k: Kernels,
    /// The tile kernel for a stack of expert matrices, by K-quant format id.
    grouped_tiles: [Option<Retained<Pipeline>>; 11],
    s: Scratch,
    /// Blocks per mask row: the most a token can see.
    mask_stride: usize,
    /// Recurrent models: the position of snapshot slot 0 and the slots held.
    snap_first: usize,
    snap_count: usize,
    /// Recurrent models: the states after the first `.0` tokens, each buffer's
    /// bytes in `recurrent_buffers` order; oldest first, none past the position.
    checkpoints: Vec<(usize, Vec<Vec<u8>>)>,
    /// The sliding layers' ring rows (0: their caches keep the context) and the
    /// positions written since the session last started over: the rings hold
    /// the latest `ring` of them, which bounds how far back a rollback can go.
    ring: usize,
    ring_top: usize,
    /// Positions between a batched-attention threadgroup's score rows: SCORE_CHUNK,
    /// or the context rounded to 8 when shorter (the scores buffer is sized by it).
    score_stride: usize,
    /// Every matrix has rows and columns in multiples of 64, as the tiled kernel needs.
    tiles_fit: bool,
    /// A dense model's batches of 2 to 8 tokens (a drafted round's verification) take the
    /// tiles, the 8-token one where the format has it (`allocate_scratch` decides).
    small_tiles: bool,

    /// The mapped files, wrapped without copying in windows of at most the
    /// device's largest buffer (a shard can be larger), each tensor in one.
    windows: Vec<Window>,
    /// The model's Q4_K matrices are repacked as Q4G where they qualify (`q4g`), and
    /// the files are wrapped a tensor at a time: a window over the whole file would
    /// keep the original matrices resident beside their copies.
    q4g: bool,
    /// Qwen4's n-gram table: read on the CPU a few rows per token (it is larger
    /// than the rest of the model, so the GPU must not pin it), never wrapped.
    cpu_table: Span,
    /// The n-gram embedding hashes the tokens before each one.
    token_history: Vec<i32>,
    /// Tensors that had to be copied (widened norms, quantised float matrices).
    owned: Vec<Retained<Buffer>>,

    layers: Vec<Layer>,
    /// Qwen4's output norm.
    output_hc: Mixer,
    /// A prediction head (ModelConfig::mtp): its input projection and norms, the
    /// residual rows given with the batch, and whether logits are wanted.
    eh_proj: Buf,
    enorm: Buf,
    hnorm: Buf,
    head_rows: *const f32,
    head_logits: bool,
    /// A prediction head's scored rows (0: all; set_head_vocab).
    head_vocab: usize,
    /// Gemma 4's per-layer embeddings (the projection quantised to Q8_0).
    ple_table: Buf,
    ple_model_proj: Buf,
    ple_proj_norm: Buf,
    _ple_proj_q8: Vec<BlockQ8_0>,
    token_embd: Buf,
    output: Buf,
    output_norm: Buf,
    /// Muse Glimmer: ones, the weight of the embeddings' RMS norm.
    embedding_ones: Buf,
    rope_factors: Buf,

    logits_out: Vec<f32>,

    /// With BRISK_GPU_PROFILE set, each kernel class is committed and timed
    /// separately (slower overall; for finding what to tune).
    profiling: bool,
    /// BRISK_GPU_TIME: GPU vs wall time per batch.
    timing: bool,
    /// BRISK_GPU_DEBUG: the activations' magnitudes after each batch.
    debug: bool,
    profile: BTreeMap<&'static str, f64>,
    /// Allocated when validating (MTL_DEBUG_LAYER): see `Pass::pipeline`.
    placeholder: Option<Retained<Buffer>>,
    /// Keeps the weights and the session's buffers resident (macOS 15 and later).
    residency: Option<Retained<ResidencySet>>,
    hidden_sink: Option<HiddenSink>,
    /// Inkling 2: its weights, caches and scratch.
    ink: Option<Box<inkling::Ink>>,
    /// The rotary positions from the first image on (`brisk_engine::mrope`).
    mrope: Positions,
    /// An image batch's rows (eval_image), in place of the tokens' embeddings; null otherwise.
    image_rows: *const f32,
    /// During a bidirectional image's batch (Gemma 4's gemma4uv): the sliding
    /// layers' tokens see the whole batch.
    bidirectional: bool,
    /// A DFlash drafter's target: the layers whose inputs the hidden sink gets
    /// (`Engine::set_feature_layers`), and the batch's rows of them.
    feature_layers: Vec<usize>,
    features: MaybeBuffer,
    /// A DFlash drafter's session: its extra weights and buffers.
    dflash: Option<Box<dflash::DflashGpu>>,
}

// SAFETY: the session is used from one thread at a time (its owner's); Metal
// objects do not depend on the thread that created them.
unsafe impl Send for Session {}

impl Session {
    /// A session over `model`, whose matrices and vectors point into `files`
    /// (the mappings the model was parsed from: every shard of a split model, in
    /// order) or into the model's own buffers. A context of 0 is the model's.
    /// The K/V cache holds `kv` (q8_0 for the models `ModelConfig::kv_q8_supported` takes).
    ///
    /// # Safety
    /// `files` must stay mapped, unchanged, while `keep_alive` lives.
    pub unsafe fn new(
        model: Arc<Model>,
        files: &[&[u8]],
        keep_alive: Arc<dyn Any + Send + Sync>,
        max_context: usize,
        kv: KvType,
    ) -> Result<Session> {
        let c = &model.config;
        if kv == KvType::Q8 && !c.kv_q8_supported() {
            return Err(fail(
                "--kv q8 is supported for Qwen4 (qwen4exp) and Inkling 2 (inkling2_loop) only",
            ));
        }
        let context = c.context_length as usize;
        let mut max_context = if max_context == 0 {
            context
        } else {
            max_context.min(context)
        };
        max_context = max_context.div_ceil(8) * 8; // the attention kernel reads keys in blocks of 8 positions

        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Err(fail("no Metal device"));
        };
        let queue = device.newCommandQueue().ok_or_else(|| fail("no command queue"))?;
        let validating = std::env::var_os("MTL_DEBUG_LAYER").is_some_and(|v| !v.is_empty() && v != "0");
        let placeholder = if validating {
            device.newBufferWithLength_options(4096, MTLResourceOptions::StorageModePrivate)
        } else {
            None
        };
        let cpu_table = if c.has_ngram() {
            Span {
                ptr: model.ngram_row(0) as usize,
                len: model.ngram_rows() * (c.ngram_dim as usize / 32 * 18),
            }
        } else {
            Span { ptr: 0, len: 0 }
        };
        let (library, k) = compile(&device, c, kv)?;
        let mut session = Session {
            files: files
                .iter()
                .map(|f| Span {
                    ptr: f.as_ptr() as usize,
                    len: f.len(),
                })
                .collect(),
            _keep_alive: keep_alive,
            max_context,
            position: 0,
            kv,
            device,
            queue,
            library,
            k,
            grouped_tiles: Default::default(),
            s: Scratch::default(),
            mask_stride: 0,
            snap_first: 0,
            snap_count: 0,
            checkpoints: Vec::new(),
            ring: 0,
            ring_top: 0,
            score_stride: SCORE_CHUNK,
            tiles_fit: false,
            small_tiles: false,
            windows: Vec::new(),
            q4g: false,
            cpu_table,
            token_history: Vec::new(),
            owned: Vec::new(),
            layers: Vec::new(),
            output_hc: Mixer::default(),
            eh_proj: Buf::default(),
            enorm: Buf::default(),
            hnorm: Buf::default(),
            head_rows: std::ptr::null(),
            head_logits: true,
            head_vocab: 0,
            ple_table: Buf::default(),
            ple_model_proj: Buf::default(),
            ple_proj_norm: Buf::default(),
            _ple_proj_q8: Vec::new(),
            token_embd: Buf::default(),
            output: Buf::default(),
            output_norm: Buf::default(),
            embedding_ones: Buf::default(),
            rope_factors: Buf::default(),
            logits_out: Vec::new(),
            profiling: env_set("BRISK_GPU_PROFILE"),
            timing: env_set("BRISK_GPU_TIME"),
            debug: env_set("BRISK_GPU_DEBUG"),
            profile: BTreeMap::new(),
            placeholder,
            residency: None,
            hidden_sink: None,
            ink: None,
            mrope: Positions::new(),
            image_rows: std::ptr::null(),
            bidirectional: false,
            feature_layers: Vec::new(),
            features: None,
            dflash: None,
            model,
        };
        session.map_weights()?;
        session.allocate_scratch()?;
        if session.model.config.architecture == Architecture::DFlash {
            session.init_dflash()?;
        }
        session.grouped_tiles()?;
        session.keep_resident();
        Ok(session)
    }

    /// Keeps the weights and the session's buffers resident for the queue's
    /// lifetime (macOS 15 and later). Without it the driver pins what each
    /// command buffer uses as it is submitted and may unpin it in between:
    /// with large models under memory pressure, pages are read back in and
    /// pinned again on every command buffer.
    fn keep_resident(&mut self) {
        if !objc2::available!(macos = 15.0) {
            return;
        }
        let d = MTLResidencySetDescriptor::new();
        // SAFETY: a capacity hint.
        unsafe { d.setInitialCapacity(self.windows.len() + self.owned.len()) };
        let Ok(set) = self.device.newResidencySetWithDescriptor_error(&d) else {
            return; // best effort: command buffers still pin what they use
        };
        for w in &self.windows {
            set.addAllocation(ProtocolObject::from_ref(&*w.buffer));
        }
        for b in &self.owned {
            set.addAllocation(ProtocolObject::from_ref(&**b));
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);
        self.residency = Some(set);
    }

    /// The tile kernels for the stacks of expert matrices (kGrouped), per weight
    /// format: built when the tiled path can run.
    fn grouped_tiles(&mut self) -> Result<()> {
        if self.ink.is_some() {
            return self.ink_grouped_tiles();
        }
        let gemma = self.model.config.gemma_moe();
        if self.dense_small_tiles() && self.tiles_fit {
            let mut ids = vec![self.output.fid()];
            if let Some(d) = self.dflash.as_deref() {
                ids.extend(d.format_ids());
            }
            for g in &self.layers {
                for w in [&g.q, &g.k, &g.v, &g.o, &g.gate, &g.up, &g.down, &g.attn_gate] {
                    if w.buffer.is_some() {
                        ids.push(w.fid());
                    }
                }
            }
            for id in ids {
                let id = id as usize;
                if self.grouped_tiles[id].is_none() {
                    self.grouped_tiles[id] = Some(tile_pipeline(&self.device, &self.library, id as u32, true)?);
                }
            }
            return Ok(());
        }
        if !(self.model.config.architecture == Architecture::Qwen4 || gemma) {
            return Ok(());
        }
        // (Gemma 4's experts take the grouped tile for any batch, even of one token.)
        if !self.tiles_fit && !gemma {
            return Ok(());
        }
        for l in 0..self.layers.len() {
            let g = &self.layers[l];
            let formats = if gemma {
                vec![g.gate_up_exps.format, g.down_exps.format]
            } else {
                vec![g.gate_exps.format, g.up_exps.format, g.down_exps.format]
            };
            for f in formats {
                let id = kquant_format_id(f) as usize;
                if self.grouped_tiles[id].is_none() {
                    self.grouped_tiles[id] = Some(tile_pipeline(&self.device, &self.library, id as u32, true)?);
                }
            }
        }
        Ok(())
    }

    // ---- the weights ----

    /// Wraps the mapped file in a buffer without copying: the mapping is
    /// page-aligned and the pages past the end of the file read as zeros.
    fn map_weights(&mut self) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        // Q4G when the output projection's first row qualifies (Muse Glimmer's
        // quantisation-aware weights); BRISK_NO_Q4G keeps Q4_K, to compare.
        let out = &model.output_projection;
        self.q4g = !env_set("BRISK_NO_Q4G")
            && !matches!(c.architecture, Architecture::Qwen4 | Architecture::Inkling2)
            && out.format == WeightFormat::Q4_K
            && out.cols % 256 == 0
            && out.rows > 0
            && q4g::repack(
                out.bytes.as_slice(),
                1,
                out.cols,
                &mut vec![0; q4g::row_bytes(out.cols)],
            );
        self.token_embd = self.table(&model.token_embedding, "token_embd.weight")?;
        // The embedding kernels have no ternary variant (embed_for would read TQ2_0 rows as Q4_0 ones).
        if self.token_embd.format == WeightFormat::TQ2_0 {
            return Err(fail("the Metal backend needs a Q4_0 or K-quant token embedding"));
        }
        if c.architecture == Architecture::Qwen4 {
            return self.map_qwen4();
        }
        if c.architecture == Architecture::Inkling2 {
            return self.map_inkling();
        }
        if c.ple_dim != 0 {
            self.ple_table = self.table(&model.ple_token_embedding, "per_layer_token_embd.weight")?;
            if self.ple_table.format == WeightFormat::TQ2_0 {
                return Err(fail("the Metal backend needs a Q4_0 or K-quant per-layer embedding"));
            }
            self.ple_proj_norm = self.floats(&model.ple_proj_norm)?;
            // The projection is BF16 in the file (widened to float by the model); the GPU
            // has no float multiply, so it is quantised to Q8_0 once here.
            let mp = &model.ple_model_proj;
            if mp.format != WeightFormat::F32 {
                return Err(fail("per_layer_model_proj: unexpected format"));
            }
            let blocks = mp.cols / 32;
            let mut q8 = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; mp.rows * blocks];
            for r in 0..mp.rows {
                // SAFETY: row r has `cols` floats; its blocks are within q8.
                unsafe { quant::quantize_q8_0(mp.f32_row(r).as_ptr(), q8.as_mut_ptr().add(r * blocks), mp.cols) };
            }
            let bytes = q8.len() * size_of::<BlockQ8_0>();
            let buffer = self.copy_of(q8.as_ptr().cast(), bytes, || {
                format!("cannot allocate a GPU buffer of {bytes} bytes")
            })?;
            self.owned.push(buffer.clone());
            self.ple_model_proj = Buf {
                buffer: Some(buffer),
                offset: 0,
                format: WeightFormat::Q8_0,
                q4g: false,
            };
            self._ple_proj_q8 = q8;
        }
        self.output = self.matrix(&model.output_projection, "output.weight")?;
        self.output_norm = self.floats(&model.output_norm)?;
        if model.config.embedding_norm {
            self.embedding_ones = self.float_slice(&vec![1.0f32; model.config.embedding_dim as usize])?;
        }
        {
            // LongRoPE (Phi): the long-context factors past the original context, else the short ones.
            let long_ctx = !c.rope_factors_long.is_empty()
                && c.rope_original_context != 0
                && self.max_context > c.rope_original_context as usize;
            let factors = if long_ctx {
                &c.rope_factors_long
            } else {
                &c.rope_factors
            };
            if !factors.is_empty() {
                self.rope_factors = self.float_slice(factors)?;
            }
        }
        for (li, l) in model.layers.iter().enumerate() {
            let mut g = Layer {
                own_kv: c.kv_layer_of(li) == li,
                attn_norm: self.floats(&l.attention_norm)?,
                ..Layer::default()
            };
            if c.layer_is_recurrent(li) {
                g.ssm_qkv = self.matrix(&l.ssm_qkv, "attn_qkv")?;
                g.ssm_gate = self.matrix(&l.ssm_gate, "attn_gate")?;
                g.ssm_alpha = self.matrix(&l.ssm_alpha, "ssm_alpha")?;
                g.ssm_beta = self.matrix(&l.ssm_beta, "ssm_beta")?;
                g.ssm_out = self.matrix(&l.ssm_out, "ssm_out")?;
                g.ssm_a = self.floats(&l.ssm_a)?;
                g.ssm_dt = self.floats(&l.ssm_dt_bias)?;
                g.ssm_conv_w = self.floats(&l.ssm_conv_weight)?;
                g.ssm_norm = self.floats(&l.ssm_norm)?;
                g.ffn_norm = self.floats(&l.feed_forward_norm)?;
                g.gate = self.matrix(&l.gate, "ffn_gate")?;
                g.up = self.matrix(&l.up, "ffn_up")?;
                g.down = self.matrix(&l.down, "ffn_down")?;
                g.own_kv = false;
                self.layers.push(g);
                continue;
            }
            if c.layer_is_conv(li) {
                g.conv_in = self.matrix(&l.conv_in, "shortconv.in_proj")?;
                g.conv_out = self.matrix(&l.conv_out, "shortconv.out_proj")?;
                g.conv_w = self.floats(&l.conv_weight)?;
                g.ffn_norm = self.floats(&l.feed_forward_norm)?;
                g.gate = self.matrix(&l.gate, "ffn_gate")?;
                g.up = self.matrix(&l.up, "ffn_up")?;
                g.down = self.matrix(&l.down, "ffn_down")?;
                g.own_kv = false;
                self.layers.push(g);
                continue;
            }
            g.q = self.matrix(&l.query, "attn_q")?;
            if g.own_kv {
                g.k = self.matrix(&l.key, "attn_k")?;
                g.v = self.matrix(&l.value, "attn_v")?;
            }
            if c.gate_proj {
                g.attn_gate = self.matrix(&l.attention_gate, "attn_gate")?;
            }
            if !l.ple_post_norm.is_empty() {
                g.ple_gate = self.matrix(&l.ple_gate, "inp_gate")?;
                g.ple_proj = self.matrix(&l.ple_proj, "proj")?;
                g.ple_post_norm = self.floats(&l.ple_post_norm)?;
            }
            g.out_scale = l.out_scale;
            if !l.query_norm.is_empty() {
                g.q_norm = self.floats(&l.query_norm)?;
            }
            if !l.key_norm.is_empty() {
                g.k_norm = self.floats(&l.key_norm)?;
            }
            if !l.query_bias.is_empty() {
                g.q_bias = self.floats(&l.query_bias)?;
                g.k_bias = self.floats(&l.key_bias)?;
                g.v_bias = self.floats(&l.value_bias)?;
            }
            if !l.attention_sub_norm.is_empty() {
                g.attn_sub_norm = self.floats(&l.attention_sub_norm)?;
            }
            if !l.attention_post_norm.is_empty() {
                g.attn_post_norm = self.floats(&l.attention_post_norm)?;
            }
            if !l.feed_forward_post_norm.is_empty() {
                g.ffn_post_norm = self.floats(&l.feed_forward_post_norm)?;
            }
            g.o = self.matrix(&l.attention_output, "attn_output")?;
            g.ffn_norm = self.floats(&l.feed_forward_norm)?;
            g.gate = self.matrix(&l.gate, "ffn_gate")?;
            g.up = self.matrix(&l.up, "ffn_up")?;
            if !l.feed_forward_sub_norm.is_empty() {
                g.ffn_sub_norm = self.floats(&l.feed_forward_sub_norm)?;
            }
            g.down = self.matrix(&l.down, "ffn_down")?;
            if c.gemma_moe() {
                self.map_gemma_moe(&mut g, l, li)?;
            }
            // Checked here, not where the layer is encoded, where a failure would leave the encoder open.
            if g.out_scale != 1.0 && !g.ple_gate.is_some() && !g.ffn_post_norm.is_some() {
                return Err(fail(
                    "a layer output scale without a post-FFN norm is not supported on the GPU",
                ));
            }
            self.layers.push(g);
        }
        Ok(())
    }

    /// Bytes [p, p + bytes) of a mapped file as a buffer and offset, wrapping a
    /// new window of the file when no window holds them; None if they are not
    /// in a mapped file.
    fn locate(&mut self, p: usize, bytes: usize) -> Result<Option<Buf>> {
        for w in &self.windows {
            if p >= w.begin && p + bytes <= w.begin + w.length {
                return Ok(Some(Buf {
                    buffer: Some(w.buffer.clone()),
                    offset: p - w.begin,
                    format: WeightFormat::Q4_0,
                    q4g: false,
                }));
            }
        }
        for i in 0..self.files.len() {
            let f = self.files[i];
            if p < f.ptr || p + bytes > f.ptr + f.len {
                continue;
            }
            // Mappings are page-aligned and the pages past the end of a file read as zeros.
            // SAFETY: sysconf has no preconditions.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let end = f.len.div_ceil(page) * page;
            let limit = self.device.maxBufferLength() / page * page;
            let at = (p - f.ptr) / page * page;
            // As much of the file as fits, from the tensor's page or earlier (the whole file when it
            // fits), but none of the table the CPU reads (the GPU pins what a command buffer uses).
            let mut start = if end <= limit { 0 } else { at.min(end - limit) };
            let mut stop = end.min(start + limit);
            if self.q4g || (self.model.config.architecture == Architecture::DFlash && i > 0) {
                // A DFlash drafter's view of its target's file: only the tensor (the
                // token embedding or the output projection), not the whole model again.
                // (And every tensor alone beside Q4G copies.)
                start = at;
                stop = (p - f.ptr + bytes).div_ceil(page) * page;
            }
            let t = self.cpu_table;
            if t.len != 0 && t.ptr >= f.ptr && t.ptr < f.ptr + f.len {
                let offset = |q: usize| q - f.ptr;
                let t0 = offset(t.ptr) / page * page;
                let t1 = offset(t.ptr + t.len).div_ceil(page) * page;
                let tensor_end = offset(p + bytes).div_ceil(page) * page;
                if offset(p) < offset(t.ptr) {
                    // before the table: stop at it
                    stop = stop.min(t0).max(tensor_end);
                } else {
                    // after it: start past it
                    start = start.max(t1).min(at);
                    stop = end.min(start + limit);
                }
            }
            let length = stop - start;
            if p + bytes > f.ptr + start + length {
                return Err(fail("a tensor is larger than the largest GPU buffer"));
            }
            // SAFETY: [start, start + length) is within the file's mapping (rounded up to
            // whole pages, which the mapping covers), alive while the session is (`new`'s
            // contract); the GPU only reads it.
            let buffer = unsafe {
                self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                    NonNull::new_unchecked((f.ptr + start) as *mut c_void),
                    length,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
            };
            let Some(buffer) = buffer else {
                return Err(fail("cannot wrap the model file in a GPU buffer"));
            };
            self.windows.push(Window {
                begin: f.ptr + start,
                length,
                buffer: buffer.clone(),
            });
            return Ok(Some(Buf {
                buffer: Some(buffer),
                offset: p - (f.ptr + start),
                format: WeightFormat::Q4_0,
                q4g: false,
            }));
        }
        Ok(None)
    }

    /// A matrix the multiplies read: repacked as Q4G when the session takes Q4G
    /// and it qualifies (a drafter's borrowing of its target's file, never), else
    /// `table`'s.
    fn matrix(&mut self, m: &Matrix, name: &str) -> Result<Buf> {
        let p = m.bytes.as_ptr() as usize;
        let foreign = self.model.config.architecture == Architecture::DFlash
            && self.files.first().is_some_and(|f| p < f.ptr || p >= f.ptr + f.len);
        if self.q4g && m.format == WeightFormat::Q4_K && m.cols % 256 == 0 && !foreign {
            let len = q4g::row_bytes(m.cols) * m.rows;
            let buffer = self
                .device
                .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| fail(format!("cannot allocate a GPU buffer of {len} bytes for {name}")))?;
            // SAFETY: a new shared buffer of len bytes (zeroed), not yet in use by the GPU.
            let dst = unsafe { std::slice::from_raw_parts_mut(buffer.contents().as_ptr().cast::<u8>(), len) };
            if q4g::repack(m.bytes.as_slice(), m.rows, m.cols, dst) {
                self.owned.push(buffer.clone());
                return Ok(Buf {
                    buffer: Some(buffer),
                    offset: 0,
                    format: WeightFormat::Q4_K,
                    q4g: true,
                });
            }
        }
        self.table(m, name)
    }

    /// A matrix as the file holds it (embedding tables, which the embedding kernels read).
    fn table(&mut self, m: &Matrix, name: &str) -> Result<Buf> {
        let supported = matches!(
            m.format,
            WeightFormat::Q4_0
                | WeightFormat::Q4_1
                | WeightFormat::Q5_0
                | WeightFormat::Q8_0
                | WeightFormat::TQ2_0
                | WeightFormat::Q4_K
                | WeightFormat::Q5_K
                | WeightFormat::Q6_K
        );
        let located = if supported {
            self.locate(m.bytes.as_ptr() as usize, m.bytes.len())?
        } else {
            None
        };
        let Some(mut out) = located else {
            return Err(fail(format!(
                "the Metal backend needs {name} as Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K or TQ2_0 in the file \
                 (load the model without repacking)"
            )));
        };
        let super_blocks = matches!(
            m.format,
            WeightFormat::TQ2_0 | WeightFormat::Q4_K | WeightFormat::Q5_K | WeightFormat::Q6_K
        );
        if super_blocks && m.cols % 256 != 0 {
            return Err(fail(format!("columns not a multiple of 256: {name}")));
        }
        out.format = m.format;
        Ok(out)
    }

    /// A buffer holding a copy of `bytes` bytes at `p`.
    fn copy_of(&self, p: *const u8, bytes: usize, what: impl FnOnce() -> String) -> Result<Retained<Buffer>> {
        // SAFETY: `p` is readable for `bytes` bytes (the callers' vectors and the model's floats).
        let buffer = unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::new_unchecked(p as *mut c_void),
                bytes,
                MTLResourceOptions::StorageModeShared,
            )
        };
        buffer.ok_or_else(|| fail(what()))
    }

    fn floats(&mut self, v: &Floats) -> Result<Buf> {
        self.float_slice(v.as_slice())
    }

    fn float_slice(&mut self, v: &[f32]) -> Result<Buf> {
        if v.is_empty() {
            return Ok(Buf::default());
        }
        let bytes = size_of_val(v);
        if let Some(out) = self.locate(v.as_ptr() as usize, bytes)? {
            return Ok(out);
        }
        let copy = self.copy_of(v.as_ptr().cast(), bytes, || {
            format!("cannot allocate a GPU buffer of {bytes} bytes")
        })?;
        self.owned.push(copy.clone());
        Ok(Buf {
            buffer: Some(copy),
            offset: 0,
            format: WeightFormat::Q4_0,
            q4g: false,
        })
    }

    /// A matrix the kernels can read: in place from the file, or, for a float
    /// one (F32 in the file, or BF16 the model widened), quantised to Q8_0 into a
    /// buffer of its own (the GPU has no float multiply).
    fn readable(&mut self, m: &Matrix, name: &str) -> Result<Buf> {
        if m.format != WeightFormat::F32 {
            return self.matrix(m, name);
        }
        if m.cols % 32 != 0 {
            return Err(fail(format!("columns not a multiple of 32: {name}")));
        }
        let blocks = m.cols / 32;
        let mut quantised = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; m.rows * blocks];
        for r in 0..m.rows {
            // SAFETY: row r has `cols` floats; its blocks are within `quantised`.
            unsafe { quant::quantize_q8_0(m.f32_row(r).as_ptr(), quantised.as_mut_ptr().add(r * blocks), m.cols) };
        }
        let b = self.copy_of(
            quantised.as_ptr().cast(),
            quantised.len() * size_of::<BlockQ8_0>(),
            || format!("cannot allocate a GPU buffer for {name}"),
        )?;
        self.owned.push(b.clone());
        Ok(Buf {
            buffer: Some(b),
            offset: 0,
            format: WeightFormat::Q8_0,
            q4g: false,
        })
    }

    /// A stack of expert matrices, used in place: one buffer and offset for all
    /// of them, and the bytes from one expert's matrix to the next.
    /// Gemma 4's routed experts of layer `li` (`Layer`'s gemma fields).
    fn map_gemma_moe(&mut self, g: &mut Layer, l: &brisk_engine::model::Layer, li: usize) -> Result<()> {
        let embd = self.model.config.embedding_dim as usize;
        let eff = self.model.config.expert_ff as usize;
        let block = format!("blk.{li}.");
        if embd % 64 != 0 || eff % 64 != 0 {
            return Err(fail(format!(
                "{block}: the grouped tile needs expert rows in multiples of 64"
            )));
        }
        g.gate_up_exps = self.tile_experts(
            &l.gate_up_exps,
            &format!("{block}ffn_gate_up_exps"),
            &mut g.gate_up_stride,
        )?;
        g.down_exps = self.tile_experts(&l.down_exps, &format!("{block}ffn_down_exps"), &mut g.down_stride)?;
        if l.gate_up_exps.iter().any(|m| m.scale != 1.0) {
            return Err(fail(format!(
                "{block}ffn_gate_up_exps: a weight scale is not supported on the GPU"
            )));
        }
        let scales: Vec<f32> = l.down_exps.iter().map(|m| m.scale).collect();
        g.expert_scale = self.float_slice(&scales)?;
        g.moe_pre_norm = self.floats(&l.moe_pre_norm)?;
        g.mlp_post_norm = self.floats(&l.mlp_post_norm)?;
        g.moe_post_norm = self.floats(&l.moe_post_norm)?;
        // The router reads rms_norm(x) / sqrt(embd) * router_scale: its rows take the scale
        // (logits are linear in the input), so it reads the plain norm.
        let r = &l.router;
        if r.format != WeightFormat::F32 || r.cols != embd || embd % 32 != 0 {
            return Err(fail(format!(
                "{block}ffn_gate_inp: a float router of the embedding width is needed"
            )));
        }
        let inv = 1.0f32 / (embd as f32).sqrt();
        let scale = l.router_scale.as_slice();
        let blocks = embd / 32;
        let mut quantised = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; r.rows * blocks];
        let mut row = vec![0.0f32; embd];
        for e in 0..r.rows {
            let w = r.f32_row(e);
            for i in 0..embd {
                row[i] = w[i] * inv * scale[i];
            }
            // SAFETY: a row of `embd` floats into its blocks within `quantised`.
            unsafe { quant::quantize_q8_0(row.as_ptr(), quantised.as_mut_ptr().add(e * blocks), embd) };
        }
        let b = self.copy_of(
            quantised.as_ptr().cast(),
            quantised.len() * size_of::<BlockQ8_0>(),
            || format!("cannot allocate a GPU buffer for {block}ffn_gate_inp"),
        )?;
        self.owned.push(b.clone());
        g.router = Buf {
            buffer: Some(b),
            offset: 0,
            format: WeightFormat::Q8_0,
            q4g: false,
        };
        Ok(())
    }

    /// A stack of expert matrices for the grouped tile only (no per-row gemv): as
    /// `experts`, but Q4_0 too, with columns in multiples of 32.
    fn tile_experts(&mut self, e: &[Matrix], name: &str, stride: &mut u32) -> Result<Buf> {
        let first = &e[0];
        if first.format == WeightFormat::Q4_0 {
            let bytes = first.bytes.len();
            for (i, m) in e.iter().enumerate().skip(1) {
                if m.format != first.format || m.bytes.as_ptr() as usize != first.bytes.as_ptr() as usize + i * bytes {
                    return Err(fail(format!("the experts of {name} are not one stack")));
                }
            }
            if first.cols % 32 != 0 || bytes > 0xFFFF_FFFF {
                return Err(fail(format!("{name}: Q4_0 experts need columns in multiples of 32")));
            }
            let Some(mut out) = self.locate(first.bytes.as_ptr() as usize, e.len() * bytes)? else {
                return Err(fail(format!("{name} is not in the model file")));
            };
            out.format = first.format;
            *stride = bytes as u32;
            return Ok(out);
        }
        self.experts(e, name, stride)
    }

    fn experts(&mut self, e: &[Matrix], name: &str, stride: &mut u32) -> Result<Buf> {
        let first = &e[0];
        let bytes = first.bytes.len();
        for (i, m) in e.iter().enumerate().skip(1) {
            if m.format != first.format || m.bytes.as_ptr() as usize != first.bytes.as_ptr() as usize + i * bytes {
                return Err(fail(format!("the experts of {name} are not one stack")));
            }
        }
        if kquant_format_id(first.format) == 0 || first.cols % 256 != 0 || bytes > 0xFFFF_FFFF {
            return Err(fail(format!(
                "the Metal backend needs {name} as Q4_K, Q5_K, Q6_K, Q4_1, Q5_0 or Q8_0 with columns in \
                 multiples of 256"
            )));
        }
        let Some(mut out) = self.locate(first.bytes.as_ptr() as usize, e.len() * bytes)? else {
            return Err(fail(format!("{name} is not in the model file")));
        };
        out.format = first.format;
        *stride = bytes as u32;
        Ok(out)
    }

    fn mixer(&mut self, m: &HcMixer, name: &str) -> Result<Mixer> {
        let mut mx = Mixer {
            norm: self.floats(&m.norm)?,
            ..Mixer::default()
        };
        if m.inject.rows != 0 && m.down.format == WeightFormat::F32 && m.inject.format == WeightFormat::F32 {
            // Quantised into one buffer, the inject rows after the down rows.
            let [down, inject] = self.readable_stacked([&m.down, &m.inject], &format!("{name}down_inject"))?;
            (mx.down, mx.inject) = (down, inject);
        } else {
            mx.down = self.readable(&m.down, &format!("{name}down"))?;
            if m.inject.rows != 0 {
                mx.inject = self.readable(&m.inject, &format!("{name}inject"))?;
            }
        }
        mx.fused = m.inject.rows != 0 && follows(&mx.down, &m.down, &mx.inject);
        mx.up = self.readable(&m.up, &format!("{name}up"))?;
        Ok(mx)
    }

    /// Float matrices of the same width quantised to Q8_0 into one buffer, one
    /// after the other (`readable` for each, sharing the buffer).
    fn readable_stacked<const N: usize>(&mut self, ms: [&Matrix; N], name: &str) -> Result<[Buf; N]> {
        let cols = ms[0].cols;
        if cols % 32 != 0 || ms.iter().any(|m| m.cols != cols) {
            return Err(fail(format!(
                "columns not a multiple of 32, or of different widths: {name}"
            )));
        }
        let blocks = cols / 32;
        let rows: usize = ms.iter().map(|m| m.rows).sum();
        let mut quantised = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; rows * blocks];
        let mut at = 0;
        for m in ms {
            for r in 0..m.rows {
                // SAFETY: row r has `cols` floats; its blocks are within `quantised`.
                unsafe {
                    quant::quantize_q8_0(
                        m.f32_row(r).as_ptr(),
                        quantised.as_mut_ptr().add((at + r) * blocks),
                        cols,
                    )
                };
            }
            at += m.rows;
        }
        let b = self.copy_of(
            quantised.as_ptr().cast(),
            quantised.len() * size_of::<BlockQ8_0>(),
            || format!("cannot allocate a GPU buffer for {name}"),
        )?;
        self.owned.push(b.clone());
        let mut at = 0;
        Ok(ms.map(|m| {
            let buf = Buf {
                buffer: Some(b.clone()),
                offset: at * blocks * size_of::<BlockQ8_0>(),
                format: WeightFormat::Q8_0,
                q4g: false,
            };
            at += m.rows;
            buf
        }))
    }

    fn map_qwen4(&mut self) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        self.output = self.readable(&model.output_projection, "output.weight")?;
        self.output_hc = self.mixer(&model.output_hc, "output_hc_")?;
        if c.mtp {
            self.eh_proj = self.readable(&model.mtp_eh_proj, "nextn.eh_proj")?;
            self.enorm = self.floats(&model.mtp_enorm)?;
            self.hnorm = self.floats(&model.mtp_hnorm)?;
        }
        if c.has_ngram() {
            self.token_history = vec![0; self.max_context];
        }
        for (li, l) in model.layers.iter().enumerate() {
            let block = format!("blk.{li}.");
            let mut g = Layer {
                hc_attn: self.mixer(&l.hc_attn, &format!("{block}hc_attn_"))?,
                hc_ffn: self.mixer(&l.hc_ffn, &format!("{block}hc_ffn_"))?,
                ..Layer::default()
            };
            if c.layer_is_recurrent(li) {
                g.ssm_qkv = self.readable(&l.ssm_qkv, &format!("{block}attn_qkv"))?;
                g.ssm_gate = self.readable(&l.ssm_gate, &format!("{block}attn_gate"))?;
                if l.ssm_beta.format == WeightFormat::F32 && l.ssm_alpha.format == WeightFormat::F32 {
                    // Quantised into one buffer, alpha's rows after beta's (as the file's fused tensor).
                    let [beta, alpha] =
                        self.readable_stacked([&l.ssm_beta, &l.ssm_alpha], &format!("{block}ssm_beta_alpha"))?;
                    (g.ssm_beta, g.ssm_alpha) = (beta, alpha);
                } else {
                    g.ssm_alpha = self.readable(&l.ssm_alpha, &format!("{block}ssm_alpha"))?;
                    g.ssm_beta = self.readable(&l.ssm_beta, &format!("{block}ssm_beta"))?;
                }
                g.beta_alpha = l.ssm_beta.rows == l.ssm_alpha.rows && follows(&g.ssm_beta, &l.ssm_beta, &g.ssm_alpha);
                g.ssm_out = self.readable(&l.ssm_out, &format!("{block}ssm_out"))?;
                g.ssm_a = self.floats(&l.ssm_a)?;
                g.ssm_dt = self.floats(&l.ssm_dt_bias)?;
                g.ssm_conv_w = self.floats(&l.ssm_conv_weight)?;
                g.ssm_norm = self.floats(&l.ssm_norm)?;
                g.own_kv = false;
            } else {
                g.q = self.readable(&l.query, &format!("{block}attn_q"))?;
                g.k = self.readable(&l.key, &format!("{block}attn_k"))?;
                g.v = self.readable(&l.value, &format!("{block}attn_v"))?;
                g.o = self.readable(&l.attention_output, &format!("{block}attn_output"))?;
                g.q_norm = self.floats(&l.query_norm)?;
                g.k_norm = self.floats(&l.key_norm)?;
                g.index_q = self.readable(&l.index_q, &format!("{block}indexer.q_proj"))?;
                g.index_k = self.readable(&l.index_k, &format!("{block}indexer.k_proj"))?;
                g.index_q_norm = self.floats(&l.index_q_norm)?;
                g.index_k_norm = self.floats(&l.index_k_norm)?;
            }
            if c.has_ngram() && li == c.ngram_layer as usize {
                g.ngram_key = self.readable(&l.ngram_key, &format!("{block}ple_key"))?;
                g.ngram_value = self.readable(&l.ngram_value, &format!("{block}ple_value"))?;
                g.ngram_norm_key = self.floats(&l.ngram_norm_key)?;
                g.ngram_norm_query = self.floats(&l.ngram_norm_query)?;
                g.ngram_norm_conv = self.floats(&l.ngram_norm_conv)?;
                g.ngram_conv = self.floats(&l.ngram_conv)?;
            }
            g.router = self.readable(&l.router, &format!("{block}ffn_gate_inp"))?;
            g.shared_w = self.floats(&l.shared_gate)?;
            g.gate_exps = self.experts(&l.gate_exps, &format!("{block}ffn_gate_exps"), &mut g.gate_stride)?;
            g.up_exps = self.experts(&l.up_exps, &format!("{block}ffn_up_exps"), &mut g.up_stride)?;
            g.down_exps = self.experts(&l.down_exps, &format!("{block}ffn_down_exps"), &mut g.down_stride)?;
            // (Checked here too, for the same reason as the output scale above.)
            if g.up_exps.format != g.gate_exps.format || g.up_stride != g.gate_stride {
                return Err(fail("the gate and up experts differ in format"));
            }
            g.gate = self.readable(&l.gate, &format!("{block}ffn_gate_shexp"))?;
            g.up = self.readable(&l.up, &format!("{block}ffn_up_shexp"))?;
            g.down = self.readable(&l.down, &format!("{block}ffn_down_shexp"))?;
            self.layers.push(g);
        }
        Ok(())
    }

    fn make(&self, bytes: usize) -> Result<Option<Retained<Buffer>>> {
        match self
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
        {
            Some(b) => Ok(Some(b)),
            None => Err(fail(format!("cannot allocate a GPU buffer of {bytes} bytes"))),
        }
    }

    /// The batched attention's threadgroup shape for a layer: tokens, head blocks per kv head, heads per block.
    fn batched_shape(c: &ModelConfig, l: usize) -> (usize, usize, usize) {
        let rows: usize = if c.head_dim_of(l) > 256 { 8 } else { 16 };
        let group = (c.head_count / c.kv_head_count_of(l)) as usize;
        let heads = group.min(rows);
        (1.max(rows / heads), group.div_ceil(heads), heads)
    }

    fn allocate_scratch(&mut self) -> Result<()> {
        if self.ink.is_some() {
            return self.allocate_inkling();
        }
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let max_context = self.max_context;
        let embd = c.embedding_dim as usize;
        let qdim = c.head_count as usize * c.head_dim as usize;
        let kvdim = c.kv_head_count as usize * c.head_dim as usize;
        let ff = c.feed_forward_dim as usize;
        let mut s = Scratch {
            tokens: self.make(MAX_BATCH * 4)?,
            ..Scratch::default()
        };
        if matches!(c.architecture, Architecture::Qwen35 | Architecture::Qwen4)
            && c.rope_sections.iter().any(|&x| x != 0)
        {
            s.rope_pos = self.make(max_context * 4 * 4)?;
        }
        if c.gemma_moe() {
            if c.expert_count > 1024 || c.expert_used > 32 {
                return Err(fail("the Metal backend takes at most 1024 experts and 32 per token"));
            }
            let embd = c.embedding_dim as usize;
            let eff = c.expert_ff as usize;
            let assignments = MAX_BATCH * c.expert_used as usize;
            s.router_out = self.make(MAX_BATCH * c.expert_count as usize * 4)?;
            s.moe_choice = self.make(assignments * 4)?;
            s.moe_weight = self.make(assignments * 4)?;
            s.moe_shared = self.make(MAX_BATCH * 4)?;
            s.moe_slot = self.make(assignments * 4)?;
            s.moe_token = self.make(assignments * 4)?;
            s.moe_aweight = self.make(assignments * 4)?;
            s.moe_expert = self.make(assignments * 4)?;
            s.moe_tiles = self.make((assignments / EXPERT_TILE as usize + c.expert_count as usize + 1) * 16)?;
            s.moe_tile_count = self.make(4)?;
            s.moe_counts = self.make(c.expert_count as usize * 4)?;
            // moe_route's direct layout of a few tokens' assignments, for the per-row gemv
            s.moe_x = self.make(SMALL_BATCH * c.expert_used as usize * embd * 4)?;
            s.moe_gate = self.make(assignments * eff * 4)?; // up, then gelu(gate) * up
            s.moe_gate_h = self.make(assignments * eff * 2)?;
            s.moe_out = self.make(assignments * embd * 4)?;
            s.moe_xn = self.make(MAX_BATCH * embd * 4)?;
            s.moe_xn_h = self.make(MAX_BATCH * embd * 2)?;
            let ones = vec![1.0f32; embd];
            let b = self.copy_of(ones.as_ptr().cast(), embd * 4, || {
                "cannot allocate a GPU buffer for ones".to_string()
            })?;
            s.ones = Some(b);
        }
        if c.architecture == Architecture::Qwen4 {
            if c.expert_count > 1024 || c.expert_used > 32 || c.hc_count > 16 {
                return Err(fail(
                    "the Metal backend takes at most 1024 experts, 32 per token and 16 residual streams",
                ));
            }
            let residual = c.residual_dim() as usize;
            let assignments = MAX_BATCH * c.expert_used as usize;
            s.hidden = self.make(MAX_BATCH * residual * 4)?;
            s.hc_xn = self.make(MAX_BATCH * residual * 4)?;
            s.hc_xn_h = self.make(MAX_BATCH * residual * 2)?;
            s.hc_low = self.make(MAX_BATCH * c.hc_rank as usize * 4)?;
            s.hc_low_h = self.make(MAX_BATCH * c.hc_rank as usize * 2)?;
            s.hc_gate = self.make(MAX_BATCH * residual * 4)?;
            s.hc_inject = self.make(MAX_BATCH * c.hc_count as usize * 4)?;
            s.router_out = self.make(MAX_BATCH * c.expert_count as usize * 4)?;
            s.moe_choice = self.make(assignments * 4)?;
            s.moe_weight = self.make(assignments * 4)?;
            s.moe_shared = self.make(MAX_BATCH * 4)?;
            s.moe_slot = self.make(assignments * 4)?;
            s.moe_token = self.make(assignments * 4)?;
            s.moe_aweight = self.make(assignments * 4)?;
            s.moe_expert = self.make(assignments * 4)?;
            s.moe_tiles = self.make((assignments / EXPERT_TILE as usize + c.expert_count as usize + 1) * 16)?;
            s.moe_tile_count = self.make(4)?;
            s.moe_counts = self.make(c.expert_count as usize * 4)?;
            // (the per-row gemv's input rows; a batch's tile reads its tokens' rows in place)
            s.moe_x = self.make(assignments * embd * 4)?;
            s.moe_gate = self.make(assignments * c.expert_ff as usize * 4)?;
            s.moe_gate_h = self.make(assignments * c.expert_ff as usize * 2)?;
            s.moe_out = self.make(assignments * embd * 4)?;
            if c.indexer_heads as usize * c.indexer_dim as usize > 8 * 256
                || c.indexer_dim > 256
                || c.indexer_dim % 32 != 0
            {
                return Err(fail(
                    "the Metal backend takes an indexer of at most 8 heads of at most 256",
                ));
            }
            self.mask_stride = max_context / c.qsa_block as usize + 1;
            let mask_stride = self.mask_stride;
            let dim = c.indexer_dim as usize;
            s.idx_k = self.make(MAX_BATCH * dim * 4)?;
            s.idx_q = self.make(MAX_BATCH * c.indexer_heads as usize * dim * 4)?;
            s.qsa_scores = self.make(MAX_BATCH * mask_stride * 4)?;
            s.qsa_mask = self.make(MAX_BATCH * mask_stride)?;
            for l in 0..self.layers.len() {
                if self.layers[l].index_k.is_some() {
                    self.layers[l].index_raw = self.make(max_context * dim * 4)?;
                    self.layers[l].index_pooled = self.make(mask_stride * dim * 4)?;
                }
            }
            if c.has_ngram() {
                let ring = (c.ngram_conv as usize - 1) * c.ngram_size as usize * residual * 4;
                s.ng_emb = self.make(MAX_BATCH * embd * 4)?;
                s.ng_emb_h = self.make(MAX_BATCH * embd * 2)?;
                s.ng_key = self.make(MAX_BATCH * residual * 4)?;
                s.ng_value = self.make(MAX_BATCH * embd * 4)?;
                s.ng_gated = self.make(MAX_BATCH * residual * 4)?;
                s.ng_conv_in = self.make(MAX_BATCH * residual * 4)?;
                s.ng_ring = self.make(ring)?;
                s.ng_ring_next = self.make(ring)?;
                s.ng_ring_snap = self.make(SNAPSHOT_STEPS * ring)?;
                // SAFETY: the buffer's own contents, `length` bytes.
                unsafe { std::ptr::write_bytes(contents::<u8>(&s.ng_ring), 0, length(&s.ng_ring)) };
            }
        }
        if c.attention_gate {
            // the query projection carries each head's gate
            s.qgate = self.make(MAX_BATCH * 2 * qdim * 4)?;
            s.agate = self.make(MAX_BATCH * qdim * 4)?;
        }
        if c.gate_proj {
            s.agate = self.make(MAX_BATCH * qdim * 4)?;
        }
        if c.mtp {
            // a prediction head: the residual rows given, and its input rows
            s.head_h = self.make(MAX_BATCH * c.residual_dim() as usize * 4)?;
            s.head_x = self.make(MAX_BATCH * c.hc_count as usize * 2 * embd * 4)?;
            s.head_x_h = self.make(MAX_BATCH * c.hc_count as usize * 2 * embd * 2)?;
        }
        if c.has_recurrent() {
            let qkv_dim = c.ssm_qkv_dim() as usize;
            s.qkv_buf = self.make(MAX_BATCH * qkv_dim * 4)?;
            s.qkv_conv = self.make(MAX_BATCH * qkv_dim * 4)?;
            s.z_buf = self.make(MAX_BATCH * c.ssm_inner as usize * 4)?;
            s.alpha_buf = self.make(MAX_BATCH * c.ssm_v_heads as usize * 4)?;
            s.beta_buf = self.make(MAX_BATCH * c.ssm_v_heads as usize * 4)?;
            for l in 0..self.layers.len() {
                if !c.layer_is_recurrent(l) {
                    continue;
                }
                let state_bytes = c.ssm_v_heads as usize * c.ssm_state as usize * c.ssm_state as usize * 4;
                let ring_bytes = (c.ssm_conv as usize - 1) * qkv_dim * 4;
                let state = self.make(state_bytes)?;
                let state_snap = self.make(SNAPSHOT_STEPS * state_bytes)?;
                let ring = self.make(ring_bytes)?;
                let ring_next = self.make(ring_bytes)?;
                let ring_snap = self.make(SNAPSHOT_STEPS * ring_bytes)?;
                // SAFETY: the buffers' own contents, at least as many bytes as written.
                unsafe {
                    std::ptr::write_bytes(contents::<u8>(&state), 0, state_bytes);
                    std::ptr::write_bytes(contents::<u8>(&ring), 0, ring_bytes);
                }
                let g = &mut self.layers[l];
                g.ssm_state = state;
                g.ssm_state_snap = state_snap;
                g.ssm_ring = ring;
                g.ssm_ring_next = ring_next;
                g.ssm_ring_snap = ring_snap;
            }
        }
        if c.conv_taps != 0 {
            s.conv_buf = self.make(MAX_BATCH * 3 * embd * 4)?;
            for l in 0..self.layers.len() {
                if c.layer_is_conv(l) {
                    self.layers[l].conv_cache = self.make(max_context * embd * 2)?; // halves
                }
            }
        }
        if c.ple_dim != 0 {
            let all = c.ple_dim as usize * c.layer_count as usize;
            s.ple_proj_out = self.make(MAX_BATCH * all * 4)?;
            s.ple_table_out = self.make(MAX_BATCH * all * 4)?;
            s.ple_in = self.make(MAX_BATCH * all * 4)?;
            s.ple_gate_out = self.make(MAX_BATCH * c.ple_dim as usize * 4)?;
            s.ple_gate_h = self.make(MAX_BATCH * c.ple_dim as usize * 2)?;
            s.x_h = self.make(MAX_BATCH * embd * 2)?;
        }
        s.x = self.make(MAX_BATCH * embd * 4)?;
        s.normed = self.make(MAX_BATCH * embd * 4)?;
        s.q = self.make(MAX_BATCH * qdim * 4)?;
        s.k_stage = self.make(MAX_BATCH * kvdim * 4)?;
        s.v_stage = self.make(MAX_BATCH * kvdim * 4)?;
        let attended_width = qdim.max(c.ssm_inner as usize); // Qwen3.5's DeltaNet output shares it
        s.attended = self.make(MAX_BATCH * attended_width * 4)?;
        s.gate = self.make(MAX_BATCH * ff * 4)?;
        s.proj = self.make(MAX_BATCH * embd * 4)?; // projections that a post-norm reads before the residual add (Gemma)
        s.normed_h = self.make(MAX_BATCH * embd * 2)?;
        s.attended_h = self.make(MAX_BATCH * attended_width * 2)?;
        s.gate_h = self.make(MAX_BATCH * ff * 2)?;
        let mut tiles_fit = embd % 64 == 0
            && qdim % 64 == 0
            && kvdim % 64 == 0
            && ff % 64 == 0
            && c.vocab_size % 64 == 0
            && (!c.has_recurrent() || (c.ssm_qkv_dim() % 64 == 0 && c.ssm_inner % 64 == 0))
            && (c.architecture != Architecture::Qwen4
                || (c.residual_dim() % 64 == 0
                    && c.hc_rank % 64 == 0
                    && c.expert_count % 64 == 0
                    && c.expert_ff % 64 == 0
                    && 2 * qdim % 64 == 0
                    && c.indexer_dim % 64 == 0
                    && c.indexer_heads as usize * c.indexer_dim as usize % 64 == 0));
        // The tile kernels cover rows in multiples of 64: every layer's own row counts must be too.
        tiles_fit = tiles_fit && c.ple_dim % 64 == 0 && c.ple_dim as usize * c.layer_count as usize % 64 == 0;
        let mut l = 0;
        while l < c.layer_count as usize && tiles_fit {
            tiles_fit = c.ff_dim_of(l) % 64 == 0
                && c.head_count as usize * c.head_dim_of(l) as usize % 64 == 0
                && c.kv_head_count_of(l) as usize * c.head_dim_of(l) as usize % 64 == 0;
            l += 1;
        }
        self.tiles_fit = tiles_fit;
        // Glimmer and its drafter always; other dense models unless they hold ternary matrices,
        // which have no 8-token tile and whose multi-token gemv beats the grouped one (lookup
        // drafting on the M4: Q4_K_M files 1.1-2.6x faster with the tiles, Q4_0 files 1.1-2.1x).
        self.small_tiles = matches!(c.architecture, Architecture::Glimmer | Architecture::DFlash)
            || (c.expert_count == 0
                && !self.layers.is_empty()
                && self.layers.iter().all(|g| {
                    [&g.q, &g.k, &g.v, &g.o, &g.gate, &g.up, &g.down, &g.attn_gate]
                        .iter()
                        .all(|w| w.buffer.is_none() || w.format != WeightFormat::TQ2_0)
                }));
        if c.head_dim > 512 || c.head_dim % 8 != 0 {
            return Err(fail("attention kernel supports head_dim <= 512, a multiple of 8"));
        }
        // Constraints of the GPU kernels beyond the CPU's (which the configuration's
        // validation, rust/src/model_config.rs, already covers), per attention layer.
        for l in 0..c.layer_count as usize {
            if c.kv_head_count_of(l) == 0 {
                continue; // a convolution or DeltaNet layer
            }
            // attention_small gives each lane 4 dimensions at lane * 4 + 128 j over the
            // kernel's whole size class, masked only by the head size: a head between
            // the classes would read and write past its rows.
            let d = c.head_dim_of(l);
            if d > 128 && d != 256 && d != 512 {
                return Err(fail(format!(
                    "the attention kernels support head sizes up to 128, 256 and 512, not {d}"
                )));
            }
            // A batched-attention dispatch must fit the scores buffer's ATTENTION_GROUPS regions.
            if c.kv_head_count_of(l) as usize * Self::batched_shape(c, l).1 > ATTENTION_GROUPS {
                return Err(fail(format!(
                    "the attention kernels support at most {ATTENTION_GROUPS} key/value head blocks per layer"
                )));
            }
        }
        // The batched kernel holds 16 query rows (8 at 512 wide): a threadgroup takes
        // as many of a kv head's query heads as fit (several threadgroups per kv head
        // when the group is larger) and as many tokens as fill the rows; the small
        // kernel takes 8 / (head size / 128) heads per threadgroup. Each threadgroup
        // scores its 16 rows over at most SCORE_CHUNK positions (a longer span is
        // split, the splits' partial sums merged), so a batch's attention is
        // dispatched in token chunks of at most ATTENTION_GROUPS threadgroups (or one
        // token block's splits, if more) and the scores buffer is sized for one
        // dispatch: 16 x SCORE_CHUNK x 6 bytes per threadgroup (float scores, half
        // probabilities), 100 MB.
        let groups = score_groups(c, max_context);
        self.score_stride = SCORE_CHUNK.min(max_context.div_ceil(8) * 8);
        s.scores = self.make(groups * 16 * self.score_stride * 6)?;
        // Partials: the small kernel's SMALL_BATCH tokens x heads x splits, or the batched
        // kernel's 16 query rows a threadgroup; each head_dim + 2 floats.
        let widest_head = (0..self.layers.len())
            .map(|l| c.head_dim_of(l) as usize)
            .max()
            .unwrap_or(0);
        s.partial = self.make(
            (SMALL_BATCH * c.head_count as usize * max_context.div_ceil(SMALL_CHUNK)).max(groups * 16)
                * (widest_head.max(c.head_dim as usize) + 2)
                * 4,
        )?;
        s.logits = self.make(MAX_SCORED_TOKENS * c.vocab_size as usize * 4)?;
        if self.dense_small_tiles() {
            s.dense_tiles = self.make((EXPERT_TILE as usize + 1) * 16)?;
            s.dense_tile_count = self.make(4)?;
            let tiles = contents::<u32>(&s.dense_tiles);
            for n in 0..=EXPERT_TILE as usize {
                // SAFETY: entry n of EXPERT_TILE + 1 entries of 4 words.
                unsafe { std::ptr::copy_nonoverlapping([0u32, 0, n as u32, 0].as_ptr(), tiles.add(4 * n), 4) };
            }
            // SAFETY: the buffer holds one word.
            unsafe { *contents::<u32>(&s.dense_tile_count) = 1 };
        }
        // One K/V region per layer that has its own cache, sized by that layer's head
        // size and rows (the context, or a sliding layer's ring of the window and a batch).
        let mut cache = 0;
        let mut widest = 0; // the largest layer's cache in halves (--kv q8: the widened copy)
        let is_drafter = c.architecture == Architecture::DFlash;
        self.ring = 0;
        self.ring_top = 0;
        for l in 0..self.layers.len() {
            if self.layers[l].own_kv {
                let ring = if is_drafter {
                    0
                } else {
                    c.kv_ring_rows(l, max_context, MAX_BATCH)
                };
                if ring != 0 {
                    self.ring = ring;
                }
                let per_head = if ring != 0 { ring } else { max_context };
                self.layers[l].cache_offset = cache;
                self.layers[l].cache_rows = per_head;
                let rows = c.kv_head_count_of(l) as usize * per_head;
                cache += rows * self.kv.row_bytes(c.head_dim_of(l) as usize);
                widest = widest.max(rows * c.head_dim_of(l) as usize * 2);
            }
        }
        for l in 0..self.layers.len() {
            if !self.layers[l].own_kv && !c.layer_is_conv(l) {
                let source = &self.layers[c.kv_layer_of(l)];
                let (offset, rows) = (source.cache_offset, source.cache_rows);
                self.layers[l].cache_offset = offset;
                self.layers[l].cache_rows = rows;
            }
        }
        s.k_cache = self.make(cache)?;
        s.v_cache = self.make(cache)?;
        if self.kv == KvType::Q8 {
            s.k_wide = self.make(widest)?;
            s.v_wide = self.make(widest)?;
            // SAFETY: the buffers' own contents, at least `widest` bytes (finite rows, as below).
            unsafe {
                std::ptr::write_bytes(contents::<u8>(&s.k_wide), 0, widest);
                std::ptr::write_bytes(contents::<u8>(&s.v_wide), 0, widest);
            }
        }
        // The attention kernel multiplies whole 8-position blocks, so cache rows past
        // the sequence are read (with zero weights): they must hold finite values.
        // SAFETY: the buffers' own contents, at least `cache` bytes.
        unsafe {
            std::ptr::write_bytes(contents::<u8>(&s.k_cache), 0, cache);
            std::ptr::write_bytes(contents::<u8>(&s.v_cache), 0, cache);
        }
        self.s = s;
        Ok(())
    }

    // ---- encoding helpers ----

    /// Small batches of a dense model on the grouped tile (`Scratch::dense_tiles`).
    fn dense_small_tiles(&self) -> bool {
        self.small_tiles
    }

    fn tiled(&self, n: usize) -> bool {
        // (a dense model's verification batch: the grouped tile beats the multi-token gemv)
        self.tiles_fit && (n > SMALL_BATCH || (n >= 2 && self.dense_small_tiles()))
    }

    fn tile_for(&self, w: &Buf) -> &Pipeline {
        let k = &self.k;
        if w.q4g {
            return &k.matmul_mm_q4g;
        }
        match w.format {
            WeightFormat::TQ2_0 => &k.matmul_mm_tq2,
            WeightFormat::Q4_K => &k.matmul_mm_q4k,
            WeightFormat::Q5_K => &k.matmul_mm_q5k,
            WeightFormat::Q6_K => &k.matmul_mm_q6k,
            WeightFormat::Q4_1 => &k.matmul_mm_q41,
            WeightFormat::Q5_0 => &k.matmul_mm_q50,
            WeightFormat::Q8_0 => &k.matmul_mm_q80,
            WeightFormat::NVFP4 => &k.ink.as_ref().expect("the Inkling kernels").tile_nvfp4,
            WeightFormat::F32 => &k.ink.as_ref().expect("the Inkling kernels").tile_f32,
            _ => &k.matmul_mm,
        }
    }

    fn gemv_for(&self, f: WeightFormat) -> &Pipeline {
        match gemv_kind(f) {
            Gemv::Ternary => &self.k.matmul_tq2,
            Gemv::KQuant => &self.k.matmul_kq,
            Gemv::Q4_0 => &self.k.matmul,
        }
    }

    fn embed_for(&self, f: WeightFormat) -> &Pipeline {
        let k = &self.k;
        match f {
            WeightFormat::Q4_K => &k.embed_q4k,
            WeightFormat::Q5_K => &k.embed_q5k,
            WeightFormat::Q6_K => &k.embed_q6k,
            WeightFormat::Q4_1 => &k.embed_q41,
            WeightFormat::Q5_0 => &k.embed_q50,
            WeightFormat::Q8_0 => &k.embed_q80,
            _ => &k.embed,
        }
    }

    /// The output rows computed: the vocabulary, or a prediction head's first `head_vocab`.
    fn output_rows(&self) -> usize {
        let vocab = self.model.config.vocab_size as usize;
        if self.model.config.mtp && self.head_vocab != 0 {
            self.head_vocab.min(vocab)
        } else {
            vocab
        }
    }

    fn k4(&self) -> &Qwen4Kernels {
        self.k.k4.as_ref().expect("Qwen4's kernels")
    }

    fn eps(&self) -> f32 {
        self.model.config.rms_epsilon
    }

    /// In a batch the norm writes the half copy the tiled matmuls read; with
    /// `force_float` it writes the float rows instead (for a gemv that reads them).
    fn encode_norm(
        &self,
        p: &Pass,
        input: &Buffer,
        w: &Buf,
        out: Act,
        rows: usize,
        dim: usize,
        in_offset: usize,
        out_offset: usize,
        force_float: bool,
    ) {
        self.encode_norm_halves(
            p,
            input,
            w,
            out,
            rows,
            dim,
            in_offset,
            out_offset,
            self.tiled(rows) && !force_float,
        );
    }

    /// As `encode_norm`, the half copy written when `half_out` (for a tile whatever the batch).
    #[allow(clippy::too_many_arguments)]
    fn encode_norm_halves(
        &self,
        p: &Pass,
        input: &Buffer,
        w: &Buf,
        out: Act,
        rows: usize,
        dim: usize,
        in_offset: usize,
        out_offset: usize,
        half_out: bool,
    ) {
        p.pipeline(&self.k.rms_norm);
        p.set_at(Some(input), in_offset, 0);
        p.set(w, 1);
        p.set_at(out.f, out_offset, 2);
        let np = NormParams {
            dim: dim as u32,
            eps: self.eps(),
            half_out: half_out as u32,
            residual: 0,
            then_norm: 0,
            out_scale: 1.0,
            residual_half: 0,
            eps_next: self.eps(),
        };
        p.bytes(&np, 3);
        p.set_at(out.h, out_offset / 2, 4);
        p.set_at(out.f, 0, 5);
        p.set(w, 6);
        p.groups(rows, 256);
    }

    /// `encode_norm` of whole rows from the start of `input` and `out`.
    fn norm(&self, p: &Pass, input: &Buffer, w: &Buf, out: Act, rows: usize, dim: usize) {
        self.encode_norm(p, input, w, out, rows, dim, 0, 0, false);
    }

    /// residual += rms_norm(in) * w (Gemma's post-norms), and when `next` is
    /// given, out = rms_norm(residual) * next in the same pass (the following
    /// pre-norm).
    fn encode_norm_add(
        &self,
        p: &Pass,
        input: &Buffer,
        w: &Buf,
        residual: &Buffer,
        rows: usize,
        dim: usize,
        next: Option<&Buf>,
        out: Act,
        out_scale: f32,
        residual_h: Option<&Buffer>,
    ) {
        p.pipeline(&self.k.rms_norm);
        p.set_b(Some(input), 0);
        p.set(w, 1);
        p.set_b(if next.is_some() { out.f } else { Some(input) }, 2);
        let np = NormParams {
            dim: dim as u32,
            eps: self.model.config.post_eps(),
            half_out: (next.is_some() && self.tiled(rows)) as u32,
            residual: 1,
            then_norm: next.is_some() as u32,
            out_scale,
            residual_half: (residual_h.is_some() && self.tiled(rows)) as u32,
            eps_next: self.eps(),
        };
        p.bytes(&np, 3);
        p.set_b(
            if next.is_some() && out.h.is_some() {
                out.h
            } else {
                Some(input)
            },
            4,
        );
        p.set_b(Some(residual), 5);
        p.set(next.unwrap_or(w), 6);
        p.set_b(residual_h.or(Some(input)), 7);
        p.groups(rows, 256);
    }

    /// gate and up projections with the activation applied: out = f(gate) * up.
    /// The gemv pairs the rows in one dispatch; the tiled path runs gate, then
    /// up with the epilogue reading it.
    fn encode_gated(
        &self,
        p: &Pass,
        gate_w: &Buf,
        up_w: &Buf,
        rows: usize,
        cols: usize,
        input: Act,
        n: usize,
        mode: u32,
        out: Act,
    ) {
        if self.tiled(n) || gate_w.fid() != up_w.fid() {
            let gate_out = Act { f: out.f, h: None };
            self.matmul(
                p,
                &[Target {
                    w: gate_w,
                    rows,
                    out: gate_out,
                }],
                cols,
                input,
                n,
            );
            self.encode_matmul(
                p,
                &[Target { w: up_w, rows, out }],
                cols,
                input,
                n,
                mode,
                out.f,
                0,
                false,
            );
            return;
        }
        let ternary = gate_w.format == WeightFormat::TQ2_0;
        p.pipeline(if n == 1 && gate_w.q4g {
            &self.k.matmul_kq_q4g1
        } else if n == 1 && gate_w.format == WeightFormat::Q4_K {
            &self.k.matmul_kq_q4k1
        } else {
            self.gemv_for(gate_w.format)
        });
        p.set(gate_w, 0);
        p.set(up_w, 1);
        p.set(up_w, 2);
        p.set_b(input.f, 3);
        for i in 4..7 {
            p.set_b(out.f, i);
        }
        let fid = gate_w.fid();
        let tb = kquant_token_block(n);
        let gp = GemvParams {
            rows: [rows as u32, 0, 0],
            cols: cols as u32,
            n: n as u32,
            mode,
            paired: 1,
            formats: [fid; 3],
            interleave: ((cols / 32) % 32 != 0) as u32,
            expert_bytes: 0,
            token_block: tb,
            split: (rows * (n / tb as usize) < SPLIT_BELOW) as u32,
        };
        p.bytes(&gp, 7);
        p.set_b(input.f, 8);
        // Ternary and Q4_0: groups of (rows per simdgroup / 2) rows of both matrices, 2 simdgroups per threadgroup.
        if ternary {
            p.groups((rows.div_ceil(TERNARY_ROWS / 2) * n).div_ceil(2), 64);
        } else if gate_w.format == WeightFormat::Q4_0 {
            p.groups((rows.div_ceil(2) * n).div_ceil(2), 64);
        } else {
            p.groups(kquant_groups(rows * (n / tb as usize)), 128);
        }
    }

    /// `encode_matmul` storing the result.
    fn matmul(&self, p: &Pass, targets: &[Target], cols: usize, input: Act, n: usize) {
        self.encode_matmul(p, targets, cols, input, n, STORE, None, 0, false);
    }

    /// Multiplies up to three matrices (same column count) by the same `n`
    /// input rows, with `mode` applied to the result (`aux`, read at
    /// `aux_offset` bytes, is its other operand). Few rows: one fused gemv
    /// dispatch. Many: the tiled simdgroup-matrix multiply per matrix. The
    /// result's half copy is written when the target has one.
    fn encode_matmul(
        &self,
        p: &Pass,
        targets: &[Target],
        cols: usize,
        input: Act,
        n: usize,
        mode: u32,
        aux: Option<&Buffer>,
        aux_offset: usize,
        force_gemv: bool,
    ) {
        if self.tiled(n) && !force_gemv {
            for t in targets {
                // At most 8 tokens of a dense model: one 8-token tile.
                let mm8_format = match t.w.format {
                    _ if t.w.q4g => Some(10u32),
                    WeightFormat::Q4_0 => Some(0u32),
                    WeightFormat::Q4_K => Some(2u32),
                    WeightFormat::Q6_K => Some(3),
                    WeightFormat::Q4_1 => Some(4),
                    WeightFormat::Q8_0 => Some(6),
                    _ => None,
                };
                if let (Some(format), true) = (
                    mm8_format,
                    n <= SMALL_BATCH
                        && t.rows % 64 == 0
                        && (t.w.format != WeightFormat::Q4_0 || cols % 128 == 0)
                        && self.dense_small_tiles(),
                ) {
                    // (Q4_K and Q4_0 rows: each lane its own fragments, no staging)
                    let staged = !matches!(format, 0 | 2 | 10);
                    p.pipeline(match format {
                        0 => &self.k.matmul_mm8_q4_0,
                        2 => &self.k.matmul_mm8_q4k,
                        10 => &self.k.matmul_mm8_q4g,
                        _ => &self.k.matmul_mm8,
                    });
                    p.set(t.w, 0);
                    p.set_b(input.h, 1);
                    p.set_b(t.out.f, 2);
                    let mp = Mm8Params {
                        rows: t.rows as u32,
                        cols: cols as u32,
                        n: n as u32,
                        mode,
                        format,
                        write_half: t.out.h.is_some() as u32,
                    };
                    p.bytes(&mp, 3);
                    p.set_at(aux.or(t.out.f), aux_offset, 4);
                    p.set_b(t.out.h.or(input.h), 5);
                    if staged {
                        p.groups(t.rows / 64, 128);
                    } else {
                        // 32 rows a threadgroup of 4 simdgroups (MM8_BN, MM8_WK)
                        p.groups(t.rows / 32, 128);
                    }
                    continue;
                }
                // A small batch of a dense model: one grouped tile of n tokens (a 64-token
                // tile would do 64 tokens' work).
                let grouped = self.grouped_tiles[t.w.fid() as usize].as_deref();
                if let (Some(pipeline), true) = (
                    grouped.filter(|_| self.s.dense_tiles.is_some()),
                    n <= EXPERT_TILE as usize && t.rows % 64 == 0,
                ) {
                    p.pipeline(pipeline);
                    p.set(t.w, 0);
                    p.set_b(input.h, 1);
                    p.set_b(t.out.f, 2);
                    let mp = MatmulParams {
                        rows: t.rows as u32,
                        cols: cols as u32,
                        n: n as u32,
                        mode,
                        write_half: t.out.h.is_some() as u32,
                        expert_bytes: 0,
                        split: 0,
                        gather: 0,
                    };
                    p.bytes(&mp, 3);
                    p.set_at(aux.or(t.out.f), aux_offset, 4);
                    p.set_b(t.out.h.or(input.h), 5);
                    p.set_at(self.s.dense_tiles.as_deref(), n * 16, 6);
                    p.set_b(self.s.dense_tile_count.as_deref(), 7);
                    p.set_b(self.s.dense_tile_count.as_deref(), 8);
                    p.groups_2d(t.rows / 64, 1, 128);
                    continue;
                }
                p.pipeline(self.tile_for(t.w));
                p.set(t.w, 0);
                p.set_b(input.h, 1);
                p.set_b(t.out.f, 2);
                let mp = MatmulParams {
                    rows: t.rows as u32,
                    cols: cols as u32,
                    n: n as u32,
                    mode,
                    write_half: t.out.h.is_some() as u32,
                    expert_bytes: 0,
                    split: 0,
                    gather: 0,
                };
                p.bytes(&mp, 3);
                p.set_at(aux.or(t.out.f), aux_offset, 4);
                p.set_b(t.out.h.or(input.h), 5);
                p.groups_2d(t.rows / 64, n.div_ceil(64), 128);
            }
            return;
        }
        // One dispatch per kernel: the K-quant kernel takes a format per matrix
        // (a Q4_K_M file mixes Q4_K and Q6_K in a layer), the others one format.
        let format = targets[0].w.format;
        let mixed = targets.iter().any(|t| gemv_kind(t.w.format) != gemv_kind(format));
        if mixed {
            for t in targets {
                self.encode_matmul(p, std::slice::from_ref(t), cols, input, n, mode, aux, aux_offset, false);
            }
            return;
        }
        let ternary = format == WeightFormat::TQ2_0;
        let tb = kquant_token_block(n);
        if targets.len() == 1 && short_rows(format, cols) {
            let t = &targets[0];
            self.encode_short(
                p,
                t.w,
                t.rows,
                cols,
                input.f,
                n,
                t.out.f,
                mode,
                aux.or(t.out.f),
                aux_offset,
                tb,
                0,
                None,
            );
            return;
        }
        // One token and only Q8_0 matrices: matmul_q8 (a threadgroup per row pair).
        if n == 1 && targets.iter().all(|t| t.w.format == WeightFormat::Q8_0) && cols % 256 == 0 {
            self.encode_q8(p, targets, cols, input, mode, aux, aux_offset);
            return;
        }
        p.pipeline(if n == 1 && targets.iter().all(|t| t.w.q4g) {
            &self.k.matmul_kq_q4g1
        } else if n == 1 && targets.iter().all(|t| t.w.format == WeightFormat::Q4_K && !t.w.q4g) {
            &self.k.matmul_kq_q4k1
        } else {
            self.gemv_for(format)
        });
        let mut gp = GemvParams {
            rows: [0; 3],
            cols: cols as u32,
            n: n as u32,
            mode,
            paired: 0,
            formats: [0; 3],
            interleave: ((cols / 32) % 32 != 0) as u32,
            expert_bytes: 0,
            token_block: tb,
            split: 0,
        };
        let q4 = format == WeightFormat::Q4_0;
        // Row groups: TERNARY_ROWS for TQ2_0, 4 for Q4_0, pairs for the K-quants.
        let mut pairs = 0;
        for (i, t) in targets.iter().enumerate() {
            p.set(t.w, i);
            p.set_b(t.out.f, 4 + i);
            gp.rows[i] = t.rows as u32;
            gp.formats[i] = t.w.fid();
            pairs += if ternary {
                t.rows.div_ceil(TERNARY_ROWS)
            } else if q4 {
                t.rows.div_ceil(4)
            } else {
                t.rows.div_ceil(2)
            };
        }
        for i in targets.len()..3 {
            // unused slots: bind something valid
            p.set(targets[0].w, i);
            p.set_b(targets[0].out.f, 4 + i);
        }
        p.set_b(input.f, 3);
        gp.split = (!ternary && !q4 && pairs * (n / tb as usize) < SPLIT_BELOW) as u32;
        p.bytes(&gp, 7);
        p.set_at(aux.or(input.f), aux_offset, 8);
        if ternary || q4 {
            p.groups((pairs * n).div_ceil(2), 64);
        } else {
            p.groups(kquant_groups(pairs * (n / tb as usize)), 128);
        }
    }

    /// One token's gemv of up to three Q8_0 matrices on matmul_q8.
    fn encode_q8(
        &self,
        p: &Pass,
        targets: &[Target],
        cols: usize,
        input: Act,
        mode: u32,
        aux: Option<&Buffer>,
        aux_offset: usize,
    ) {
        p.pipeline(&self.k.matmul_q8);
        let mut gp = GemvParams {
            rows: [0; 3],
            cols: cols as u32,
            n: 1,
            mode,
            paired: 0,
            formats: [kquant_format_id(WeightFormat::Q8_0); 3],
            interleave: 0,
            expert_bytes: 0,
            token_block: 1,
            split: 0,
        };
        let mut pairs = 0;
        for (i, t) in targets.iter().enumerate() {
            p.set(t.w, i);
            p.set_b(t.out.f, 4 + i);
            gp.rows[i] = t.rows as u32;
            pairs += t.rows.div_ceil(2);
        }
        for i in targets.len()..3 {
            // unused slots: bind something valid
            p.set(targets[0].w, i);
            p.set_b(targets[0].out.f, 4 + i);
        }
        p.set_b(input.f, 3);
        p.bytes(&gp, 7);
        p.set_at(aux.or(input.f), aux_offset, 8);
        p.groups(pairs, 128);
    }

    /// One matrix's gemv on matmul_short: out (n x rows) = w x, the epilogue's operand
    /// aux (at aux_offset bytes); with expert_bytes, row t of x uses expert ids[t] (tb 1).
    fn encode_short(
        &self,
        p: &Pass,
        w: &Buf,
        rows: usize,
        cols: usize,
        input: Option<&Buffer>,
        n: usize,
        out: Option<&Buffer>,
        mode: u32,
        aux: Option<&Buffer>,
        aux_offset: usize,
        tb: u32,
        expert_bytes: u32,
        ids: Option<&Buffer>,
    ) {
        let fid = w.fid();
        let gp = GemvParams {
            rows: [rows as u32, 0, 0],
            cols: cols as u32,
            n: n as u32,
            mode,
            paired: 0,
            formats: [fid; 3],
            interleave: 0,
            expert_bytes,
            token_block: tb,
            split: 0,
        };
        p.pipeline(&self.k.matmul_short);
        p.set(w, 0);
        p.set_b(input, 3);
        p.set_b(out, 4);
        p.bytes(&gp, 7);
        p.set_at(aux, aux_offset, 8);
        p.set_b(ids.or(out), 9);
        let per = 32 / (cols / 32);
        p.groups((rows.div_ceil(per) * (n / tb as usize)).div_ceil(4), 128);
    }

    // ---- the forward pass ----

    /// A Gated DeltaNet layer's token mixer (Qwen3.5, Qwen4) for the batch, from
    /// normed (float, and half in a batch) to attended (float and half): the
    /// q|k|v, gate, alpha and beta projections; the conv (and the ring for the
    /// next batch); the per-head recurrence with its gated norm.
    fn encode_deltanet(&self, p: &mut Pass, l: usize, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let g = &self.layers[l];
        let embd = c.embedding_dim as usize;
        let qkv_dim = c.ssm_qkv_dim() as usize;
        let heads = c.ssm_v_heads as usize;
        let dim = c.ssm_state as usize;
        let normed_a = act(&s.normed, &s.normed_h);
        self.matmul(
            p,
            &[
                Target {
                    w: &g.ssm_qkv,
                    rows: qkv_dim,
                    out: act_f(&s.qkv_buf),
                },
                Target {
                    w: &g.ssm_gate,
                    rows: c.ssm_inner as usize,
                    out: act_f(&s.z_buf),
                },
            ],
            embd,
            normed_a,
            n,
        );
        if g.beta_alpha && self.tiled(n) {
            // A batch: beta's rows and alpha's as one tiled multiply, alpha's stored to alpha_buf.
            p.pipeline(&self.k.matmul_mm_q80);
            p.set(&g.ssm_beta, 0);
            p.set_b(normed_a.h, 1);
            p.set_b(s.beta_buf.as_deref(), 2);
            let mp = MatmulParams {
                rows: 2 * heads as u32,
                cols: embd as u32,
                n: n as u32,
                mode: STORE,
                write_half: 0,
                expert_bytes: 0,
                split: heads as u32,
                gather: 0,
            };
            p.bytes(&mp, 3);
            p.set_b(s.beta_buf.as_deref(), 4);
            p.set_b(s.alpha_buf.as_deref(), 5);
            p.groups_2d((2 * heads).div_ceil(64), n.div_ceil(64), 128);
        } else {
            self.encode_matmul(
                p,
                &[
                    Target {
                        w: &g.ssm_alpha,
                        rows: heads,
                        out: act_f(&s.alpha_buf),
                    },
                    Target {
                        w: &g.ssm_beta,
                        rows: heads,
                        out: act_f(&s.beta_buf),
                    },
                ],
                embd,
                normed_a,
                n,
                STORE,
                None,
                0,
                true, // 16 rows: no tile
            );
        }
        p.checkpoint("matmul");
        let snap_from = (n - n.min(SNAPSHOT_STEPS)) as u32;
        let cp = GdnConvParams {
            n: n as u32,
            dim: qkv_dim as u32,
            taps: c.ssm_conv,
            snap_first: snap_from,
        };
        p.pipeline(&self.k.gdn_conv);
        p.set_b(s.qkv_buf.as_deref(), 0);
        p.set(&g.ssm_conv_w, 1);
        p.set_b(g.ssm_ring.as_deref(), 2);
        p.set_b(s.qkv_conv.as_deref(), 3);
        p.bytes(&cp, 4);
        p.threads(n * qkv_dim);
        p.pipeline(&self.k.gdn_ring);
        p.set_b(s.qkv_buf.as_deref(), 0);
        p.set_b(g.ssm_ring.as_deref(), 1);
        p.set_b(g.ssm_ring_next.as_deref(), 2);
        p.set_b(g.ssm_ring_snap.as_deref(), 3);
        p.bytes(&cp, 4);
        p.threads((c.ssm_conv as usize - 1) * qkv_dim * (1 + n - snap_from as usize));
        let sp = GdnStepParams {
            n: n as u32,
            qkv_dim: qkv_dim as u32,
            inner: c.ssm_inner,
            heads: heads as u32,
            dim: dim as u32,
            k_off: (c.ssm_k_heads as usize * dim) as u32,
            v_off: (2 * c.ssm_k_heads as usize * dim) as u32,
            eps: c.rms_epsilon,
            q_scale: 1.0f32 / (dim as f32).sqrt(),
            k_heads: c.ssm_k_heads,
            sigmoid_gate: c.ssm_sigmoid_gate as u32,
            snap_first: snap_from,
            prepared: (n > SMALL_BATCH) as u32,
        };
        if dim == 128 {
            // Columns in parallel: for a batch q/k normalised and the gates computed first (a
            // few tokens: in the scan), the scan, the gated norm.
            if sp.prepared != 0 {
                p.pipeline(&self.k.gdn_prep);
                p.set_b(s.qkv_conv.as_deref(), 0);
                p.set_b(s.alpha_buf.as_deref(), 1);
                p.set_b(s.beta_buf.as_deref(), 2);
                p.set(&g.ssm_a, 3);
                p.set(&g.ssm_dt, 4);
                p.bytes(&sp, 5);
                p.groups(
                    (n * c.ssm_k_heads as usize * 2 + (n * heads).div_ceil(32)).div_ceil(4),
                    128,
                );
            }
            p.pipeline(&self.k.gdn_scan);
            p.set_b(s.qkv_conv.as_deref(), 0);
            p.set_b(s.alpha_buf.as_deref(), 1);
            p.set_b(s.beta_buf.as_deref(), 2);
            p.set_b(g.ssm_state.as_deref(), 3);
            p.set_b(g.ssm_state_snap.as_deref(), 4);
            p.set_b(s.attended.as_deref(), 5);
            p.bytes(&sp, 6);
            p.set(&g.ssm_a, 7);
            p.set(&g.ssm_dt, 8);
            p.groups(heads * dim / 4, 128);
            p.pipeline(&self.k.gdn_norm);
            p.set_b(s.attended.as_deref(), 0);
            p.set_b(s.attended_h.as_deref(), 1);
            p.set_b(s.z_buf.as_deref(), 2);
            p.set(&g.ssm_norm, 3);
            p.bytes(&sp, 4);
            p.groups(n * heads, dim);
            p.checkpoint("attention");
            return;
        }
        p.pipeline(&self.k.gdn_step);
        p.set_b(s.qkv_conv.as_deref(), 0);
        p.set_b(s.z_buf.as_deref(), 1);
        p.set_b(s.alpha_buf.as_deref(), 2);
        p.set_b(s.beta_buf.as_deref(), 3);
        p.set(&g.ssm_a, 4);
        p.set(&g.ssm_dt, 5);
        p.set(&g.ssm_norm, 6);
        p.set_b(g.ssm_state.as_deref(), 7);
        p.set_b(g.ssm_state_snap.as_deref(), 8);
        p.set_b(s.attended.as_deref(), 9);
        p.set_b(s.attended_h.as_deref(), 10);
        p.bytes(&sp, 11);
        p.groups_2d(heads, 1, dim);
        p.checkpoint("attention");
    }

    /// Qwen4's sparse attention indexer for attention layer l's batch (from
    /// normed): the raw keys into the layer's cache, the pooled keys of the
    /// blocks the batch completes, and, when a token of the batch sees more
    /// complete blocks than the budget, each such token's mask row. Returns the
    /// budget in blocks for the attention kernels, or 0 when the batch's
    /// attention is dense.
    fn encode_indexer(&self, p: &mut Pass, l: usize, n: usize) -> u32 {
        let c = &self.model.config;
        let s = &self.s;
        let g = &self.layers[l];
        if !g.index_k.is_some() {
            return 0;
        }
        let k4 = self.k4();
        let normed_a = act(&s.normed, &s.normed_h);
        let dim = c.indexer_dim as usize;
        let block = c.qsa_block as usize;
        let budget = (c.qsa_budget / c.qsa_block) as usize;
        let qp = QsaParams {
            n: n as u32,
            position0: self.position as u32,
            dim: c.indexer_dim,
            heads: c.indexer_heads,
            block: c.qsa_block,
            budget: budget as u32,
            rope_dim: (c.rope_dim_of() as usize).min(dim) as u32,
            mask_stride: self.mask_stride as u32,
            eps: c.rms_epsilon,
            rope_base: c.rope_base,
            scale: 1.0f32 / (dim as f32).sqrt(),
            mrope_first: self.mrope_first(),
            sections: c.rope_sections,
        };
        let rope_pos = s.rope_pos.as_deref().or(s.idx_k.as_deref()); // unused without an image
        self.matmul(
            p,
            &[Target {
                w: &g.index_k,
                rows: dim,
                out: act_f(&s.idx_k),
            }],
            c.embedding_dim as usize,
            normed_a,
            n,
        );
        p.pipeline(&k4.qsa_store);
        p.set_b(s.idx_k.as_deref(), 0);
        p.set_b(g.index_raw.as_deref(), 1);
        p.bytes(&qp, 2);
        p.dispatch(n * dim);
        let first_block = self.position / block;
        let end_block = (self.position + n) / block;
        if end_block > first_block {
            p.pipeline(&k4.qsa_pool);
            p.set_b(g.index_raw.as_deref(), 0);
            p.set_b(g.index_pooled.as_deref(), 1);
            p.set(&g.index_k_norm, 2);
            p.bytes(&qp, 3);
            p.set_b(rope_pos, 7);
            p.groups(end_block - first_block, dim);
        }
        if end_block <= budget {
            return 0; // no token of the batch sees more complete blocks than the budget
        }
        self.matmul(
            p,
            &[Target {
                w: &g.index_q,
                rows: c.indexer_heads as usize * dim,
                out: act_f(&s.idx_q),
            }],
            c.embedding_dim as usize,
            normed_a,
            n,
        );
        // The queries normalised and rotated in place, the blocks scored by many
        // threadgroups, then each token's selection.
        p.pipeline(&k4.qsa_qprep);
        p.set_b(s.idx_q.as_deref(), 0);
        p.set(&g.index_q_norm, 2);
        p.bytes(&qp, 5);
        p.set_b(rope_pos, 7);
        p.groups(n, 256);
        const SCORE_BLOCKS: usize = 64; // kQsaScoreBlocks
        let chunks = end_block.div_ceil(SCORE_BLOCKS) as u32;
        p.pipeline(&k4.qsa_score);
        p.set_b(s.idx_q.as_deref(), 0);
        p.set_b(g.index_pooled.as_deref(), 1);
        p.set_b(s.qsa_scores.as_deref(), 3);
        p.bytes(&qp, 5);
        p.bytes(&chunks, 6);
        p.groups(n * chunks as usize, 256);
        p.pipeline(&k4.qsa_select);
        p.set_b(s.qsa_scores.as_deref(), 3);
        p.set_b(s.qsa_mask.as_deref(), 4);
        p.bytes(&qp, 5);
        p.groups(n, 256);
        p.checkpoint("indexer");
        budget as u32
    }

    /// An attention layer's token mixer for the batch, from normed (float, and
    /// half in a batch) to attended (float, and half in a batch): the q, k, v
    /// projections, per-head norms, RoPE and the cache write, the attention, and
    /// BitNet's sub-norm or Qwen3.5's output gate.
    fn encode_attention(&self, p: &mut Pass, l: usize, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let g = &self.layers[l];
        let bitnet = c.architecture == Architecture::BitNet;
        let embd = c.embedding_dim as usize;
        let normed_a = act(&s.normed, &s.normed_h);
        let attended_a = act(&s.attended, &s.attended_h);
        let (q_a, k_a, v_a) = (act_f(&s.q), act_f(&s.k_stage), act_f(&s.v_stage));
        let head_dim = c.head_dim_of(l) as usize;
        let kv_head_count = c.kv_head_count_of(l) as usize;
        let qdim = c.head_count as usize * head_dim;
        let kvdim = kv_head_count * head_dim;
        let cache_layer = g.cache_offset;
        let cache_rows = g.cache_rows;
        let kind = if c.head_dim_of(l) == c.head_dim { 0 } else { 1 }; // attention pipelines by head size
        let (block_tokens_l, batched_head_blocks, batched_heads) = Self::batched_shape(c, l);
        if c.attention_gate {
            // Qwen3.5: the query projection's rows alternate a head's query and its gate.
            self.matmul(
                p,
                &[
                    Target {
                        w: &g.q,
                        rows: 2 * qdim,
                        out: act_f(&s.qgate),
                    },
                    Target {
                        w: &g.k,
                        rows: kvdim,
                        out: k_a,
                    },
                    Target {
                        w: &g.v,
                        rows: kvdim,
                        out: v_a,
                    },
                ],
                embd,
                normed_a,
                n,
            );
            let gp = GateParams {
                n: n as u32,
                heads: c.head_count,
                head_dim: head_dim as u32,
            };
            p.pipeline(&self.k.split_qgate);
            p.set_b(s.qgate.as_deref(), 0);
            p.set_b(s.q.as_deref(), 1);
            p.set_b(s.agate.as_deref(), 2);
            p.bytes(&gp, 3);
            p.threads(n * qdim);
        } else if g.own_kv {
            let qkv = [
                Target {
                    w: &g.q,
                    rows: qdim,
                    out: q_a,
                },
                Target {
                    w: &g.k,
                    rows: kvdim,
                    out: k_a,
                },
                Target {
                    w: &g.v,
                    rows: kvdim,
                    out: v_a,
                },
                // Muse Glimmer: the output gate's projection reads the same input.
                Target {
                    w: &g.attn_gate,
                    rows: qdim,
                    out: act_f(&s.agate),
                },
            ];
            // (a dispatch takes at most three matrices: the gate is its own)
            self.matmul(p, &qkv[..3], embd, normed_a, n);
            if c.gate_proj {
                self.matmul(p, &qkv[3..], embd, normed_a, n);
            }
        } else {
            self.matmul(
                p,
                &[Target {
                    w: &g.q,
                    rows: qdim,
                    out: q_a,
                }],
                embd,
                normed_a,
                n,
            );
        }
        p.checkpoint("matmul");

        p.pipeline(&self.k.rope);
        p.set_b(s.q.as_deref(), 0);
        p.set_b(s.k_stage.as_deref(), 1);
        p.set_b(s.v_stage.as_deref(), 2);
        // unused when has_qk_norm is 0
        p.set(if g.q_norm.is_some() { &g.q_norm } else { &g.attn_norm }, 3);
        p.set(if g.k_norm.is_some() { &g.k_norm } else { &g.attn_norm }, 4);
        p.set_at(s.k_cache.as_deref(), cache_layer, 5);
        p.set_at(s.v_cache.as_deref(), cache_layer, 6);
        let slides = c.layer_slides(l);
        // The per-frequency factors apply to the global layers only.
        let rp = RopeParams {
            n: n as u32,
            position0: self.position as u32,
            head_count: c.head_count,
            kv_head_count: kv_head_count as u32,
            head_dim: head_dim as u32,
            max_context: cache_rows as u32,
            eps: c.rms_epsilon,
            rope_base: if slides { c.rope_base_local } else { c.rope_base },
            rope_scale: if slides { 1.0 } else { c.rope_scale },
            has_qk_norm: g.q_norm.is_some() as u32,
            neox: c.rope_neox as u32,
            has_bias: g.q_bias.is_some() as u32,
            has_factors: (self.rope_factors.is_some() && !slides) as u32,
            has_kv: g.own_kv as u32,
            value_norm: c.value_norm as u32,
            rope_dim: if !c.layer_has_rope(l) {
                0
            } else if slides {
                head_dim as u32
            } else {
                (c.rope_dim_of() as usize).min(head_dim) as u32
            },
            attn_factor: c.rope_attn_factor,
            mrope_first: self.mrope_first(),
            sections: c.rope_sections,
        };
        p.bytes(&rp, 7);
        // unused when has_bias is 0
        p.set(if g.q_bias.is_some() { &g.q_bias } else { &g.attn_norm }, 8);
        p.set(if g.k_bias.is_some() { &g.k_bias } else { &g.attn_norm }, 9);
        p.set(if g.v_bias.is_some() { &g.v_bias } else { &g.attn_norm }, 10);
        p.set(
            if self.rope_factors.is_some() {
                &self.rope_factors
            } else {
                &g.attn_norm
            },
            11,
        );
        p.set_b(s.v_stage.as_deref(), 12);
        // unused without an image
        p.set_b(s.rope_pos.as_deref().or(s.v_stage.as_deref()), 13);
        p.groups(
            (n * (c.head_count as usize + if g.own_kv { kv_head_count } else { 0 })).div_ceil(4),
            128,
        );
        p.checkpoint("rope");

        // A small batch has too few (token, head) items to fill the GPU, so
        // the small kernel spreads each one's positions over splits of
        // SMALL_CHUNK that a second kernel merges. Batches use the tiled kernel.
        let visible = self.position + n;
        // A sliding layer: no token of the batch sees a position before its first
        // token's window start (8-aligned), so the small kernel's splits start there.
        let window = if slides { c.sliding_window as usize } else { 0 };
        let base = if window != 0 && self.position + 1 > window {
            (self.position + 1 - window) / 8 * 8
        } else {
            0
        };
        // Heads of 64 or 128 take attention_round for a drafted round (2 to 8 tokens, at
        // most 128 query rows a key/value head) or a prompt: it reads each key and value
        // row once a block of 128 query rows, where the batched kernel reads it once for 16
        // and the small one once a token and 8 heads (on the M4, Muse Glimmer's drafted
        // rounds at 14,721 tokens of context 22.9 ms of attention against 268 with the small
        // kernel; prompts of 4,046 tokens 3-37% faster than with the batched kernel). Other
        // heads of at most 128 take the batched kernel for a drafted round. Not with wider
        // heads (Gemma 3 and 4: slower with the batched kernel, 3-9%), sparse attention (the
        // small kernel walks each token's kept blocks) or --kv q8 (the other kernels would
        // widen the layer's whole cache). BRISK_ATTN_SMALL keeps the small kernel for a
        // drafted round and BRISK_ATTN_NO_ROUND the batched one for both, to compare.
        let drafted = (2..=SMALL_BATCH).contains(&n)
            && head_dim <= 128
            && c.qsa_block == 0
            && self.k.kv_widen.is_none()
            && !env_set("BRISK_ATTN_SMALL");
        let query_group = c.head_count as usize / kv_head_count;
        let round = n >= 2
            && matches!(head_dim, 64 | 128)
            && c.qsa_block == 0
            && self.k.kv_widen.is_none()
            && !env_set("BRISK_ATTN_SMALL")
            && !env_set("BRISK_ATTN_NO_ROUND")
            && (n > SMALL_BATCH || n * query_group <= 128);
        let small = n <= SMALL_BATCH && !drafted;
        // attention_round's tokens a threadgroup: 128 query rows (a drafted round is one block)
        let round_tokens = (128 / query_group).clamp(1, n);
        let (mut splits, mut chunk) = (1u32, self.max_context.div_ceil(8) as u32 * 8);
        if round {
            // Splits of at least 128 positions, enough of them for about 64 threadgroups,
            // as many as the partials have room for (one: the result written directly).
            let blocks = n.div_ceil(round_tokens);
            let span = visible - base;
            let room = (SMALL_BATCH * self.max_context.div_ceil(SMALL_CHUNK) / n).max(1);
            let want = 64usize.div_ceil(blocks * kv_head_count).min(room);
            let per = span.div_ceil(want).div_ceil(32) * 32;
            chunk = per.max(SMALL_CHUNK) as u32;
            splits = span.div_ceil(chunk as usize) as u32;
        }
        if small {
            splits = (visible - base).div_ceil(SMALL_CHUNK) as u32;
            chunk = SMALL_CHUNK as u32;
        }
        // BitNet normalises the attention output first, which rewrites the half copy.
        let group = c.head_count as usize / kv_head_count;
        // heads per small-kernel threadgroup
        let max_group = 8 / if head_dim > 256 {
            4
        } else if head_dim > 128 {
            2
        } else {
            1
        };
        let head_blocks = if small {
            group.div_ceil(max_group)
        } else {
            batched_head_blocks
        };
        let qsa_blocks = self.encode_indexer(p, l, n);
        // Sparse attention, a small batch: the kernel walks each token's kept blocks
        // (listed by qsa_list) and its incomplete block, rather than every position,
        // so its splits are bounded by the budget, not the context.
        let listed = small && qsa_blocks > 0 && !slides;
        if listed {
            let block = c.qsa_block as usize;
            let qp = QsaParams {
                n: n as u32,
                position0: self.position as u32,
                dim: c.indexer_dim,
                heads: c.indexer_heads,
                block: c.qsa_block,
                budget: qsa_blocks,
                rope_dim: 0,
                mask_stride: self.mask_stride as u32,
                eps: 0.0,
                rope_base: 0.0,
                scale: 0.0,
                mrope_first: 0,
                sections: [0; 4],
            };
            p.pipeline(&self.k4().qsa_list);
            p.set_b(s.qsa_mask.as_deref(), 4);
            p.bytes(&qp, 5);
            p.set_b(s.qsa_scores.as_deref(), 6);
            p.groups(n, 256);
            p.checkpoint("indexer");
            // A token's indices: at most the budget's blocks and an incomplete block.
            let most = (qsa_blocks as usize + 1) * block;
            splits = most.div_ceil(SMALL_CHUNK).min(visible.div_ceil(SMALL_CHUNK)) as u32;
        }
        let ap = AttentionParams {
            n: n as u32,
            position0: self.position as u32,
            head_count: c.head_count,
            kv_head_count: kv_head_count as u32,
            head_dim: head_dim as u32,
            max_context: cache_rows as u32,
            scale: if c.attention_scale != 0.0 {
                c.attention_scale
            } else {
                1.0f32 / (head_dim as f32).sqrt()
            },
            write_half: (self.tiled(n) && !bitnet) as u32,
            splits,
            chunk,
            block_tokens: if round { round_tokens } else { block_tokens_l } as u32,
            window: window as u32,
            head_blocks: head_blocks as u32,
            heads: batched_heads as u32,
            qsa_blocks,
            qsa_block: c.qsa_block,
            mask_stride: self.mask_stride as u32,
            span_end: if self.bidirectional && slides {
                (self.position + n) as u32
            } else {
                0
            },
            listed: listed as u32,
            base: base as u32,
            score_stride: self.score_stride as u32,
        };
        if round {
            p.pipeline(&self.k.attention_round[(head_dim == 128) as usize]);
            p.set_b(s.q.as_deref(), 0);
            p.set_at(s.k_cache.as_deref(), cache_layer, 1);
            p.set_at(s.v_cache.as_deref(), cache_layer, 2);
            p.set_b(s.partial.as_deref(), 3);
            p.bytes(&ap, 4);
            p.set_b(s.attended.as_deref(), 5);
            p.set_b(s.attended_h.as_deref().or(s.attended.as_deref()), 6);
            let sgs = (round_tokens * query_group).div_ceil(8);
            p.groups(n.div_ceil(round_tokens) * kv_head_count * splits as usize, 32 * sgs);
            p.checkpoint("attention_round");
        } else if small {
            p.pipeline(&self.k.attention_small_by_kind[kind]);
            p.set_b(s.q.as_deref(), 0);
            p.set_at(s.k_cache.as_deref(), cache_layer, 1);
            p.set_at(s.v_cache.as_deref(), cache_layer, 2);
            p.set_b(s.partial.as_deref(), 3);
            p.bytes(&ap, 4);
            p.set_b(s.qsa_mask.as_deref().or(s.partial.as_deref()), 5);
            p.set_b(s.qsa_scores.as_deref().or(s.partial.as_deref()), 6);
            p.groups(n * kv_head_count * head_blocks * splits as usize, 128);
            p.checkpoint("attention_small");
        } else {
            // --kv q8: the batched kernel reads halves, so the layer's rows up to the
            // batch's end (in blocks of 8, as the kernel reads them) are widened first.
            let (k_rows, v_rows, rows_at) = match &self.k.kv_widen {
                Some(widen) => {
                    let wp = KvWidenParams {
                        kv_heads: kv_head_count as u32,
                        max_context: cache_rows as u32,
                        head_dim: head_dim as u32,
                        end: (visible.div_ceil(8) * 8).min(cache_rows) as u32,
                    };
                    p.pipeline(widen);
                    p.set_at(s.k_cache.as_deref(), cache_layer, 0);
                    p.set_at(s.v_cache.as_deref(), cache_layer, 1);
                    p.set_b(s.k_wide.as_deref(), 2);
                    p.set_b(s.v_wide.as_deref(), 3);
                    p.bytes(&wp, 4);
                    p.groups((kv_head_count * wp.end as usize * head_dim / 4).div_ceil(256), 256);
                    p.checkpoint("kv_widen");
                    (s.k_wide.as_deref(), s.v_wide.as_deref(), 0)
                }
                None => (s.k_cache.as_deref(), s.v_cache.as_deref(), cache_layer),
            };
            // A threadgroup scores at most score_stride positions (SCORE_CHUNK, or a shorter
            // context's): a sliding layer's block spans its window and tokens (and a
            // bidirectional image's batch); a longer span is split, the splits' partial sums
            // merged below.
            let stride = self.score_stride;
            let fits = visible <= stride || (slides && window + n + 32 <= stride);
            let (bsplits, bchunk) = if fits {
                (1, chunk as usize)
            } else {
                (visible.div_ceil(stride), stride)
            };
            // Token chunks of at most ATTENTION_GROUPS threadgroups (or one token block's
            // splits), each reusing the scores buffer.
            let per_block = kv_head_count * head_blocks * bsplits;
            let chunk_tokens = 1.max(ATTENTION_GROUPS / per_block) * block_tokens_l;
            let mut t0 = 0;
            while t0 < n {
                let chunk_n = chunk_tokens.min(n - t0);
                let mut cp = ap;
                cp.n = chunk_n as u32;
                cp.position0 = (self.position + t0) as u32;
                cp.splits = bsplits as u32;
                cp.chunk = bchunk as u32;
                p.pipeline(&self.k.attention_by_kind[kind]);
                p.set_at(s.q.as_deref(), t0 * qdim * 4, 0);
                p.set_at(k_rows, rows_at, 1);
                p.set_at(v_rows, rows_at, 2);
                if bsplits > 1 {
                    p.set_b(s.partial.as_deref(), 3);
                } else {
                    p.set_at(s.attended.as_deref(), t0 * qdim * 4, 3);
                }
                p.set_b(s.scores.as_deref(), 4);
                p.bytes(&cp, 5);
                p.set_at(s.attended_h.as_deref(), t0 * qdim * 2, 6);
                if s.qsa_mask.is_some() {
                    p.set_at(s.qsa_mask.as_deref(), t0 * self.mask_stride, 7);
                } else {
                    p.set_b(s.scores.as_deref(), 7);
                }
                p.groups(chunk_n.div_ceil(block_tokens_l) * per_block, 128);
                if bsplits > 1 {
                    p.pipeline(&self.k.attention_combine);
                    p.set_b(s.partial.as_deref(), 0);
                    p.set_at(s.attended.as_deref(), t0 * qdim * 4, 1);
                    p.bytes(&cp, 2);
                    p.set_at(s.attended_h.as_deref(), t0 * qdim * 2, 3);
                    p.groups((chunk_n * c.head_count as usize).div_ceil(4), 128);
                }
                t0 += chunk_tokens;
            }
        }
        if small || (round && splits > 1) {
            p.pipeline(&self.k.attention_combine);
            p.set_b(s.partial.as_deref(), 0);
            p.set_b(s.attended.as_deref(), 1);
            p.bytes(&ap, 2);
            p.set_b(s.attended_h.as_deref(), 3);
            p.groups((n * c.head_count as usize).div_ceil(4), 128);
        }
        p.checkpoint("attention_out");

        if bitnet {
            self.norm(p, s.attended.as_deref().unwrap(), &g.attn_sub_norm, attended_a, n, qdim);
        }
        if c.attention_gate || c.gate_proj {
            let count = (n * qdim) as u32;
            p.pipeline(&self.k.sigmoid_mul);
            p.set_b(s.attended.as_deref(), 0);
            p.set_b(s.agate.as_deref(), 1);
            p.set_b(s.attended_h.as_deref(), 2);
            p.bytes(&count, 3);
            p.threads(n * qdim);
        }
    }

    // ---- Qwen4 ----

    fn hc_params(&self, n: usize) -> HcParams {
        let c = &self.model.config;
        HcParams {
            n: n as u32,
            dim: c.embedding_dim,
            streams: c.hc_count,
            first: 0,
            eps: c.rms_epsilon,
            inv: 1.0f32 / c.hc_count as f32,
        }
    }

    /// A hyper-connection mixer over the batch's streams (hidden) into normed,
    /// float and half; the inject values go to hc_inject when the mixer has
    /// them. With `last_only` the merged output is the last token's, in row 0.
    fn encode_mixer(&self, p: &Pass, m: &Mixer, n: usize, last_only: bool) {
        let c = &self.model.config;
        let s = &self.s;
        let k4 = self.k4();
        let streams = c.hc_count as usize;
        let residual = c.residual_dim() as usize;
        let rank = c.hc_rank as usize;
        let xn = act(&s.hc_xn, &s.hc_xn_h);
        let mut hp = self.hc_params(n);
        p.pipeline(&k4.hc_norm);
        p.set_b(s.hidden.as_deref(), 0);
        p.set(&m.norm, 1);
        p.set_b(s.hc_xn.as_deref(), 2);
        p.set_b(s.hc_xn_h.as_deref(), 3);
        p.bytes(&hp, 4);
        p.groups(n * streams, 256);
        let low = Target {
            w: &m.down,
            rows: rank,
            out: act_f(&s.hc_low),
        };
        let inject = Target {
            w: &m.inject,
            rows: streams,
            out: act_f(&s.hc_inject),
        };
        if m.inject.is_some() && !self.tiled(n) {
            // a few tokens: down and inject in one gemv dispatch
            self.matmul(p, &[low, inject], residual, xn, n);
        } else if m.fused {
            // A batch: down and inject as one tiled multiply, the inject rows (a
            // last partial row tile, as good as free beside the down rows' few
            // tiles) stored to hc_inject.
            let rows = rank + streams;
            p.pipeline(&self.k.matmul_mm_q80);
            p.set(&m.down, 0);
            p.set_b(xn.h, 1);
            p.set_b(s.hc_low.as_deref(), 2);
            let mp = MatmulParams {
                rows: rows as u32,
                cols: residual as u32,
                n: n as u32,
                mode: STORE,
                write_half: 0,
                expert_bytes: 0,
                split: rank as u32,
                gather: 0,
            };
            p.bytes(&mp, 3);
            p.set_b(s.hc_low.as_deref(), 4);
            p.set_b(s.hc_inject.as_deref(), 5);
            p.groups_2d(rows.div_ceil(64), n.div_ceil(64), 128);
        } else {
            self.matmul(p, &[low], residual, xn, n);
            if m.inject.is_some() {
                // a few rows: the gemv
                self.encode_matmul(p, &[inject], residual, xn, n, STORE, None, 0, true);
            }
        }
        hp.dim = rank as u32;
        p.pipeline(&k4.hc_low);
        p.set_b(s.hc_low.as_deref(), 0);
        p.set_b(s.hc_low_h.as_deref(), 1);
        p.bytes(&hp, 2);
        p.dispatch(n * rank);
        self.matmul(
            p,
            &[Target {
                w: &m.up,
                rows: residual,
                out: act_f(&s.hc_gate),
            }],
            rank,
            act(&s.hc_low, &s.hc_low_h),
            n,
        );
        let mut hp = self.hc_params(if last_only { 1 } else { n });
        hp.first = if last_only { (n - 1) as u32 } else { 0 };
        p.pipeline(&k4.hc_merge);
        p.set_b(s.hc_xn.as_deref(), 0);
        p.set_b(s.hc_gate.as_deref(), 1);
        p.set_b(s.normed.as_deref(), 2);
        p.set_b(s.normed_h.as_deref(), 3);
        p.bytes(&hp, 4);
        p.dispatch(if last_only { 1 } else { n } * c.embedding_dim as usize);
    }

    /// Every stream of hidden += 2 sigmoid(inject / streams) * proj.
    fn encode_combine(&self, p: &Pass, n: usize) {
        let s = &self.s;
        p.pipeline(&self.k4().hc_combine);
        p.set_b(s.hidden.as_deref(), 0);
        p.set_b(s.hc_inject.as_deref(), 1);
        p.set_b(s.proj.as_deref(), 2);
        p.bytes(&self.hc_params(n), 3);
        p.dispatch(n * self.model.config.residual_dim() as usize);
    }

    /// Gemma 4's routed experts for the batch (`ModelConfig::gemma_moe`), from x (the
    /// attention's residual), added to the dense MLP's output in proj, both post-normed:
    /// the router (its input scale in its rows) reads rms_norm(x); the assignments are
    /// grouped by expert for the grouped tile, which takes them for any batch, a single
    /// token's too; the experts read rms_norm(x, moe_pre_norm) in place by token.
    fn encode_gemma_moe(&self, p: &Pass, g: &Layer, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let k4 = self.k4();
        let embd = c.embedding_dim as usize;
        let eff = c.expert_ff as usize;
        let n_assign = n * c.expert_used as usize;
        let x = s.x.as_deref().expect("the residual");
        let ones = Buf {
            buffer: s.ones.clone(),
            offset: 0,
            format: WeightFormat::Q4_0,
            q4g: false,
        };
        let xn = act(&s.moe_xn, &s.moe_xn_h);
        // A few tokens take the per-row gemv (matmul_q4_0 or matmul_k), reading the
        // assignments in their own order: moe_route lays them out directly.
        let direct = !self.tiled(n);
        let mp = MoeParams {
            n: n as u32,
            experts: c.expert_count,
            used: c.expert_used,
            dim: c.embedding_dim,
            tile: EXPERT_TILE,
            direct: direct as u32,
        };
        self.norm(p, x, &ones, xn, n, embd);
        self.matmul(
            p,
            &[Target {
                w: &g.router,
                rows: c.expert_count as usize,
                out: act_f(&s.router_out),
            }],
            embd,
            xn,
            n,
        );
        if direct {
            // The experts' input, which moe_route copies into each assignment's row.
            self.norm(p, x, &g.moe_pre_norm, act_f(&s.moe_xn), n, embd);
        }
        p.pipeline(&k4.moe_route);
        p.set_b(s.router_out.as_deref(), 0);
        p.set_b(s.moe_xn.as_deref(), 1);
        p.set(&ones, 2); // no shared expert gate: its scale is computed and unused
        p.set_b(s.moe_choice.as_deref(), 3);
        p.set_b(s.moe_weight.as_deref(), 4);
        p.set_b(s.moe_shared.as_deref(), 5);
        p.bytes(&mp, 6);
        p.set_b(s.moe_expert.as_deref(), 7);
        p.set_b(s.moe_aweight.as_deref(), 8);
        p.set_b(s.moe_slot.as_deref(), 9);
        p.set_b(s.moe_x.as_deref(), 10);
        p.groups(n, 256);
        if direct {
            self.encode_gemma_experts_gemv(p, g, n);
            self.encode_gemma_combine(p, g, &mp, n);
            return;
        }
        p.pipeline(&k4.moe_count);
        p.set_b(s.moe_choice.as_deref(), 0);
        p.set_b(s.moe_counts.as_deref(), 1);
        p.bytes(&mp, 2);
        p.groups(c.expert_count as usize, 256);
        p.pipeline(&k4.moe_place);
        p.set_b(s.moe_choice.as_deref(), 0);
        p.set_b(s.moe_weight.as_deref(), 1);
        p.set_b(s.moe_token.as_deref(), 2);
        p.set_b(s.moe_aweight.as_deref(), 3);
        p.set_b(s.moe_slot.as_deref(), 4);
        p.set_b(s.moe_expert.as_deref(), 5);
        p.set_b(s.moe_tiles.as_deref(), 6);
        p.set_b(s.moe_tile_count.as_deref(), 7);
        p.bytes(&mp, 8);
        p.set_b(s.moe_counts.as_deref(), 9);
        p.groups(c.expert_count as usize, 256);
        // The experts' input (its half copy for the grouped tile whatever the batch).
        self.encode_norm_halves(p, x, &g.moe_pre_norm, xn, n, embd, 0, 0, true);
        let max_tiles = n_assign.div_ceil(EXPERT_TILE as usize) + (c.expert_count as usize).min(n_assign);
        // One grouped multiply: weights w (rows of each expert, `stride` bytes apart), input
        // `input` (by token with `gather`), out (and its half copy), the epilogue's aux.
        let tile = |w: &Buf,
                    stride: u32,
                    rows: usize,
                    cols: usize,
                    input: Act,
                    gather: bool,
                    mode: u32,
                    out: Act,
                    aux: Option<&Buffer>| {
            let pipeline = self.grouped_tiles[kquant_format_id(w.format) as usize]
                .as_deref()
                .expect("the grouped tile, built with the session");
            p.pipeline(pipeline);
            p.set(w, 0);
            p.set_b(input.h, 1);
            p.set_b(out.f, 2);
            let mp = MatmulParams {
                rows: rows as u32,
                cols: cols as u32,
                n: n_assign as u32,
                mode,
                write_half: out.h.is_some() as u32,
                expert_bytes: stride,
                split: 0,
                gather: gather as u32,
            };
            p.bytes(&mp, 3);
            p.set_b(aux.or(out.f), 4);
            p.set_b(out.h.or(input.h), 5);
            p.set_b(s.moe_tiles.as_deref(), 6);
            p.set_b(s.moe_tile_count.as_deref(), 7);
            p.set_b(s.moe_token.as_deref(), 8);
            p.groups_2d(rows / 64, max_tiles, 128);
        };
        // up (the second half of each expert's gate|up rows), then gelu(gate) * up in place.
        let up_rows = Buf {
            offset: g.gate_up_exps.offset + eff * w_row_bytes(g.gate_up_exps.format, embd),
            ..g.gate_up_exps.clone()
        };
        let up_out = act_f(&s.moe_gate);
        tile(&up_rows, g.gate_up_stride, eff, embd, xn, true, STORE, up_out, None);
        let act_out = act(&s.moe_gate, &s.moe_gate_h);
        tile(
            &g.gate_up_exps,
            g.gate_up_stride,
            eff,
            embd,
            xn,
            true,
            MUL_GELU,
            act_out,
            s.moe_gate.as_deref(),
        );
        tile(
            &g.down_exps,
            g.down_stride,
            embd,
            eff,
            act_out,
            false,
            STORE,
            act_f(&s.moe_out),
            None,
        );
        self.encode_gemma_combine(p, g, &mp, n);
    }

    /// A few tokens' Gemma 4 experts on the per-row gemv (matmul_q4_0 for Q4_0, else
    /// matmul_k; each assignment row picking its expert): gelu(gate) * up from the fused rows in one
    /// paired dispatch, then down, from moe_route's direct layout (moe_x, moe_expert).
    fn encode_gemma_experts_gemv(&self, p: &Pass, g: &Layer, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let embd = c.embedding_dim as usize;
        let eff = c.expert_ff as usize;
        let n_assign = n * c.expert_used as usize;
        let fid = kquant_format_id(g.gate_up_exps.format);
        let up_rows = Buf {
            offset: g.gate_up_exps.offset + eff * w_row_bytes(g.gate_up_exps.format, embd),
            ..g.gate_up_exps.clone()
        };
        #[allow(clippy::too_many_arguments)]
        let gemv = |w0: &Buf,
                    w1: &Buf,
                    stride: u32,
                    rows: usize,
                    cols: usize,
                    input: Option<&Buffer>,
                    out: Option<&Buffer>,
                    paired: bool| {
            // Q4_0: matmul_q4_0 (4 rows a simdgroup, 2 of each when paired); else matmul_k.
            let q4 = w0.format == WeightFormat::Q4_0;
            p.pipeline(if q4 { &self.k.matmul } else { &self.k.matmul_kq });
            p.set(w0, 0);
            p.set(w1, 1);
            p.set(w0, 2);
            p.set_b(input, 3);
            for i in 4..7 {
                p.set_b(out, i);
            }
            let gp = GemvParams {
                rows: [rows as u32, 0, 0],
                cols: cols as u32,
                n: n_assign as u32,
                mode: if paired { GELU_MUL } else { STORE },
                paired: paired as u32,
                formats: [fid; 3],
                interleave: 0,
                expert_bytes: stride,
                token_block: 0,
                split: 0,
            };
            p.bytes(&gp, 7);
            p.set_b(input, 8);
            p.set_b(s.moe_expert.as_deref(), 9);
            if q4 {
                let groups = if paired { rows.div_ceil(2) } else { rows.div_ceil(4) };
                p.groups((groups * n_assign).div_ceil(2), 64);
            } else {
                let pairs = if paired { rows } else { rows.div_ceil(2) };
                p.groups((pairs * n_assign).div_ceil(4), 128);
            }
        };
        gemv(
            &g.gate_up_exps,
            &up_rows,
            g.gate_up_stride,
            eff,
            embd,
            s.moe_x.as_deref(),
            s.moe_gate.as_deref(),
            true,
        );
        gemv(
            &g.down_exps,
            &g.down_exps,
            g.down_stride,
            embd,
            eff,
            s.moe_gate.as_deref(),
            s.moe_out.as_deref(),
            false,
        );
    }

    /// Gemma 4's routed experts' weighted sum, post-normed, added to the MLP's in proj.
    fn encode_gemma_combine(&self, p: &Pass, g: &Layer, mp: &MoeParams, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        p.pipeline(&self.k4().gemma_moe_combine);
        p.set_b(s.proj.as_deref(), 0);
        p.set_b(s.moe_out.as_deref(), 1);
        p.set_b(s.moe_slot.as_deref(), 2);
        p.set_b(s.moe_aweight.as_deref(), 3);
        p.set_b(s.moe_expert.as_deref(), 4);
        p.set(&g.expert_scale, 5);
        p.set(&g.mlp_post_norm, 6);
        p.set(&g.moe_post_norm, 7);
        p.bytes(mp, 8);
        p.bytes(&c.rms_epsilon, 9);
        p.groups(n, 256);
    }

    /// A multiply by one matrix of each assignment's expert (a stack `stride`
    /// bytes apart), the n_assign rows of `in` sorted by expert (moe_place's
    /// order). With `up`, w is the gate stack and the result is silu(gate) *
    /// up. Few rows: the gemv, each row picking its expert; a batch: the
    /// grouped tile over moe_place's tiles. With `rows_of` (a batch only), the
    /// tile reads assignment t's input as row rows_of[t] of `input` (its token's).
    #[allow(clippy::too_many_arguments)]
    fn encode_experts(
        &self,
        p: &Pass,
        w: &Buf,
        stride: u32,
        up: Option<(&Buf, u32)>,
        rows: usize,
        cols: usize,
        input: Act,
        rows_of: Option<&Buffer>,
        n_tokens: usize,
        out: Act,
    ) {
        let c = &self.model.config;
        let s = &self.s;
        let n_assign = n_tokens * c.expert_used as usize;
        if self.tiled(n_tokens) {
            // moe_place's tiles: at most EXPERT_TILE rows of one expert each.
            let max_tiles = n_assign.div_ceil(EXPERT_TILE as usize) + (c.expert_count as usize).min(n_assign);
            let tile = |m: &Buf, m_stride: u32, mode: u32, o: Act| {
                let pipeline = self.grouped_tiles[kquant_format_id(m.format) as usize]
                    .as_deref()
                    .expect("the grouped tile, built with the session");
                p.pipeline(pipeline);
                p.set(m, 0);
                p.set_b(input.h, 1);
                p.set_b(o.f, 2);
                let mp = MatmulParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    n: n_assign as u32,
                    mode,
                    write_half: o.h.is_some() as u32,
                    expert_bytes: m_stride,
                    split: 0,
                    gather: rows_of.is_some() as u32,
                };
                p.bytes(&mp, 3);
                p.set_b(out.f, 4); // the epilogue's operand: the gate's result
                p.set_b(o.h.or(input.h), 5);
                p.set_b(s.moe_tiles.as_deref(), 6);
                p.set_b(s.moe_tile_count.as_deref(), 7);
                p.set_b(rows_of.or(s.moe_tiles.as_deref()), 8);
                p.groups_2d(rows / 64, max_tiles, 128);
            };
            match up {
                Some((up_w, up_stride)) => {
                    tile(w, stride, STORE, Act { f: out.f, h: None });
                    tile(up_w, up_stride, SILU_MUL, out);
                }
                None => tile(w, stride, STORE, out),
            }
            return;
        }
        if up.is_none() && short_rows(w.format, cols) {
            self.encode_short(
                p,
                w,
                rows,
                cols,
                input.f,
                n_assign,
                out.f,
                STORE,
                out.f,
                0,
                1,
                stride,
                s.moe_expert.as_deref(),
            );
            return;
        }
        p.pipeline(&self.k.matmul_kq);
        p.set(w, 0);
        p.set(up.map_or(w, |u| u.0), 1);
        p.set(w, 2);
        p.set_b(input.f, 3);
        for i in 4..7 {
            p.set_b(out.f, i);
        }
        // (The gate and up stacks' formats and strides are equal: `map_qwen4` checks.)
        let fid = kquant_format_id(w.format);
        let gp = GemvParams {
            rows: [rows as u32, 0, 0],
            cols: cols as u32,
            n: n_assign as u32,
            mode: if up.is_some() { SILU_MUL } else { STORE },
            paired: up.is_some() as u32,
            formats: [fid; 3],
            interleave: 0,
            expert_bytes: stride,
            token_block: 0,
            split: 0,
        };
        p.bytes(&gp, 7);
        p.set_b(input.f, 8);
        p.set_b(s.moe_expert.as_deref(), 9);
        let pairs = if up.is_some() { rows } else { rows.div_ceil(2) };
        p.groups((pairs * n_assign).div_ceil(4), 128);
    }

    /// The MoE for the batch, normed to proj: routing, the assignments grouped
    /// by expert, the experts' SwiGLUs, the shared expert, the weighted sum.
    fn encode_moe(&self, p: &mut Pass, g: &Layer, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let k4 = self.k4();
        let embd = c.embedding_dim as usize;
        let normed_a = act(&s.normed, &s.normed_h);
        let gate_a = act(&s.gate, &s.gate_h);
        // A few tokens take the per-row gemv, which reads the assignments in their own order:
        // moe_route lays them out directly, with no sort or gather.
        let direct = !self.tiled(n);
        let mp = MoeParams {
            n: n as u32,
            experts: c.expert_count,
            used: c.expert_used,
            dim: c.embedding_dim,
            tile: EXPERT_TILE,
            direct: direct as u32,
        };
        self.matmul(
            p,
            &[Target {
                w: &g.router,
                rows: c.expert_count as usize,
                out: act_f(&s.router_out),
            }],
            embd,
            normed_a,
            n,
        );
        p.pipeline(&k4.moe_route);
        p.set_b(s.router_out.as_deref(), 0);
        p.set_b(s.normed.as_deref(), 1);
        p.set(&g.shared_w, 2);
        p.set_b(s.moe_choice.as_deref(), 3);
        p.set_b(s.moe_weight.as_deref(), 4);
        p.set_b(s.moe_shared.as_deref(), 5);
        p.bytes(&mp, 6);
        p.set_b(s.moe_expert.as_deref(), 7);
        p.set_b(s.moe_aweight.as_deref(), 8);
        p.set_b(s.moe_slot.as_deref(), 9);
        p.set_b(s.moe_x.as_deref(), 10);
        p.groups(n, 256);
        if !direct {
            // Grouped by expert: a threadgroup per expert counts, then places.
            p.pipeline(&k4.moe_count);
            p.set_b(s.moe_choice.as_deref(), 0);
            p.set_b(s.moe_counts.as_deref(), 1);
            p.bytes(&mp, 2);
            p.groups(c.expert_count as usize, 256);
            p.pipeline(&k4.moe_place);
            p.set_b(s.moe_choice.as_deref(), 0);
            p.set_b(s.moe_weight.as_deref(), 1);
            p.set_b(s.moe_token.as_deref(), 2);
            p.set_b(s.moe_aweight.as_deref(), 3);
            p.set_b(s.moe_slot.as_deref(), 4);
            p.set_b(s.moe_expert.as_deref(), 5);
            p.set_b(s.moe_tiles.as_deref(), 6);
            p.set_b(s.moe_tile_count.as_deref(), 7);
            p.bytes(&mp, 8);
            p.set_b(s.moe_counts.as_deref(), 9);
            p.groups(c.expert_count as usize, 256);
        }
        p.checkpoint("moe_route");
        self.encode_experts(
            p,
            &g.gate_exps,
            g.gate_stride,
            Some((&g.up_exps, g.up_stride)),
            c.expert_ff as usize,
            embd,
            // A batch's tile reads each assignment's token row in place (no gather).
            if direct { act_f(&s.moe_x) } else { normed_a },
            if direct { None } else { s.moe_token.as_deref() },
            n,
            act(&s.moe_gate, &s.moe_gate_h),
        );
        self.encode_experts(
            p,
            &g.down_exps,
            g.down_stride,
            None,
            embd,
            c.expert_ff as usize,
            act(&s.moe_gate, &s.moe_gate_h),
            None,
            n,
            act_f(&s.moe_out),
        );
        p.checkpoint("moe_experts");
        self.encode_gated(
            p,
            &g.gate,
            &g.up,
            c.shared_ff as usize,
            embd,
            normed_a,
            n,
            SILU_MUL,
            gate_a,
        );
        self.matmul(
            p,
            &[Target {
                w: &g.down,
                rows: embd,
                out: act_f(&s.proj),
            }],
            c.shared_ff as usize,
            gate_a,
            n,
        );
        p.pipeline(&k4.moe_combine);
        p.set_b(s.proj.as_deref(), 0);
        p.set_b(s.moe_shared.as_deref(), 1);
        p.set_b(s.moe_slot.as_deref(), 2);
        p.set_b(s.moe_aweight.as_deref(), 3);
        p.set_b(s.moe_out.as_deref(), 4);
        p.bytes(&mp, 5);
        p.dispatch(n * embd);
        p.checkpoint("moe_shared");
    }

    /// The n-gram embedding's rows for the batch, looked up on the CPU into
    /// ng_emb (float and half): per token, each n-gram of the token and the ones
    /// before it (cut at an EOS or the sequence start, which read as EOS) hashes
    /// to one table row per head of its order, as the CPU session's forward_ngram does.
    fn ngram_rows(&self, n: usize) {
        let c = &self.model.config;
        let model = &*self.model;
        let embd = c.embedding_dim as usize;
        let dim = c.ngram_dim as usize;
        let size = c.ngram_size as usize;
        let heads = c.ngram_heads as usize;
        let per_gram = heads / (size - 1);
        let eos = c.ngram_eos as i64 as u64;
        let out = Shared(contents::<f32>(&self.s.ng_emb));
        let out_h = Shared(contents::<u16>(&self.s.ng_emb_h));
        let history = &self.token_history;
        let position = self.position;
        // Row h of token t (task t * heads + h).
        let lookup = |task: usize| {
            let (t, head) = (task / heads, task % heads);
            let pos = position + t;
            let mut context = [0u64; 8];
            context[0] = history[pos] as i64 as u64;
            let mut cut = false;
            for s in 1..size {
                let missing = cut || pos < s || history[pos - s] < 0;
                cut = missing || history[pos - s] as i64 as u64 == eos;
                context[s] = if cut { eos } else { history[pos - s] as i64 as u64 };
            }
            for g in 2..=size {
                let mut mixed = context[0].wrapping_mul(c.ngram_multipliers[0]);
                for j in 1..g {
                    mixed ^= context[j].wrapping_mul(c.ngram_multipliers[j]);
                }
                for slot in 0..per_gram {
                    let h = (g - 2) * per_gram + slot;
                    if h != head {
                        continue;
                    }
                    let row = (mixed % c.ngram_vocab[h]).wrapping_add(c.ngram_offsets[h]) as usize;
                    // SAFETY: the row is within the table (the loader checked the vocabularies and
                    // offsets against it); token t's head h slice of the rows is this task's alone.
                    unsafe {
                        let o = out.get().add(t * embd + h * dim);
                        quant::dequantize_iq4_nl(model.ngram_row(row).cast::<BlockQ4_0>(), o, dim);
                        for i in 0..dim {
                            *out_h.get().add(t * embd + h * dim + i) = float_to_half(*o.add(i));
                        }
                    }
                }
            }
        };
        // The rows are scattered over a table larger than the page cache holds, so most
        // reads fault from disk: many threads keep many reads in flight (one thread waited
        // about 0.2 ms a row, 1.6 s for a 512-token batch). A task is one row of one token.
        const THREADS: usize = 32;
        let tasks = n * heads;
        let workers = THREADS.min(tasks);
        std::thread::scope(|scope| {
            for w in 0..workers {
                let lookup = &lookup;
                scope.spawn(move || {
                    let mut task = w;
                    while task < tasks {
                        lookup(task);
                        task += workers;
                    }
                });
            }
        });
    }

    /// The n-gram hash embedding (its rows already in ng_emb), added to every stream of hidden.
    fn encode_ngram(&self, p: &mut Pass, g: &Layer, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let k4 = self.k4();
        let embd = c.embedding_dim as usize;
        let residual = c.residual_dim() as usize;
        let streams = c.hc_count as usize;
        self.matmul(
            p,
            &[
                Target {
                    w: &g.ngram_key,
                    rows: residual,
                    out: act_f(&s.ng_key),
                },
                Target {
                    w: &g.ngram_value,
                    rows: embd,
                    out: act_f(&s.ng_value),
                },
            ],
            embd,
            act(&s.ng_emb, &s.ng_emb_h),
            n,
        );
        let mut hp = self.hc_params(n);
        hp.inv = 1.0f32 / (embd as f32).sqrt();
        p.pipeline(&k4.ngram_gate);
        p.set_b(s.ng_key.as_deref(), 0);
        p.set_b(s.hidden.as_deref(), 1);
        p.set_b(s.ng_value.as_deref(), 2);
        p.set(&g.ngram_norm_key, 3);
        p.set(&g.ngram_norm_query, 4);
        p.set(&g.ngram_norm_conv, 5);
        p.set_b(s.ng_gated.as_deref(), 6);
        p.set_b(s.ng_conv_in.as_deref(), 7);
        p.bytes(&hp, 8);
        p.groups(n * streams, 256);
        let cp = NgramConvParams {
            n: n as u32,
            dim: residual as u32,
            taps: c.ngram_conv,
            spacing: c.ngram_size,
        };
        p.pipeline(&k4.ngram_conv);
        p.set_b(s.hidden.as_deref(), 0);
        p.set_b(s.ng_gated.as_deref(), 1);
        p.set_b(s.ng_conv_in.as_deref(), 2);
        p.set_b(s.ng_ring.as_deref(), 3);
        p.set(&g.ngram_conv, 4);
        p.bytes(&cp, 5);
        p.dispatch(n * residual);
        // The ring for the next batch and the snapshot from before the last token.
        let keep = (c.ngram_conv as usize - 1) * c.ngram_size as usize;
        let snap_from = (n - n.min(SNAPSHOT_STEPS)) as u32;
        let rp = GdnConvParams {
            n: n as u32,
            dim: residual as u32,
            taps: (keep + 1) as u32,
            snap_first: snap_from,
        };
        p.pipeline(&self.k.gdn_ring);
        p.set_b(s.ng_conv_in.as_deref(), 0);
        p.set_b(s.ng_ring.as_deref(), 1);
        p.set_b(s.ng_ring_next.as_deref(), 2);
        p.set_b(s.ng_ring_snap.as_deref(), 3);
        p.bytes(&rp, 4);
        p.dispatch(keep * residual * (1 + n - snap_from as usize));
        p.checkpoint("ngram");
    }

    fn encode_qwen4_layer(&self, p: &mut Pass, l: usize, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let g = &self.layers[l];
        let embd = c.embedding_dim as usize;
        if c.has_ngram() && l == c.ngram_layer as usize {
            self.encode_ngram(p, g, n);
        }
        self.encode_mixer(p, &g.hc_attn, n, false);
        p.checkpoint("mixer");
        let attended_a = act(&s.attended, &s.attended_h);
        let proj = act_f(&s.proj);
        if g.ssm_state.is_some() {
            self.encode_deltanet(p, l, n);
            self.matmul(
                p,
                &[Target {
                    w: &g.ssm_out,
                    rows: embd,
                    out: proj,
                }],
                c.ssm_inner as usize,
                attended_a,
                n,
            );
        } else {
            self.encode_attention(p, l, n);
            self.matmul(
                p,
                &[Target {
                    w: &g.o,
                    rows: embd,
                    out: proj,
                }],
                c.head_count as usize * c.head_dim as usize,
                attended_a,
                n,
            );
        }
        p.checkpoint("matmul_o");
        self.encode_combine(p, n);
        self.encode_mixer(p, &g.hc_ffn, n, false);
        p.checkpoint("mixer");
        self.encode_moe(p, g, n);
        self.encode_combine(p, n);
    }

    /// Encodes the batch of `n` tokens (already in the tokens buffer) into the pass.
    fn encode_batch(&self, p: &mut Pass, n: usize, all_logits: bool) {
        if self.ink.is_some() {
            return self.encode_inkling(p, n, all_logits);
        }
        let c = &self.model.config;
        let s = &self.s;
        let embd = c.embedding_dim as usize;
        let bitnet = c.architecture == Architecture::BitNet;
        let normed_a = act(&s.normed, &s.normed_h);
        let attended_a = act(&s.attended, &s.attended_h);
        let gate_a = act(&s.gate, &s.gate_h);
        let x_a = act_f(&s.x);
        let logits_a = act_f(&s.logits);
        let x = s.x.as_deref().unwrap();

        if self.image_rows.is_null() {
            p.pipeline(self.embed_for(self.token_embd.format));
            p.set(&self.token_embd, 0);
            p.set_b(s.tokens.as_deref(), 1);
            p.set_b(s.x.as_deref(), 2);
            let embd32 = embd as u32;
            p.bytes(&embd32, 3);
            p.bytes(&c.embedding_scale, 4);
            p.threads_2d(embd / 32, n, 32);
        } // else eval_batch copied the image's rows into x
        if c.embedding_norm {
            // Muse Glimmer: the embeddings, or an image's rows, RMS-normalised (no weight), in
            // place, as floats (a batch's norms otherwise write only their half copy, for the tiles).
            self.encode_norm(p, x, &self.embedding_ones, x_a, n, embd, 0, 0, true);
        }

        if c.ple_dim != 0 {
            // Per-layer embedding inputs (Gemma 4): the projected input embedding, scaled and
            // normalised per layer slice, plus the token's table row, averaged.
            let all = c.ple_dim as usize * c.layer_count as usize;
            if self.tiled(n) {
                // the tile path reads halves: convert the embeddings
                p.pipeline(&self.k.to_half);
                p.set_b(s.x.as_deref(), 0);
                p.set_b(s.x_h.as_deref(), 1);
                let count = (n * embd) as u32;
                p.bytes(&count, 2);
                p.threads(n * embd);
            }
            self.matmul(
                p,
                &[Target {
                    w: &self.ple_model_proj,
                    rows: all,
                    out: act_f(&s.ple_proj_out),
                }],
                embd,
                act(&s.x, &s.x_h),
                n,
            );
            {
                // x = proj / sqrt(embd), then rms_norm per 256-slice with ple_proj_norm, in place.
                p.pipeline(&self.k.rms_norm);
                p.set_b(s.ple_proj_out.as_deref(), 0);
                p.set(&self.ple_proj_norm, 1);
                p.set_b(s.ple_proj_out.as_deref(), 2);
                // The 1/sqrt(embd) scale cancels in the normalisation (rms_norm is scale-invariant up to eps).
                let np = NormParams {
                    dim: c.ple_dim,
                    eps: c.rms_epsilon * embd as f32,
                    half_out: 0,
                    residual: 0,
                    then_norm: 0,
                    out_scale: 1.0,
                    residual_half: 0,
                    eps_next: 0.0,
                };
                p.bytes(&np, 3);
                p.set_b(s.ple_proj_out.as_deref(), 4);
                p.set_b(s.ple_proj_out.as_deref(), 5);
                p.set(&self.ple_proj_norm, 6);
                p.groups(n * c.layer_count as usize, 256);
            }
            {
                p.pipeline(self.embed_for(self.ple_table.format));
                p.set(&self.ple_table, 0);
                p.set_b(s.tokens.as_deref(), 1);
                p.set_b(s.ple_table_out.as_deref(), 2);
                let all32 = all as u32;
                p.bytes(&all32, 3);
                let one = 1.0f32;
                p.bytes(&one, 4);
                p.threads_2d(all / 32, n, 32);
            }
            p.pipeline(&self.k.ple_combine);
            p.set_b(s.ple_proj_out.as_deref(), 0);
            p.set_b(s.ple_table_out.as_deref(), 1);
            p.set_b(s.ple_in.as_deref(), 2);
            let pp = PleParams {
                n: n as u32,
                layers: c.layer_count,
                dim: c.ple_dim,
                table_scale: (c.ple_dim as f32).sqrt(),
            };
            p.bytes(&pp, 3);
            p.threads(n * all);
        }
        p.checkpoint("embed");
        // BRISK_GPU_LAYERS caps the layers evaluated (debugging: the logits are then meaningless).
        static LAYER_CAP: OnceLock<usize> = OnceLock::new();
        let layer_cap = *LAYER_CAP.get_or_init(|| match std::env::var_os("BRISK_GPU_LAYERS") {
            Some(v) => env_atoi(&v) as usize,
            None => usize::MAX,
        });
        let mut next_prenormed = false; // the previous layer's fused post-norm already wrote this layer's pre-norm
        if c.mtp {
            // The head's residual: eh_proj [norm(embedding) ; norm(given row's stream)], per stream.
            let k4 = self.k4();
            p.pipeline(&k4.head_concat);
            p.set_b(s.x.as_deref(), 0);
            p.set_b(s.head_h.as_deref(), 1);
            p.set(&self.enorm, 2);
            p.set(&self.hnorm, 3);
            p.set_b(s.head_x.as_deref(), 4);
            p.set_b(s.head_x_h.as_deref(), 5);
            p.bytes(&self.hc_params(n), 6);
            p.groups(n * c.hc_count as usize, 256);
            self.matmul(
                p,
                &[Target {
                    w: &self.eh_proj,
                    rows: embd,
                    out: act_f(&s.hidden),
                }],
                2 * embd,
                act(&s.head_x, &s.head_x_h),
                n * c.hc_count as usize,
            );
        } else if c.architecture == Architecture::Qwen4 {
            p.pipeline(&self.k4().hc_spread);
            p.set_b(s.x.as_deref(), 0);
            p.set_b(s.hidden.as_deref(), 1);
            p.bytes(&self.hc_params(n), 2);
            p.dispatch(n * c.residual_dim() as usize);
        }
        for l in 0..self.layers.len().min(layer_cap) {
            let g = &self.layers[l];
            if !self.feature_layers.is_empty() {
                self.encode_feature_tap(p, l, n);
            }
            if c.architecture == Architecture::Qwen4 {
                self.encode_qwen4_layer(p, l, n);
                continue;
            }
            if g.ssm_state.is_some() {
                // Qwen3.5 Gated DeltaNet layer: norm; the q|k|v, gate, alpha and beta projections;
                // the conv (and the ring for the next batch); the per-head recurrence with its
                // gated norm; the output projection into the residual; then the FFN.
                let ff_l = c.ff_dim_of(l) as usize;
                // The 16-row alpha/beta projections take the gemv, which reads the float norm; the
                // tiled projections read its half copy, so in a batch both are written.
                self.norm(p, x, &g.attn_norm, normed_a, n, embd);
                if self.tiled(n) {
                    self.encode_norm(p, x, &g.attn_norm, normed_a, n, embd, 0, 0, true);
                }
                self.encode_deltanet(p, l, n);
                let o = Target {
                    w: &g.ssm_out,
                    rows: embd,
                    out: x_a,
                };
                self.encode_matmul(
                    p,
                    &[o],
                    c.ssm_inner as usize,
                    attended_a,
                    n,
                    RESIDUAL,
                    Some(x),
                    0,
                    false,
                );
                self.norm(p, x, &g.ffn_norm, normed_a, n, embd);
                p.checkpoint("matmul_o");
                self.encode_gated(p, &g.gate, &g.up, ff_l, embd, normed_a, n, SILU_MUL, gate_a);
                p.checkpoint("matmul_gateup");
                let down = Target {
                    w: &g.down,
                    rows: embd,
                    out: x_a,
                };
                self.encode_matmul(p, &[down], ff_l, gate_a, n, RESIDUAL, Some(x), 0, false);
                p.checkpoint("matmul_down");
                continue;
            }
            if g.conv_in.is_some() {
                // LFM2 short-convolution layer: norm, in_proj, the conv, out_proj into the residual.
                let ff_l = c.ff_dim_of(l) as usize;
                self.norm(p, x, &g.attn_norm, normed_a, n, embd);
                self.matmul(
                    p,
                    &[Target {
                        w: &g.conv_in,
                        rows: 3 * embd,
                        out: act_f(&s.conv_buf),
                    }],
                    embd,
                    normed_a,
                    n,
                );
                p.pipeline(&self.k.shortconv);
                p.set_b(s.conv_buf.as_deref(), 0);
                p.set(&g.conv_w, 1);
                p.set_b(g.conv_cache.as_deref(), 2);
                p.set_b(s.attended.as_deref(), 3);
                p.set_b(s.attended_h.as_deref(), 4);
                let cp = ConvParams {
                    n: n as u32,
                    dim: embd as u32,
                    taps: c.conv_taps,
                    position0: self.position as u32,
                    write_half: self.tiled(n) as u32,
                };
                p.bytes(&cp, 5);
                p.threads(n * embd);
                p.checkpoint("attention");
                let o = Target {
                    w: &g.conv_out,
                    rows: embd,
                    out: x_a,
                };
                self.encode_matmul(p, &[o], embd, attended_a, n, RESIDUAL, Some(x), 0, false);
                self.norm(p, x, &g.ffn_norm, normed_a, n, embd);
                p.checkpoint("matmul_o");
                self.encode_gated(p, &g.gate, &g.up, ff_l, embd, normed_a, n, SILU_MUL, gate_a);
                p.checkpoint("matmul_gateup");
                let down = Target {
                    w: &g.down,
                    rows: embd,
                    out: x_a,
                };
                self.encode_matmul(p, &[down], ff_l, gate_a, n, RESIDUAL, Some(x), 0, false);
                p.checkpoint("matmul_down");
                continue;
            }
            let qdim = c.head_count as usize * c.head_dim_of(l) as usize;
            let ff = c.ff_dim_of(l) as usize;

            if !next_prenormed {
                self.norm(p, x, &g.attn_norm, normed_a, n, embd);
            }
            next_prenormed = false;
            p.checkpoint("norm");
            self.encode_attention(p, l, n);
            p.checkpoint("norm");
            let proj = s.proj.as_deref().unwrap();
            if g.attn_post_norm.is_some() {
                // Gemma: x += post_norm(o(attended)), then the FFN's pre-norm in the same pass.
                self.matmul(
                    p,
                    &[Target {
                        w: &g.o,
                        rows: embd,
                        out: act_f(&s.proj),
                    }],
                    qdim,
                    attended_a,
                    n,
                );
                self.encode_norm_add(
                    p,
                    proj,
                    &g.attn_post_norm,
                    x,
                    n,
                    embd,
                    Some(&g.ffn_norm),
                    normed_a,
                    1.0,
                    None,
                );
            } else {
                let o = Target {
                    w: &g.o,
                    rows: embd,
                    out: x_a,
                };
                self.encode_matmul(p, &[o], qdim, attended_a, n, RESIDUAL, Some(x), 0, false);
                self.norm(p, x, &g.ffn_norm, normed_a, n, embd);
            }
            p.checkpoint("matmul_o");
            // gate, then up with the activation applied against it; BitNet
            // normalises the product afterwards (that norm writes the half copy).
            let mode = if bitnet {
                RELU_SQR_MUL
            } else if c.gelu {
                GELU_MUL
            } else {
                SILU_MUL
            };
            let gate_out = if bitnet { act_f(&s.gate) } else { gate_a };
            self.encode_gated(p, &g.gate, &g.up, ff, embd, normed_a, n, mode, gate_out);
            if bitnet {
                self.norm(p, s.gate.as_deref().unwrap(), &g.ffn_sub_norm, gate_a, n, ff);
            }
            p.checkpoint("matmul_gateup");
            let no_act = Act { f: None, h: None };
            if g.ple_gate.is_some() {
                // Gemma 4: x += post_ffn_norm(down(...)); then x += norm(proj(gelu(gate x) * ple[l])), scaled.
                self.matmul(
                    p,
                    &[Target {
                        w: &g.down,
                        rows: embd,
                        out: act_f(&s.proj),
                    }],
                    ff,
                    gate_a,
                    n,
                );
                // The gate reads x itself (its half copy, x_h, written here for the tile path).
                self.encode_norm_add(
                    p,
                    proj,
                    &g.ffn_post_norm,
                    x,
                    n,
                    embd,
                    None,
                    no_act,
                    1.0,
                    s.x_h.as_deref(),
                );
                p.checkpoint("matmul_down");
                let ple_gate = Target {
                    w: &g.ple_gate,
                    rows: c.ple_dim as usize,
                    out: act(&s.ple_gate_out, &s.ple_gate_h),
                };
                self.encode_matmul(
                    p,
                    &[ple_gate],
                    embd,
                    act(&s.x, &s.x_h),
                    n,
                    MUL_GELU,
                    s.ple_in.as_deref(),
                    l * n * c.ple_dim as usize * 4,
                    false,
                );
                self.matmul(
                    p,
                    &[Target {
                        w: &g.ple_proj,
                        rows: embd,
                        out: act_f(&s.proj),
                    }],
                    c.ple_dim as usize,
                    act(&s.ple_gate_out, &s.ple_gate_h),
                    n,
                );
                p.checkpoint("matmul_ple");
                let last = l + 1 == self.layers.len();
                let next = if last {
                    None
                } else {
                    Some(&self.layers[l + 1].attn_norm)
                };
                self.encode_norm_add(p, proj, &g.ple_post_norm, x, n, embd, next, normed_a, g.out_scale, None);
                next_prenormed = !last;
            } else if g.ffn_post_norm.is_some() {
                self.matmul(
                    p,
                    &[Target {
                        w: &g.down,
                        rows: embd,
                        out: act_f(&s.proj),
                    }],
                    ff,
                    gate_a,
                    n,
                );
                if c.gemma_moe() {
                    // The routed experts, added to the MLP's output (both post-normed) in proj.
                    p.checkpoint("matmul_down");
                    self.encode_gemma_moe(p, g, n);
                    p.checkpoint("moe");
                }
                // ... and the next layer's attention pre-norm in the same pass (Gemma 4's
                // layer scalar, where the file has one, applies to the updated residual).
                let last = l + 1 == self.layers.len();
                let next = if last {
                    None
                } else {
                    Some(&self.layers[l + 1].attn_norm)
                };
                self.encode_norm_add(p, proj, &g.ffn_post_norm, x, n, embd, next, normed_a, g.out_scale, None);
                next_prenormed = !last;
            } else {
                // (A layer output scale here was refused when the weights were mapped.)
                let down = Target {
                    w: &g.down,
                    rows: embd,
                    out: x_a,
                };
                self.encode_matmul(p, &[down], ff, gate_a, n, RESIDUAL, Some(x), 0, false);
            }
            p.checkpoint("matmul");
        }

        let vocab = self.output_rows();
        let output = Target {
            w: &self.output,
            rows: vocab,
            out: logits_a,
        };
        if c.mtp && !self.head_logits {
            // A prediction head following the target: its residual is all that is wanted.
        } else if c.architecture == Architecture::Qwen4 {
            // The final mixer is the output norm (of the last token alone unless every token's logits are wanted).
            self.encode_mixer(p, &self.output_hc, n, !all_logits);
            self.matmul(p, &[output], embd, normed_a, if all_logits { n } else { 1 });
        } else if all_logits {
            self.norm(p, x, &self.output_norm, normed_a, n, embd);
            self.matmul(p, &[output], embd, normed_a, n);
        } else {
            self.encode_norm(p, x, &self.output_norm, normed_a, 1, embd, (n - 1) * embd * 4, 0, false);
            self.matmul(p, &[output], embd, normed_a, 1);
        }
        if c.final_softcap != 0.0 || c.logit_scale != 1.0 {
            p.pipeline(&self.k.softcap);
            p.set_b(s.logits.as_deref(), 0);
            let count = (if all_logits { n } else { 1 } * vocab) as u32;
            p.bytes(&count, 1);
            p.bytes(&c.final_softcap, 2);
            p.bytes(&c.logit_scale, 3);
            p.threads(count as usize);
        }
        p.checkpoint("output");
    }

    fn eval_batch(&mut self, toks: &[Token], all_logits: bool) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let n = toks.len();
        let embd = c.embedding_dim as usize;

        let ids = contents::<i32>(&self.s.tokens);
        // SAFETY: the tokens buffer holds MAX_BATCH ids; n <= MAX_BATCH.
        unsafe { std::ptr::copy_nonoverlapping(toks.as_ptr(), ids, n) };
        if self.image_rows.is_null() {
            self.mrope.place_text(self.position, n);
        } else {
            // SAFETY: eval_image's rows, n of embd floats; x holds MAX_BATCH rows.
            unsafe { std::ptr::copy_nonoverlapping(self.image_rows, contents::<f32>(&self.s.x), n * embd) };
        }
        if self.mrope.active_before(self.position + n) && self.s.rope_pos.is_some() {
            let table = contents::<i32>(&self.s.rope_pos);
            for slot in self.position.max(self.mrope.first())..self.position + n {
                let p = self.mrope.at(slot);
                // SAFETY: the table holds 4 values per slot of the context.
                unsafe { std::ptr::copy_nonoverlapping([p.t, p.y, p.x, p.e].as_ptr(), table.add(slot * 4), 4) };
            }
        }
        if c.mtp {
            if self.head_rows.is_null() {
                return Err(fail("a prediction head evaluates through eval_head"));
            }
            // SAFETY: eval_head's rows: n residual rows (checked there); head_h holds MAX_BATCH.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.head_rows,
                    contents::<f32>(&self.s.head_h),
                    n * c.residual_dim() as usize,
                )
            };
        }
        if !self.token_history.is_empty() {
            let position = self.position;
            self.token_history[position..position + n].copy_from_slice(toks);
            let lookup_start = Instant::now();
            self.ngram_rows(n);
            if self.timing {
                diagnostic(&cformat!(
                    "gpu batch of %zu: n-gram rows on the CPU %.4f s\n",
                    n,
                    lookup_start.elapsed().as_secs_f64()
                ));
            }
        }

        let mut profile = std::mem::take(&mut self.profile);
        let result = autoreleasepool(|_| {
            let encode_start = Instant::now();
            let mut p = Pass::new(
                &self.queue,
                self.placeholder.as_deref(),
                if self.profiling { Some(&mut profile) } else { None },
            );
            self.encode_batch(&mut p, n, all_logits);
            p.enc.endEncoding();
            let commit_time = Instant::now();
            p.cb.commit();
            p.cb.waitUntilCompleted();
            if let Some(error) = p.cb.error() {
                return Err(fail(format!("command buffer failed: {}", describe(&error))));
            }
            if self.timing {
                let wall = commit_time.elapsed().as_secs_f64();
                let encode = (commit_time - encode_start).as_secs_f64();
                diagnostic(&cformat!(
                    "gpu batch of %zu: encode %.4f s, gpu %.4f s, commit-to-done %.4f s\n",
                    n,
                    encode,
                    p.cb.GPUEndTime() - p.cb.GPUStartTime(),
                    wall
                ));
            }
            Ok(())
        });
        self.profile = profile;
        result?;
        if self.profiling {
            let mut line = String::from("gpu profile (s):");
            for (name, secs) in &self.profile {
                let text = cformat!("%f", *secs);
                line.push(' ');
                line.push_str(name);
                line.push(' ');
                line.push_str(&text[..text.len().min(5)]);
            }
            line.push('\n');
            diagnostic(&line);
        }

        if self.debug {
            let report = |name: &str, b: &Option<Retained<Buffer>>, count: usize| {
                // SAFETY: the buffer holds at least `count` floats (a batch's rows).
                let v = unsafe { std::slice::from_raw_parts(contents::<f32>(b), count) };
                let mut worst = 0.0f32;
                let mut nans = 0usize;
                for &value in v {
                    if value.is_nan() || value.is_infinite() {
                        nans += 1;
                    } else {
                        worst = worst.max(value.abs());
                    }
                }
                let name = std::ffi::CString::new(name).unwrap();
                diagnostic(&cformat!(
                    "  %-9s max %12.4f  non-finite %zu / %zu\n",
                    name.as_ptr(),
                    worst as f64,
                    nans,
                    count
                ));
            };
            {
                // the last token's residual, comparable with the CPU's BRISK_CPU_DEBUG line
                // SAFETY: x holds n rows of embd floats.
                let v = unsafe { std::slice::from_raw_parts(contents::<f32>(&self.s.x).add((n - 1) * embd), embd) };
                let mut sum = 0.0f64;
                for &value in v {
                    sum += value.abs() as f64;
                }
                diagnostic(&cformat!(
                    "  last token: mean|h| %.6f  h[0..3] %.5f %.5f %.5f %.5f\n",
                    sum / embd as f64,
                    v[0] as f64,
                    v[1] as f64,
                    v[2] as f64,
                    v[3] as f64
                ));
            }
            if self.ink.is_some() {
                report("x", &self.s.x, n * embd);
            } else {
                report("x", &self.s.x, n * embd);
                report("normed", &self.s.normed, n * embd);
                let qdim = c.head_count as usize * c.head_dim as usize;
                let kvdim = c.kv_head_count as usize * c.head_dim as usize;
                let ff = c.feed_forward_dim as usize;
                report("q", &self.s.q, n * qdim);
                report("k_stage", &self.s.k_stage, n * kvdim);
                report("attended", &self.s.attended, n * qdim);
                report("proj", &self.s.proj, n * embd);
                report("gate", &self.s.gate, n * ff);
                if self.model.config.gemma_moe() {
                    let c = &self.model.config;
                    let na = n * c.expert_used as usize;
                    report("router", &self.s.router_out, n * c.expert_count as usize);
                    report("moe_xn", &self.s.moe_xn, n * embd);
                    report("aweight", &self.s.moe_aweight, na);
                    report("moe_gate", &self.s.moe_gate, na * c.expert_ff as usize);
                    report("moe_out", &self.s.moe_out, na * embd);
                }
            }
        }
        if self.ink.is_some() {
            let rows = if all_logits { n } else { 1 };
            let vocab = self.output_rows();
            let stride = self.ink_logit_stride(rows);
            self.logits_out.resize(rows * vocab, 0.0);
            let src = contents::<f32>(&self.s.logits);
            for r in 0..rows {
                // SAFETY: the logits buffer holds `rows` rows of `stride` floats (MAX_SCORED_TOKENS at most).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(r * stride),
                        self.logits_out.as_mut_ptr().add(r * vocab),
                        vocab,
                    )
                };
            }
        } else if !c.mtp || self.head_logits {
            let count = if all_logits { n } else { 1 } * self.output_rows();
            self.logits_out.resize(count, 0.0);
            // SAFETY: the logits buffer holds MAX_SCORED_TOKENS rows; count is at most that.
            unsafe {
                std::ptr::copy_nonoverlapping(contents::<f32>(&self.s.logits), self.logits_out.as_mut_ptr(), count)
            };
        }
        if c.has_recurrent() {
            for g in &mut self.layers {
                if g.ssm_state.is_some() {
                    std::mem::swap(&mut g.ssm_ring, &mut g.ssm_ring_next); // the ring the conv wrote for the next batch
                }
            }
            if self.s.ng_ring.is_some() {
                std::mem::swap(&mut self.s.ng_ring, &mut self.s.ng_ring_next);
            }
            self.snap_first = self.position + n - n.min(SNAPSHOT_STEPS);
            self.snap_count = n.min(SNAPSHOT_STEPS);
        }
        self.position += n;
        self.ring_top = self.ring_top.max(self.position);
        Ok(())
    }

    /// One batch, then the hidden sink.
    fn batch(&mut self, tokens: &[Token], all_logits: bool) -> Result<()> {
        if self.dflash.is_some() {
            return Err(fail("a DFlash drafter evaluates blocks (eval_block), not text"));
        }
        self.eval_batch(tokens, all_logits)?;
        if !self.feature_layers.is_empty() {
            // A DFlash drafter's target: the tapped layers' inputs.
            let first = self.position - tokens.len();
            let position = self.position;
            let n = tokens.len();
            let mut sink = self.hidden_sink.take();
            let result = match (sink.as_mut(), self.feature_rows(n)) {
                (Some(sink), Some(rows)) => sink(tokens, first, rows, position),
                _ => Ok(()),
            };
            self.hidden_sink = sink;
            return result;
        }
        if let (Some(sink), Some(hidden)) = (self.hidden_sink.as_mut(), self.s.hidden.as_deref()) {
            let residual = self.model.config.residual_dim() as usize;
            // SAFETY: hidden holds the batch's residual rows (MAX_BATCH rows).
            let rows = unsafe {
                std::slice::from_raw_parts(hidden.contents().as_ptr().cast::<f32>(), tokens.len() * residual)
            };
            sink(tokens, self.position - tokens.len(), rows, self.position)?;
        }
        Ok(())
    }

    /// The recurrent states, each with its snapshots: per recurrent layer the
    /// delta-rule state and the conv ring, then Qwen4's n-gram ring.
    fn recurrent_buffers(&self) -> Vec<(&MaybeBuffer, &MaybeBuffer)> {
        let mut v = Vec::new();
        for g in self.layers.iter().filter(|g| g.ssm_state.is_some()) {
            v.push((&g.ssm_state, &g.ssm_state_snap));
            v.push((&g.ssm_ring, &g.ssm_ring_snap));
        }
        if self.s.ng_ring.is_some() {
            v.push((&self.s.ng_ring, &self.s.ng_ring_snap));
        }
        v
    }

    /// The first slot whose rotary position the table holds (u32::MAX: no image in the sequence).
    fn mrope_first(&self) -> u32 {
        if self.mrope.active_before(self.max_context + 1) {
            self.mrope.first() as u32
        } else {
            u32::MAX
        }
    }

    fn check_tokens(&self, tokens: &[Token]) -> Result<()> {
        let vocab = self.model.config.vocab_size;
        if tokens.iter().any(|&t| t < 0 || t as u32 >= vocab) {
            return Err(fail("token id out of range"));
        }
        if tokens.len() > self.max_context - self.position {
            return Err(fail("context length exceeded"));
        }
        Ok(())
    }
}

/// Compiles the shaders and builds the session's pipelines.
fn compile(device: &Device, mc: &ModelConfig, kv: KvType) -> Result<(Retained<Library>, Kernels)> {
    let options = MTLCompileOptions::new();
    // Inkling's kernels are compiled for its sessions only (the others' library is kernels.metal alone).
    let inkling = mc.architecture == Architecture::Inkling2;
    let source = if inkling {
        format!("{SHADER_SOURCE}\n{INKLING_SOURCE}")
    } else {
        SHADER_SOURCE.to_string()
    };
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
        .map_err(|e| fail(format!("shader compilation failed: {}", describe(&e))))?;
    let pipeline = |name: &str| -> Result<Retained<Pipeline>> {
        let Some(function) = library.newFunctionWithName(&NSString::from_str(name)) else {
            return Err(fail(format!("missing kernel {name}")));
        };
        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| fail(format!("pipeline for {name}: {}", describe(&e))))
    };
    let tile = |format: u32| tile_pipeline(device, &library, format, false);
    let special = |name: &str, index: usize, value: u32| specialised_pipeline(device, &library, name, index, value);
    let embed = pipeline("embed_q4_0")?;
    let rms_norm = pipeline("rms_norm")?;
    let matmul = pipeline("matmul_q4_0")?;
    let matmul_tq2 = {
        // The ternary gemv references a benchmark-only function constant, so it is built
        // through the specialisation API, with no constants set.
        let function = library
            .newFunctionWithName_constantValues_error(
                &NSString::from_str("matmul_tq2_0"),
                &MTLFunctionConstantValues::new(),
            )
            .map_err(|e| fail(format!("ternary gemv: {}", describe(&e))))?;
        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| fail(format!("ternary gemv pipeline: {}", describe(&e))))?
    };
    let matmul_mm = tile(0)?;
    let matmul_mm_tq2 = tile(1)?;
    let matmul_mm_q4k = tile(2)?;
    let matmul_mm_q5k = tile(7)?;
    let matmul_mm_q6k = tile(3)?;
    let embed_q4k = special("embed_k", 3, 2)?;
    let embed_q5k = special("embed_k", 3, 7)?;
    let embed_q6k = special("embed_k", 3, 3)?;
    let matmul_kq = crate::kquant_gemv_pipeline(device, &library, 0)?;
    let matmul_kq_q4k1 = crate::kquant_gemv_pipeline(device, &library, 2)?;
    let matmul_kq_q4g1 = crate::kquant_gemv_pipeline(device, &library, 10)?;
    let matmul_mm_q4g = tile(10)?;
    let matmul_q8 = pipeline("matmul_q8")?;
    let matmul_short = pipeline("matmul_short")?;
    let matmul_mm_q41 = tile(4)?;
    let embed_q41 = special("embed_k", 3, 4)?;
    let matmul_mm_q50 = tile(5)?;
    let matmul_mm_q80 = tile(6)?;
    let embed_q50 = special("embed_k", 3, 5)?;
    let embed_q80 = special("embed_k", 3, 6)?;
    // --kv q8: the cache's writer and the small attention kernel in their q8_0 forms.
    let q8 = kv == KvType::Q8;
    let rope = pipeline(if q8 { "qk_norm_rope_q8" } else { "qk_norm_rope" })?;
    // The attention kernels are specialised per head size; a model with two
    // head sizes (Gemma 4) gets two of each.
    let dim_class = |d: u32| -> u32 {
        if d > 256 {
            512
        } else if d > 128 {
            256
        } else {
            128
        }
    };
    let mut attention = Vec::with_capacity(2);
    let mut attention_small = Vec::with_capacity(2);
    for kind in 0..2 {
        let d = if kind == 0 {
            mc.head_dim
        } else if mc.head_dim_local != 0 {
            mc.head_dim_local
        } else {
            mc.head_dim
        };
        attention.push(special("attention", 5, dim_class(d))?);
        let small = if q8 { "attention_small_q8" } else { "attention_small" };
        attention_small.push(special(small, 5, dim_class(d))?);
    }
    let pair = |mut v: Vec<Retained<Pipeline>>| -> [Retained<Pipeline>; 2] {
        let second = v.pop().unwrap();
        let first = v.pop().unwrap();
        [first, second]
    };
    let ple_combine = pipeline("ple_combine")?;
    let to_half = pipeline("to_half")?;
    let shortconv = pipeline("shortconv")?;
    let gdn_conv = pipeline("gdn_conv")?;
    let gdn_ring = pipeline("gdn_ring")?;
    let gdn_step = pipeline("gdn_step")?;
    let gdn_prep = pipeline("gdn_prep")?;
    let gdn_scan = pipeline("gdn_scan")?;
    let gdn_norm = pipeline("gdn_norm")?;
    let split_qgate = pipeline("split_qgate")?;
    let sigmoid_mul = pipeline("sigmoid_mul")?;
    let softcap = pipeline("softcap")?;
    let copy_rows = pipeline("copy_rows")?;
    let dflash_conv = pipeline("dflash_conv")?;
    let matmul_mm8 = pipeline("matmul_mm8")?;
    let matmul_mm8_q4k = pipeline("matmul_mm8_q4k")?;
    let matmul_mm8_q4g = pipeline("matmul_mm8_q4g")?;
    let matmul_mm8_q4_0 = pipeline("matmul_mm8_q4_0")?;
    let attention_combine = pipeline("attention_combine")?;
    let k4 = if mc.architecture == Architecture::Qwen4 || mc.gemma_moe() {
        Some(Qwen4Kernels {
            hc_norm: pipeline("hc_norm")?,
            hc_low: pipeline("hc_low")?,
            hc_merge: pipeline("hc_merge")?,
            hc_combine: pipeline("hc_combine")?,
            hc_spread: pipeline("hc_spread")?,
            head_concat: pipeline("head_concat")?,
            moe_route: pipeline("moe_route")?,
            moe_count: pipeline("moe_count")?,
            moe_place: pipeline("moe_place")?,
            moe_combine: pipeline("moe_combine")?,
            gemma_moe_combine: pipeline("gemma_moe_combine")?,
            ngram_gate: pipeline("ngram_gate")?,
            qsa_store: pipeline("qsa_store")?,
            qsa_pool: pipeline("qsa_pool")?,
            qsa_qprep: pipeline("qsa_qprep")?,
            qsa_score: pipeline("qsa_score")?,
            qsa_select: pipeline("qsa_select")?,
            qsa_list: pipeline("qsa_list")?,
            ngram_conv: pipeline("ngram_conv")?,
        })
    } else {
        None
    };
    let ink = if inkling {
        Some(inkling::InkKernels::new(&pipeline, &tile, q8)?)
    } else {
        None
    };
    let kernels = Kernels {
        embed,
        embed_q4k,
        embed_q5k,
        embed_q6k,
        embed_q41,
        embed_q50,
        embed_q80,
        rms_norm,
        matmul_kq,
        matmul_kq_q4k1,
        matmul_kq_q4g1,
        matmul_q8,
        matmul_short,
        ple_combine,
        to_half,
        softcap,
        copy_rows,
        dflash_conv,
        matmul_mm8,
        matmul_mm8_q4k,
        matmul_mm8_q4g,
        matmul_mm8_q4_0,
        shortconv,
        gdn_conv,
        gdn_ring,
        gdn_step,
        gdn_prep,
        gdn_scan,
        gdn_norm,
        split_qgate,
        sigmoid_mul,
        attention_by_kind: pair(attention),
        attention_small_by_kind: pair(attention_small),
        attention_round: [pipeline("attention_round_64")?, pipeline("attention_round_128")?],
        kv_widen: if q8 { Some(pipeline("kv_widen_q8")?) } else { None },
        matmul,
        matmul_tq2,
        matmul_mm,
        matmul_mm_tq2,
        matmul_mm_q4k,
        matmul_mm_q4g,
        matmul_mm_q5k,
        matmul_mm_q6k,
        matmul_mm_q41,
        matmul_mm_q50,
        matmul_mm_q80,
        rope,
        attention_combine,
        k4,
        ink,
    };
    Ok((library, kernels))
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(residency) = &self.residency {
            self.queue.removeResidencySet(residency);
            residency.endResidency();
        }
    }
}

impl Engine for Session {
    fn eval(&mut self, tokens: &[Token]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Err(fail("no tokens to evaluate"));
        }
        self.check_tokens(tokens)?;
        for chunk in tokens.chunks(MAX_BATCH) {
            self.batch(chunk, false)?;
        }
        Ok(&self.logits_out)
    }

    fn eval_all(&mut self, tokens: &[Token]) -> Result<&[f32]> {
        if tokens.is_empty() || tokens.len() > MAX_SCORED_TOKENS {
            return Err(fail("eval_all takes 1 to 64 tokens"));
        }
        self.check_tokens(tokens)?;
        self.batch(tokens, true)?;
        Ok(&self.logits_out)
    }

    fn eval_head(&mut self, tokens: &[Token], hidden: &[f32], logits: bool) -> Result<&[f32]> {
        let residual = {
            let c = &self.model.config;
            if !c.mtp {
                return Err(fail("eval_head needs a prediction head's model"));
            }
            c.residual_dim() as usize
        };
        if tokens.is_empty() || hidden.len() != tokens.len() * residual {
            return Err(fail("eval_head takes one residual row per token"));
        }
        self.check_tokens(tokens)?;
        let mut begin = 0;
        while begin < tokens.len() {
            let count = MAX_BATCH.min(tokens.len() - begin);
            self.head_rows = hidden[begin * residual..].as_ptr();
            self.head_logits = logits && begin + count == tokens.len();
            let result = self.batch(&tokens[begin..begin + count], false);
            if result.is_err() {
                // (The rows are the caller's: never kept past the call.)
                self.head_rows = std::ptr::null();
                self.head_logits = true;
            }
            result?;
            begin += MAX_BATCH;
        }
        self.head_rows = std::ptr::null();
        self.head_logits = true;
        Ok(if logits { &self.logits_out } else { &[] })
    }

    fn eval_image(&mut self, image: &ImageInput) -> Result<&[f32]> {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let n = image.width * image.height;
        let mrope = self.s.rope_pos.is_some();
        if !(mrope
            || matches!(
                c.architecture,
                Architecture::Gemma4 | Architecture::Inkling2 | Architecture::Glimmer
            ))
            || c.mtp
        {
            return Err(fail("this model does not take image input"));
        }
        if n == 0 || image.rows.len() != n * embd {
            return Err(fail("eval_image takes width x height rows of the embedding width"));
        }
        if n > self.max_context - self.position {
            return Err(fail("context length exceeded"));
        }
        if image.bidirectional {
            // The rows see each other: one batch, on the tiled attention kernel.
            if c.architecture != Architecture::Gemma4 {
                return Err(fail("only Gemma 4 attends to an image in both directions"));
            }
            if n > MAX_BATCH || (n > 1 && !self.tiled(n)) {
                return Err(fail(format!(
                    "a bidirectional image takes 2 to {MAX_BATCH} rows on the GPU (this one {n})"
                )));
            }
        }
        // The token an image row stands for where one is read (Qwen4's n-gram hash;
        // Gemma 4's per-layer embedding: the padding token's row, as llama.cpp).
        let stand_in = if c.ngram_image >= 0 { c.ngram_image } else { 0 };
        let stand_ins = vec![stand_in; MAX_BATCH.min(n)];
        if mrope {
            self.mrope.place_image(self.position, image.width, image.height);
        }
        let mut begin = 0;
        while begin < n {
            let count = MAX_BATCH.min(n - begin);
            self.image_rows = image.rows[begin * embd..].as_ptr();
            self.bidirectional = image.bidirectional;
            let result = self.batch(&stand_ins[..count], false);
            self.image_rows = std::ptr::null();
            self.bidirectional = false;
            result?;
            begin += count;
        }
        Ok(&self.logits_out)
    }

    fn eval_audio(&mut self, audio: &AudioInput) -> Result<&[f32]> {
        // Gemma 4 takes audio rows as it takes a causal image's: one position each.
        if self.model.config.architecture != Architecture::Gemma4 {
            return Err(fail("this model does not take audio input"));
        }
        self.eval_image(&ImageInput {
            rows: audio.rows,
            width: audio.count,
            height: 1,
            bidirectional: false,
        })
    }

    fn rollback(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(fail("cannot roll forward"));
        }
        self.checkpoints.retain(|c| c.0 <= position);
        if self.ink.is_some() {
            self.rollback_inkling(position);
            return Ok(());
        }
        let mut position = position;
        if self.ring != 0 && position < self.position {
            // The sliding layers' rings hold the latest `ring` positions written: further
            // back than the window before them, the session starts over (as llama.cpp's
            // sliding-window cache does).
            let window = self.model.config.sliding_window as usize;
            if !ink_window_held(position, self.ring_top, window, self.ring) {
                position = 0;
            }
            if position == 0 {
                self.ring_top = 0;
            }
        }
        if self.model.config.has_recurrent() && position != self.position {
            // As on the CPU: step back to a snapshot from the latest batch, else to the
            // latest checkpoint before the position, or start over.
            let restore = position >= self.snap_first && position < self.snap_first + self.snap_count;
            let latest = if restore { None } else { self.checkpoints.last() };
            if let Some((at, saved)) = latest {
                let at = *at;
                for ((live, _), bytes) in self.recurrent_buffers().into_iter().zip(saved) {
                    // SAFETY: a checkpoint holds each buffer's bytes, taken from it.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents::<u8>(live), bytes.len()) };
                }
                self.snap_count = 0;
                self.position = at;
                self.mrope.rollback(at);
                return Ok(());
            }
            let slot = if restore { position - self.snap_first } else { 0 };
            let restore_from = |dst: &Option<Retained<Buffer>>, snap: &Option<Retained<Buffer>>| {
                let bytes = length(dst);
                // SAFETY: each snapshot buffer holds SNAPSHOT_STEPS copies of its state's
                // bytes; the two are distinct buffers.
                unsafe {
                    if restore {
                        std::ptr::copy_nonoverlapping(
                            contents::<u8>(snap).add(slot * bytes),
                            contents::<u8>(dst),
                            bytes,
                        );
                    } else {
                        std::ptr::write_bytes(contents::<u8>(dst), 0, bytes);
                    }
                }
            };
            for g in &self.layers {
                if g.ssm_state.is_none() {
                    continue;
                }
                restore_from(&g.ssm_state, &g.ssm_state_snap);
                restore_from(&g.ssm_ring, &g.ssm_ring_snap);
            }
            if self.s.ng_ring.is_some() {
                restore_from(&self.s.ng_ring, &self.s.ng_ring_snap);
            }
            self.snap_count = 0;
            if !restore {
                position = 0;
            }
        }
        self.position = position;
        self.mrope.rollback(position);
        Ok(())
    }

    fn position(&self) -> usize {
        self.position
    }

    fn checkpoint(&mut self, position: usize) -> bool {
        if self.ink.is_some() {
            let Some(history) = self.inkling_checkpoint(position) else {
                return false;
            };
            self.checkpoints.retain(|c| c.0 != position);
            if self.checkpoints.len() == CHECKPOINTS {
                self.checkpoints.remove(0);
            }
            self.checkpoints.push((position, vec![history]));
            self.checkpoints.sort_by_key(|c| c.0);
            return true;
        }
        if !self.model.config.has_recurrent() {
            return false;
        }
        let current = position == self.position;
        if !current && !(position >= self.snap_first && position < self.snap_first + self.snap_count) {
            return false;
        }
        let slot = position.saturating_sub(self.snap_first);
        let saved = self
            .recurrent_buffers()
            .into_iter()
            .map(|(live, snap)| {
                let bytes = length(live);
                // SAFETY: the live buffer, or snapshot slot `slot` of its SNAPSHOT_STEPS copies;
                // the GPU is done with both (evals wait for their command buffers).
                unsafe {
                    let from = if current {
                        contents::<u8>(live)
                    } else {
                        contents::<u8>(snap).add(slot * bytes)
                    };
                    std::slice::from_raw_parts(from, bytes).to_vec()
                }
            })
            .collect();
        self.checkpoints.retain(|c| c.0 != position);
        if self.checkpoints.len() == CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        self.checkpoints.push((position, saved));
        self.checkpoints.sort_by_key(|c| c.0);
        true
    }

    fn set_head_vocab(&mut self, rows: usize) {
        self.head_vocab = rows / 64 * 64;
    }

    fn set_feature_layers(&mut self, layers: &[usize]) -> Result<()> {
        self.feature_layers_set(layers)
    }

    fn eval_inject(&mut self, rows: &[f32], position: usize) -> Result<()> {
        self.dflash_inject(rows, position)
    }

    fn eval_block(&mut self, tokens: &[Token], position: usize) -> Result<(&[f32], &[f32])> {
        self.dflash_block(tokens, position)
    }

    fn set_hidden_sink(&mut self, sink: Option<HiddenSink>) {
        self.hidden_sink = sink;
    }
}

/// Threadgroups the scores buffer holds: a dispatch's ATTENTION_GROUPS, or one token
/// block's threadgroups over every split of the longest span, if more.
fn score_groups(c: &ModelConfig, max_context: usize) -> usize {
    let splits = max_context.div_ceil(SCORE_CHUNK);
    (0..c.layer_count as usize)
        .filter(|&l| c.layer_is_attention(l))
        .map(|l| c.kv_head_count_of(l) as usize * Session::batched_shape(c, l).1 * splits)
        .max()
        .unwrap_or(0)
        .max(ATTENTION_GROUPS)
}
