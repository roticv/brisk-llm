//! One sequence being generated on the CPU: the key/value cache plus scratch
//! space, and the forward pass of every architecture but Qwen4's (`qwen4`).
//!
//! The parallel loops hand each pool task its own rows of shared scratch
//! buffers through raw pointers (`Shared`), as the C++ did; every such loop
//! says which rows a task owns. Values are computed exactly as the C++ engine
//! computed them (see the crate's documentation).

use std::sync::Arc;
use std::time::Instant;

use brisk_kernels::dispatch::{self, KernelSet};
use brisk_kernels::f32 as fk;
use brisk_kernels::quant;
use brisk_kernels::{BlockQ8_0, BlockQ8_K, WeightFormat};

use crate::config::{Architecture, MAX_HEADS_PER_KV, MAX_SSM_STATE};
use crate::engine::{AudioInput, Engine, HiddenSink, ImageInput, MAX_SCORED_TOKENS, Profile};
use crate::model::{AlignedBytes, Matrix, Model, apply_rope_raw, embedding_row, rms_norm_raw};
use crate::mrope::{self, Positions};
use crate::pool::ThreadPool;
use crate::{Result, Shared, Token, cxx_max, fail, filled, fmadd, sin_cos};

/// The most tokens processed in one pass; bounds the scratch memory.
pub const MAX_BATCH: usize = 256;

/// Snapshots of the recurrent states kept from before each of the latest
/// batch's last tokens, so a rollback can step back over them (a speculative
/// round's rejected guesses).
pub const SNAPSHOT_STEPS: usize = 8;
/// Checkpoints of the recurrent states kept (`Engine::checkpoint`): the newest.
pub const CHECKPOINTS: usize = 4;

/// Whether sliding caches of `ring` positions still hold the `window` positions
/// before `position`, `top` positions having been written since the session last
/// started over (the rings hold the latest `ring` of them; a rollback does not
/// lower `top`): a checkpoint there is usable.
pub fn ink_window_held(position: usize, top: usize, window: usize, ring: usize) -> bool {
    position.saturating_sub(window) >= top.saturating_sub(ring)
}

/// A matrix and the rows its product goes to (stride: the matrix's rows).
#[derive(Clone, Copy)]
pub(crate) struct Target<'a> {
    pub matrix: &'a Matrix,
    pub out: *mut f32,
}

// SAFETY: a pool task writes only its own rows of `out` (see `multiply`).
unsafe impl Sync for Target<'_> {}

/// A matrix applied to its own activation rows (the experts): `n` rows of `x`
/// (stride the matrix's cols) to `out` (stride its rows).
#[derive(Clone, Copy)]
pub(crate) struct GroupedTarget<'a> {
    pub matrix: &'a Matrix,
    pub x: *const f32,
    pub n: usize,
    pub out: *mut f32,
}

// SAFETY: as Target; `x` is only read.
unsafe impl Sync for GroupedTarget<'_> {}

/// The recurrent states after the first `position` tokens (`Engine::checkpoint`).
pub(crate) struct Checkpoint {
    pub(crate) position: usize,
    /// Per layer the delta-rule states (Inkling: per slot the convolution histories).
    pub(crate) state: Vec<Vec<f32>>,
    ring: Vec<Vec<f32>>,
    ngram_ring: Vec<f32>,
}

#[derive(Default)]
pub(crate) struct Snapshot {
    /// The position of snapshot 0 (the states before token `first`).
    pub first: usize,
    /// Snapshots held, for positions first .. first + count - 1.
    pub count: usize,
    /// [snapshot][layer]
    pub state: Vec<Vec<Vec<f32>>>,
    pub ring: Vec<Vec<Vec<f32>>>,
    /// [snapshot] (Qwen4: the n-gram conv's inputs)
    pub ngram_ring: Vec<Vec<f32>>,
}

/// The CPU session. The model is shared (a draft model's session and a
/// server's both hold one).
pub struct Session {
    pub(crate) model: Arc<Model>,
    pub(crate) pool: ThreadPool,
    pub(crate) position: usize,
    pub(crate) profile: Profile,
    pub(crate) hidden_sink: Option<HiddenSink>,
    /// BRISK_CPU_DEBUG: print the last token's residual after each layer.
    pub(crate) cpu_debug: bool,

    /// Per layer, head-major: [kv head][position][head_dim], so a head's rows
    /// are contiguous and stream well. Allocated for max_context positions on
    /// a layer's first use. The caches hold half-precision values: half the
    /// bytes of float, and the attention kernels widen as they read.
    pub(crate) max_context: usize,
    pub(crate) key_cache: Vec<Vec<u16>>,
    pub(crate) value_cache: Vec<Vec<u16>>,
    /// LFM2: per conv layer, b*x per position (the conv's state).
    pub(crate) conv_cache: Vec<Vec<u16>>,
    /// [token][3 * embd]: the in_proj output.
    pub(crate) conv: Vec<f32>,
    /// Recurrent layers: per layer the delta-rule state (v heads x state x
    /// state) and the conv's last ssm_conv - 1 inputs.
    pub(crate) ssm_state: Vec<Vec<f32>>,
    pub(crate) ssm_ring: Vec<Vec<f32>>,
    pub(crate) snapshot: Snapshot,
    /// Oldest first; none past the position.
    pub(crate) checkpoints: Vec<Checkpoint>,
    pub(crate) ssm_qkv: Vec<f32>,
    pub(crate) ssm_z: Vec<f32>,
    pub(crate) ssm_ab: Vec<f32>,
    pub(crate) ssm_conv_out: Vec<f32>,
    pub(crate) attention_gate: Vec<f32>,
    pub(crate) query_gate: Vec<f32>,
    // Qwen4 scratch and state (see `qwen4`).
    pub(crate) hc_xn: Vec<f32>,
    pub(crate) hc_low: Vec<f32>,
    pub(crate) hc_gate: Vec<f32>,
    pub(crate) hc_inject: Vec<f32>,
    pub(crate) router: Vec<f32>,
    pub(crate) moe_x: Vec<f32>,
    pub(crate) moe_gate: Vec<f32>,
    pub(crate) moe_up: Vec<f32>,
    pub(crate) moe_out: Vec<f32>,
    pub(crate) shared_scale: Vec<f32>,
    pub(crate) moe_token: Vec<u32>,
    pub(crate) moe_weight: Vec<f32>,
    /// Gemma 4's routed experts: the router's input, then the experts' post-normed sum.
    pub(crate) moe_sum: Vec<f32>,
    pub(crate) grouped_activations: Vec<AlignedBytes>,
    pub(crate) history: Vec<Token>,
    pub(crate) ngram_emb: Vec<f32>,
    pub(crate) ngram_key: Vec<f32>,
    pub(crate) ngram_value: Vec<f32>,
    pub(crate) ngram_gated: Vec<f32>,
    pub(crate) ngram_ring: Vec<f32>,
    pub(crate) index_raw: Vec<Vec<f32>>,
    pub(crate) index_pooled: Vec<Vec<f32>>,
    pub(crate) index_query: Vec<f32>,
    /// A prediction head's batch: the residual rows given with its tokens,
    /// whether logits are wanted, and the [norm(embedding) ; norm(stream)] rows
    /// of one stream.
    pub(crate) head_hidden: *const f32,
    pub(crate) head_logits: bool,
    /// A prediction head's scored rows (0: all; set_head_vocab).
    pub(crate) head_vocab: usize,
    pub(crate) head_x: Vec<f32>,
    pub(crate) head_out: Vec<f32>,
    /// [token][block]: 1 where the token attends to the block.
    pub(crate) qsa_keep: Vec<u8>,
    /// Some token of the batch attends sparsely.
    pub(crate) qsa_sparse: bool,
    /// This batch's new keys, [token][kv_dim], before copying in.
    pub(crate) kv_staging: Vec<f32>,
    /// Inkling 2's caches and scratch (see `inkling2`).
    pub(crate) inkling: Option<Box<crate::inkling2::State>>,
    /// The rotary positions from the first image on (`mrope`).
    pub(crate) mrope: Positions,
    /// An image batch's rows (eval_image), in place of the tokens' embeddings; null otherwise.
    pub(crate) input_rows: *const f32,
    /// During a bidirectional image's batch (Gemma 4's gemma4uv): the sliding
    /// layers' tokens see the whole batch (false: causal everywhere).
    pub(crate) bidirectional: bool,

    // Scratch, with one row per token of the current batch.
    pub(crate) hidden: Vec<f32>,
    pub(crate) normed: Vec<f32>,
    pub(crate) query: Vec<f32>,
    pub(crate) attended: Vec<f32>,
    pub(crate) projected: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) scores: Vec<f32>,
    /// The RoPE angle divisors this session uses (see ModelConfig).
    pub(crate) rope_factors: Vec<f32>,
    /// cos, sin pairs per position in the batch.
    pub(crate) rope: Vec<f32>,
    /// The same with the sliding-window layers' base (Gemma).
    pub(crate) rope_local: Vec<f32>,
    /// Gemma 4: per-layer embedding inputs, [token][layer][ple_dim].
    pub(crate) ple: Vec<f32>,
    /// And the gated values of one layer, [token][ple_dim].
    pub(crate) ple_gate: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    /// Activations quantised for the 32-block formats, and for the K-quants.
    pub(crate) q8_0: Vec<BlockQ8_0>,
    pub(crate) q8_k: Vec<BlockQ8_K>,
    /// Activations rearranged for a batched kernel, per kernel set.
    pub(crate) prepared: [AlignedBytes; 2],
}

// SAFETY: `head_hidden` and `input_rows` are set only for the length of an
// eval_head or eval_image call (and read on the calling thread); everything
// else is owned.
unsafe impl Send for Session {}

/// The zero blocks the quantised-activation buffers grow with (overwritten before use).
const ZERO_Q8_0: BlockQ8_0 = BlockQ8_0 { d: 0, qs: [0; 32] };
const ZERO_Q8_K: BlockQ8_K = BlockQ8_K {
    d: 0.0,
    qs: [0; 256],
    bsums: [0; 16],
};

/// Adds the time since `start` to a profile counter.
#[inline]
pub(crate) fn add_time(counter: &mut f64, start: Instant) {
    *counter += start.elapsed().as_secs_f64();
}

/// Rows per task of a multiply: enough tasks that the threads stay balanced,
/// but each large enough that handing it out costs nothing next to doing it.
/// Chunks are multiples of the layout's row group (4, or 16 for the
/// lookup-table ternary layout) so the grouped layouts never split a group.
/// Single-row passes stream the weights, so big chunks keep the streams long;
/// batched passes are compute-bound, so smaller chunks balance the threads.
#[inline]
pub(crate) fn chunk_rows(m: &Matrix, n: usize, threads: usize) -> usize {
    let group = if m.format == WeightFormat::TQ2_0x16 { 16 } else { 4 };
    (if n == 1 {
        (m.rows / (threads * 8)).clamp(16, 256)
    } else {
        (m.rows / (threads * 4)).clamp(group, 64)
    }) / group
        * group
}

/// One task of a multiply: rows [begin, end) of `m` for `n` activation rows.
///
/// # Safety
/// `activations` as the kernels take them for `m.format` (quantised, prepared
/// where the kernel set prepares), or `x` for F32; `out` writable for n rows of
/// m.rows.
#[inline]
pub(crate) unsafe fn multiply_rows(
    m: &Matrix,
    kernels: Option<&KernelSet>,
    activations: *const u8,
    x: *const f32,
    n: usize,
    out: *mut f32,
    begin: usize,
    end: usize,
) {
    // SAFETY: the caller's contract; the matrix's shape was checked at load.
    unsafe {
        if m.format == WeightFormat::F32 {
            if !m.bf16.is_empty() {
                // bfloat16 in place: widened as read, the same sums as the float rows
                let w = m.bf16.as_ptr().cast::<u16>();
                for r in begin..end {
                    for t in 0..n {
                        *out.add(t * m.rows + r) = fk::dot_bf16_f32(w.add(r * m.cols), x.add(t * m.cols), m.cols);
                    }
                }
                return;
            }
            for r in begin..end {
                for t in 0..n {
                    *out.add(t * m.rows + r) = fk::dot_f32(m.f32.as_ptr().add(r * m.cols), x.add(t * m.cols), m.cols);
                }
            }
        } else if n == 1 {
            let k = kernels.unwrap_unchecked();
            (k.matvec)(
                m.row(begin).cast(),
                end - begin,
                m.cols,
                activations.cast(),
                out.add(begin),
            );
        } else {
            let k = kernels.unwrap_unchecked();
            (k.matmul)(
                m.row(begin).cast(),
                end - begin,
                m.cols,
                activations.cast(),
                n,
                out.add(begin),
                m.rows,
            );
        }
        if m.scale != 1.0 {
            // a per-tensor (per-expert) weight scale, applied to the product as ggml does
            for t in 0..n {
                for r in begin..end {
                    *out.add(t * m.rows + r) *= m.scale;
                }
            }
        }
    }
}

impl Session {
    /// `threads` is the number of CPU threads to use, the caller included.
    /// `max_context` bounds the sequence length (and the cache memory); 0
    /// means the model's trained context length.
    pub fn new(model: Arc<Model>, threads: usize, max_context: usize) -> Result<Session> {
        let c = &model.config;
        let query_dim = c.head_count as usize * c.head_dim as usize;
        let max_context = if max_context == 0 {
            c.context_length as usize
        } else {
            max_context.min(c.context_length as usize)
        };
        let embd = c.embedding_dim as usize;
        let layers = c.layer_count as usize;
        let mut s = Session {
            pool: ThreadPool::new(threads.max(1)),
            position: 0,
            profile: Profile::default(),
            hidden_sink: None,
            cpu_debug: std::env::var_os("BRISK_CPU_DEBUG").is_some(),
            max_context,
            key_cache: (0..layers).map(|_| Vec::new()).collect(),
            value_cache: (0..layers).map(|_| Vec::new()).collect(),
            conv_cache: Vec::new(),
            conv: Vec::new(),
            ssm_state: Vec::new(),
            ssm_ring: Vec::new(),
            snapshot: Snapshot::default(),
            checkpoints: Vec::new(),
            ssm_qkv: Vec::new(),
            ssm_z: Vec::new(),
            ssm_ab: Vec::new(),
            ssm_conv_out: Vec::new(),
            attention_gate: Vec::new(),
            query_gate: Vec::new(),
            hc_xn: Vec::new(),
            hc_low: Vec::new(),
            hc_gate: Vec::new(),
            hc_inject: Vec::new(),
            router: Vec::new(),
            moe_x: Vec::new(),
            moe_gate: Vec::new(),
            moe_up: Vec::new(),
            moe_out: Vec::new(),
            shared_scale: Vec::new(),
            moe_token: Vec::new(),
            moe_weight: Vec::new(),
            moe_sum: Vec::new(),
            grouped_activations: Vec::new(),
            history: Vec::new(),
            ngram_emb: Vec::new(),
            ngram_key: Vec::new(),
            ngram_value: Vec::new(),
            ngram_gated: Vec::new(),
            ngram_ring: Vec::new(),
            index_raw: Vec::new(),
            index_pooled: Vec::new(),
            index_query: Vec::new(),
            head_hidden: std::ptr::null(),
            head_logits: true,
            head_vocab: 0,
            head_x: Vec::new(),
            head_out: Vec::new(),
            qsa_keep: Vec::new(),
            qsa_sparse: false,
            inkling: None,
            mrope: Positions::new(),
            input_rows: std::ptr::null(),
            bidirectional: false,
            kv_staging: filled(MAX_BATCH * c.kv_head_count as usize * c.head_dim as usize, 0.0),
            hidden: filled(MAX_BATCH * embd, 0.0),
            normed: filled(MAX_BATCH * embd, 0.0),
            query: filled(MAX_BATCH * query_dim, 0.0),
            attended: filled(MAX_BATCH * query_dim, 0.0),
            projected: filled(MAX_BATCH * embd, 0.0),
            gate: filled(MAX_BATCH * c.feed_forward_dim as usize, 0.0),
            up: filled(MAX_BATCH * c.feed_forward_dim as usize, 0.0),
            scores: Vec::new(),
            rope_factors: Vec::new(),
            rope: Vec::new(),
            rope_local: Vec::new(),
            ple: Vec::new(),
            ple_gate: Vec::new(),
            logits: Vec::new(),
            q8_0: Vec::new(),
            q8_k: Vec::new(),
            prepared: [AlignedBytes::default(), AlignedBytes::default()],
            model: Arc::clone(&model),
        };
        if c.conv_taps != 0 {
            s.conv = filled(MAX_BATCH * 3 * embd, 0.0);
            s.conv_cache = (0..layers).map(|_| Vec::new()).collect();
        }
        if c.has_recurrent() {
            if c.ssm_state > MAX_SSM_STATE {
                return fail("qwen35: a DeltaNet state wider than 256 is not supported");
            }
            s.ssm_state = (0..layers).map(|_| Vec::new()).collect();
            s.ssm_ring = (0..layers).map(|_| Vec::new()).collect();
            for l in 0..layers {
                if !c.layer_is_recurrent(l) {
                    continue;
                }
                s.ssm_state[l] = filled(
                    c.ssm_v_heads as usize * c.ssm_state as usize * c.ssm_state as usize,
                    0.0,
                );
                s.ssm_ring[l] = filled((c.ssm_conv as usize - 1) * c.ssm_qkv_dim() as usize, 0.0);
            }
            s.ssm_qkv = filled(MAX_BATCH * c.ssm_qkv_dim() as usize, 0.0);
            s.ssm_conv_out = filled(MAX_BATCH * c.ssm_qkv_dim() as usize, 0.0);
            s.ssm_z = filled(MAX_BATCH * c.ssm_inner as usize, 0.0);
            s.ssm_ab = filled(MAX_BATCH * 2 * c.ssm_v_heads as usize, 0.0);
            s.attended.resize(MAX_BATCH * query_dim.max(c.ssm_inner as usize), 0.0);
        }
        if c.attention_gate {
            // the query projection carries each head's gate
            s.query_gate = filled(MAX_BATCH * 2 * query_dim, 0.0);
            s.attention_gate = filled(MAX_BATCH * query_dim, 0.0);
        }
        if c.gate_proj {
            s.attention_gate = filled(MAX_BATCH * query_dim, 0.0);
        }
        s.rope_factors = c.rope_factors.clone();
        if !c.rope_factors_long.is_empty()
            && c.rope_original_context != 0
            && s.max_context > c.rope_original_context as usize
        {
            // LongRoPE: the long-context factors past the original context
            s.rope_factors = c.rope_factors_long.clone();
        }
        s.rope = filled(MAX_BATCH * c.head_dim as usize, 0.0);
        s.rope_local = filled(MAX_BATCH * c.head_dim as usize, 0.0);
        if c.ple_dim != 0 {
            s.ple = filled(MAX_BATCH * c.ple_dim as usize * layers, 0.0);
            s.ple_gate = filled(MAX_BATCH * c.ple_dim as usize, 0.0);
        }
        s.logits = filled(c.vocab_size as usize, 0.0);
        if c.architecture == Architecture::Qwen4 {
            s.init_qwen4();
        }
        if c.gemma_moe() {
            s.init_gemma_moe();
        }
        if c.architecture == Architecture::Inkling2 {
            s.inkling = Some(Box::new(crate::inkling2::State::new(&model, s.max_context)));
        }
        Ok(s)
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Grows the generic forward pass's per-token scratch to `rows` tokens (a
    /// bidirectional image's batch, past MAX_BATCH). Kept for later images.
    fn reserve_rows(&mut self, rows: usize) {
        let embd = self.model.config.embedding_dim as usize;
        let have = self.hidden.len() / embd;
        if have >= rows {
            return;
        }
        for buf in [
            &mut self.hidden,
            &mut self.normed,
            &mut self.projected,
            &mut self.query,
            &mut self.attended,
            &mut self.gate,
            &mut self.up,
            &mut self.kv_staging,
            &mut self.rope,
            &mut self.rope_local,
            &mut self.ple,
            &mut self.ple_gate,
        ] {
            let per_row = buf.len() / have;
            buf.resize(per_row * rows, 0.0);
        }
    }

    fn check_tokens(&self, tokens: &[Token]) -> Result<()> {
        let vocab = self.model.config.vocab_size;
        for &token in tokens {
            if token < 0 || token as u32 >= vocab {
                return fail("token id out of range");
            }
        }
        if tokens.len() > self.max_context - self.position {
            return fail("context length exceeded");
        }
        Ok(())
    }

    /// out = x * m^T for `n` rows of x (stride m.cols); out has stride m.rows.
    pub(crate) fn multiply_one(&mut self, m: &Matrix, x: *const f32, n: usize, out: *mut f32) -> Result<()> {
        self.multiply(&[Target { matrix: m, out }], x, n)
    }

    /// Several matrices applied to the same x in one pass (one activation
    /// quantisation, one pool dispatch). All must have the same cols.
    pub(crate) fn multiply(&mut self, targets: &[Target], x: *const f32, n: usize) -> Result<()> {
        struct Plan {
            chunk: usize,
            first_task: usize,
            activations: *const u8,
            kernels: Option<KernelSet>,
        }
        // SAFETY: `activations` is only read by the tasks.
        unsafe impl Sync for Plan {}
        let start = Instant::now();
        let cols = targets[0].matrix.cols;
        let threads = self.pool.size();

        let mut plans: Vec<Plan> = Vec::with_capacity(targets.len());
        let mut total_tasks = 0;
        for t in targets {
            let m = t.matrix;
            if m.cols != cols {
                return fail("fused multiply needs matrices with the same input size");
            }
            let chunk = chunk_rows(m, n, threads);
            plans.push(Plan {
                chunk,
                first_task: total_tasks,
                activations: std::ptr::null(),
                kernels: None,
            });
            total_tasks += m.rows.div_ceil(chunk);
        }

        // Quantise the activations once per format the targets take.
        let quantize_start = Instant::now();
        let mut have_q8_0 = false;
        let mut have_q8_k = false;
        for t in targets {
            let format = t.matrix.format;
            if format == WeightFormat::F32 {
                continue;
            }
            let blocks = format.activation_blocks(cols);
            if format.takes_q8_k() && !have_q8_k {
                // The targets sharing this quantisation must want the same width (a BitNet layer's matrices all do).
                let bits = format.activation_bits();
                for u in targets {
                    let f = u.matrix.format;
                    if f != WeightFormat::F32 && f.takes_q8_k() && f.activation_bits() != bits {
                        return fail("fused multiply mixes activation widths");
                    }
                }
                self.q8_k.resize(n * blocks, ZERO_Q8_K);
                let q = Shared::of(&mut self.q8_k);
                let xs = Shared(x.cast_mut());
                // SAFETY: task r quantises activation row r into its own blocks.
                self.pool.run(n, &|r| unsafe {
                    quant::quantize_q8_k(xs.at(r * cols), q.at(r * blocks), cols, bits)
                });
                have_q8_k = true;
            } else if !format.takes_q8_k() && !have_q8_0 {
                self.q8_0.resize(n * blocks, ZERO_Q8_0);
                let q = Shared::of(&mut self.q8_0);
                let xs = Shared(x.cast_mut());
                // SAFETY: as above.
                self.pool.run(n, &|r| unsafe {
                    quant::quantize_q8_0(xs.at(r * cols), q.at(r * blocks), cols)
                });
                have_q8_0 = true;
            }
        }
        add_time(&mut self.profile.quantize, quantize_start);

        // Kernels and, for batched passes, their rearranged activations (shared
        // between targets with the same kernel set; at most two distinct sets).
        let mut prepared_used = 0;
        for i in 0..targets.len() {
            let m = targets[i].matrix;
            if m.format == WeightFormat::F32 {
                continue;
            }
            let kernels = dispatch::kernels_for(m.format).expect("a quantised format has kernels");
            plans[i].kernels = Some(kernels);
            plans[i].activations = if m.format.takes_q8_k() {
                self.q8_k.as_ptr().cast()
            } else {
                self.q8_0.as_ptr().cast()
            };
            if (n > 1 || kernels.prepared_matvec) && kernels.prepare.is_some() {
                let mut shared = false;
                for j in 0..i {
                    if shared {
                        break;
                    }
                    if plans[j]
                        .kernels
                        .is_some_and(|k| k.prepare.map(|f| f as usize) == kernels.prepare.map(|f| f as usize))
                        && targets[j].matrix.format == m.format
                    {
                        plans[i].activations = plans[j].activations;
                        shared = true;
                    }
                }
                if !shared {
                    if prepared_used == 2 {
                        return fail("fused multiply supports at most two kernel sets");
                    }
                    let blocks = m.format.activation_blocks(cols);
                    let buffer = &mut self.prepared[prepared_used];
                    prepared_used += 1;
                    // SAFETY: the kernel set's own size function and preparation, of
                    // n rows of the activations quantised above.
                    unsafe {
                        buffer.resize((kernels.prepared_bytes.unwrap_unchecked())(n, blocks));
                        (kernels.prepare.unwrap_unchecked())(
                            plans[i].activations.cast(),
                            n,
                            blocks,
                            buffer.as_mut_ptr().cast(),
                        );
                    }
                    plans[i].activations = buffer.as_ptr();
                }
            }
        }

        let plans = &plans;
        let xs = Shared(x.cast_mut());
        self.pool.run(total_tasks, &|task| {
            let mut i = targets.len() - 1;
            while plans[i].first_task > task {
                i -= 1;
            }
            let m = targets[i].matrix;
            let plan = &plans[i];
            let begin = (task - plan.first_task) * plan.chunk;
            let end = m.rows.min(begin + plan.chunk);
            // SAFETY: task covers its own rows [begin, end) of target i's output.
            unsafe {
                multiply_rows(
                    m,
                    plan.kernels.as_ref(),
                    plan.activations,
                    xs.ptr(),
                    n,
                    targets[i].out,
                    begin,
                    end,
                );
            }
        });
        add_time(&mut self.profile.matmul, start);
        Ok(())
    }

    pub(crate) fn reset_recurrent(&mut self) {
        for st in &mut self.ssm_state {
            st.fill(0.0);
        }
        for ring in &mut self.ssm_ring {
            ring.fill(0.0);
        }
        self.ngram_ring.fill(0.0);
        self.snapshot.count = 0;
    }

    /// Qwen3.5's Gated DeltaNet layer (also Qwen4's) for the batch's n tokens
    /// at position, its input x already normalised in `normed`:
    /// q|k|v = W_qkv x through a causal conv over the last ssm_conv inputs
    /// and a SiLU; per head, q and k are L2-normalised and the state S (values
    /// x keys) takes the delta rule S = exp(g) S + k (v - S k)^T beta, o = S q,
    /// with g = softplus(alpha + dt_bias) * A and beta = sigmoid(beta); the
    /// output is RMS-normalised per head, gated by SiLU (Qwen4: sigmoid) of
    /// W_gate x, and projected. Tokens run in order (the recurrence), heads in
    /// parallel.
    pub(crate) fn forward_recurrent(&mut self, l: usize, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let layer = &model.layers[l];
        let qkv_dim = c.ssm_qkv_dim() as usize;
        let heads = c.ssm_v_heads as usize;
        let dim = c.ssm_state as usize;
        let taps = c.ssm_conv as usize;
        let k_off = c.ssm_k_heads as usize * dim;
        let v_off = 2 * k_off;
        let k_heads = c.ssm_k_heads as usize;
        let eps = c.rms_epsilon;
        let inner = c.ssm_inner as usize;

        let ab = Shared::of(&mut self.ssm_ab);
        let targets = [
            Target {
                matrix: &layer.ssm_qkv,
                out: self.ssm_qkv.as_mut_ptr(),
            },
            Target {
                matrix: &layer.ssm_gate,
                out: self.ssm_z.as_mut_ptr(),
            },
            Target {
                matrix: &layer.ssm_alpha,
                out: ab.0,
            },
            Target {
                matrix: &layer.ssm_beta,
                out: ab.at(MAX_BATCH * heads),
            },
        ];
        let normed = self.normed.as_ptr();
        self.multiply(&targets, normed, n)?;

        let timed = Instant::now();
        let qkv = Shared::of(&mut self.ssm_qkv);
        let ring = Shared::of(&mut self.ssm_ring[l]);
        // The conv: input i of token t is the batch's token t - (taps - 1) + i, or the ring's.
        let input_row = move |t: isize| -> *const f32 {
            if t >= 0 {
                return qkv.at(t as usize * qkv_dim);
            }
            ring.at((t + taps as isize - 1) as usize * qkv_dim)
        };
        let conv_out = Shared::of(&mut self.ssm_conv_out);
        let conv_weight = Shared(layer.ssm_conv_weight.as_ptr().cast_mut());
        // SAFETY: task t writes its own conv_out row and reads the inputs.
        self.pool.run(n, &|t| unsafe {
            // The shape in locals (not read through the closure's captures on
            // every iteration), the row and inputs as slices.
            let (taps, qkv_dim) = (taps, qkv_dim);
            let out = std::slice::from_raw_parts_mut(conv_out.at(t * qkv_dim), qkv_dim);
            out.fill(0.0);
            for i in 0..taps {
                let input =
                    std::slice::from_raw_parts(input_row(t as isize - (taps as isize - 1) + i as isize), qkv_dim);
                // The tap's weights, every `taps`-th of the row-major kernel.
                let w = conv_weight.at(i).cast_const();
                for (ch, (o, &x)) in out.iter_mut().zip(input).enumerate() {
                    *o = fmadd(*w.add(ch * taps), x, *o);
                }
            }
            for v in out.iter_mut() {
                *v = *v / (1.0 + (-*v).exp());
            }
        });
        // The snapshots: states as they are before each of the batch's last tokens (first_snapshot on).
        let first_snapshot = n - n.min(SNAPSHOT_STEPS);
        let layer_count = self.ssm_state.len();
        self.snapshot.state.resize_with(SNAPSHOT_STEPS, Vec::new);
        self.snapshot.ring.resize_with(SNAPSHOT_STEPS, Vec::new);
        let ring_len = self.ssm_ring[l].len();
        for t in first_snapshot..n {
            self.snapshot.state[t - first_snapshot].resize_with(layer_count, Vec::new);
            self.snapshot.ring[t - first_snapshot].resize_with(layer_count, Vec::new);
            let ring_before = &mut self.snapshot.ring[t - first_snapshot][l];
            ring_before.resize(ring_len, 0.0);
            for i in 0..taps.saturating_sub(1) {
                // the taps - 1 inputs before token t
                let src = input_row(t as isize - (taps as isize - 1) + i as isize);
                // SAFETY: a row of qkv_dim floats (the batch's or the ring's), into the snapshot.
                unsafe {
                    std::ptr::copy_nonoverlapping(src, ring_before.as_mut_ptr().add(i * qkv_dim), qkv_dim);
                }
            }
        }
        let q_scale = 1.0f32 / (dim as f32).sqrt();
        let ab = Shared::of(&mut self.ssm_ab);
        let attended = Shared::of(&mut self.attended);
        let z = Shared::of(&mut self.ssm_z);
        let ssm_a = layer.ssm_a.as_slice();
        let dt_bias = layer.ssm_dt_bias.as_slice();
        let ssm_norm = layer.ssm_norm.as_slice();
        let sigmoid_gate = c.ssm_sigmoid_gate;
        for t in 0..n {
            if t >= first_snapshot {
                self.snapshot.state[t - first_snapshot][l].clone_from(&self.ssm_state[l]);
            }
            let state = Shared::of(&mut self.ssm_state[l]);
            // SAFETY: task h updates its own head's state block and output row slice.
            self.pool.run(heads, &|h| unsafe {
                let row = conv_out.at(t * qkv_dim);
                // q, k and d for this head, written before they are read (left
                // uninitialised, as the C++ stack arrays were).
                let mut q = std::mem::MaybeUninit::<[f32; MAX_SSM_STATE as usize]>::uninit();
                let mut k = std::mem::MaybeUninit::<[f32; MAX_SSM_STATE as usize]>::uninit();
                let mut d = std::mem::MaybeUninit::<[f32; MAX_SSM_STATE as usize]>::uninit();
                let (q, k, d) = (
                    q.as_mut_ptr().cast::<f32>(),
                    k.as_mut_ptr().cast::<f32>(),
                    d.as_mut_ptr().cast::<f32>(),
                );
                // The reductions below (`sum += a * b`) were vectorised by clang
                // with their additions kept in order: over the first dim & !3
                // values the products are rounded and added one by one (`fmul.4s`
                // then `fadd`s), and only the scalar tail fuses them (`fmadd`).
                let vectorised = dim & !3;
                let l2 = |src: *const f32, dst: *mut f32, extra: f32| {
                    let mut sum = 0.0f32;
                    for i in 0..vectorised {
                        let v = *src.add(i);
                        sum += v * v;
                    }
                    for i in vectorised..dim {
                        let v = *src.add(i);
                        sum = fmadd(v, v, sum);
                    }
                    let inv = extra / (sum + eps).sqrt();
                    for i in 0..dim {
                        *dst.add(i) = *src.add(i) * inv;
                    }
                };
                let kh = h % k_heads; // fewer key heads than value heads: tiled (Qwen4)
                l2(row.add(kh * dim), q, q_scale);
                l2(row.add(k_off + kh * dim), k, 1.0);
                let v = row.add(v_off + h * dim);
                let alpha = *ab.at(t * heads + h) + dt_bias[h];
                let softplus = if alpha > 20.0 { alpha } else { alpha.exp().ln_1p() };
                let decay = (softplus * ssm_a[h]).exp();
                let beta = 1.0f32 / (1.0 + (-*ab.at(MAX_BATCH * heads + t * heads + h)).exp());
                let s = state.at(h * dim * dim); // S[j][i]: value j, key i
                for j in 0..dim {
                    let sj = s.add(j * dim);
                    let mut sk = 0.0f32;
                    for i in 0..vectorised {
                        *sj.add(i) *= decay;
                        sk += *sj.add(i) * *k.add(i);
                    }
                    for i in vectorised..dim {
                        *sj.add(i) *= decay;
                        sk = fmadd(*sj.add(i), *k.add(i), sk);
                    }
                    *d.add(j) = (*v.add(j) - sk) * beta;
                }
                let o = attended.at(t * inner + h * dim);
                for j in 0..dim {
                    let sj = s.add(j * dim);
                    let dj = *d.add(j);
                    let mut oj = 0.0f32;
                    for i in 0..vectorised {
                        *sj.add(i) = fmadd(*k.add(i), dj, *sj.add(i));
                        oj += *sj.add(i) * *q.add(i);
                    }
                    for i in vectorised..dim {
                        *sj.add(i) = fmadd(*k.add(i), dj, *sj.add(i));
                        oj = fmadd(*sj.add(i), *q.add(i), oj);
                    }
                    *o.add(j) = oj;
                }
                // Gated norm: RMS over the head, the shared weight, times SiLU (Qwen4: sigmoid) of the gate.
                rms_norm_raw(o, dim, ssm_norm, eps, o);
                let zr = z.at(t * inner + h * dim);
                if sigmoid_gate {
                    for j in 0..dim {
                        *o.add(j) *= 1.0f32 / (1.0 + (-*zr.add(j)).exp());
                    }
                } else {
                    for j in 0..dim {
                        let zj = *zr.add(j);
                        *o.add(j) *= zj / (1.0 + (-zj).exp());
                    }
                }
            });
        }
        // The ring: the last taps - 1 inputs seen. Copied through a temporary
        // where it reads itself (a batch shorter than the ring), as the C++
        // copy_n did front to back.
        for i in 0..taps.saturating_sub(1) {
            let src = input_row(n as isize - (taps as isize - 1) + i as isize);
            // SAFETY: rows of qkv_dim floats; a ring row may be copied onto an
            // earlier ring row (src is never before dst), which copy handles.
            unsafe { std::ptr::copy(src, ring.at(i * qkv_dim), qkv_dim) };
        }
        self.snapshot.first = self.position + first_snapshot;
        self.snapshot.count = n - first_snapshot;
        let ssm_out = &layer.ssm_out;
        let attended = self.attended.as_ptr();
        let projected = self.projected.as_mut_ptr();
        let result = self.multiply_one(ssm_out, attended, n, projected);
        // The C++ timer covered the output projection too (counted in matmul as well).
        add_time(&mut self.profile.attention, timed);
        result
    }

    /// A full-attention layer for the batch's n tokens: Q/K/V from `normed`,
    /// the cache updated, causal attention (sliding, gated or sparse as the
    /// model has it), the output projection into `projected`.
    pub(crate) fn forward_attention(&mut self, l: usize, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let layer = &model.layers[l];
        let position = self.position;
        let length = position + n; // positions visible to the last token of the batch
        // Qwen4's sparse attention: the indexer picks each token's blocks (or finds the attention dense).
        let qsa = c.architecture == Architecture::Qwen4 && layer.index_q.rows != 0;
        self.qsa_sparse = false;
        if qsa {
            self.qsa_select(l, n)?;
        }
        let head_dim = c.head_dim_of(l) as usize;
        let head_count = c.head_count as usize;
        let query_dim = head_count * head_dim;
        let kv_head_count = c.kv_head_count_of(l) as usize;
        let heads_per_kv = head_count / kv_head_count;
        let kv_dim = kv_head_count * head_dim;
        let attention_scale = if c.attention_scale != 0.0 {
            c.attention_scale
        } else {
            1.0f32 / (head_dim as f32).sqrt()
        };
        let eps = c.rms_epsilon;
        // A layer without its own K/V reads the cache of an earlier layer of its kind (Gemma 4).
        let kv_layer = c.kv_layer_of(l);
        let own_kv = kv_layer == l;
        let max_context = self.max_context;
        if self.key_cache[kv_layer].is_empty() {
            self.key_cache[kv_layer] = filled(kv_head_count * max_context * head_dim, 0);
            self.value_cache[kv_layer] = filled(kv_head_count * max_context * head_dim, 0);
        }
        // Row p of key/value head kv in this layer's cache.
        let keys = Shared::of(&mut self.key_cache[kv_layer]);
        let values = Shared::of(&mut self.value_cache[kv_layer]);
        let cache_row = move |cache: Shared<u16>, kv: usize, p: usize| cache.at((kv * max_context + p) * head_dim);
        // New keys and values are produced as [token][kv_dim] rows, then copied into the head-major cache.
        let new_keys = Shared::of(&mut self.kv_staging);
        let new_values = Shared::of(&mut self.projected); // free until the attention output projection
        let query = Shared::of(&mut self.query);
        let normed = self.normed.as_ptr();

        if c.attention_gate {
            // Qwen3.5: each head's query is followed by its gate in the projection's output.
            let query_gate = Shared::of(&mut self.query_gate);
            let qkv = [
                Target {
                    matrix: &layer.query,
                    out: query_gate.0,
                },
                Target {
                    matrix: &layer.key,
                    out: new_keys.0,
                },
                Target {
                    matrix: &layer.value,
                    out: new_values.0,
                },
            ];
            self.multiply(&qkv, normed, n)?;
            let attention_gate = Shared::of(&mut self.attention_gate);
            // SAFETY: task t copies its own token's rows.
            self.pool.run(n, &|t| unsafe {
                for h in 0..head_count {
                    let src = query_gate.at(t * 2 * query_dim + h * 2 * head_dim);
                    std::ptr::copy_nonoverlapping(src, query.at(t * query_dim + h * head_dim), head_dim);
                    std::ptr::copy_nonoverlapping(
                        src.add(head_dim),
                        attention_gate.at(t * query_dim + h * head_dim),
                        head_dim,
                    );
                }
            });
        } else if own_kv {
            let qkv = [
                Target {
                    matrix: &layer.query,
                    out: query.0,
                },
                Target {
                    matrix: &layer.key,
                    out: new_keys.0,
                },
                Target {
                    matrix: &layer.value,
                    out: new_values.0,
                },
            ];
            if c.gate_proj {
                // Muse Glimmer: the output gate's projection reads the same input.
                let gate = Shared::of(&mut self.attention_gate);
                let mut targets = qkv.to_vec();
                targets.push(Target {
                    matrix: &layer.attention_gate,
                    out: gate.0,
                });
                self.multiply(&targets, normed, n)?;
            } else {
                self.multiply(&qkv, normed, n)?;
            }
        } else {
            self.multiply_one(&layer.query, normed, n, query.0)?;
        }

        let phase = Instant::now();
        let slides = c.layer_slides(l);
        let has_rope = c.layer_has_rope(l);
        let rope_dim_of = c.rope_dim_of() as usize;
        let neox = c.rope_neox;
        let rope_table = if slides {
            Shared::of(&mut self.rope_local)
        } else {
            Shared::of(&mut self.rope)
        };
        let query_bias = layer.query_bias.as_slice();
        let key_bias = layer.key_bias.as_slice();
        let value_bias = layer.value_bias.as_slice();
        let query_norm = layer.query_norm.as_slice();
        let key_norm = layer.key_norm.as_slice();
        let value_norm = c.value_norm;
        // SAFETY: task t transforms its own token's query, key and value rows
        // and writes its own position's cache rows.
        self.pool.run(n, &|t| unsafe {
            // The rotated width: the layer's head size, or the model's partial rotary dimension.
            let rope_dim = if !has_rope {
                0
            } else if slides {
                head_dim
            } else {
                rope_dim_of.min(head_dim)
            };
            let rope = std::slice::from_raw_parts(rope_table.at(t * rope_dim), rope_dim);
            if !query_bias.is_empty() {
                add_bias(query.at(t * query_dim), query_dim, query_bias);
                add_bias(new_keys.at(t * kv_dim), kv_dim, key_bias);
                add_bias(new_values.at(t * kv_dim), kv_dim, value_bias);
            }
            for h in 0..head_count {
                let q = query.at(t * query_dim + h * head_dim);
                if !query_norm.is_empty() {
                    rms_norm_raw(q, head_dim, query_norm, eps, q);
                }
                apply_rope_raw(q, rope, neox);
            }
            if !own_kv {
                return;
            }
            for h in 0..kv_head_count {
                let k = new_keys.at(t * kv_dim + h * head_dim);
                let v = new_values.at(t * kv_dim + h * head_dim);
                if !key_norm.is_empty() {
                    rms_norm_raw(k, head_dim, key_norm, eps, k);
                }
                if value_norm {
                    rms_norm_raw(v, head_dim, &[], eps, v); // Gemma 4: V normalised, no weight
                }
                apply_rope_raw(k, rope, neox);
                fk::store_f16(k, cache_row(keys, h, position + t), head_dim);
                fk::store_f16(v, cache_row(values, h, position + t), head_dim);
            }
        });
        add_time(&mut self.profile.norm_rope, phase);

        let phase = Instant::now();
        // Causal attention: token t of the batch sees positions 0 to position + t.
        // One task covers a key/value head and up to TOKEN_TILE consecutive
        // tokens, so each cached row is read once for all their query heads.
        const TOKEN_TILE: usize = 16; // wide, so the cache is streamed once per 16 tokens, not per 4
        let token_tiles = n.div_ceil(TOKEN_TILE);
        let scores_all = Shared::of(&mut self.scores);
        let attended = Shared::of(&mut self.attended);
        let qsa_sparse = self.qsa_sparse;
        let qsa_keep = Shared::of(&mut self.qsa_keep);
        let sliding_window = c.sliding_window as usize;
        let qsa_block = c.qsa_block as usize;
        let qsa_budget = c.qsa_budget as usize;
        // A bidirectional image (Gemma 4): its tokens see the whole batch in the sliding layers.
        let both_ways = self.bidirectional && slides;
        // SAFETY: task (tile, kv) writes the score rows and attended slices of its
        // tokens' query heads of that kv head, and reads the cache.
        self.pool.run(token_tiles * kv_head_count, &|task| unsafe {
            let tile = task / kv_head_count;
            let kv = task % kv_head_count;
            let t0 = tile * TOKEN_TILE;
            let t1 = n.min(t0 + TOKEN_TILE);
            // positions seen by the tile's last token
            let visible_last = if both_ways { length } else { position + t1 };
            // Scores: one row per (token, query head) of the tile.
            let scores = scores_all.at((t0 * head_count + kv * heads_per_kv) * length);
            let score_row = |t: usize, g: usize| scores.add(((t - t0) * head_count + g) * length);

            // All the tile's queries (each token's heads for this key/value
            // head) against every position the last token sees; positions a
            // token cannot see are computed too but ignored by its softmax.
            let mut queries = [std::ptr::null::<f32>(); TOKEN_TILE * MAX_HEADS_PER_KV as usize];
            let mut rows_out = [std::ptr::null_mut::<f32>(); TOKEN_TILE * MAX_HEADS_PER_KV as usize];
            let mut nq = 0;
            for t in t0..t1 {
                for g in 0..heads_per_kv {
                    queries[nq] = query.at(t * query_dim + (kv * heads_per_kv + g) * head_dim);
                    rows_out[nq] = score_row(t, g);
                    nq += 1;
                }
            }
            fk::scores_f32(
                queries.as_ptr(),
                nq,
                cache_row(keys, kv, 0),
                head_dim,
                visible_last,
                head_dim,
                attention_scale,
                rows_out.as_ptr(),
            );
            for t in t0..t1 {
                let own = position + t + 1;
                // A sliding-window layer sees only the last `sliding_window` positions
                // (and, in a bidirectional image, every later one of the batch).
                let start = if slides && own > sliding_window {
                    own - sliding_window
                } else {
                    0
                };
                let visible = if both_ways { length } else { own };
                // Sparse (Qwen4): only the token's chosen complete blocks and its incomplete one.
                let visible_blocks = if qsa { visible / qsa_block } else { 0 };
                if qsa_sparse && visible_blocks > qsa_budget / qsa_block {
                    let keep = qsa_keep.at(t * (length / qsa_block));
                    for g in 0..heads_per_kv {
                        let row = score_row(t, g);
                        let mut max = f32::NEG_INFINITY;
                        for p in 0..visible {
                            if p < visible_blocks * qsa_block && *keep.add(p / qsa_block) == 0 {
                                *row.add(p) = f32::NEG_INFINITY;
                            }
                            max = cxx_max(max, *row.add(p));
                        }
                        let mut sum = 0.0f64;
                        for p in 0..visible {
                            *row.add(p) = (*row.add(p) - max).exp(); // exp(-inf) = 0
                            sum += *row.add(p) as f64;
                        }
                        for p in 0..visible {
                            *row.add(p) = (*row.add(p) as f64 / sum) as f32;
                        }
                    }
                } else {
                    for g in 0..heads_per_kv {
                        fk::softmax_f32(score_row(t, g).add(start), visible - start);
                    }
                }
                fk::weighted_sum_f32(
                    cache_row(values, kv, start),
                    head_dim,
                    visible - start,
                    score_row(t, 0).add(start),
                    length,
                    heads_per_kv,
                    head_dim,
                    attended.at(t * query_dim + kv * heads_per_kv * head_dim),
                );
            }
        });
        add_time(&mut self.profile.attention, phase);
        if !layer.attention_sub_norm.is_empty() {
            let timed = Instant::now();
            let sub_norm = layer.attention_sub_norm.as_slice();
            // SAFETY: task t normalises its own row.
            self.pool.run(n, &|t| unsafe {
                let a = attended.at(t * query_dim);
                rms_norm_raw(a, query_dim, sub_norm, eps, a);
            });
            add_time(&mut self.profile.norm_rope, timed);
        }
        if c.attention_gate || c.gate_proj {
            let gate = Shared::of(&mut self.attention_gate);
            // SAFETY: task t gates its own row.
            self.pool.run(n, &|t| unsafe {
                let a = attended.at(t * query_dim);
                let g = gate.at(t * query_dim);
                for i in 0..query_dim {
                    *a.add(i) *= 1.0f32 / (1.0 + (-*g.add(i)).exp());
                }
            });
        }
        let projected = self.projected.as_mut_ptr();
        self.multiply_one(&layer.attention_output, attended.0, n, projected)
    }

    fn eval_batch(&mut self, tokens: &[Token], all_logits: bool) -> Result<()> {
        if self.model.config.architecture == Architecture::Qwen4 {
            return self.eval_batch_qwen4(tokens, all_logits);
        }
        if self.model.config.architecture == Architecture::Inkling2 {
            return self.eval_batch_inkling(tokens, all_logits);
        }
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let n = tokens.len();
        let embd = c.embedding_dim as usize;
        let eps = c.rms_epsilon;
        let post_eps = c.post_eps();
        let position = self.position;

        let length = position + n; // positions visible to the last token of the batch
        // Gemma 4's sliding layers have smaller heads than its global ones; the
        // buffers are sized for the larger (c.head_dim), the tables per kind.
        let head_dim_local = if c.head_dim_local != 0 {
            c.head_dim_local
        } else {
            c.head_dim
        } as usize;

        // Angles are built by repeated multiplication, as llama.cpp does, so the
        // rounding matches. The per-frequency factors (Llama 3's scaling, Gemma
        // 4's proportional RoPE) apply to the global layers only.
        let build_rope = |table: &mut [f32], factors_of: &[f32], dim: usize, base: f32, scale: f32, factors: bool| {
            let theta_scale = base.powf(-2.0f32 / dim as f32);
            for t in 0..n {
                let mut theta = (position + t) as f32 * scale;
                let rope = &mut table[t * dim..];
                for i in 0..dim / 2 {
                    let angle = if factors && !factors_of.is_empty() {
                        theta / factors_of[i]
                    } else {
                        theta
                    };
                    let (sin, cos) = sin_cos(angle);
                    rope[2 * i] = cos * c.rope_attn_factor;
                    rope[2 * i + 1] = sin * c.rope_attn_factor;
                    theta *= theta_scale;
                }
            }
        };
        if self.input_rows.is_null() {
            self.mrope.place_text(position, n);
        }
        if self.mrope.active_before(position + n) {
            // An image is in the sequence: each token's rotary position from `mrope`.
            let dim = c.rope_dim_of() as usize;
            for t in 0..n {
                mrope::angles(
                    self.mrope.at(position + t),
                    c.rope_sections,
                    dim,
                    c.rope_base,
                    c.rope_scale,
                    c.rope_attn_factor,
                    &mut self.rope[t * dim..(t + 1) * dim],
                );
            }
        } else {
            build_rope(
                &mut self.rope,
                &self.rope_factors,
                c.rope_dim_of() as usize,
                c.rope_base,
                c.rope_scale,
                true,
            );
        }
        if c.sliding_window != 0 {
            build_rope(&mut self.rope_local, &[], head_dim_local, c.rope_base_local, 1.0, false);
        }

        if !self.input_rows.is_null() {
            // SAFETY: eval_image's rows, n of embd floats for this batch.
            let rows = unsafe { std::slice::from_raw_parts(self.input_rows, n * embd) };
            self.hidden[..n * embd].copy_from_slice(rows);
            if c.embedding_norm {
                // Muse Glimmer normalises an image's rows as it does token embeddings
                for t in 0..n {
                    let p = self.hidden[t * embd..].as_mut_ptr();
                    // SAFETY: normalised in place, a row of embd floats.
                    unsafe { rms_norm_raw(p, embd, &[], c.rms_epsilon, p) };
                }
            }
        } else {
            for t in 0..n {
                let h = &mut self.hidden[t * embd..(t + 1) * embd];
                embedding_row(&model.token_embedding, tokens[t] as usize, h);
                if c.embedding_scale != 1.0 {
                    for v in h.iter_mut() {
                        *v *= c.embedding_scale;
                    }
                }
                if c.embedding_norm {
                    let p = h.as_mut_ptr();
                    // SAFETY: normalised in place, a row of embd floats.
                    unsafe { rms_norm_raw(p, embd, &[], c.rms_epsilon, p) };
                }
            }
        }
        self.scores.resize(n * c.head_count as usize * length, 0.0);

        // Gemma 4's per-layer embedding inputs: for each layer, the projected
        // (and normalised) input embedding plus the token's row of the
        // per-layer table, both scaled, averaged with 1/sqrt(2).
        let ple_dim = c.ple_dim as usize;
        let ple_all = ple_dim * c.layer_count as usize;
        let hidden = Shared::of(&mut self.hidden);
        let normed = Shared::of(&mut self.normed);
        let projected = Shared::of(&mut self.projected);
        if ple_dim != 0 {
            let ple = Shared::of(&mut self.ple);
            self.multiply_one(&model.ple_model_proj, hidden.0, n, ple.0)?;
            let proj_scale = 1.0f32 / (embd as f32).sqrt();
            let table_scale = (ple_dim as f32).sqrt();
            let proj_norm = model.ple_proj_norm.as_slice();
            let layer_count = c.layer_count as usize;
            let table = &model.ple_token_embedding;
            // SAFETY: task t writes its own token's per-layer inputs.
            self.pool.run(n, &|t| unsafe {
                let mut row = filled(ple_all, 0.0f32);
                embedding_row(table, tokens[t] as usize, &mut row);
                for l in 0..layer_count {
                    let slice = ple.at(t * ple_all + l * ple_dim);
                    for i in 0..ple_dim {
                        *slice.add(i) *= proj_scale;
                    }
                    rms_norm_raw(slice, ple_dim, proj_norm, eps, slice);
                    for i in 0..ple_dim {
                        // 0.70710678 as the C++ spelled it (the same float as FRAC_1_SQRT_2).
                        #[allow(clippy::approx_constant)]
                        let half_sqrt2 = 0.70710678f32;
                        *slice.add(i) = fmadd(row[l * ple_dim + i], table_scale, *slice.add(i)) * half_sqrt2;
                    }
                }
            });
        }

        let norm_rows = |s: &mut Session, weight: &[f32]| {
            let timed = Instant::now();
            // SAFETY: task t normalises its own row.
            s.pool.run(n, &|t| unsafe {
                rms_norm_raw(hidden.at(t * embd), embd, weight, eps, normed.at(t * embd))
            });
            add_time(&mut s.profile.norm_rope, timed);
        };

        for l in 0..model.layers.len() {
            let layer = &model.layers[l];
            if c.layer_is_recurrent(l) {
                norm_rows(self, layer.attention_norm.as_slice());
                self.forward_recurrent(l, n)?;
            } else if c.layer_is_conv(l) {
                // LFM2 short convolution: [b | c | x] = in_proj(norm(h)); bx = b * x is the
                // conv's state, kept per position; out = c * conv(bx) over the last
                // conv_taps positions (kernel w[d][k], oldest first), then out_proj.
                let taps = c.conv_taps as usize;
                if self.conv_cache[l].is_empty() {
                    self.conv_cache[l] = filled(self.max_context * embd, 0);
                }
                norm_rows(self, layer.attention_norm.as_slice());
                let conv = Shared::of(&mut self.conv);
                self.multiply_one(&layer.conv_in, normed.0, n, conv.0)?;
                {
                    let timed = Instant::now();
                    let bx_cache = Shared::of(&mut self.conv_cache[l]);
                    // the state first, every token's bx before any reads it
                    // SAFETY: task t writes its own token's x and cache row.
                    self.pool.run(n, &|t| unsafe {
                        let b = conv.at(t * 3 * embd);
                        let x = conv.at(t * 3 * embd + 2 * embd); // x is overwritten with b * x
                        for d in 0..embd {
                            *x.add(d) *= *b.add(d);
                        }
                        fk::store_f16(x, bx_cache.at((position + t) * embd), embd);
                    });
                    let attended = Shared::of(&mut self.attended);
                    let conv_weight = Shared(layer.conv_weight.as_ptr().cast_mut());
                    // SAFETY: task t writes its own attended row and reads the cache.
                    self.pool.run(n, &|t| unsafe {
                        let gate = conv.at(t * 3 * embd + embd); // c
                        let pos = position + t;
                        let out = attended.at(t * embd);
                        for d in 0..embd {
                            *out.add(d) = 0.0;
                        }
                        let (taps, embd) = (taps, embd);
                        let mut row = filled(embd, 0.0f32);
                        let out_row = std::slice::from_raw_parts_mut(out, embd);
                        for k in 0..taps {
                            if pos + k + 1 < taps {
                                continue; // before the start: zero state
                            }
                            fk::load_f16(bx_cache.at((pos + k + 1 - taps) * embd), row.as_mut_ptr(), embd);
                            for d in 0..embd {
                                out_row[d] = fmadd(*conv_weight.at(d * taps + k), row[d], out_row[d]);
                            }
                        }
                        for d in 0..embd {
                            *out.add(d) *= *gate.add(d);
                        }
                    });
                    add_time(&mut self.profile.attention, timed);
                }
                let attended = self.attended.as_ptr();
                self.multiply_one(&layer.conv_out, attended, n, projected.0)?;
            } else {
                norm_rows(self, layer.attention_norm.as_slice());
                self.forward_attention(l, n)?;
            }
            {
                let timed = Instant::now();
                let post_norm = layer.attention_post_norm.as_slice();
                let ffn_norm = layer.feed_forward_norm.as_slice();
                // SAFETY: task t updates its own token's rows.
                self.pool.run(n, &|t| unsafe {
                    let h = hidden.at(t * embd);
                    let p = projected.at(t * embd);
                    if !post_norm.is_empty() {
                        rms_norm_raw(p, embd, post_norm, post_eps, p);
                    }
                    for i in 0..embd {
                        *h.add(i) += *p.add(i);
                    }
                    rms_norm_raw(h, embd, ffn_norm, eps, normed.at(t * embd));
                });
                add_time(&mut self.profile.norm_rope, timed);
            }
            let gate = Shared::of(&mut self.gate);
            let up = Shared::of(&mut self.up);
            {
                let gate_up = [
                    Target {
                        matrix: &layer.gate,
                        out: gate.0,
                    },
                    Target {
                        matrix: &layer.up,
                        out: up.0,
                    },
                ];
                self.multiply(&gate_up, normed.0, n)?;
            }
            {
                let timed = Instant::now();
                let ff_l = c.ff_dim_of(l) as usize;
                let bitnet = c.architecture == Architecture::BitNet;
                let gelu = c.gelu;
                let sub_norm = layer.feed_forward_sub_norm.as_slice();
                // SAFETY: task t activates its own token's rows.
                self.pool.run(n, &|t| unsafe {
                    let g = gate.at(t * ff_l);
                    let u = up.at(t * ff_l);
                    if bitnet {
                        for i in 0..ff_l {
                            let r = cxx_max(*g.add(i), 0.0);
                            *g.add(i) = r * r * *u.add(i);
                        }
                    } else if gelu {
                        fk::gelu_mul_f32(g, u, ff_l);
                    } else {
                        fk::silu_mul_f32(g, u, ff_l);
                    }
                    if !sub_norm.is_empty() {
                        rms_norm_raw(g, ff_l, sub_norm, eps, g);
                    }
                });
                add_time(&mut self.profile.activation, timed);
            }
            self.multiply_one(&layer.down, gate.0, n, projected.0)?;
            let gemma_moe = c.gemma_moe();
            if gemma_moe {
                self.forward_gemma_moe(l, n)?;
            }
            {
                let timed = Instant::now();
                let post_norm = layer.feed_forward_post_norm.as_slice();
                let mlp_post = layer.mlp_post_norm.as_slice();
                let moe_sum = Shared::of(&mut self.moe_sum);
                // SAFETY: task t updates its own token's rows.
                self.pool.run(n, &|t| unsafe {
                    let h = hidden.at(t * embd);
                    let p = projected.at(t * embd);
                    if gemma_moe {
                        // Gemma 4's MoE: the MLP's output post-normed, plus the routed experts'.
                        rms_norm_raw(p, embd, mlp_post, eps, p);
                        let m = moe_sum.at(t * embd);
                        for i in 0..embd {
                            *p.add(i) += *m.add(i);
                        }
                    }
                    if !post_norm.is_empty() {
                        rms_norm_raw(p, embd, post_norm, post_eps, p);
                    }
                    for i in 0..embd {
                        *h.add(i) += *p.add(i);
                    }
                });
                add_time(&mut self.profile.norm_rope, timed);
            }
            if ple_dim != 0 {
                // Per-layer embedding: x += norm(proj(gelu(gate x) * ple_input[l])), then the layer's scalar.
                let ple_gate = Shared::of(&mut self.ple_gate);
                let ple = Shared::of(&mut self.ple);
                self.multiply_one(&layer.ple_gate, hidden.0, n, ple_gate.0)?;
                // SAFETY: task t gates its own row.
                self.pool.run(n, &|t| unsafe {
                    fk::gelu_mul_f32(ple_gate.at(t * ple_dim), ple.at(t * ple_all + l * ple_dim), ple_dim);
                });
                self.multiply_one(&layer.ple_proj, ple_gate.0, n, projected.0)?;
                let post_norm = layer.ple_post_norm.as_slice();
                let out_scale = layer.out_scale;
                // SAFETY: task t updates its own token's rows.
                self.pool.run(n, &|t| unsafe {
                    let h = hidden.at(t * embd);
                    let ps = projected.at(t * embd);
                    rms_norm_raw(ps, embd, post_norm, eps, ps);
                    for i in 0..embd {
                        *h.add(i) = (*h.add(i) + *ps.add(i)) * out_scale;
                    }
                });
            } else if layer.out_scale != 1.0 {
                let out_scale = layer.out_scale;
                // SAFETY: task t scales its own row.
                self.pool.run(n, &|t| unsafe {
                    let h = hidden.at(t * embd);
                    for i in 0..embd {
                        *h.add(i) *= out_scale;
                    }
                });
            }
            if self.cpu_debug {
                // the last token's residual after each layer
                let row = &self.hidden[(n - 1) * embd..n * embd];
                let mut sum = 0.0f64;
                let mut peak = 0.0f32;
                for &v in row {
                    sum += v.abs() as f64;
                    peak = cxx_max(peak, v.abs());
                }
                eprintln!(
                    "layer {l} pos {}: max|h| {peak:.4} mean|h| {:.6}  h[0..3] {:.5} {:.5} {:.5} {:.5}",
                    position + n - 1,
                    sum / embd as f64,
                    row[0],
                    row[1],
                    row[2],
                    row[3]
                );
            }
        }

        let output_norm = model.output_norm.as_slice();
        if all_logits {
            // SAFETY: task t normalises its own row.
            self.pool.run(n, &|t| unsafe {
                rms_norm_raw(hidden.at(t * embd), embd, output_norm, eps, normed.at(t * embd))
            });
            self.logits.resize(n * c.vocab_size as usize, 0.0);
            let logits = self.logits.as_mut_ptr();
            self.multiply_one(&model.output_projection, normed.0, n, logits)?;
        } else {
            // Only the last token's logits are needed.
            // SAFETY: distinct rows of the two buffers.
            unsafe { rms_norm_raw(hidden.at((n - 1) * embd), embd, output_norm, eps, normed.0) };
            let logits = self.logits.as_mut_ptr();
            self.multiply_one(&model.output_projection, normed.0, 1, logits)?;
        }
        if c.logit_scale != 1.0 {
            let count = if all_logits { n } else { 1 } * c.vocab_size as usize;
            for v in &mut self.logits[..count] {
                *v *= c.logit_scale;
            }
        }
        if c.final_softcap != 0.0 {
            let count = if all_logits { n } else { 1 } * c.vocab_size as usize;
            for v in &mut self.logits[..count] {
                *v = c.final_softcap * (*v / c.final_softcap).tanh();
            }
        }

        self.position += n;
        Ok(())
    }
}

/// x[i] += bias[i] for `n` values.
///
/// # Safety
/// `x` writable for n floats; bias at least n long.
#[inline]
unsafe fn add_bias(x: *mut f32, n: usize, bias: &[f32]) {
    let bias = &bias[..n];
    for i in 0..n {
        // SAFETY: the caller's contract.
        unsafe { *x.add(i) += bias[i] };
    }
}

impl Engine for Session {
    fn eval(&mut self, tokens: &[Token]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return fail("no tokens to evaluate");
        }
        self.check_tokens(tokens)?;
        for batch in tokens.chunks(MAX_BATCH) {
            self.eval_batch(batch, false)?;
        }
        Ok(&self.logits[..self.model.config.vocab_size as usize])
    }

    fn eval_all(&mut self, tokens: &[Token]) -> Result<&[f32]> {
        if tokens.is_empty() || tokens.len() > MAX_SCORED_TOKENS {
            return fail("eval_all takes 1 to 64 tokens");
        }
        self.check_tokens(tokens)?;
        self.eval_batch(tokens, true)?;
        Ok(&self.logits[..tokens.len() * self.model.config.vocab_size as usize])
    }

    fn eval_head(&mut self, tokens: &[Token], hidden: &[f32], logits: bool) -> Result<&[f32]> {
        self.eval_head_qwen4(tokens, hidden, logits)
    }

    fn eval_image(&mut self, image: &ImageInput) -> Result<&[f32]> {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let n = image.width * image.height;
        let mrope = matches!(c.architecture, Architecture::Qwen35 | Architecture::Qwen4);
        if !(mrope
            || matches!(
                c.architecture,
                Architecture::Gemma4 | Architecture::Inkling2 | Architecture::Glimmer
            ))
            || c.mtp
        {
            return fail("this model does not take image input");
        }
        if mrope && c.rope_sections.iter().all(|&s| s == 0) {
            return fail("the model has no rotary sections for image positions");
        }
        if n == 0 || image.rows.len() != n * embd {
            return fail("eval_image takes width x height rows of the embedding width");
        }
        if n > self.max_context - self.position {
            return fail("context length exceeded");
        }
        if image.bidirectional && c.architecture != Architecture::Gemma4 {
            return fail("only Gemma 4 attends to an image in both directions");
        }
        // The token an image row stands for where one is read (Qwen4's n-gram hash;
        // Gemma 4's per-layer embedding: the padding token's row, as llama.cpp).
        let stand_in = if c.ngram_image >= 0 { c.ngram_image } else { 0 };
        // A bidirectional image is one batch (its rows see each other), the scratch grown to it.
        let batch = if image.bidirectional { n } else { MAX_BATCH };
        if batch > MAX_BATCH {
            self.reserve_rows(batch);
        }
        let stand_ins = vec![stand_in; batch.min(n)];
        if mrope {
            self.mrope.place_image(self.position, image.width, image.height);
        }
        let mut begin = 0;
        while begin < n {
            let count = batch.min(n - begin);
            self.input_rows = image.rows[begin * embd..].as_ptr();
            self.bidirectional = image.bidirectional;
            let result = self.eval_batch(&stand_ins[..count], false);
            self.input_rows = std::ptr::null();
            self.bidirectional = false;
            result?;
            begin += count;
        }
        Ok(&self.logits[..self.model.config.vocab_size as usize])
    }

    fn eval_audio(&mut self, audio: &AudioInput) -> Result<&[f32]> {
        // Gemma 4 takes audio rows as it takes a causal image's: one position each.
        if self.model.config.architecture != Architecture::Gemma4 {
            return fail("this model does not take audio input");
        }
        self.eval_image(&ImageInput {
            rows: audio.rows,
            width: audio.count,
            height: 1,
            bidirectional: false,
        })
    }

    fn rollback(&mut self, mut position: usize) -> Result<()> {
        if position > self.position {
            return fail("cannot roll forward");
        }
        self.checkpoints.retain(|c| c.position <= position);
        if self.model.config.architecture == Architecture::Inkling2 {
            self.rollback_inkling(position);
            return Ok(());
        }
        if self.model.config.has_recurrent() && position != self.position {
            // The recurrent layers' states absorb every token: they can step back to
            // a snapshot from before one of the latest batch's last tokens, else to
            // the latest checkpoint before the position, or start over; position()
            // tells the caller.
            let snap = &self.snapshot;
            if position >= snap.first && position < snap.first + snap.count {
                let s = position - snap.first;
                self.ssm_state.clone_from(&self.snapshot.state[s]);
                self.ssm_ring.clone_from(&self.snapshot.ring[s]);
                if !self.ngram_ring.is_empty() {
                    self.ngram_ring.clone_from(&self.snapshot.ngram_ring[s]);
                }
                self.snapshot.count = 0; // the states after it are gone
            } else if let Some(c) = self.checkpoints.last() {
                self.ssm_state.clone_from(&c.state);
                self.ssm_ring.clone_from(&c.ring);
                self.ngram_ring.clone_from(&c.ngram_ring);
                self.snapshot.count = 0;
                position = c.position;
            } else {
                self.reset_recurrent();
                position = 0;
            }
        }
        self.position = position; // the caches keep their storage; later entries are simply overwritten
        self.mrope.rollback(position);
        Ok(())
    }

    fn position(&self) -> usize {
        self.position
    }

    fn checkpoint(&mut self, position: usize) -> bool {
        let snap = &self.snapshot;
        let c = if self.model.config.architecture == Architecture::Inkling2 {
            let Some(conv) = self.inkling_checkpoint(position) else {
                return false;
            };
            Checkpoint {
                position,
                state: conv,
                ring: Vec::new(),
                ngram_ring: Vec::new(),
            }
        } else if !self.model.config.has_recurrent() {
            return false;
        } else if position == self.position {
            Checkpoint {
                position,
                state: self.ssm_state.clone(),
                ring: self.ssm_ring.clone(),
                ngram_ring: self.ngram_ring.clone(),
            }
        } else if position >= snap.first && position < snap.first + snap.count {
            let s = position - snap.first;
            Checkpoint {
                position,
                state: snap.state[s].clone(),
                ring: snap.ring[s].clone(),
                ngram_ring: if self.ngram_ring.is_empty() {
                    Vec::new()
                } else {
                    snap.ngram_ring[s].clone()
                },
            }
        } else {
            return false;
        };
        self.checkpoints.retain(|k| k.position != position);
        if self.checkpoints.len() == CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        self.checkpoints.push(c);
        self.checkpoints.sort_by_key(|k| k.position);
        true
    }

    fn set_head_vocab(&mut self, rows: usize) {
        self.head_vocab = rows / 64 * 64;
    }

    fn set_hidden_sink(&mut self, sink: Option<HiddenSink>) {
        self.hidden_sink = sink;
    }

    fn profile(&self) -> Option<Profile> {
        Some(self.profile)
    }
}

#[cfg(test)]
mod tests {
    use super::ink_window_held;

    #[test]
    fn a_checkpoint_is_held_while_the_rings_keep_its_window() {
        // Inkling on the GPU: a 1,024-position window in rings of 1,536.
        let (window, ring) = (1024, 1536);
        // 1,625 positions written; a checkpoint at 1,192 still has its window (rows from 168 on).
        assert!(ink_window_held(1192, 1625, window, ring));
        // One at 888 does not: rows 0-88 were overwritten by 1,536-1,624, even when a
        // rollback to 1,192 and a few tokens left the session at 1,217 (the old check
        // compared against that and took the checkpoint).
        assert!(!ink_window_held(888, 1625, window, ring));
        assert!(ink_window_held(888, 1217, window, ring));
        // Before the rings wrap every checkpoint is held.
        assert!(ink_window_held(100, 1536, window, ring));
    }
}
