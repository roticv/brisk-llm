//! Thinking Machines' Inkling 2 (GGUF "inkling2_loop") on the GPU: the
//! weights, the per-slot caches and the encoding of a batch, after the CPU's
//! `brisk_engine::inkling2` (whose comments describe the architecture). The
//! kernels are src/metal/inkling.metal; the matrices go through the session's
//! gemv and tile kernels (NVFP4 and F32 rows are formats 8 and 9 there).
//!
//! State on the GPU: per cache slot (48: the physical layers, then the core
//! layers of the later loop passes) the keys and values (a ring of window +
//! MAX_BATCH positions on the sliding layers, the context on the full ones;
//! rows of halves, or of q8_0 blocks with --kv q8)
//! and the convolution history (the inputs of the last conv_taps - 1 +
//! SNAPSHOT_STEPS positions, by position, so a rollback of up to that many
//! tokens needs no copy, as on the CPU). The depth attention's normalised
//! states (the completed blocks, the partial sum, the previous pass's bank)
//! are slots of one buffer, assigned while encoding.

use std::sync::Arc;

use brisk_engine::Result;
use brisk_engine::model::Matrix;
use brisk_engine::session::ink_window_held;
use brisk_kernels::WeightFormat;
use objc2::rc::Retained;

use super::*;

/// Slots of the states buffer: 0 is the partial sum's norm, the rest are
/// assigned to completed blocks and the bank (at most 4 + 2 at a time).
const STATE_SLOTS: usize = 12;
const CUR: usize = 0;
/// Attention splits for a few tokens, at most (each 128 positions or more).
const MAX_SPLITS: usize = 64;
/// llama.cpp's epsilon of the depth-attention states and the controllers' inputs.
const MIX_EPS: f32 = 1e-6;

/// One layer's weights.
#[derive(Default)]
pub(super) struct InkLayer {
    slides: bool,
    attn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    v_norm: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    o: Buf,
    gate: Buf,
    rel: Buf,
    sink: Buf,
    k_conv_proj: Buf,
    v_conv_proj: Buf,
    q_clip: Buf,
    rel_clip: Buf,
    rel_bias: Buf,
    k_conv: Buf,
    v_conv: Buf,
    attn_post_conv: Buf,
    ffn_post_conv: Buf,
    attn_res_query: Buf,
    ffn_res_query: Buf,
    expert_bias: Buf,
    msg_query: Buf,
    ffn_norm: Buf,
    router: Buf,
    gate_up: Buf,
    gate_up_stride: u32,
    down: Buf,
    down_stride: u32,
    /// The experts' weight scales (1 where the file has none).
    gate_up_scale: Buf,
    down_scale: Buf,
    ctrl_down: [Buf; 4],
    ctrl_gain: [Buf; 4],
    ctrl_forget: [Buf; 4],
}

pub(super) struct InkKernels {
    pub(super) norm: Retained<Pipeline>,
    pub(super) copy: Retained<Pipeline>,
    pub(super) mix: Retained<Pipeline>,
    pub(super) control: Retained<Pipeline>,
    pub(super) conv: Retained<Pipeline>,
    pub(super) qkv: Retained<Pipeline>,
    pub(super) attention: Retained<Pipeline>,
    /// --kv q8: the attention reading q8_0 rows (a few tokens; a batch's take
    /// the half kernel over the slot widened by kv_widen_q8).
    pub(super) attention_q8: Option<Retained<Pipeline>>,
    pub(super) attn_combine: Retained<Pipeline>,
    pub(super) route: Retained<Pipeline>,
    pub(super) situ: Retained<Pipeline>,
    pub(super) combine: Retained<Pipeline>,
    pub(super) moe_count: Retained<Pipeline>,
    pub(super) moe_place: Retained<Pipeline>,
    pub(super) tile_nvfp4: Retained<Pipeline>,
    pub(super) tile_f32: Retained<Pipeline>,
    pub(super) gemv_nvfp4: Retained<Pipeline>,
    pub(super) ctrl_norm: Retained<Pipeline>,
    pub(super) ctrl_down: Retained<Pipeline>,
    pub(super) ctrl_apply: Retained<Pipeline>,
    pub(super) norm3: Retained<Pipeline>,
}

impl InkKernels {
    pub(super) fn new(
        pipeline: &dyn Fn(&str) -> Result<Retained<Pipeline>>,
        tile: &dyn Fn(u32) -> Result<Retained<Pipeline>>,
        q8: bool,
    ) -> Result<InkKernels> {
        Ok(InkKernels {
            norm: pipeline("ink_norm")?,
            copy: pipeline("ink_copy")?,
            mix: pipeline("ink_mix")?,
            control: pipeline("ink_control")?,
            conv: pipeline("ink_conv")?,
            // --kv q8: the cache's writer and reader in their q8_0 forms
            qkv: pipeline(if q8 { "ink_qkv_q8" } else { "ink_qkv" })?,
            attention: pipeline("ink_attention")?,
            attention_q8: if q8 { Some(pipeline("ink_attention_q8")?) } else { None },
            attn_combine: pipeline("ink_attn_combine")?,
            route: pipeline("ink_route")?,
            situ: pipeline("ink_situ")?,
            combine: pipeline("ink_moe_combine")?,
            moe_count: pipeline("moe_count")?,
            moe_place: pipeline("moe_place")?,
            tile_nvfp4: tile(8)?,
            tile_f32: tile(9)?,
            gemv_nvfp4: pipeline("ink_gemv_nvfp4")?,
            ctrl_norm: pipeline("ink_ctrl_norm")?,
            ctrl_down: pipeline("ink_ctrl_down")?,
            ctrl_apply: pipeline("ink_ctrl_apply")?,
            norm3: pipeline("ink_norm3")?,
        })
    }
}

type B = Option<Retained<Buffer>>;

/// The session's Inkling state.
#[derive(Default)]
pub(super) struct Ink {
    layers: Vec<InkLayer>,
    embedding_norm: Buf,
    output_res_query: Buf,
    /// The output rows the tile computes (the vocabulary rounded up to 64,
    /// when the file has them; else the vocabulary, and the output takes the gemv).
    padded_vocab: usize,
    /// Cache rows of a sliding slot; per slot its rows and byte offset in the K/V buffers.
    slot_rows: Vec<usize>,
    slot_offset: Vec<usize>,
    /// Convolution history: rows per slot, floats per row.
    hist: usize,
    channels: usize,
    states: B,
    inputs: B,
    messages: B,
    prelude: B,
    normed: [B; 3],
    normed_h: [B; 3],
    ctrl_x: B,
    ctrl_x_h: B,
    ctrl_low: B,
    ctrl_low_h: B,
    ctrl_gain: B,
    ctrl_forget: B,
    q: B,
    gate: B,
    rel: B,
    sink: B,
    k_raw: B,
    v_raw: B,
    k_dyn: B,
    v_dyn: B,
    k: B,
    v: B,
    attended: B,
    attended_h: B,
    projected: B,
    partial: B,
    router: B,
    choice: B,
    weight: B,
    slot: B,
    token: B,
    aweight: B,
    expert: B,
    tiles: B,
    tile_count: B,
    /// moe_count: assignments per expert.
    counts: B,
    moe_x: B,
    gate_up: B,
    act: B,
    act_h: B,
    moe_out: B,
    k_cache: B,
    v_cache: B,
    /// --kv q8: the largest slot's keys and values widened to halves, for a batch's attention.
    k_wide: B,
    v_wide: B,
    history: B,
}

fn b(x: &B) -> Option<&Buffer> {
    x.as_deref()
}

impl Session {
    fn ink(&self) -> &Ink {
        self.ink.as_deref().expect("the Inkling state")
    }

    fn ik(&self) -> &InkKernels {
        self.k.ink.as_ref().expect("the Inkling kernels")
    }

    /// A matrix the Inkling path reads in place: Q8_0, NVFP4 or F32.
    fn ink_matrix(&mut self, m: &Matrix, name: &str) -> Result<Buf> {
        match m.format {
            WeightFormat::Q8_0 => self.matrix(m, name),
            WeightFormat::NVFP4 => {
                if m.cols % 64 != 0 {
                    return Err(fail(format!("{name}: NVFP4 columns not a multiple of 64")));
                }
                let Some(mut out) = self.locate(m.bytes.as_ptr() as usize, m.bytes.len())? else {
                    return Err(fail(format!("{name} is not in the model file")));
                };
                out.format = WeightFormat::NVFP4;
                Ok(out)
            }
            WeightFormat::F32 if m.bf16.is_empty() && m.cols % 32 == 0 => {
                let mut out = self.floats(&m.f32)?;
                out.format = WeightFormat::F32;
                Ok(out)
            }
            _ => Err(fail(format!(
                "the Metal backend needs {name} as Q8_0, NVFP4 or F32 (columns in multiples of 32)"
            ))),
        }
    }

    /// A stack of expert matrices (one buffer, `stride` bytes apart) and their weight scales.
    fn ink_experts(&mut self, e: &[Matrix], name: &str, stride: &mut u32) -> Result<(Buf, Buf)> {
        let first = &e[0];
        let bytes = first.bytes.len();
        for (i, m) in e.iter().enumerate().skip(1) {
            if m.format != first.format || m.bytes.as_ptr() as usize != first.bytes.as_ptr() as usize + i * bytes {
                return Err(fail(format!("the experts of {name} are not one stack")));
            }
        }
        let fits = match first.format {
            WeightFormat::NVFP4 => first.cols % 64 == 0,
            WeightFormat::Q8_0 => first.cols % 32 == 0,
            _ => false,
        };
        if !fits || bytes > 0xFFFF_FFFF || first.rows % 64 != 0 {
            return Err(fail(format!(
                "the Metal backend needs {name} as NVFP4 or Q8_0, rows in multiples of 64"
            )));
        }
        let Some(mut out) = self.locate(first.bytes.as_ptr() as usize, e.len() * bytes)? else {
            return Err(fail(format!("{name} is not in the model file")));
        };
        out.format = first.format;
        *stride = bytes as u32;
        let scales: Vec<f32> = e.iter().map(|m| m.scale).collect();
        let scale = self.float_slice(&scales)?;
        Ok((out, scale))
    }

    pub(super) fn map_inkling(&mut self) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let ik = &c.inkling;
        let mut ink = Ink::default();
        if c.expert_count > 1024 || c.expert_used > 32 || ik.conv_taps > 8 || ik.conv_taps == 0 || ik.rel_length > 32 {
            return Err(fail(
                "the Metal backend takes at most 1024 experts, 32 per token, 8 conv taps and 32 bias features",
            ));
        }
        if c.head_dim != 128 || c.head_count % c.kv_head_count != 0 || c.head_count / c.kv_head_count > 4 {
            return Err(fail(
                "the Metal backend takes Inkling heads of 128 and at most 4 query heads per key/value head",
            ));
        }
        // The depth attention's states: at most this many completed blocks (and as many in
        // the bank) fit the states buffer's slots and the mix kernel's 8 states.
        if ik.block_size == 0 || c.layer_count.div_ceil(ik.block_size) > 5 {
            return Err(fail(
                "the Metal backend takes at most 5 Inkling attention-residual blocks",
            ));
        }
        if c.embedding_dim % 64 != 0 || c.expert_ff % 64 != 0 || ik.gate_rank % 32 != 0 {
            return Err(fail("the Metal backend needs the Inkling widths in multiples of 64"));
        }
        for l in 0..c.layer_count as usize {
            if c.kv_head_count_of(l) != c.kv_head_count {
                return Err(fail("the Metal backend needs the same heads on every Inkling layer"));
            }
        }
        ink.embedding_norm = self.floats(&model.embedding_norm)?;
        ink.output_res_query = self.floats(&model.output_res_query)?;
        self.output = self.ink_matrix(&model.output_projection, "output.weight")?;
        self.output_norm = self.floats(&model.output_norm)?;
        // The tile computes rows in multiples of 64: the padding rows past the vocabulary
        // are in the file (vocab_padded rows), so it reads them as well.
        let vocab = c.vocab_size as usize;
        ink.padded_vocab = vocab;
        let padded = vocab.div_ceil(64) * 64;
        let out = &model.output_projection;
        if padded <= ik.vocab_padded as usize {
            let bytes = padded * out.row_bytes();
            if let Some(mut wide) = self.locate(out.bytes.as_ptr() as usize, bytes)? {
                wide.format = self.output.format;
                self.output = wide;
                ink.padded_vocab = padded;
            }
        }
        for (li, l) in model.layers.iter().enumerate() {
            let block = format!("blk.{li}.");
            let n = |s: &str| format!("{block}{s}");
            let x = &l.inkling;
            let slides = c.layer_slides(li);
            let mut g = InkLayer {
                slides,
                q: self.ink_matrix(&l.query, &n("attn_q"))?,
                k: self.ink_matrix(&l.key, &n("attn_k"))?,
                v: self.ink_matrix(&l.value, &n("attn_v"))?,
                o: self.ink_matrix(&l.attention_output, &n("attn_output"))?,
                gate: self.ink_matrix(&x.gate, &n("attn_gate"))?,
                rel: self.ink_matrix(&x.rel, &n("attn_rel"))?,
                sink: self.ink_matrix(&x.sink, &n("attn_sink_proj"))?,
                q_clip: self.floats(&x.q_clip)?,
                rel_clip: self.floats(&x.rel_clip)?,
                rel_bias: self.floats(&x.rel_bias)?,
                k_conv: self.floats(&x.k_conv)?,
                v_conv: self.floats(&x.v_conv)?,
                attn_post_conv: self.floats(&x.attn_post_conv)?,
                ffn_post_conv: self.floats(&x.ffn_post_conv)?,
                attn_res_query: self.floats(&x.attn_res_query)?,
                ffn_res_query: self.floats(&x.ffn_res_query)?,
                expert_bias: self.floats(&x.expert_bias)?,
                msg_query: self.floats(&x.msg_query)?,
                ffn_norm: self.floats(&l.feed_forward_norm)?,
                router: self.ink_matrix(&l.router, &n("ffn_gate_inp"))?,
                ..InkLayer::default()
            };
            if slides {
                g.attn_norm = self.floats(&l.attention_norm)?;
            } else {
                g.q_norm = self.floats(&x.q_input_norm)?;
                g.k_norm = self.floats(&x.k_input_norm)?;
                g.v_norm = self.floats(&x.v_input_norm)?;
                g.k_conv_proj = self.ink_matrix(&x.k_conv_proj, &n("attn_k_conv_proj"))?;
                g.v_conv_proj = self.ink_matrix(&x.v_conv_proj, &n("attn_v_conv_proj"))?;
            }
            let (gate_up, gate_up_scale) =
                self.ink_experts(&x.gate_up_exps, &n("ffn_gate_up_exps"), &mut g.gate_up_stride)?;
            let (down, down_scale) = self.ink_experts(&l.down_exps, &n("ffn_down_exps"), &mut g.down_stride)?;
            g.gate_up = gate_up;
            g.gate_up_scale = gate_up_scale;
            g.down = down;
            g.down_scale = down_scale;
            if !x.msg_query.is_empty() {
                for j in 0..4 {
                    g.ctrl_down[j] = self.ink_matrix(&x.ctrl_down[j], &n("loop_ctrl_down"))?;
                    g.ctrl_gain[j] = self.ink_matrix(&x.ctrl_gain[j], &n("loop_ctrl_gain"))?;
                    g.ctrl_forget[j] = self.ink_matrix(&x.ctrl_forget[j], &n("loop_ctrl_forget"))?;
                }
            }
            ink.layers.push(g);
        }
        self.ink = Some(Box::new(ink));
        Ok(())
    }

    /// The grouped tile kernels of the experts' formats.
    pub(super) fn ink_grouped_tiles(&mut self) -> Result<()> {
        let formats: Vec<WeightFormat> = self
            .ink()
            .layers
            .iter()
            .flat_map(|g| [g.gate_up.format, g.down.format])
            .collect();
        for f in formats {
            let id = kquant_format_id(f) as usize;
            if self.grouped_tiles[id].is_none() {
                self.grouped_tiles[id] = Some(tile_pipeline(&self.device, &self.library, id as u32, true)?);
            }
        }
        Ok(())
    }

    pub(super) fn allocate_inkling(&mut self) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let ik = &c.inkling;
        let max_context = self.max_context;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let kv_heads = c.kv_head_count as usize;
        let hd = c.head_dim as usize;
        let (qdim, kvdim) = (heads * hd, kv_heads * hd);
        let taps = ik.conv_taps as usize;
        let rel = ik.rel_length as usize;
        let used = c.expert_used as usize;
        let ff = c.expert_ff as usize;
        let rank = ik.gate_rank as usize;
        let layers = c.layer_count as usize;
        let slots = ik.slots(c.layer_count) as usize;
        let b = MAX_BATCH;
        let assignments = b * used;
        let f = 4;
        let mut ink = self.ink.take().expect("the Inkling weights");
        let ring = max_context.min(c.sliding_window as usize + MAX_BATCH);
        ink.hist = taps - 1 + SNAPSHOT_STEPS;
        ink.channels = 2 * kvdim + 2 * embd;
        let mut cache = 0;
        for slot in 0..slots {
            let rows = if c.layer_slides(ik.layer_of_slot(layers, slot)) {
                ring
            } else {
                max_context
            };
            ink.slot_rows.push(rows);
            ink.slot_offset.push(cache);
            cache += kv_heads * rows * self.kv.row_bytes(hd);
        }
        let zeroed = |s: &Session, bytes: usize| -> Result<B> {
            let buffer = s.make(bytes)?;
            // SAFETY: the buffer's own contents, at least `bytes` bytes.
            unsafe { std::ptr::write_bytes(contents::<u8>(&buffer), 0, bytes) };
            Ok(buffer)
        };
        ink.k_cache = zeroed(self, cache)?;
        ink.v_cache = zeroed(self, cache)?;
        if self.kv == KvType::Q8 {
            let widest = kv_heads * ink.slot_rows.iter().max().copied().unwrap_or(0) * hd * 2;
            ink.k_wide = zeroed(self, widest)?;
            ink.v_wide = zeroed(self, widest)?;
        }
        ink.history = zeroed(self, slots * ink.hist * ink.channels * f)?;
        let rows = |w: usize| b * w * f;
        ink.states = self.make(STATE_SLOTS * rows(embd))?;
        ink.inputs = self.make(3 * rows(embd))?;
        ink.messages = self.make(4 * rows(embd))?;
        ink.prelude = self.make(rows(embd))?;
        for j in 0..3 {
            ink.normed[j] = self.make(rows(embd))?;
            ink.normed_h[j] = self.make(b * embd * 2)?;
        }
        ink.ctrl_x = self.make(rows(3 * embd))?; // ink_controls: a region of MAX_BATCH x embd per controller
        ink.ctrl_x_h = self.make(b * 2 * embd * 2)?;
        ink.ctrl_low = self.make(rows(rank))?;
        ink.ctrl_low_h = self.make(b * rank * 2)?;
        ink.ctrl_gain = self.make(rows(embd))?;
        ink.ctrl_forget = self.make(rows(embd))?;
        ink.q = self.make(rows(qdim))?;
        ink.gate = self.make(rows(qdim))?;
        ink.rel = self.make(rows(rel * heads))?;
        ink.sink = self.make(rows(heads))?;
        ink.k_raw = self.make(rows(kvdim))?;
        ink.v_raw = self.make(rows(kvdim))?;
        ink.k_dyn = self.make(rows(taps * kv_heads))?;
        ink.v_dyn = self.make(rows(taps * kv_heads))?;
        ink.k = self.make(rows(kvdim))?;
        ink.v = self.make(rows(kvdim))?;
        ink.attended = self.make(rows(qdim))?;
        ink.attended_h = self.make(b * qdim * 2)?;
        ink.projected = self.make(rows(embd))?;
        ink.partial = self.make(SMALL_BATCH * heads * MAX_SPLITS * (hd + 2) * f)?;
        ink.router = self.make(rows(c.expert_count as usize))?;
        ink.choice = self.make(assignments * 4)?;
        ink.weight = self.make(assignments * 4)?;
        ink.slot = self.make(assignments * 4)?;
        ink.token = self.make(assignments * 4)?;
        ink.aweight = self.make(assignments * 4)?;
        ink.expert = self.make(assignments * 4)?;
        ink.tiles = self.make((assignments / EXPERT_TILE as usize + c.expert_count as usize + 1) * 16)?;
        ink.tile_count = self.make(4)?;
        ink.counts = self.make(c.expert_count as usize * 4)?;
        // (the per-row gemv's input rows; a batch's tile reads its tokens' rows in place)
        ink.moe_x = self.make(assignments * embd * f)?;
        ink.gate_up = self.make(assignments * 2 * ff * f)?;
        ink.act = self.make(assignments * ff * f)?;
        ink.act_h = self.make(assignments * ff * 2)?;
        ink.moe_out = self.make(assignments * embd * f)?;
        let logits = MAX_SCORED_TOKENS * ink.padded_vocab * f;
        self.s = Scratch {
            tokens: self.make(MAX_BATCH * 4)?,
            x: self.make(rows(embd))?,
            logits: self.make(logits)?,
            ..Scratch::default()
        };
        self.ink = Some(ink);
        // Every matrix the tiles multiply has rows in multiples of 64 (the few that do not take the gemv).
        self.tiles_fit = true;
        Ok(())
    }

    /// The logits' row stride for `rows` output rows (the tile's padded rows, or the vocabulary).
    pub(super) fn ink_logit_stride(&self, rows: usize) -> usize {
        if self.tiled(rows) {
            self.ink().padded_vocab
        } else {
            self.model.config.vocab_size as usize
        }
    }

    /// Steps back to `position` (the CPU's semantics): up to SNAPSHOT_STEPS
    /// positions in place; further back, to the latest checkpoint before it whose
    /// window the sliding rings still hold; else, or to 0, the session starts over.
    pub(super) fn rollback_inkling(&mut self, position: usize) {
        if position == self.position {
            return;
        }
        if self.position - position > SNAPSHOT_STEPS || position == 0 {
            let c = &self.model.config;
            let window = c.sliding_window as usize;
            let ring = self.max_context.min(window + MAX_BATCH);
            // (judged from the highest position written, not the current one: after an
            // earlier rollback the rings still hold rows written past it)
            let top = self.ring_top;
            let usable = self
                .checkpoints
                .iter()
                .rev()
                .find(|(at, _)| *at <= position && *at > 0 && ink_window_held(*at, top, window, ring));
            if let Some((at, saved)) = usable {
                let history = &self.ink().history;
                // SAFETY: the checkpoint holds the buffer's bytes, taken from it (no command
                // buffer is in flight between batches).
                unsafe { std::ptr::copy_nonoverlapping(saved[0].as_ptr(), contents::<u8>(history), saved[0].len()) };
                self.position = *at;
                return;
            }
            let history = &self.ink().history;
            // SAFETY: the buffer's own contents (no command buffer is in flight between batches).
            unsafe { std::ptr::write_bytes(contents::<u8>(history), 0, length(history)) };
            self.position = 0;
            self.ring_top = 0;
            return;
        }
        self.position = position;
    }

    /// The convolution histories' bytes for a checkpoint at `position`
    /// (`Engine::checkpoint`): within their rollback margin.
    pub(super) fn inkling_checkpoint(&self, position: usize) -> Option<Vec<u8>> {
        if position == 0 || position > self.position || self.position - position > SNAPSHOT_STEPS {
            return None;
        }
        let history = &self.ink().history;
        // SAFETY: the buffer's own contents (no command buffer is in flight between batches).
        Some(unsafe { std::slice::from_raw_parts(contents::<u8>(history), length(history)).to_vec() })
    }

    // ---- encoding ----

    /// `rows` rows of `dim` RMS-normalised (with `w`, or none) from `x` at byte
    /// `x_off` (rows `in_stride` floats apart) into `out` / `out_h` at float
    /// offset `out_off` (rows `out_stride` apart); the half copy when `half`.
    fn ink_norm(
        &self,
        p: &Pass,
        x: Option<&Buffer>,
        x_off: usize,
        in_stride: usize,
        w: Option<&Buf>,
        eps: f32,
        out: Option<&Buffer>,
        out_h: Option<&Buffer>,
        out_off: usize,
        out_stride: usize,
        rows: usize,
        half: bool,
    ) {
        let dim = self.model.config.embedding_dim;
        p.pipeline(&self.ik().norm);
        p.set_at(x, x_off, 0);
        match w {
            Some(w) => p.set(w, 1),
            None => p.set_at(x, 0, 1),
        }
        p.set_at(out, out_off * 4, 2);
        if half {
            p.set_at(out_h, out_off * 2, 3);
        } else {
            p.set_at(out, 0, 3);
        }
        let np = InkNormParams {
            dim,
            in_stride: in_stride as u32,
            out_stride: out_stride as u32,
            eps,
            has_weight: w.is_some() as u32,
            write_half: half as u32,
        };
        p.bytes(&np, 4);
        p.groups(rows, 256);
    }

    fn ink_copy(&self, p: &Pass, x: Option<&Buffer>, x_off: usize, out: Option<&Buffer>, out_off: usize, count: usize) {
        p.pipeline(&self.ik().copy);
        p.set_at(x, x_off, 0);
        p.set_at(out, out_off, 1);
        let count32 = count as u32;
        p.bytes(&count32, 2);
        p.dispatch(count);
    }

    /// The depth attention of `states` (state slots, in llama.cpp's order) with
    /// the queries of `query` (one output each, `out_stride` floats apart in
    /// `out`), output row t from state row t + first.
    fn ink_mix(
        &self,
        p: &Pass,
        states: &[usize],
        query: &Buf,
        queries: usize,
        out: Option<&Buffer>,
        rows: usize,
        first: usize,
    ) {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let mut slots = [0u32; 8];
        for (i, &s) in states.iter().enumerate() {
            slots[i] = s as u32;
        }
        let mp = InkMixParams {
            dim: embd as u32,
            states: states.len() as u32,
            queries: queries as u32,
            first: first as u32,
            slot_stride: (MAX_BATCH * embd) as u32,
            out_stride: (MAX_BATCH * embd) as u32,
            scale: 1.0f32 / (embd as f32).sqrt(),
            pad: 0,
            slots,
        };
        p.pipeline(&self.ik().mix);
        p.set_b(b(&self.ink().states), 0);
        p.set(query, 1);
        p.set_b(out, 2);
        p.bytes(&mp, 3);
        p.groups(rows, 256);
    }

    /// Controller `ctrl` of layer l: inputs region `x_off` (bytes) of `xbuf`, the message at `m_off` of messages.
    fn ink_control(
        &self,
        p: &Pass,
        l: usize,
        ctrl: usize,
        xbuf: Option<&Buffer>,
        x_off: usize,
        m_off: usize,
        n: usize,
    ) {
        let c = &self.model.config;
        let ink = self.ink();
        let g = &ink.layers[l];
        let embd = c.embedding_dim as usize;
        let rank = c.inkling.gate_rank as usize;
        let half = self.tiled(n);
        let (cx, cxh) = (b(&ink.ctrl_x), b(&ink.ctrl_x_h));
        self.ink_norm(p, xbuf, x_off, embd, None, MIX_EPS, cx, cxh, 0, 2 * embd, n, half);
        self.ink_norm(
            p,
            b(&ink.messages),
            m_off,
            embd,
            None,
            MIX_EPS,
            cx,
            cxh,
            embd,
            2 * embd,
            n,
            half,
        );
        let low = Act {
            f: b(&ink.ctrl_low),
            h: b(&ink.ctrl_low_h),
        };
        self.matmul(
            p,
            &[Target {
                w: &g.ctrl_down[ctrl],
                rows: rank,
                out: low,
            }],
            2 * embd,
            Act { f: cx, h: cxh },
            n,
        );
        self.matmul(
            p,
            &[
                Target {
                    w: &g.ctrl_gain[ctrl],
                    rows: embd,
                    out: act_f(&ink.ctrl_gain),
                },
                Target {
                    w: &g.ctrl_forget[ctrl],
                    rows: embd,
                    out: act_f(&ink.ctrl_forget),
                },
            ],
            rank,
            low,
            n,
        );
        p.pipeline(&self.ik().control);
        p.set_at(xbuf, x_off, 0);
        p.set_at(b(&ink.messages), m_off, 1);
        p.set_b(b(&ink.ctrl_gain), 2);
        p.set_b(b(&ink.ctrl_forget), 3);
        let count = (n * embd) as u32;
        p.bytes(&count, 4);
        p.dispatch(n * embd);
    }

    /// A few tokens' controllers of layer l at once (the inputs regions `src` to
    /// `dst`, the messages' regions `msg`; controller j is the j-th of `msg`:
    /// Q, K, V for 0, 1, 2 and the MoE's for 3).
    fn ink_controls(&self, p: &Pass, l: usize, n: usize, src: &[u32], dst: &[u32], msg: &[u32]) {
        let c = &self.model.config;
        let ink = self.ink();
        let ik = self.ik();
        let g = &ink.layers[l];
        let count = msg.len();
        let mut cp = InkCtrlParams {
            n: n as u32,
            dim: c.embedding_dim,
            rank: c.inkling.gate_rank,
            count: count as u32,
            region: (MAX_BATCH * c.embedding_dim as usize) as u32,
            eps: MIX_EPS,
            src: [0; 3],
            dst: [0; 3],
            msg: [0; 3],
        };
        cp.src[..count].copy_from_slice(&src[..count]);
        cp.dst[..count].copy_from_slice(&dst[..count]);
        cp.msg[..count].copy_from_slice(&msg[..count]);
        let ctrl = |j: usize| msg[j.min(count - 1)] as usize; // the weights of controller j
        p.pipeline(&ik.ctrl_norm);
        p.set_b(b(&ink.inputs), 0);
        p.set_b(b(&ink.messages), 1);
        p.set_b(b(&ink.ctrl_x), 2);
        p.bytes(&cp, 3);
        p.groups_2d(n, count, 256);
        p.pipeline(&ik.ctrl_down);
        for j in 0..3 {
            p.set(&g.ctrl_down[ctrl(j)], j);
        }
        p.set_b(b(&ink.ctrl_x), 3);
        p.set_b(b(&ink.ctrl_low), 4);
        p.bytes(&cp, 5);
        p.groups_2d(c.inkling.gate_rank as usize, count, 128);
        p.pipeline(&ik.ctrl_apply);
        for j in 0..3 {
            p.set(&g.ctrl_gain[ctrl(j)], j);
            p.set(&g.ctrl_forget[ctrl(j)], 3 + j);
        }
        p.set_b(b(&ink.ctrl_low), 6);
        p.set_b(b(&ink.inputs), 7);
        p.set_b(b(&ink.messages), 8);
        p.bytes(&cp, 9);
        p.dispatch(c.embedding_dim as usize);
    }

    /// A short convolution of `cols` channels at `offset` of slot's history.
    fn ink_conv(
        &self,
        p: &Pass,
        slot: usize,
        offset: usize,
        x: Option<&Buffer>,
        cols: usize,
        w: &Buf,
        dynamic: Option<(Option<&Buffer>, usize)>,
        out: Option<&Buffer>,
        add: bool,
        n: usize,
    ) {
        let c = &self.model.config;
        let ink = self.ink();
        let taps = c.inkling.conv_taps;
        let heads = dynamic.map_or(0, |d| d.1);
        let cp = InkConvParams {
            n: n as u32,
            cols: cols as u32,
            taps,
            position: self.position as u32,
            hist: ink.hist as u32,
            channels: ink.channels as u32,
            offset: offset as u32,
            heads: heads as u32,
            scale: 1.0f32 / (((if dynamic.is_some() { 2 } else { 1 }) * taps + 1) as f32).sqrt(),
            mode: add as u32,
        };
        p.pipeline(&self.ik().conv);
        p.set_b(x, 0);
        p.set(w, 1);
        p.set_b(dynamic.and_then(|d| d.0).or(x), 2);
        p.set_at(b(&ink.history), slot * ink.hist * ink.channels * 4, 3);
        p.set_b(out, 4);
        p.bytes(&cp, 5);
        p.dispatch(cols);
    }

    /// A multiply by each assignment's expert of a stack (rows sorted by expert for the tile).
    #[allow(clippy::too_many_arguments)]
    fn ink_experts_mm(
        &self,
        p: &Pass,
        w: &Buf,
        stride: u32,
        rows: usize,
        cols: usize,
        input: Act,
        rows_of: Option<&Buffer>,
        n: usize,
        out: Option<&Buffer>,
    ) {
        let c = &self.model.config;
        let ink = self.ink();
        let n_assign = n * c.expert_used as usize;
        let fid = kquant_format_id(w.format);
        if self.tiled(n) {
            let max_tiles = n_assign.div_ceil(EXPERT_TILE as usize) + (c.expert_count as usize).min(n_assign);
            let pipeline = self.grouped_tiles[fid as usize]
                .as_deref()
                .expect("the grouped tile, built with the session");
            p.pipeline(pipeline);
            p.set(w, 0);
            p.set_b(input.h, 1);
            p.set_b(out, 2);
            let mp = MatmulParams {
                rows: rows as u32,
                cols: cols as u32,
                n: n_assign as u32,
                mode: STORE,
                write_half: 0,
                expert_bytes: stride,
                split: 0,
                gather: rows_of.is_some() as u32,
            };
            p.bytes(&mp, 3);
            p.set_b(out, 4);
            p.set_b(input.h, 5);
            p.set_b(b(&ink.tiles), 6);
            p.set_b(b(&ink.tile_count), 7);
            p.set_b(rows_of.or(b(&ink.tiles)), 8);
            p.groups_2d(rows / 64, max_tiles, 128);
            return;
        }
        if w.format == WeightFormat::NVFP4 {
            let nb = cols / 64;
            // rows per simdgroup, as ink_fp4_rows: 16 / gcd(blocks, 16), at most 8
            let r = (16 / (nb & nb.wrapping_neg()).min(16)).min(8);
            p.pipeline(&self.ik().gemv_nvfp4);
            p.set(w, 0);
            p.set_b(input.f, 1);
            p.set_b(out, 2);
            let gp = InkGemvParams {
                rows: rows as u32,
                cols: cols as u32,
                n: n_assign as u32,
                expert_bytes: stride,
            };
            p.bytes(&gp, 3);
            p.set_b(b(&ink.expert), 4);
            p.groups_2d(rows.div_ceil(2 * r), n_assign, 64);
            return;
        }
        p.pipeline(&self.k.matmul_kq);
        p.set(w, 0);
        p.set(w, 1);
        p.set(w, 2);
        p.set_b(input.f, 3);
        for i in 4..7 {
            p.set_b(out, i);
        }
        let gp = GemvParams {
            rows: [rows as u32, 0, 0],
            cols: cols as u32,
            n: n_assign as u32,
            mode: STORE,
            paired: 0,
            formats: [fid; 3],
            interleave: 0,
            expert_bytes: stride,
            token_block: 0,
            split: 0,
        };
        p.bytes(&gp, 7);
        p.set_b(input.f, 8);
        p.set_b(b(&ink.expert), 9);
        p.groups((rows.div_ceil(2) * n_assign).div_ceil(4), 128);
    }

    /// The MoE of layer l for the batch: normed[0] to projected.
    fn ink_moe(&self, p: &mut Pass, l: usize, n: usize) {
        let c = &self.model.config;
        let ink = self.ink();
        let ik = self.ik();
        let g = &ink.layers[l];
        let embd = c.embedding_dim as usize;
        let ff = c.expert_ff as usize;
        let used = c.expert_used as usize;
        let n_assign = n * used;
        let tiled = self.tiled(n);
        let normed = Act {
            f: b(&ink.normed[0]),
            h: b(&ink.normed_h[0]),
        };
        self.matmul(
            p,
            &[Target {
                w: &g.router,
                rows: c.expert_count as usize,
                out: act_f(&ink.router),
            }],
            embd,
            normed,
            n,
        );
        let rp = InkRouteParams {
            n: n as u32,
            experts: c.expert_count,
            used: c.expert_used,
            dim: embd as u32,
            direct: !tiled as u32,
            has_bias: g.expert_bias.is_some() as u32,
            w_scale: c.inkling.expert_weights_scale,
        };
        p.pipeline(&ik.route);
        p.set_b(b(&ink.router), 0);
        if g.expert_bias.is_some() {
            p.set(&g.expert_bias, 1);
        } else {
            p.set_b(b(&ink.router), 1);
        }
        p.set_b(b(&ink.choice), 2);
        p.set_b(b(&ink.weight), 3);
        p.bytes(&rp, 4);
        p.set_b(b(&ink.expert), 5);
        p.set_b(b(&ink.aweight), 6);
        p.set_b(b(&ink.slot), 7);
        p.set_b(normed.f, 8);
        p.set_b(b(&ink.moe_x), 9);
        p.groups(n, 256);
        if tiled {
            let mp = MoeParams {
                n: n as u32,
                experts: c.expert_count,
                used: c.expert_used,
                dim: embd as u32,
                tile: EXPERT_TILE,
                direct: 0,
            };
            p.pipeline(&ik.moe_count);
            p.set_b(b(&ink.choice), 0);
            p.set_b(b(&ink.counts), 1);
            p.bytes(&mp, 2);
            p.groups(c.expert_count as usize, 256);
            p.pipeline(&ik.moe_place);
            p.set_b(b(&ink.choice), 0);
            p.set_b(b(&ink.weight), 1);
            p.set_b(b(&ink.token), 2);
            p.set_b(b(&ink.aweight), 3);
            p.set_b(b(&ink.slot), 4);
            p.set_b(b(&ink.expert), 5);
            p.set_b(b(&ink.tiles), 6);
            p.set_b(b(&ink.tile_count), 7);
            p.bytes(&mp, 8);
            p.set_b(b(&ink.counts), 9);
            p.groups(c.expert_count as usize, 256);
        }
        p.checkpoint("moe_route");
        // A batch's tile reads each assignment's token row in place (no gather).
        let (moe_x, rows_of) = if tiled {
            (normed, b(&ink.token))
        } else {
            (
                Act {
                    f: b(&ink.moe_x),
                    h: None,
                },
                None,
            )
        };
        self.ink_experts_mm(
            p,
            &g.gate_up,
            g.gate_up_stride,
            2 * ff,
            embd,
            moe_x,
            rows_of,
            n,
            b(&ink.gate_up),
        );
        let sp = InkSituParams {
            count: (n_assign * ff) as u32,
            ff: ff as u32,
            beta: c.inkling.situ_beta,
            linear_beta: c.inkling.situ_linear_beta,
            write_half: tiled as u32,
        };
        p.pipeline(&ik.situ);
        p.set_b(b(&ink.gate_up), 0);
        p.set_b(b(&ink.expert), 1);
        p.set(&g.gate_up_scale, 2);
        p.set_b(b(&ink.act), 3);
        p.set_b(if tiled { b(&ink.act_h) } else { b(&ink.act) }, 4);
        p.bytes(&sp, 5);
        p.dispatch(n_assign * ff);
        let act = Act {
            f: b(&ink.act),
            h: b(&ink.act_h),
        };
        self.ink_experts_mm(p, &g.down, g.down_stride, embd, ff, act, None, n, b(&ink.moe_out));
        let cp = InkCombineParams {
            n: n as u32,
            used: used as u32,
            dim: embd as u32,
        };
        p.pipeline(&ik.combine);
        p.set_b(b(&ink.moe_out), 0);
        p.set_b(b(&ink.slot), 1);
        p.set_b(b(&ink.aweight), 2);
        p.set_b(b(&ink.expert), 3);
        p.set(&g.down_scale, 4);
        p.set_b(b(&ink.projected), 5);
        p.bytes(&cp, 6);
        p.dispatch(n * embd);
        p.checkpoint("moe_experts");
    }

    /// The attention of `slot` (layer l): Q, K, V, R and the sinks in place; the
    /// gated output into attended (and its half copy in a batch).
    fn ink_attention(&self, p: &mut Pass, slot: usize, l: usize, n: usize) {
        let c = &self.model.config;
        let ink = self.ink();
        let ik = self.ik();
        let g = &ink.layers[l];
        let heads = c.head_count as usize;
        let kv_heads = c.kv_head_count as usize;
        let hd = c.head_dim as usize;
        let rows = ink.slot_rows[slot];
        let off = ink.slot_offset[slot];
        let qp = InkQkvParams {
            n: n as u32,
            position: self.position as u32,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            dim: hd as u32,
            rel: c.inkling.rel_length,
            rows: rows as u32,
            full: !g.slides as u32,
            qk_clip: c.inkling.qk_clip,
            rel_clip: c.inkling.rel_clip,
            eps: c.rms_epsilon,
            inv_floor: 1.0f32 / c.inkling.log_scale_floor as f32,
            alpha: c.inkling.log_scale_alpha,
        };
        p.pipeline(&ik.qkv);
        p.set_b(b(&ink.q), 0);
        p.set_b(b(&ink.rel), 1);
        p.set_b(b(&ink.k), 2);
        p.set_b(b(&ink.v), 3);
        p.set(&g.q_clip, 4);
        p.set(&g.rel_clip, 5);
        p.set_at(b(&ink.k_cache), off, 6);
        p.set_at(b(&ink.v_cache), off, 7);
        p.bytes(&qp, 8);
        p.groups_2d(heads + 2 * kv_heads, n, 32);
        p.checkpoint("norm_rope");

        let window = if g.slides { c.sliding_window as usize } else { 0 };
        let extent = if g.slides {
            c.sliding_window as usize
        } else {
            c.inkling.rel_extent as usize
        };
        let last = self.position + n - 1;
        let start = if window != 0 && last + 1 > window {
            last + 1 - window
        } else {
            0
        };
        let most = last + 1 - start; // the positions the last token sees: the most of any
        let (splits, chunk) = if n <= SMALL_BATCH {
            let chunk = 128 * most.div_ceil(128 * MAX_SPLITS).max(1);
            (most.div_ceil(chunk), chunk)
        } else {
            (1, most.div_ceil(128) * 128)
        };
        let ap = InkAttnParams {
            n: n as u32,
            position: self.position as u32,
            heads: heads as u32,
            kv_heads: kv_heads as u32,
            dim: hd as u32,
            rows: rows as u32,
            window: window as u32,
            extent: extent as u32,
            rel: c.inkling.rel_length,
            splits: splits as u32,
            chunk: chunk as u32,
            write_half: self.tiled(n) as u32,
            scale: 1.0f32 / (hd as f32).sqrt(),
        };
        let attended_h = if self.tiled(n) {
            b(&ink.attended_h)
        } else {
            b(&ink.attended)
        };
        // --kv q8: a few tokens read the q8_0 rows; a batch widens the slot's rows to
        // halves first (its kernel is bound by arithmetic, not the cache's bytes).
        let (pipeline, k_rows, v_rows, rows_at) = match (&ik.attention_q8, &self.k.kv_widen) {
            (Some(q8), _) if n <= SMALL_BATCH => (q8, b(&ink.k_cache), b(&ink.v_cache), off),
            (Some(_), Some(widen)) => {
                let wp = KvWidenParams {
                    kv_heads: kv_heads as u32,
                    max_context: rows as u32,
                    head_dim: hd as u32,
                    end: rows.min(self.position + n) as u32,
                };
                p.pipeline(widen);
                p.set_at(b(&ink.k_cache), off, 0);
                p.set_at(b(&ink.v_cache), off, 1);
                p.set_b(b(&ink.k_wide), 2);
                p.set_b(b(&ink.v_wide), 3);
                p.bytes(&wp, 4);
                p.groups((kv_heads * wp.end as usize * hd / 4).div_ceil(256), 256);
                p.checkpoint("kv_widen");
                (&ik.attention, b(&ink.k_wide), b(&ink.v_wide), 0)
            }
            _ => (&ik.attention, b(&ink.k_cache), b(&ink.v_cache), off),
        };
        p.pipeline(pipeline);
        p.set_b(b(&ink.q), 0);
        p.set_at(k_rows, rows_at, 1);
        p.set_at(v_rows, rows_at, 2);
        p.set_b(b(&ink.rel), 3);
        p.set_b(b(&ink.sink), 4);
        p.set(&g.rel_bias, 5);
        p.set_b(b(&ink.gate), 6);
        p.set_b(b(&ink.attended), 7);
        p.set_b(attended_h, 8);
        p.set_b(b(&ink.partial), 9);
        p.bytes(&ap, 10);
        p.groups_3d(splits, kv_heads, n, 128);
        if splits > 1 {
            p.pipeline(&ik.attn_combine);
            p.set_b(b(&ink.partial), 0);
            p.set_b(b(&ink.gate), 1);
            p.set_b(b(&ink.attended), 2);
            p.set_b(attended_h, 3);
            p.bytes(&ap, 4);
            p.groups(n * heads, 128);
        }
        p.checkpoint("attention");
    }

    /// One layer evaluation: cache slot `slot` of physical layer l (with the
    /// messages if `looped`); `blocks` holds the completed blocks' state slots.
    fn ink_layer(
        &self,
        p: &mut Pass,
        slot: usize,
        l: usize,
        n: usize,
        looped: bool,
        blocks: &mut Vec<usize>,
        free: &mut Vec<usize>,
    ) {
        let c = &self.model.config;
        let ink = self.ink();
        let g = &ink.layers[l];
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let kv_heads = c.kv_head_count as usize;
        let hd = c.head_dim as usize;
        let (qdim, kvdim) = (heads * hd, kv_heads * hd);
        let taps = c.inkling.conv_taps as usize;
        let tiled = self.tiled(n);
        let eps = c.rms_epsilon;
        let x = self.s.x.as_deref();
        let region = MAX_BATCH * embd * 4; // bytes of an inputs / messages region
        let inputs = b(&ink.inputs);
        let states_with_cur = |blocks: &[usize]| -> Vec<usize> {
            let mut v: Vec<usize> = blocks.iter().rev().copied().collect();
            v.push(CUR);
            v
        };
        let states = b(&ink.states);
        let slot_off = |s: usize| s * region;

        // The attention's inputs: the partial sum (read in place), or its depth attention
        // (three regions of inputs on the full layers, one on the sliding ones).
        let mixed3 = g.attn_res_query.is_some() && !g.slides;
        let mut source = inputs;
        if g.attn_res_query.is_some() {
            self.ink_norm(p, x, 0, embd, None, MIX_EPS, states, None, 0, embd, n, false);
            self.ink_mix(
                p,
                &states_with_cur(blocks),
                &g.attn_res_query,
                if g.slides { 1 } else { 3 },
                inputs,
                n,
                0,
            );
        } else if looped {
            self.ink_copy(p, x, 0, inputs, 0, n * embd);
        } else {
            source = x;
        }
        let mut src = if mixed3 { [0u32, 1, 2] } else { [0, 0, 0] };
        let distinct = !g.slides || looped;
        if looped {
            if tiled {
                if !mixed3 {
                    self.ink_copy(p, inputs, 0, inputs, region, n * embd);
                    self.ink_copy(p, inputs, 0, inputs, 2 * region, n * embd);
                }
                for j in 0..3 {
                    self.ink_control(p, l, j, inputs, j * region, j * region, n);
                }
            } else {
                self.ink_controls(p, l, n, &src[..], &[0, 1, 2], &[0, 1, 2]);
            }
            src = [0, 1, 2];
        }
        let norms = if g.slides {
            [&g.attn_norm, &g.attn_norm, &g.attn_norm]
        } else {
            [&g.q_norm, &g.k_norm, &g.v_norm]
        };
        let np = InkNorm3Params {
            dim: embd as u32,
            region: (MAX_BATCH * embd) as u32,
            eps,
            write_half: tiled as u32,
            src,
        };
        p.pipeline(&self.ik().norm3);
        p.set_b(source, 0);
        for j in 0..3 {
            p.set(norms[j], 1 + j);
            p.set_b(b(&ink.normed[j]), 4 + j);
            p.set_b(b(&ink.normed_h[j]), 7 + j);
        }
        p.bytes(&np, 10);
        p.groups_2d(n, if distinct { 3 } else { 1 }, 256);
        p.checkpoint("norm");
        let normed = |j: usize| {
            let j = if distinct { j } else { 0 };
            Act {
                f: b(&ink.normed[j]),
                h: b(&ink.normed_h[j]),
            }
        };
        self.matmul(
            p,
            &[
                Target {
                    w: &g.q,
                    rows: qdim,
                    out: act_f(&ink.q),
                },
                Target {
                    w: &g.gate,
                    rows: qdim,
                    out: act_f(&ink.gate),
                },
                Target {
                    w: &g.rel,
                    rows: c.inkling.rel_length as usize * heads,
                    out: act_f(&ink.rel),
                },
            ],
            embd,
            normed(0),
            n,
        );
        let gemv = |w: &Buf, rows: usize, input: Act, out: &B| {
            let t = Target {
                w,
                rows,
                out: act_f(out),
            };
            self.encode_matmul(p, &[t], embd, input, n, STORE, None, 0, true);
        };
        gemv(&g.sink, heads, normed(0), &ink.sink);
        let k_t = Target {
            w: &g.k,
            rows: kvdim,
            out: act_f(&ink.k_raw),
        };
        let v_t = Target {
            w: &g.v,
            rows: kvdim,
            out: act_f(&ink.v_raw),
        };
        if distinct {
            self.matmul(p, &[k_t], embd, normed(1), n);
            self.matmul(p, &[v_t], embd, normed(2), n);
        } else {
            self.matmul(p, &[k_t, v_t], embd, normed(0), n);
        }
        if !g.slides {
            gemv(&g.k_conv_proj, taps * kv_heads, normed(1), &ink.k_dyn);
            gemv(&g.v_conv_proj, taps * kv_heads, normed(2), &ink.v_dyn);
        }
        p.checkpoint("matmul_qkv");
        let dyn_k = (!g.slides).then_some((b(&ink.k_dyn), kv_heads));
        let dyn_v = (!g.slides).then_some((b(&ink.v_dyn), kv_heads));
        self.ink_conv(p, slot, 0, b(&ink.k_raw), kvdim, &g.k_conv, dyn_k, b(&ink.k), false, n);
        self.ink_conv(
            p,
            slot,
            kvdim,
            b(&ink.v_raw),
            kvdim,
            &g.v_conv,
            dyn_v,
            b(&ink.v),
            false,
            n,
        );
        p.checkpoint("conv");
        self.ink_attention(p, slot, l, n);
        self.matmul(
            p,
            &[Target {
                w: &g.o,
                rows: embd,
                out: act_f(&ink.projected),
            }],
            qdim,
            Act {
                f: b(&ink.attended),
                h: b(&ink.attended_h),
            },
            n,
        );
        p.checkpoint("matmul_o");
        // The residual: a new block (the partial sum's norm kept, the attention output the new sum) or the sum.
        let starts = l % c.inkling.block_size as usize == 0;
        if starts {
            let s = free.pop().expect("a free state slot");
            self.ink_norm(
                p,
                x,
                0,
                embd,
                None,
                MIX_EPS,
                states,
                None,
                slot_off(s) / 4,
                embd,
                n,
                false,
            );
            blocks.push(s);
        }
        self.ink_conv(
            p,
            slot,
            2 * kvdim,
            b(&ink.projected),
            embd,
            &g.attn_post_conv,
            None,
            x,
            !starts,
            n,
        );
        // The MoE's input.
        self.ink_norm(p, x, 0, embd, None, MIX_EPS, states, None, 0, embd, n, false);
        self.ink_mix(p, &states_with_cur(blocks), &g.ffn_res_query, 1, inputs, n, 0);
        if looped {
            if tiled {
                self.ink_control(p, l, 3, inputs, 0, 3 * region, n);
            } else {
                self.ink_controls(p, l, n, &[0], &[0], &[3]);
            }
        }
        self.ink_norm(
            p,
            inputs,
            0,
            embd,
            Some(&g.ffn_norm),
            eps,
            b(&ink.normed[0]),
            b(&ink.normed_h[0]),
            0,
            embd,
            n,
            tiled,
        );
        p.checkpoint("norm");
        self.ink_moe(p, l, n);
        self.ink_conv(
            p,
            slot,
            2 * kvdim + embd,
            b(&ink.projected),
            embd,
            &g.ffn_post_conv,
            None,
            x,
            true,
            n,
        );
        p.checkpoint("conv");
    }

    /// Encodes the batch of `n` tokens (already in the tokens buffer).
    pub(super) fn encode_inkling(&self, p: &mut Pass, n: usize, all_logits: bool) {
        let model = &*self.model;
        let c = &model.config;
        let ink = self.ink();
        let ik = &c.inkling;
        let embd = c.embedding_dim as usize;
        let layers = c.layer_count as usize;
        let x = self.s.x.as_deref();
        let states = b(&ink.states);
        let region = MAX_BATCH * embd * 4;

        // The normalised token embeddings; an image's rows (copied into x by
        // eval_batch) as they are, as llama.cpp takes raw embeddings.
        if self.image_rows.is_null() {
            p.pipeline(&self.k.embed_q80);
            p.set(&self.token_embd, 0);
            p.set_b(self.s.tokens.as_deref(), 1);
            p.set_b(x, 2);
            let embd32 = embd as u32;
            p.bytes(&embd32, 3);
            let one = 1.0f32;
            p.bytes(&one, 4);
            p.threads_2d(embd / 32, n, 32);
            self.ink_norm(
                p,
                x,
                0,
                embd,
                Some(&ink.embedding_norm),
                c.rms_epsilon,
                x,
                None,
                0,
                embd,
                n,
                false,
            );
            p.checkpoint("embed");
        }

        let mut blocks: Vec<usize> = Vec::new();
        let mut free: Vec<usize> = (1..STATE_SLOTS).rev().collect();
        let (start, end) = (ik.loop_start as usize, ik.loop_end as usize);
        for l in 0..start {
            self.ink_layer(p, l, l, n, false, &mut blocks, &mut free);
        }
        self.ink_copy(p, x, 0, b(&ink.prelude), 0, n * embd);
        let prelude_blocks = blocks.len();
        let mut bank: Vec<usize> = Vec::new();
        for pass in 0..ik.loop_count.max(1) as usize {
            if pass > 0 {
                // The bank: the previous pass's blocks after its first, and its output.
                free.append(&mut bank);
                bank = blocks.split_off((prelude_blocks + 1).min(blocks.len()));
                free.extend(blocks.drain(prelude_blocks..));
                let out = free.pop().expect("a free state slot");
                self.ink_norm(
                    p,
                    x,
                    0,
                    embd,
                    None,
                    MIX_EPS,
                    states,
                    None,
                    out * region / 4,
                    embd,
                    n,
                    false,
                );
                bank.push(out);
                self.ink_copy(p, b(&ink.prelude), 0, x, 0, n * embd);
            }
            for l in start..end {
                let slot = ik.slot_of(layers, l, pass);
                if pass > 0 {
                    // The messages: the bank's later blocks last first, then its output.
                    let (last, rest) = bank.split_last().expect("the bank's output");
                    let mut s: Vec<usize> = rest.iter().rev().copied().collect();
                    s.push(*last);
                    self.ink_mix(p, &s, &ink.layers[l].msg_query, 4, b(&ink.messages), n, 0);
                }
                self.ink_layer(p, slot, l, n, pass > 0, &mut blocks, &mut free);
            }
        }
        for l in end..layers {
            self.ink_layer(p, l, l, n, false, &mut blocks, &mut free);
        }

        // The output: the depth attention, the norm, the logits soft-capped.
        let rows = if all_logits { n } else { 1 };
        let first = n - rows;
        self.ink_norm(p, x, 0, embd, None, MIX_EPS, states, None, 0, embd, n, false);
        let mut s: Vec<usize> = blocks.iter().rev().copied().collect();
        s.push(CUR);
        self.ink_mix(p, &s, &ink.output_res_query, 1, b(&ink.inputs), rows, first);
        let tiled = self.tiled(rows);
        self.ink_norm(
            p,
            b(&ink.inputs),
            0,
            embd,
            Some(&self.output_norm),
            c.rms_epsilon,
            b(&ink.normed[0]),
            b(&ink.normed_h[0]),
            0,
            embd,
            rows,
            tiled,
        );
        let stride = self.ink_logit_stride(rows);
        let output = Target {
            w: &self.output,
            rows: stride,
            out: act_f(&self.s.logits),
        };
        let normed = Act {
            f: b(&ink.normed[0]),
            h: b(&ink.normed_h[0]),
        };
        self.matmul(p, &[output], embd, normed, rows);
        if c.final_softcap != 0.0 {
            p.pipeline(&self.k.softcap);
            p.set_b(self.s.logits.as_deref(), 0);
            let count = (rows * stride) as u32;
            p.bytes(&count, 1);
            p.bytes(&c.final_softcap, 2);
            p.bytes(&1.0f32, 3);
            p.threads(count as usize);
        }
        p.checkpoint("output");
    }
}
