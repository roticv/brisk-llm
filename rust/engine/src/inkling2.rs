//! Thinking Machines' Inkling 2 (GGUF architecture "inkling2_loop") on the
//! CPU: the forward pass, after llama.cpp's graph (src/models/inkling2.cpp and
//! inkling2-loop.cpp), whose numerics it follows step for step.
//!
//! - **Layers and the loop.** The physical layers 0..loop_start run once, then
//!   the core [loop_start, loop_end) runs `loop_count` passes, each pass from
//!   the prelude's output, then the rest once. Each (layer, pass) is a cache
//!   slot with its own keys, values and convolution history (`ModelConfig`'s
//!   `InklingConfig::slot_of`). A pass after the first mixes a message into the
//!   core layers' Q, K, V and MoE inputs: the message is an attention over the
//!   previous pass's later blocks and output (learned queries per layer), and a
//!   rank-`gate_rank` controller makes the input (1 - forget) x + gain m, both
//!   gates tanh of projections of [norm(x); norm(m)].
//! - **Block attention residuals.** The residual restarts every `block_size`
//!   layers: the first layer of a block pushes its input onto the list of
//!   completed blocks and its attention output becomes the new partial sum.
//!   Before the attention (layers > 0), the MoE and the output norm, the input
//!   is a softmax attention over depth: learned queries against the RMS-
//!   normalised completed blocks and partial sum, a weighted sum of those
//!   normalised states (three queries, for Q, K and V, on the full layers).
//! - **Attention.** No RoPE: a relative-position bias per head, its rel_length
//!   features projected from the input and clipped, dotted with a learned table
//!   of distances (rel_extent on full layers, the window on sliding ones; past
//!   it the bias is 0). Q (scaled per channel) and K are clipped to an L2 norm
//!   of qk_clip, V RMS-normalised; full layers scale Q and the bias features by
//!   1 + alpha log(max(1, (pos + 1) / floor)). A sink logit per head and token
//!   joins the softmax; a sigmoid gate multiplies the output. Five of six
//!   layers slide over `sliding_window` positions (their cache is a ring).
//! - **Short convolutions.** Causal, conv_taps taps, with a residual and a
//!   scale: on K and V (full layers add input-dependent taps per key/value
//!   head), the attention output and the MoE output. The history is the last
//!   inputs of each slot's channels, kept for SNAPSHOT_STEPS more positions so
//!   a rollback of up to that many tokens needs no copy.
//! - **MoE.** Sigmoid router scores, a selection bias, the top expert_used
//!   renormalised and scaled; fused gate/up experts with the SITU activation
//!   beta tanh(g / beta) sigmoid(g) lb tanh(u / lb); per-expert weight scales
//!   (`Matrix::scale`, NVFP4 experts).
//! - The token embedding is RMS-normalised; the logits are soft-capped and
//!   stop at the real vocabulary.

use std::sync::Arc;
use std::time::Instant;

use brisk_kernels::f32 as fk;

use crate::cxx::partial_sort;
use crate::model::{Floats, Model, embedding_row, rms_norm_raw};
use crate::session::{GroupedTarget, MAX_BATCH, SNAPSHOT_STEPS, Session, Target, add_time, ink_window_held};
use crate::{Result, Shared, Token, cxx_max, fail, filled, fmadd};

/// llama.cpp's epsilon for the depth-attention states and the controllers' inputs.
const MIX_EPS: f32 = 1e-6;

fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0 + (-x).exp())
}

/// A score for a top-k selection with NaN below every number.
fn nan_lowest(v: f32) -> f32 {
    if v.is_nan() { f32::NEG_INFINITY } else { v }
}

/// The session's Inkling state: per cache slot the keys, values and
/// convolution history, and the batch's scratch.
pub(crate) struct State {
    /// Rows of the convolution history (conv_taps - 1 plus the rollback margin).
    hist: usize,
    /// Positions a sliding slot's cache holds (a ring), and a full slot's.
    ring: usize,
    /// The positions written since the session last started over: the rings
    /// hold the latest `ring` of them, which bounds how far back a rollback goes.
    top: usize,
    full: usize,
    /// Channels of a slot's convolutions: K, V, the attention output, the MoE output.
    channels: usize,
    keys: Vec<Vec<u16>>,
    values: Vec<Vec<u16>>,
    conv: Vec<Vec<f32>>,
    /// The batch's partial block sum and the completed blocks, normalised.
    cur: Vec<f32>,
    attn_out: Vec<f32>,
    prelude: Vec<f32>,
    blocks: Vec<Vec<f32>>,
    block_count: usize,
    /// The previous pass's later blocks and output (normalised), for the messages.
    bank: Vec<Vec<f32>>,
    bank_count: usize,
    cur_norm: Vec<f32>,
    inputs: [Vec<f32>; 3],
    normed: [Vec<f32>; 3],
    messages: [Vec<f32>; 4],
    ctrl_x: Vec<f32>,
    ctrl_low: Vec<f32>,
    ctrl_gain: Vec<f32>,
    ctrl_forget: Vec<f32>,
    q: Vec<f32>,
    gate: Vec<f32>,
    rel: Vec<f32>,
    sink: Vec<f32>,
    k_raw: Vec<f32>,
    v_raw: Vec<f32>,
    k_dyn: Vec<f32>,
    v_dyn: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    ffn_x: Vec<f32>,
    router: Vec<f32>,
    moe_x: Vec<f32>,
    moe_gate_up: Vec<f32>,
    moe_act: Vec<f32>,
    moe_out: Vec<f32>,
    moe_token: Vec<u32>,
    moe_slot: Vec<u32>,
    moe_weight: Vec<f32>,
    ffn_out: Vec<f32>,
    /// The log-scaled position factor per token of the batch.
    tau: Vec<f32>,
}

impl State {
    pub(crate) fn new(model: &Model, max_context: usize) -> State {
        let c = &model.config;
        let k = &c.inkling;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let qdim = heads * c.head_dim as usize;
        let kv_heads = c.kv_head_count as usize;
        let kvdim = kv_heads * c.head_dim as usize;
        let taps = k.conv_taps as usize;
        let slots = k.slots(c.layer_count) as usize;
        let used = c.expert_used as usize;
        let ff = c.expert_ff as usize;
        let b = MAX_BATCH;
        let rows = |w: usize| filled(b * w, 0.0f32);
        State {
            hist: taps - 1 + SNAPSHOT_STEPS,
            // A batch writes its keys before attending: the window plus a batch.
            ring: max_context.min(c.sliding_window as usize + MAX_BATCH),
            top: 0,
            full: max_context,
            channels: 2 * kvdim + 2 * embd,
            keys: (0..slots).map(|_| Vec::new()).collect(),
            values: (0..slots).map(|_| Vec::new()).collect(),
            conv: (0..slots).map(|_| Vec::new()).collect(),
            cur: rows(embd),
            attn_out: rows(embd),
            prelude: rows(embd),
            blocks: Vec::new(),
            block_count: 0,
            bank: Vec::new(),
            bank_count: 0,
            cur_norm: rows(embd),
            inputs: [rows(embd), rows(embd), rows(embd)],
            normed: [rows(embd), rows(embd), rows(embd)],
            messages: [rows(embd), rows(embd), rows(embd), rows(embd)],
            ctrl_x: rows(2 * embd),
            ctrl_low: rows(k.gate_rank as usize),
            ctrl_gain: rows(embd),
            ctrl_forget: rows(embd),
            q: rows(qdim),
            gate: rows(qdim),
            rel: rows(k.rel_length as usize * heads),
            sink: rows(heads),
            k_raw: rows(kvdim),
            v_raw: rows(kvdim),
            k_dyn: rows(taps * kv_heads),
            v_dyn: rows(taps * kv_heads),
            k: rows(kvdim),
            v: rows(kvdim),
            attended: rows(qdim),
            projected: rows(embd),
            ffn_x: rows(embd),
            router: rows(c.expert_count as usize),
            moe_x: rows(used * embd),
            moe_gate_up: rows(used * 2 * ff),
            moe_act: rows(used * ff),
            moe_out: rows(used * embd),
            moe_token: filled(b * used, 0),
            moe_slot: filled(b * used, 0),
            moe_weight: filled(b * used, 0.0),
            ffn_out: rows(embd),
            tau: filled(b, 1.0),
        }
    }

    /// Starts over: the convolution histories are zero before the first position.
    pub(crate) fn reset(&mut self) {
        for h in &mut self.conv {
            h.fill(0.0);
        }
        self.top = 0;
    }

    /// A completed-block buffer (grown on first use).
    fn block(&mut self, i: usize) -> &mut Vec<f32> {
        while self.blocks.len() <= i {
            self.blocks.push(filled(self.cur.len(), 0.0));
        }
        &mut self.blocks[i]
    }
}

/// The normalised states of a depth attention, as llama.cpp stacks them:
/// the completed blocks last first, then the current one.
fn stack(blocks: &[Vec<f32>], count: usize, current: &[f32]) -> Vec<Shared<f32>> {
    let mut s: Vec<Shared<f32>> = (0..count)
        .rev()
        .map(|i| Shared(blocks[i].as_ptr().cast_mut()))
        .collect();
    s.push(Shared(current.as_ptr().cast_mut()));
    s
}

impl Session {
    /// `n` rows of `x` RMS-normalised (no weight, llama.cpp's 1e-6) into `out`.
    fn plain_norm(&mut self, x: *const f32, out: *mut f32, n: usize, dim: usize) {
        let (x, out) = (Shared(x.cast_mut()), Shared(out));
        // SAFETY: task t normalises its own row.
        self.pool.run(n, &|t| unsafe {
            rms_norm_raw(x.at(t * dim), dim, &[], MIX_EPS, out.at(t * dim))
        });
    }

    /// `n` rows RMS-normalised with a weight and the model's epsilon.
    fn weighted_norm(&mut self, x: *const f32, weight: Floats, out: *mut f32, n: usize) {
        let dim = self.model.config.embedding_dim as usize;
        let eps = self.model.config.rms_epsilon;
        let (x, out) = (Shared(x.cast_mut()), Shared(out));
        let w = weight.as_slice();
        // SAFETY: task t normalises its own row.
        self.pool.run(n, &|t| unsafe {
            rms_norm_raw(x.at(t * dim), dim, w, eps, out.at(t * dim))
        });
    }

    /// The depth attention of llama.cpp's `mix`: per token, query j's softmax
    /// (scaled by 1/sqrt(embd)) over the normalised states, and the weighted sum
    /// of the states into outs[j].
    fn mix(&mut self, states: &[Shared<f32>], queries: Floats, outs: &[Shared<f32>], n: usize) {
        let timed = Instant::now();
        let embd = self.model.config.embedding_dim as usize;
        let scale = 1.0f32 / (embd as f32).sqrt();
        let query = queries.as_slice();
        // SAFETY: task t reads its own rows of the states and writes its own rows of the outputs.
        self.pool.run(n, &|t| unsafe {
            let m = states.len();
            let mut p = filled(m, 0.0f32);
            for (j, out) in outs.iter().enumerate() {
                let q = query[j * embd..(j + 1) * embd].as_ptr();
                let mut max = f32::NEG_INFINITY;
                for s in 0..m {
                    p[s] = fk::dot_f32(states[s].at(t * embd), q, embd) * scale;
                    max = cxx_max(max, p[s]);
                }
                let mut sum = 0.0f64;
                for s in 0..m {
                    p[s] = (p[s] - max).exp();
                    sum += p[s] as f64;
                }
                let inv = (1.0 / sum) as f32;
                for s in 0..m {
                    p[s] *= inv;
                }
                let o = out.at(t * embd);
                for e in 0..embd {
                    let mut acc = 0.0f32;
                    for s in 0..m {
                        acc = fmadd(p[s], *states[s].at(t * embd + e), acc);
                    }
                    *o.add(e) = acc;
                }
            }
        });
        add_time(&mut self.profile.activation, timed);
    }

    /// A loop controller: x <- (x - tanh(forget g) x) + tanh(gain g) m, g = down [norm(x); norm(m)].
    fn control(&mut self, st: &mut State, l: usize, ctrl: usize, x: *mut f32, m: *const f32, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let layer = &model.layers[l].inkling;
        let embd = model.config.embedding_dim as usize;
        let (xs, ms) = (Shared(x), Shared(m.cast_mut()));
        let ctrl_x = Shared::of(&mut st.ctrl_x);
        // SAFETY: task t writes its own row.
        self.pool.run(n, &|t| unsafe {
            rms_norm_raw(xs.at(t * embd), embd, &[], MIX_EPS, ctrl_x.at(t * 2 * embd));
            rms_norm_raw(ms.at(t * embd), embd, &[], MIX_EPS, ctrl_x.at(t * 2 * embd + embd));
        });
        let low = st.ctrl_low.as_mut_ptr();
        self.multiply_one(&layer.ctrl_down[ctrl], ctrl_x.0, n, low)?;
        let (gain, forget) = (Shared::of(&mut st.ctrl_gain), Shared::of(&mut st.ctrl_forget));
        let targets = [
            Target {
                matrix: &layer.ctrl_gain[ctrl],
                out: gain.0,
            },
            Target {
                matrix: &layer.ctrl_forget[ctrl],
                out: forget.0,
            },
        ];
        self.multiply(&targets, low, n)?;
        let timed = Instant::now();
        // SAFETY: task t updates its own row.
        self.pool.run(n, &|t| unsafe {
            for e in 0..embd {
                let i = t * embd + e;
                let xv = *xs.at(i);
                let kept = xv - (*forget.at(i)).tanh() * xv;
                *xs.at(i) = kept + (*gain.at(i)).tanh() * *ms.at(i);
            }
        });
        add_time(&mut self.profile.activation, timed);
        Ok(())
    }

    /// A short convolution over the batch for `cols` channels at offset `offset`
    /// of slot's history: out[t] = (x[t] + conv[t]) / sqrt(taps (2 with dynamic
    /// taps) + 1), conv[t] = sum_k w[k] x[t - taps + 1 + k] plus, per head,
    /// sum_lag dyn[t][lag] x[t - lag]. Then the history takes the batch's inputs.
    fn convolve(
        &mut self,
        st: &mut State,
        slot: usize,
        offset: usize,
        x: *const f32,
        cols: usize,
        weight: Floats,
        dynamic: Option<(*const f32, usize)>,
        out: *mut f32,
        n: usize,
    ) {
        let timed = Instant::now();
        let taps = self.model.config.inkling.conv_taps as usize;
        let (hist, channels, position) = (st.hist, st.channels, self.position);
        if st.conv[slot].is_empty() {
            st.conv[slot] = filled(hist * channels, 0.0);
        }
        let history = Shared::of(&mut st.conv[slot]);
        let (xs, os) = (Shared(x.cast_mut()), Shared(out));
        let w = weight.as_slice();
        let scale = 1.0f32 / (((if dynamic.is_some() { 2 } else { 1 }) * taps + 1) as f32).sqrt();
        let dynamic = dynamic.map(|(p, heads)| (Shared(p.cast_mut()), heads));
        // The input at batch offset q (negative: before the batch, from the history; zero before the sequence).
        let input = move |q: isize, c: usize| -> f32 {
            if q >= 0 {
                // SAFETY: a row of the batch.
                return unsafe { *xs.at(q as usize * cols + c) };
            }
            let p = position as isize + q;
            if p < 0 {
                return 0.0;
            }
            // SAFETY: a row of the history.
            unsafe { *history.at((p as usize % hist) * channels + offset + c) }
        };
        // SAFETY: task t writes its own output row and reads the history before it is updated.
        self.pool.run(n, &|t| unsafe {
            let t = t as isize;
            for c in 0..cols {
                let mut sum = 0.0f32;
                for k in 0..taps {
                    sum = fmadd(input(t - (taps - 1 - k) as isize, c), w[k + taps * c], sum);
                }
                if let Some((d, heads)) = dynamic {
                    let head = c / (cols / heads);
                    for lag in 0..taps {
                        let tap = *d.at(t as usize * heads * taps + head * taps + lag);
                        sum += input(t - lag as isize, c) * tap;
                    }
                }
                *os.at(t as usize * cols + c) = (*xs.at(t as usize * cols + c) + sum) * scale;
            }
        });
        // The history: the inputs of the batch's last positions.
        for t in n.saturating_sub(hist)..n {
            let row = ((position + t) % hist) * channels + offset;
            // SAFETY: a row of the batch into its history row.
            unsafe { std::ptr::copy_nonoverlapping(xs.at(t * cols), history.at(row), cols) };
        }
        add_time(&mut self.profile.activation, timed);
    }

    /// The attention of slot `slot` (physical layer l) for the batch, from the
    /// clipped queries, keys and values in `st.q`, `st.k`, `st.v`, the bias
    /// features in `st.rel` and the sinks in `st.sink`, into `st.attended`.
    fn inkling_attention(&mut self, st: &mut State, slot: usize, l: usize, n: usize) {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let ink = &c.inkling;
        let layer = &model.layers[l].inkling;
        let hd = c.head_dim as usize;
        let heads = c.head_count as usize;
        let kv_heads = c.kv_head_count as usize;
        let per_kv = heads / kv_heads;
        let (qdim, kvdim) = (heads * hd, kv_heads * hd);
        let rel = ink.rel_length as usize;
        let slides = c.layer_slides(l);
        let window = c.sliding_window as usize;
        let extent = if slides { window } else { ink.rel_extent as usize };
        let rows = if slides { st.ring } else { st.full };
        let position = self.position;
        let scale = 1.0f32 / (hd as f32).sqrt();
        if st.keys[slot].is_empty() {
            st.keys[slot] = filled(kv_heads * rows * hd, 0);
            st.values[slot] = filled(kv_heads * rows * hd, 0);
        }
        let keys = Shared::of(&mut st.keys[slot]);
        let values = Shared::of(&mut st.values[slot]);
        let (k, v) = (Shared::of(&mut st.k), Shared::of(&mut st.v));
        let timed = Instant::now();
        // The batch's keys and values into the cache (position p at row p % rows).
        // SAFETY: task t writes its own position's rows.
        self.pool.run(n, &|t| unsafe {
            let row = (position + t) % rows;
            for g in 0..kv_heads {
                fk::store_f16(k.at(t * kvdim + g * hd), keys.at((g * rows + row) * hd), hd);
                fk::store_f16(v.at(t * kvdim + g * hd), values.at((g * rows + row) * hd), hd);
            }
        });
        let (q, relf, sink, attended) = (
            Shared::of(&mut st.q),
            Shared::of(&mut st.rel),
            Shared::of(&mut st.sink),
            Shared::of(&mut st.attended),
        );
        let table = layer.rel_bias.as_slice();
        // SAFETY: task (t, g) reads the cache and writes the attended slices of
        // token t's query heads of key/value head g.
        self.pool.run(n * kv_heads, &|task| unsafe {
            let (t, g) = (task / kv_heads, task % kv_heads);
            let p = position + t;
            let start = if slides && p + 1 > window { p + 1 - window } else { 0 };
            let count = p + 1 - start;
            // The positions as (first cache row, length) runs: one, or two where the ring wraps.
            let first = start % rows;
            let runs = if first + count <= rows {
                [(first, count), (0, 0)]
            } else {
                [(first, rows - first), (0, count - (rows - first))]
            };
            let mut scores = filled(per_kv * count, 0.0f32);
            let mut queries = [std::ptr::null::<f32>(); 16];
            let mut outs = [std::ptr::null_mut::<f32>(); 16];
            let mut done = 0;
            for &(r0, len) in &runs {
                if len == 0 {
                    continue;
                }
                for i in 0..per_kv {
                    queries[i] = q.at(t * qdim + (g * per_kv + i) * hd);
                    outs[i] = scores.as_mut_ptr().add(i * count + done);
                }
                fk::scores_f32(
                    queries.as_ptr(),
                    per_kv,
                    keys.at((g * rows + r0) * hd),
                    hd,
                    len,
                    hd,
                    scale,
                    outs.as_ptr(),
                );
                done += len;
            }
            let mut bias = filled(extent.min(count) + 1, 0.0f32);
            for i in 0..per_kv {
                let h = g * per_kv + i;
                let r = relf.at(t * rel * heads + h * rel);
                let s = *sink.at(t * heads + h);
                // bias[d] - sink for the distances in view; past the table, 0 - sink
                for (d, b) in bias.iter_mut().enumerate().take(extent.min(count)) {
                    let mut acc = 0.0f32;
                    for j in 0..rel {
                        acc = fmadd(table[d * rel + j], *r.add(j), acc);
                    }
                    *b = acc - s;
                }
                let beyond = 0.0f32 - s;
                let row = &mut scores[i * count..(i + 1) * count];
                // the sink logit, 0, takes part in the maximum and the sum
                let mut max = 0.0f32;
                for (j, sc) in row.iter_mut().enumerate() {
                    let d = p - (start + j);
                    *sc += if d < extent { bias[d] } else { beyond };
                    max = cxx_max(max, *sc);
                }
                let mut sum = 0.0f32;
                for sc in row.iter_mut() {
                    *sc = (*sc - max).exp();
                    sum += *sc;
                }
                sum += (0.0 - max).exp();
                let inv = 1.0f32 / sum;
                for sc in row.iter_mut() {
                    *sc *= inv;
                }
            }
            // The weighted values, run by run.
            let out = attended.at(t * qdim + g * per_kv * hd);
            let mut part = if runs[1].1 != 0 {
                filled(per_kv * hd, 0.0f32)
            } else {
                Vec::new()
            };
            let mut done = 0;
            for (run, &(r0, len)) in runs.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let target = if run == 0 { out } else { part.as_mut_ptr() };
                fk::weighted_sum_f32(
                    values.at((g * rows + r0) * hd),
                    hd,
                    len,
                    scores.as_ptr().add(done),
                    count,
                    per_kv,
                    hd,
                    target,
                );
                if run == 1 {
                    for i in 0..per_kv * hd {
                        *out.add(i) += part[i];
                    }
                }
                done += len;
            }
        });
        add_time(&mut self.profile.attention, timed);
    }

    /// One layer evaluation: cache slot `slot` of physical layer `l` (whose
    /// index also places the block boundaries), with the messages in
    /// `st.messages` if `looped`.
    fn inkling_layer(&mut self, st: &mut State, slot: usize, l: usize, n: usize, looped: bool) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let ink = &c.inkling;
        let layer = &model.layers[l];
        let li = &layer.inkling;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let hd = c.head_dim as usize;
        let kv_heads = c.kv_head_count as usize;
        let (qdim, kvdim) = (heads * hd, kv_heads * hd);
        let rel = ink.rel_length as usize;
        let slides = c.layer_slides(l);

        // The attention's inputs: the partial sum, or its depth attention (one
        // query on sliding layers, one each for Q, K and V on full ones).
        if li.attn_res_query.is_empty() {
            st.inputs[0][..n * embd].copy_from_slice(&st.cur[..n * embd]);
        } else {
            let cur_norm = st.cur_norm.as_mut_ptr();
            self.plain_norm(st.cur.as_ptr(), cur_norm, n, embd);
            let states = stack(&st.blocks, st.block_count, &st.cur_norm);
            let outs: Vec<Shared<f32>> = (0..if slides { 1 } else { 3 })
                .map(|j| Shared::of(&mut st.inputs[j]))
                .collect();
            self.mix(&states, li.attn_res_query, &outs, n);
        }
        // Q, K and V read different inputs on full layers and wherever messages are mixed in.
        let distinct = !slides || looped;
        if distinct && (slides || li.attn_res_query.is_empty()) {
            let (a, rest) = st.inputs.split_at_mut(1);
            rest[0][..n * embd].copy_from_slice(&a[0][..n * embd]);
            rest[1][..n * embd].copy_from_slice(&a[0][..n * embd]);
        }
        if looped {
            for j in 0..3 {
                let x = st.inputs[j].as_mut_ptr();
                let m = st.messages[j].as_ptr();
                self.control(st, l, j, x, m, n)?;
            }
        }
        if slides {
            for j in 0..if distinct { 3 } else { 1 } {
                let (x, out) = (st.inputs[j].as_ptr(), st.normed[j].as_mut_ptr());
                self.weighted_norm(x, layer.attention_norm, out, n);
            }
        } else {
            for (j, norm) in [li.q_input_norm, li.k_input_norm, li.v_input_norm]
                .into_iter()
                .enumerate()
            {
                let (x, out) = (st.inputs[j].as_ptr(), st.normed[j].as_mut_ptr());
                self.weighted_norm(x, norm, out, n);
            }
        }

        // Projections.
        {
            let q_targets = [
                Target {
                    matrix: &layer.query,
                    out: st.q.as_mut_ptr(),
                },
                Target {
                    matrix: &li.gate,
                    out: st.gate.as_mut_ptr(),
                },
                Target {
                    matrix: &li.rel,
                    out: st.rel.as_mut_ptr(),
                },
                Target {
                    matrix: &li.sink,
                    out: st.sink.as_mut_ptr(),
                },
            ];
            let mut k_targets = vec![Target {
                matrix: &layer.key,
                out: st.k_raw.as_mut_ptr(),
            }];
            let mut v_targets = vec![Target {
                matrix: &layer.value,
                out: st.v_raw.as_mut_ptr(),
            }];
            if !slides {
                k_targets.push(Target {
                    matrix: &li.k_conv_proj,
                    out: st.k_dyn.as_mut_ptr(),
                });
                v_targets.push(Target {
                    matrix: &li.v_conv_proj,
                    out: st.v_dyn.as_mut_ptr(),
                });
            }
            if distinct {
                self.multiply(&q_targets, st.normed[0].as_ptr(), n)?;
                self.multiply(&k_targets, st.normed[1].as_ptr(), n)?;
                self.multiply(&v_targets, st.normed[2].as_ptr(), n)?;
            } else {
                let mut all = q_targets.to_vec();
                all.extend(k_targets);
                all.extend(v_targets);
                self.multiply(&all, st.normed[0].as_ptr(), n)?;
            }
        }
        let dynamic_k = (!slides).then_some((st.k_dyn.as_ptr(), kv_heads));
        let dynamic_v = (!slides).then_some((st.v_dyn.as_ptr(), kv_heads));
        let (k_raw, k_out) = (st.k_raw.as_ptr(), st.k.as_mut_ptr());
        self.convolve(st, slot, 0, k_raw, kvdim, li.k_conv, dynamic_k, k_out, n);
        let (v_raw, v_out) = (st.v_raw.as_ptr(), st.v.as_mut_ptr());
        self.convolve(st, slot, kvdim, v_raw, kvdim, li.v_conv, dynamic_v, v_out, n);

        // Q, K and R clipped, V normalised, the full layers' positions log-scaled.
        {
            let timed = Instant::now();
            let (q, k, v, r) = (
                Shared::of(&mut st.q),
                Shared::of(&mut st.k),
                Shared::of(&mut st.v),
                Shared::of(&mut st.rel),
            );
            let tau = &st.tau;
            let (q_clip, rel_clip) = (li.q_clip.as_slice(), li.rel_clip.as_slice());
            let (qk_clip, r_clip, eps) = (ink.qk_clip, ink.rel_clip, c.rms_epsilon);
            // x * min(1, t / |x|) as llama.cpp computes it: x / max(|x|, t), then times t.
            let clip = |x: *mut f32, scale: Option<&[f32]>, dim: usize, threshold: f32, factor: f32| {
                // SAFETY: dim values at x.
                unsafe {
                    if let Some(s) = scale {
                        for i in 0..dim {
                            *x.add(i) *= s[i];
                        }
                    }
                    let mut sum = 0.0f64;
                    for i in 0..dim {
                        let v = *x.add(i);
                        sum += (v * v) as f64;
                    }
                    let inv = 1.0f32 / cxx_max((sum as f32).sqrt(), threshold);
                    for i in 0..dim {
                        *x.add(i) = *x.add(i) * inv * threshold;
                        if factor != 1.0 {
                            *x.add(i) *= factor;
                        }
                    }
                }
            };
            // SAFETY: task t transforms its own rows.
            self.pool.run(n, &|t| unsafe {
                let factor = if slides { 1.0 } else { tau[t] };
                for h in 0..heads {
                    clip(
                        q.at(t * qdim + h * hd),
                        Some(&q_clip[h * hd..(h + 1) * hd]),
                        hd,
                        qk_clip,
                        factor,
                    );
                    clip(
                        r.at(t * rel * heads + h * rel),
                        Some(&rel_clip[h * rel..(h + 1) * rel]),
                        rel,
                        r_clip,
                        factor,
                    );
                }
                for g in 0..kv_heads {
                    clip(k.at(t * kvdim + g * hd), None, hd, qk_clip, 1.0);
                    let vh = v.at(t * kvdim + g * hd);
                    rms_norm_raw(vh, hd, &[], eps, vh);
                }
            });
            add_time(&mut self.profile.norm_rope, timed);
        }

        self.inkling_attention(st, slot, l, n);
        {
            let timed = Instant::now();
            let (a, gate) = (Shared::of(&mut st.attended), Shared::of(&mut st.gate));
            // SAFETY: task t gates its own row.
            self.pool.run(n, &|t| unsafe {
                for i in t * qdim..(t + 1) * qdim {
                    *a.at(i) *= sigmoid(*gate.at(i));
                }
            });
            add_time(&mut self.profile.activation, timed);
        }
        let projected = st.projected.as_mut_ptr();
        self.multiply_one(&layer.attention_output, st.attended.as_ptr(), n, projected)?;
        let attn_out = st.attn_out.as_mut_ptr();
        self.convolve(
            st,
            slot,
            2 * kvdim,
            projected,
            embd,
            li.attn_post_conv,
            None,
            attn_out,
            n,
        );

        // The residual: a new block starts here, or the attention output joins the partial sum.
        if l % ink.block_size as usize == 0 {
            let i = st.block_count;
            let cur = st.cur.as_ptr();
            let out = st.block(i).as_mut_ptr();
            self.plain_norm(cur, out, n, embd);
            st.block_count += 1;
            std::mem::swap(&mut st.cur, &mut st.attn_out);
        } else {
            let (cur, a) = (Shared::of(&mut st.cur), Shared::of(&mut st.attn_out));
            // SAFETY: task t adds its own row.
            self.pool.run(n, &|t| unsafe {
                for i in t * embd..(t + 1) * embd {
                    *cur.at(i) += *a.at(i);
                }
            });
        }

        // The MoE's input: the depth attention over the blocks and the partial sum.
        {
            let cur_norm = st.cur_norm.as_mut_ptr();
            self.plain_norm(st.cur.as_ptr(), cur_norm, n, embd);
            let states = stack(&st.blocks, st.block_count, &st.cur_norm);
            let outs = [Shared::of(&mut st.ffn_x)];
            self.mix(&states, li.ffn_res_query, &outs, n);
        }
        if looped {
            let (x, m) = (st.ffn_x.as_mut_ptr(), st.messages[3].as_ptr());
            self.control(st, l, 3, x, m, n)?;
        }
        let (x, out) = (st.ffn_x.as_ptr(), st.normed[0].as_mut_ptr());
        self.weighted_norm(x, layer.feed_forward_norm, out, n);
        self.inkling_moe(st, l, n)?;
        let (moe, ffn_out) = (st.projected.as_ptr(), st.ffn_out.as_mut_ptr());
        self.convolve(
            st,
            slot,
            2 * kvdim + embd,
            moe,
            embd,
            li.ffn_post_conv,
            None,
            ffn_out,
            n,
        );
        let (cur, f) = (Shared::of(&mut st.cur), Shared::of(&mut st.ffn_out));
        // SAFETY: task t adds its own row.
        self.pool.run(n, &|t| unsafe {
            for i in t * embd..(t + 1) * embd {
                *cur.at(i) += *f.at(i);
            }
        });
        if self.cpu_debug {
            let row = &st.cur[(n - 1) * embd..n * embd];
            let mut sum = 0.0f64;
            let mut peak = 0.0f32;
            for &v in row {
                sum += v.abs() as f64;
                peak = cxx_max(peak, v.abs());
            }
            eprintln!(
                "slot {slot} (layer {l}) pos {}: max|h| {peak:.4} mean|h| {:.6}  h[0..3] {:.5} {:.5} {:.5} {:.5}",
                self.position + n - 1,
                sum / embd as f64,
                row[0],
                row[1],
                row[2],
                row[3]
            );
        }
        Ok(())
    }

    /// The MoE for the batch: `st.normed[0]` to `st.projected`.
    fn inkling_moe(&mut self, st: &mut State, l: usize, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let ink = &c.inkling;
        let layer = &model.layers[l];
        let li = &layer.inkling;
        let embd = c.embedding_dim as usize;
        let experts = c.expert_count as usize;
        let used = c.expert_used as usize;
        let ff = c.expert_ff as usize;

        let router = st.router.as_mut_ptr();
        self.multiply_one(&layer.router, st.normed[0].as_ptr(), n, router)?;
        let mut choice = filled(n * used, 0u32);
        {
            let timed = Instant::now();
            let router = Shared(router);
            let choice = Shared::of(&mut choice);
            let weight = Shared::of(&mut st.moe_weight);
            let bias = li.expert_bias.as_slice();
            let w_scale = ink.expert_weights_scale;
            // SAFETY: task t routes its own token.
            self.pool.run(n, &|t| unsafe {
                let probs = std::slice::from_raw_parts_mut(router.at(t * experts), experts);
                for p in probs.iter_mut() {
                    *p = sigmoid(*p);
                }
                let selection: Vec<f32> = if bias.is_empty() {
                    probs.to_vec()
                } else {
                    probs.iter().zip(bias).map(|(p, b)| p + b).collect()
                };
                let mut index: Vec<u32> = (0..experts as u32).collect();
                partial_sort(&mut index, used, |&a, &b| {
                    let (sa, sb) = (nan_lowest(selection[a as usize]), nan_lowest(selection[b as usize]));
                    sa > sb || (sa == sb && a < b)
                });
                let mut sum = 0.0f64;
                for k in 0..used {
                    sum += probs[index[k] as usize] as f64;
                }
                let sum = (sum as f32) + 1e-20; // llama.cpp's expert_weights_norm_eps
                for k in 0..used {
                    *choice.at(t * used + k) = index[k];
                    let mut w = probs[index[k] as usize] / sum;
                    if w_scale != 0.0 && w_scale != 1.0 {
                        w *= w_scale;
                    }
                    *weight.at(t * used + k) = w;
                }
            });
            add_time(&mut self.profile.activation, timed);
        }

        // Assignments grouped by expert, their inputs gathered.
        let mut count = vec![0u32; experts + 1];
        for &e in &choice {
            count[e as usize + 1] += 1;
        }
        for e in 1..count.len() {
            count[e] += count[e - 1];
        }
        let mut fill: Vec<u32> = count[..experts].to_vec();
        for a in 0..n * used {
            let pos = fill[choice[a] as usize];
            fill[choice[a] as usize] += 1;
            st.moe_slot[a] = pos;
            st.moe_token[pos as usize] = (a / used) as u32;
        }
        {
            let moe_x = Shared::of(&mut st.moe_x);
            let normed = Shared::of(&mut st.normed[0]);
            let token = &st.moe_token;
            // SAFETY: task pos fills its own row.
            self.pool.run(n * used, &|pos| unsafe {
                std::ptr::copy_nonoverlapping(normed.at(token[pos] as usize * embd), moe_x.at(pos * embd), embd);
            });
        }
        let moe_x = Shared::of(&mut st.moe_x);
        let gate_up = Shared::of(&mut st.moe_gate_up);
        let act = Shared::of(&mut st.moe_act);
        let moe_out = Shared::of(&mut st.moe_out);
        let mut targets: Vec<GroupedTarget> = Vec::new();
        for e in 0..experts {
            let first = count[e] as usize;
            let rows = (count[e + 1] - count[e]) as usize;
            if rows != 0 {
                targets.push(GroupedTarget {
                    matrix: &li.gate_up_exps[e],
                    x: moe_x.at(first * embd),
                    n: rows,
                    out: gate_up.at(first * 2 * ff),
                });
            }
        }
        self.multiply_grouped(&targets);
        {
            let timed = Instant::now();
            let (beta, lb) = (ink.situ_beta, ink.situ_linear_beta);
            // SAFETY: task pos activates its own row.
            self.pool.run(n * used, &|pos| unsafe {
                let g = gate_up.at(pos * 2 * ff);
                let u = g.add(ff);
                let o = act.at(pos * ff);
                for i in 0..ff {
                    let gv = *g.add(i);
                    let a = (gv * (1.0 / beta)).tanh() * beta * sigmoid(gv);
                    let up = if lb > 0.0 {
                        (*u.add(i) * (1.0 / lb)).tanh() * lb
                    } else {
                        *u.add(i)
                    };
                    *o.add(i) = a * up;
                }
            });
            add_time(&mut self.profile.activation, timed);
        }
        targets.clear();
        for e in 0..experts {
            let first = count[e] as usize;
            let rows = (count[e + 1] - count[e]) as usize;
            if rows != 0 {
                targets.push(GroupedTarget {
                    matrix: &layer.down_exps[e],
                    x: act.at(first * ff),
                    n: rows,
                    out: moe_out.at(first * embd),
                });
            }
        }
        self.multiply_grouped(&targets);

        let timed = Instant::now();
        let out = Shared::of(&mut st.projected);
        let (slots, weights) = (&st.moe_slot, &st.moe_weight);
        // SAFETY: task t writes its own row: the weighted experts summed in selection order.
        self.pool.run(n, &|t| unsafe {
            let o = out.at(t * embd);
            for k in 0..used {
                let pos = slots[t * used + k] as usize;
                let w = weights[t * used + k];
                let e = moe_out.at(pos * embd);
                if k == 0 {
                    for i in 0..embd {
                        *o.add(i) = *e.add(i) * w;
                    }
                } else {
                    for i in 0..embd {
                        *o.add(i) += *e.add(i) * w;
                    }
                }
            }
        });
        add_time(&mut self.profile.activation, timed);
        Ok(())
    }

    pub(crate) fn eval_batch_inkling(&mut self, tokens: &[Token], all_logits: bool) -> Result<()> {
        let Some(mut st) = self.inkling.take() else {
            return fail("inkling2: the session has no state");
        };
        let result = self.inkling_forward(&mut st, tokens, all_logits);
        if result.is_ok() {
            st.top = st.top.max(self.position + tokens.len());
        }
        self.inkling = Some(st);
        result?;
        self.position += tokens.len();
        Ok(())
    }

    fn inkling_forward(&mut self, st: &mut State, tokens: &[Token], all_logits: bool) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let ink = &c.inkling;
        let n = tokens.len();
        let embd = c.embedding_dim as usize;
        let layers = c.layer_count as usize;
        let position = self.position;

        // The log-scaled positions: 1 + alpha log(max(1, (pos + 1) / floor)).
        let inv_floor = 1.0f32 / ink.log_scale_floor as f32;
        for t in 0..n {
            let x = cxx_max(((position + t) as f32 + 1.0) * inv_floor, 1.0);
            st.tau[t] = fmadd(x.ln(), ink.log_scale_alpha, 1.0);
        }

        // The normalised token embeddings, or an image's rows as they are (llama.cpp
        // normalises only token embeddings).
        if !self.input_rows.is_null() {
            // SAFETY: eval_image's rows, n of embd floats for this batch.
            let rows = unsafe { std::slice::from_raw_parts(self.input_rows, n * embd) };
            st.cur[..n * embd].copy_from_slice(rows);
        } else {
            let cur = Shared::of(&mut st.cur);
            let norm = model.embedding_norm.as_slice();
            let eps = c.rms_epsilon;
            let model = &*model;
            // SAFETY: task t writes its own row.
            self.pool.run(n, &|t| unsafe {
                let row = std::slice::from_raw_parts_mut(cur.at(t * embd), embd);
                embedding_row(&model.token_embedding, tokens[t] as usize, row);
                rms_norm_raw(row.as_ptr(), embd, norm, eps, row.as_mut_ptr());
            });
        }
        st.block_count = 0;

        let (start, end) = (ink.loop_start as usize, ink.loop_end as usize);
        for l in 0..start {
            self.inkling_layer(st, l, l, n, false)?;
        }
        st.prelude[..n * embd].copy_from_slice(&st.cur[..n * embd]);
        let prelude_blocks = st.block_count;
        for pass in 0..ink.loop_count.max(1) as usize {
            if pass > 0 {
                // The bank: the previous pass's blocks after its first, and its output.
                st.bank_count = 0;
                for i in prelude_blocks + 1..st.block_count {
                    if st.bank.len() <= st.bank_count {
                        st.bank.push(filled(st.cur.len(), 0.0));
                    }
                    std::mem::swap(&mut st.bank[st.bank_count], &mut st.blocks[i]);
                    st.bank_count += 1;
                }
                if st.bank.len() <= st.bank_count {
                    st.bank.push(filled(st.cur.len(), 0.0));
                }
                let out = st.bank[st.bank_count].as_mut_ptr();
                self.plain_norm(st.cur.as_ptr(), out, n, embd);
                st.cur[..n * embd].copy_from_slice(&st.prelude[..n * embd]);
                st.block_count = prelude_blocks;
            }
            for l in start..end {
                let slot = ink.slot_of(layers, l, pass);
                if pass > 0 {
                    // The messages: the bank's later blocks last first, then its output.
                    let mut states: Vec<Shared<f32>> = (0..st.bank_count)
                        .rev()
                        .map(|i| Shared(st.bank[i].as_ptr().cast_mut()))
                        .collect();
                    states.push(Shared(st.bank[st.bank_count].as_ptr().cast_mut()));
                    let outs: Vec<Shared<f32>> = st.messages.iter_mut().map(|m| Shared::of(m)).collect();
                    self.mix(&states, model.layers[l].inkling.msg_query, &outs, n);
                }
                self.inkling_layer(st, slot, l, n, pass > 0)?;
            }
        }
        for l in end..layers {
            self.inkling_layer(st, l, l, n, false)?;
        }

        // The output: the depth attention, the norm, the logits soft-capped.
        let rows = if all_logits { n } else { 1 };
        let first = n - rows;
        {
            let cur_norm = st.cur_norm.as_mut_ptr();
            self.plain_norm(st.cur[first * embd..].as_ptr(), cur_norm, rows, embd);
            let mut states: Vec<Shared<f32>> = (0..st.block_count)
                .rev()
                .map(|i| Shared(st.blocks[i][first * embd..].as_ptr().cast_mut()))
                .collect();
            states.push(Shared(st.cur_norm.as_mut_ptr()));
            let outs = [Shared::of(&mut st.ffn_x)];
            self.mix(&states, model.output_res_query, &outs, rows);
            let (x, out) = (st.ffn_x.as_ptr(), st.normed[0].as_mut_ptr());
            self.weighted_norm(x, model.output_norm, out, rows);
        }
        let vocab = c.vocab_size as usize;
        self.logits.resize(rows * vocab, 0.0);
        let logits = self.logits.as_mut_ptr();
        self.multiply_one(&model.output_projection, st.normed[0].as_ptr(), rows, logits)?;
        if c.final_softcap != 0.0 {
            let cap = c.final_softcap;
            for v in &mut self.logits[..rows * vocab] {
                *v = (*v * (1.0 / cap)).tanh() * cap;
            }
        }
        Ok(())
    }

    /// Steps back to `position`: the caches keep the positions before it, the
    /// convolution histories the last SNAPSHOT_STEPS inputs, and the sliding
    /// slots' rings a batch beyond their window; further back, to the latest
    /// checkpoint before it whose window the rings still hold, or the session
    /// restarts (position 0).
    pub(crate) fn rollback_inkling(&mut self, position: usize) {
        if position == self.position {
            return;
        }
        if self.position - position > SNAPSHOT_STEPS || position == 0 {
            let window = self.model.config.sliding_window as usize;
            if let Some(st) = self.inkling.as_mut() {
                // (judged from the highest position written, not the current one: after an
                // earlier rollback the rings still hold rows written past it)
                let (ring, top) = (st.ring, st.top);
                let usable = self.checkpoints.iter().rev().find(|c| {
                    c.position <= position && c.position > 0 && ink_window_held(c.position, top, window, ring)
                });
                if let Some(c) = usable {
                    st.conv.clone_from(&c.state);
                    self.position = c.position;
                    return;
                }
                st.reset();
            }
            self.position = 0;
            return;
        }
        self.position = position;
    }

    /// The convolution histories for a checkpoint at `position` (`Engine::checkpoint`):
    /// within the histories' rollback margin.
    pub(crate) fn inkling_checkpoint(&self, position: usize) -> Option<Vec<Vec<f32>>> {
        let st = self.inkling.as_ref()?;
        (position > 0 && position <= self.position && self.position - position <= SNAPSHOT_STEPS)
            .then(|| st.conv.clone())
    }
}
