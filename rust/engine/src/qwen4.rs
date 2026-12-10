//! Qwen4 MoE (GGUF architecture "qwen4exp") on the CPU: the forward pass.
//!
//! The layers are Qwen3.5's (Gated DeltaNet with every fourth layer gated full
//! attention; `Session::forward_recurrent` and `forward_attention`), with four
//! additions, each following llama.cpp's graph (src/models/qwen4exp.cpp):
//!
//! - Hyper-connections in place of the norms. The residual is hc_count streams
//!   of embedding_dim. Before the token mixer and before the MoE, a mixer RMS-
//!   normalises each stream with its own weight (the converter folded the
//!   reference's 1 + w), takes a rank-hc_rank projection of all streams,
//!   lo = SiLU(down(x) / hc), gates each normalised stream by sigmoid(up(lo))
//!   and averages the streams: that is the block's input. The block's output o
//!   goes back into stream s as h_s += 2 sigmoid(inject_s(x) / hc) o. The
//!   output norm is one more mixer (no inject).
//! - A mixture of experts in every layer: softmax over the experts, the top
//!   expert_used renormalised to sum 1, each a SwiGLU of width expert_ff, plus a
//!   shared SwiGLU expert scaled by sigmoid(shared_gate . x).
//! - Qwen Sparse Attention: on the full-attention layers an indexer scores
//!   blocks of qsa_block positions with a pooled key each, and a query attends to
//!   its top qsa_budget / qsa_block complete blocks plus the incomplete one.
//!   With no more complete blocks than that in view, it attends to everything.
//! - An n-gram hash embedding added to the residual before one layer's mixer
//!   (`forward_ngram`).

use std::cmp::Ordering;
use std::sync::Arc;
use std::time::Instant;

use brisk_kernels::dispatch;
use brisk_kernels::f32 as fk;
use brisk_kernels::quant;
use brisk_kernels::{BlockQ4_0, BlockQ8_0, BlockQ8_K, WeightFormat};

use crate::cxx::partial_sort;
use crate::model::{HcMixer, apply_rope_raw, embedding_row, rms_norm_raw};
use crate::mrope;
use crate::session::{GroupedTarget, MAX_BATCH, SNAPSHOT_STEPS, Session, Target, add_time, chunk_rows, multiply_rows};
use crate::{Result, Shared, Token, cxx_max, fail, filled, fmadd, sin_cos};

/// A score for a top-k selection with NaN below every number, so comparisons
/// of it are a strict weak ordering.
fn nan_lowest(v: f32) -> f32 {
    if v.is_nan() { f32::NEG_INFINITY } else { v }
}

fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0 + (-x).exp())
}

/// cos, sin pairs for the first `dim` dimensions at `position`, built the way
/// `eval_batch` builds its table (repeated multiplication, as llama.cpp).
fn rope_at(position: usize, dim: usize, base: f32, out: &mut [f32]) {
    let theta_scale = base.powf(-2.0f32 / dim as f32);
    let mut theta = position as f32;
    for i in 0..dim / 2 {
        let (sin, cos) = sin_cos(theta);
        out[2 * i] = cos;
        out[2 * i + 1] = sin;
        theta *= theta_scale;
    }
}

/// The best-first order of the MoE's and the indexer's selections: higher
/// scores first (NaN lowest), ties by index.
fn better(scores: &[f32], a: u32, b: u32) -> bool {
    let (sa, sb) = (nan_lowest(scores[a as usize]), nan_lowest(scores[b as usize]));
    sa > sb || (sa == sb && a < b)
}

impl Session {
    pub(crate) fn init_qwen4(&mut self) {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let residual = c.residual_dim() as usize;
        let assignments = MAX_BATCH * c.expert_used as usize;
        self.hidden = filled(MAX_BATCH * residual, 0.0);
        self.hc_xn = filled(MAX_BATCH * residual, 0.0);
        self.hc_low = filled(MAX_BATCH * c.hc_rank as usize, 0.0);
        self.hc_gate = filled(MAX_BATCH * residual, 0.0);
        self.hc_inject = filled(MAX_BATCH * c.hc_count as usize, 0.0);
        self.router = filled(MAX_BATCH * c.expert_count as usize, 0.0);
        self.moe_x = filled(assignments * embd, 0.0);
        self.moe_gate = filled(assignments * c.expert_ff as usize, 0.0);
        self.moe_up = filled(assignments * c.expert_ff as usize, 0.0);
        self.moe_out = filled(assignments * embd, 0.0);
        self.moe_token = filled(assignments, 0);
        self.moe_weight = filled(assignments, 0.0);
        self.shared_scale = filled(MAX_BATCH, 0.0);
        self.history = filled(self.max_context, 0);
        if c.has_ngram() {
            self.ngram_emb = filled(MAX_BATCH * embd, 0.0);
            self.ngram_key = filled(MAX_BATCH * residual, 0.0);
            self.ngram_value = filled(MAX_BATCH * embd, 0.0);
            self.ngram_gated = filled(MAX_BATCH * residual, 0.0);
            self.ngram_ring = filled((c.ngram_conv as usize - 1) * c.ngram_size as usize * residual, 0.0);
        }
        self.index_raw = (0..c.layer_count).map(|_| Vec::new()).collect();
        self.index_pooled = (0..c.layer_count).map(|_| Vec::new()).collect();
        self.index_query = filled(MAX_BATCH * c.indexer_heads as usize * c.indexer_dim as usize, 0.0);
        if c.mtp {
            self.head_x = filled(MAX_BATCH * 2 * embd, 0.0);
            self.head_out = filled(MAX_BATCH * embd, 0.0);
        }
    }

    pub(crate) fn eval_head_qwen4(&mut self, tokens: &[Token], hidden: &[f32], logits: bool) -> Result<&[f32]> {
        let c = &self.model.config;
        if !c.mtp {
            return fail("eval_head needs a prediction head's model");
        }
        let residual = c.residual_dim() as usize;
        let vocab = c.vocab_size as usize;
        if tokens.is_empty() || hidden.len() != tokens.len() * residual {
            return fail("eval_head takes one residual row per token");
        }
        for &token in tokens {
            if token < 0 || token as u32 >= c.vocab_size {
                return fail("token id out of range");
            }
        }
        if tokens.len() > self.max_context - self.position {
            return fail("context length exceeded");
        }
        let mut begin = 0;
        while begin < tokens.len() {
            let count = MAX_BATCH.min(tokens.len() - begin);
            self.head_hidden = hidden[begin * residual..].as_ptr();
            self.head_logits = logits && begin + count == tokens.len();
            let result = self.eval_batch_qwen4(&tokens[begin..begin + count], false);
            if result.is_err() {
                self.head_hidden = std::ptr::null();
                self.head_logits = true;
                result?;
            }
            begin += MAX_BATCH;
        }
        self.head_hidden = std::ptr::null();
        self.head_logits = true;
        let rows = if self.head_vocab != 0 {
            vocab.min(self.head_vocab)
        } else {
            vocab
        };
        Ok(if logits { &self.logits[..rows] } else { &[] })
    }

    /// A prediction head's residual for the batch: per token and stream s,
    /// eh_proj [rms_norm(embedding) * enorm ; rms_norm(h_s) * hnorm_s], h being
    /// the row given with the token (llama.cpp's qwen4exp graph_mtp).
    fn head_input(&mut self, tokens: &[Token]) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let n = tokens.len();
        let embd = c.embedding_dim as usize;
        let streams = c.hc_count as usize;
        let residual = c.residual_dim() as usize;
        let eps = c.rms_epsilon;
        let mut e_norm = filled(n * embd, 0.0f32);
        let e_norm_rows = Shared::of(&mut e_norm);
        let enorm = model.mtp_enorm.as_slice();
        // SAFETY: task t writes its own row.
        self.pool.run(n, &|t| unsafe {
            let mut e = filled(embd, 0.0f32);
            embedding_row(&model.token_embedding, tokens[t] as usize, &mut e);
            rms_norm_raw(e.as_ptr(), embd, enorm, eps, e_norm_rows.at(t * embd));
        });
        let head_x = Shared::of(&mut self.head_x);
        let head_hidden = Shared(self.head_hidden.cast_mut());
        for s in 0..streams {
            let hnorm = model.mtp_hnorm.sub(s * embd, embd);
            let hnorm = hnorm.as_slice();
            // SAFETY: task t writes its own input row.
            self.pool.run(n, &|t| unsafe {
                let x = head_x.at(t * 2 * embd);
                std::ptr::copy_nonoverlapping(e_norm_rows.at(t * embd), x, embd);
                rms_norm_raw(head_hidden.at(t * residual + s * embd), embd, hnorm, eps, x.add(embd));
            });
            let head_out = self.head_out.as_mut_ptr();
            self.multiply_one(&model.mtp_eh_proj, head_x.0, n, head_out)?;
            for t in 0..n {
                self.hidden[t * residual + s * embd..t * residual + s * embd + embd]
                    .copy_from_slice(&self.head_out[t * embd..(t + 1) * embd]);
            }
        }
        Ok(())
    }

    /// One hyper-connection mixer over the batch: `hidden` (residual_dim per
    /// token) to the block input in `normed` (embedding_dim), and the per-stream
    /// inject values in `hc_inject` if the mixer has them.
    fn hc_mix(&mut self, m: &HcMixer, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let embd = c.embedding_dim as usize;
        let streams = c.hc_count as usize;
        let residual = c.residual_dim() as usize;
        let rank = c.hc_rank as usize;
        let eps = c.rms_epsilon;
        let inv = 1.0f32 / streams as f32;
        let hidden = Shared::of(&mut self.hidden);
        let hc_xn = Shared::of(&mut self.hc_xn);
        {
            let timed = Instant::now();
            let norm = m.norm.as_slice();
            // SAFETY: task t normalises its own token's streams.
            self.pool.run(n, &|t| unsafe {
                for s in 0..streams {
                    rms_norm_raw(
                        hidden.at(t * residual + s * embd),
                        embd,
                        &norm[s * embd..(s + 1) * embd],
                        eps,
                        hc_xn.at(t * residual + s * embd),
                    );
                }
            });
            add_time(&mut self.profile.norm_rope, timed);
        }
        let inject = m.inject.rows != 0;
        let hc_low = Shared::of(&mut self.hc_low);
        let hc_inject = Shared::of(&mut self.hc_inject);
        if inject {
            let targets = [
                Target {
                    matrix: &m.down,
                    out: hc_low.0,
                },
                Target {
                    matrix: &m.inject,
                    out: hc_inject.0,
                },
            ];
            self.multiply(&targets, hc_xn.0, n)?;
        } else {
            self.multiply_one(&m.down, hc_xn.0, n, hc_low.0)?;
        }
        {
            let timed = Instant::now();
            // SAFETY: task t updates its own rows.
            self.pool.run(n, &|t| unsafe {
                let low = hc_low.at(t * rank);
                for i in 0..rank {
                    let v = *low.add(i) * inv;
                    *low.add(i) = v / (1.0 + (-v).exp());
                }
                if inject {
                    for s in 0..streams {
                        *hc_inject.at(t * streams + s) *= inv;
                    }
                }
            });
            add_time(&mut self.profile.activation, timed);
        }
        let hc_gate = Shared::of(&mut self.hc_gate);
        self.multiply_one(&m.up, hc_low.0, n, hc_gate.0)?;
        let timed = Instant::now();
        let normed = Shared::of(&mut self.normed);
        // SAFETY: task t writes its own row of `normed`.
        self.pool.run(n, &|t| unsafe {
            let out = normed.at(t * embd);
            let xn = hc_xn.at(t * residual);
            let gate = hc_gate.at(t * residual);
            for i in 0..embd {
                *out.add(i) = *xn.add(i) * sigmoid(*gate.add(i));
            }
            for s in 1..streams {
                for i in 0..embd {
                    *out.add(i) = fmadd(*xn.add(s * embd + i), sigmoid(*gate.add(s * embd + i)), *out.add(i));
                }
            }
            for i in 0..embd {
                *out.add(i) *= inv;
            }
        });
        add_time(&mut self.profile.activation, timed);
        Ok(())
    }

    /// hidden += 2 sigmoid(hc_inject) projected, per stream.
    fn hc_combine(&mut self, n: usize) {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let streams = c.hc_count as usize;
        let residual = c.residual_dim() as usize;
        let timed = Instant::now();
        let projected = Shared::of(&mut self.projected);
        let hidden = Shared::of(&mut self.hidden);
        let hc_inject = Shared::of(&mut self.hc_inject);
        // SAFETY: task t updates its own token's streams.
        self.pool.run(n, &|t| unsafe {
            let o = projected.at(t * embd);
            for s in 0..streams {
                let w = 2.0f32 * sigmoid(*hc_inject.at(t * streams + s));
                let h = hidden.at(t * residual + s * embd);
                for i in 0..embd {
                    *h.add(i) = fmadd(*o.add(i), w, *h.add(i));
                }
            }
        });
        add_time(&mut self.profile.norm_rope, timed);
    }

    /// Matrices each applied to their own activation rows, in one pool
    /// dispatch (the experts).
    pub(crate) fn multiply_grouped(&mut self, targets: &[GroupedTarget]) {
        #[derive(Clone, Copy)]
        struct Input {
            activations: *const u8,
            kernels: Option<dispatch::KernelSet>,
            chunk: usize,
            first_task: usize,
        }
        // SAFETY: `activations` is only read by the tasks.
        unsafe impl Sync for Input {}
        let start = Instant::now();
        // The quantised (and, for batched kernels that want it, prepared)
        // activations of each target; targets sharing an input share them.
        let mut inputs = vec![
            Input {
                activations: std::ptr::null(),
                kernels: None,
                chunk: 0,
                first_task: 0,
            };
            targets.len()
        ];
        let mut buffers = 0;
        // (target, buffer)
        let mut quantise: Vec<(usize, usize)> = Vec::new();
        for i in 0..targets.len() {
            let m = targets[i].matrix;
            if m.format == WeightFormat::F32 {
                continue;
            }
            inputs[i].kernels = dispatch::kernels_for(m.format);
            let mut shared = false;
            for j in 0..i {
                if shared {
                    break;
                }
                let o = targets[j].matrix;
                if targets[j].x == targets[i].x
                    && targets[j].n == targets[i].n
                    && o.format == m.format
                    && o.cols == m.cols
                {
                    inputs[i].activations = inputs[j].activations;
                    shared = true;
                }
            }
            if shared {
                continue;
            }
            if buffers == self.grouped_activations.len() {
                self.grouped_activations.push(Default::default());
            }
            let buffer = &mut self.grouped_activations[buffers];
            let blocks = m.format.activation_blocks(m.cols);
            let block = if m.format.takes_q8_k() {
                size_of::<BlockQ8_K>()
            } else {
                size_of::<BlockQ8_0>()
            };
            buffer.resize(targets[i].n * blocks * block);
            inputs[i].activations = buffer.as_ptr();
            quantise.push((i, buffers));
            buffers += 1;
        }
        // All rows of all inputs in one dispatch.
        let mut row_start = vec![0usize; quantise.len() + 1];
        for q in 0..quantise.len() {
            row_start[q + 1] = row_start[q] + targets[quantise[q].0].n;
        }
        {
            let buffer_ptrs: Vec<Shared<u8>> = self
                .grouped_activations
                .iter_mut()
                .map(|b| Shared(b.as_mut_ptr()))
                .collect();
            let (row_start, quantise, buffer_ptrs) = (&row_start, &quantise, &buffer_ptrs);
            // SAFETY: task r quantises row r of one input into its own blocks.
            self.pool.run(*row_start.last().unwrap(), &|r| unsafe {
                let q = row_start.partition_point(|&s| s <= r) - 1;
                let t = &targets[quantise[q].0];
                let m = t.matrix;
                let row = r - row_start[q];
                let blocks = m.format.activation_blocks(m.cols);
                let buffer = buffer_ptrs[quantise[q].1].0;
                if m.format.takes_q8_k() {
                    quant::quantize_q8_k(
                        t.x.add(row * m.cols),
                        buffer.cast::<BlockQ8_K>().add(row * blocks),
                        m.cols,
                        m.format.activation_bits(),
                    );
                } else {
                    quant::quantize_q8_0(
                        t.x.add(row * m.cols),
                        buffer.cast::<BlockQ8_0>().add(row * blocks),
                        m.cols,
                    );
                }
            });
        }
        // Batched kernels that rearrange their activations first (not shared: rare here).
        for i in 0..targets.len() {
            let m = targets[i].matrix;
            let Some(kernels) = inputs[i].kernels else {
                continue;
            };
            if m.format == WeightFormat::F32 || kernels.prepare.is_none() {
                continue;
            }
            if targets[i].n == 1 && !kernels.prepared_matvec {
                continue;
            }
            if buffers == self.grouped_activations.len() {
                self.grouped_activations.push(Default::default());
            }
            let buffer = &mut self.grouped_activations[buffers];
            buffers += 1;
            let blocks = m.format.activation_blocks(m.cols);
            // SAFETY: the kernel set's own size and preparation of its quantised rows.
            unsafe {
                buffer.resize((kernels.prepared_bytes.unwrap_unchecked())(targets[i].n, blocks));
                (kernels.prepare.unwrap_unchecked())(
                    inputs[i].activations.cast(),
                    targets[i].n,
                    blocks,
                    buffer.as_mut_ptr().cast(),
                );
            }
            inputs[i].activations = buffer.as_ptr();
        }

        let threads = self.pool.size();
        let mut total = 0;
        for i in 0..targets.len() {
            let m = targets[i].matrix;
            inputs[i].chunk = chunk_rows(m, targets[i].n, threads);
            inputs[i].first_task = total;
            total += m.rows.div_ceil(inputs[i].chunk);
        }
        let inputs = &inputs;
        self.pool.run(total, &|task| {
            let mut i = targets.len() - 1;
            while inputs[i].first_task > task {
                i -= 1;
            }
            let t = &targets[i];
            let m = t.matrix;
            let begin = (task - inputs[i].first_task) * inputs[i].chunk;
            let end = m.rows.min(begin + inputs[i].chunk);
            // SAFETY: the task covers its own rows of target i's output.
            unsafe {
                multiply_rows(
                    m,
                    inputs[i].kernels.as_ref(),
                    inputs[i].activations,
                    t.x,
                    t.n,
                    t.out,
                    begin,
                    end,
                );
            }
        });
        add_time(&mut self.profile.matmul, start);
    }

    /// The MoE block for the batch: `normed` (the mixer's output) to `projected`.
    fn forward_moe(&mut self, l: usize, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let layer = &model.layers[l];
        let embd = c.embedding_dim as usize;
        let experts = c.expert_count as usize;
        let used = c.expert_used as usize;
        let ff = c.expert_ff as usize;

        // Routing: softmax over the experts, the top `used`, renormalised.
        let router = Shared::of(&mut self.router);
        let normed = Shared::of(&mut self.normed);
        self.multiply_one(&layer.router, normed.0, n, router.0)?;
        let mut choice = filled(n * used, 0u32);
        let mut weight = filled(n * used, 0.0f32);
        {
            let timed = Instant::now();
            let choice = Shared::of(&mut choice);
            let weight = Shared::of(&mut weight);
            // SAFETY: task t routes its own token.
            self.pool.run(n, &|t| unsafe {
                let probs = router.at(t * experts);
                fk::softmax_f32(probs, experts);
                let probs = std::slice::from_raw_parts(probs, experts);
                let mut index: Vec<u32> = (0..experts as u32).collect();
                // NaN (non-finite weights or activations) ranks lowest: the comparison must stay a
                // strict weak ordering.
                partial_sort(&mut index, used, |&a, &b| better(probs, a, b));
                let mut sum = 0.0f32;
                for k in 0..used {
                    sum += probs[index[k] as usize];
                }
                sum = cxx_max(sum, 1.0 / 16384.0); // llama.cpp's clamp (the smallest normal half, 6.103515625e-5)
                for k in 0..used {
                    *choice.at(t * used + k) = index[k];
                    *weight.at(t * used + k) = probs[index[k] as usize] / sum;
                }
            });
            add_time(&mut self.profile.activation, timed);
        }

        // Assignments grouped by expert, their input rows gathered.
        let mut count = vec![0u32; experts + 1];
        for &e in &choice {
            count[e as usize + 1] += 1;
        }
        for e in 1..count.len() {
            count[e] += count[e - 1]; // count[e]: the first assignment of expert e
        }
        let mut slot = vec![0u32; n * used];
        let mut fill: Vec<u32> = count[..experts].to_vec();
        for a in 0..n * used {
            let pos = fill[choice[a] as usize];
            fill[choice[a] as usize] += 1;
            slot[a] = pos;
            self.moe_token[pos as usize] = (a / used) as u32;
            self.moe_weight[pos as usize] = weight[a];
        }
        let moe_x = Shared::of(&mut self.moe_x);
        let moe_token = &self.moe_token;
        // SAFETY: task pos fills its own row.
        self.pool.run(n * used, &|pos| unsafe {
            std::ptr::copy_nonoverlapping(normed.at(moe_token[pos] as usize * embd), moe_x.at(pos * embd), embd);
        });

        let moe_gate = Shared::of(&mut self.moe_gate);
        let moe_up = Shared::of(&mut self.moe_up);
        let moe_out = Shared::of(&mut self.moe_out);
        let mut targets: Vec<GroupedTarget> = Vec::with_capacity(2 * n * used);
        for e in 0..experts {
            let first = count[e] as usize;
            let rows = (count[e + 1] - count[e]) as usize;
            if rows == 0 {
                continue;
            }
            targets.push(GroupedTarget {
                matrix: &layer.gate_exps[e],
                x: moe_x.at(first * embd),
                n: rows,
                out: moe_gate.at(first * ff),
            });
            targets.push(GroupedTarget {
                matrix: &layer.up_exps[e],
                x: moe_x.at(first * embd),
                n: rows,
                out: moe_up.at(first * ff),
            });
        }
        self.multiply_grouped(&targets);
        {
            let timed = Instant::now();
            // SAFETY: task pos activates its own row.
            self.pool.run(n * used, &|pos| unsafe {
                fk::silu_mul_f32(moe_gate.at(pos * ff), moe_up.at(pos * ff), ff)
            });
            add_time(&mut self.profile.activation, timed);
        }
        targets.clear();
        for e in 0..experts {
            let first = count[e] as usize;
            let rows = (count[e + 1] - count[e]) as usize;
            if rows == 0 {
                continue;
            }
            targets.push(GroupedTarget {
                matrix: &layer.down_exps[e],
                x: moe_gate.at(first * ff),
                n: rows,
                out: moe_out.at(first * embd),
            });
        }
        self.multiply_grouped(&targets);

        // The shared expert, scaled by its gate.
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
        let shared_scale = Shared::of(&mut self.shared_scale);
        {
            let timed = Instant::now();
            let shared_ff = c.shared_ff as usize;
            let shared_gate = layer.shared_gate.as_ptr();
            let shared_gate = Shared(shared_gate.cast_mut());
            // SAFETY: task t writes its own rows.
            self.pool.run(n, &|t| unsafe {
                fk::silu_mul_f32(gate.at(t * shared_ff), up.at(t * shared_ff), shared_ff);
                *shared_scale.at(t) = sigmoid(fk::dot_f32(shared_gate.ptr(), normed.at(t * embd), embd));
            });
            add_time(&mut self.profile.activation, timed);
        }
        let projected = Shared::of(&mut self.projected);
        self.multiply_one(&layer.down, gate.0, n, projected.0)?;

        let timed = Instant::now();
        let moe_weight = &self.moe_weight;
        let slot = &slot;
        // SAFETY: task t writes its own row of `projected`.
        self.pool.run(n, &|t| unsafe {
            let out = projected.at(t * embd);
            let scale = *shared_scale.at(t);
            let mut routed = filled(embd, 0.0f32);
            for k in 0..used {
                let pos = slot[t * used + k] as usize;
                fk::axpy_f32(moe_weight[pos], moe_out.at(pos * embd), routed.as_mut_ptr(), embd);
            }
            for i in 0..embd {
                *out.add(i) = fmadd(*out.add(i), scale, routed[i]);
            }
        });
        add_time(&mut self.profile.activation, timed);
        Ok(())
    }

    /// The n-gram hash embedding, added to the residual before layer l's
    /// mixer. Per token, each n-gram of the token and the ones before it (n =
    /// 2 .. ngram_size, cut at an EOS or the sequence start, which read as
    /// EOS) hashes to one row per head of its order; the rows, concatenated,
    /// are e. Then key = W_k e (residual_dim), value = W_v e (embedding_dim);
    /// per stream s g_s = sigmoid(signed_sqrt(norm(key_s) . norm(h_s) /
    /// sqrt(embd))) and the stream receives value g_s plus a SiLU of a causal
    /// conv (ngram_conv taps, spaced ngram_size tokens apart) over the
    /// normalised gated values.
    fn forward_ngram(&mut self, l: usize, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let layer = &model.layers[l];
        let embd = c.embedding_dim as usize;
        let streams = c.hc_count as usize;
        let residual = c.residual_dim() as usize;
        let dim = c.ngram_dim as usize;
        let size = c.ngram_size as usize;
        let heads = c.ngram_heads as usize;
        let per_gram = heads / (size - 1);
        let eos = c.ngram_eos as i64 as u64;
        let eps = c.rms_epsilon;
        let position = self.position;
        {
            let timed = Instant::now();
            let history = &self.history;
            let emb = Shared::of(&mut self.ngram_emb);
            let (multipliers, vocab, offsets) = (&c.ngram_multipliers, &c.ngram_vocab, &c.ngram_offsets);
            let model = &*model;
            // A task per (token, row): the rows are scattered over a table larger than the page
            // cache, so most reads wait on the disk, and generation's one token has 16 of them.
            // SAFETY: task (t, h) writes its own head's slice of token t's row.
            self.pool.run(n * heads, &|task| unsafe {
                let t = task / heads;
                let h = task % heads;
                let g = h / per_gram + 2; // the n-gram's order
                let pos = position + t;
                let mut context = [0u64; 8];
                context[0] = history[pos] as i64 as u64;
                let mut cut = false;
                for s in 1..g {
                    let missing = cut || pos < s || history[pos - s] < 0;
                    cut = missing || history[pos - s] as i64 as u64 == eos;
                    context[s] = if cut { eos } else { history[pos - s] as i64 as u64 };
                }
                let mut mixed = context[0].wrapping_mul(multipliers[0]);
                for j in 1..g {
                    mixed ^= context[j].wrapping_mul(multipliers[j]);
                }
                let row = (mixed % vocab[h]).wrapping_add(offsets[h]) as usize;
                quant::dequantize_iq4_nl(
                    model.ngram_row(row).cast::<BlockQ4_0>(),
                    emb.at(t * embd + h * dim),
                    dim,
                );
            });
            add_time(&mut self.profile.norm_rope, timed);
        }
        let ngram_key = Shared::of(&mut self.ngram_key);
        let ngram_value = Shared::of(&mut self.ngram_value);
        {
            let targets = [
                Target {
                    matrix: &layer.ngram_key,
                    out: ngram_key.0,
                },
                Target {
                    matrix: &layer.ngram_value,
                    out: ngram_value.0,
                },
            ];
            let emb = self.ngram_emb.as_ptr();
            self.multiply(&targets, emb, n)?;
        }
        // The gated values (ngram_gated) and their normalised copy (hc_xn, free until the mixer).
        let gated_rows = Shared::of(&mut self.ngram_gated);
        let hc_xn = Shared::of(&mut self.hc_xn);
        let hidden = Shared::of(&mut self.hidden);
        {
            let timed = Instant::now();
            let inv_sqrt = 1.0f32 / (embd as f32).sqrt();
            let (norm_key, norm_query, norm_conv) = (
                layer.ngram_norm_key.as_slice(),
                layer.ngram_norm_query.as_slice(),
                layer.ngram_norm_conv.as_slice(),
            );
            // SAFETY: task t writes its own token's rows.
            self.pool.run(n, &|t| unsafe {
                let mut key = filled(embd, 0.0f32);
                let mut query = filled(embd, 0.0f32);
                for s in 0..streams {
                    let w = s * embd..(s + 1) * embd;
                    rms_norm_raw(
                        ngram_key.at(t * residual + s * embd),
                        embd,
                        &norm_key[w.clone()],
                        eps,
                        key.as_mut_ptr(),
                    );
                    rms_norm_raw(
                        hidden.at(t * residual + s * embd),
                        embd,
                        &norm_query[w.clone()],
                        eps,
                        query.as_mut_ptr(),
                    );
                    // Vectorised by clang with in-order additions: the products over
                    // the first embd & !3 values rounded, only the tail fused (as in
                    // `forward_recurrent`).
                    let mut dot = 0.0f32;
                    let vectorised = embd & !3;
                    for i in 0..vectorised {
                        dot += key[i] * query[i];
                    }
                    for i in vectorised..embd {
                        dot = fmadd(key[i], query[i], dot);
                    }
                    dot *= inv_sqrt;
                    let magnitude = cxx_max(dot.abs(), 1e-6f32).sqrt();
                    let sign = if dot > 0.0 {
                        1.0f32
                    } else if dot < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let gate = sigmoid(sign * magnitude);
                    let gated = gated_rows.at(t * residual + s * embd);
                    let value = ngram_value.at(t * embd);
                    for i in 0..embd {
                        *gated.add(i) = *value.add(i) * gate;
                    }
                    rms_norm_raw(gated, embd, &norm_conv[w], eps, hc_xn.at(t * residual + s * embd));
                }
            });
            add_time(&mut self.profile.activation, timed);
        }
        // The conv's input at offset o from position: the batch's row, or for o < 0
        // the ring's (the last `history` inputs before the batch, oldest first;
        // zeros before the sequence start).
        let taps = c.ngram_conv as usize;
        let spacing = size;
        let history = (taps - 1) * spacing;
        let ring = Shared::of(&mut self.ngram_ring);
        let input_row = move |o: isize| -> *const f32 {
            if o >= 0 {
                return hc_xn.at(o as usize * residual);
            }
            ring.at((o + history as isize) as usize * residual)
        };
        {
            let timed = Instant::now();
            let ngram_conv = Shared(layer.ngram_conv.as_ptr().cast_mut());
            // SAFETY: task t updates its own token's residual.
            self.pool.run(n, &|t| unsafe {
                let h = hidden.at(t * residual);
                let gated = gated_rows.at(t * residual);
                let (taps, residual, spacing) = (taps, residual, spacing);
                let mut conv = filled(residual, 0.0f32);
                for k in 0..taps {
                    let input = std::slice::from_raw_parts(
                        input_row(t as isize - ((taps - 1 - k) * spacing) as isize),
                        residual,
                    );
                    for ch in 0..residual {
                        conv[ch] = fmadd(*ngram_conv.at(ch * taps + k), input[ch], conv[ch]);
                    }
                }
                for ch in 0..residual {
                    *h.add(ch) += *gated.add(ch) + conv[ch] / (1.0 + (-conv[ch]).exp());
                }
            });
            add_time(&mut self.profile.activation, timed);
        }
        // The ring as it is before each of the batch's last tokens (the snapshots a
        // rollback steps back to, as forward_recurrent takes them), then after the
        // batch: the `history` inputs before offset `end`.
        let ring_ending = |end: isize| -> Vec<f32> {
            let mut rows = filled(history * residual, 0.0f32);
            for i in 0..history {
                let src = input_row(end - history as isize + i as isize);
                // SAFETY: a row of `residual` floats into the new ring.
                unsafe { std::ptr::copy_nonoverlapping(src, rows.as_mut_ptr().add(i * residual), residual) };
            }
            rows
        };
        let first_snapshot = n - n.min(SNAPSHOT_STEPS);
        self.snapshot.ngram_ring.resize_with(SNAPSHOT_STEPS, Vec::new);
        for t in first_snapshot..n {
            self.snapshot.ngram_ring[t - first_snapshot] = ring_ending(t as isize);
        }
        self.ngram_ring = ring_ending(n as isize);
        Ok(())
    }

    /// The QSA indexer for the batch on attention layer l (reading `normed`):
    /// the raw indexer keys go into the layer's cache; each block the batch
    /// completes gets its pooled key (mean of its raw keys, normalised, rotated
    /// to its first position); and where a token sees more complete blocks than
    /// the budget, its best blocks by sum over heads of ReLU(q_h . k_block) are
    /// marked in `qsa_keep`.
    pub(crate) fn qsa_select(&mut self, l: usize, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let layer = &model.layers[l];
        let dim = c.indexer_dim as usize;
        let heads = c.indexer_heads as usize;
        let block = c.qsa_block as usize;
        let budget = (c.qsa_budget / c.qsa_block) as usize;
        let rope_dim = c.rope_dim_of() as usize;
        let eps = c.rms_epsilon;
        let position = self.position;
        if self.index_raw[l].is_empty() {
            self.index_raw[l] = filled(self.max_context * dim, 0.0);
            self.index_pooled[l] = filled((self.max_context / block + 1) * dim, 0.0);
        }
        let raw = Shared::of(&mut self.index_raw[l]);
        let pooled = Shared::of(&mut self.index_pooled[l]);
        let index_query = Shared::of(&mut self.index_query);
        {
            let targets = [
                Target {
                    matrix: &layer.index_k,
                    out: raw.at(position * dim),
                },
                Target {
                    matrix: &layer.index_q,
                    out: index_query.0,
                },
            ];
            let normed = self.normed.as_ptr();
            self.multiply(&targets, normed, n)?;
        }
        let timed = Instant::now();
        let first_block = position / block; // blocks before it were completed (and pooled) by earlier batches
        let end_block = (position + n) / block; // complete after this batch
        let k_norm = layer.index_k_norm.as_slice();
        let rope_base = c.rope_base;
        let mrope = &self.mrope;
        let sections = c.rope_sections;
        // SAFETY: task i pools its own block.
        self.pool.run(end_block.saturating_sub(first_block), &|i| unsafe {
            let b = first_block + i;
            let k = pooled.at(b * dim);
            for j in 0..dim {
                *k.add(j) = 0.0;
            }
            for m in 0..block {
                let r = raw.at((b * block + m) * dim);
                for j in 0..dim {
                    *k.add(j) += *r.add(j);
                }
            }
            for j in 0..dim {
                *k.add(j) *= 1.0f32 / block as f32;
            }
            rms_norm_raw(k, dim, k_norm, eps, k);
            let mut rope = [0.0f32; 512];
            if mrope.active_before(b * block + 1) {
                // rotated to its first member's position (llama.cpp's pools: t, y, x, t)
                let p = mrope.at(b * block);
                let pos = mrope::Pos { e: p.t, ..p };
                mrope::angles(pos, sections, rope_dim, rope_base, 1.0, 1.0, &mut rope[..rope_dim]);
            } else {
                rope_at(b * block, rope_dim, rope_base, &mut rope);
            }
            apply_rope_raw(k, &rope[..rope_dim], true);
        });
        self.qsa_sparse = end_block > budget;
        if !self.qsa_sparse {
            add_time(&mut self.profile.attention, timed);
            return Ok(());
        }
        // Queries: per head normalised and rotated to the token's position.
        self.qsa_keep.clear();
        self.qsa_keep.resize(n * end_block, 0);
        let keep_rows = Shared::of(&mut self.qsa_keep);
        let scale = 1.0f32 / (dim as f32).sqrt();
        let rope_table = Shared::of(&mut self.rope);
        let q_norm = layer.index_q_norm.as_slice();
        // SAFETY: task t writes its own keep row and query rows.
        self.pool.run(n, &|t| unsafe {
            let visible_blocks = (position + t + 1) / block;
            let keep = keep_rows.at(t * end_block);
            if visible_blocks <= budget {
                for b in 0..visible_blocks {
                    *keep.add(b) = 1;
                }
                return;
            }
            let q = index_query.at(t * heads * dim);
            let rope = std::slice::from_raw_parts(rope_table.at(t * rope_dim), rope_dim);
            for h in 0..heads {
                rms_norm_raw(q.add(h * dim), dim, q_norm, eps, q.add(h * dim));
                apply_rope_raw(q.add(h * dim), rope, true);
            }
            let mut score = filled(visible_blocks, 0.0f32);
            for b in 0..visible_blocks {
                let mut s = 0.0f32;
                for h in 0..heads {
                    s += cxx_max(fk::dot_f32(q.add(h * dim), pooled.at(b * dim), dim), 0.0);
                }
                score[b] = s * scale;
            }
            let mut order: Vec<u32> = (0..visible_blocks as u32).collect();
            order.select_nth_unstable_by(budget, |&a, &b| {
                if better(&score, a, b) {
                    Ordering::Less
                } else if better(&score, b, a) {
                    Ordering::Greater
                } else {
                    Ordering::Equal
                }
            });
            for i in 0..budget {
                *keep.add(order[i] as usize) = 1;
            }
        });
        add_time(&mut self.profile.attention, timed);
        Ok(())
    }

    pub(crate) fn eval_batch_qwen4(&mut self, tokens: &[Token], all_logits: bool) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let n = tokens.len();
        let embd = c.embedding_dim as usize;
        let residual = c.residual_dim() as usize;
        let streams = c.hc_count as usize;
        let position = self.position;
        self.history[position..position + n].copy_from_slice(tokens);

        // RoPE angles for the batch (the rotated part of a head), as eval_batch builds them.
        let rope_dim = c.rope_dim_of() as usize;
        if self.input_rows.is_null() {
            self.mrope.place_text(position, n);
        }
        if self.mrope.active_before(position + n) {
            for t in 0..n {
                let pos = self.mrope.at(position + t);
                mrope::angles(
                    pos,
                    c.rope_sections,
                    rope_dim,
                    c.rope_base,
                    1.0,
                    1.0,
                    &mut self.rope[t * rope_dim..],
                );
            }
        } else {
            for t in 0..n {
                rope_at(position + t, rope_dim, c.rope_base, &mut self.rope[t * rope_dim..]);
            }
        }
        self.scores.resize(n * c.head_count as usize * (position + n), 0.0);

        if c.mtp {
            if self.head_hidden.is_null() {
                return fail("a prediction head evaluates through eval_head");
            }
            self.head_input(tokens)?;
        } else {
            // The residual starts as copies of the embedding (or an image's row) in every stream.
            let hidden = Shared::of(&mut self.hidden);
            let rows = Shared(self.input_rows.cast_mut());
            // SAFETY: task t writes its own token's residual; an image batch's rows are n of embd.
            self.pool.run(n, &|t| unsafe {
                let h = std::slice::from_raw_parts_mut(hidden.at(t * residual), residual);
                if rows.ptr().is_null() {
                    embedding_row(&model.token_embedding, tokens[t] as usize, &mut h[..embd]);
                } else {
                    h[..embd].copy_from_slice(std::slice::from_raw_parts(rows.at(t * embd), embd));
                }
                for s in 1..streams {
                    h.copy_within(0..embd, s * embd);
                }
            });
        }

        for l in 0..c.layer_count as usize {
            let layer = &model.layers[l];
            if c.has_ngram() && l == c.ngram_layer as usize {
                self.forward_ngram(l, n)?;
            }
            self.hc_mix(&layer.hc_attn, n)?;
            if c.layer_is_recurrent(l) {
                self.forward_recurrent(l, n)?;
            } else {
                self.forward_attention(l, n)?;
            }
            self.hc_combine(n);
            self.hc_mix(&layer.hc_ffn, n)?;
            self.forward_moe(l, n)?;
            self.hc_combine(n);
            if self.cpu_debug {
                // the last token's residual (stream 0) after each layer
                let h = &self.hidden[(n - 1) * residual..n * residual];
                let mut sum = 0.0f64;
                for &v in h {
                    sum += v.abs() as f64;
                }
                eprintln!(
                    "layer {l} pos {}: mean|h| {:.6}  h[0..3] {:.5} {:.5} {:.5} {:.5}",
                    position + n - 1,
                    sum / residual as f64,
                    h[0],
                    h[1],
                    h[2],
                    h[3]
                );
            }
        }

        if let Some(sink) = self.hidden_sink.as_mut() {
            sink(tokens, position, &self.hidden[..n * residual], position)?;
        }
        if c.mtp && !self.head_logits {
            self.position += n;
            return Ok(());
        }
        // The final mixer is the output norm.
        self.hc_mix(&model.output_hc, n)?;
        let mut output = model.output_projection;
        if c.mtp && self.head_vocab != 0 {
            output.rows = output.rows.min(self.head_vocab); // the first rows (set_head_vocab)
        }
        if all_logits {
            self.logits.resize(n * output.rows, 0.0);
            let (normed, logits) = (self.normed.as_ptr(), self.logits.as_mut_ptr());
            self.multiply_one(&output, normed, n, logits)?;
        } else {
            let (normed, logits) = (self.normed[(n - 1) * embd..].as_ptr(), self.logits.as_mut_ptr());
            self.multiply_one(&output, normed, 1, logits)?;
        }
        self.position += n;
        Ok(())
    }
}
