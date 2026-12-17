//! Gemma 4's mixture-of-experts FFN (the 26B-A4B), after llama.cpp's
//! gemma4.cpp: every layer's FFN is the dense MLP (a shared expert, its output
//! post-normed with `mlp_post_norm`) beside `expert_used` of `expert_count`
//! routed experts, which read rms_norm(x, moe_pre_norm). The router reads
//! rms_norm(x) / sqrt(embd) * router_scale; softmax over the experts, the top
//! `used` renormalised. An expert is gelu(gate) * up through its fused gate|up
//! rows, then its down rows (with their weight scale); the weighted sum is
//! post-normed with `moe_post_norm`. The two branches are added, and the sum
//! takes the layer's post-FFN norm and the residual as a dense layer does.

use std::sync::Arc;
use std::time::Instant;

use brisk_kernels::f32 as fk;

use crate::cxx::partial_sort;
use crate::model::rms_norm_raw;
use crate::session::{GroupedTarget, MAX_BATCH, Session, add_time};
use crate::{Result, Shared, cxx_max, filled};

fn nan_lowest(v: f32) -> f32 {
    if v.is_nan() { f32::NEG_INFINITY } else { v }
}

/// Higher probability first (NaN lowest), ties by index.
fn better(p: &[f32], a: u32, b: u32) -> bool {
    let (pa, pb) = (nan_lowest(p[a as usize]), nan_lowest(p[b as usize]));
    pa > pb || (pa == pb && a < b)
}

impl Session {
    pub(crate) fn init_gemma_moe(&mut self) {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let ff = c.expert_ff as usize;
        let assignments = MAX_BATCH * c.expert_used as usize;
        self.router = filled(MAX_BATCH * c.expert_count as usize, 0.0);
        self.moe_x = filled(assignments * embd, 0.0);
        self.moe_gate = filled(assignments * 2 * ff, 0.0); // gate|up
        self.moe_up = filled(assignments * ff, 0.0); // gelu(gate) * up
        self.moe_out = filled(assignments * embd, 0.0);
        self.moe_token = filled(assignments, 0);
        self.moe_weight = filled(assignments, 0.0);
        self.moe_sum = filled(MAX_BATCH * embd, 0.0);
    }

    /// The routed experts of layer l for the batch, from `hidden` (the
    /// attention's residual) into `moe_sum`: post-normed, to be added to the
    /// dense MLP's post-normed output.
    pub(crate) fn forward_gemma_moe(&mut self, l: usize, n: usize) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let layer = &model.layers[l];
        let embd = c.embedding_dim as usize;
        let experts = c.expert_count as usize;
        let used = c.expert_used as usize;
        let ff = c.expert_ff as usize;
        let eps = c.rms_epsilon;
        let hidden = Shared::of(&mut self.hidden);
        let sum = Shared::of(&mut self.moe_sum);

        // The router's input: rms_norm(x) / sqrt(embd) * router_scale, in `sum` for now.
        {
            let timed = Instant::now();
            let inv = 1.0f32 / (embd as f32).sqrt();
            let scale = layer.router_scale.as_slice();
            // SAFETY: task t writes its own row.
            self.pool.run(n, &|t| unsafe {
                let out = sum.at(t * embd);
                rms_norm_raw(hidden.at(t * embd), embd, &[], eps, out);
                for i in 0..embd {
                    *out.add(i) = *out.add(i) * inv * scale[i];
                }
            });
            add_time(&mut self.profile.norm_rope, timed);
        }
        let router = Shared::of(&mut self.router);
        self.multiply_one(&layer.router, sum.0, n, router.0)?;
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
                partial_sort(&mut index, used, |&a, &b| better(probs, a, b));
                let mut total = 0.0f32;
                for k in 0..used {
                    total += probs[index[k] as usize];
                }
                total = cxx_max(total, 1.0 / 16384.0); // llama.cpp's clamp
                for k in 0..used {
                    *choice.at(t * used + k) = index[k];
                    *weight.at(t * used + k) = probs[index[k] as usize] / total;
                }
            });
            add_time(&mut self.profile.activation, timed);
        }

        // The experts' input, rms_norm(x, moe_pre_norm), in `sum`; then gathered by expert.
        {
            let pre = layer.moe_pre_norm.as_slice();
            // SAFETY: task t writes its own row.
            self.pool.run(n, &|t| unsafe {
                rms_norm_raw(hidden.at(t * embd), embd, pre, eps, sum.at(t * embd));
            });
        }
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
            std::ptr::copy_nonoverlapping(sum.at(moe_token[pos] as usize * embd), moe_x.at(pos * embd), embd);
        });

        let gate_up = Shared::of(&mut self.moe_gate);
        let act = Shared::of(&mut self.moe_up);
        let moe_out = Shared::of(&mut self.moe_out);
        let mut targets: Vec<GroupedTarget> = Vec::with_capacity(experts);
        for e in 0..experts {
            let first = count[e] as usize;
            let rows = (count[e + 1] - count[e]) as usize;
            if rows > 0 {
                targets.push(GroupedTarget {
                    matrix: &layer.gate_up_exps[e],
                    x: moe_x.at(first * embd),
                    n: rows,
                    out: gate_up.at(first * 2 * ff),
                });
            }
        }
        self.multiply_grouped(&targets);
        {
            let timed = Instant::now();
            // SAFETY: task pos activates its own row: gelu(gate) * up, compact for the down rows.
            self.pool.run(n * used, &|pos| unsafe {
                let g = gate_up.at(pos * 2 * ff);
                let a = act.at(pos * ff);
                std::ptr::copy_nonoverlapping(g, a, ff);
                fk::gelu_mul_f32(a, g.add(ff), ff);
            });
            add_time(&mut self.profile.activation, timed);
        }
        targets.clear();
        for e in 0..experts {
            let first = count[e] as usize;
            let rows = (count[e + 1] - count[e]) as usize;
            if rows > 0 {
                targets.push(GroupedTarget {
                    matrix: &layer.down_exps[e],
                    x: act.at(first * ff),
                    n: rows,
                    out: moe_out.at(first * embd),
                });
            }
        }
        self.multiply_grouped(&targets);

        // The weighted sum, post-normed.
        let timed = Instant::now();
        let moe_weight = &self.moe_weight;
        let slot = &slot;
        let post = layer.moe_post_norm.as_slice();
        // SAFETY: task t writes its own row of `sum`.
        self.pool.run(n, &|t| unsafe {
            let out = sum.at(t * embd);
            std::ptr::write_bytes(out, 0, embd);
            for k in 0..used {
                let pos = slot[t * used + k] as usize;
                fk::axpy_f32(moe_weight[pos], moe_out.at(pos * embd), out, embd);
            }
            rms_norm_raw(out, embd, post, eps, out);
        });
        add_time(&mut self.profile.activation, timed);
        Ok(())
    }
}
