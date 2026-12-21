//! DFlash-2 on the GPU (`brisk_engine::dflash` describes the method): a target
//! session's feature taps, and a drafter session's two passes. The drafter is a
//! session of its own over the drafter's file and the target's (it reads the
//! target's token embedding and output projection in place).
//!
//! Injection: the target's features (each tapped layer's residual, concatenated)
//! through `fc` and the encoder norm give each position a row from which every
//! layer projects its key and value (QK-norm, NeoX RoPE) into its cache.
//!
//! A block (at most SMALL_BATCH tokens: the anchor and masks, on the gemv path):
//! per layer, the normed input's coefficients drive a dynamic convolution over
//! the block before and after attention (which sees the injected context and the
//! whole block), and the same around the SwiGLU feed-forward; then the final
//! norm, the target's output projection (raw logits) and the selector's gate.

use std::sync::Arc;

use brisk_engine::Result;
use brisk_engine::config::Architecture;
use objc2::rc::Retained;

use super::*;

/// The drafter's extra weights and buffers.
pub(super) struct DflashGpu {
    fc: Buf,
    enc_norm: Buf,
    selector: Buf,
    /// Per layer: each side's base taps and coefficient projection.
    attn_base: Vec<Buf>,
    attn_proj: Vec<Buf>,
    ffn_base: Vec<Buf>,
    ffn_proj: Vec<Buf>,
    /// The injected features (MAX_BATCH rows) and their half copy for the tiles.
    features: MaybeBuffer,
    features_h: MaybeBuffer,
    /// A block's norm output, the convolution coefficients, a sublayer's output.
    normed: MaybeBuffer,
    normed_h: MaybeBuffer,
    coef: MaybeBuffer,
    out: MaybeBuffer,
    out_h: MaybeBuffer,
    /// The block's selector gates.
    gates: MaybeBuffer,
}

impl DflashGpu {
    /// The formats of its own matrices (for the small batches' grouped tiles).
    /// The kernels' format ids of its matrices (`Buf::fid`).
    pub(super) fn format_ids(&self) -> Vec<u32> {
        let mut f = vec![self.fc.fid(), self.selector.fid()];
        f.extend(self.attn_proj.iter().chain(&self.ffn_proj).map(|b| b.fid()));
        f
    }
}

impl Session {
    /// The drafter's weights beyond a plain layer's, and its buffers (called by
    /// `new` after the general mapping and scratch).
    pub(super) fn init_dflash(&mut self) -> Result<()> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let d = &c.dflash;
        let embd = c.embedding_dim as usize;
        let width = d.target_layers.len() * embd;
        if c.head_dim % 32 != 0 || embd % 256 != 0 {
            return Err(fail("dflash: unsupported head or embedding size on the GPU"));
        }
        let mut g = DflashGpu {
            fc: self.matrix(&model.dflash_fc, "fc.weight")?,
            enc_norm: self.floats(&model.dflash_enc_norm)?,
            selector: self.readable(&model.selector_hidden, "selector_hidden.weight")?,
            attn_base: Vec::new(),
            attn_proj: Vec::new(),
            ffn_base: Vec::new(),
            ffn_proj: Vec::new(),
            features: self.make(MAX_BATCH * width * 4)?,
            features_h: self.make(MAX_BATCH * width * 2)?,
            normed: self.make(SMALL_BATCH * embd * 4)?,
            normed_h: self.make(SMALL_BATCH * embd * 2)?,
            coef: self.make(SMALL_BATCH * 2 * d.conv_kernel as usize * (embd / d.conv_group as usize) * 4)?,
            out: self.make(SMALL_BATCH * embd * 4)?,
            out_h: self.make(SMALL_BATCH * embd * 2)?,
            gates: self.make(SMALL_BATCH * d.rank as usize * 4)?,
        };
        for (i, l) in model.layers.iter().enumerate() {
            g.attn_base.push(self.floats(&l.conv_attn_base)?);
            g.attn_proj
                .push(self.readable(&l.conv_attn_proj, &format!("blk.{i}.attn_conv_proj"))?);
            g.ffn_base.push(self.floats(&l.conv_ffn_base)?);
            g.ffn_proj
                .push(self.readable(&l.conv_ffn_proj, &format!("blk.{i}.ffn_conv_proj"))?);
        }
        self.dflash = Some(Box::new(g));
        // A block sees all of itself (span_end in the attention kernels).
        self.bidirectional = true;
        Ok(())
    }

    /// Encodes `f` into one command buffer and waits for it.
    fn dflash_run(&mut self, f: impl FnOnce(&Session, &mut Pass)) -> Result<()> {
        autoreleasepool(|_| {
            let mut p = Pass::new(&self.queue, self.placeholder.as_deref(), None);
            f(self, &mut p);
            p.enc.endEncoding();
            p.cb.commit();
            p.cb.waitUntilCompleted();
            if let Some(error) = p.cb.error() {
                return Err(fail(format!("command buffer failed: {}", describe(&error))));
            }
            Ok(())
        })
    }

    /// Keys and values of `n` positions from `self.position` on, from normed
    /// rows (`input`), into layer `l`'s cache: its projections, then the
    /// QK-norm/RoPE kernel with no query heads.
    fn dflash_store_kv(&self, p: &Pass, l: usize, n: usize, input: Act) {
        let c = &self.model.config;
        let s = &self.s;
        let g = &self.layers[l];
        let embd = c.embedding_dim as usize;
        let kvdim = c.kv_head_count as usize * c.head_dim as usize;
        self.matmul(
            p,
            &[
                Target {
                    w: &g.k,
                    rows: kvdim,
                    out: act_f(&s.k_stage),
                },
                Target {
                    w: &g.v,
                    rows: kvdim,
                    out: act_f(&s.v_stage),
                },
            ],
            embd,
            input,
            n,
        );
        p.pipeline(&self.k.rope);
        p.set_b(s.q.as_deref(), 0);
        p.set_b(s.k_stage.as_deref(), 1);
        p.set_b(s.v_stage.as_deref(), 2);
        p.set(&g.k_norm, 3);
        p.set(&g.k_norm, 4);
        p.set_at(s.k_cache.as_deref(), g.cache_offset, 5);
        p.set_at(s.v_cache.as_deref(), g.cache_offset, 6);
        let rp = RopeParams {
            n: n as u32,
            position0: self.position as u32,
            head_count: 0, // keys and values only
            kv_head_count: c.kv_head_count,
            head_dim: c.head_dim,
            max_context: self.max_context as u32,
            eps: c.rms_epsilon,
            rope_base: c.rope_base,
            rope_scale: 1.0,
            has_qk_norm: 1,
            neox: c.rope_neox as u32,
            has_bias: 0,
            has_factors: 0,
            has_kv: 1,
            value_norm: 0,
            rope_dim: c.head_dim,
            attn_factor: 1.0,
            mrope_first: u32::MAX,
            sections: [0; 4],
        };
        p.bytes(&rp, 7);
        for i in 8..12 {
            p.set(&g.k_norm, i);
        }
        p.set_b(s.v_stage.as_deref(), 12);
        p.set_b(s.v_stage.as_deref(), 13);
        p.groups((n * c.kv_head_count as usize).div_ceil(4), 128);
    }

    /// The dynamic convolution of `n` rows of `x` with layer-side coefficients
    /// `coef` and `base` taps into `out` (and its half copy), added to it with
    /// `residual`.
    #[allow(clippy::too_many_arguments)]
    fn dflash_conv(
        &self,
        p: &Pass,
        x: &Buffer,
        coef: &Buffer,
        base: &Buf,
        out: &Buffer,
        out_h: &Buffer,
        n: usize,
        side: u32,
        residual: bool,
    ) {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        p.pipeline(&self.k.dflash_conv);
        p.set_b(Some(x), 0);
        p.set_b(Some(coef), 1);
        p.set(base, 2);
        p.set_b(Some(out), 3);
        p.set_b(Some(out_h), 4);
        let cp = DflashConvParams {
            n: n as u32,
            dim: embd as u32,
            group: c.dflash.conv_group,
            taps: c.dflash.conv_kernel,
            side,
            residual: residual as u32,
        };
        p.bytes(&cp, 5);
        p.threads(n * embd);
    }

    /// One block on the gemv path (n <= SMALL_BATCH); `self.position` is its first.
    fn encode_dflash_block(&self, p: &mut Pass, n: usize) {
        let c = &self.model.config;
        let s = &self.s;
        let d = self.dflash.as_deref().expect("a DFlash drafter");
        let embd = c.embedding_dim as usize;
        let ff = c.feed_forward_dim as usize;
        let qdim = c.head_count as usize * c.head_dim as usize;
        let coefs = 2 * c.dflash.conv_kernel as usize * (embd / c.dflash.conv_group as usize);
        let x = s.x.as_deref().unwrap();
        let dn = d.normed.as_deref().unwrap();
        let coef = d.coef.as_deref().unwrap();
        let out = d.out.as_deref().unwrap();
        let out_h = d.out_h.as_deref().unwrap();
        let normed = s.normed.as_deref().unwrap();
        let normed_h = s.normed_h.as_deref().unwrap_or(out_h);
        let dn_a = Act {
            f: Some(dn),
            h: d.normed_h.as_deref(),
        };
        // a norm's output as floats (the convolution's input), and for the tiles as halves
        let norm = |p: &mut Pass, w: &Buf| {
            self.encode_norm(p, x, w, dn_a, n, embd, 0, 0, true);
            if self.tiled(n) {
                let count = (n * embd) as u32;
                p.pipeline(&self.k.to_half);
                p.set_b(Some(dn), 0);
                p.set_b(d.normed_h.as_deref(), 1);
                p.bytes(&count, 2);
                p.threads(n * embd);
            }
        };
        let out_a = Act { f: Some(out), h: None };

        // The block's tokens' embeddings (the target's table, not normed or scaled).
        p.pipeline(self.embed_for(self.token_embd.format));
        p.set(&self.token_embd, 0);
        p.set_b(s.tokens.as_deref(), 1);
        p.set_b(s.x.as_deref(), 2);
        let embd32 = embd as u32;
        p.bytes(&embd32, 3);
        p.bytes(&1.0f32, 4);
        p.threads_2d(embd / 32, n, 32);

        for l in 0..self.layers.len() {
            let g = &self.layers[l];
            // attention: conv(side 0) of the normed input, attention, the output
            // projection, conv(side 1) added to the residual
            norm(p, &g.attn_norm);
            self.matmul(
                p,
                &[Target {
                    w: &d.attn_proj[l],
                    rows: coefs,
                    out: Act { f: Some(coef), h: None },
                }],
                embd,
                dn_a,
                n,
            );
            self.dflash_conv(p, dn, coef, &d.attn_base[l], normed, normed_h, n, 0, false);
            self.encode_attention(p, l, n);
            self.matmul(
                p,
                &[Target {
                    w: &g.o,
                    rows: embd,
                    out: out_a,
                }],
                qdim,
                act(&s.attended, &s.attended_h),
                n,
            );
            self.dflash_conv(p, out, coef, &d.attn_base[l], x, out_h, n, 1, true);
            // the feed-forward, the same way
            norm(p, &g.ffn_norm);
            self.matmul(
                p,
                &[Target {
                    w: &d.ffn_proj[l],
                    rows: coefs,
                    out: Act { f: Some(coef), h: None },
                }],
                embd,
                dn_a,
                n,
            );
            self.dflash_conv(p, dn, coef, &d.ffn_base[l], normed, normed_h, n, 0, false);
            let gate_a = act(&s.gate, &s.gate_h);
            self.encode_gated(
                p,
                &g.gate,
                &g.up,
                ff,
                embd,
                act(&s.normed, &s.normed_h),
                n,
                SILU_MUL,
                gate_a,
            );
            self.matmul(
                p,
                &[Target {
                    w: &g.down,
                    rows: embd,
                    out: out_a,
                }],
                ff,
                gate_a,
                n,
            );
            self.dflash_conv(p, out, coef, &d.ffn_base[l], x, out_h, n, 1, true);
        }
        // the final norm, the logits (raw: the selector's unary scores) and the gates
        norm(p, &self.output_norm);
        self.matmul(
            p,
            &[
                Target {
                    w: &self.output,
                    rows: c.vocab_size as usize,
                    out: act_f(&s.logits),
                },
                Target {
                    w: &d.selector,
                    rows: c.dflash.rank as usize,
                    out: Act {
                        f: d.gates.as_deref(),
                        h: None,
                    },
                },
            ],
            embd,
            dn_a,
            n,
        );
    }
}

/// A target's feature taps: at the start of a tapped layer, the residual rows
/// are copied into the features buffer, in the tapped layers' order.
impl Session {
    pub(super) fn encode_feature_tap(&self, p: &Pass, l: usize, n: usize) {
        let Some(k) = self.feature_layers.iter().position(|&f| f == l) else {
            return;
        };
        let embd = self.model.config.embedding_dim as usize;
        p.pipeline(&self.k.copy_rows);
        p.set_b(self.s.x.as_deref(), 0);
        p.set_b(self.features.as_deref(), 1);
        let cp = CopyRowsParams {
            rows: n as u32,
            dim: embd as u32,
            dst_stride: (self.feature_layers.len() * embd) as u32,
            dst_offset: (k * embd) as u32,
        };
        p.bytes(&cp, 2);
        p.threads(n * embd);
    }

    pub(super) fn feature_layers_set(&mut self, layers: &[usize]) -> Result<()> {
        let c = &self.model.config;
        if !matches!(
            c.architecture,
            Architecture::Glimmer | Architecture::Llama | Architecture::Qwen3 | Architecture::Gemma3
        ) || layers.is_empty()
            || layers.iter().any(|&l| l >= c.layer_count as usize)
        {
            return Err(fail("DFlash: this model's layers cannot be tapped"));
        }
        let embd = c.embedding_dim as usize;
        self.features = self.make(MAX_BATCH * layers.len() * embd * 4)?;
        self.feature_layers = layers.to_vec();
        Ok(())
    }

    /// The batch's feature rows (after `batch`), if tapped.
    pub(super) fn feature_rows(&self, n: usize) -> Option<&[f32]> {
        let b = self.features.as_deref()?;
        let width = self.feature_layers.len() * self.model.config.embedding_dim as usize;
        // SAFETY: the buffer holds MAX_BATCH rows of `width` floats; n <= MAX_BATCH.
        Some(unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<f32>(), n * width) })
    }

    pub(super) fn dflash_inject(&mut self, rows: &[f32], position: usize) -> Result<()> {
        let Some(d) = self.dflash.as_deref() else {
            return Err(fail("not a DFlash drafter"));
        };
        let c = Arc::clone(&self.model);
        let c = &c.config;
        let embd = c.embedding_dim as usize;
        let width = c.dflash.target_layers.len() * embd;
        if rows.is_empty() || rows.len() % width != 0 {
            return Err(fail("DFlash: feature rows of an unexpected width"));
        }
        let total = rows.len() / width;
        if position + total > self.max_context {
            return Err(fail("context length exceeded"));
        }
        let features = d.features.clone();
        let mut begin = 0;
        while begin < total {
            let n = MAX_BATCH.min(total - begin);
            // SAFETY: the buffer holds MAX_BATCH rows of `width` floats.
            unsafe {
                std::ptr::copy_nonoverlapping(rows[begin * width..].as_ptr(), contents::<f32>(&features), n * width)
            };
            self.position = position + begin;
            self.dflash_run(|s, p| {
                let d = s.dflash.as_deref().unwrap();
                let tiled = s.tiled(n);
                if tiled {
                    let count = (n * width) as u32;
                    p.pipeline(&s.k.to_half);
                    p.set_b(d.features.as_deref(), 0);
                    p.set_b(d.features_h.as_deref(), 1);
                    p.bytes(&count, 2);
                    p.threads(n * width);
                }
                let x = s.s.x.as_deref().unwrap();
                s.matmul(
                    p,
                    &[Target {
                        w: &d.fc,
                        rows: embd,
                        out: act_f(&s.s.x),
                    }],
                    width,
                    act(&d.features, &d.features_h),
                    n,
                );
                let normed_a = act(&s.s.normed, &s.s.normed_h);
                s.encode_norm(p, x, &d.enc_norm, normed_a, n, embd, 0, 0, false);
                for l in 0..s.layers.len() {
                    s.dflash_store_kv(p, l, n, normed_a);
                }
            })?;
            begin += n;
        }
        self.position = position + total;
        Ok(())
    }

    pub(super) fn dflash_block(&mut self, tokens: &[Token], position: usize) -> Result<(&[f32], &[f32])> {
        if self.dflash.is_none() {
            return Err(fail("not a DFlash drafter"));
        }
        let n = tokens.len();
        if n == 0 || n > SMALL_BATCH {
            return Err(fail("a DFlash block takes 1 to 8 tokens on the GPU"));
        }
        if position + n > self.max_context {
            return Err(fail("context length exceeded"));
        }
        self.position = position; // (check_tokens counts from it)
        self.check_tokens(tokens)?;
        // SAFETY: the tokens buffer holds MAX_BATCH ids; n <= MAX_BATCH.
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), contents::<i32>(&self.s.tokens), n) };
        self.dflash_run(|s, p| s.encode_dflash_block(p, n))?;
        let c = &self.model.config;
        let vocab = c.vocab_size as usize;
        let rank = c.dflash.rank as usize;
        let d = self.dflash.as_deref().unwrap();
        // SAFETY: the logits buffer holds MAX_SCORED_TOKENS rows, the gates SMALL_BATCH.
        let logits = unsafe { std::slice::from_raw_parts(contents::<f32>(&self.s.logits), n * vocab) };
        let gates = unsafe { std::slice::from_raw_parts(contents::<f32>(&d.gates), n * rank) };
        Ok((logits, gates))
    }
}

#[allow(dead_code)]
fn _assert_retained(_: &Retained<Buffer>) {}
