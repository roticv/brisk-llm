//! A DFlash-2 drafter (llama.cpp's dflash2.cpp and its driver in
//! common/speculative.cpp): a small non-causal model that guesses a whole block
//! of tokens in one pass. The target hands it the residual rows entering a few
//! of its layers for every token it evaluates (`Engine::set_feature_layers`);
//! the drafter projects them into its own K/V cache (`Engine::eval_inject`).
//! To draft, it evaluates the last token followed by masks (`eval_block`); for
//! each masked position the selector takes the top-k tokens of its logits and
//! scores each against the token chosen before it, by a low-rank bilinear form
//! gated by the position's hidden state, and the guesses follow the best path
//! through that lattice greedily.

use std::sync::{Arc, Mutex};

use crate::engine::Engine;
use crate::model::Model;
use crate::speculative::{Drafter, MEDIA_ROW};
use crate::{Error, Result, Token};

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct DflashDrafter {
    /// Shared with the target's hidden sink, which injects each batch's features.
    engine: Arc<Mutex<Box<dyn Engine + Send>>>,
    model: Arc<Model>,
    /// The last observed token: the block's anchor.
    last: Token,
    /// Scratch: a position's candidates and their scores.
    candidates: Vec<(f32, u32)>,
}

impl DflashDrafter {
    /// A drafter `engine` (a session over `model`, a DFlash drafter for the
    /// target) following `target`, which has evaluated nothing yet: every batch
    /// the target evaluates from now on is injected into the drafter's cache.
    pub fn new(target: &mut dyn Engine, engine: Box<dyn Engine + Send>, model: Arc<Model>) -> Result<DflashDrafter> {
        let layers: Vec<usize> = model.config.dflash.target_layers.iter().map(|&l| l as usize).collect();
        target.set_feature_layers(&layers)?;
        let engine = Arc::new(Mutex::new(engine));
        {
            let engine = Arc::clone(&engine);
            target.set_hidden_sink(Some(Box::new(move |_tokens, position, rows, _| {
                lock(&engine).eval_inject(rows, position)
            })));
        }
        Ok(DflashDrafter {
            engine,
            model,
            last: 0,
            candidates: Vec::new(),
        })
    }

    /// The `k` largest logits of `row` (unordered), as (logit, token).
    fn top_k(&mut self, row: &[f32], k: usize) {
        let c = &mut self.candidates;
        c.clear();
        let mut floor = f32::NEG_INFINITY; // the smallest kept, once k are kept
        for (t, &v) in row.iter().enumerate() {
            if c.len() < k {
                c.push((v, t as u32));
                if c.len() == k {
                    floor = c.iter().map(|x| x.0).fold(f32::INFINITY, f32::min);
                }
            } else if v > floor {
                let at = c.iter().position(|x| x.0 == floor).unwrap_or(0);
                c[at] = (v, t as u32);
                floor = c.iter().map(|x| x.0).fold(f32::INFINITY, f32::min);
            }
        }
    }
}

/// Row `token` of a selector table (`rank` BF16 values), widened.
fn table_row(table: &[u8], token: u32, rank: usize, out: &mut [f32]) {
    let row = &table[token as usize * rank * 2..(token as usize + 1) * rank * 2];
    for (o, b) in out.iter_mut().zip(row.chunks_exact(2)) {
        *o = f32::from_bits((u32::from(u16::from_le_bytes([b[0], b[1]]))) << 16);
    }
}

impl Drafter for DflashDrafter {
    fn observe(&mut self, _target: &dyn Engine, tokens: &[Token]) -> Result<()> {
        if let Some(&last) = tokens.last() {
            self.last = last;
        }
        Ok(())
    }

    fn draft(&mut self, target: &dyn Engine, count: usize) -> Result<Vec<Token>> {
        let d = &self.model.config.dflash;
        let count = count.min(d.block as usize - 1);
        if count == 0 || self.last == MEDIA_ROW {
            return Ok(Vec::new());
        }
        let vocab = self.model.config.vocab_size as usize;
        let rank = d.rank as usize;
        let top_k = d.top_k as usize;
        let mut block = vec![self.last];
        block.extend(std::iter::repeat_n(d.mask_token, count));
        let engine = Arc::clone(&self.engine);
        let mut e = lock(&engine);
        let (logits, gates) = e.eval_block(&block, target.position())?;
        if logits.len() < block.len() * vocab || gates.len() < block.len() * rank {
            return Err(Error("the DFlash drafter returned too few rows".to_string()));
        }
        let model = Arc::clone(&self.model);
        let prev_table = model.selector_prev.as_slice();
        let next_table = model.selector_next.as_slice();
        let mut cond = vec![0.0f32; rank];
        let mut next = vec![0.0f32; rank];
        let mut guesses = Vec::with_capacity(count);
        let mut previous = self.last as u32;
        for i in 1..block.len() {
            // the predecessor's vector, gated by this position's hidden state
            table_row(prev_table, previous, rank, &mut cond);
            for (c, g) in cond.iter_mut().zip(&gates[i * rank..(i + 1) * rank]) {
                *c *= g;
            }
            self.top_k(&logits[i * vocab..(i + 1) * vocab], top_k);
            let mut best = (f32::NEG_INFINITY, 0u32);
            for &(unary, token) in &self.candidates {
                table_row(next_table, token, rank, &mut next);
                let score = unary + next.iter().zip(&cond).map(|(a, b)| a * b).sum::<f32>();
                if score > best.0 || (score == best.0 && token < best.1) {
                    best = (score, token);
                }
            }
            if best.0 == f32::NEG_INFINITY {
                break;
            }
            guesses.push(best.1 as Token);
            previous = best.1;
        }
        Ok(guesses)
    }

    fn truncate(&mut self, _target: &dyn Engine, _len: usize) -> Result<()> {
        // The cache follows the target's batches: positions past a rollback are
        // injected again when the target evaluates them.
        Ok(())
    }

    fn checkpoint(&mut self, _target: &dyn Engine, _position: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_row_widens_bf16() {
        // 1.0 (0x3F80) and -2.5 (0xC020) for token 1 of a rank-2 table
        let table = [0u8, 0, 0, 0, 0x80, 0x3F, 0x20, 0xC0];
        let mut out = [0.0f32; 2];
        table_row(&table, 1, 2, &mut out);
        assert_eq!(out, [1.0, -2.5]);
    }
}
