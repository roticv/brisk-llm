//! Speculative decoding: a cheap drafter guesses the next few tokens, and the
//! target model checks them all in one batched pass. The output is exactly
//! what greedy decoding with the target alone would produce; the gain is
//! that one pass over the target's weights yields several tokens when the
//! guesses are right.

use std::sync::{Arc, Mutex};

use crate::engine::{Engine, MAX_SCORED_TOKENS};
use crate::model::Model;
use crate::session::Session;
use crate::{Error, Result, Token, argmax};

fn error<T>(what: &str) -> Result<T> {
    Err(Error(what.to_string()))
}

pub trait Drafter {
    /// Called once with the prompt, then after every round with the tokens
    /// that were accepted plus the token the target chose next. `target` is
    /// the session being drafted for.
    fn observe(&mut self, target: &dyn Engine, tokens: &[Token]) -> Result<()>;
    /// Up to `count` guesses for the tokens following everything observed so far.
    fn draft(&mut self, target: &dyn Engine, count: usize) -> Result<Vec<Token>>;
}

/// Guesses with a smaller model of the same tokenizer, decoding greedily.
pub struct ModelDrafter {
    session: Session,
    /// Observed but not yet fed to the model.
    pending: Vec<Token>,
}

impl ModelDrafter {
    pub fn new(model: Arc<Model>, threads: usize, max_context: usize) -> Result<ModelDrafter> {
        let session = Session::new(Arc::clone(&model), threads, max_context)?;
        // Its guesses are evaluated one at a time and then rolled back together; a
        // recurrent model keeps snapshots of the latest batch only.
        if model.config.has_recurrent() {
            return error("a recurrent model (Qwen3.5, Qwen4) cannot be the draft model; --draft lookup works");
        }
        Ok(ModelDrafter {
            session,
            pending: Vec::new(),
        })
    }
}

impl Drafter for ModelDrafter {
    fn observe(&mut self, _target: &dyn Engine, tokens: &[Token]) -> Result<()> {
        // The draft model is kept exactly one token behind what was observed, so
        // its next eval yields the logits for the first guess.
        self.pending.extend_from_slice(tokens);
        Ok(())
    }

    fn draft(&mut self, _target: &dyn Engine, count: usize) -> Result<Vec<Token>> {
        // Feed everything observed since last time; the guesses made then were
        // rolled back, so the model is in step with the target.
        let mut next = argmax(self.session.eval(&self.pending)?) as Token;
        self.pending.clear();
        let base = self.session.position();

        let mut guesses = Vec::new();
        for i in 0..count {
            guesses.push(next);
            if i + 1 < count {
                next = argmax(self.session.eval(&[next])?) as Token;
            }
        }
        self.session.rollback(base)?; // the guesses are not part of the sequence until accepted
        if self.session.position() != base {
            return error("the draft model could not roll back its guesses");
        }
        Ok(guesses)
    }
}

/// The state a prediction head follows the target with (shared with the
/// target's hidden sink).
struct HeadState {
    head: Box<dyn Engine + Send>,
    residual: usize,
    /// The target's residual at pending_at - 1 (zeros before the start).
    pending: Vec<f32>,
    pending_at: usize,
    /// The target's latest batch: its first position, its rows, and the row before it.
    batch_first: usize,
    batch_rows: Vec<f32>,
    before_batch: Vec<f32>,
    /// The last observed token: the one the target evaluates next.
    last: Token,
    vocab: usize,
}

impl HeadState {
    /// The target evaluated a batch: the head evaluates it too, token p with
    /// the target's residual from p - 1.
    fn follow(&mut self, tokens: &[Token], position: usize, rows: &[f32], target_position: usize) -> Result<()> {
        let n = tokens.len();
        let r = self.residual;
        if position < self.pending_at {
            self.sync(target_position)?; // the target stepped back before this batch
        }
        if position != self.pending_at || self.head.position() < position {
            return error("the prediction head lost step with the target");
        }
        self.head.rollback(position)?;
        // Token i reads the target's residual from the position before it.
        let mut input = vec![0.0f32; n * r];
        input[..r].copy_from_slice(&self.pending);
        input[r..].copy_from_slice(&rows[..(n - 1) * r]);
        self.head.eval_head(tokens, &input, false)?;
        self.before_batch.clone_from(&self.pending);
        self.batch_first = position;
        self.batch_rows.clear();
        self.batch_rows.extend_from_slice(rows);
        self.pending.clear();
        self.pending.extend_from_slice(&rows[rows.len() - r..]);
        self.pending_at = position + n;
        Ok(())
    }

    /// After the target rolled back: the head and the pending row follow.
    fn sync(&mut self, at: usize) -> Result<()> {
        let r = self.residual;
        if at < self.pending_at {
            // The residual at at - 1: from the latest batch, or the row before it.
            if at < self.batch_first {
                if at != 0 {
                    return error("the target stepped back past the prediction head's latest batch");
                }
                self.pending.fill(0.0);
            } else if at == self.batch_first {
                self.pending.clone_from(&self.before_batch);
            } else {
                let row = at - 1 - self.batch_first;
                self.pending.clear();
                self.pending.extend_from_slice(&self.batch_rows[row * r..(row + 1) * r]);
            }
            self.pending_at = at;
        }
        if self.head.position() > at {
            self.head.rollback(at)?;
        }
        Ok(())
    }
}

/// Guesses with the target's multi-token prediction head (Qwen4's
/// mtp-*.gguf, a session of its own over the head's model). The head's
/// attention needs every position, so it evaluates each batch the target does
/// (through the target's hidden sink: token p with the target's residual from
/// p - 1); it drafts by chaining its own steps, each fed the residual its last
/// step left. Create it before the target evaluates anything.
pub struct HeadDrafter {
    state: Arc<Mutex<HeadState>>,
    /// The head's residual from its latest step.
    step_row: Arc<Mutex<Vec<f32>>>,
    /// The latest RECENT tokens generated (the text the head scores its rows for).
    recent: std::collections::VecDeque<Token>,
    prompt_seen: bool,
}

/// The head's output covers the whole vocabulary (Qwen4's: 248,320 rows, 0.54 GB
/// in Q8_0, most of a draft step's time); it scores only the first HEAD_VOCAB ids
/// (the earlier BPE merges) while at most one of the latest RECENT generated
/// tokens lies beyond them. Guesses are checked by the target, so this changes only which
/// guesses are made: English, code and Chinese text stayed below it (0-0.6% of
/// tokens), Russian, Hindi or Korean text did not, and gets the whole vocabulary.
const HEAD_VOCAB: usize = 131_072;
const RECENT: usize = 64;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl HeadDrafter {
    pub fn new(
        target: &mut dyn Engine,
        mut head: Box<dyn Engine + Send>,
        residual: usize,
        vocab: usize,
    ) -> HeadDrafter {
        let step_row = Arc::new(Mutex::new(Vec::new()));
        {
            let step_row = Arc::clone(&step_row);
            head.set_hidden_sink(Some(Box::new(move |_tokens, _position, rows, _| {
                let mut s = lock(&step_row);
                s.clear();
                s.extend_from_slice(&rows[rows.len() - residual..]);
                Ok(())
            })));
        }
        let state = Arc::new(Mutex::new(HeadState {
            head,
            residual,
            pending: vec![0.0; residual],
            pending_at: 0,
            batch_first: 0,
            batch_rows: Vec::new(),
            before_batch: Vec::new(),
            last: 0,
            vocab,
        }));
        {
            let state = Arc::clone(&state);
            target.set_hidden_sink(Some(Box::new(move |tokens, position, rows, target_position| {
                lock(&state).follow(tokens, position, rows, target_position)
            })));
        }
        HeadDrafter {
            state,
            step_row,
            recent: std::collections::VecDeque::with_capacity(RECENT),
            prompt_seen: false,
        }
    }
}

impl Drafter for HeadDrafter {
    fn observe(&mut self, target: &dyn Engine, tokens: &[Token]) -> Result<()> {
        // The generated text only: a prompt's chat-template tokens lie beyond HEAD_VOCAB.
        if self.prompt_seen {
            for &t in tokens {
                if self.recent.len() == RECENT {
                    self.recent.pop_front();
                }
                self.recent.push_back(t);
            }
        }
        self.prompt_seen = true;
        let mut s = lock(&self.state);
        if let Some(&last) = tokens.last() {
            s.last = last;
        }
        s.sync(target.position())
    }

    fn draft(&mut self, target: &dyn Engine, count: usize) -> Result<Vec<Token>> {
        let mut s = lock(&self.state);
        s.sync(target.position())?;
        let base = target.position(); // where the target evaluates `last`
        if s.head.position() != base || s.pending_at != base {
            return error("the prediction head lost step with the target");
        }
        let mut guesses = Vec::new();
        let mut h = s.pending.clone();
        let mut token = s.last;
        // The head scores the first HEAD_VOCAB ids unless the recent text uses others.
        let capped = s.vocab > HEAD_VOCAB && self.recent.iter().filter(|&&t| t as usize >= HEAD_VOCAB).count() <= 1;
        s.head.set_head_vocab(if capped { HEAD_VOCAB } else { 0 });
        for _ in 0..count {
            token = argmax(s.head.eval_head(&[token], &h, true)?) as Token;
            guesses.push(token);
            h = lock(&self.step_row).clone();
        }
        s.head.rollback(base)?; // the head re-evaluates these positions with the target's rows
        Ok(guesses)
    }
}

/// Guesses by finding the most recent earlier occurrence of the last few
/// tokens and copying what followed it. Free, and effective on text that
/// repeats itself (code, summaries, edits).
#[derive(Default)]
pub struct LookupDrafter {
    history: Vec<Token>,
}

impl LookupDrafter {
    pub fn new() -> LookupDrafter {
        LookupDrafter::default()
    }

    fn guesses(&self, count: usize) -> Vec<Token> {
        const MAX_NGRAM: usize = 3;
        let h = &self.history;
        let n = h.len();
        let mut ngram = MAX_NGRAM.min(n);
        while ngram >= 1 {
            let suffix = &h[n - ngram..];
            // Most recent earlier occurrence of the suffix, with something after it.
            for start in (0..n - ngram).rev() {
                if &h[start..start + ngram] == suffix {
                    let from = start + ngram;
                    let available = count.min(n - from); // may run into the suffix itself
                    return h[from..from + available].to_vec();
                }
            }
            ngram -= 1;
        }
        Vec::new()
    }
}

impl Drafter for LookupDrafter {
    fn observe(&mut self, _target: &dyn Engine, tokens: &[Token]) -> Result<()> {
        self.history.extend_from_slice(tokens);
        Ok(())
    }

    fn draft(&mut self, _target: &dyn Engine, count: usize) -> Result<Vec<Token>> {
        Ok(self.guesses(count))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpeculativeStats {
    /// Rounds that drafted.
    pub rounds: usize,
    /// Rounds that decoded one token without drafting (backed off).
    pub plain: usize,
    pub drafted: usize,
    pub accepted: usize,
}

pub struct Speculator<'a> {
    target: &'a mut dyn Engine,
    drafter: &'a mut dyn Drafter,
    carry: Token,
    draft_tokens: usize,
    back_off: bool,
    /// Plain rounds to run before drafting again.
    backoff: usize,
    last_backoff: usize,
    stats: SpeculativeStats,
    batch: Vec<Token>,
}

impl<'a> Speculator<'a> {
    /// The most plain rounds a back-off runs.
    pub const MAX_BACKOFF: usize = 32;

    /// `target` must already have evaluated the prompt except its last token,
    /// which is `carry`; the drafter must have observed the whole prompt.
    /// Without `back_off`, every round drafts (for a drafter whose misses are
    /// rare and cheap, as a prediction head's single guess).
    pub fn new(
        target: &'a mut dyn Engine,
        drafter: &'a mut dyn Drafter,
        carry: Token,
        draft_tokens: usize,
        back_off: bool,
    ) -> Speculator<'a> {
        Speculator {
            target,
            drafter,
            carry,
            draft_tokens: draft_tokens.min(MAX_SCORED_TOKENS - 1),
            back_off,
            backoff: 0,
            last_backoff: 0,
            stats: SpeculativeStats::default(),
            batch: Vec::new(),
        }
    }

    /// Runs one round and returns the tokens it settled: the accepted guesses
    /// followed by the target's own next token. Never empty. A round whose
    /// guesses were all rejected is followed by plain single-token rounds,
    /// their number doubling each time it happens again (up to MAX_BACKOFF),
    /// so a drafter that is not helping costs little; accepted guesses bring
    /// full drafting back, halving the back-off each time.
    pub fn step(&mut self) -> Result<Vec<Token>> {
        if self.backoff > 0 {
            self.backoff -= 1;
            let next = argmax(self.target.eval(&[self.carry])?) as Token;
            let settled = vec![next];
            self.drafter.observe(&*self.target, &settled)?;
            self.carry = next;
            self.stats.plain += 1;
            return Ok(settled);
        }
        let guesses = self.drafter.draft(&*self.target, self.draft_tokens)?;
        let base = self.target.position(); // the carry token goes here

        self.batch.clear();
        self.batch.push(self.carry);
        self.batch.extend_from_slice(&guesses);
        let logits = self.target.eval_all(&self.batch)?;
        let vocab = logits.len() / self.batch.len();

        // Row i predicts the token after batch[i]; guess i+1 is right if row i picks it.
        let mut settled = Vec::new();
        let mut accepted = 0;
        let mut next = argmax(&logits[..vocab]) as Token;
        while accepted < guesses.len() && guesses[accepted] == next {
            settled.push(next);
            accepted += 1;
            next = argmax(&logits[accepted * vocab..(accepted + 1) * vocab]) as Token;
        }
        settled.push(next); // the target's own choice after the accepted run

        // Keep only carry + accepted guesses in the cache; `next` becomes the new carry.
        self.target.rollback(base + 1 + accepted)?;
        if self.target.position() != base + 1 + accepted {
            // a recurrent model that could not step back
            return error("the model could not roll back the rejected guesses");
        }
        self.drafter.observe(&*self.target, &settled)?;
        self.carry = next;

        self.stats.rounds += 1;
        self.stats.drafted += guesses.len();
        self.stats.accepted += accepted;
        if accepted == 0 && !guesses.is_empty() {
            self.last_backoff = Self::MAX_BACKOFF.min(if self.last_backoff == 0 {
                1
            } else {
                self.last_backoff * 2
            });
            self.backoff = if self.back_off { self.last_backoff } else { 0 };
        } else {
            self.last_backoff /= 2; // recover gradually: one lucky guess does not mean the drafter is back on track
        }
        Ok(settled)
    }

    pub fn stats(&self) -> &SpeculativeStats {
        &self.stats
    }
}

#[cfg(test)]
mod tests {
    // Ported from tests/speculative_test.cpp.
    use super::*;

    fn draft(d: &LookupDrafter, count: usize) -> Vec<Token> {
        d.guesses(count)
    }

    #[test]
    fn lookup_drafter() {
        let mut drafter = LookupDrafter::new();
        assert!(draft(&drafter, 5).is_empty()); // nothing seen yet

        // "1 2 3 4 5 1 2 3" -> the suffix "1 2 3" occurred earlier, followed by "4 5 1 2 3".
        drafter.history.extend_from_slice(&[1, 2, 3, 4, 5, 1, 2, 3]);
        assert_eq!(draft(&drafter, 5), [4, 5, 1, 2, 3]);
        assert_eq!(draft(&drafter, 1), [4]);

        // The most recent earlier occurrence wins: "... 7 8 9 | 7 8 10 | 7 8" -> expects 10.
        let mut recent = LookupDrafter::new();
        recent.history.extend_from_slice(&[7, 8, 9, 7, 8, 10, 7, 8]);
        assert_eq!(draft(&recent, 3), [10, 7, 8]);

        // A match of the last token alone is used when longer suffixes do not repeat.
        let mut single = LookupDrafter::new();
        single.history.extend_from_slice(&[5, 6, 1, 5]);
        assert_eq!(draft(&single, 4), [6, 1, 5]);

        // No repeat: nothing drafted.
        let mut fresh = LookupDrafter::new();
        fresh.history.extend_from_slice(&[1, 2, 3]);
        assert!(draft(&fresh, 4).is_empty());
    }
}
