//! Speculative decoding: a cheap drafter guesses the next few tokens, and the
//! target model checks them all in one batched pass. The output is exactly
//! what decoding with the target alone would produce: greedily, the same
//! tokens; sampling, tokens with the same distribution (speculative sampling,
//! Leviathan et al. and Chen et al., 2023, with the guesses as point masses).
//! The gain is that one pass over the target's weights yields several tokens
//! when the guesses are right.

use std::sync::{Arc, Mutex};

use crate::engine::{Engine, MAX_SCORED_TOKENS};
use crate::model::Model;
use crate::sampler::Sampler;
use crate::session::Session;
use crate::{Error, Result, Token, argmax};

fn error<T>(what: &str) -> Result<T> {
    Err(Error(what.to_string()))
}

/// What a drafter observes at a position holding a row of an image or an audio
/// clip rather than a token: observed tokens stay one per position of the target.
pub const MEDIA_ROW: Token = -1;

pub trait Drafter {
    /// Called once with the prompt, then after every round with the tokens
    /// that were accepted plus the token the target chose next (`MEDIA_ROW` at
    /// a prompt's media rows). `target` is the session being drafted for.
    fn observe(&mut self, target: &dyn Engine, tokens: &[Token]) -> Result<()>;
    /// Up to `count` guesses for the tokens following everything observed so far.
    fn draft(&mut self, target: &dyn Engine, count: usize) -> Result<Vec<Token>>;
    /// The target rolled back: what was observed is now its first `len` tokens
    /// (at most what was observed), as if the rest had never been.
    fn truncate(&mut self, target: &dyn Engine, len: usize) -> Result<()>;
    /// The target is keeping a checkpoint at `position` (`Engine::checkpoint`), to
    /// which it may later roll back; whether the drafter can follow it there.
    fn checkpoint(&mut self, _target: &dyn Engine, _position: usize) -> bool {
        true
    }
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
        if tokens.contains(&MEDIA_ROW) {
            return error("a draft model cannot follow image or audio input");
        }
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

    fn truncate(&mut self, _target: &dyn Engine, len: usize) -> Result<()> {
        // Observed: the session's tokens, then the pending ones.
        let evaluated = self.session.position();
        if len >= evaluated {
            self.pending.truncate(len - evaluated);
            return Ok(());
        }
        self.pending.clear();
        self.session.rollback(len)?;
        if self.session.position() != len {
            return error("the draft model could not roll back");
        }
        Ok(())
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
    /// The target's residual at p - 1 for its checkpoints p (oldest first).
    saved: Vec<(usize, Vec<f32>)>,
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

    /// The target's residual at `at` - 1, while the head still holds it.
    fn row_before(&self, at: usize) -> Option<Vec<f32>> {
        let r = self.residual;
        if at == self.pending_at {
            Some(self.pending.clone())
        } else if at == self.batch_first {
            Some(self.before_batch.clone())
        } else if at > self.batch_first && at < self.pending_at {
            let row = at - 1 - self.batch_first;
            Some(self.batch_rows[row * r..(row + 1) * r].to_vec())
        } else {
            self.saved.iter().find(|(p, _)| *p == at).map(|(_, row)| row.clone())
        }
    }

    /// Keeps the target's residual at `position` - 1 for a rollback to its
    /// checkpoint there; whether it could.
    fn save(&mut self, position: usize) -> bool {
        let Some(row) = self.row_before(position) else {
            return position == 0;
        };
        self.saved.retain(|(p, _)| *p != position);
        if self.saved.len() == crate::session::CHECKPOINTS {
            self.saved.remove(0);
        }
        self.saved.push((position, row));
        self.saved.sort_by_key(|(p, _)| *p);
        true
    }

    /// After the target rolled back: the head and the pending row follow.
    fn sync(&mut self, at: usize) -> Result<()> {
        let r = self.residual;
        if at < self.pending_at {
            // The residual at at - 1: from the latest batch, or the row before it.
            self.saved.retain(|(p, _)| *p <= at);
            if at < self.batch_first {
                if at == 0 {
                    self.pending.fill(0.0);
                } else if let Some((_, row)) = self.saved.iter().find(|(p, _)| *p == at) {
                    self.pending.clone_from(row); // a checkpoint of the target's
                } else {
                    return error("the target stepped back past the prediction head's latest batch");
                }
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
            saved: Vec::new(),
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
        if s.last == MEDIA_ROW {
            return Ok(Vec::new()); // nothing to guess from until a token follows the media
        }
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

    fn truncate(&mut self, target: &dyn Engine, _len: usize) -> Result<()> {
        // The head follows the target's batches, so the target's position is what counts.
        lock(&self.state).sync(target.position())
    }

    fn checkpoint(&mut self, _target: &dyn Engine, position: usize) -> bool {
        lock(&self.state).save(position)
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
                    // Never a media row: the guesses stop before one.
                    let text = h[from..from + available].iter().take_while(|&&t| t != MEDIA_ROW);
                    return text.copied().collect();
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

    fn truncate(&mut self, _target: &dyn Engine, len: usize) -> Result<()> {
        self.history.truncate(len);
        Ok(())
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
    sampler: &'a mut Sampler,
    carry: Token,
    draft_tokens: usize,
    back_off: bool,
    /// Plain rounds to run before drafting again.
    backoff: usize,
    last_backoff: usize,
    stats: SpeculativeStats,
    batch: Vec<Token>,
    /// The positions the target may hold (its context): guesses past it are not made.
    limit: usize,
}

impl<'a> Speculator<'a> {
    /// The most plain rounds a back-off runs.
    pub const MAX_BACKOFF: usize = 32;

    /// `target` must already have evaluated the prompt except its last token,
    /// which is `carry`; the drafter must have observed the whole prompt.
    /// Without `back_off`, every round drafts (for a drafter whose misses are
    /// rare and cheap, as a prediction head's single guess). Tokens are chosen by
    /// `sampler`, greedy or not.
    pub fn new(
        target: &'a mut dyn Engine,
        drafter: &'a mut dyn Drafter,
        sampler: &'a mut Sampler,
        carry: Token,
        draft_tokens: usize,
        back_off: bool,
    ) -> Speculator<'a> {
        Speculator {
            target,
            drafter,
            sampler,
            carry,
            draft_tokens: draft_tokens.min(MAX_SCORED_TOKENS - 1),
            back_off,
            backoff: 0,
            last_backoff: 0,
            stats: SpeculativeStats::default(),
            batch: Vec::new(),
            limit: usize::MAX,
        }
    }

    /// Makes no more guesses than fit in `positions` (the target's context): a
    /// round evaluates the carry and its guesses.
    pub fn limit(mut self, positions: usize) -> Self {
        self.limit = positions;
        self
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
            let next = self.sampler.sample(self.target.eval(&[self.carry])?);
            let settled = vec![next];
            self.drafter.observe(&*self.target, &settled)?;
            self.carry = next;
            self.stats.plain += 1;
            return Ok(settled);
        }
        let room = self.limit.saturating_sub(self.target.position() + 1);
        let guesses = self.drafter.draft(&*self.target, self.draft_tokens.min(room))?;
        let base = self.target.position(); // the carry token goes here

        self.batch.clear();
        self.batch.push(self.carry);
        self.batch.extend_from_slice(&guesses);
        let logits = self.target.eval_all(&self.batch)?;
        let vocab = logits.len() / self.batch.len();

        // Row i predicts the token after batch[i]: the target's distribution there,
        // given that the guesses before it are the text. Each row in turn yields a
        // token drawn from exactly that distribution (greedy: its likeliest), coupled
        // to the row's guess (`sample_guessed`): the guess with the probability the
        // target gives it, otherwise a token drawn from the rest. While the token is
        // the guess, the next row's condition holds and it goes on; the first token
        // that is not ends the round, and the rows after it (conditioned on a rejected
        // guess) are dropped; with every guess taken, the last row gives one more.
        // So each settled token is drawn from the target's distribution given every
        // token settled before it, by one draw per position as plain sampling makes:
        // the output is distributed exactly as plain sampling's, whatever the guesses
        // (they depend only on the text so far). For a given seed the output differs
        // from plain sampling's, as the draws differ. Greedy, the tokens are greedy
        // decoding's.
        let mut settled = Vec::new();
        let mut accepted = 0;
        let mut next = match guesses.first() {
            Some(&guess) => self.sampler.sample_guessed(&logits[..vocab], guess),
            None => self.sampler.sample(&logits[..vocab]),
        };
        while accepted < guesses.len() && guesses[accepted] == next {
            settled.push(next);
            accepted += 1;
            let row = &logits[accepted * vocab..(accepted + 1) * vocab];
            next = match guesses.get(accepted) {
                Some(&guess) => self.sampler.sample_guessed(row, guess),
                None => self.sampler.sample(row), // all taken: the target's next token
            };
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

    use crate::engine::HiddenSink;
    use crate::sampler::{SamplerConfig, assert_distributed};

    const VOCAB: usize = 5;
    /// Tokens per sequence compared: the first (from the prompt's logits) and three after it.
    const LENGTH: usize = 4;

    /// The logits following `token` at `position` (a fixed function of both, so the
    /// distribution of each token depends on the text before it).
    fn row(position: usize, token: Token, peaked: bool) -> Vec<f32> {
        let mut r: Vec<f32> = (0..VOCAB)
            .map(|v| ((position * 7 + token as usize * 13 + v * v * 5) % 11) as f32 * 0.25 + v as f32 * 0.01)
            .collect();
        if peaked {
            r[(position + token as usize) % VOCAB] += 3.0;
        }
        r
    }

    /// A target whose logits are `row`s.
    struct Fixed {
        tokens: Vec<Token>,
        peaked: bool,
        logits: Vec<f32>,
    }

    impl Engine for Fixed {
        fn eval(&mut self, tokens: &[Token]) -> Result<&[f32]> {
            self.eval_all(tokens)?;
            let n = self.logits.len();
            Ok(&self.logits[n - VOCAB..])
        }
        fn eval_all(&mut self, tokens: &[Token]) -> Result<&[f32]> {
            self.logits.clear();
            for &t in tokens {
                self.logits.extend(row(self.tokens.len(), t, self.peaked));
                self.tokens.push(t);
            }
            Ok(&self.logits)
        }
        fn rollback(&mut self, position: usize) -> Result<()> {
            self.tokens.truncate(position);
            Ok(())
        }
        fn position(&self) -> usize {
            self.tokens.len()
        }
        fn set_hidden_sink(&mut self, _sink: Option<HiddenSink>) {}
    }

    /// Deterministic guesses from the text so far: `likeliest` follows the target's
    /// likeliest tokens (mostly right on peaked rows: every guess taken, the bonus
    /// token drawn); otherwise a scramble that is sometimes right and sometimes a
    /// token the truncation rules out. Counts the guesses the target ruled out.
    struct Guesser {
        history: Vec<Token>,
        likeliest: bool,
        peaked: bool,
        reference: Sampler,
        ruled_out: usize,
    }

    impl Drafter for Guesser {
        fn observe(&mut self, _target: &dyn Engine, tokens: &[Token]) -> Result<()> {
            self.history.extend_from_slice(tokens);
            Ok(())
        }
        fn truncate(&mut self, _target: &dyn Engine, len: usize) -> Result<()> {
            self.history.truncate(len);
            Ok(())
        }
        fn draft(&mut self, _target: &dyn Engine, count: usize) -> Result<Vec<Token>> {
            let n = self.history.len();
            let mut last = *self.history.last().unwrap();
            // a short draft now and then, and none at all
            let count = count.min(n % 4);
            let mut guesses = Vec::new();
            for i in 0..count {
                let position = n - 1 + i;
                let r = row(position, last, self.peaked);
                let guess = if self.likeliest {
                    argmax(&r) as Token
                } else {
                    ((n * 3 + i * 2 + last as usize) % VOCAB) as Token
                };
                if self.reference.probabilities(&r)[guess as usize] == 0.0 {
                    self.ruled_out += 1;
                }
                guesses.push(guess);
                last = guess;
            }
            Ok(guesses)
        }
    }

    /// The first LENGTH tokens after a one-token prompt, decoded speculatively.
    fn generate(
        sampler: &mut Sampler,
        drafter: &mut Guesser,
        peaked: bool,
        draft_tokens: usize,
    ) -> (Vec<Token>, SpeculativeStats, usize) {
        let mut target = Fixed {
            tokens: Vec::new(),
            peaked,
            logits: Vec::new(),
        };
        let prompt = [1];
        let first = sampler.sample(target.eval(&prompt).unwrap());
        drafter.observe(&target, &prompt).unwrap();
        drafter.observe(&target, &[first]).unwrap();
        let mut out = vec![first];
        let mut all_taken = 0;
        let mut speculator = Speculator::new(&mut target, drafter, sampler, first, draft_tokens, true);
        while out.len() < LENGTH {
            let before = speculator.stats().accepted;
            let settled = speculator.step().unwrap();
            if settled.len() > 1
                && speculator.stats().accepted - before == settled.len() - 1
                && settled.len() - 1 == draft_tokens
            {
                all_taken += 1;
            }
            out.extend(settled);
        }
        out.truncate(LENGTH);
        (out, *speculator.stats(), all_taken)
    }

    /// The exact probability of every LENGTH-token sequence under plain sampling.
    fn exact(config: SamplerConfig, unsorted: bool, peaked: bool) -> Vec<f64> {
        let mut s = if unsorted {
            Sampler::unsorted(config)
        } else {
            Sampler::new(config)
        };
        let mut p = vec![1.0f64; VOCAB.pow(LENGTH as u32)];
        for (index, q) in p.iter_mut().enumerate() {
            let mut last = 1; // the prompt, at position 0
            let mut code = index;
            for position in 0..LENGTH {
                let t = (code % VOCAB) as Token;
                code /= VOCAB;
                *q *= s.probabilities(&row(position, last, peaked))[t as usize];
                last = t;
            }
        }
        p
    }

    fn index(tokens: &[Token]) -> usize {
        tokens.iter().rev().fold(0, |i, &t| i * VOCAB + t as usize)
    }

    fn check(
        what: &str,
        config: SamplerConfig,
        unsorted: bool,
        peaked: bool,
        likeliest: bool,
        draft_tokens: usize,
    ) -> (usize, usize, usize, usize) {
        const SEEDS: u64 = 100_000;
        let exact = exact(config, unsorted, peaked);
        let mut speculative = vec![0u64; exact.len()];
        let mut plain = vec![0u64; exact.len()];
        let (mut drafted, mut accepted, mut ruled_out, mut all_taken) = (0, 0, 0, 0);
        for seed in 0..SEEDS {
            let c = SamplerConfig { seed, ..config };
            let make = || {
                if unsorted {
                    Sampler::unsorted(c)
                } else {
                    Sampler::new(c)
                }
            };
            let mut drafter = Guesser {
                history: Vec::new(),
                likeliest,
                peaked,
                reference: make(),
                ruled_out: 0,
            };
            let mut sampler = make();
            let (tokens, stats, all) = generate(&mut sampler, &mut drafter, peaked, draft_tokens);
            speculative[index(&tokens)] += 1;
            drafted += stats.drafted;
            accepted += stats.accepted;
            ruled_out += drafter.ruled_out;
            all_taken += all;

            let mut target = Fixed {
                tokens: Vec::new(),
                peaked,
                logits: Vec::new(),
            };
            let mut sampler = make();
            let mut tokens = Vec::new();
            let mut logits = target.eval(&[1]).unwrap().to_vec();
            while tokens.len() < LENGTH {
                let t = sampler.sample(&logits);
                tokens.push(t);
                logits = target.eval(&[t]).unwrap().to_vec();
            }
            plain[index(&tokens)] += 1;
        }
        eprintln!(
            "{what}: {accepted} of {drafted} guesses accepted, {ruled_out} ruled out, {all_taken} rounds took every guess"
        );
        assert_distributed(&format!("{what}, plain"), &plain, &exact);
        assert_distributed(&format!("{what}, speculative"), &speculative, &exact);
        (drafted, accepted, ruled_out, all_taken)
    }

    #[test]
    fn speculative_sampling_keeps_the_distribution() {
        let untruncated = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        };
        let (drafted, accepted, _, _) = check("untruncated", untruncated, false, false, false, 3);
        assert!(accepted > 0 && accepted < drafted);
        check("untruncated, unsorted", untruncated, true, false, false, 3);
        // Truncated: some guesses lie outside the top-k / top-p set, and are never taken.
        let truncated = SamplerConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.85,
            seed: 0,
        };
        let (_, accepted, ruled_out, _) = check("top-k 3, top-p 0.85", truncated, false, false, false, 3);
        assert!(ruled_out > 10_000 && accepted > 0);
        // Peaked rows and guesses of the likeliest token: whole rounds taken, then the bonus token.
        let (_, _, _, all_taken) = check("peaked, all taken", untruncated, false, true, true, 2);
        assert!(all_taken > 10_000);
        let wide = SamplerConfig {
            temperature: 1.5,
            top_k: 3,
            top_p: 0.95,
            seed: 0,
        };
        check("peaked, top-k 3, top-p 0.95, T 1.5", wide, false, true, true, 2);
    }

    #[test]
    fn greedy_speculation_is_greedy_decoding() {
        for peaked in [false, true] {
            for likeliest in [false, true] {
                let mut sampler = Sampler::new(SamplerConfig::default());
                let mut drafter = Guesser {
                    history: Vec::new(),
                    likeliest,
                    peaked,
                    reference: Sampler::new(SamplerConfig::default()),
                    ruled_out: 0,
                };
                let (tokens, _, _) = generate(&mut sampler, &mut drafter, peaked, 3);
                let mut last = 1;
                for (position, &t) in tokens.iter().enumerate() {
                    assert_eq!(t, argmax(&row(position, last, peaked)) as Token);
                    last = t;
                }
            }
        }
    }

    #[test]
    fn a_truncated_lookup_drafter_forgets_what_was_dropped() {
        let target = Fixed {
            tokens: Vec::new(),
            peaked: false,
            logits: Vec::new(),
        };
        // "4 5 6 | 4 5 9" with the second "9" taken back and "6" observed instead.
        let mut d = LookupDrafter::new();
        d.observe(&target, &[4, 5, 6, 4, 5, 9]).unwrap();
        d.truncate(&target, 5).unwrap();
        d.observe(&target, &[6, 4, 5]).unwrap();
        let mut fresh = LookupDrafter::new();
        fresh.observe(&target, &[4, 5, 6, 4, 5, 6, 4, 5]).unwrap();
        assert_eq!(d.history, fresh.history);
        assert_eq!(d.draft(&target, 2).unwrap(), [6, 4]);
    }
    /// A prediction head that only counts positions.
    struct HeadStub {
        position: usize,
    }

    impl Engine for HeadStub {
        fn eval(&mut self, _tokens: &[Token]) -> Result<&[f32]> {
            unreachable!()
        }
        fn eval_all(&mut self, _tokens: &[Token]) -> Result<&[f32]> {
            unreachable!()
        }
        fn eval_head(&mut self, tokens: &[Token], _hidden: &[f32], _logits: bool) -> Result<&[f32]> {
            self.position += tokens.len();
            Ok(&[])
        }
        fn rollback(&mut self, position: usize) -> Result<()> {
            self.position = position;
            Ok(())
        }
        fn position(&self) -> usize {
            self.position
        }
        fn set_hidden_sink(&mut self, _sink: Option<HiddenSink>) {}
    }

    #[test]
    fn the_head_follows_the_target_back_to_a_checkpoint() {
        // The target's residual rows (2 wide): row p is [p, -p].
        let rows = |from: usize, n: usize| {
            (from..from + n)
                .flat_map(|p| [p as f32, -(p as f32)])
                .collect::<Vec<_>>()
        };
        let mut s = HeadState {
            head: Box::new(HeadStub { position: 0 }),
            residual: 2,
            pending: vec![0.0; 2],
            pending_at: 0,
            batch_first: 0,
            batch_rows: Vec::new(),
            before_batch: Vec::new(),
            last: 0,
            vocab: VOCAB,
            saved: Vec::new(),
        };
        // A 10-token prompt, a checkpoint at 9, then generation in batches of 5 and 1.
        s.follow(&[1; 10], 0, &rows(0, 10), 10).unwrap();
        assert!(s.save(9));
        s.follow(&[1; 5], 10, &rows(10, 5), 15).unwrap();
        s.follow(&[1], 15, &rows(15, 1), 16).unwrap();
        // Back to the checkpoint: the row before it is the target's at 8.
        s.sync(9).unwrap();
        assert_eq!(
            (s.pending_at, s.head.position(), &s.pending[..]),
            (9, 9, &[8.0, -8.0][..])
        );
        // Evaluating on from there works as from any batch.
        s.follow(&[1; 3], 9, &rows(9, 3), 12).unwrap();
        assert_eq!(s.pending, [11.0, -11.0]);
        // Before the checkpoint and the latest batch, the head cannot follow.
        assert!(s.sync(5).is_err());
        assert!(!s.save(5));
    }

    #[test]
    fn lookup_guesses_stop_before_a_media_row() {
        let target = Fixed {
            tokens: Vec::new(),
            peaked: false,
            logits: Vec::new(),
        };
        // "7 8" was followed by an image's rows: no guess copies them.
        let mut d = LookupDrafter::new();
        d.observe(&target, &[3, 7, 8, MEDIA_ROW, MEDIA_ROW, 2, 7, 8]).unwrap();
        assert!(d.draft(&target, 3).unwrap().is_empty());
        // "3 7" was followed by "8" and then the rows: the guess stops before them.
        d.observe(&target, &[9, 3, 7]).unwrap();
        assert_eq!(d.draft(&target, 3).unwrap(), [8]);
    }
}
