//! One sequence being generated, on some device: the CPU `Session`, or the
//! Metal backend's (`brisk_metal::Session`). Speculative decoding, the CLI and
//! the server only see this interface.

use crate::{Error, Result, Token, argmax};

/// The most tokens `eval_all` scores in one call.
pub const MAX_SCORED_TOKENS: usize = 64;

/// Qwen4's multi-token prediction reads the trunk's residual: after each
/// batch it evaluates, a session calls the sink with the batch's tokens, the
/// position of the first and their hidden rows (row i: the residual after the
/// last layer, before the output mixer, for tokens[i]), and its own position
/// as `position()` would report it during the call (the CPU session counts the
/// batch in after the sink, the Metal one before). An error ends the eval.
pub type HiddenSink = Box<dyn FnMut(&[Token], usize, &[f32], usize) -> Result<()> + Send>;

/// Seconds spent in each phase of the CPU forward pass so far, for profiling.
#[derive(Clone, Copy, Debug, Default)]
pub struct Profile {
    pub matmul: f64,
    pub quantize: f64,
    pub attention: f64,
    pub norm_rope: f64,
    pub activation: f64,
}

/// An image's rows in the model's embedding space (a vision encoder's output,
/// `crate::vision::Embeddings`): width x height merged patches in raster order.
#[derive(Clone, Copy, Debug)]
pub struct ImageInput<'a> {
    pub rows: &'a [f32],
    pub width: usize,
    pub height: usize,
    /// The rows attend to each other in both directions (Gemma 4's gemma4uv:
    /// the sliding-window layers), so the image is evaluated in one batch.
    pub bidirectional: bool,
}

/// An audio clip's rows in the model's embedding space (an audio encoder's
/// output, `crate::audio`): one row per position, in time order, attended
/// causally.
#[derive(Clone, Copy, Debug)]
pub struct AudioInput<'a> {
    pub rows: &'a [f32],
    pub count: usize,
}

pub trait Engine {
    /// Appends tokens to the sequence and returns the logits for the token
    /// after the last one. Fails past the session's context length.
    fn eval(&mut self, tokens: &[Token]) -> Result<&[f32]>;

    /// Like `eval`, but returns logits for every token: row i (vocab_size
    /// floats) predicts the token after tokens[i]. At most MAX_SCORED_TOKENS tokens.
    fn eval_all(&mut self, tokens: &[Token]) -> Result<&[f32]>;

    /// A prediction head's session (`ModelConfig::mtp`): appends tokens, each
    /// with the trunk's (or the head's own) residual row from the position
    /// before it, and returns the last token's logits, or nothing without
    /// `logits`. The hidden sink gets the head's own rows.
    fn eval_head(&mut self, _tokens: &[Token], _hidden: &[f32], _logits: bool) -> Result<&[f32]> {
        Err(Error("this session is not a prediction head's".to_string()))
    }

    /// Appends an image: its rows take the places of width x height tokens
    /// (positions advance by that many), and the logits after the last are
    /// returned. How the model positions them is the session's (Qwen3.5 and
    /// Qwen4: `crate::mrope`; Gemma 4 and Inkling: one position per row).
    /// Models without image input fail.
    fn eval_image(&mut self, _image: &ImageInput) -> Result<&[f32]> {
        Err(Error("this model does not take image input".to_string()))
    }

    /// Appends an audio clip: its rows take the places of `count` tokens (one
    /// position each, causal, as llama.cpp's Gemma 4 takes audio), and the
    /// logits after the last are returned. Models without audio input fail.
    fn eval_audio(&mut self, _audio: &AudioInput) -> Result<&[f32]> {
        Err(Error("this model does not take audio input".to_string()))
    }

    /// Forgets everything from `position` on, so the next eval continues there.
    /// A recurrent model that cannot step back that far resumes at its latest
    /// checkpoint before it, or restarts; `position()` tells the caller.
    fn rollback(&mut self, position: usize) -> Result<()>;

    /// Keeps the state after the first `position` tokens (at most the current
    /// position, and within the latest batch's last few) so that a later rollback
    /// to it or past it resumes there: a recurrent model's state otherwise steps
    /// back only within its latest batch. The newest few are kept, and a rollback
    /// drops those past it. Whether one was kept: models that roll back anywhere
    /// keep none.
    fn checkpoint(&mut self, _position: usize) -> bool {
        false
    }

    fn position(&self) -> usize;

    fn set_hidden_sink(&mut self, sink: Option<HiddenSink>);

    /// A prediction head: score only the first `rows` token ids (a multiple of
    /// 64; 0 or the vocabulary size: all of them). eval_head's logits are then
    /// `rows` long.
    fn set_head_vocab(&mut self, _rows: usize) {}

    /// A DFlash drafter's target: the hidden sink receives, instead of the
    /// residual, each token's inputs to `layers` (its residual entering each),
    /// concatenated in that order. Only the Metal session supports it.
    fn set_feature_layers(&mut self, _layers: &[usize]) -> Result<()> {
        Err(Error("DFlash drafting needs the Metal backend (--gpu)".to_string()))
    }

    /// A DFlash drafter: the target's features of positions `position..` (rows
    /// as `set_feature_layers` gives them) into its cache.
    fn eval_inject(&mut self, _rows: &[f32], _position: usize) -> Result<()> {
        Err(Error("not a DFlash drafter".to_string()))
    }

    /// A DFlash drafter: its block `tokens` (the anchor and masks) at `position`,
    /// attending to the injected context and to each other; the logits of each
    /// token and its selector gate (`rank` values), row by row.
    fn eval_block(&mut self, _tokens: &[Token], _position: usize) -> Result<(&[f32], &[f32])> {
        Err(Error("not a DFlash drafter".to_string()))
    }

    /// The CPU session's phase timings (BRISK_PROFILE).
    fn profile(&self) -> Option<Profile> {
        None
    }

    /// Appends tokens and returns the sum over i >= 1 of log p(tokens[i] |
    /// tokens[..i]), the model's log-likelihood of the text. exp(-result /
    /// (n - 1)) is the perplexity.
    fn log_likelihood(&mut self, tokens: &[Token]) -> Result<f64> {
        if tokens.len() < 2 {
            return Err(Error("need at least two tokens to score".to_string()));
        }
        // BRISK_EVAL_CHUNK caps the tokens scored per call, to exercise the
        // small-batch paths (1 for the gemv) with the perplexity check.
        let mut chunk = MAX_SCORED_TOKENS;
        if let Some(env) = std::env::var_os("BRISK_EVAL_CHUNK") {
            chunk = (crate_atoi(&env) as usize).clamp(1, MAX_SCORED_TOKENS);
        }
        let mut total = 0.0f64;
        let mut begin = 0;
        while begin < tokens.len() {
            let n = chunk.min(tokens.len() - begin);
            let logits = self.eval_all(&tokens[begin..begin + n])?;
            let vocab = logits.len() / n;
            // Row t predicts tokens[begin + t + 1]; the last row of the text predicts nothing.
            let mut t = 0;
            while t < n && begin + t + 1 < tokens.len() {
                let row = &logits[t * vocab..(t + 1) * vocab];
                let max = row[argmax(row)];
                let mut sum = 0.0f64;
                for &v in row {
                    sum += ((v - max) as f64).exp();
                }
                total += (row[tokens[begin + t + 1] as usize] - max) as f64 - sum.ln();
                t += 1;
            }
            begin += chunk;
        }
        Ok(total)
    }
}

/// `std::atoi` of an environment value.
fn crate_atoi(value: &std::ffi::OsStr) -> i32 {
    use std::os::unix::ffi::OsStrExt;
    let mut bytes = value.as_bytes().to_vec();
    bytes.push(0);
    // SAFETY: a NUL-terminated string (an environment value has no interior NUL).
    unsafe { libc::atoi(bytes.as_ptr().cast()) }
}
