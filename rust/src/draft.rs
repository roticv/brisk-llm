//! Speculative decoding's drafter, as `generate`, `agent` and `serve` set it up
//! from `--draft` (`lookup`, a smaller model of the same vocabulary, or Qwen4's
//! prediction head) and `--draft-tokens`.

use std::sync::Arc;

use brisk_engine::engine::Engine;
use brisk_engine::model::Model;
use brisk_engine::speculative::{Drafter, HeadDrafter, LookupDrafter, ModelDrafter};

use crate::cli::{open_files, session_for};
use crate::metal::MetalBackend;
use crate::model;
use crate::model_config::{Architecture, KvType};

/// A speculative-decoding setup.
pub struct Draft {
    pub drafter: Box<dyn Drafter + Send>,
    /// Guesses per round.
    pub tokens: usize,
    /// Plain rounds after a round of rejected guesses.
    pub back_off: bool,
    /// A prediction head (it follows the target's batches itself).
    pub head: bool,
}

/// The drafter `spec` names for `target` (a session over `target_model`, which
/// has evaluated nothing yet: a prediction head must see every batch);
/// `draft_tokens` 0 takes the default (5; 1 for a prediction head).
#[allow(clippy::too_many_arguments)]
pub fn load(
    spec: &str,
    draft_tokens: usize,
    target: &mut dyn Engine,
    target_model: &Model,
    metal: Option<MetalBackend>,
    gpu: bool,
    threads: usize,
    context: usize,
) -> Result<Draft, Vec<u8>> {
    let tokens = |default: usize| if draft_tokens != 0 { draft_tokens } else { default };
    if spec == "lookup" {
        return Ok(Draft {
            drafter: Box::new(LookupDrafter::new()),
            tokens: tokens(5),
            back_off: true,
            head: false,
        });
    }
    let config = &target_model.config;
    let draft_files = Arc::new(open_files(spec)?);
    let draft_model = Arc::new(model::load(&draft_files, !gpu).map_err(String::into_bytes)?);
    let dc = &draft_model.config;
    if dc.vocab_size != config.vocab_size {
        return Err(b"the draft model's vocabulary differs from the target's".to_vec());
    }
    if dc.mtp {
        // The target's own multi-token prediction head.
        if config.architecture != Architecture::Qwen4 || dc.residual_dim() != config.residual_dim() {
            return Err(b"the prediction head does not belong to this model".to_vec());
        }
        // (its one layer's cache stays in halves)
        let head = session_for(metal, gpu, &draft_files, &draft_model, threads, context, KvType::F16)?;
        return Ok(Draft {
            drafter: Box::new(HeadDrafter::new(
                target,
                head,
                config.residual_dim() as usize,
                config.vocab_size as usize,
            )),
            // Its first guess lands ~95% of the time, the ones chained after it ~45%: on both
            // backends one guess per round was fastest (Qwen4: GPU 21.5 to 25.3 tokens/s).
            tokens: tokens(1),
            back_off: false, // a miss costs one more token in the verifying batch
            head: true,
        });
    }
    Ok(Draft {
        drafter: Box::new(ModelDrafter::new(Arc::clone(&draft_model), threads, context).map_err(|e| e.0.into_bytes())?),
        tokens: tokens(5),
        back_off: true,
        head: false,
    })
}
