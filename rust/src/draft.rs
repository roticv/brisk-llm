//! Speculative decoding's drafter, as `generate`, `agent` and `serve` set it up
//! from `--draft` (`lookup`, a smaller model of the same vocabulary, Qwen4's
//! prediction head, a DFlash-2 drafter, or `none`) and `--draft-tokens`.
//! Without `--draft`, a Qwen4 model's prediction head, or on the GPU a Muse
//! Glimmer model's DFlash-2 drafter, is taken when it lies beside the model
//! (mtp-*.gguf, dflash-*.gguf) and fits in memory.

use std::sync::Arc;

use brisk_engine::dflash::DflashDrafter;
use brisk_engine::engine::Engine;
use brisk_engine::model::Model;
use brisk_engine::speculative::{Drafter, HeadDrafter, LookupDrafter, ModelDrafter};

use crate::cli::{open_files, session_for};
use crate::gguf::Gguf;
use crate::memory::{Fit, Memory, estimate_memory_kv, fit, gb, memory};
use crate::metal::MetalBackend;
use crate::model;
use crate::model_config::{Architecture, KvType, ModelConfig};
use crate::model_files::ModelFiles;

/// Memory a prediction head takes beyond its file: its one layer's cache and scratch.
const HEAD_EXTRA: usize = 128 << 20;

/// What `--draft` comes to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    /// No drafter: `none`, or no default for this model.
    Plain,
    /// The drafter `--draft` named.
    Given(String),
    /// By default, the model's prediction head (its path).
    Head(String),
    /// A head was found but would worsen how the session fits: the bytes it adds,
    /// the session's total with it.
    HeadSkippedForMemory { path: String, bytes: usize, total: usize },
}

impl Choice {
    /// The drafter to load, if any.
    pub fn spec(&self) -> Option<&str> {
        match self {
            Choice::Given(s) | Choice::Head(s) => Some(s),
            _ => None,
        }
    }
}

/// A prediction head found beside the model: its path and the memory it takes.
#[derive(Clone, Debug)]
pub struct Head {
    pub path: String,
    pub bytes: usize,
}

/// The facts the default depends on.
pub struct Facts {
    /// The model has a default drafter of its kind (Qwen4's prediction head, Muse
    /// Glimmer's DFlash-2 drafter on the GPU).
    pub qwen4: bool,
    pub head: Option<Head>,
    /// The session's memory without the head, and the machine's (None: no check).
    pub needed: usize,
    pub memory: Option<Memory>,
}

/// What `--draft` (`spec`) comes to: `none` is no drafter; a model, a head or
/// `lookup` as given; without it (empty), a Qwen4 model's prediction head beside
/// it, unless it would make the session fit worse (from
/// fitting to squeezed, or to too big).
pub fn decide(spec: &str, f: &Facts) -> Choice {
    match spec {
        "none" => return Choice::Plain,
        "" => {}
        _ => return Choice::Given(spec.to_string()),
    }
    let (true, Some(head)) = (f.qwen4, &f.head) else {
        return Choice::Plain;
    };
    if let Some(m) = f.memory {
        let rank = |x: Fit| match x {
            Fit::Fits => 0,
            Fit::Squeezed => 1,
            Fit::TooBig => 2,
        };
        let total = f.needed + head.bytes;
        if rank(fit(total, m)) > rank(fit(f.needed, m)) {
            return Choice::HeadSkippedForMemory {
                path: head.path.clone(),
                bytes: head.bytes,
                total,
            };
        }
    }
    Choice::Head(head.path.clone())
}

/// Whether `head` (a GGUF's config) is a prediction head for the model of `target`.
pub fn head_matches(target: &ModelConfig, head: &ModelConfig) -> bool {
    head.mtp && head.vocab_size == target.vocab_size && head.residual_dim() == target.residual_dim()
}

/// `decide` for the model at `model_path` (`file`, `c`) and a session of `context`
/// tokens with a `kv` cache, from the files beside it and the machine's memory;
/// says on stderr what it chose by default.
#[allow(clippy::too_many_arguments)]
pub fn resolve(
    spec: &str,
    model_path: &str,
    file: &Gguf,
    c: &ModelConfig,
    gpu: bool,
    context: usize,
    kv: KvType,
) -> Option<String> {
    let dflash = c.architecture == Architecture::Glimmer && gpu;
    let qwen4 = c.architecture == Architecture::Qwen4 || dflash;
    let looks = spec.is_empty() && qwen4; // only then do the files and memory matter
    let head = match (looks, dflash) {
        (false, _) => None,
        (true, false) => find_head(model_path, c),
        (true, true) => find_dflash(model_path, c, context),
    };
    let check = looks && head.is_some() && std::env::var_os("BRISK_NO_MEMORY_CHECK").is_none();
    let facts = Facts {
        qwen4,
        head,
        needed: if check {
            estimate_memory_kv(file, c, !gpu, context, kv).total()
        } else {
            0
        },
        memory: if check { Some(memory()) } else { None },
    };
    let choice = decide(spec, &facts);
    let name = |path: &str| path.rsplit('/').next().unwrap_or(path).to_string();
    let say = |text: String| crate::cio::write_err(format!("draft: {text}\n").as_bytes());
    match &choice {
        Choice::Head(path) => say(format!(
            "the {} {} (--draft none: without it)",
            if dflash { "DFlash-2 drafter" } else { "prediction head" },
            name(path)
        )),
        Choice::HeadSkippedForMemory { path, bytes, total } => say(format!(
            "not using the {} {}: with its {} the session would need {}, and {} is free \
             (--draft {path} takes it anyway)",
            if dflash { "DFlash-2 drafter" } else { "prediction head" },
            name(path),
            gb(*bytes),
            gb(*total),
            gb(facts.memory.unwrap_or_default().available)
        )),
        Choice::Plain | Choice::Given(_) => {}
    }
    choice.spec().map(str::to_string)
}

/// The memory a drafter `spec` names takes beside the model, for the memory
/// check: a prediction head's file and its cache (HEAD_EXTRA), a draft model's
/// CPU session of `context` tokens; nothing for none, lookup or the default
/// (whose head `decide` weighs), or for a file that does not open (its load says why).
pub fn bytes(spec: &str, context: usize) -> usize {
    if matches!(spec, "" | "none" | "lookup") {
        return 0;
    }
    let Ok(files) = open_files(spec) else {
        return 0;
    };
    let Ok(c) = model::parse_config(files.gguf()) else {
        return 0;
    };
    if c.mtp {
        files.shards().iter().map(|s| s.len()).sum::<usize>() + HEAD_EXTRA
    } else if c.architecture == Architecture::DFlash {
        // its file, its K/V cache of `context` positions (halves) and its scratch:
        // a batch of injected features (and its half copy), its layers' activations
        let file: usize = files.shards().iter().map(|s| s.len()).sum();
        let kv = 2 * 2 * c.layer_count as usize * c.kv_head_count as usize * c.head_dim as usize * context;
        let embd = c.embedding_dim as usize;
        let features = 512 * c.dflash.target_layers.len() * embd * 6;
        let scratch = 512 * (4 * embd + 3 * c.feed_forward_dim as usize) * 4 + 64 * c.vocab_size as usize * 4;
        file + kv + features + scratch
    } else {
        // (the draft model runs on the CPU: ModelDrafter)
        estimate_memory_kv(files.gguf(), &c, true, context, KvType::F16).total()
    }
}

/// A prediction head for the model at `model_path` in its directory: the first
/// mtp-*.gguf, by name, that `head_matches`.
fn find_head(model_path: &str, c: &ModelConfig) -> Option<Head> {
    let dir = match model_path.rfind('/') {
        Some(slash) => &model_path[..slash],
        None => ".",
    };
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with("mtp-") && n.ends_with(".gguf"))
        .collect();
    names.sort();
    names.into_iter().map(|n| format!("{dir}/{n}")).find_map(|path| {
        let files = open_files(&path).ok()?;
        let h = model::parse_config(files.gguf()).ok()?;
        let bytes = std::fs::metadata(&path).ok()?.len() as usize + HEAD_EXTRA;
        head_matches(c, &h).then_some(Head { path, bytes })
    })
}

/// A DFlash-2 drafter for the model at `model_path` in its directory: the first
/// dflash-*.gguf, by name, whose drafter matches the model (its vocabulary and
/// width, and layers the model has); what it takes for `context` positions.
fn find_dflash(model_path: &str, c: &ModelConfig, context: usize) -> Option<Head> {
    let dir = match model_path.rfind('/') {
        Some(slash) => &model_path[..slash],
        None => ".",
    };
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with("dflash-") && n.ends_with(".gguf"))
        .collect();
    names.sort();
    names.into_iter().map(|n| format!("{dir}/{n}")).find_map(|path| {
        let files = open_files(&path).ok()?;
        let d = model::parse_config(files.gguf()).ok()?;
        let matches = d.architecture == Architecture::DFlash
            && d.vocab_size == c.vocab_size
            && d.embedding_dim == c.embedding_dim
            && d.dflash.target_layers.iter().all(|&l| l < c.layer_count);
        matches.then(|| Head {
            bytes: bytes(&path, context),
            path,
        })
    })
}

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
/// `draft_tokens` 0 takes the default (5; 1 for a prediction head); `media`: images
/// or audio may come, which a draft model cannot see (lookup and a head follow them).
#[allow(clippy::too_many_arguments)]
pub fn load(
    spec: &str,
    draft_tokens: usize,
    target: &mut dyn Engine,
    target_model: &Arc<Model>,
    target_files: &Arc<ModelFiles>,
    metal: Option<MetalBackend>,
    gpu: bool,
    threads: usize,
    context: usize,
    media: bool,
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
    if model::parse_config(draft_files.gguf())
        .map_err(String::into_bytes)?
        .architecture
        == Architecture::DFlash
    {
        // A DFlash-2 drafter: on the GPU, following the target's batches.
        let dflash = match (metal.and_then(|m| m.dflash), gpu) {
            (Some(f), true) => f,
            _ => return Err(b"a DFlash drafter runs on the GPU (--gpu)".to_vec()),
        };
        let draft_model = Arc::new(model::load_dflash(&draft_files, target_model).map_err(String::into_bytes)?);
        let session = dflash(&draft_model, &draft_files, target_files, context).map_err(|e| e.0.into_bytes())?;
        let block = draft_model.config.dflash.block as usize;
        return Ok(Draft {
            drafter: Box::new(DflashDrafter::new(target, session, draft_model).map_err(|e| e.0.into_bytes())?),
            // llama.cpp's and Meta's engine's best on Apple silicon: 7 (a block of 8).
            tokens: tokens(7).min(block - 1),
            back_off: false,
            head: true,
        });
    }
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
    if media {
        return Err(
            b"a draft model cannot see images or audio (--draft lookup can, and Qwen4's prediction head)".to_vec(),
        );
    }
    Ok(Draft {
        drafter: Box::new(ModelDrafter::new(Arc::clone(&draft_model), threads, context).map_err(|e| e.0.into_bytes())?),
        tokens: tokens(5),
        back_off: true,
        head: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: usize = 1 << 30;

    #[test]
    fn a_named_head_counts_its_file_and_cache_and_the_rest_nothing() {
        assert_eq!(bytes("", 4096), 0); // the default: decide weighs its head
        assert_eq!(bytes("none", 4096), 0);
        assert_eq!(bytes("lookup", 4096), 0);
        assert_eq!(bytes("no/such/file.gguf", 4096), 0); // its load says why
        let head = format!("{}/../models/mtp-Qwen4-35B-A3B-Q8_0.gguf", env!("CARGO_MANIFEST_DIR"));
        if let Ok(meta) = std::fs::metadata(&head) {
            assert_eq!(bytes(&head, 4096), meta.len() as usize + HEAD_EXTRA);
        }
    }

    fn head() -> Option<Head> {
        Some(Head {
            path: "models/mtp-x.gguf".into(),
            bytes: 2 * GB,
        })
    }

    fn facts(needed: usize, memory: Option<Memory>) -> Facts {
        Facts {
            qwen4: true,
            head: head(),
            needed,
            memory,
        }
    }

    fn mem(available: usize, limit: usize) -> Option<Memory> {
        Some(Memory {
            available: available * GB,
            limit: limit * GB,
        })
    }

    #[test]
    fn an_explicit_draft_is_taken_as_given_and_none_means_none() {
        assert_eq!(decide("lookup", &facts(0, None)), Choice::Given("lookup".into()));
        assert_eq!(decide("m.gguf", &facts(0, None)), Choice::Given("m.gguf".into()));
        assert_eq!(decide("none", &facts(0, None)), Choice::Plain);
        // given even where the default would not draft (no memory to spare)
        assert_eq!(decide("lookup", &facts(20 * GB, mem(21, 30))).spec(), Some("lookup"));
    }

    #[test]
    fn the_default_is_the_head_of_a_qwen4_model() {
        assert_eq!(
            decide("", &facts(20 * GB, mem(28, 30))),
            Choice::Head("models/mtp-x.gguf".into())
        );
        assert_eq!(decide("", &facts(20 * GB, None)).spec(), Some("models/mtp-x.gguf")); // no check
        let other = Facts {
            qwen4: false,
            ..facts(0, None)
        };
        assert_eq!(decide("", &other), Choice::Plain);
        let headless = Facts {
            head: None,
            ..facts(0, None)
        };
        assert_eq!(decide("", &headless), Choice::Plain);
    }

    #[test]
    fn the_default_head_is_skipped_only_when_it_makes_the_fit_worse() {
        // 20 GB fits in 21 free; 22 does not, but fits the 30 that could be had: squeezed.
        let c = decide("", &facts(20 * GB, mem(21, 30)));
        assert_eq!(
            c,
            Choice::HeadSkippedForMemory {
                path: "models/mtp-x.gguf".into(),
                bytes: 2 * GB,
                total: 22 * GB
            }
        );
        assert_eq!(c.spec(), None);
        // From squeezed to too big.
        assert!(matches!(
            decide("", &facts(27 * GB, mem(20, 28))),
            Choice::HeadSkippedForMemory { .. }
        ));
        // Squeezed either way: the head changes nothing, so it is taken.
        assert!(matches!(decide("", &facts(22 * GB, mem(20, 30))), Choice::Head(_)));
        // Unknown memory (0, 0) counts as fitting.
        assert!(matches!(decide("", &facts(100 * GB, mem(0, 0))), Choice::Head(_)));
    }

    #[test]
    fn a_head_matches_by_vocabulary_and_residual_width() {
        let mut target = ModelConfig::new(Architecture::Qwen4, "qwen4exp".into());
        target.vocab_size = 1000;
        target.embedding_dim = 64;
        target.hc_count = 4;
        let mut head = target.clone();
        head.mtp = true;
        assert!(head_matches(&target, &head));
        let mut not_mtp = head.clone();
        not_mtp.mtp = false;
        assert!(!head_matches(&target, &not_mtp));
        let mut vocab = head.clone();
        vocab.vocab_size = 999;
        assert!(!head_matches(&target, &vocab));
        let mut width = head.clone();
        width.hc_count = 1;
        assert!(!head_matches(&target, &width));
    }
}
