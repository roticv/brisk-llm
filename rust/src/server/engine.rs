//! The engine the server drives: a model's files, the model, its session on
//! the CPU (`brisk_engine::session`) or the GPU (the Metal backend `main`
//! passes in, `brisk-metal`), and the sampler.

use std::sync::Arc;

use brisk_engine::audio::AudioEncoder;
use brisk_engine::session::Session;
use brisk_engine::vision::{Embeddings, ImageEncoder};

use crate::memory::{KvChoice, resolve_kv};
use crate::metal::MetalBackend;
use crate::model;
use crate::model_config::KvType;
use crate::model_config::ModelConfig;
use crate::model_files::ModelFiles;
use crate::multimodal;
use crate::projector::Projector;
use crate::tokenizer::Token;

pub use brisk_engine::sampler::SamplerConfig;

/// An error message (bytes, as the server sends them).
pub type Fail = Vec<u8>;

fn fail(message: impl Into<String>) -> Fail {
    message.into().into_bytes()
}

type Backend = Box<dyn brisk_engine::engine::Engine + Send>;

/// The engine: files open, then (after `load`) the model and its session.
pub struct Engine {
    files: Arc<ModelFiles>,
    metal: Option<MetalBackend>,
    session: Option<Backend>,
    /// The vision projector, and the CPU threads and backend its encoder runs on.
    pub projector: Option<Arc<Projector>>,
    encoder: Option<Box<dyn ImageEncoder + Send>>,
    audio_encoder: Option<Box<dyn AudioEncoder + Send>>,
    threads: usize,
    gpu: bool,
    /// The logits of the last eval, as the session returned them: valid until
    /// the session's next call (cleared by `rollback`, the only other call).
    logits: (*const f32, usize),
}

// SAFETY: the session is used from one thread at a time (the server holds the
// engine under a mutex); the logits pointer is only read by that thread, into
// the session's own buffer.
unsafe impl Send for Engine {}

impl Engine {
    /// Opens the model's files.
    pub fn open(metal: Option<MetalBackend>, path: &[u8]) -> Result<Engine, Fail> {
        let files = ModelFiles::open(&String::from_utf8_lossy(path)).map_err(fail)?;
        Ok(Engine {
            files: Arc::new(files),
            metal,
            session: None,
            projector: None,
            encoder: None,
            audio_encoder: None,
            threads: 1,
            gpu: false,
            logits: (std::ptr::null(), 0),
        })
    }

    /// The bytes of the first shard (its metadata: the tokenizer's and the template's).
    pub fn gguf_bytes(&self) -> &[u8] {
        self.files.shards()[0]
    }

    /// Checks the memory, loads the weights and starts the session; returns the context it holds.
    pub fn load(&mut self, threads: usize, gpu: bool, max_context: usize, kv: KvChoice) -> Result<usize, Fail> {
        // The context a session holds: the request's, or the model's capped at 8192.
        let context_for = |c: &ModelConfig| {
            if max_context != 0 {
                max_context.min(c.context_length as usize)
            } else {
                (c.context_length as usize).min(8192)
            }
        };
        let file = self.files.gguf();
        // Refuses before the weights load when the model would not fit.
        let kv = {
            let c = model::parse_config(file).map_err(fail)?;
            let n = context_for(&c);
            resolve_kv(file, &c, gpu, n, kv, "serve").map_err(fail)?
        };
        let model = Arc::new(model::load(&self.files, !gpu).map_err(fail)?);
        let n = context_for(&model.config);
        let session: Backend = if gpu {
            match self.metal {
                Some(backend) => (backend.session)(&model, &self.files, n, kv).map_err(|e| fail(e.0))?,
                None => return Err(fail("this build has no GPU backend")),
            }
        } else {
            debug_assert_eq!(kv, KvType::F16); // resolve_kv refuses q8 on the CPU
            Box::new(Session::new(model, threads, n).map_err(|e| fail(e.0))?)
        };
        self.session = Some(session);
        self.threads = threads;
        self.gpu = gpu;
        Ok(n)
    }

    /// Pages the weights in (and locks them); returns the bytes touched.
    pub fn prefetch(&self, lock: bool) -> Result<usize, Fail> {
        Ok(self.files.prefetch(lock))
    }

    fn session(&mut self) -> &mut Backend {
        self.session.as_mut().expect("the engine is loaded")
    }

    /// Appends tokens; the logits for the next one are kept for `sample`.
    pub fn eval(&mut self, tokens: &[Token]) -> Result<(), Fail> {
        let logits = self.session().eval(tokens).map_err(|e| fail(e.0))?;
        self.logits = (logits.as_ptr(), logits.len());
        Ok(())
    }

    /// Appends a medium's rows; the logits after them are kept for `sample`.
    pub fn eval_rows(&mut self, rows: &multimodal::Rows) -> Result<(), Fail> {
        let logits = multimodal::eval_rows(&mut **self.session(), rows).map_err(fail)?;
        self.logits = (logits.as_ptr(), logits.len());
        Ok(())
    }

    /// Encodes a decoded audio clip with the projector (its encoder made on first use).
    pub fn encode_audio(&mut self, samples: &[f32]) -> Result<Embeddings, Fail> {
        let Some(p) = &self.projector else {
            return Err(fail("no projector"));
        };
        let a = p.audio.as_ref().map_err(|e| fail(e.clone()))?;
        if self.audio_encoder.is_none() {
            self.audio_encoder = Some(
                multimodal::audio_encoder_for(a, self.threads, if self.gpu { self.metal } else { None })
                    .map_err(fail)?,
            );
        }
        let encoder = self.audio_encoder.as_deref_mut().expect("made above");
        let encoded = multimodal::encode_audio(a, samples, encoder, self.threads).map_err(fail)?;
        Ok(encoded.embeddings)
    }

    /// Encodes a decoded image with the projector (its encoder made on first use).
    pub fn encode(&mut self, img: &crate::image::Rgb) -> Result<Embeddings, Fail> {
        let Some(p) = &self.projector else {
            return Err(fail("no projector"));
        };
        if self.encoder.is_none() {
            self.encoder =
                Some(multimodal::encoder_for(p, self.threads, if self.gpu { self.metal } else { None }).map_err(fail)?);
        }
        let encoder = self.encoder.as_deref_mut().expect("made above");
        let encoded = multimodal::encode(p, img, encoder).map_err(fail)?;
        Ok(encoded.embeddings)
    }

    /// Forgets everything from `position` on.
    pub fn rollback(&mut self, position: usize) -> Result<(), Fail> {
        self.logits = (std::ptr::null(), 0);
        self.session().rollback(position).map_err(|e| fail(e.0))
    }

    /// The tokens the session holds.
    pub fn position(&self) -> usize {
        self.session.as_ref().expect("the engine is loaded").position()
    }

    pub fn sampler(&self, config: &SamplerConfig) -> Result<Sampler, Fail> {
        Ok(Sampler(brisk_engine::sampler::Sampler::unsorted(*config)))
    }

    /// A token sampled from the logits of the last eval.
    pub fn sample(&self, sampler: &mut Sampler) -> Result<Token, Fail> {
        if self.logits.1 == 0 {
            return Err(fail("sample: no logits"));
        }
        // SAFETY: the session's logits from the last eval, untouched since (see the field).
        let logits = unsafe { std::slice::from_raw_parts(self.logits.0, self.logits.1) };
        Ok(sampler.0.sample(logits))
    }
}

/// Temperature, top-k, top-p and a seeded generator (`brisk_engine::sampler`).
pub struct Sampler(brisk_engine::sampler::Sampler);
