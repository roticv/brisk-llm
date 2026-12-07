//! The C++ engine (src/engine_ffi.cpp): a model's files, the model, its
//! session on the CPU or the GPU, and the C++ sampler (so that seeded sampling
//! stays what it was). C++ passes its functions in as a table
//! (`BriskEngineApi` in src/rust_ffi_server.h); each catches what the engine
//! throws and returns its message.

use crate::ffi::{RsBuf, RsStr};
use crate::tokenizer::Token;

/// Opaque C++ objects.
#[repr(C)]
pub struct BriskEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct BriskSampler {
    _private: [u8; 0],
}

/// The table of C++ functions, as src/rust_ffi_server.h declares it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EngineApi {
    pub open: unsafe extern "C" fn(RsStr, *mut *mut BriskEngine, *mut RsBuf) -> bool,
    pub gguf_bytes: unsafe extern "C" fn(*const BriskEngine) -> RsStr,
    pub load: unsafe extern "C" fn(*mut BriskEngine, usize, bool, usize, *mut usize, *mut RsBuf) -> bool,
    pub prefetch: unsafe extern "C" fn(*const BriskEngine, bool, *mut usize, *mut RsBuf) -> bool,
    pub eval: unsafe extern "C" fn(*mut BriskEngine, *const Token, usize, *mut RsBuf) -> bool,
    pub rollback: unsafe extern "C" fn(*mut BriskEngine, usize, *mut RsBuf) -> bool,
    pub position: unsafe extern "C" fn(*const BriskEngine) -> usize,
    pub free: unsafe extern "C" fn(*mut BriskEngine),
    pub sampler_new: unsafe extern "C" fn(f32, u32, f32, u64, *mut *mut BriskSampler, *mut RsBuf) -> bool,
    pub sample: unsafe extern "C" fn(*mut BriskSampler, *const BriskEngine, *mut Token, *mut RsBuf) -> bool,
    pub sampler_free: unsafe extern "C" fn(*mut BriskSampler),
}

/// An error message from C++ (bytes, as `what()` gave them).
pub type Fail = Vec<u8>;

const NO_ERROR: RsBuf = RsBuf {
    ptr: std::ptr::null_mut(),
    len: 0,
};

/// The result of a fallible C++ call: its error message taken over.
fn checked(ok: bool, err: RsBuf) -> Result<(), Fail> {
    if ok {
        return Ok(());
    }
    // SAFETY: C++ filled `err` with brisk_rs_buf_new, or left it null.
    let message = unsafe { err.into_vec() };
    Err(if message.is_empty() {
        b"unknown error".to_vec()
    } else {
        message
    })
}

/// SamplerConfig (src/sampler.h).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub seed: u64,
}

/// The engine: files open, then (after `load`) the model and its session.
pub struct Engine {
    api: EngineApi,
    h: *mut BriskEngine,
    loaded: bool,
}

// SAFETY: the C++ engine is used from one thread at a time (the server holds it
// under a mutex); it does not depend on the thread it was created on.
unsafe impl Send for Engine {}

impl Engine {
    /// Opens the model's files (C++ ModelFiles).
    pub fn open(api: EngineApi, path: &[u8]) -> Result<Engine, Fail> {
        let mut h = std::ptr::null_mut();
        let mut err = NO_ERROR;
        // SAFETY: the table's functions take these arguments; `path` outlives the call.
        checked(unsafe { (api.open)(RsStr::of(path), &mut h, &mut err) }, err)?;
        Ok(Engine { api, h, loaded: false })
    }

    /// The bytes of the first shard (its metadata: the tokenizer's and the template's).
    pub fn gguf_bytes(&self) -> &[u8] {
        // SAFETY: the files stay mapped while the engine lives.
        unsafe { (self.api.gguf_bytes)(self.h).bytes() }
    }

    /// Checks the memory, loads the weights and starts the session; returns the context it holds.
    pub fn load(&mut self, threads: usize, gpu: bool, max_context: usize) -> Result<usize, Fail> {
        let mut context = 0;
        let mut err = NO_ERROR;
        // SAFETY: a live handle.
        checked(
            unsafe { (self.api.load)(self.h, threads, gpu, max_context, &mut context, &mut err) },
            err,
        )?;
        self.loaded = true;
        Ok(context)
    }

    /// Pages the weights in (and locks them); returns the bytes touched.
    pub fn prefetch(&self, lock: bool) -> Result<usize, Fail> {
        let mut bytes = 0;
        let mut err = NO_ERROR;
        // SAFETY: a live handle.
        checked(unsafe { (self.api.prefetch)(self.h, lock, &mut bytes, &mut err) }, err)?;
        Ok(bytes)
    }

    /// Appends tokens; the logits for the next one are kept for `sample`.
    pub fn eval(&mut self, tokens: &[Token]) -> Result<(), Fail> {
        assert!(self.loaded, "eval before load");
        let mut err = NO_ERROR;
        // SAFETY: a loaded handle; `tokens` is readable for the call.
        checked(
            unsafe { (self.api.eval)(self.h, tokens.as_ptr(), tokens.len(), &mut err) },
            err,
        )
    }

    /// Forgets everything from `position` on.
    pub fn rollback(&mut self, position: usize) -> Result<(), Fail> {
        assert!(self.loaded, "rollback before load");
        let mut err = NO_ERROR;
        // SAFETY: a loaded handle.
        checked(unsafe { (self.api.rollback)(self.h, position, &mut err) }, err)
    }

    /// The tokens the session holds.
    pub fn position(&self) -> usize {
        assert!(self.loaded, "position before load");
        // SAFETY: a loaded handle.
        unsafe { (self.api.position)(self.h) }
    }

    pub fn sampler(&self, config: &SamplerConfig) -> Result<Sampler, Fail> {
        let mut h = std::ptr::null_mut();
        let mut err = NO_ERROR;
        // SAFETY: the table's function; it allocates the sampler.
        checked(
            unsafe {
                (self.api.sampler_new)(
                    config.temperature,
                    config.top_k,
                    config.top_p,
                    config.seed,
                    &mut h,
                    &mut err,
                )
            },
            err,
        )?;
        Ok(Sampler { api: self.api, h })
    }

    /// A token sampled from the logits of the last eval.
    pub fn sample(&self, sampler: &mut Sampler) -> Result<Token, Fail> {
        assert!(self.loaded, "sample before load");
        let mut token = 0;
        let mut err = NO_ERROR;
        // SAFETY: live handles.
        checked(
            unsafe { (self.api.sample)(sampler.h, self.h, &mut token, &mut err) },
            err,
        )?;
        Ok(token)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: the handle came from `open` and is freed once.
        unsafe { (self.api.free)(self.h) };
    }
}

/// The C++ Sampler (temperature, top-k, top-p, its own seeded generator).
pub struct Sampler {
    api: EngineApi,
    h: *mut BriskSampler,
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: the handle came from `sampler_new` and is freed once.
        unsafe { (self.api.sampler_free)(self.h) };
    }
}
