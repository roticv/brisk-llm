//! The Metal backend (C++ and Objective-C++, src/metal/), reached through a
//! table of C functions the C++ `main` passes in (`MetalApi`; null in a build
//! without it): the table is passed at run time rather than linked, so this
//! library has no link-time dependency on the C++ one. The backend reads the
//! loaded model through a C++ view of it, built from `ModelView` (the
//! descriptors of every matrix and vector: format, pointer, length, shape),
//! so the GPU reads exactly the bytes the Rust model holds (loaded with
//! repack off: the file's own layout).

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use brisk_engine::engine::{Engine, HiddenSink};
use brisk_engine::model::{Floats, HcMixer, Layer, Matrix, Model};
use brisk_engine::{Error, Result, Token};

use crate::ffi::{RsBuf, RsStr};
use crate::ffi_model::{RsModelConfig, config_view};
use crate::model_files::ModelFiles;

/// An opaque C++ MetalSession (with the model view it reads).
#[repr(C)]
pub struct BriskMetal {
    _private: [u8; 0],
}

/// A view of floats.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RsFloatsView {
    pub ptr: *const f32,
    pub len: usize,
}

/// A matrix: format (WeightFormat's number), its floats (F32) or bytes, its shape.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RsMatrixView {
    pub format: u32,
    pub f32: RsFloatsView,
    pub bytes: *const u8,
    pub bytes_len: usize,
    pub rows: usize,
    pub cols: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RsMixerView {
    pub norm: RsFloatsView,
    pub down: RsMatrixView,
    pub inject: RsMatrixView,
    pub up: RsMatrixView,
}

/// A layer, field for field as the C++ `Model::Layer`.
#[repr(C)]
pub struct RsLayerView {
    pub attention_norm: RsFloatsView,
    pub conv_in: RsMatrixView,
    pub conv_out: RsMatrixView,
    pub conv_weight: RsFloatsView,
    pub ssm_qkv: RsMatrixView,
    pub ssm_gate: RsMatrixView,
    pub ssm_alpha: RsMatrixView,
    pub ssm_beta: RsMatrixView,
    pub ssm_out: RsMatrixView,
    pub ssm_a: RsFloatsView,
    pub ssm_dt_bias: RsFloatsView,
    pub ssm_conv_weight: RsFloatsView,
    pub ssm_norm: RsFloatsView,
    pub query: RsMatrixView,
    pub key: RsMatrixView,
    pub value: RsMatrixView,
    pub query_norm: RsFloatsView,
    pub key_norm: RsFloatsView,
    pub query_bias: RsFloatsView,
    pub key_bias: RsFloatsView,
    pub value_bias: RsFloatsView,
    pub attention_sub_norm: RsFloatsView,
    pub attention_post_norm: RsFloatsView,
    pub feed_forward_post_norm: RsFloatsView,
    pub attention_output: RsMatrixView,
    pub feed_forward_norm: RsFloatsView,
    pub gate: RsMatrixView,
    pub up: RsMatrixView,
    pub feed_forward_sub_norm: RsFloatsView,
    pub down: RsMatrixView,
    pub ple_gate: RsMatrixView,
    pub ple_proj: RsMatrixView,
    pub ple_post_norm: RsFloatsView,
    pub out_scale: f32,
    pub hc_attn: RsMixerView,
    pub hc_ffn: RsMixerView,
    pub index_q: RsMatrixView,
    pub index_k: RsMatrixView,
    pub index_q_norm: RsFloatsView,
    pub index_k_norm: RsFloatsView,
    pub router: RsMatrixView,
    /// `experts` matrices each.
    pub gate_exps: *const RsMatrixView,
    pub up_exps: *const RsMatrixView,
    pub down_exps: *const RsMatrixView,
    pub experts: usize,
    pub shared_gate: RsFloatsView,
    pub ngram_key: RsMatrixView,
    pub ngram_value: RsMatrixView,
    pub ngram_norm_key: RsFloatsView,
    pub ngram_norm_query: RsFloatsView,
    pub ngram_norm_conv: RsFloatsView,
    pub ngram_conv: RsFloatsView,
}

/// The model, as the C++ `Model` view is filled from it.
#[repr(C)]
pub struct RsModelView {
    pub config: RsModelConfig,
    pub token_embedding: RsMatrixView,
    pub output_projection: RsMatrixView,
    pub ple_token_embedding: RsMatrixView,
    pub ple_model_proj: RsMatrixView,
    pub ple_proj_norm: RsFloatsView,
    pub output_norm: RsFloatsView,
    pub output_hc: RsMixerView,
    pub mtp_eh_proj: RsMatrixView,
    pub mtp_enorm: RsFloatsView,
    pub mtp_hnorm: RsFloatsView,
    pub ngram_table: *const u8,
    pub ngram_table_len: usize,
    pub ngram_row_bytes: usize,
    pub layers: *const RsLayerView,
    pub layer_count: usize,
}

// Mirrored field for field in src/rust_ffi_engine.h and src/rust_ffi_model.h,
// which assert the same sizes: a field added to one side only fails the build.
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<RsModelConfig>() == 360);
    assert!(size_of::<RsMatrixView>() == 56);
    assert!(size_of::<RsMixerView>() == 184);
    assert!(size_of::<RsLayerView>() == 1968);
    assert!(size_of::<RsModelView>() == 928);
};

fn floats(f: &Floats) -> RsFloatsView {
    RsFloatsView {
        ptr: f.as_ptr(),
        len: f.len(),
    }
}

fn matrix(m: &Matrix) -> RsMatrixView {
    RsMatrixView {
        format: m.format as u32,
        f32: floats(&m.f32),
        bytes: m.bytes.as_ptr(),
        bytes_len: m.bytes.len(),
        rows: m.rows,
        cols: m.cols,
    }
}

fn mixer(m: &HcMixer) -> RsMixerView {
    RsMixerView {
        norm: floats(&m.norm),
        down: matrix(&m.down),
        inject: matrix(&m.inject),
        up: matrix(&m.up),
    }
}

/// A model's view and the arrays it points to (valid while this and the model live).
pub struct ModelView {
    pub view: RsModelView,
    _layers: Vec<RsLayerView>,
    _experts: Vec<Vec<RsMatrixView>>,
}

impl ModelView {
    pub fn of(model: &Model) -> ModelView {
        let mut experts = Vec::new();
        let layers: Vec<RsLayerView> = model
            .layers
            .iter()
            .map(|l: &Layer| {
                let gate: Vec<RsMatrixView> = l.gate_exps.iter().map(matrix).collect();
                let up: Vec<RsMatrixView> = l.up_exps.iter().map(matrix).collect();
                let down: Vec<RsMatrixView> = l.down_exps.iter().map(matrix).collect();
                let view = RsLayerView {
                    attention_norm: floats(&l.attention_norm),
                    conv_in: matrix(&l.conv_in),
                    conv_out: matrix(&l.conv_out),
                    conv_weight: floats(&l.conv_weight),
                    ssm_qkv: matrix(&l.ssm_qkv),
                    ssm_gate: matrix(&l.ssm_gate),
                    ssm_alpha: matrix(&l.ssm_alpha),
                    ssm_beta: matrix(&l.ssm_beta),
                    ssm_out: matrix(&l.ssm_out),
                    ssm_a: floats(&l.ssm_a),
                    ssm_dt_bias: floats(&l.ssm_dt_bias),
                    ssm_conv_weight: floats(&l.ssm_conv_weight),
                    ssm_norm: floats(&l.ssm_norm),
                    query: matrix(&l.query),
                    key: matrix(&l.key),
                    value: matrix(&l.value),
                    query_norm: floats(&l.query_norm),
                    key_norm: floats(&l.key_norm),
                    query_bias: floats(&l.query_bias),
                    key_bias: floats(&l.key_bias),
                    value_bias: floats(&l.value_bias),
                    attention_sub_norm: floats(&l.attention_sub_norm),
                    attention_post_norm: floats(&l.attention_post_norm),
                    feed_forward_post_norm: floats(&l.feed_forward_post_norm),
                    attention_output: matrix(&l.attention_output),
                    feed_forward_norm: floats(&l.feed_forward_norm),
                    gate: matrix(&l.gate),
                    up: matrix(&l.up),
                    feed_forward_sub_norm: floats(&l.feed_forward_sub_norm),
                    down: matrix(&l.down),
                    ple_gate: matrix(&l.ple_gate),
                    ple_proj: matrix(&l.ple_proj),
                    ple_post_norm: floats(&l.ple_post_norm),
                    out_scale: l.out_scale,
                    hc_attn: mixer(&l.hc_attn),
                    hc_ffn: mixer(&l.hc_ffn),
                    index_q: matrix(&l.index_q),
                    index_k: matrix(&l.index_k),
                    index_q_norm: floats(&l.index_q_norm),
                    index_k_norm: floats(&l.index_k_norm),
                    router: matrix(&l.router),
                    gate_exps: gate.as_ptr(),
                    up_exps: up.as_ptr(),
                    down_exps: down.as_ptr(),
                    experts: gate.len(),
                    shared_gate: floats(&l.shared_gate),
                    ngram_key: matrix(&l.ngram_key),
                    ngram_value: matrix(&l.ngram_value),
                    ngram_norm_key: floats(&l.ngram_norm_key),
                    ngram_norm_query: floats(&l.ngram_norm_query),
                    ngram_norm_conv: floats(&l.ngram_norm_conv),
                    ngram_conv: floats(&l.ngram_conv),
                };
                // The vectors' heap blocks do not move when they are moved here.
                experts.push(gate);
                experts.push(up);
                experts.push(down);
                view
            })
            .collect();
        let view = RsModelView {
            config: config_view(&model.config),
            token_embedding: matrix(&model.token_embedding),
            output_projection: matrix(&model.output_projection),
            ple_token_embedding: matrix(&model.ple_token_embedding),
            ple_model_proj: matrix(&model.ple_model_proj),
            ple_proj_norm: floats(&model.ple_proj_norm),
            output_norm: floats(&model.output_norm),
            output_hc: mixer(&model.output_hc),
            mtp_eh_proj: matrix(&model.mtp_eh_proj),
            mtp_enorm: floats(&model.mtp_enorm),
            mtp_hnorm: floats(&model.mtp_hnorm),
            ngram_table: model.ngram_table.as_ptr(),
            ngram_table_len: model.ngram_table.len(),
            ngram_row_bytes: model.ngram_row_bytes,
            layers: layers.as_ptr(),
            layer_count: layers.len(),
        };
        ModelView {
            view,
            _layers: layers,
            _experts: experts,
        }
    }
}

/// Logits as the backend returns them: valid until its next call.
#[repr(C)]
pub struct RsFloatSpan {
    pub ptr: *const f32,
    pub len: usize,
}

/// A hidden sink as the backend calls it: `ctx`, the batch's tokens, the
/// position of the first, its hidden rows (`len` floats) and the session's
/// position; false (with `err` filled) stops the eval with that error.
pub type SinkFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    tokens: *const Token,
    n: usize,
    position: usize,
    rows: *const f32,
    len: usize,
    session_position: usize,
    err: *mut RsBuf,
) -> bool;

/// The table of C++ functions, as src/rust_ffi_engine.h declares it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetalApi {
    /// A session over `model` (the view, read during the call); `shards` are
    /// the mapped files the model's weights point into.
    pub create: unsafe extern "C" fn(
        model: *const RsModelView,
        shards: *const RsStr,
        n_shards: usize,
        max_context: usize,
        out: *mut *mut BriskMetal,
        err: *mut RsBuf,
    ) -> bool,
    /// eval (or with `all`, eval_all).
    pub eval: unsafe extern "C" fn(
        session: *mut BriskMetal,
        tokens: *const Token,
        n: usize,
        all: bool,
        logits: *mut RsFloatSpan,
        err: *mut RsBuf,
    ) -> bool,
    pub eval_head: unsafe extern "C" fn(
        session: *mut BriskMetal,
        tokens: *const Token,
        n: usize,
        hidden: *const f32,
        hidden_len: usize,
        logits: bool,
        out: *mut RsFloatSpan,
        err: *mut RsBuf,
    ) -> bool,
    pub rollback: unsafe extern "C" fn(session: *mut BriskMetal, position: usize, err: *mut RsBuf) -> bool,
    pub position: unsafe extern "C" fn(session: *const BriskMetal) -> usize,
    /// A null sink removes it.
    pub set_hidden_sink: unsafe extern "C" fn(session: *mut BriskMetal, sink: Option<SinkFn>, ctx: *mut c_void),
    pub free: unsafe extern "C" fn(session: *mut BriskMetal),
}

const NO_ERROR: RsBuf = RsBuf {
    ptr: std::ptr::null_mut(),
    len: 0,
};

/// The result of a fallible C++ call: its error message taken over.
fn checked(ok: bool, err: RsBuf) -> Result<()> {
    if ok {
        return Ok(());
    }
    // SAFETY: C++ filled `err` with brisk_rs_buf_new, or left it null.
    let message = unsafe { err.into_vec() };
    Err(Error(if message.is_empty() {
        "unknown error".to_string()
    } else {
        String::from_utf8_lossy(&message).into_owned()
    }))
}

/// A Metal session, as an `Engine`.
pub struct MetalEngine {
    api: MetalApi,
    h: *mut BriskMetal,
    sink: Option<Box<HiddenSink>>,
    // What the session reads: kept alive while it lives (declared after `h`'s owner drops it: see Drop).
    _model: Arc<Model>,
    _files: Arc<ModelFiles>,
}

// SAFETY: the C++ session is used from one thread at a time (its owner's);
// it does not depend on the thread it was created on.
unsafe impl Send for MetalEngine {}

impl MetalEngine {
    pub fn new(api: MetalApi, model: &Arc<Model>, files: &Arc<ModelFiles>, max_context: usize) -> Result<MetalEngine> {
        let view = ModelView::of(model);
        let shards: Vec<RsStr> = files.shards().into_iter().map(RsStr::of).collect();
        let mut h = std::ptr::null_mut();
        let mut err = NO_ERROR;
        // SAFETY: the view and shards are readable for the call; the model and
        // files they point into outlive the session (held below).
        checked(
            unsafe { (api.create)(&view.view, shards.as_ptr(), shards.len(), max_context, &mut h, &mut err) },
            err,
        )?;
        Ok(MetalEngine {
            api,
            h,
            sink: None,
            _model: Arc::clone(model),
            _files: Arc::clone(files),
        })
    }

    fn logits<'a>(span: RsFloatSpan) -> &'a [f32] {
        if span.len == 0 {
            return &[];
        }
        // SAFETY: the session's logits, valid until its next call (the borrow of self).
        unsafe { std::slice::from_raw_parts(span.ptr, span.len) }
    }
}

/// Calls a Rust sink from the C++ session.
unsafe extern "C" fn sink_trampoline(
    ctx: *mut c_void,
    tokens: *const Token,
    n: usize,
    position: usize,
    rows: *const f32,
    len: usize,
    session_position: usize,
    err: *mut RsBuf,
) -> bool {
    // SAFETY: `ctx` is the boxed sink `set_hidden_sink` registered (alive while
    // registered); the arrays are the session's, readable during the call.
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        let sink = &mut *(ctx as *mut HiddenSink);
        let tokens = if n == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(tokens, n)
        };
        let rows = if len == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(rows, len)
        };
        sink(tokens, position, rows, session_position)
    }));
    let message = match result {
        Ok(Ok(())) => return true,
        Ok(Err(e)) => e.0,
        Err(_) => "internal error (Rust panic in a hidden sink)".to_string(),
    };
    // SAFETY: `err` is writable.
    unsafe { err.write(RsBuf::from_string(message)) };
    false
}

impl Engine for MetalEngine {
    fn eval(&mut self, tokens: &[Token]) -> Result<&[f32]> {
        let mut span = RsFloatSpan {
            ptr: std::ptr::null(),
            len: 0,
        };
        let mut err = NO_ERROR;
        // SAFETY: a live session; `tokens` readable for the call.
        checked(
            unsafe { (self.api.eval)(self.h, tokens.as_ptr(), tokens.len(), false, &mut span, &mut err) },
            err,
        )?;
        Ok(Self::logits(span))
    }

    fn eval_all(&mut self, tokens: &[Token]) -> Result<&[f32]> {
        let mut span = RsFloatSpan {
            ptr: std::ptr::null(),
            len: 0,
        };
        let mut err = NO_ERROR;
        // SAFETY: as `eval`.
        checked(
            unsafe { (self.api.eval)(self.h, tokens.as_ptr(), tokens.len(), true, &mut span, &mut err) },
            err,
        )?;
        Ok(Self::logits(span))
    }

    fn eval_head(&mut self, tokens: &[Token], hidden: &[f32], logits: bool) -> Result<&[f32]> {
        let mut span = RsFloatSpan {
            ptr: std::ptr::null(),
            len: 0,
        };
        let mut err = NO_ERROR;
        // SAFETY: as `eval`; `hidden` readable for the call.
        checked(
            unsafe {
                (self.api.eval_head)(
                    self.h,
                    tokens.as_ptr(),
                    tokens.len(),
                    hidden.as_ptr(),
                    hidden.len(),
                    logits,
                    &mut span,
                    &mut err,
                )
            },
            err,
        )?;
        Ok(Self::logits(span))
    }

    fn rollback(&mut self, position: usize) -> Result<()> {
        let mut err = NO_ERROR;
        // SAFETY: a live session.
        checked(unsafe { (self.api.rollback)(self.h, position, &mut err) }, err)
    }

    fn position(&self) -> usize {
        // SAFETY: a live session.
        unsafe { (self.api.position)(self.h) }
    }

    fn set_hidden_sink(&mut self, sink: Option<HiddenSink>) {
        match sink {
            Some(sink) => {
                let mut boxed = Box::new(sink);
                let ctx = (&mut *boxed as *mut HiddenSink).cast::<c_void>();
                // SAFETY: the box stays in self (at a stable address) while registered.
                unsafe { (self.api.set_hidden_sink)(self.h, Some(sink_trampoline), ctx) };
                self.sink = Some(boxed);
            }
            None => {
                // SAFETY: a live session; the old sink is dropped after it is unregistered.
                unsafe { (self.api.set_hidden_sink)(self.h, None, std::ptr::null_mut()) };
                self.sink = None;
            }
        }
    }
}

impl Drop for MetalEngine {
    fn drop(&mut self) {
        // SAFETY: the session came from `create` and is freed once, before the
        // model and files it reads (fields drop after this).
        unsafe { (self.api.free)(self.h) };
    }
}
