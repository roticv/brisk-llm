//! The C ABI of `model_config` (declared in src/rust_ffi_model.h).
//! `Model::parse_config` hands over the first shard's bytes and the whole
//! model's tensor index (a split model's tensors are spread over its shards,
//! and the configuration reads a few: the token embedding's shape, Phi's rope
//! factors, whether Qwen4's first block is present), then copies the result
//! into its `ModelConfig`.

use std::collections::HashMap;

use crate::ffi::{RsBuf, RsGgufTensor, RsStr, finish, guard};
use crate::gguf::Gguf;
use crate::model_config::{self, ModelConfig, Options, TensorRef};

#[repr(C)]
pub struct RsU32s {
    pub ptr: *const u32,
    pub len: usize,
}

#[repr(C)]
pub struct RsU64s {
    pub ptr: *const u64,
    pub len: usize,
}

#[repr(C)]
pub struct RsF32s {
    pub ptr: *const f32,
    pub len: usize,
}

fn u32s(v: &[u32]) -> RsU32s {
    RsU32s {
        ptr: v.as_ptr(),
        len: v.len(),
    }
}

fn u64s(v: &[u64]) -> RsU64s {
    RsU64s {
        ptr: v.as_ptr(),
        len: v.len(),
    }
}

fn f32s(v: &[f32]) -> RsF32s {
    RsF32s {
        ptr: v.as_ptr(),
        len: v.len(),
    }
}

/// `ModelConfig` field by field, the arrays borrowed from the handle.
#[repr(C)]
pub struct RsModelConfig {
    pub architecture: u32,
    pub vocab_size: u32,
    pub embedding_dim: u32,
    pub layer_count: u32,
    pub head_count: u32,
    pub kv_head_count: u32,
    pub head_dim: u32,
    pub feed_forward_dim: u32,
    pub context_length: u32,
    pub rope_base: f32,
    pub rms_epsilon: f32,
    pub rope_neox: bool,
    pub rope_factors: RsF32s,
    pub rope_factors_short: RsF32s,
    pub rope_factors_long: RsF32s,
    pub rope_original_context: u32,
    pub rope_dim: u32,
    pub rope_attn_factor: f32,
    pub sliding_window: u32,
    pub rope_base_local: f32,
    pub rope_scale: f32,
    pub embedding_scale: f32,
    pub final_softcap: f32,
    pub gelu: bool,
    pub sliding_pattern: RsStr,
    pub kv_head_counts: RsU32s,
    pub head_dim_local: u32,
    pub kv_from_start: u32,
    pub ff_dims: RsU32s,
    pub ple_dim: u32,
    pub attention_scale: f32,
    pub value_norm: bool,
    pub conv_taps: u32,
    pub no_rope_step: u32,
    pub attention_gate: bool,
    pub ssm_state: u32,
    pub ssm_k_heads: u32,
    pub ssm_v_heads: u32,
    pub ssm_inner: u32,
    pub ssm_conv: u32,
    pub ssm_sigmoid_gate: bool,
    pub hc_count: u32,
    pub hc_rank: u32,
    pub expert_count: u32,
    pub expert_used: u32,
    pub expert_ff: u32,
    pub shared_ff: u32,
    pub indexer_heads: u32,
    pub indexer_dim: u32,
    pub qsa_budget: u32,
    pub qsa_block: u32,
    pub ngram_layer: u32,
    pub ngram_size: u32,
    pub ngram_heads: u32,
    pub ngram_dim: u32,
    pub ngram_conv: u32,
    pub ngram_eos: i32,
    pub ngram_multipliers: RsU64s,
    pub ngram_offsets: RsU64s,
    pub ngram_vocab: RsU64s,
    pub mtp: bool,
    pub mtp_block: u32,
}

/// Parses and validates the configuration of `file` (the first shard's bytes),
/// looking tensors up in `tensors` (`count` entries: every shard's). With
/// `has_qsa_budget`, `qsa_budget` replaces the file's sparse-attention budget.
///
/// # Safety
/// `file` must be readable; `tensors` must point to `count` entries whose
/// names and data are readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_model_config_parse(
    file: RsStr,
    tensors: *const RsGgufTensor,
    count: usize,
    has_qsa_budget: bool,
    qsa_budget: u32,
    out: *mut *mut ModelConfig,
    err: *mut RsBuf,
) -> bool {
    let result = guard(|| {
        let gguf = Gguf::parse(unsafe { file.bytes() }).map_err(|e| e.to_string())?;
        let tensors: &[RsGgufTensor] = if count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(tensors, count) }
        };
        let index: HashMap<&[u8], &RsGgufTensor> = tensors.iter().map(|t| (unsafe { t.name.bytes() }, t)).collect();
        let lookup = |name: &str| {
            index.get(name.as_bytes()).map(|t| TensorRef {
                kind: t.kind,
                dims: t.dims[..(t.n_dims as usize).min(4)].to_vec(),
                data: unsafe { t.data.bytes() },
            })
        };
        let options = Options {
            qsa_budget: has_qsa_budget.then_some(qsa_budget),
        };
        let config = model_config::parse(&gguf, lookup, options)?;
        unsafe { out.write(Box::into_raw(Box::new(config))) };
        Ok(())
    });
    unsafe { finish(err, result) }
}

/// The configuration's fields; the arrays stay valid while the handle lives.
///
/// # Safety
/// `h` must be a live handle, `out` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_model_config_get(h: *const ModelConfig, out: *mut RsModelConfig) {
    let c = unsafe { &*h };
    unsafe {
        out.write(RsModelConfig {
            architecture: c.architecture as u32,
            vocab_size: c.vocab_size,
            embedding_dim: c.embedding_dim,
            layer_count: c.layer_count,
            head_count: c.head_count,
            kv_head_count: c.kv_head_count,
            head_dim: c.head_dim,
            feed_forward_dim: c.feed_forward_dim,
            context_length: c.context_length,
            rope_base: c.rope_base,
            rms_epsilon: c.rms_epsilon,
            rope_neox: c.rope_neox,
            rope_factors: f32s(&c.rope_factors),
            rope_factors_short: f32s(&c.rope_factors_short),
            rope_factors_long: f32s(&c.rope_factors_long),
            rope_original_context: c.rope_original_context,
            rope_dim: c.rope_dim,
            rope_attn_factor: c.rope_attn_factor,
            sliding_window: c.sliding_window,
            rope_base_local: c.rope_base_local,
            rope_scale: c.rope_scale,
            embedding_scale: c.embedding_scale,
            final_softcap: c.final_softcap,
            gelu: c.gelu,
            sliding_pattern: RsStr::of(&c.sliding_pattern),
            kv_head_counts: u32s(&c.kv_head_counts),
            head_dim_local: c.head_dim_local,
            kv_from_start: c.kv_from_start,
            ff_dims: u32s(&c.ff_dims),
            ple_dim: c.ple_dim,
            attention_scale: c.attention_scale,
            value_norm: c.value_norm,
            conv_taps: c.conv_taps,
            no_rope_step: c.no_rope_step,
            attention_gate: c.attention_gate,
            ssm_state: c.ssm_state,
            ssm_k_heads: c.ssm_k_heads,
            ssm_v_heads: c.ssm_v_heads,
            ssm_inner: c.ssm_inner,
            ssm_conv: c.ssm_conv,
            ssm_sigmoid_gate: c.ssm_sigmoid_gate,
            hc_count: c.hc_count,
            hc_rank: c.hc_rank,
            expert_count: c.expert_count,
            expert_used: c.expert_used,
            expert_ff: c.expert_ff,
            shared_ff: c.shared_ff,
            indexer_heads: c.indexer_heads,
            indexer_dim: c.indexer_dim,
            qsa_budget: c.qsa_budget,
            qsa_block: c.qsa_block,
            ngram_layer: c.ngram_layer,
            ngram_size: c.ngram_size,
            ngram_heads: c.ngram_heads,
            ngram_dim: c.ngram_dim,
            ngram_conv: c.ngram_conv,
            ngram_eos: c.ngram_eos,
            ngram_multipliers: u64s(&c.ngram_multipliers),
            ngram_offsets: u64s(&c.ngram_offsets),
            ngram_vocab: u64s(&c.ngram_vocab),
            mtp: c.mtp,
            mtp_block: c.mtp_block,
        })
    };
}

/// # Safety
/// `h` must be null or come from `brisk_rs_model_config_parse` and not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_model_config_free(h: *mut ModelConfig) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}
