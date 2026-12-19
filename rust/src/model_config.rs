//! A model's configuration from its GGUF metadata (`brisk_engine`'s
//! `ModelConfig`), then checked against everything the engine assumes of it.
//!
//! The file comes from the internet: its numbers size the engine's
//! allocations and drive its indexing (rust/engine: the CPU session, `memory`,
//! speculative decoding; rust/metal on the GPU). The
//! tensors are checked against the shapes the configuration implies when they
//! load, but nothing there makes the configuration itself sane, so `validate`
//! does: every value the engine relies on is in range and consistent, and every
//! product it computes fits in 64 bits, or the file gets a clean error.
//!
//! The parsing mirrors the C++ parser it replaced, check for check and message
//! for message (they are prefixed "model: " as the C++ `fail` did); `validate`
//! adds the invariants that parser left unchecked.

use crate::gguf::{Array, Gguf, Type, Value};

pub use brisk_engine::config::{Architecture, KvType, MAX_HEADS_PER_KV, MAX_SSM_STATE, ModelConfig};

/// Experts per token, at most (model_qwen4.cpp `kMaxExpertsUsed`).
pub const MAX_EXPERTS_USED: u32 = 32;
/// Inkling 2's cache slots (physical layers plus the loop's later passes), at
/// most: llama.cpp's LLAMA_MAX_LAYERS.
pub const MAX_INKLING_SLOTS: u32 = 512;
/// Inkling 2's relative-position features per head [16], and short-convolution taps [4] (llama.cpp's bound).
pub const MAX_REL_LENGTH: u32 = 1 << 10;
pub const MAX_CONV_TAPS: u32 = 64;
/// Qwen4's rotary width, at most: qsa_select rotates the pooled keys through a
/// `float rope[512]` on the stack.
pub const MAX_QWEN4_ROPE_DIM: u32 = 512;

// Upper bounds on the values that size memory. The memory estimate
// (src/memory.cpp) and the sessions' scratch multiply them (a cache layer is
// kv heads x head size x context x 2 bytes x 2, the scores are batch x heads x
// context floats, and so on); with these bounds every such product, summed over
// the layers, stays below 2^60, so no size_t computation wraps and the memory
// check sees the true size. Each is far above the largest real model (in
// brackets, from models/: Qwen4-35B-A3B, Gemma 4 12B, Mistral 7B, ...) and the
// largest published ones of the supported families.
/// [4096, Mistral 7B; Llama 3 405B has 16384]
pub const MAX_EMBEDDING_DIM: u32 = 1 << 16;
/// [48, Gemma 4 12B; Llama 3 405B has 126]
pub const MAX_LAYERS: u32 = 1 << 10;
/// [32, Mistral 7B and LFM2; Llama 3 405B has 128]
pub const MAX_HEADS: u32 = 1 << 10;
/// [512, Gemma 4's global layers]
pub const MAX_HEAD_DIM: u32 = 1 << 10;
/// [15360, Gemma 4 12B; Llama 3 405B has 53248]
pub const MAX_FEED_FORWARD_DIM: u32 = 1 << 20;
/// [1048576, Qwen4-35B-A3B]; sessions hold far less (the memory check bounds it), but the
/// estimate's products are taken over it.
pub const MAX_CONTEXT: u32 = 1 << 24;
/// The token embedding's row count must fit an int32 token id (the C++ `Token`).
pub const MAX_VOCAB: u64 = 0x7FFF_FFFF;
/// [256, Gemma 4 E2B/E4B]
pub const MAX_PLE_DIM: u32 = 1 << 14;
/// [32 value heads, Qwen4]
pub const MAX_SSM_HEADS: u32 = 1 << 10;
/// [256, Qwen4]
pub const MAX_EXPERTS: u32 = 1 << 12;
/// [512, Qwen4's expert and shared widths]
pub const MAX_EXPERT_FF: u32 = 1 << 20;
/// [256, Qwen4]
pub const MAX_HC_RANK: u32 = 1 << 14;
/// [4 heads of 128, Qwen4]
pub const MAX_INDEXER_HEADS: u32 = 1 << 10;
pub const MAX_INDEXER_DIM: u32 = 1 << 10;
/// [Qwen4's compress ratio]; a block is pooled from this many cached keys.
pub const MAX_QSA_BLOCK: u32 = 1 << 16;
/// [160003584 table rows, Qwen4]; an n-gram head's last row (offset + rows).
pub const MAX_NGRAM_ROWS: u64 = 1 << 40;

/// A tensor's entry as the configuration needs it: its type, shape and bytes.
/// For a split model it may come from any shard, so the caller supplies it.
#[derive(Debug, Clone)]
pub struct TensorRef<'a> {
    pub kind: u32,
    pub dims: Vec<u64>,
    pub data: &'a [u8],
}

impl TensorRef<'_> {
    fn n_elements(&self) -> Option<u64> {
        self.dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d))
    }
}

/// Settings from outside the file.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// BRISK_QSA_BUDGET (testing): a smaller sparse-attention budget, so the
    /// sparse selection engages within a short text.
    pub qsa_budget: Option<u32>,
}

type Result<T> = std::result::Result<T, String>;

fn fail<T>(what: impl AsRef<str>) -> Result<T> {
    Err(format!("model: {}", what.as_ref()))
}

/// The multi-section RoPE's sections (up to four; zeros when the key is
/// missing), each at most the rotary width.
fn rope_sections<'a, F: Fn(&str) -> Option<TensorRef<'a>>>(meta: &Meta<'_, 'a, F>, key: &str) -> Result<[u32; 4]> {
    let mut out = [0u32; 4];
    if meta.array(key).is_none() {
        return Ok(out);
    }
    let values = meta.integers(key)?;
    if values.len() > 4 {
        return fail(format!("'{key}' has more than four sections"));
    }
    for (o, &v) in out.iter_mut().zip(&values) {
        if v > u64::from(MAX_HEAD_DIM) {
            return fail(format!("'{key}' has a section wider than a head"));
        }
        *o = v as u32;
    }
    Ok(out)
}

const ELEMENT_TYPE_MISMATCH: &str = "gguf: array element type mismatch";

/// The metadata and tensor lookups, as the C++ parser read them: a value of
/// exactly the asked type, or nothing.
struct Meta<'g, 'a, F> {
    file: &'g Gguf<'a>,
    tensor: F,
}

impl<'a, F: Fn(&str) -> Option<TensorRef<'a>>> Meta<'_, 'a, F> {
    fn u32(&self, key: &str) -> Option<u32> {
        self.file.get_u32(key)
    }

    fn f32(&self, key: &str) -> Option<f32> {
        match self.file.get(key) {
            Some(Value::F32(v)) => Some(v),
            _ => None,
        }
    }

    fn array(&self, key: &str) -> Option<Array<'a>> {
        self.file.get_array(key)
    }

    fn require_u32(&self, key: &str) -> Result<u32> {
        match self.u32(key) {
            Some(v) => Ok(v),
            None => fail(format!("missing metadata '{key}'")),
        }
    }

    fn require_f32(&self, key: &str) -> Result<f32> {
        match self.f32(key) {
            Some(v) => Ok(v),
            None => fail(format!("missing metadata '{key}'")),
        }
    }

    /// An integer array of any width, as unsigned 64-bit values.
    fn integers(&self, key: &str) -> Result<Vec<u64>> {
        let Some(a) = self.array(key) else {
            return fail(format!("missing metadata '{key}'"));
        };
        let negative = || fail(format!("negative value in '{key}'"));
        let mismatch = |_| ELEMENT_TYPE_MISMATCH.to_string();
        let mut out = Vec::new();
        match a.elem_type {
            Type::U64 => return a.values::<u64>().map_err(mismatch),
            Type::I64 => {
                for v in a.values::<i64>().map_err(mismatch)? {
                    if v < 0 {
                        return negative();
                    }
                    out.push(v as u64);
                }
            }
            Type::U32 => out.extend(a.values::<u32>().map_err(mismatch)?.into_iter().map(u64::from)),
            Type::I32 => {
                for v in a.values::<i32>().map_err(mismatch)? {
                    if v < 0 {
                        return negative();
                    }
                    out.push(v as u64);
                }
            }
            Type::U8 => out.extend(a.values::<u8>().map_err(mismatch)?.into_iter().map(u64::from)),
            Type::Bool => out.extend(a.data.iter().take(a.count as usize).map(|&b| u64::from(b != 0))),
            _ => return fail(format!("'{key}' is not an integer array")),
        }
        Ok(out)
    }

    /// A float32 tensor of `count` elements (the rope factors).
    fn f32_tensor(&self, name: &str, count: u32) -> Result<Vec<f32>> {
        let Some(t) = (self.tensor)(name) else {
            return fail(format!("missing tensor '{name}'"));
        };
        if t.kind != 0 || t.n_elements() != Some(u64::from(count)) || t.data.len() as u64 != 4 * u64::from(count) {
            return fail(format!("tensor '{name}' is not float32 of the expected size"));
        }
        Ok(t.data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
            .collect())
    }
}

/// The layer count's bound, checked as soon as it is read: the per-layer arrays
/// and loops of the parsing (and the engine's per-layer vectors) are that long.
fn layer_bound(prefix: &str, layers: u32) -> Result<()> {
    if layers > MAX_LAYERS {
        return fail(format!(
            "{prefix}block_count: {layers} is more than the supported {MAX_LAYERS}"
        ));
    }
    Ok(())
}

/// u32 values of an array that holds I32 (cast, as the C++ did) or U32.
fn u32_or_i32_values(a: &Array) -> Result<Vec<u32>> {
    if a.elem_type == Type::I32 {
        return Ok(a
            .values::<i32>()
            .map_err(|_| ELEMENT_TYPE_MISMATCH)?
            .into_iter()
            .map(|v| v as u32)
            .collect());
    }
    a.values::<u32>().map_err(|_| ELEMENT_TYPE_MISMATCH.to_string())
}

pub fn architecture_of(file: &Gguf) -> Result<(Architecture, String)> {
    let name = file.get_str("general.architecture");
    let architecture = match name {
        Some(b"qwen3") => Architecture::Qwen3,
        Some(b"qwen2") => Architecture::Qwen2,
        Some(b"llama") => Architecture::Llama,
        Some(b"gemma3") => Architecture::Gemma3,
        Some(b"gemma4") => Architecture::Gemma4,
        Some(b"bitnet") | Some(b"bitnet-b1.58") => Architecture::BitNet,
        Some(b"phi3") => Architecture::Phi3,
        Some(b"lfm2") => Architecture::LFM2,
        Some(b"smollm3") => Architecture::SmolLM3,
        Some(b"qwen35") => Architecture::Qwen35,
        Some(b"qwen4exp") => Architecture::Qwen4,
        Some(b"inkling2_loop") => Architecture::Inkling2,
        Some(b"muse-glimmer") => Architecture::Glimmer,
        Some(b"dflash") => Architecture::DFlash,
        _ => {
            let shown = name.map_or_else(|| "(none)".to_string(), |n| String::from_utf8_lossy(n).into_owned());
            return fail(format!(
                "unsupported architecture '{shown}'; qwen3, qwen2, llama, gemma3, gemma4, bitnet, phi3, lfm2, smollm3, \
                 qwen35, qwen4exp, inkling2_loop and muse-glimmer are supported"
            ));
        }
    };
    let name = String::from_utf8_lossy(name.expect("matched a name")).into_owned();
    Ok((architecture, name))
}

/// The configuration of `file` (a split model's first shard: it carries all
/// the metadata), checked by `validate`. `tensor` looks a tensor up by name in
/// the whole model (any shard).
pub fn parse<'a>(
    file: &Gguf<'a>,
    tensor: impl Fn(&str) -> Option<TensorRef<'a>>,
    options: Options,
) -> Result<ModelConfig> {
    let meta = Meta { file, tensor };
    let (architecture, name) = architecture_of(file)?;
    let config = if architecture == Architecture::Qwen4 {
        parse_qwen4(&meta, options)?
    } else if architecture == Architecture::Inkling2 {
        parse_inkling2(&meta)?
    } else if architecture == Architecture::DFlash {
        parse_dflash(&meta)?
    } else {
        parse_general(&meta, architecture, format!("{name}."))?
    };
    config.validate()?;
    Ok(config)
}

/// `parse` with the file's own tensors (a single-file model).
pub fn parse_file(file: &Gguf, options: Options) -> Result<ModelConfig> {
    parse(file, |name| tensor_of(file, name), options)
}

/// A tensor of a parsed file, as `parse` takes it.
pub fn tensor_of<'a>(file: &Gguf<'a>, name: &str) -> Option<TensorRef<'a>> {
    file.tensor(name).map(|t| TensorRef {
        kind: t.kind,
        dims: t.dims.clone(),
        data: t.data,
    })
}

fn parse_general<'a, F: Fn(&str) -> Option<TensorRef<'a>>>(
    meta: &Meta<'_, 'a, F>,
    architecture: Architecture,
    prefix: String,
) -> Result<ModelConfig> {
    use Architecture::*;
    let p = prefix.as_str();
    let key = |k: &str| format!("{p}{k}");
    let mut c = ModelConfig::new(architecture, prefix.clone());
    c.rope_neox = architecture != Llama && architecture != SmolLM3 && architecture != Glimmer;
    if architecture == SmolLM3 {
        c.no_rope_step = 4; // llama.cpp's n_no_rope_layer_step
    }
    let gemma = architecture == Gemma3 || architecture == Gemma4;
    if gemma {
        c.sliding_window = meta.u32(&key("attention.sliding_window")).unwrap_or(0);
        c.rope_base_local = meta.f32(&key("rope.freq_base_swa")).unwrap_or(10000.0);
        c.rope_scale = 1.0 / meta.f32(&key("rope.scaling.factor")).unwrap_or(1.0);
        c.final_softcap = meta.f32(&key("final_logit_softcapping")).unwrap_or(0.0);
        c.gelu = true;
    }
    if architecture == Phi3 {
        c.rope_dim = meta.u32(&key("rope.dimension_count")).unwrap_or(0);
        c.rope_attn_factor = meta.f32(&key("rope.scaling.attn_factor")).unwrap_or(1.0);
        c.rope_original_context = meta.u32(&key("rope.scaling.original_context_length")).unwrap_or(0);
        if (meta.tensor)("rope_factors_short.weight").is_some() {
            c.rope_factors_short = meta.f32_tensor("rope_factors_short.weight", c.rope_dim / 2)?;
            c.rope_factors_long = meta.f32_tensor("rope_factors_long.weight", c.rope_dim / 2)?;
            c.rope_factors = c.rope_factors_short.clone(); // a session with a longer context swaps in the long ones
        }
    }
    if architecture == Glimmer {
        // llama.cpp's muse-glimmer.cpp: sliding-window layers with RoPE, every 4th
        // global without it; an attention output gate of its own projection;
        // RMS-normed embeddings; post-norms at 1e-8; logits scaled, then soft-capped.
        c.sliding_window = meta.require_u32(&key("attention.sliding_window"))?;
        c.rope_base_local = meta
            .f32(&key("rope.freq_base_swa"))
            .unwrap_or(meta.require_f32(&key("rope.freq_base"))?);
        c.final_softcap = meta.f32(&key("final_logit_softcapping")).unwrap_or(0.0);
        c.logit_scale = meta.require_f32(&key("logit_scale"))?;
        c.gate_proj = true;
        c.embedding_norm = true;
        c.post_norm_epsilon = 1e-8;
        c.no_rope_step = 4;
    }
    let mut shared = 0;
    if architecture == Gemma4 || architecture == Glimmer {
        if let Some(pattern) = meta.array(&key("attention.sliding_window_pattern")) {
            if pattern.elem_type != Type::Bool {
                return fail("sliding_window_pattern is not a bool array");
            }
            c.sliding_pattern = pattern
                .data
                .iter()
                .take(pattern.count as usize)
                .map(|&b| u8::from(b != 0))
                .collect();
        }
    }
    if architecture == Gemma4 {
        c.head_dim_local = meta.u32(&key("attention.key_length_swa")).unwrap_or(0);
        shared = meta.u32(&key("attention.shared_kv_layers")).unwrap_or(0);
        c.ple_dim = meta.u32(&key("embedding_length_per_layer_input")).unwrap_or(0);
        c.attention_scale = 1.0;
        c.value_norm = true;
        if let Some(ff) = meta.array(&key("feed_forward_length")) {
            let widths = if ff.elem_type == Type::I32 {
                ff.values::<i32>().map_err(|_| ELEMENT_TYPE_MISMATCH)?
            } else {
                Vec::new()
            };
            if widths.is_empty() {
                c.ff_dims = ff.values::<u32>().map_err(|_| ELEMENT_TYPE_MISMATCH)?;
            } else {
                for w in widths {
                    if w <= 0 {
                        return fail("non-positive feed-forward width");
                    }
                    c.ff_dims.push(w as u32);
                }
            }
        }
    }

    c.embedding_dim = meta.require_u32(&key("embedding_length"))?;
    c.layer_count = meta.require_u32(&key("block_count"))?;
    // Bounded at once: the per-layer arrays below are as long as this.
    layer_bound(p, c.layer_count)?;
    if architecture == Glimmer {
        // RoPE on the sliding layers only (llama.cpp's rope_pattern = is_swa), as no_rope_step 4 gives.
        let expected: Vec<u8> = (0..c.layer_count).map(|l| u8::from((l + 1) % 4 != 0)).collect();
        if c.sliding_pattern != expected {
            return fail("muse-glimmer: unsupported sliding window pattern (every 4th layer global is supported)");
        }
    }
    if architecture == Gemma4 {
        if shared != 0 {
            if u64::from(shared) + 2 > u64::from(c.layer_count) {
                return fail("more shared K/V layers than layers");
            }
            c.kv_from_start = c.layer_count - shared;
        }
        if !c.sliding_pattern.is_empty() && c.sliding_pattern.len() != c.layer_count as usize {
            return fail("sliding window pattern length");
        }
        if !c.ff_dims.is_empty() && c.ff_dims.len() != c.layer_count as usize {
            return fail("feed_forward_length array length");
        }
        // The mixture-of-experts variant (26B-A4B): every layer's FFN is the dense MLP
        // (a shared expert) beside `expert_used` of `expert_count` routed experts.
        if meta.u32(&key("expert_count")).is_some() {
            c.expert_count = meta.require_u32(&key("expert_count"))?;
            c.expert_used = meta.require_u32(&key("expert_used_count"))?;
            c.expert_ff = meta.require_u32(&key("expert_feed_forward_length"))?;
            if c.expert_count == 0
                || c.expert_used == 0
                || c.expert_used > c.expert_count
                || c.expert_used > MAX_EXPERTS_USED
                || c.expert_ff == 0
            {
                return fail("gemma4: unsupported expert shape");
            }
        }
    }
    c.head_count = meta.require_u32(&key("attention.head_count"))?;
    if let Some(kv) = meta.array(&key("attention.head_count_kv")) {
        // per layer (Gemma 4 12B, LFM2)
        c.kv_head_counts = u32_or_i32_values(&kv)?;
        if c.kv_head_counts.len() != c.layer_count as usize {
            return fail("head_count_kv array length");
        }
        c.kv_head_count = c.kv_head_counts.iter().copied().max().unwrap_or(0);
    } else {
        c.kv_head_count = meta.require_u32(&key("attention.head_count_kv"))?;
    }
    c.feed_forward_dim = match c.ff_dims.iter().copied().max() {
        Some(widest) => widest,
        None => meta.require_u32(&key("feed_forward_length"))?,
    };
    c.context_length = meta.require_u32(&key("context_length"))?;
    c.rope_base = meta.require_f32(&key("rope.freq_base"))?;
    c.rms_epsilon = meta.require_f32(&key("attention.layer_norm_rms_epsilon"))?;

    if c.embedding_dim == 0
        || c.layer_count == 0
        || c.head_count == 0
        || c.kv_head_count == 0
        || c.feed_forward_dim == 0
        || c.context_length == 0
    {
        return fail("a model dimension is zero");
    }
    if architecture == LFM2 {
        c.conv_taps = meta.u32(&key("shortconv.l_cache")).unwrap_or(0);
        if !(2..=8).contains(&c.conv_taps) {
            return fail("unsupported short-convolution width");
        }
    }
    if architecture == Qwen35 {
        let interval = meta.u32(&key("full_attention_interval")).unwrap_or(0);
        if interval == 0 {
            return fail("qwen35: full_attention_interval is missing");
        }
        c.ssm_state = meta.require_u32(&key("ssm.state_size"))?;
        c.ssm_k_heads = meta.require_u32(&key("ssm.group_count"))?;
        c.ssm_v_heads = meta.require_u32(&key("ssm.time_step_rank"))?;
        c.ssm_inner = meta.require_u32(&key("ssm.inner_size"))?;
        c.ssm_conv = meta.require_u32(&key("ssm.conv_kernel"))?;
        if c.ssm_v_heads == 0
            || c.ssm_inner % c.ssm_v_heads != 0
            || c.ssm_v_dim() != c.ssm_state
            || c.ssm_k_heads != c.ssm_v_heads
            || !(2..=8).contains(&c.ssm_conv)
        {
            return fail(
                "qwen35: unsupported DeltaNet shape (equal key and value heads of state_size values are supported)",
            );
        }
        if c.kv_head_counts.is_empty() {
            c.kv_head_counts = (0..c.layer_count)
                .map(|l| if (l + 1) % interval == 0 { c.kv_head_count } else { 0 })
                .collect();
        }
        c.attention_gate = true;
        c.rope_dim = meta.u32(&key("rope.dimension_count")).unwrap_or(0);
        c.rope_sections = rope_sections(meta, &key("rope.dimension_sections"))?;
    }
    for l in 0..c.layer_count as usize {
        let kv = c.kv_head_count_of(l);
        if kv == 0 && (architecture == LFM2 || architecture == Qwen35) {
            continue; // a convolution or recurrent layer
        }
        if kv == 0 || c.head_count % kv != 0 {
            return fail("head_count is not a multiple of head_count_kv");
        }
        if c.head_count / kv > MAX_HEADS_PER_KV {
            return fail("more than 16 query heads per key/value head is not supported");
        }
    }

    // Qwen3 sets the head size explicitly; it is not always embedding_dim / head_count.
    c.head_dim = meta
        .u32(&key("attention.key_length"))
        .unwrap_or(c.embedding_dim / c.head_count);
    if c.head_dim == 0 || c.head_dim % 32 != 0 {
        return fail("head size must be a non-zero multiple of 32");
    }
    if gemma {
        c.embedding_scale = (c.embedding_dim as f32).sqrt();
    }
    if c.head_dim_local != 0 && (c.head_dim_local % 32 != 0 || c.head_dim_local > c.head_dim) {
        return fail("the sliding layers' head size must be a multiple of 32 no larger than the global one");
    }
    if meta.u32(&key("attention.value_length")).unwrap_or(c.head_dim) != c.head_dim {
        return fail("key and value head sizes differ");
    }

    let embedding = (meta.tensor)("token_embd.weight");
    let Some(embedding) = embedding.filter(|e| e.dims.len() == 2 && e.dims[0] == u64::from(c.embedding_dim)) else {
        return fail("missing or misshapen token_embd.weight");
    };
    if embedding.dims[1] == 0 || embedding.dims[1] > MAX_VOCAB {
        return fail("invalid vocabulary size");
    }
    c.vocab_size = embedding.dims[1] as u32;
    Ok(c)
}

fn parse_qwen4<'a, F: Fn(&str) -> Option<TensorRef<'a>>>(
    meta: &Meta<'_, 'a, F>,
    options: Options,
) -> Result<ModelConfig> {
    let key = |k: &str| format!("qwen4exp.{k}");
    let mut c = ModelConfig::new(Architecture::Qwen4, "qwen4exp.".to_string());
    c.embedding_dim = meta.require_u32(&key("embedding_length"))?;
    c.layer_count = meta.require_u32(&key("block_count"))?;
    layer_bound("qwen4exp.", c.layer_count)?;
    // A multi-token prediction head comes as a file of its own whose block count
    // includes the trunk's layers but whose tensors are the head's block alone.
    let nextn = meta.u32(&key("nextn_predict_layers")).unwrap_or(0);
    if nextn > c.layer_count {
        return fail("qwen4: more prediction-head layers than blocks");
    }
    c.layer_count -= nextn; // the trunk's layers
    if nextn != 0 && (meta.tensor)("blk.0.hc_attn_norm.weight").is_none() {
        if nextn != 1 {
            return fail("qwen4: one prediction-head layer is supported");
        }
        c.mtp = true;
        c.mtp_block = c.layer_count;
        c.layer_count = 1;
    }
    // The file's index of layer l (the head's block for a head).
    let mtp_block = if c.mtp { u64::from(c.mtp_block) } else { 0 };
    let block_of = |l: u64| mtp_block + l;
    c.head_count = meta.require_u32(&key("attention.head_count"))?;
    c.kv_head_count = meta.require_u32(&key("attention.head_count_kv"))?;
    c.head_dim = meta.require_u32(&key("attention.key_length"))?;
    if meta.u32(&key("attention.value_length")).unwrap_or(c.head_dim) != c.head_dim {
        return fail("qwen4: key and value head sizes differ");
    }
    c.context_length = meta.require_u32(&key("context_length"))?;
    c.rope_base = meta.require_f32(&key("rope.freq_base"))?;
    c.rms_epsilon = meta.require_f32(&key("attention.layer_norm_rms_epsilon"))?;
    // The file's interleaved multi-section RoPE reduces to NeoX RoPE for text (all sections see the same position).
    c.rope_dim = meta.require_u32(&key("rope.dimension_count"))?;
    c.rope_sections = rope_sections(meta, &key("rope.dimension_sections"))?;
    c.rope_neox = true;
    c.attention_gate = true;
    c.ssm_sigmoid_gate = true;
    if c.embedding_dim == 0 || c.layer_count == 0 || c.head_count == 0 || c.kv_head_count == 0 || c.context_length == 0
    {
        return fail("qwen4: a model dimension is zero");
    }
    if c.head_dim == 0 || c.head_dim % 32 != 0 || c.rope_dim == 0 || c.rope_dim > c.head_dim || c.rope_dim % 2 != 0 {
        return fail("qwen4: unsupported head or rotary size");
    }
    if c.head_count % c.kv_head_count != 0 || c.head_count / c.kv_head_count > MAX_HEADS_PER_KV {
        return fail("qwen4: unsupported query heads per key/value head");
    }

    c.ssm_state = meta.require_u32(&key("ssm.state_size"))?;
    c.ssm_k_heads = meta.require_u32(&key("ssm.group_count"))?;
    c.ssm_v_heads = meta.require_u32(&key("ssm.time_step_rank"))?;
    c.ssm_inner = meta.require_u32(&key("ssm.inner_size"))?;
    c.ssm_conv = meta.require_u32(&key("ssm.conv_kernel"))?;
    if c.ssm_k_heads == 0
        || c.ssm_v_heads == 0
        || c.ssm_v_heads % c.ssm_k_heads != 0
        || c.ssm_inner % c.ssm_v_heads != 0
        || c.ssm_v_dim() != c.ssm_state
        || c.ssm_state > MAX_SSM_STATE
        || !(2..=8).contains(&c.ssm_conv)
    {
        return fail("qwen4: unsupported DeltaNet shape");
    }
    let interval = meta.u32(&key("full_attention_interval")).unwrap_or(4);
    if interval == 0 {
        return fail("qwen4: full_attention_interval is zero");
    }
    c.kv_head_counts = (0..c.layer_count)
        .map(|l| {
            // the head's layer is full attention
            if c.mtp || (l + 1) % interval == 0 {
                c.kv_head_count
            } else {
                0
            }
        })
        .collect();
    let last_block = block_of(u64::from(c.layer_count) - 1);
    if meta.array(&key("attention.recurrent_layers")).is_some() {
        let recurrent = meta.integers(&key("attention.recurrent_layers"))?;
        if (recurrent.len() as u64) < last_block + 1 {
            return fail("qwen4: recurrent_layers is too short");
        }
        for l in 0..c.layer_count as usize {
            if (recurrent[block_of(l as u64) as usize] != 0) != c.layer_is_recurrent(l) {
                return fail("qwen4: recurrent_layers disagrees with full_attention_interval");
            }
        }
    }

    c.hc_count = meta.require_u32(&key("hyper_connection.count"))?;
    c.hc_rank = meta.require_u32(&key("hyper_connection.low_rank"))?;
    if !(2..=16).contains(&c.hc_count) || c.hc_rank == 0 {
        return fail("qwen4: unsupported hyper-connection shape");
    }

    c.expert_count = meta.require_u32(&key("expert_count"))?;
    c.expert_used = meta.require_u32(&key("expert_used_count"))?;
    c.expert_ff = meta.require_u32(&key("expert_feed_forward_length"))?;
    c.shared_ff = meta.require_u32(&key("expert_shared_feed_forward_length"))?;
    if c.expert_count == 0
        || c.expert_used == 0
        || c.expert_used > c.expert_count
        || c.expert_used > MAX_EXPERTS_USED
        || c.expert_ff == 0
        || c.shared_ff == 0
    {
        return fail("qwen4: unsupported expert shape");
    }
    c.feed_forward_dim = c.shared_ff; // sizes the shared expert's scratch

    c.indexer_heads = meta.require_u32(&key("attention.indexer.head_count"))?;
    c.indexer_dim = meta.require_u32(&key("attention.indexer.key_length"))?;
    c.qsa_budget = meta.require_u32(&key("attention.indexer.top_k"))?;
    let ratios = meta.integers(&key("attention.compress_ratios"))?;
    if (ratios.len() as u64) < last_block + 1 {
        return fail("qwen4: compress_ratios is too short");
    }
    for l in 0..c.layer_count as usize {
        let ratio = ratios[block_of(l as u64) as usize];
        if (ratio != 0) == c.layer_is_recurrent(l) {
            return fail("qwen4: sparse attention is expected on exactly the attention layers");
        }
        if ratio == 0 {
            continue;
        }
        if c.qsa_block != 0 && ratio != u64::from(c.qsa_block) {
            return fail("qwen4: the sparse attention layers' block sizes differ");
        }
        // (The C++ parser truncated a ratio past 32 bits; such a block is refused.)
        c.qsa_block = u32::try_from(ratio).or_else(|_| fail("qwen4: unsupported sparse attention shape"))?;
    }
    if let Some(budget) = options.qsa_budget {
        c.qsa_budget = budget;
    }
    if c.indexer_heads == 0
        || c.indexer_dim == 0
        || c.indexer_dim % 32 != 0
        || c.indexer_dim < c.rope_dim
        || c.qsa_block < 2
        || c.qsa_budget == 0
        || c.qsa_budget % c.qsa_block != 0
    {
        return fail("qwen4: unsupported sparse attention shape");
    }

    if !c.mtp && meta.array(&key("ple.layers")).is_some() {
        let layers = meta.integers(&key("ple.layers"))?;
        if layers.len() != 1 || layers[0] >= u64::from(c.layer_count) || !c.layer_is_recurrent(layers[0] as usize) {
            return fail("qwen4: one n-gram embedding layer, a linear-attention one, is supported");
        }
        c.ngram_layer = layers[0] as u32;
        c.ngram_size = meta.require_u32(&key("ple.ngram_size"))?;
        let per_gram = meta.require_u32(&key("ple.heads_per_ngram"))?;
        // In 64 bits: the C++ product wrapped in 32, which could leave a head count
        // that per_gram does not divide and an n-gram order past the window's 8.
        let heads = u64::from(c.ngram_size.saturating_sub(1)) * u64::from(per_gram);
        c.ngram_heads = u32::try_from(heads).unwrap_or(u32::MAX);
        c.ngram_dim = meta.require_u32(&key("embedding_length_per_layer_input"))?;
        c.ngram_conv = meta.require_u32(&key("ple.conv_kernel"))?;
        c.ngram_eos = meta.require_u32(&key("ple.eos_token_id"))? as i32;
        // Optional (older files): an image row hashes as the EOS then, as in llama.cpp.
        c.ngram_image = match meta.u32(&key("ple.image_token_id")) {
            Some(0) | None => c.ngram_eos,
            Some(v) if v <= i32::MAX as u32 => v as i32,
            Some(_) => return fail("qwen4: ple.image_token_id is out of range"),
        };
        c.ngram_multipliers = meta.integers(&key("ple.layer_multipliers"))?;
        c.ngram_offsets = meta.integers(&key("ple.head_offsets"))?;
        c.ngram_vocab = meta.integers(&key("ple.head_vocab_sizes"))?;
        if !(2..=8).contains(&c.ngram_size)
            || per_gram == 0
            || c.ngram_dim == 0
            || c.ngram_dim % 32 != 0
            || heads.checked_mul(u64::from(c.ngram_dim)) != Some(u64::from(c.embedding_dim))
            || c.ngram_conv == 0
            || c.ngram_conv > 8
            || (c.ngram_multipliers.len() as u64) < u64::from(c.ngram_size)
            || (c.ngram_offsets.len() as u64) < heads
            || (c.ngram_vocab.len() as u64) < heads
        {
            return fail("qwen4: unsupported n-gram embedding shape");
        }
        if c.ngram_vocab[..c.ngram_heads as usize].contains(&0) {
            return fail("qwen4: an n-gram head has no rows");
        }
    }

    let embedding = (meta.tensor)("token_embd.weight");
    let Some(embedding) = embedding.filter(|e| {
        e.dims.len() == 2 && e.dims[0] == u64::from(c.embedding_dim) && e.dims[1] != 0 && e.dims[1] <= MAX_VOCAB
    }) else {
        return fail("qwen4: missing or misshapen token_embd.weight");
    };
    c.vocab_size = embedding.dims[1] as u32;
    Ok(c)
}

/// Inkling 2 (`inkling2_loop`, after llama.cpp's src/models/inkling2.cpp and
/// inkling2-loop.cpp): every check llama.cpp's loader makes, plus uniform head
/// counts and one head size.
/// A DFlash-2 drafter (llama.cpp's dflash.cpp and dflash2.cpp): `block_count`
/// non-causal layers over its block, each wrapping attention and the FFN in a
/// dynamic convolution, its K/V cache filled from the target's layer inputs at
/// `target_layers`; the selector ranks the top-k candidates of each position.
/// Only the DFlash-2 variant (a selector, a projection of the target features,
/// no per-layer context mix) is supported.
fn parse_dflash<'a, F: Fn(&str) -> Option<TensorRef<'a>>>(meta: &Meta<'_, 'a, F>) -> Result<ModelConfig> {
    let key = |k: &str| format!("dflash.{k}");
    let mut c = ModelConfig::new(Architecture::DFlash, "dflash.".to_string());
    c.embedding_dim = meta.require_u32(&key("embedding_length"))?;
    c.layer_count = meta.require_u32(&key("block_count"))?;
    layer_bound("dflash.", c.layer_count)?;
    c.head_count = meta.require_u32(&key("attention.head_count"))?;
    c.kv_head_count = meta.require_u32(&key("attention.head_count_kv"))?;
    c.head_dim = meta.require_u32(&key("attention.key_length"))?;
    if meta.u32(&key("attention.value_length")).unwrap_or(c.head_dim) != c.head_dim {
        return fail("dflash: key and value head sizes differ");
    }
    c.feed_forward_dim = meta.require_u32(&key("feed_forward_length"))?;
    c.context_length = meta.require_u32(&key("context_length"))?;
    c.rope_base = meta.require_f32(&key("rope.freq_base"))?;
    c.rms_epsilon = meta.require_f32(&key("attention.layer_norm_rms_epsilon"))?;
    c.rope_neox = true; // llama.cpp: a DFlash drafter without M-RoPE sections is NeoX
    c.sliding_window = meta.u32(&key("attention.sliding_window")).unwrap_or(0);
    if c.sliding_window != 0 {
        c.sliding_pattern = vec![1; c.layer_count as usize];
        c.rope_base_local = c.rope_base;
    }
    if meta.file.get_bool(&key("attention.causal")).unwrap_or(false) || meta.f32(&key("embedding_scale")).is_some() {
        return fail("dflash: causal or scaled-embedding drafters are not supported");
    }
    let d = &mut c.dflash;
    d.block = meta.require_u32(&key("block_size"))?;
    d.conv_kernel = meta.require_u32(&key("conv_kernel_size"))?;
    d.conv_group = meta.require_u32(&key("conv_group_size"))?;
    d.rank = meta.require_u32(&key("selector_rank"))?;
    d.top_k = meta.require_u32(&key("selector_top_k"))?;
    let layers = meta.integers(&key("target_layers"))?;
    for &l in &layers {
        d.target_layers
            .push(u32::try_from(l).or_else(|_| fail("dflash: a negative target layer"))?);
    }
    d.mask_token = match meta.u32("tokenizer.ggml.mask_token_id") {
        Some(m) => i32::try_from(m).or_else(|_| fail("dflash: invalid mask token"))?,
        None => return fail("dflash: tokenizer.ggml.mask_token_id is missing"),
    };
    if d.block < 2 || d.block > 64 || d.target_layers.is_empty() || d.target_layers.len() > 16 {
        return fail("dflash: unsupported block size or target layers");
    }
    if d.conv_kernel == 0 || d.conv_kernel > 8 || d.conv_group == 0 || c.embedding_dim % d.conv_group != 0 {
        return fail("dflash: unsupported dynamic convolution shape");
    }
    if d.top_k == 0 || d.top_k > 64 || d.rank == 0 || d.rank % 32 != 0 || d.rank > 4096 {
        return fail("dflash: unsupported selector shape");
    }
    if (meta.tensor)("selector_hidden.weight").is_none() || (meta.tensor)("blk.0.ctx_mix.weight").is_some() {
        return fail("dflash: only DFlash-2 drafters (with a selector and fc) are supported");
    }
    // Its vocabulary: the selector's tables (the token embedding and output are the target's).
    let Some(table) = (meta.tensor)("selector_successor.weight").filter(|t| t.dims.len() == 2) else {
        return fail("dflash: missing or misshapen selector_successor.weight");
    };
    if table.dims[0] != u64::from(d.rank) || table.dims[1] == 0 || table.dims[1] > MAX_VOCAB {
        return fail("dflash: the selector's tables do not match its rank");
    }
    c.vocab_size = table.dims[1] as u32;
    if d.mask_token < 0 || d.mask_token as u32 >= c.vocab_size {
        return fail("dflash: the mask token is outside the vocabulary");
    }
    Ok(c)
}

fn parse_inkling2<'a, F: Fn(&str) -> Option<TensorRef<'a>>>(meta: &Meta<'_, 'a, F>) -> Result<ModelConfig> {
    let key = |k: &str| format!("inkling2_loop.{k}");
    let mut c = ModelConfig::new(Architecture::Inkling2, "inkling2_loop.".to_string());
    c.embedding_dim = meta.require_u32(&key("embedding_length"))?;
    c.layer_count = meta.require_u32(&key("block_count"))?;
    layer_bound("inkling2_loop.", c.layer_count)?;
    let layers = c.layer_count as usize;
    // A per-layer value as one number or an array of equal values (the files store arrays).
    let uniform = |name: &str| -> Result<u32> {
        let k = key(name);
        if meta.array(&k).is_none() {
            return meta.require_u32(&k);
        }
        let values = meta.integers(&k)?;
        if values.len() != layers {
            return fail(format!("{k}: {} entries for {layers} layers", values.len()));
        }
        match values.first() {
            Some(&v) if values.iter().all(|&w| w == v) => {
                u32::try_from(v).or_else(|_| fail(format!("{k}: {v} is out of range")))
            }
            _ => fail(format!(
                "inkling2: per-layer {name} values that differ are not supported"
            )),
        }
    };
    c.head_count = uniform("attention.head_count")?;
    c.kv_head_count = uniform("attention.head_count_kv")?;
    c.head_dim = meta.require_u32(&key("attention.key_length"))?;
    c.context_length = meta.require_u32(&key("context_length"))?;
    c.rms_epsilon = meta.require_f32(&key("attention.layer_norm_rms_epsilon"))?;
    c.rope_base = 10000.0; // no RoPE: the relative-position bias carries the positions (unused)
    if meta.u32(&key("rope.dimension_count")).unwrap_or(0) != 0 {
        return fail("inkling2: rotary embeddings are not expected");
    }
    for k in [
        "attention.value_length",
        "attention.key_length_swa",
        "attention.value_length_swa",
    ] {
        if meta.u32(&key(k)).unwrap_or(c.head_dim) != c.head_dim {
            return fail("inkling2: the key and value head sizes differ");
        }
    }
    if c.embedding_dim == 0 || c.head_count == 0 || c.kv_head_count == 0 || c.context_length == 0 {
        return fail("inkling2: a model dimension is zero");
    }
    if c.head_dim == 0 || c.head_dim % 32 != 0 {
        return fail("head size must be a non-zero multiple of 32");
    }
    if c.head_count % c.kv_head_count != 0 || c.head_count / c.kv_head_count > MAX_HEADS_PER_KV {
        return fail("inkling2: unsupported query heads per key/value head");
    }

    c.expert_count = meta.require_u32(&key("expert_count"))?;
    c.expert_used = uniform("expert_used_count")?;
    c.expert_ff = uniform("expert_feed_forward_length")?;
    if c.expert_count == 0
        || c.expert_used == 0
        || c.expert_used > c.expert_count
        || c.expert_used > MAX_EXPERTS_USED
        || c.expert_ff == 0
    {
        return fail("inkling2: unsupported expert shape");
    }
    c.feed_forward_dim = c.expert_ff;

    c.sliding_window = meta.require_u32(&key("attention.sliding_window"))?;
    let Some(pattern) = meta.array(&key("attention.sliding_window_pattern")) else {
        return fail(format!(
            "missing metadata '{}'",
            key("attention.sliding_window_pattern")
        ));
    };
    if pattern.elem_type != Type::Bool {
        return fail("sliding_window_pattern is not a bool array");
    }
    c.sliding_pattern = pattern
        .data
        .iter()
        .take(pattern.count as usize)
        .map(|&b| u8::from(b != 0))
        .collect();
    c.final_softcap = meta.f32(&key("final_logit_softcapping")).unwrap_or(0.0);

    let k = &mut c.inkling;
    k.qk_clip = meta.require_f32(&key("attention.qk_clip"))?;
    k.block_size = meta.require_u32(&key("attn_res.block_size"))?;
    k.conv_taps = meta.require_u32(&key("shortconv.l_cache"))?;
    k.rel_length = meta.require_u32(&key("attention.relative_length"))?;
    k.rel_extent = meta.require_u32(&key("attention.relative_extent"))?;
    k.rel_clip = meta.require_f32(&key("attention.relative_clip"))?;
    k.log_scale_floor = meta.require_u32(&key("attention.log_scale_floor"))?;
    k.log_scale_alpha = meta.require_f32(&key("attention.log_scale_alpha"))?;
    k.vocab_padded = meta.require_u32(&key("vocab_size"))?;
    let unpadded = meta.require_u32(&key("vocab_size_unpadded"))?;
    k.situ_beta = meta.require_f32(&key("activation.situ_beta"))?;
    k.situ_linear_beta = meta.require_f32(&key("activation.situ_linear_beta"))?;
    k.expert_weights_scale = meta.f32(&key("expert_weights_scale")).unwrap_or(0.0);
    k.loop_start = meta.require_u32(&key("loop.start"))?;
    k.loop_end = meta.require_u32(&key("loop.end"))?;
    k.loop_count = meta.require_u32(&key("loop.count"))?;
    k.gate_rank = meta.require_u32(&key("loop.gate_rank"))?;
    let varying = meta.file.get_bool(&key("loop.varying")).unwrap_or(false);

    // llama.cpp's checks (llama_model_inkling2::load_arch_hparams).
    if c.sliding_pattern.len() != layers
        || k.rel_length == 0
        || k.rel_extent == 0
        || c.sliding_window == 0
        || k.block_size == 0
        || k.log_scale_floor == 0
        || !(2..=MAX_CONV_TAPS).contains(&k.conv_taps)
        || unpadded == 0
        || unpadded > k.vocab_padded
    {
        return fail("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }
    for v in [c.rms_epsilon, k.qk_clip, k.rel_clip, k.situ_beta, k.situ_linear_beta] {
        if !(v.is_finite() && v > 0.0) {
            return fail("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }
    if !(k.log_scale_alpha.is_finite() && k.log_scale_alpha >= 0.0) {
        return fail("inkling2: invalid logarithmic scale");
    }
    if !k.expert_weights_scale.is_finite() {
        return fail("inkling2: the expert weights scale is not finite");
    }
    // (llama_model_inkling2_loop::load_arch_hparams)
    let block = k.block_size;
    if k.loop_count < if varying { 1 } else { 2 }
        || k.gate_rank == 0
        || k.loop_start == 0
        || k.loop_start >= k.loop_end
        || k.loop_end > c.layer_count
        || k.loop_start % block != 0
        || k.loop_end % block != 0
        || meta.u32(&key("nextn_predict_layers")).unwrap_or(0) != 0
    {
        return fail(format!(
            "inkling2_loop: invalid loop core [{}, {}) with block size {block}, {} passes or gate rank {} for {layers} layers",
            k.loop_start, k.loop_end, k.loop_count, k.gate_rank
        ));
    }
    let slots = u64::from(c.layer_count) + u64::from(k.loop_count - 1) * u64::from(k.loop_end - k.loop_start);
    if slots > u64::from(MAX_INKLING_SLOTS) {
        return fail(format!(
            "inkling2_loop: {slots} cache slots exceed the maximum of {MAX_INKLING_SLOTS}"
        ));
    }

    let embedding = (meta.tensor)("token_embd.weight");
    let Some(embedding) = embedding.filter(|e| {
        e.dims.len() == 2 && e.dims[0] == u64::from(c.embedding_dim) && e.dims[1] == u64::from(c.inkling.vocab_padded)
    }) else {
        return fail("inkling2: missing or misshapen token_embd.weight");
    };
    if embedding.dims[1] > MAX_VOCAB {
        return fail("invalid vocabulary size");
    }
    c.vocab_size = unpadded; // the logits stop at the real vocabulary, as llama.cpp's do
    Ok(c)
}

/// The checks of a parsed configuration (a trait: the type is the engine's).
pub trait Validate {
    fn validate(&self) -> Result<()>;
    /// Qwen4's own invariants (part of `validate`).
    fn validate_qwen4(&self) -> Result<()>;
    /// Inkling 2's own invariants (part of `validate`).
    fn validate_inkling2(&self) -> Result<()>;
}

impl Validate for ModelConfig {
    /// The invariants the engine relies on, beyond what parsing checked. Each
    /// names the metadata key at fault. Called by `parse`.
    fn validate(&self) -> Result<()> {
        let p = &self.prefix;
        let at_most = |key: &str, value: u64, max: u64| -> Result<()> {
            if value > max {
                return fail(format!("{p}{key}: {value} is more than the supported {max}"));
            }
            Ok(())
        };
        let layers = self.layer_count as usize;

        // Sizes, bounded so that no size computed from them wraps (see the
        // MAX_ constants): the memory estimate (memory.cpp estimate_memory), the
        // CPU session's scratch and caches (model.cpp Session::Session,
        // forward_attention; model_qwen4.cpp init_qwen4) and the Metal session's
        // buffers are all products of these. The tensors are checked against
        // the shapes later, but the estimate is taken before they load.
        at_most("embedding_length", self.embedding_dim.into(), MAX_EMBEDDING_DIM.into())?;
        // Layer arrays and per-layer caches are indexed by layer (and Qwen4's
        // head by mtp_block + layer).
        layer_bound(p, self.layer_count)?;
        layer_bound(p, self.mtp_block)?;
        at_most("attention.head_count", self.head_count.into(), MAX_HEADS.into())?;
        at_most("attention.key_length", self.head_dim.into(), MAX_HEAD_DIM.into())?;
        // (Qwen4's is its shared expert's width, bounded with the experts'.)
        if self.architecture != Architecture::Qwen4 {
            at_most(
                "feed_forward_length",
                self.feed_forward_dim.into(),
                MAX_FEED_FORWARD_DIM.into(),
            )?;
        }
        at_most("context_length", self.context_length.into(), MAX_CONTEXT.into())?;
        at_most(
            "embedding_length_per_layer_input",
            self.ple_dim.into(),
            MAX_PLE_DIM.into(),
        )?;
        // (kv_head_count needs no bound of its own: every attention layer's divides head_count.)

        // Per-layer arrays: the engine indexes them by layer for every layer
        // (ModelConfig::layer_slides, kv_head_count_of, ff_dim_of).
        for (name, len) in [
            ("attention.sliding_window_pattern", self.sliding_pattern.len()),
            ("attention.head_count_kv", self.kv_head_counts.len()),
            ("feed_forward_length", self.ff_dims.len()),
        ] {
            if len != 0 && len != layers {
                return fail(format!("{p}{name}: {len} entries for {layers} layers"));
            }
        }
        // A zero width would leave a layer's feed-forward empty (Model::Model
        // loads it as 0-row matrices); the widest sizes the scratch (gate_, up_).
        for &w in &self.ff_dims {
            if w == 0 {
                return fail("non-positive feed-forward width");
            }
        }

        // The norms divide by sqrt(mean + epsilon) and the RoPE tables raise the
        // base to fractional powers: a NaN, infinite or non-positive value here
        // poisons every activation, and NaN router scores break the strict weak
        // ordering std::partial_sort / std::nth_element rely on (forward_moe,
        // qsa_select), which is undefined behaviour.
        let finite_positive = |key: &str, v: f32| -> Result<()> {
            if !(v.is_finite() && v > 0.0) {
                return fail(format!("{p}{key}: {v} is not a finite positive number"));
            }
            Ok(())
        };
        finite_positive("attention.layer_norm_rms_epsilon", self.rms_epsilon)?;
        finite_positive("rope.freq_base", self.rope_base)?;
        finite_positive("rope.freq_base_swa", self.rope_base_local)?;
        if !(self.rope_scale.is_finite() && self.rope_scale > 0.0) {
            return fail(format!(
                "{p}rope.scaling.factor: {} is not a finite positive number",
                1.0 / self.rope_scale
            ));
        }
        finite_positive("rope.scaling.attn_factor", self.rope_attn_factor)?;
        if !(self.final_softcap.is_finite() && self.final_softcap >= 0.0) {
            return fail(format!(
                "{p}final_logit_softcapping: {} is not a finite non-negative number",
                self.final_softcap
            ));
        }
        for (name, factors) in [
            ("rope_factors_short.weight", &self.rope_factors_short),
            ("rope_factors_long.weight", &self.rope_factors_long),
        ] {
            if factors.iter().any(|f| !(f.is_finite() && *f > 0.0)) {
                return fail(format!(
                    "tensor '{name}' holds a factor that is not a finite positive number"
                ));
            }
        }

        // Every attention layer's head size: a non-zero multiple of 32 (the
        // f16 cache rows and the attention kernels work in blocks of 32 -
        // kernels::scores_f32, weighted_sum_f32 and the Metal attention), no
        // larger than head_dim, which sizes the query, key/value staging and
        // RoPE buffers (Session::Session) that every layer uses. Checked for
        // head_dim and head_dim_local in parsing; head_dim_of picks one of them.
        //
        // Every attention layer's key/value heads divide the query heads, at
        // most 16 per key/value head (forward_attention's query tiles), and the
        // widest sizes kv_staging_: checked in parsing per layer.

        // The rotated width (rope_dim_of): even, as RoPE rotates pairs
        // (apply_rope), and no wider than head_dim: build_rope writes
        // n x rope_dim entries into rope_, sized kMaxBatch x head_dim
        // (eval_batch, eval_batch_qwen4), and the Metal rope kernels index a
        // head by it. LongRoPE's factors have rope_dim / 2 entries (parsing).
        let rope_dim = self.rope_dim_of();
        if rope_dim % 2 != 0 || rope_dim > self.head_dim {
            return fail(format!(
                "{p}rope.dimension_count: {rope_dim} must be even and no larger than the head size {}",
                self.head_dim
            ));
        }
        if !self.rope_factors.is_empty() && self.rope_factors.len() != (rope_dim / 2) as usize {
            return fail(format!(
                "{p}rope.dimension_count: the rope factors are not {} long",
                rope_dim / 2
            ));
        }

        // A sliding layer attends to the last sliding_window positions
        // (forward_attention's start = visible - window) with RoPE from
        // rope_local_, which eval_batch only builds when sliding_window is not
        // zero: a pattern that slides needs a window.
        if self.sliding_window == 0 && (0..layers).any(|l| self.layer_slides(l)) {
            return fail(format!(
                "{p}attention.sliding_window: missing or zero, but attention.sliding_window_pattern has sliding layers"
            ));
        }

        // K/V sharing (Gemma 4): layer l >= kv_from_start reads the cache of
        // layer kv_from_start - 2 (sliding) or - 1 (global)
        // (ModelConfig::kv_layer_of; forward_attention, the memory estimate,
        // the Metal session). That layer's cache is sized for its own kind (head
        // size, key/value heads), so it must be of the same kind as the reader,
        // and an attention layer with a cache of its own.
        if self.kv_from_start != 0 {
            if self.kv_from_start < 2 || self.kv_from_start > self.layer_count {
                return fail(format!(
                    "{p}attention.shared_kv_layers: leaves {} own K/V layers",
                    self.kv_from_start
                ));
            }
            for l in self.kv_from_start as usize..layers {
                let src = self.kv_layer_of(l);
                if self.layer_slides(src) != self.layer_slides(l)
                    || self.kv_head_count_of(src) != self.kv_head_count_of(l)
                    || !self.layer_is_attention(src)
                    || self.kv_layer_of(src) != src
                {
                    return fail(format!(
                        "{p}attention.shared_kv_layers: layer {l} would share the K/V cache of layer {src}, \
                         which is of another kind"
                    ));
                }
            }
        }

        // Convolution and recurrent layers (no key/value heads) exist only in
        // LFM2 and Qwen3.5/4; elsewhere a zero would divide by zero
        // (forward_attention's heads_per_kv). Parsing checked it, as it did the
        // conv widths (2..8, the conv kernels' taps) and the DeltaNet shape.
        // The DeltaNet state is held on the stack in kMaxSsmState arrays
        // (forward_recurrent): Qwen4's parsing checks it, Qwen3.5's did not
        // (only the CPU session did, after the weights loaded).
        if self.has_recurrent() {
            if self.ssm_state > MAX_SSM_STATE {
                return fail("qwen35: a DeltaNet state wider than 256 is not supported");
            }
            // A zero state passes the shape check (inner = v_heads x 0) but leaves the
            // recurrence empty: the Metal gdn_step runs ssm_state threads per threadgroup.
            if self.ssm_state == 0 {
                return fail(format!("{p}ssm.state_size: zero"));
            }
            at_most("ssm.time_step_rank", self.ssm_v_heads.into(), MAX_SSM_HEADS.into())?;
            at_most("ssm.group_count", self.ssm_k_heads.into(), MAX_SSM_HEADS.into())?;
        }

        if self.architecture == Architecture::Qwen4 {
            self.validate_qwen4()?;
        }
        if self.architecture == Architecture::Inkling2 {
            self.validate_inkling2()?;
        }
        Ok(())
    }

    fn validate_inkling2(&self) -> Result<()> {
        let p = &self.prefix;
        let at_most = |key: &str, value: u64, max: u64| -> Result<()> {
            if value > max {
                return fail(format!("{p}{key}: {value} is more than the supported {max}"));
            }
            Ok(())
        };
        let k = &self.inkling;
        // Sizes: the session's scratch (experts, the bias table rows, the loop
        // controllers), its caches (sliding window and relative extent bound the
        // ring and bias tables) and the memory estimate are products of these.
        at_most("expert_count", self.expert_count.into(), MAX_EXPERTS.into())?;
        at_most(
            "expert_feed_forward_length",
            self.expert_ff.into(),
            MAX_EXPERT_FF.into(),
        )?;
        at_most("attention.relative_length", k.rel_length.into(), MAX_REL_LENGTH.into())?;
        at_most("attention.relative_extent", k.rel_extent.into(), MAX_CONTEXT.into())?;
        at_most(
            "attention.sliding_window",
            self.sliding_window.into(),
            MAX_CONTEXT.into(),
        )?;
        at_most("loop.gate_rank", k.gate_rank.into(), MAX_HC_RANK.into())?;
        at_most("vocab_size", k.vocab_padded.into(), MAX_VOCAB)?;
        at_most("shortconv.l_cache", k.conv_taps.into(), MAX_CONV_TAPS.into())?;
        if k.loop_end > self.layer_count || k.loop_start >= k.loop_end || k.loop_count == 0 {
            return fail(format!("{p}loop: an invalid loop core"));
        }
        at_most(
            "loop.count",
            u64::from(k.slots(self.layer_count)),
            MAX_INKLING_SLOTS.into(),
        )?;
        Ok(())
    }

    fn validate_qwen4(&self) -> Result<()> {
        let p = &self.prefix;
        let at_most = |key: &str, value: u64, max: u64| -> Result<()> {
            if value > max {
                return fail(format!("{p}{key}: {value} is more than the supported {max}"));
            }
            Ok(())
        };
        // qsa_select rotates each pooled key through `float rope[512]`.
        at_most("rope.dimension_count", self.rope_dim.into(), MAX_QWEN4_ROPE_DIM.into())?;
        // Sizes (init_qwen4's scratch, the memory estimate, the Metal buffers).
        at_most("expert_count", self.expert_count.into(), MAX_EXPERTS.into())?;
        at_most(
            "expert_feed_forward_length",
            self.expert_ff.into(),
            MAX_EXPERT_FF.into(),
        )?;
        at_most(
            "expert_shared_feed_forward_length",
            self.shared_ff.into(),
            MAX_EXPERT_FF.into(),
        )?;
        at_most("hyper_connection.low_rank", self.hc_rank.into(), MAX_HC_RANK.into())?;
        at_most(
            "attention.indexer.head_count",
            self.indexer_heads.into(),
            MAX_INDEXER_HEADS.into(),
        )?;
        at_most(
            "attention.indexer.key_length",
            self.indexer_dim.into(),
            MAX_INDEXER_DIM.into(),
        )?;
        at_most("attention.compress_ratios", self.qsa_block.into(), MAX_QSA_BLOCK.into())?;
        at_most("attention.indexer.top_k", self.qsa_budget.into(), MAX_CONTEXT.into())?;
        if self.has_ngram() {
            // forward_ngram: the window of an order-g n-gram is g <= ngram_size
            // <= 8 token ids (`std::uint64_t context[8]`, multipliers[0..g]), the
            // order of head h is h / (heads / (size - 1)) + 2, which stays within
            // ngram_size only if size - 1 divides the head count; and a head's
            // row, offset + hash % rows, must not wrap (the table bound at load
            // compares offset + rows with the table's rows).
            let per_gram = u64::from(self.ngram_size - 1);
            if u64::from(self.ngram_heads) % per_gram != 0 {
                return fail(format!(
                    "{p}ple.heads_per_ngram: {} heads are not a multiple of the {per_gram} n-gram orders",
                    self.ngram_heads
                ));
            }
            for h in 0..self.ngram_heads as usize {
                let end = self.ngram_offsets[h].checked_add(self.ngram_vocab[h]);
                if end.is_none_or(|e| e > MAX_NGRAM_ROWS) {
                    return fail(format!(
                        "{p}ple.head_offsets: n-gram head {h}'s rows end past {MAX_NGRAM_ROWS}"
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
