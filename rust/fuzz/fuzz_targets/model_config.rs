//! The configuration of real models' metadata with numeric values, types and
//! array lengths mutated (structure-aware: the input is a list of edits, the
//! header is rewritten from them). Parsing and validation must never panic, and
//! any configuration they accept must satisfy what the engine assumes, as
//! restated independently in `check` below.
//! The models come from BRISK_FUZZ_MODELS (default ../../models), memory-mapped;
//! missing files are skipped. Each input's first byte picks the model.
//! Run: cargo +nightly fuzz run model_config -- -max_len=256
#![no_main]

use std::sync::OnceLock;

use brisk_rs::gguf::{Gguf, Type, Value};
use brisk_rs::model_config::{self, Architecture, ModelConfig, Options, TensorRef};
use libfuzzer_sys::fuzz_target;

/// The first shard, then any others (looked up for tensors).
const MODELS: [&[&str]; 7] = [
    &["Qwen3-0.6B-Q4_0.gguf"],
    &["Qwen3.5-0.8B-Q4_0.gguf"],
    &["LFM2-1.2B-Q4_0.gguf"],
    &["gemma-4-E2B-it-Q4_0.gguf"],
    &["Phi-4-mini-instruct-Q4_K_M.gguf"],
    &["mtp-Qwen4-35B-A3B-Q8_0.gguf"],
    &[
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    ],
];

/// A metadata value, owned and editable.
#[derive(Clone)]
enum Val {
    Scalar(Type, u64), // the value's bits, little-endian in its width
    Str(Vec<u8>),
    Array(Type, u64, Vec<u8>), // element type, count, encoded elements
}

struct Model {
    kv: Vec<(String, Val)>,
    tensors: Vec<(String, u32, Vec<u64>, &'static [u8])>, // the tensors the configuration reads
}

fn width(t: Type) -> usize {
    match t {
        Type::U8 | Type::I8 | Type::Bool => 1,
        Type::U16 | Type::I16 => 2,
        Type::U32 | Type::I32 | Type::F32 => 4,
        Type::U64 | Type::I64 | Type::F64 => 8,
        Type::String | Type::Array => 0,
    }
}

fn owned(v: Value) -> Val {
    match v {
        Value::U8(x) => Val::Scalar(Type::U8, x.into()),
        Value::I8(x) => Val::Scalar(Type::I8, x as u8 as u64),
        Value::U16(x) => Val::Scalar(Type::U16, x.into()),
        Value::I16(x) => Val::Scalar(Type::I16, x as u16 as u64),
        Value::U32(x) => Val::Scalar(Type::U32, x.into()),
        Value::I32(x) => Val::Scalar(Type::I32, x as u32 as u64),
        Value::F32(x) => Val::Scalar(Type::F32, x.to_bits().into()),
        Value::Bool(x) => Val::Scalar(Type::Bool, x.into()),
        Value::U64(x) => Val::Scalar(Type::U64, x),
        Value::I64(x) => Val::Scalar(Type::I64, x as u64),
        Value::F64(x) => Val::Scalar(Type::F64, x.to_bits()),
        Value::String(s) => Val::Str(s.to_vec()),
        Value::Array(a) => Val::Array(a.elem_type, a.count, a.data.to_vec()),
    }
}

fn models() -> &'static Vec<Model> {
    static ALL: OnceLock<Vec<Model>> = OnceLock::new();
    ALL.get_or_init(|| {
        let dir = std::env::var("BRISK_FUZZ_MODELS").unwrap_or_else(|_| "../../models".to_string());
        let mut out = Vec::new();
        'model: for files in MODELS {
            let mut parsed = Vec::new();
            for file in files {
                let Ok(f) = std::fs::File::open(format!("{dir}/{file}")) else {
                    eprintln!("model_config: {dir}/{file} not found, skipped");
                    continue 'model;
                };
                // SAFETY: only read, and not modified while the fuzzer runs; leaked for 'static.
                let map: &'static memmap2::Mmap = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f) }.expect("mmap")));
                parsed.push(Gguf::parse(&map[..]).expect("a model file parses"));
            }
            let kv = parsed[0]
                .metadata
                .iter()
                .filter(|(k, _)| !k.starts_with(b"tokenizer."))
                .map(|(k, v)| (String::from_utf8_lossy(k).into_owned(), owned(*v)))
                .collect();
            let mut tensors = Vec::new();
            for g in &parsed {
                for t in &g.tensors {
                    let name = String::from_utf8_lossy(t.name).into_owned();
                    if name == "token_embd.weight"
                        || name.starts_with("rope_factors")
                        || name.ends_with("hc_attn_norm.weight")
                    {
                        tensors.push((name, t.kind, t.dims.clone(), t.data));
                    }
                }
            }
            out.push(Model { kv, tensors });
        }
        out
    })
}

/// Values that break assumptions: zero, one, odd, non-dividing, huge, negative as signed.
fn interesting(sel: u8, raw: u32) -> u64 {
    match sel % 16 {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 5,
        5 => 7,
        6 => 9,
        7 => 33,
        8 => 257,
        9 => 511,
        10 => 1 << 31,
        11 => u32::MAX.into(),
        12 => u64::MAX,
        13 => u64::from(raw % 1024),
        14 => u64::from(raw),
        _ => u64::from(raw) << 16,
    }
}

const ARCHS: [&str; 11] = [
    "qwen3", "qwen2", "llama", "gemma3", "gemma4", "bitnet", "phi3", "lfm2", "smollm3", "qwen35", "qwen4exp",
];

/// Keys some architecture reads that a file may lack, to add.
const EXTRA_KEYS: [&str; 12] = [
    "attention.shared_kv_layers",
    "attention.sliding_window",
    "attention.key_length_swa",
    "embedding_length_per_layer_input",
    "rope.dimension_count",
    "nextn_predict_layers",
    "full_attention_interval",
    "shortconv.l_cache",
    "attention.key_length",
    "attention.value_length",
    "rope.scaling.factor",
    "final_logit_softcapping",
];

fn edit(kv: &mut Vec<(String, Val)>, tensors: &mut [(String, u32, Vec<u64>, &[u8])], op: &[u8]) {
    let (kind, sel, raw) = (op[0], op[1], u32::from_le_bytes([op[2], op[3], op[4], op[5]]));
    let n = kv.len().max(1);
    let i = usize::from(sel) % n;
    match kind % 10 {
        // A scalar's value, in its own type.
        0 | 1 => {
            if let Some((_, Val::Scalar(t, bits))) = kv.get_mut(i) {
                *bits = match t {
                    Type::F32 => u64::from(
                        match raw % 6 {
                            0 => 0f32,
                            1 => -1.0,
                            2 => f32::NAN,
                            3 => f32::INFINITY,
                            4 => f32::from_bits(raw),
                            _ => (raw % 100) as f32 * 0.5,
                        }
                        .to_bits(),
                    ),
                    _ => interesting(op[2], raw),
                };
            }
        }
        // A scalar's type (the parser wants exact ones).
        2 => {
            if let Some((_, Val::Scalar(t, _))) = kv.get_mut(i) {
                *t = [Type::U32, Type::I32, Type::U64, Type::F32, Type::U8, Type::Bool][usize::from(op[2]) % 6];
            }
        }
        // An array's length: shorter, longer (repeating its last element) or empty.
        3 => {
            if let Some((_, Val::Array(t, count, data))) = kv.get_mut(i) {
                let w = width(*t);
                if w != 0 {
                    let new = match op[2] % 4 {
                        0 => 0,
                        1 => count.saturating_sub(1),
                        2 => *count + 1,
                        _ => u64::from(raw % 64),
                    };
                    let last = if *count > 0 {
                        data[data.len() - w..].to_vec()
                    } else {
                        vec![0; w]
                    };
                    data.truncate(w * new.min(*count) as usize);
                    while (data.len() / w) < new as usize {
                        data.extend_from_slice(&last);
                    }
                    *count = new;
                }
            }
        }
        // An array element.
        4 => {
            if let Some((_, Val::Array(t, count, data))) = kv.get_mut(i) {
                let w = width(*t);
                if w != 0 && *count > 0 {
                    let at = (raw as usize % *count as usize) * w;
                    let v = interesting(op[2], raw.rotate_left(7)).to_le_bytes();
                    data[at..at + w].copy_from_slice(&v[..w]);
                }
            }
        }
        // An array's element type (same bytes, reinterpreted where the width allows).
        5 => {
            if let Some((_, Val::Array(t, count, data))) = kv.get_mut(i) {
                let to = [Type::U32, Type::I32, Type::U64, Type::I64, Type::Bool, Type::U8][usize::from(op[2]) % 6];
                if width(*t) != 0 && data.len() % width(to) == 0 {
                    *count = (data.len() / width(to)) as u64;
                    *t = to;
                }
            }
        }
        // Remove a key.
        6 => {
            if i < kv.len() {
                kv.remove(i);
            }
        }
        // Add a key some architecture reads.
        7 => {
            let arch = kv.iter().find_map(|(k, v)| match (k.as_str(), v) {
                ("general.architecture", Val::Str(s)) => Some(String::from_utf8_lossy(s).into_owned()),
                _ => None,
            });
            let key = format!(
                "{}.{}",
                arch.unwrap_or_default(),
                EXTRA_KEYS[usize::from(sel) % EXTRA_KEYS.len()]
            );
            kv.retain(|(k, _)| *k != key);
            kv.push((key, Val::Scalar(Type::U32, interesting(op[2], raw) & 0xFFFF_FFFF)));
        }
        // Another architecture: the keys renamed with it.
        8 => {
            let to = ARCHS[usize::from(sel) % ARCHS.len()];
            let Some(from) = kv.iter().find_map(|(k, v)| match (k.as_str(), v) {
                ("general.architecture", Val::Str(s)) => Some(String::from_utf8_lossy(s).into_owned()),
                _ => None,
            }) else {
                return;
            };
            for (k, v) in kv.iter_mut() {
                if k == "general.architecture" {
                    *v = Val::Str(to.as_bytes().to_vec());
                } else if let Some(rest) = k.strip_prefix(&format!("{from}.")) {
                    *k = format!("{to}.{rest}");
                }
            }
        }
        // A tensor's shape (the embedding's vocabulary or width, a rope factor table's length).
        _ => {
            if !tensors.is_empty() {
                let t = usize::from(sel) % tensors.len();
                let dims = &mut tensors[t].2;
                if !dims.is_empty() {
                    let d = usize::from(op[2]) % dims.len();
                    dims[d] = interesting(op[3], raw);
                }
            }
        }
    }
}

fn serialize(kv: &[(String, Val)]) -> Vec<u8> {
    let mut b = Vec::new();
    let string = |b: &mut Vec<u8>, s: &[u8]| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s);
    };
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        string(&mut b, k.as_bytes());
        match v {
            Val::Scalar(t, bits) => {
                b.extend_from_slice(&(*t as u32).to_le_bytes());
                b.extend_from_slice(&bits.to_le_bytes()[..width(*t)]);
            }
            Val::Str(s) => {
                b.extend_from_slice(&8u32.to_le_bytes());
                string(&mut b, s);
            }
            Val::Array(t, count, data) => {
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&(*t as u32).to_le_bytes());
                b.extend_from_slice(&count.to_le_bytes());
                b.extend_from_slice(data);
            }
        }
    }
    b
}

/// What the engine assumes of an accepted configuration (the C++ engine's
/// src/model.cpp, model_qwen4.cpp, memory.cpp and metal_session.mm, now
/// rust/engine, rust/src/memory.rs and rust/metal), restated without the parser's code.
fn check(c: &ModelConfig) {
    let layers = c.layer_count as usize;
    assert!((1..=1024).contains(&layers));
    assert!(c.vocab_size >= 1 && c.vocab_size <= 0x7FFF_FFFF);
    assert!(c.embedding_dim >= 1 && c.head_count >= 1 && c.context_length >= 1);
    for v in [c.sliding_pattern.len(), c.kv_head_counts.len(), c.ff_dims.len()] {
        assert!(v == 0 || v == layers, "per-layer array of {v} for {layers} layers");
    }
    assert!(c.head_dim > 0 && c.head_dim % 32 == 0);
    assert!(c.head_dim_local == 0 || (c.head_dim_local % 32 == 0 && c.head_dim_local <= c.head_dim));
    for f in [
        c.rms_epsilon,
        c.rope_base,
        c.rope_base_local,
        c.rope_scale,
        c.rope_attn_factor,
    ] {
        assert!(f.is_finite() && f > 0.0);
    }
    assert!(c.final_softcap.is_finite() && c.final_softcap >= 0.0);
    let recurrent_arch = matches!(c.architecture, Architecture::LFM2 | Architecture::Qwen35)
        || (c.architecture == Architecture::Qwen4 && !c.mtp);
    let mut max_kv = 0;
    for l in 0..layers {
        let kv = c.kv_head_count_of(l);
        max_kv = max_kv.max(kv);
        if kv == 0 {
            assert!(
                recurrent_arch,
                "a layer without key/value heads in {:?}",
                c.architecture
            );
            continue;
        }
        assert!(c.head_count % kv == 0 && c.head_count / kv <= 16);
        let d = c.head_dim_of(l);
        assert!(d % 32 == 0 && d <= c.head_dim);
        if c.layer_slides(l) {
            assert!(c.sliding_window > 0, "a sliding layer without a window");
        }
        let src = c.kv_layer_of(l);
        assert!(src <= l);
        if src != l {
            assert_eq!(c.kv_layer_of(src), src);
            assert_eq!(c.layer_slides(src), c.layer_slides(l));
            assert_eq!(c.kv_head_count_of(src), kv);
            assert_eq!(c.head_dim_of(src), d);
        }
        assert!(c.ff_dim_of(l) >= 1 && c.ff_dim_of(l) <= c.feed_forward_dim);
    }
    assert!(max_kv <= c.kv_head_count && c.kv_head_count >= 1);
    let rope = c.rope_dim_of();
    assert!(rope % 2 == 0 && rope <= c.head_dim);
    for f in [&c.rope_factors, &c.rope_factors_short, &c.rope_factors_long] {
        assert!(f.is_empty() || f.len() == (rope / 2) as usize);
    }
    if c.architecture == Architecture::LFM2 {
        assert!((2..=8).contains(&c.conv_taps));
    }
    if c.has_recurrent() {
        assert!(c.ssm_state >= 1 && c.ssm_state <= 256);
        assert!(c.ssm_k_heads >= 1 && c.ssm_v_heads % c.ssm_k_heads == 0);
        assert_eq!(
            u64::from(c.ssm_inner),
            u64::from(c.ssm_v_heads) * u64::from(c.ssm_state)
        );
        assert!((2..=8).contains(&c.ssm_conv));
    }
    if c.architecture == Architecture::Qwen4 {
        assert!(rope <= 512 && rope <= c.indexer_dim && c.indexer_dim % 32 == 0);
        assert!(c.expert_used >= 1 && c.expert_used <= c.expert_count.min(32));
        assert!((2..=16).contains(&c.hc_count) && c.hc_rank >= 1);
        assert!(c.qsa_block >= 2 && c.qsa_budget >= 1 && c.qsa_budget % c.qsa_block == 0);
        if c.mtp {
            assert_eq!(layers, 1);
        }
        if c.has_ngram() {
            let size = c.ngram_size as usize;
            assert!((2..=8).contains(&size));
            assert!((c.ngram_layer as usize) < layers && c.layer_is_recurrent(c.ngram_layer as usize));
            let heads = c.ngram_heads as usize;
            assert_eq!(heads as u64 * u64::from(c.ngram_dim), u64::from(c.embedding_dim));
            let per_gram = heads / (size - 1);
            assert!(per_gram >= 1);
            for h in 0..heads {
                assert!(h / per_gram + 2 <= size, "n-gram order past the window");
                assert!(c.ngram_vocab[h] >= 1);
                assert!(c.ngram_offsets[h].checked_add(c.ngram_vocab[h]).is_some());
            }
            assert!(c.ngram_multipliers.len() >= size);
            assert!((1..=8).contains(&c.ngram_conv));
        }
    }
    // The memory estimate's and the sessions' sizes, at the full context, must not wrap.
    let m = |a: u64, b: u64| a.checked_mul(b).expect("a size overflows");
    let ctx = u64::from(c.context_length);
    let mut total: u64 = 0;
    for l in 0..layers {
        let kv = m(
            m(m(u64::from(c.kv_head_count_of(l)), u64::from(c.head_dim_of(l))), ctx),
            4,
        );
        total = total.checked_add(kv).expect("cache size overflows");
    }
    let qdim = m(u64::from(c.head_count), u64::from(c.head_dim));
    let scratch = [
        m(m(m(512, u64::from(c.head_count)), ctx), 4),
        m(m(512, qdim), 8),
        m(m(512, u64::from(c.feed_forward_dim)), 8),
        m(m(m(m(512, u64::from(c.ple_dim)), u64::from(c.layer_count)), 4), 3),
        m(m(512, c.ssm_qkv_dim()), 8),
        m(
            m(
                m(u64::from(c.ssm_v_heads), u64::from(c.ssm_state)),
                u64::from(c.ssm_state),
            ),
            40,
        ),
        m(m(m(512, c.residual_dim()), 26), 4),
        m(
            m(
                m(512, u64::from(c.expert_used)),
                u64::from(c.expert_ff) + u64::from(c.embedding_dim),
            ),
            16,
        ),
        m(m(m(ctx, u64::from(c.indexer_dim)), 4), u64::from(c.layer_count)),
        m(m(64, u64::from(c.vocab_size)), 4),
    ];
    for s in scratch {
        total = total.checked_add(s).expect("scratch size overflows");
    }
    assert!(total < 1 << 62);
}

fuzz_target!(|data: &[u8]| {
    let all = models();
    let Some((&selector, ops)) = data.split_first() else {
        return;
    };
    if all.is_empty() {
        return;
    }
    let model = &all[usize::from(selector) % all.len()];
    let mut kv = model.kv.clone();
    let mut tensors: Vec<(String, u32, Vec<u64>, &[u8])> = model
        .tensors
        .iter()
        .map(|(n, k, d, b)| (n.clone(), *k, d.clone(), *b))
        .collect();
    for op in ops.chunks_exact(6) {
        edit(&mut kv, &mut tensors, op);
    }
    let bytes = serialize(&kv);
    let Ok(file) = Gguf::parse(&bytes) else {
        return;
    };
    let lookup = |name: &str| {
        tensors.iter().find(|t| t.0 == name).map(|t| TensorRef {
            kind: t.1,
            dims: t.2.clone(),
            data: t.3,
        })
    };
    let budget = (selector & 0x80 != 0).then(|| u32::from(selector & 0x7F) * 16);
    if let Ok(config) = model_config::parse(&file, lookup, Options { qsa_budget: budget }) {
        check(&config);
    }
});
