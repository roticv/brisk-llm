//! The parser on small synthetic files (each architecture's shape, every
//! parsing failure and every validation rule) and on the real models in
//! ../models when they are there.

use super::*;

#[derive(Clone)]
enum Val {
    U32(u32),
    I32(i32),
    F32(f32),
    Str(&'static str),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrI64(Vec<i64>),
    ArrBool(Vec<bool>),
    ArrF32(Vec<f32>),
}

/// A GGUF file under construction: metadata and F32 tensors.
#[derive(Clone)]
struct Builder {
    kv: Vec<(String, Val)>,
    tensors: Vec<(String, Vec<u64>)>,
}

impl Builder {
    fn new(arch: &'static str) -> Builder {
        Builder {
            kv: vec![("general.architecture".into(), Val::Str(arch))],
            tensors: Vec::new(),
        }
    }

    /// Sets (or replaces) a value.
    fn set(mut self, key: &str, v: Val) -> Builder {
        match self.kv.iter_mut().find(|(k, _)| k == key) {
            Some(entry) => entry.1 = v,
            None => self.kv.push((key.to_string(), v)),
        }
        self
    }

    fn unset(mut self, key: &str) -> Builder {
        self.kv.retain(|(k, _)| k != key);
        self
    }

    fn tensor(mut self, name: &str, dims: &[u64]) -> Builder {
        self.tensors.retain(|(n, _)| n != name);
        self.tensors.push((name.to_string(), dims.to_vec()));
        self
    }

    fn untensor(mut self, name: &str) -> Builder {
        self.tensors.retain(|(n, _)| n != name);
        self
    }

    fn bytes(&self) -> Vec<u8> {
        fn string(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn array(b: &mut Vec<u8>, t: u32, n: usize) {
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&t.to_le_bytes());
            b.extend_from_slice(&(n as u64).to_le_bytes());
        }
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            string(&mut b, k);
            match v {
                Val::U32(x) => {
                    b.extend_from_slice(&4u32.to_le_bytes());
                    b.extend_from_slice(&x.to_le_bytes());
                }
                Val::I32(x) => {
                    b.extend_from_slice(&5u32.to_le_bytes());
                    b.extend_from_slice(&x.to_le_bytes());
                }
                Val::F32(x) => {
                    b.extend_from_slice(&6u32.to_le_bytes());
                    b.extend_from_slice(&x.to_le_bytes());
                }
                Val::Str(s) => {
                    b.extend_from_slice(&8u32.to_le_bytes());
                    string(&mut b, s);
                }
                Val::ArrU32(a) => {
                    array(&mut b, 4, a.len());
                    a.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
                }
                Val::ArrI32(a) => {
                    array(&mut b, 5, a.len());
                    a.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
                }
                Val::ArrU64(a) => {
                    array(&mut b, 10, a.len());
                    a.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
                }
                Val::ArrI64(a) => {
                    array(&mut b, 11, a.len());
                    a.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
                }
                Val::ArrBool(a) => {
                    array(&mut b, 7, a.len());
                    a.iter().for_each(|&x| b.push(u8::from(x)));
                }
                Val::ArrF32(a) => {
                    array(&mut b, 6, a.len());
                    a.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
                }
            }
        }
        let mut offset = 0u64;
        for (name, dims) in &self.tensors {
            string(&mut b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| b.extend_from_slice(&d.to_le_bytes()));
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&offset.to_le_bytes());
            offset += (dims.iter().product::<u64>() * 4).next_multiple_of(32);
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        // Every tensor's values are 1.0 (rope factors must be positive).
        for (_, dims) in &self.tensors {
            let n = dims.iter().product::<u64>();
            for _ in 0..n {
                b.extend_from_slice(&1.0f32.to_le_bytes());
            }
            while b.len() % 32 != 0 {
                b.push(0);
            }
        }
        b
    }

    fn parse(&self) -> Result<ModelConfig> {
        self.parse_with(Options::default())
    }

    fn parse_with(&self, options: Options) -> Result<ModelConfig> {
        let bytes = self.bytes();
        let file = Gguf::parse(&bytes).map_err(|e| e.to_string())?;
        parse_file(&file, options)
    }

    /// The error parsing gives (the test fails if it parses).
    fn error(&self) -> String {
        match self.parse() {
            Ok(c) => panic!("parsed: {c:?}"),
            Err(e) => e,
        }
    }
}

fn u(v: u32) -> Val {
    Val::U32(v)
}

fn f(v: f32) -> Val {
    Val::F32(v)
}

/// A Qwen3-shaped model: 64 wide, 2 layers, 4 query heads of 32 over 2 key/value heads, 8 tokens.
fn qwen3() -> Builder {
    Builder::new("qwen3")
        .set("qwen3.embedding_length", u(64))
        .set("qwen3.block_count", u(2))
        .set("qwen3.attention.head_count", u(4))
        .set("qwen3.attention.head_count_kv", u(2))
        .set("qwen3.attention.key_length", u(32))
        .set("qwen3.attention.value_length", u(32))
        .set("qwen3.feed_forward_length", u(128))
        .set("qwen3.context_length", u(4096))
        .set("qwen3.rope.freq_base", f(1e6))
        .set("qwen3.attention.layer_norm_rms_epsilon", f(1e-6))
        .tensor("token_embd.weight", &[64, 8])
}

/// A Gemma 4 E2B-shaped model: 6 layers (5th global), the last 2 sharing K/V, per-layer widths.
fn gemma4() -> Builder {
    Builder::new("gemma4")
        .set("gemma4.embedding_length", u(64))
        .set("gemma4.block_count", u(6))
        .set("gemma4.attention.head_count", u(2))
        .set("gemma4.attention.head_count_kv", u(1))
        .set("gemma4.attention.key_length", u(64))
        .set("gemma4.attention.value_length", u(64))
        .set("gemma4.attention.key_length_swa", u(32))
        .set("gemma4.attention.sliding_window", u(512))
        .set(
            "gemma4.attention.sliding_window_pattern",
            Val::ArrBool(vec![true, true, true, false, true, true]),
        )
        .set("gemma4.attention.shared_kv_layers", u(2))
        .set("gemma4.embedding_length_per_layer_input", u(16))
        .set(
            "gemma4.feed_forward_length",
            Val::ArrI32(vec![128, 128, 128, 256, 256, 256]),
        )
        .set("gemma4.context_length", u(131072))
        .set("gemma4.rope.freq_base", f(1e6))
        .set("gemma4.rope.freq_base_swa", f(1e4))
        .set("gemma4.final_logit_softcapping", f(30.0))
        .set("gemma4.attention.layer_norm_rms_epsilon", f(1e-6))
        .tensor("token_embd.weight", &[64, 8])
}

/// Qwen3.5: 4 layers, the 4th full attention.
fn qwen35() -> Builder {
    Builder::new("qwen35")
        .set("qwen35.embedding_length", u(64))
        .set("qwen35.block_count", u(4))
        .set("qwen35.attention.head_count", u(2))
        .set("qwen35.attention.head_count_kv", u(1))
        .set("qwen35.attention.key_length", u(64))
        .set("qwen35.attention.value_length", u(64))
        .set("qwen35.feed_forward_length", u(128))
        .set("qwen35.context_length", u(4096))
        .set("qwen35.rope.freq_base", f(1e7))
        .set("qwen35.rope.dimension_count", u(32))
        .set("qwen35.attention.layer_norm_rms_epsilon", f(1e-6))
        .set("qwen35.full_attention_interval", u(4))
        .set("qwen35.ssm.state_size", u(32))
        .set("qwen35.ssm.group_count", u(2))
        .set("qwen35.ssm.time_step_rank", u(2))
        .set("qwen35.ssm.inner_size", u(64))
        .set("qwen35.ssm.conv_kernel", u(4))
        .tensor("token_embd.weight", &[64, 8])
}

/// LFM2: 3 layers, the middle one attention, the others short convolutions.
fn lfm2() -> Builder {
    Builder::new("lfm2")
        .set("lfm2.embedding_length", u(64))
        .set("lfm2.block_count", u(3))
        .set("lfm2.attention.head_count", u(2))
        .set("lfm2.attention.head_count_kv", Val::ArrI32(vec![0, 1, 0]))
        .set("lfm2.feed_forward_length", u(128))
        .set("lfm2.context_length", u(4096))
        .set("lfm2.rope.freq_base", f(1e6))
        .set("lfm2.attention.layer_norm_rms_epsilon", f(1e-5))
        .set("lfm2.shortconv.l_cache", u(3))
        .tensor("token_embd.weight", &[64, 8])
}

/// Phi-3: partial rotary (16 of 32) with LongRoPE factors.
fn phi3() -> Builder {
    Builder::new("phi3")
        .set("phi3.embedding_length", u(64))
        .set("phi3.block_count", u(2))
        .set("phi3.attention.head_count", u(2))
        .set("phi3.attention.head_count_kv", u(1))
        .set("phi3.feed_forward_length", u(128))
        .set("phi3.context_length", u(131072))
        .set("phi3.rope.freq_base", f(1e4))
        .set("phi3.rope.dimension_count", u(16))
        .set("phi3.rope.scaling.attn_factor", f(1.19))
        .set("phi3.rope.scaling.original_context_length", u(4096))
        .set("phi3.attention.layer_norm_rms_epsilon", f(1e-5))
        .tensor("rope_factors_short.weight", &[8])
        .tensor("rope_factors_long.weight", &[8])
        .tensor("token_embd.weight", &[64, 8])
}

/// Qwen4: 4 layers (the 4th attention), 2 streams, 4 experts, sparse attention, an n-gram embedding.
fn qwen4() -> Builder {
    let p = |k: &str| format!("qwen4exp.{k}");
    Builder::new("qwen4exp")
        .set(&p("embedding_length"), u(64))
        .set(&p("block_count"), u(4))
        .set(&p("attention.head_count"), u(2))
        .set(&p("attention.head_count_kv"), u(1))
        .set(&p("attention.key_length"), u(32))
        .set(&p("attention.value_length"), u(32))
        .set(&p("context_length"), u(1 << 20))
        .set(&p("rope.freq_base"), f(1e7))
        .set(&p("attention.layer_norm_rms_epsilon"), f(1e-6))
        .set(&p("rope.dimension_count"), u(16))
        .set(&p("ssm.state_size"), u(32))
        .set(&p("ssm.group_count"), u(1))
        .set(&p("ssm.time_step_rank"), u(2))
        .set(&p("ssm.inner_size"), u(64))
        .set(&p("ssm.conv_kernel"), u(4))
        .set(&p("full_attention_interval"), u(4))
        .set(
            &p("attention.recurrent_layers"),
            Val::ArrBool(vec![true, true, true, false]),
        )
        .set(&p("hyper_connection.count"), u(2))
        .set(&p("hyper_connection.low_rank"), u(4))
        .set(&p("expert_count"), u(4))
        .set(&p("expert_used_count"), u(2))
        .set(&p("expert_feed_forward_length"), u(32))
        .set(&p("expert_shared_feed_forward_length"), u(32))
        .set(&p("attention.indexer.head_count"), u(1))
        .set(&p("attention.indexer.key_length"), u(32))
        .set(&p("attention.indexer.top_k"), u(64))
        .set(&p("attention.compress_ratios"), Val::ArrI32(vec![0, 0, 0, 4]))
        .set(&p("ple.layers"), Val::ArrI32(vec![0]))
        .set(&p("ple.ngram_size"), u(3))
        .set(&p("ple.heads_per_ngram"), u(1))
        .set(&p("embedding_length_per_layer_input"), u(32))
        .set(&p("ple.conv_kernel"), u(2))
        .set(&p("ple.eos_token_id"), u(1))
        .set(&p("ple.layer_multipliers"), Val::ArrU64(vec![3, 5, 7]))
        .set(&p("ple.head_offsets"), Val::ArrI64(vec![0, 10]))
        .set(&p("ple.head_vocab_sizes"), Val::ArrI64(vec![10, 10]))
        .tensor("blk.0.hc_attn_norm.weight", &[128])
        .tensor("token_embd.weight", &[64, 8])
}

/// Qwen4's prediction head file: block 4 of 5, no trunk blocks.
fn qwen4_mtp() -> Builder {
    qwen4()
        .set("qwen4exp.block_count", u(5))
        .set("qwen4exp.nextn_predict_layers", u(1))
        .set(
            "qwen4exp.attention.recurrent_layers",
            Val::ArrBool(vec![true, true, true, false, false]),
        )
        .set("qwen4exp.attention.compress_ratios", Val::ArrI32(vec![0, 0, 0, 4, 4]))
        .untensor("blk.0.hc_attn_norm.weight")
        .tensor("blk.4.hc_attn_norm.weight", &[128])
}

fn assert_error(b: &Builder, expected: &str) {
    let e = b.error();
    assert!(e.contains(expected), "error {e:?} does not contain {expected:?}");
}

// ---- parsing ----

#[test]
fn parses_qwen3() {
    let c = qwen3().parse().unwrap();
    assert_eq!(c.architecture, Architecture::Qwen3);
    assert_eq!(
        (c.embedding_dim, c.layer_count, c.head_count, c.kv_head_count),
        (64, 2, 4, 2)
    );
    assert_eq!(
        (c.head_dim, c.feed_forward_dim, c.context_length, c.vocab_size),
        (32, 128, 4096, 8)
    );
    assert_eq!((c.rope_base, c.rms_epsilon), (1e6, 1e-6));
    assert!(c.rope_neox && !c.gelu && c.kv_head_counts.is_empty());
}

#[test]
fn head_size_defaults_to_embedding_over_heads() {
    let c = qwen3()
        .set("qwen3.embedding_length", u(128))
        .unset("qwen3.attention.key_length")
        .unset("qwen3.attention.value_length")
        .tensor("token_embd.weight", &[128, 8])
        .parse()
        .unwrap();
    assert_eq!(c.head_dim, 32);
}

#[test]
fn parses_llama_and_smollm3_rope() {
    let llama = Builder {
        kv: qwen3()
            .kv
            .into_iter()
            .map(|(k, v)| (k.replace("qwen3", "llama"), v))
            .collect(),
        tensors: qwen3().tensors,
    }
    .set("general.architecture", Val::Str("llama"));
    let c = llama.parse().unwrap();
    assert!(!c.rope_neox);
    assert_eq!(c.no_rope_step, 0);
    let smol = Builder {
        kv: qwen3()
            .kv
            .into_iter()
            .map(|(k, v)| (k.replace("qwen3", "smollm3"), v))
            .collect(),
        tensors: qwen3().tensors,
    }
    .set("general.architecture", Val::Str("smollm3"));
    let c = smol.parse().unwrap();
    assert!(!c.rope_neox);
    assert_eq!(c.no_rope_step, 4);
    assert!(!c.layer_has_rope(3) && c.layer_has_rope(2));
}

#[test]
fn parses_gemma4() {
    let c = gemma4().parse().unwrap();
    assert_eq!(c.sliding_pattern, vec![1, 1, 1, 0, 1, 1]);
    assert_eq!(c.ff_dims, vec![128, 128, 128, 256, 256, 256]);
    assert_eq!(c.feed_forward_dim, 256);
    assert_eq!(
        (c.head_dim, c.head_dim_local, c.kv_from_start, c.ple_dim),
        (64, 32, 4, 16)
    );
    assert_eq!((c.sliding_window, c.rope_base_local, c.final_softcap), (512, 1e4, 30.0));
    assert_eq!(c.embedding_scale, 8.0);
    assert_eq!((c.attention_scale, c.value_norm, c.gelu), (1.0, true, true));
    assert_eq!(c.kv_layer_of(4), 2); // sliding: the last sliding layer before 4
    assert_eq!(c.kv_layer_of(3), 3);
    assert_eq!(c.head_dim_of(0), 32);
    assert_eq!(c.head_dim_of(3), 64);
}

#[test]
fn gemma4_per_layer_kv_heads_and_u32_widths() {
    let c = gemma4()
        .set("gemma4.attention.head_count_kv", Val::ArrI32(vec![1, 1, 1, 2, 1, 1]))
        .set("gemma4.feed_forward_length", Val::ArrU32(vec![128; 6]))
        .parse()
        .unwrap();
    assert_eq!(c.kv_head_counts, vec![1, 1, 1, 2, 1, 1]);
    assert_eq!(c.kv_head_count, 2);
    assert_eq!(c.ff_dims, vec![128; 6]);
}

#[test]
fn parses_gemma3_default_pattern() {
    let b = Builder {
        kv: qwen3()
            .kv
            .into_iter()
            .map(|(k, v)| (k.replace("qwen3", "gemma3"), v))
            .collect(),
        tensors: qwen3().tensors,
    }
    .set("general.architecture", Val::Str("gemma3"))
    .set("gemma3.block_count", u(7))
    .set("gemma3.attention.sliding_window", u(512))
    .set("gemma3.rope.scaling.factor", f(8.0));
    let c = b.parse().unwrap();
    assert_eq!(c.rope_scale, 0.125);
    assert!(c.layer_slides(0) && !c.layer_slides(5) && c.layer_slides(6));
}

#[test]
fn parses_qwen35() {
    let c = qwen35().parse().unwrap();
    assert_eq!(c.kv_head_counts, vec![0, 0, 0, 1]);
    assert!(c.layer_is_recurrent(0) && !c.layer_is_recurrent(3));
    assert_eq!((c.ssm_state, c.ssm_qkv_dim(), c.rope_dim), (32, 2 * 2 * 32 + 64, 32));
    assert!(c.attention_gate && !c.ssm_sigmoid_gate);
}

#[test]
fn qwen35_rope_sections() {
    let c = qwen35()
        .set("qwen35.rope.dimension_sections", Val::ArrI32(vec![11, 11, 10, 0]))
        .parse()
        .unwrap();
    assert_eq!(c.rope_sections, [11, 11, 10, 0]);
    assert_eq!(qwen35().parse().unwrap().rope_sections, [0; 4]);
    let short = qwen35()
        .set("qwen35.rope.dimension_sections", Val::ArrU32(vec![8, 8]))
        .parse()
        .unwrap();
    assert_eq!(short.rope_sections, [8, 8, 0, 0]);
    for (v, want) in [
        (Val::ArrI32(vec![1, 2, 3, 4, 5]), "more than four sections"),
        (Val::ArrI32(vec![1, -2]), "negative value"),
        (Val::ArrU32(vec![1, 1 << 30]), "wider than a head"),
        (Val::ArrF32(vec![1.0]), "not an integer array"),
    ] {
        assert_error(&qwen35().set("qwen35.rope.dimension_sections", v), want);
    }
}

#[test]
fn parses_lfm2() {
    let c = lfm2().parse().unwrap();
    assert_eq!(c.kv_head_counts, vec![0, 1, 0]);
    assert_eq!((c.kv_head_count, c.conv_taps), (1, 3));
    assert!(c.layer_is_conv(0) && !c.layer_is_conv(1));
}

#[test]
fn parses_phi3_longrope() {
    let c = phi3().parse().unwrap();
    assert_eq!(
        (c.rope_dim, c.rope_original_context, c.rope_attn_factor),
        (16, 4096, 1.19)
    );
    assert_eq!(c.rope_factors_short, vec![1.0; 8]);
    assert_eq!(c.rope_factors_long, vec![1.0; 8]);
    assert_eq!(c.rope_factors, c.rope_factors_short);
    assert_error(
        &phi3().untensor("rope_factors_long.weight"),
        "model: missing tensor 'rope_factors_long.weight'",
    );
    assert_error(
        &phi3().tensor("rope_factors_long.weight", &[9]),
        "model: tensor 'rope_factors_long.weight' is not float32 of the expected size",
    );
}

#[test]
fn parses_qwen4() {
    let c = qwen4().parse().unwrap();
    assert_eq!(c.kv_head_counts, vec![0, 0, 0, 1]);
    assert_eq!(
        (c.hc_count, c.residual_dim(), c.expert_used, c.feed_forward_dim),
        (2, 128, 2, 32)
    );
    assert_eq!((c.qsa_block, c.qsa_budget, c.ngram_heads, c.ngram_eos), (4, 64, 2, 1));
    assert_eq!(c.ngram_offsets, vec![0, 10]);
    assert!(!c.mtp && c.has_ngram());
    let c = qwen4().parse_with(Options { qsa_budget: Some(8) }).unwrap();
    assert_eq!(c.qsa_budget, 8);
}

#[test]
fn parses_qwen4_prediction_head() {
    let c = qwen4_mtp().parse().unwrap();
    assert!(c.mtp);
    assert_eq!((c.mtp_block, c.layer_count, c.kv_head_counts.clone()), (4, 1, vec![1]));
    assert!(!c.has_recurrent() && !c.has_ngram());
    assert_error(
        &qwen4_mtp().set("qwen4exp.nextn_predict_layers", u(2)),
        "qwen4: one prediction-head layer",
    );
    assert_error(
        &qwen4_mtp().set("qwen4exp.nextn_predict_layers", u(6)),
        "qwen4: more prediction-head layers",
    );
    assert_error(
        &qwen4_mtp().set("qwen4exp.attention.compress_ratios", Val::ArrI32(vec![0, 0, 0, 4])),
        "qwen4: compress_ratios is too short",
    );
}

#[test]
fn messages_of_the_cpp_parser() {
    assert_error(
        &qwen3().set("general.architecture", Val::Str("gpt2")),
        "model: unsupported architecture 'gpt2'; qwen3, qwen2, llama, gemma3, gemma4, bitnet, phi3, lfm2, smollm3, \
         qwen35, qwen4exp, inkling2_loop and muse-glimmer are supported",
    );
    assert_error(
        &qwen3().unset("general.architecture"),
        "unsupported architecture '(none)'",
    );
    assert_error(
        &qwen3().unset("qwen3.block_count"),
        "model: missing metadata 'qwen3.block_count'",
    );
    // Exactly typed, as the C++ get<T>.
    assert_error(
        &qwen3().set("qwen3.block_count", Val::I32(2)),
        "model: missing metadata 'qwen3.block_count'",
    );
    assert_error(
        &qwen3().set("qwen3.rope.freq_base", u(1)),
        "model: missing metadata 'qwen3.rope.freq_base'",
    );
    assert_eq!(
        qwen3().set("qwen3.embedding_length", u(0)).error(),
        "model: a model dimension is zero"
    );
    assert_error(
        &qwen3().set("qwen3.attention.head_count_kv", u(3)),
        "head_count is not a multiple of head_count_kv",
    );
    assert_error(
        &qwen3()
            .set("qwen3.attention.head_count", u(68))
            .set("qwen3.attention.head_count_kv", u(4)),
        "more than 16 query heads per key/value head is not supported",
    );
    assert_error(
        &qwen3().set("qwen3.attention.key_length", u(48)),
        "head size must be a non-zero multiple of 32",
    );
    assert_error(
        &qwen3().set("qwen3.attention.value_length", u(64)),
        "model: key and value head sizes differ",
    );
    assert_error(
        &qwen3().untensor("token_embd.weight"),
        "model: missing or misshapen token_embd.weight",
    );
    assert_error(
        &qwen3().tensor("token_embd.weight", &[32, 8]),
        "model: missing or misshapen token_embd.weight",
    );
    assert_error(
        &qwen3().tensor("token_embd.weight", &[64, 0]),
        "model: invalid vocabulary size",
    );
    assert_error(
        &qwen3().set("qwen3.attention.head_count_kv", Val::ArrI32(vec![2])),
        "model: head_count_kv array length",
    );
    assert_error(
        &qwen3().set("qwen3.attention.head_count_kv", Val::ArrF32(vec![2.0, 2.0])),
        "gguf: array element type mismatch",
    );
}

#[test]
fn gemma4_messages() {
    assert_error(
        &gemma4().set("gemma4.attention.sliding_window_pattern", Val::ArrI32(vec![1; 6])),
        "model: sliding_window_pattern is not a bool array",
    );
    assert_error(
        &gemma4().set("gemma4.attention.sliding_window_pattern", Val::ArrBool(vec![true; 5])),
        "model: sliding window pattern length",
    );
    assert_error(
        &gemma4().set(
            "gemma4.feed_forward_length",
            Val::ArrI32(vec![128, 128, 0, 128, 128, 128]),
        ),
        "model: non-positive feed-forward width",
    );
    assert_error(
        &gemma4().set("gemma4.feed_forward_length", Val::ArrI32(vec![128; 5])),
        "model: feed_forward_length array length",
    );
    assert_error(
        &gemma4().set("gemma4.attention.shared_kv_layers", u(5)),
        "model: more shared K/V layers than layers",
    );
    assert_error(
        &gemma4().set("gemma4.attention.shared_kv_layers", u(u32::MAX - 1)),
        "model: more shared K/V layers than layers",
    );
    assert_error(
        &gemma4().set("gemma4.attention.key_length_swa", u(96)),
        "the sliding layers' head size must be a multiple of 32 no larger than the global one",
    );
    // An empty I32 array falls through to the u32 reading, as in C++.
    assert_error(
        &gemma4().set("gemma4.feed_forward_length", Val::ArrI32(vec![])),
        "gguf: array element type mismatch",
    );
}

#[test]
fn lfm2_and_qwen35_messages() {
    assert_error(
        &lfm2().set("lfm2.shortconv.l_cache", u(9)),
        "model: unsupported short-convolution width",
    );
    assert_error(
        &lfm2().unset("lfm2.shortconv.l_cache"),
        "model: unsupported short-convolution width",
    );
    assert_error(
        &lfm2().set("lfm2.attention.head_count_kv", Val::ArrI32(vec![0, 0, 0])),
        "a model dimension is zero",
    );
    assert_error(
        &qwen35().unset("qwen35.full_attention_interval"),
        "qwen35: full_attention_interval is missing",
    );
    for (k, v) in [
        ("ssm.time_step_rank", 0),
        ("ssm.time_step_rank", 3),
        ("ssm.group_count", 1),
        ("ssm.conv_kernel", 1),
        ("ssm.conv_kernel", 9),
        ("ssm.state_size", 16),
    ] {
        assert_error(
            &qwen35().set(&format!("qwen35.{k}"), u(v)),
            "qwen35: unsupported DeltaNet shape",
        );
    }
    // A layer without key/value heads outside LFM2 and Qwen3.5.
    assert_error(
        &qwen3().set("qwen3.attention.head_count_kv", Val::ArrU32(vec![2, 0])),
        "head_count is not a multiple of head_count_kv",
    );
}

#[test]
fn qwen4_messages() {
    let q = |k: &str, v: Val| qwen4().set(&format!("qwen4exp.{k}"), v);
    assert_error(
        &q("attention.value_length", u(64)),
        "qwen4: key and value head sizes differ",
    );
    assert_error(&q("context_length", u(0)), "qwen4: a model dimension is zero");
    for v in [0, 15, 48] {
        assert_error(
            &q("rope.dimension_count", u(v)),
            "qwen4: unsupported head or rotary size",
        );
    }
    for (heads, kv) in [(3, 2), (34, 2)] {
        assert_error(
            &q("attention.head_count", u(heads)).set("qwen4exp.attention.head_count_kv", u(kv)),
            "qwen4: unsupported query heads per key/value head",
        );
    }
    assert_error(&q("ssm.time_step_rank", u(3)), "qwen4: unsupported DeltaNet shape");
    assert_error(
        &q("ssm.state_size", u(512)).set("qwen4exp.ssm.inner_size", u(1024)),
        "qwen4: unsupported DeltaNet shape",
    );
    assert_error(
        &q("full_attention_interval", u(0)),
        "qwen4: full_attention_interval is zero",
    );
    assert_error(
        &q("attention.recurrent_layers", Val::ArrBool(vec![true; 3])),
        "qwen4: recurrent_layers is too short",
    );
    assert_error(
        &q("attention.recurrent_layers", Val::ArrBool(vec![true; 4])),
        "qwen4: recurrent_layers disagrees with full_attention_interval",
    );
    assert_error(
        &q("hyper_connection.count", u(17)),
        "qwen4: unsupported hyper-connection shape",
    );
    assert_error(&q("expert_used_count", u(5)), "qwen4: unsupported expert shape");
    assert_error(
        &q("attention.compress_ratios", Val::ArrI32(vec![0, 0, 4, 4])),
        "qwen4: sparse attention is expected",
    );
    assert_error(
        &q("attention.compress_ratios", Val::ArrI32(vec![0, 0, -1, 4])),
        "model: negative value in",
    );
    assert_error(
        &q("attention.compress_ratios", Val::ArrF32(vec![0.0; 4])),
        "is not an integer array",
    );
    assert_error(
        &q("attention.compress_ratios", u(4)),
        "model: missing metadata 'qwen4exp.attention.compress_ratios'",
    );
    assert_error(
        &q("attention.compress_ratios", Val::ArrU64(vec![0, 0, 0, (1 << 32) + 4])),
        "unsupported sparse",
    );
    assert_error(
        &q("attention.indexer.top_k", u(66)),
        "qwen4: unsupported sparse attention shape",
    );
    assert_error(
        &q("attention.indexer.key_length", u(8)),
        "qwen4: unsupported sparse attention shape",
    );
    assert_error(
        &q("ple.layers", Val::ArrI32(vec![3])),
        "qwen4: one n-gram embedding layer",
    );
    assert_error(&q("ple.ngram_size", u(9)), "qwen4: unsupported n-gram embedding shape");
    assert_error(
        &q("ple.head_vocab_sizes", Val::ArrI64(vec![10, 0])),
        "qwen4: an n-gram head has no rows",
    );
    assert_error(
        &qwen4().tensor("token_embd.weight", &[64, 0]),
        "qwen4: missing or misshapen token_embd.weight",
    );
    let e = qwen4().parse_with(Options { qsa_budget: Some(0) }).unwrap_err();
    assert_eq!(e, "model: qwen4: unsupported sparse attention shape");
}

// ---- validation: one test per rule ----

#[test]
fn bounds_on_sizes() {
    assert_error(
        &qwen3().set("qwen3.block_count", u(1025)),
        "qwen3.block_count: 1025 is more than the supported 1024",
    );
    assert_error(&qwen3().set("qwen3.block_count", u(u32::MAX)), "qwen3.block_count");
    assert_error(
        &qwen4().set("qwen4exp.block_count", u(u32::MAX)),
        "qwen4exp.block_count: 4294967295 is more than",
    );
    assert_error(
        &qwen3()
            .set("qwen3.embedding_length", u(1 << 17))
            .tensor("token_embd.weight", &[1 << 17, 1]),
        "qwen3.embedding_length: 131072 is more than",
    );
    assert_error(
        &qwen3()
            .set("qwen3.attention.head_count", u(2048))
            .set("qwen3.attention.head_count_kv", u(128)),
        "qwen3.attention.head_count: 2048 is more than",
    );
    assert_error(
        &qwen3()
            .set("qwen3.attention.key_length", u(2048))
            .set("qwen3.attention.value_length", u(2048)),
        "qwen3.attention.key_length: 2048 is more than",
    );
    assert_error(
        &qwen3().set("qwen3.feed_forward_length", u(u32::MAX)),
        "qwen3.feed_forward_length",
    );
    assert_error(
        &qwen3().set("qwen3.context_length", u(u32::MAX)),
        "qwen3.context_length",
    );
    assert_error(
        &gemma4().set("gemma4.embedding_length_per_layer_input", u(1 << 20)),
        "per_layer_input",
    );
    assert_error(
        &gemma4().set(
            "gemma4.feed_forward_length",
            Val::ArrU32(vec![128, 128, 128, 1 << 21, 128, 128]),
        ),
        "gemma4.feed_forward_length: 2097152 is more than",
    );
    // (The vocabulary bound needs a 2^31-row embedding: not built here.)
}

#[test]
fn qwen4_bounds() {
    let q = |k: &str, v: u32| qwen4().set(&format!("qwen4exp.{k}"), u(v));
    assert_error(&q("expert_count", 1 << 13), "qwen4exp.expert_count");
    assert_error(
        &q("expert_feed_forward_length", 1 << 21),
        "qwen4exp.expert_feed_forward_length",
    );
    assert_error(
        &q("expert_shared_feed_forward_length", 1 << 21),
        "qwen4exp.expert_shared_feed_forward_length",
    );
    assert_error(
        &q("hyper_connection.low_rank", 1 << 15),
        "qwen4exp.hyper_connection.low_rank",
    );
    assert_error(
        &q("attention.indexer.head_count", 1 << 11),
        "qwen4exp.attention.indexer.head_count",
    );
    assert_error(
        &q("attention.indexer.key_length", 1 << 11),
        "qwen4exp.attention.indexer.key_length",
    );
    assert_error(
        &q("attention.indexer.top_k", 1 << 25),
        "qwen4exp.attention.indexer.top_k",
    );
    assert_error(
        &qwen4()
            .set(
                "qwen4exp.attention.compress_ratios",
                Val::ArrU32(vec![0, 0, 0, 1 << 17]),
            )
            .set("qwen4exp.attention.indexer.top_k", u(1 << 17)),
        "qwen4exp.attention.compress_ratios: 131072 is more than",
    );
}

#[test]
fn qwen4_rope_fits_the_pooled_key_rotation() {
    // A 1024-wide head with all of it rotated: qsa_select's rope[512] would overflow.
    let b = qwen4()
        .set("qwen4exp.attention.key_length", u(1024))
        .set("qwen4exp.attention.value_length", u(1024))
        .set("qwen4exp.rope.dimension_count", u(1024))
        .set("qwen4exp.attention.indexer.key_length", u(1024));
    assert_error(&b, "qwen4exp.rope.dimension_count: 1024 is more than the supported 512");
}

#[test]
fn ngram_head_count_does_not_wrap() {
    // 7 * per_gram wraps to 64 in 32 bits (per_gram = 64 / 7 mod 2^32): the C++
    // parser accepted it with 64 heads of 32 = 64... here, the product is exact.
    let inverse_of_7: u64 = (1..7u64).map(|k| (k << 32) + 1).find(|n| n % 7 == 0).unwrap() / 7;
    let per_gram = (64 * inverse_of_7 % (1 << 32)) as u32;
    assert_eq!(7u32.wrapping_mul(per_gram), 64);
    let b = qwen4()
        .set("qwen4exp.embedding_length", u(2048))
        .set("qwen4exp.ple.ngram_size", u(8))
        .set("qwen4exp.ple.heads_per_ngram", u(per_gram))
        .set("qwen4exp.ple.layer_multipliers", Val::ArrU64(vec![3; 8]))
        .set("qwen4exp.ple.head_offsets", Val::ArrU64(vec![0; 64]))
        .set("qwen4exp.ple.head_vocab_sizes", Val::ArrU64(vec![1; 64]))
        .tensor("token_embd.weight", &[2048, 8]);
    assert_error(&b, "qwen4: unsupported n-gram embedding shape");
}

#[test]
fn ngram_rows_do_not_wrap() {
    let b = qwen4().set("qwen4exp.ple.head_offsets", Val::ArrU64(vec![0, u64::MAX]));
    assert_error(&b, "qwen4exp.ple.head_offsets: n-gram head 1's rows end past");
    let b = qwen4().set("qwen4exp.ple.head_vocab_sizes", Val::ArrU64(vec![1 << 41, 1]));
    assert_error(&b, "n-gram head 0's rows end past");
}

#[test]
fn ngram_heads_divisible_by_orders() {
    // Unreachable through parsing (the product is exact); the rule stands for hand-made configs.
    let mut c = qwen4().parse().unwrap();
    c.ngram_heads = 3;
    c.ngram_offsets = vec![0; 3];
    c.ngram_vocab = vec![1; 3];
    assert!(c.validate().unwrap_err().contains("heads are not a multiple"));
}

#[test]
fn floats_must_be_finite_and_positive() {
    for v in [0.0, -1e-6, f32::NAN, f32::INFINITY] {
        assert_error(
            &qwen3().set("qwen3.attention.layer_norm_rms_epsilon", f(v)),
            "qwen3.attention.layer_norm_rms_epsilon",
        );
        assert_error(&qwen3().set("qwen3.rope.freq_base", f(v)), "qwen3.rope.freq_base");
        assert_error(
            &gemma4().set("gemma4.rope.freq_base_swa", f(v)),
            "gemma4.rope.freq_base_swa",
        );
        assert_error(
            &phi3().set("phi3.rope.scaling.attn_factor", f(v)),
            "phi3.rope.scaling.attn_factor",
        );
    }
    assert_error(
        &gemma4().set("gemma4.rope.scaling.factor", f(0.0)),
        "gemma4.rope.scaling.factor",
    );
    assert_error(
        &gemma4().set("gemma4.rope.scaling.factor", f(-2.0)),
        "gemma4.rope.scaling.factor",
    );
    assert_error(
        &gemma4().set("gemma4.final_logit_softcapping", f(f32::NAN)),
        "final_logit_softcapping",
    );
    assert_error(
        &gemma4().set("gemma4.final_logit_softcapping", f(-1.0)),
        "final_logit_softcapping",
    );
}

#[test]
fn rope_factors_must_be_positive() {
    let mut c = phi3().parse().unwrap();
    c.rope_factors_long[3] = 0.0;
    assert!(c.validate().unwrap_err().contains("rope_factors_long.weight"));
}

#[test]
fn rotary_width_fits_the_head() {
    assert_error(
        &phi3()
            .set("phi3.rope.dimension_count", u(64))
            .tensor("rope_factors_short.weight", &[32])
            .tensor("rope_factors_long.weight", &[32]),
        "phi3.rope.dimension_count: 64 must be even and no larger than the head size 32",
    );
    assert_error(
        &phi3()
            .set("phi3.rope.dimension_count", u(15))
            .tensor("rope_factors_short.weight", &[7])
            .tensor("rope_factors_long.weight", &[7]),
        "phi3.rope.dimension_count: 15 must be even",
    );
    assert_error(
        &qwen35().set("qwen35.rope.dimension_count", u(96)),
        "qwen35.rope.dimension_count: 96",
    );
}

#[test]
fn sliding_layers_need_a_window() {
    assert_error(
        &gemma4().unset("gemma4.attention.sliding_window"),
        "gemma4.attention.sliding_window: missing or zero",
    );
    // No pattern and no window: no layer slides, which is fine.
    gemma4()
        .unset("gemma4.attention.sliding_window")
        .unset("gemma4.attention.sliding_window_pattern")
        .unset("gemma4.attention.shared_kv_layers")
        .parse()
        .unwrap();
}

#[test]
fn shared_kv_reads_a_layer_of_its_kind() {
    // Layer 3 (global) shares from 4 - 1 = 3: but with kv_from_start 4 the
    // global source is layer 3 itself; make layer 3 sliding: 4 and 5 then read a sliding 3 / 2.
    let b = gemma4().set(
        "gemma4.attention.sliding_window_pattern",
        Val::ArrBool(vec![true, true, false, true, false, true]),
    );
    // kv_from_start = 4: layer 4 (global) reads 3 (sliding).
    assert_error(
        &b,
        "gemma4.attention.shared_kv_layers: layer 4 would share the K/V cache of layer 3",
    );
    // Different key/value head counts.
    let b = gemma4().set("gemma4.attention.head_count_kv", Val::ArrI32(vec![1, 1, 2, 1, 1, 1]));
    assert_error(&b, "layer 4 would share the K/V cache of layer 2");
    // shared_kv_layers leaves fewer than 2 own layers.
    assert_error(
        &gemma4().set("gemma4.attention.shared_kv_layers", u(5)),
        "more shared K/V layers than layers",
    );
    let mut c = gemma4().parse().unwrap();
    c.kv_from_start = 1;
    assert!(c.validate().unwrap_err().contains("leaves 1 own K/V layers"));
}

#[test]
fn per_layer_arrays_cover_the_layers() {
    let mut c = gemma4().parse().unwrap();
    c.ff_dims.pop();
    assert!(
        c.validate()
            .unwrap_err()
            .contains("feed_forward_length: 5 entries for 6 layers")
    );
    let mut c = gemma4().parse().unwrap();
    c.sliding_pattern.push(0);
    assert!(c.validate().unwrap_err().contains("sliding_window_pattern: 7 entries"));
    let mut c = lfm2().parse().unwrap();
    c.kv_head_counts.pop();
    assert!(
        c.validate()
            .unwrap_err()
            .contains("head_count_kv: 2 entries for 3 layers")
    );
}

#[test]
fn zero_feed_forward_width_is_refused_in_any_type() {
    assert_error(
        &gemma4().set(
            "gemma4.feed_forward_length",
            Val::ArrU32(vec![128, 0, 128, 128, 128, 128]),
        ),
        "model: non-positive feed-forward width",
    );
}

#[test]
fn qwen35_state_fits_the_stack_arrays() {
    let b = qwen35()
        .set("qwen35.ssm.state_size", u(512))
        .set("qwen35.ssm.inner_size", u(1024))
        .set("qwen35.embedding_length", u(64));
    assert_eq!(
        b.error(),
        "model: qwen35: a DeltaNet state wider than 256 is not supported"
    );
    assert_error(
        &qwen35()
            .set("qwen35.ssm.group_count", u(2048))
            .set("qwen35.ssm.time_step_rank", u(2048))
            .set("qwen35.ssm.inner_size", u(2048 * 32)),
        "qwen35.ssm.time_step_rank: 2048 is more than",
    );
}

#[test]
fn deltanet_state_is_not_empty() {
    let b = qwen35()
        .set("qwen35.ssm.state_size", u(0))
        .set("qwen35.ssm.inner_size", u(0));
    assert_eq!(b.error(), "model: qwen35.ssm.state_size: zero");
}

#[test]
fn every_shape_validates() {
    for b in [qwen3(), gemma4(), qwen35(), lfm2(), phi3(), qwen4(), qwen4_mtp()] {
        b.parse().unwrap().validate().unwrap();
    }
}

// ---- the real models ----

/// A read-only memory map of a file (only the pages read are loaded).
struct Map {
    ptr: *mut libc::c_void,
    len: usize,
}

impl Map {
    fn open(path: &std::path::Path) -> Option<Map> {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path).ok()?;
        let len = file.metadata().ok()?.len() as usize;
        // SAFETY: a private read-only mapping of a file opened for reading; unmapped in drop.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        (ptr != libc::MAP_FAILED).then_some(Map { ptr, len })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping is `len` readable bytes while self lives.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: mapped in open with this length.
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}

/// Every model in ../models (or BRISK_TEST_MODELS) parses and validates: no
/// real file is refused. A split model is looked up across its shards.
#[test]
fn real_models_validate() {
    let dir =
        std::env::var("BRISK_TEST_MODELS").unwrap_or_else(|_| format!("{}/../models", env!("CARGO_MANIFEST_DIR")));
    let Ok(entries) = std::fs::read_dir(&dir) else {
        eprintln!("{dir} not found: skipped");
        return;
    };
    let mut names: Vec<String> = entries
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        // (vision projectors, "mmproj" files, are not models)
        .filter(|n| {
            (n.ends_with(".gguf") && !n.contains("-0000") || n.contains("-00001-of-")) && !n.starts_with("mmproj")
        })
        .collect();
    names.sort();
    let dir = std::path::Path::new(&dir);
    for name in &names {
        let mut maps = vec![Map::open(&dir.join(name)).expect("mapped")];
        if let Some(at) = name.find("-00001-of-") {
            let total: usize = name[at + 10..at + 15].parse().unwrap();
            for i in 2..=total {
                let shard = format!("{}-{i:05}-of-{total:05}.gguf", &name[..at]);
                maps.push(Map::open(&dir.join(shard)).expect("shard mapped"));
            }
        }
        let files: Vec<Gguf> = maps.iter().map(|m| Gguf::parse(m.bytes()).expect("parses")).collect();
        let lookup = |n: &str| files.iter().find_map(|f| tensor_of(f, n));
        let c = parse(&files[0], lookup, Options::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        eprintln!(
            "{name}: {:?} layers {} embd {} heads {}/{} head {} ff {} ctx {} vocab {}",
            c.architecture,
            c.layer_count,
            c.embedding_dim,
            c.head_count,
            c.kv_head_count,
            c.head_dim,
            c.feed_forward_dim,
            c.context_length,
            c.vocab_size
        );
    }
}

/// An Inkling 2 shaped model: 64 wide, 6 layers (the last of each three full
/// attention), 2 query heads of 32 over 1 key/value head, a loop core of
/// layers 2-3 run 3 times, 10 embedding rows for 8 tokens.
fn inkling2() -> Builder {
    let p = |k: &str| format!("inkling2_loop.{k}");
    Builder::new("inkling2_loop")
        .set(&p("embedding_length"), u(64))
        .set(&p("block_count"), u(6))
        .set(&p("context_length"), u(1 << 20))
        .set(&p("attention.head_count"), Val::ArrI32(vec![2; 6]))
        .set(&p("attention.head_count_kv"), Val::ArrI32(vec![1; 6]))
        .set(&p("attention.key_length"), u(32))
        .set(&p("attention.value_length"), u(32))
        .set(&p("attention.layer_norm_rms_epsilon"), f(1e-6))
        .set(&p("expert_count"), u(4))
        .set(&p("expert_used_count"), u(2))
        .set(&p("expert_feed_forward_length"), u(64))
        .set(&p("vocab_size"), u(10))
        .set(&p("vocab_size_unpadded"), u(8))
        .set(&p("rope.dimension_count"), u(0))
        .set(&p("attention.sliding_window"), u(16))
        .set(
            &p("attention.sliding_window_pattern"),
            Val::ArrBool(vec![true, true, false, true, true, false]),
        )
        .set(&p("shortconv.l_cache"), u(4))
        .set(&p("expert_weights_scale"), f(8.0))
        .set(&p("activation.situ_beta"), f(4.0))
        .set(&p("activation.situ_linear_beta"), f(25.0))
        .set(&p("attn_res.block_size"), u(2))
        .set(&p("final_logit_softcapping"), f(30.0))
        .set(&p("attention.relative_length"), u(16))
        .set(&p("attention.relative_extent"), u(32))
        .set(&p("attention.qk_clip"), f(22.6))
        .set(&p("attention.relative_clip"), f(8.0))
        .set(&p("attention.log_scale_floor"), u(8192))
        .set(&p("attention.log_scale_alpha"), f(0.1))
        .set(&p("loop.start"), u(2))
        .set(&p("loop.end"), u(4))
        .set(&p("loop.count"), u(3))
        .set(&p("loop.gate_rank"), u(8))
        .tensor("token_embd.weight", &[64, 10])
}

#[test]
fn parses_inkling2() {
    let c = inkling2().parse().unwrap();
    assert_eq!(c.architecture, Architecture::Inkling2);
    assert_eq!((c.vocab_size, c.inkling.vocab_padded), (8, 10));
    assert_eq!((c.head_count, c.kv_head_count, c.head_dim), (2, 1, 32));
    assert_eq!((c.expert_count, c.expert_used, c.expert_ff), (4, 2, 64));
    assert_eq!(c.final_softcap, 30.0);
    assert!(c.layer_slides(0) && !c.layer_slides(2) && !c.layer_slides(5));
    let k = &c.inkling;
    assert_eq!(k.slots(c.layer_count), 10);
    // slots 6-7 repeat layers 2-3 for pass 1, 8-9 for pass 2
    let layers: Vec<usize> = (0..10).map(|s| k.layer_of_slot(6, s)).collect();
    assert_eq!(layers, vec![0, 1, 2, 3, 4, 5, 2, 3, 2, 3]);
    assert_eq!((k.slot_of(6, 3, 0), k.slot_of(6, 2, 1), k.slot_of(6, 3, 2)), (3, 6, 9));
    // a fixed loop needs two passes
    let c = inkling2().set("inkling2_loop.loop.count", u(1));
    assert_error(
        &c,
        "inkling2_loop: invalid loop core [2, 4) with block size 2, 1 passes",
    );
}

#[test]
fn inkling2_messages() {
    let k = |key: &str, v: Val| inkling2().set(&format!("inkling2_loop.{key}"), v);
    let dims = "inkling2: invalid dimensions, vocabulary, or layer pattern";
    for (key, v) in [
        ("attention.relative_length", u(0)),
        ("attention.relative_extent", u(0)),
        ("attention.sliding_window", u(0)),
        ("attn_res.block_size", u(0)),
        ("attention.log_scale_floor", u(0)),
        ("shortconv.l_cache", u(1)),
        ("shortconv.l_cache", u(65)),
        ("vocab_size_unpadded", u(0)),
        ("vocab_size_unpadded", u(11)),
        ("attention.sliding_window_pattern", Val::ArrBool(vec![true; 5])),
    ] {
        assert_error(&k(key, v), dims);
    }
    let positive = "inkling2: normalization, clipping and scaling parameters must be finite and positive";
    for key in [
        "attention.qk_clip",
        "attention.relative_clip",
        "activation.situ_beta",
        "activation.situ_linear_beta",
        "attention.layer_norm_rms_epsilon",
    ] {
        for v in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_error(&k(key, f(v)), positive);
        }
    }
    assert_error(
        &k("attention.log_scale_alpha", f(-0.5)),
        "inkling2: invalid logarithmic scale",
    );
    assert_error(
        &k("expert_weights_scale", f(f32::NAN)),
        "inkling2: the expert weights scale is not finite",
    );
    let core = "inkling2_loop: invalid loop core";
    for (key, v) in [
        ("loop.start", u(0)),
        ("loop.start", u(1)),
        ("loop.start", u(4)),
        ("loop.end", u(5)),
        ("loop.end", u(8)),
        ("loop.count", u(1)),
        ("loop.gate_rank", u(0)),
        ("nextn_predict_layers", u(1)),
    ] {
        assert_error(&k(key, v), core);
    }
    assert_error(
        &k("loop.count", u(300)),
        "inkling2_loop: 604 cache slots exceed the maximum of 512",
    );
    assert_error(
        &k("attention.head_count", Val::ArrI32(vec![2, 2, 2, 2, 2, 4])),
        "inkling2: per-layer attention.head_count values that differ are not supported",
    );
    assert_error(
        &k("attention.head_count_kv", Val::ArrI32(vec![1; 5])),
        "inkling2_loop.attention.head_count_kv: 5 entries for 6 layers",
    );
    assert_error(
        &k("attention.head_count", Val::ArrI32(vec![3; 6]))
            .set("inkling2_loop.attention.head_count_kv", Val::ArrI32(vec![2; 6])),
        "inkling2: unsupported query heads per key/value head",
    );
    assert_error(
        &k("attention.key_length", u(48)).set("inkling2_loop.attention.value_length", u(48)),
        "head size must be a non-zero multiple of 32",
    );
    assert_error(
        &k("attention.value_length", u(64)),
        "inkling2: the key and value head sizes differ",
    );
    assert_error(
        &k("rope.dimension_count", u(32)),
        "inkling2: rotary embeddings are not expected",
    );
    assert_error(&k("expert_used_count", u(5)), "inkling2: unsupported expert shape");
    assert_error(&k("expert_count", u(0)), "inkling2: unsupported expert shape");
    assert_error(
        &k("vocab_size", u(12)),
        "inkling2: missing or misshapen token_embd.weight",
    );
    assert_error(
        &inkling2().unset("inkling2_loop.attention.qk_clip"),
        "missing metadata 'inkling2_loop.attention.qk_clip'",
    );
    assert_error(
        &k("attention.relative_length", u(1 << 11)),
        "inkling2_loop.attention.relative_length: 2048 is more than the supported 1024",
    );
    assert_error(
        &k("loop.gate_rank", u(1 << 20)),
        "inkling2_loop.loop.gate_rank: 1048576 is more than the supported 16384",
    );
}
