//! Any text through the tokenizers of real vocabularies (byte-level BPE with the
//! Qwen2, Llama 3 and GPT-4o pre-tokenizers, SentencePiece, Gemma 4's raw BPE),
//! and through every pre-tokenizer. Byte-level BPE must decode back to the exact
//! input; every pre-tokenizer's words must cover the text, in order.
//! The models come from BRISK_FUZZ_MODELS (default ../../models), memory-mapped, so
//! only their vocabulary pages are read. Missing files are skipped.
//! Run: cargo +nightly fuzz run tokenize -- -max_len=2048
#![no_main]

use std::sync::OnceLock;

use brisk_rs::gguf::Gguf;
use brisk_rs::tokenizer::{PreTokenizer, Tokenizer, pretokenize};
use libfuzzer_sys::fuzz_target;

/// (file, byte-level BPE: decode(encode(x)) == x)
const MODELS: [(&str, bool); 5] = [
    ("Qwen3-0.6B-Q4_0.gguf", true),
    ("Llama-3.2-1B-Instruct-Q4_K_M.gguf", true),
    ("Phi-4-mini-instruct-Q4_K_M.gguf", true),
    ("gemma-3-1b-it-Q4_K_M.gguf", false),
    ("gemma-4-E2B-it-Q4_0.gguf", false),
];

fn tokenizers() -> &'static Vec<(Tokenizer, bool)> {
    static ALL: OnceLock<Vec<(Tokenizer, bool)>> = OnceLock::new();
    ALL.get_or_init(|| {
        let dir = std::env::var("BRISK_FUZZ_MODELS").unwrap_or_else(|_| "../../models".to_string());
        let mut out = Vec::new();
        for (file, byte_level) in MODELS {
            let Ok(f) = std::fs::File::open(format!("{dir}/{file}")) else {
                eprintln!("tokenize: {dir}/{file} not found, skipped");
                continue;
            };
            // SAFETY: the file is only read, and not modified while the fuzzer runs.
            let map = unsafe { memmap2::Mmap::map(&f) }.expect("mmap");
            let gguf = Gguf::parse(&map).expect("a model file parses");
            out.push((Tokenizer::new(&gguf).expect("its tokenizer loads"), byte_level));
        }
        out
    })
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, text)) = data.split_first() else {
        return;
    };
    for v in 0..8 {
        let Some(pre) = PreTokenizer::from_u32(v) else {
            continue;
        };
        let words = pretokenize(text, pre);
        assert_eq!(words.concat(), text, "{pre:?} words do not cover the text");
    }
    let all = tokenizers();
    if all.is_empty() {
        return;
    }
    let (tokenizer, byte_level) = &all[usize::from(selector) % all.len()];
    let parse_special = selector & 0x80 != 0;
    let ids = tokenizer.encode(text, parse_special);
    let decoded = tokenizer.decode(&ids).expect("encode gives valid ids");
    if *byte_level {
        assert_eq!(decoded, text, "byte-level BPE does not round-trip");
    }
});
