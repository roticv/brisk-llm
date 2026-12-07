//! Any input must parse or fail with an error: never panic or read out of bounds.
//! Run: cargo +nightly fuzz run gguf_parse ../tests/fuzz_corpus -- -max_len=4096 -max_total_time=60
#![no_main]

use brisk_rs::gguf::{Gguf, Value};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(file) = Gguf::parse(data) {
        // The accessors must be safe on anything that parsed.
        for (_, value) in &file.metadata {
            if let Value::Array(a) = value {
                let _ = a.strings();
                let _ = a.values::<f32>();
                let _ = a.values::<u32>();
            }
        }
        for t in &file.tensors {
            let _ = t.n_elements();
            let _ = t.data.first();
        }
    }
});
