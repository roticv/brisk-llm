//! Any request body rendered into each chat format's prompt, as the server
//! does: it must render or fail with an error. The same bytes go through
//! Gemma 4's tool-argument parser and the streaming UTF-8 boundary.
//! Run: cargo +nightly fuzz run chat_request -- -max_len=4096
#![no_main]

use brisk_rs::chat::{self, ChatFile, json};
use brisk_rs::server::generate::{complete_utf8_prefix, trim};
use brisk_rs::server::request::render_chat_request;
use libfuzzer_sys::fuzz_target;

/// A template marker per chat format (format detection reads these).
const TEMPLATES: [(&[u8], &[u8]); 13] = [
    (b"<|im_start|>", b"qwen2"),
    (b"<|im_start|><think>", b"qwen3"),
    (b"<|im_start|>Reasoning Mode:", b"smollm3"),
    (b"<|im_start|><function=", b"qwen35"),
    (b"<|im_start|>Reasoning effort is set to", b"qwen4exp"),
    (b"<|start_header_id|>", b"llama"),
    (b"<start_of_turn>", b"gemma3"),
    (b"<|turn>", b"gemma4"),
    (b"[INST]", b"llama"),
    (b"<|assistant|><|end|>", b"phi3"),
    ("<｜User｜>".as_bytes(), b"qwen2"),
    (b"capitalize", b"bitnet"),
    (b"", b"lfm2"),
];

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let (template, architecture) = TEMPLATES[usize::from(selector) % TEMPLATES.len()];
    let file = ChatFile {
        template,
        architecture: Some(architecture),
    };
    if let Ok(request) = json::parse_or_error(body) {
        let _ = render_chat_request(&file, &request);
    }
    let _ = chat::gemma4_arguments_to_json(body);
    let cut = complete_utf8_prefix(body);
    assert!(cut <= body.len());
    let _ = trim(body);
});
