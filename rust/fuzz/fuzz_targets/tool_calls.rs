//! Model output parsed into OpenAI tool_calls (Qwen's <tool_call> blocks,
//! Qwen3.5's <function=...> blocks, Llama 3's whole-answer calls): a model can
//! write anything, so any output must parse or stay content.
//! Run: cargo +nightly fuzz run tool_calls -- -max_len=4096
#![no_main]

use brisk_rs::server::generate::{Generated, tool_calls_of};
use brisk_rs::server::request::Request;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&selector, output)) = data.split_first() else {
        return;
    };
    // Blocks separated by NUL bytes are separate calls; the selector picks the request's shape.
    let calls: Vec<Vec<u8>> = output.split(|&b| b == 0).map(<[u8]>::to_vec).collect();
    let mut g = Generated {
        text: output.to_vec(),
        reasoning: Vec::new(),
        calls,
        tokens: 0,
        finish_reason: "stop",
        reused: 0,
        prompt_seconds: 0.0,
        gen_seconds: 0.0,
    };
    let r = Request {
        tools: true,
        tool_names: vec![b"get_weather".to_vec(), b"search".to_vec()],
        hold_content: selector & 1 != 0,
        ..Default::default()
    };
    let _ = tool_calls_of(&mut g, &r, "call");
});
