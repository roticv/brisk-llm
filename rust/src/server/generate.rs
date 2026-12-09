//! One request's generation on the session: the prompt evaluated with
//! whatever prefix the session already holds reused, tokens sampled until an
//! end, a stop string or the limit, the text split into the answer, the
//! reasoning and tool calls as it goes, and the calls parsed at the end.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::chat::json::{self, Json};
use crate::chat::{self, find, find_from};
use crate::tokenizer::{Token, Tokenizer};

use super::engine::Engine;
use super::request::{Fail, Request, object, string};

/// The session and the tokens it holds.
pub struct Session {
    pub engine: Engine,
    pub cached: Vec<Token>,
}

#[derive(Debug)]
pub struct Generated {
    /// The answer.
    pub text: Vec<u8>,
    /// The <think> block's text, when separated.
    pub reasoning: Vec<u8>,
    /// The <tool_call> blocks' text.
    pub calls: Vec<Vec<u8>>,
    pub tokens: usize,
    pub finish_reason: &'static str,
    /// Prompt tokens the session already held.
    pub reused: usize,
    pub prompt_seconds: f64,
    pub gen_seconds: f64,
}

/// Text that is safe to emit now: a trailing incomplete UTF-8 sequence (a
/// byte-fallback token can end mid-character) is held back for the next piece.
pub fn complete_utf8_prefix(s: &[u8]) -> usize {
    let mut i = s.len();
    // Walk back over continuation bytes to the last lead byte.
    let mut back = 0;
    while i > 0 && back < 4 && s[i - 1] & 0xC0 == 0x80 {
        i -= 1;
        back += 1;
    }
    if i == 0 {
        return s.len(); // only continuation bytes: nothing sensible to hold
    }
    let lead = s[i - 1];
    let need = if lead & 0x80 == 0 {
        1
    } else if lead & 0xE0 == 0xC0 {
        2
    } else if lead & 0xF0 == 0xE0 {
        3
    } else if lead & 0xF8 == 0xF0 {
        4
    } else {
        return s.len(); // invalid lead byte: emit as is
    };
    if 1 + back >= need { s.len() } else { i - 1 }
}

/// C's isspace in the C locale.
fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

pub fn trim(mut s: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = s {
        if !is_space(*first) {
            break;
        }
        s = rest;
    }
    while let [rest @ .., last] = s {
        if !is_space(*last) {
            break;
        }
        s = rest;
    }
    s
}

impl Session {
    /// Evaluates the prompt, reusing whatever prefix the session already holds
    /// (the previous turns of the same conversation, typically), leaving the
    /// logits for the next token; returns the tokens reused.
    fn prefill(&mut self, prompt: &[Token]) -> Result<usize, Fail> {
        let mut common = prompt.iter().zip(&self.cached).take_while(|(a, b)| a == b).count();
        // The logits after the last prompt token are needed, so at least that
        // token is evaluated again.
        if common == prompt.len() {
            common -= 1;
        }
        // The last token of an answer cut short (by the limit or a stop string) is
        // cached but was never evaluated.
        common = common.min(self.engine.position());
        self.engine.rollback(common)?;
        let common = self.engine.position(); // a recurrent model may only be able to restart (Qwen3.5)
        self.cached = prompt[..common].to_vec();
        self.engine.eval(&prompt[common..])?;
        self.cached = prompt.to_vec();
        Ok(common)
    }

    /// Generates for one request, calling emit(text, reasoning) with each piece
    /// of decoded text (reasoning: the piece belongs to a <think> block); emit
    /// returns false to stop (client gone). Tool-call blocks are collected, not
    /// emitted. `stopping` set ends the answer at its next token, as a truncation.
    pub fn generate(
        &mut self,
        tokenizer: &Tokenizer,
        r: &Request,
        stopping: &AtomicBool,
        mut emit: impl FnMut(&[u8], bool) -> bool,
    ) -> Result<Generated, Fail> {
        let piece_of = |t: Token| {
            tokenizer
                .piece(t)
                .ok_or_else(|| b"tokenizer: invalid token id".to_vec())
        };
        let prompt_start = Instant::now();
        let reused = self.prefill(&r.prompt)?;
        let prompt_seconds = prompt_start.elapsed().as_secs_f64();
        let gen_start = Instant::now();
        let mut g = Generated {
            text: Vec::new(),
            reasoning: Vec::new(),
            calls: Vec::new(),
            tokens: 0,
            finish_reason: "stop",
            reused,
            prompt_seconds,
            gen_seconds: 0.0,
        };
        let mut sampler = self.engine.sampler(&r.sampler)?;
        let mut pending = Vec::new(); // decoded text not yet emitted (incomplete UTF-8, or a possible stop-string prefix)
        let longest_stop = r.stop.iter().map(Vec::len).max().unwrap_or(0);
        let mut stopped_by_string = false;
        let mut reasoning = r.separate_reasoning && r.thinking_open; // inside a <think> block (the tags are single tokens)
        let mut call = false; // inside a <tool_call> block (Qwen: also single tokens)
        // Inkling: after a <|message_model|> header, the text before the block's content tag
        // (a call's function name, which its JSON repeats) is held until that tag.
        let mut header = false;
        let mut header_text: Vec<u8> = Vec::new();
        let mut skip_newlines = false; // the newlines the templates put after the tags are dropped
        let mut skip_channel_name = false; // Gemma 4: "thought\n" after <|channel>
        let mut flush = |g: &mut Generated, piece: &[u8], call: bool, reasoning: bool| {
            if call {
                if let Some(c) = g.calls.last_mut() {
                    c.extend_from_slice(piece);
                }
                return true;
            }
            if reasoning {
                g.reasoning.extend_from_slice(piece);
            } else {
                g.text.extend_from_slice(piece);
            }
            if r.hold_content && !reasoning {
                true
            } else {
                emit(piece, reasoning)
            }
        };
        while g.tokens < r.max_tokens {
            if stopping.load(Ordering::SeqCst) {
                // Shutting down: end this answer here, as a truncation.
                g.finish_reason = "length";
                break;
            }
            let next = self.engine.sample(&mut sampler)?;
            if tokenizer.is_end_of_generation(next) {
                break;
            }
            // Gemma 4 asks for the result after a call: its turn is over.
            if !g.calls.is_empty() && !call && piece_of(next)? == b"<|tool_response>" {
                break;
            }
            g.tokens += 1;
            self.cached.push(next);
            let piece = piece_of(next)?;
            // Qwen3/DeepSeek: <think>...</think>. Gemma 4: <|channel>thought\n...<channel|> (the name after
            // the opening token is dropped up to its newline).
            // Inkling: <|content_thinking|>...<|end_message|> (its other block headers are control tokens).
            let think_tag = r.separate_reasoning
                && matches!(
                    piece,
                    b"<think>"
                        | b"</think>"
                        | b"<|channel>"
                        | b"<channel|>"
                        | b"<|content_thinking|>"
                        | b"<|end_message|>"
                );
            // Inkling: <|message_model|>name<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>
            let inkling_call = r.tools && piece == b"<|content_invoke_tool_json|>";
            if r.tools && tokenizer.is_control(next) {
                if header && !inkling_call {
                    // not a call: the held text (normally none) belongs to the block
                    pending.extend_from_slice(&header_text);
                }
                header = piece == b"<|message_model|>";
                header_text.clear();
            } else if header {
                header_text.extend_from_slice(piece);
                if g.tokens < r.max_tokens {
                    self.engine.eval(&[next])?;
                }
                continue;
            }
            let call_tag = r.tools
                && (inkling_call
                    || (call && piece == b"<|end_message|>")
                    || matches!(
                        piece,
                        b"<tool_call>" | b"</tool_call>" | b"<|tool_call>" | b"<tool_call|>"
                    ));
            if think_tag || call_tag {
                if !pending.is_empty() {
                    // Whatever was held back belongs to the block that just ended.
                    if !flush(&mut g, &pending, call, reasoning) {
                        g.finish_reason = "abort";
                        break;
                    }
                    pending.clear();
                }
                if think_tag {
                    reasoning = piece == b"<think>" || piece == b"<|channel>" || piece == b"<|content_thinking|>";
                    skip_channel_name = piece == b"<|channel>";
                }
                if call_tag {
                    call = piece == b"<tool_call>" || piece == b"<|tool_call>" || inkling_call;
                    if call {
                        g.calls.push(Vec::new());
                    }
                }
                skip_newlines = true;
                if g.tokens < r.max_tokens {
                    self.engine.eval(&[next])?;
                }
                continue;
            }
            // A call keeps its control tokens (Gemma 4's <|"|> string marks).
            if !tokenizer.is_control(next) || call {
                let mut text = piece;
                if skip_channel_name {
                    match text.iter().position(|&c| c == b'\n') {
                        None => text = &[],
                        Some(nl) => {
                            text = &text[nl + 1..];
                            skip_channel_name = false;
                        }
                    }
                }
                if skip_newlines {
                    while let [b'\n', rest @ ..] = text {
                        text = rest;
                    }
                    skip_newlines = text.is_empty();
                }
                pending.extend_from_slice(text);
            }
            // Stop strings: the last longest_stop - 1 bytes are always held back,
            // so a stop string can only appear within `pending`.
            for s in &r.stop {
                if let Some(at) = find(&pending, s) {
                    pending.truncate(at);
                    stopped_by_string = true;
                }
            }
            let mut ready = complete_utf8_prefix(&pending);
            if !stopped_by_string && longest_stop > 1 {
                ready = ready.min(pending.len().saturating_sub(longest_stop - 1));
            }
            if ready > 0 {
                let piece: Vec<u8> = pending.drain(..ready).collect();
                if !flush(&mut g, &piece, call, reasoning) {
                    g.finish_reason = "abort";
                    break;
                }
            }
            if stopped_by_string {
                break;
            }
            if g.tokens < r.max_tokens {
                self.engine.eval(&[next])?;
            }
        }
        if !pending.is_empty() && g.finish_reason != "abort" {
            flush(&mut g, &pending, call, reasoning);
        }
        for c in &mut g.calls {
            *c = trim(c).to_vec();
        }
        if g.finish_reason != "abort" && !stopping.load(Ordering::SeqCst) {
            g.finish_reason = if stopped_by_string || g.tokens < r.max_tokens {
                "stop"
            } else {
                "length"
            };
        }
        g.gen_seconds = gen_start.elapsed().as_secs_f64();
        Ok(g)
    }
}

fn dump(j: &Json) -> Result<Vec<u8>, Fail> {
    json::dump(j).map_err(String::into_bytes)
}

/// Adds the call `text` ({"name": ..., <args_key>: ...}) to `calls` if it is one:
/// JSON naming an offered function, with object or string arguments.
fn add_call(calls: &mut Vec<Json>, r: &Request, id: &str, text: &[u8], args_key: &str) -> Result<bool, Fail> {
    let Some(j) = json::parse(text) else {
        return Ok(false);
    };
    let Some(Json::Str(name)) = j.get("name") else {
        return Ok(false);
    };
    if !r.tool_names.contains(name) {
        return Ok(false);
    }
    let args = j.get(args_key).cloned().unwrap_or(Json::Object(Vec::new()));
    let arguments = match &args {
        Json::Str(s) => s.clone(),
        Json::Object(_) => dump(&args)?,
        _ => return Ok(false),
    };
    calls.push(object(vec![
        ("id", string(format!("{id}-{}", calls.len()))),
        ("type", string("function")),
        (
            "function",
            object(vec![
                ("name", Json::Str(name.clone())),
                ("arguments", Json::Str(arguments)),
            ]),
        ),
    ]));
    Ok(true)
}

/// Appends a block that is no call back to the content.
fn keep_in_text(g: &mut Generated, parts: &[&[u8]]) {
    if !g.text.is_empty() {
        g.text.push(b'\n');
    }
    for p in parts {
        g.text.extend_from_slice(p);
    }
}

/// The tool calls an answer made, as OpenAI's tool_calls; Qwen's come from the <tool_call>
/// blocks, Llama 3's answer is the call itself ({"name": ..., "parameters": {...}}).
/// Whatever does not parse, or names a function that was not offered, stays in the content.
pub fn tool_calls_of(g: &mut Generated, r: &Request, id: &str) -> Result<Vec<Json>, Fail> {
    let mut calls = Vec::new();
    for c in std::mem::take(&mut g.calls) {
        if c.starts_with(b"<function=") {
            // Qwen3.5: <function=name>\n<parameter=k>\nv\n</parameter>...</function>
            let name_end = find(&c, b">");
            let mut args = Vec::new();
            let mut at = name_end.map(|n| n + 1);
            while let Some(from) = at {
                let Some(p) = find_from(&c, b"<parameter=", from) else {
                    break;
                };
                let Some(key_end) = find_from(&c, b">", p) else {
                    break;
                };
                let Some(v_end) = find_from(&c, b"</parameter>", key_end) else {
                    break;
                };
                let key = c[p + 11..key_end].to_vec();
                let mut value = &c[key_end + 1..v_end];
                if let [b'\n', rest @ ..] = value {
                    value = rest;
                }
                if let [rest @ .., b'\n'] = value {
                    value = rest;
                }
                // Numbers, objects and arrays keep their type.
                let parsed = match json::parse(value) {
                    None | Some(Json::Str(_)) => Json::Str(value.to_vec()),
                    Some(v) => v,
                };
                json::object_set(&mut args, key, parsed);
                at = Some(v_end + 12);
            }
            if let Some(name_end) = name_end {
                let mut text = b"{\"name\": ".to_vec();
                text.extend_from_slice(&dump(&Json::Str(c[10..name_end].to_vec()))?);
                text.extend_from_slice(b", \"arguments\": ");
                text.extend_from_slice(&dump(&Json::Object(args))?);
                text.push(b'}');
                if add_call(&mut calls, r, id, &text, "arguments")? {
                    continue;
                }
            }
            keep_in_text(g, &[b"<tool_call>\n", &c, b"\n</tool_call>"]);
            continue;
        }
        if c.starts_with(b"call:") {
            // Gemma 4: call:name{key:<|"|>value<|"|>,...}
            let brace = find(&c, b"{");
            let args = match brace {
                Some(b) => chat::gemma4_arguments_to_json(&c[b..])?,
                None => Vec::new(),
            };
            if let Some(b) = brace.filter(|_| !args.is_empty()) {
                let mut text = b"{\"name\": ".to_vec();
                text.extend_from_slice(&dump(&Json::Str(c[5..b].to_vec()))?);
                text.extend_from_slice(b", \"arguments\": ");
                text.extend_from_slice(&args);
                text.push(b'}');
                if add_call(&mut calls, r, id, &text, "arguments")? {
                    continue;
                }
            }
            keep_in_text(g, &[b"<|tool_call>", &c, b"<tool_call|>"]);
            continue;
        }
        // Inkling's calls name their arguments "args".
        let inkling = matches!(json::parse(&c), Some(j) if j.get("arguments").is_none() && j.get("args").is_some());
        if !add_call(&mut calls, r, id, &c, if inkling { "args" } else { "arguments" })? {
            keep_in_text(g, &[b"<tool_call>\n", &c, b"\n</tool_call>"]);
        }
    }
    if r.hold_content && calls.is_empty() {
        let t = trim(&g.text).to_vec();
        if t.starts_with(b"{") && add_call(&mut calls, r, id, &t, "parameters")? {
            g.text.clear();
        }
    }
    Ok(calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generated(text: &str, calls: &[&str]) -> Generated {
        Generated {
            text: text.as_bytes().to_vec(),
            reasoning: Vec::new(),
            calls: calls.iter().map(|c| c.as_bytes().to_vec()).collect(),
            tokens: 0,
            finish_reason: "stop",
            reused: 0,
            prompt_seconds: 0.0,
            gen_seconds: 0.0,
        }
    }

    fn dumped(calls: &[Json]) -> String {
        String::from_utf8(dump(&Json::Array(calls.to_vec())).unwrap()).unwrap()
    }

    #[test]
    fn utf8_prefix_holds_back_an_incomplete_character() {
        assert_eq!(complete_utf8_prefix(b"ab"), 2);
        assert_eq!(complete_utf8_prefix("aé".as_bytes()), 3);
        assert_eq!(complete_utf8_prefix(b"a\xC3"), 1);
        assert_eq!(complete_utf8_prefix(b"a\xE3\x81"), 1);
        assert_eq!(complete_utf8_prefix(b"\x81\x81"), 2);
        assert_eq!(complete_utf8_prefix(b"a\xFF"), 2);
        assert_eq!(trim(b" \x0b{x}\n\t"), b"{x}");
    }

    #[test]
    fn calls_are_parsed_or_kept_in_the_content() {
        let r = Request {
            tools: true,
            tool_names: vec![b"get_weather".to_vec()],
            ..Default::default()
        };
        let mut g = generated(
            "Sure.",
            &[
                r#"{"name": "get_weather", "arguments": {"city": "Paris", "n": 1.50}}"#,
                r#"{"name": "other", "arguments": {}}"#,
                "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>",
                "call:get_weather{city:<|\"|>Oslo<|\"|>}",
                r#"{"name":"get_weather","args":{"city":"Lima"}}"#,
            ],
        );
        let calls = tool_calls_of(&mut g, &r, "chatcmpl-1").unwrap();
        assert_eq!(
            dumped(&calls),
            r#"[{"id":"chatcmpl-1-0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"n\":1.5}"}},{"id":"chatcmpl-1-1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\",\"days\":3}"}},{"id":"chatcmpl-1-2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}},{"id":"chatcmpl-1-3","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Lima\"}"}}]"#
        );
        assert_eq!(
            String::from_utf8(g.text).unwrap(),
            "Sure.\n<tool_call>\n{\"name\": \"other\", \"arguments\": {}}\n</tool_call>"
        );
        let r = Request {
            tools: true,
            hold_content: true,
            tool_names: vec![b"f".to_vec()],
            ..Default::default()
        };
        let mut g = generated(" {\"name\": \"f\", \"parameters\": {\"a\": [1]}}\n", &[]);
        let calls = tool_calls_of(&mut g, &r, "x").unwrap();
        assert_eq!(
            dumped(&calls),
            r#"[{"id":"x-0","type":"function","function":{"name":"f","arguments":"{\"a\":[1]}"}}]"#
        );
        assert!(g.text.is_empty());
    }
}
