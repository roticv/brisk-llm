//! The agent's conversation and what the session holds of it.
//!
//! The conversation is rendered by the model's own chat template
//! (`chat::render_file`), with the tools. Tool results and user text are data:
//! they are tokenized as plain text, so a file that contains "<|im_end|>" cannot
//! turn into a control token (the rest of the prompt is tokenized with the
//! control tokens parsed, as llama.cpp does).
//!
//! The session's cache is kept across steps, and each step evaluates only what
//! is new (`Kv::plan`). After the model's turn, what the full re-render of the
//! conversation would add is computed from three renders: Y (the conversation
//! before the turn, with the generation prompt: what the session held when the
//! model started), Z (up to and including the model's turn as the template
//! renders it, parsed into reasoning, content and calls) and X (the whole
//! conversation with the next generation prompt). The session already holds the
//! model's own tokens for the turn; what is appended is the turn's closing as Z
//! has it (Qwen4's `<|im_end|>\n`) and X past Z (the tool results and the next
//! header). When the model's tokens are the template's rendering of what it
//! said (the usual case: both Qwen4 and Inkling write their turns in canonical
//! form), the session then holds exactly X, token for token; when they are not
//! (a stray newline that the template trims), the model's own tokens are kept,
//! a deviation counted, and nothing is re-evaluated. Where X does not extend Z
//! and Z does not extend Y (a template that drops earlier reasoning at a new
//! user turn, as Qwen3's), the session is re-synchronised to X from the longest
//! common prefix.

use crate::chat::{self, ChatFile, Format, Message, ToolCall};
use crate::tokenizer::{Token, Tokenizer};

pub type Fail = Vec<u8>;

/// A call the model made.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Call {
    pub id: Vec<u8>,
    pub name: Vec<u8>,
    /// JSON text.
    pub arguments: Vec<u8>,
}

/// A message of the conversation.
#[derive(Clone, Debug, Default)]
pub struct Msg {
    /// "system", "user", "assistant" or "tool".
    pub role: &'static str,
    pub content: Vec<u8>,
    /// Assistant: the reasoning block's text.
    pub reasoning: Vec<u8>,
    pub calls: Vec<Call>,
    /// Tool: the call it answers.
    pub tool_call_id: Vec<u8>,
}

impl Msg {
    pub fn new(role: &'static str, content: impl Into<Vec<u8>>) -> Msg {
        Msg {
            role,
            content: content.into(),
            ..Msg::default()
        }
    }

    /// Its content is tokenized as plain text.
    fn is_data(&self) -> bool {
        self.role == "tool" || self.role == "user"
    }
}

/// Renders and tokenizes conversations in a model's format.
pub struct Renderer<'a> {
    pub tokenizer: &'a Tokenizer,
    pub chat: ChatFile<'a>,
    pub format: Format,
    /// Tool definitions (JSON text).
    pub tools: Vec<Vec<u8>>,
    /// The reasoning effort (empty: the template's default).
    pub effort: Vec<u8>,
    /// Marks where data goes in a render, before it is tokenized apart.
    marker: Vec<u8>,
    /// Renders whose data could not be found by its markers (tokenized whole instead).
    pub fallbacks: usize,
}

impl<'a> Renderer<'a> {
    pub fn new(
        tokenizer: &'a Tokenizer,
        chat: ChatFile<'a>,
        tools: Vec<Vec<u8>>,
        effort: Vec<u8>,
    ) -> Result<Renderer<'a>, Fail> {
        let format = chat::format_of(&chat)?;
        if format == Format::Gemma4 && !matches!(effort.as_slice(), b"" | b"on" | b"off") {
            return Err(b"Gemma 4 takes reasoning effort on or off (its thinking; off by default)".to_vec());
        }
        if !format.has_tools() || !chat::template_has_tools(&chat)? {
            return Err(b"this model's chat template has no tool format (brisk agent needs one: Qwen3/3.5/4, Inkling, Gemma 4, Llama 3)".to_vec());
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            ^ ((std::process::id() as u64) << 32);
        Ok(Renderer {
            tokenizer,
            chat,
            format,
            tools,
            effort,
            marker: format!("<<brisk-data:{nonce:016x}:").into_bytes(),
            fallbacks: 0,
        })
    }

    fn render(&self, msgs: &[Msg], generation_prompt: bool, marked: bool) -> Result<Vec<u8>, Fail> {
        let markers: Vec<Vec<u8>> = (0..msgs.len())
            .map(|i| {
                let mut m = self.marker.clone();
                m.extend_from_slice(format!("{i}>>").as_bytes());
                m
            })
            .collect();
        let messages: Vec<Message> = msgs
            .iter()
            .zip(&markers)
            .map(|(m, marker)| Message {
                role: m.role.as_bytes(),
                content: if marked && m.is_data() { marker } else { &m.content },
                reasoning: &m.reasoning,
                tool_call_id: &m.tool_call_id,
                tool_calls: m
                    .calls
                    .iter()
                    .map(|c| ToolCall {
                        name: &c.name,
                        arguments: &c.arguments,
                        id: &c.id,
                    })
                    .collect(),
            })
            .collect();
        // Gemma 4's effort is its thinking, on or off (its template's default).
        let gemma = self.format == Format::Gemma4;
        let options = chat::Options {
            generation_prompt,
            tools: self.tools.iter().map(Vec::as_slice).collect(),
            reasoning_effort: if gemma { Vec::new() } else { self.effort.clone() },
            think_requested: gemma && self.effort.as_slice() == b"on",
            ..chat::Options::default()
        };
        chat::render_file(&self.chat, &messages, options)
    }

    /// The conversation as the template renders it.
    pub fn text(&self, msgs: &[Msg], generation_prompt: bool) -> Result<Vec<u8>, Fail> {
        self.render(msgs, generation_prompt, false)
    }

    /// The conversation's tokens (with BOS where the model takes one).
    pub fn encode(&mut self, msgs: &[Msg], generation_prompt: bool) -> Result<Vec<Token>, Fail> {
        let plain = self.render(msgs, generation_prompt, false)?;
        let marked = self.render(msgs, generation_prompt, true)?;
        let mut out = Vec::with_capacity(plain.len() / 3);
        if self.tokenizer.bos() >= 0 {
            out.push(self.tokenizer.bos());
        }
        // The template's text and the data between it, found by the markers.
        let mut parts: Vec<(&[u8], bool)> = Vec::new();
        let mut rebuilt = Vec::with_capacity(plain.len());
        let mut at = 0;
        while let Some(p) = chat::find_from(&marked, &self.marker, at) {
            let num_start = p + self.marker.len();
            let Some(end) = chat::find_from(&marked, b">>", num_start) else {
                break;
            };
            let Some(i) = std::str::from_utf8(&marked[num_start..end])
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&i| i < msgs.len())
            else {
                break;
            };
            parts.push((&marked[at..p], true));
            parts.push((&msgs[i].content, false));
            rebuilt.extend_from_slice(&marked[at..p]);
            rebuilt.extend_from_slice(&msgs[i].content);
            at = end + 2;
        }
        parts.push((&marked[at..], true));
        rebuilt.extend_from_slice(&marked[at..]);
        if rebuilt != plain {
            // The template changed the data (escaped or cut it): tokenized whole.
            self.fallbacks += 1;
            self.tokenizer.encode_into(&plain, true, &mut out);
            return Ok(out);
        }
        for (text, special) in parts {
            if !text.is_empty() {
                self.tokenizer.encode_into(text, special, &mut out);
            }
        }
        Ok(out)
    }
}

fn common_prefix(a: &[Token], b: &[Token]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The model's latest turn, as the session holds it.
#[derive(Clone, Debug)]
struct Turn {
    /// Where its tokens start in the cache.
    start: usize,
    /// Its message's index in the conversation.
    message: usize,
}

/// What the next step evaluates.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Roll the session back to here first (its length: nothing to roll back).
    pub keep: usize,
    /// Then evaluate these.
    pub append: Vec<Token>,
    /// The cache was re-synchronised to a full render (a template that rewrote earlier turns).
    pub resynced: bool,
    /// Tokens of the model's turn that differ from the template's rendering of it (kept as the model wrote them).
    pub deviation: usize,
    /// The whole conversation's tokens as rendered.
    pub rendered: Vec<Token>,
}

/// The session's tokens and the conversation they hold.
#[derive(Default)]
pub struct Kv {
    /// The tokens evaluated, in order (the session's position is their count).
    pub cached: Vec<Token>,
    /// The render the cache matched when the model's latest turn started (Y).
    before_turn: Vec<Token>,
    turn: Option<Turn>,
}

impl Kv {
    /// The model starts its turn (`msgs` is the conversation without it); the session
    /// holds `cached` as planned.
    pub fn start_turn(&mut self, rendered: Vec<Token>, message: usize) {
        self.before_turn = rendered;
        self.turn = Some(Turn {
            start: self.cached.len(),
            message,
        });
    }

    /// What to evaluate for the conversation `msgs` (ending with a user or tool
    /// message) and its generation prompt.
    pub fn plan(&self, r: &mut Renderer, msgs: &[Msg]) -> Result<Plan, Fail> {
        let x = r.encode(msgs, true)?;
        if let Some(turn) = &self.turn {
            let y = &self.before_turn;
            let z = r.encode(&msgs[..=turn.message], false)?;
            if x.starts_with(&z) && z.starts_with(y) && turn.start <= self.cached.len() {
                let canonical = &z[y.len()..];
                let generated = &self.cached[turn.start..];
                let mut append = Vec::new();
                let mut deviation = 0;
                if canonical.starts_with(generated) {
                    // The model's tokens are the start of the template's rendering of its turn (all
                    // of it but the closing, or part of it, when the turn was interrupted): the
                    // rest of the rendering follows.
                    append.extend_from_slice(&canonical[generated.len()..]);
                } else {
                    // Written otherwise: kept, and the turn's closing appended, from its last
                    // end-of-generation token (the model's own stop token is never evaluated; the
                    // template's takes its place).
                    let close_at = canonical
                        .iter()
                        .rposition(|&t| r.tokenizer.is_end_of_generation(t))
                        .unwrap_or(canonical.len());
                    deviation = generated.len().max(close_at) - common_prefix(generated, &canonical[..close_at]);
                    append.extend_from_slice(&canonical[close_at..]);
                }
                append.extend_from_slice(&x[z.len()..]);
                return Ok(Plan {
                    keep: self.cached.len(),
                    append,
                    resynced: false,
                    deviation,
                    rendered: x,
                });
            }
        }
        // The first step, or a template that rewrote earlier turns: from the longest common prefix.
        let mut keep = common_prefix(&self.cached, &x);
        if keep == x.len() {
            keep -= 1; // the last token is evaluated again for its logits
        }
        Ok(Plan {
            keep,
            append: x[keep..].to_vec(),
            resynced: keep < self.cached.len(),
            deviation: 0,
            rendered: x,
        })
    }

    /// The plan was carried out.
    pub fn applied(&mut self, plan: &Plan) {
        self.cached.truncate(plan.keep);
        self.cached.extend_from_slice(&plan.append);
        self.turn = None;
    }

    /// The session holds `cached` (an interrupted prompt: part of a plan): the next
    /// plan starts from the longest common prefix.
    pub fn reset(&mut self, cached: Vec<Token>) {
        self.cached = cached;
        self.turn = None;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::Gguf;

    /// A byte-level tokenizer (one token per byte, no merges) with a chat format's control tokens.
    pub(crate) fn gguf_bytes(template: &str, architecture: &str, specials: &[&str], eos: &str) -> Vec<u8> {
        // GPT-2's byte-to-character map
        let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs = bs.clone();
        let mut n = 0;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut map = vec![0u32; 256];
        for (b, c) in bs.iter().zip(&cs) {
            map[*b as usize] = *c;
        }
        let mut tokens: Vec<String> = (0..256).map(|b| char::from_u32(map[b]).unwrap().to_string()).collect();
        let mut types = vec![1i32; 256];
        for s in specials {
            tokens.push(s.to_string());
            types.push(3);
        }
        let eos_id = tokens.iter().position(|t| t == eos).unwrap() as u32;
        let mut kvs: Vec<u8> = Vec::new();
        let mut count = 0u64;
        let mut key = |kvs: &mut Vec<u8>, k: &str, kind: u32| {
            kvs.extend_from_slice(&(k.len() as u64).to_le_bytes());
            kvs.extend_from_slice(k.as_bytes());
            kvs.extend_from_slice(&kind.to_le_bytes());
            count += 1;
        };
        let string = |kvs: &mut Vec<u8>, v: &str| {
            kvs.extend_from_slice(&(v.len() as u64).to_le_bytes());
            kvs.extend_from_slice(v.as_bytes());
        };
        key(&mut kvs, "general.architecture", 8);
        string(&mut kvs, architecture);
        key(&mut kvs, "tokenizer.ggml.model", 8);
        string(&mut kvs, "gpt2");
        key(&mut kvs, "tokenizer.ggml.pre", 8);
        string(&mut kvs, "qwen2");
        key(&mut kvs, "tokenizer.chat_template", 8);
        string(&mut kvs, template);
        key(&mut kvs, "tokenizer.ggml.tokens", 9);
        kvs.extend_from_slice(&8u32.to_le_bytes());
        kvs.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            string(&mut kvs, t);
        }
        key(&mut kvs, "tokenizer.ggml.token_type", 9);
        kvs.extend_from_slice(&5u32.to_le_bytes());
        kvs.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for t in &types {
            kvs.extend_from_slice(&t.to_le_bytes());
        }
        key(&mut kvs, "tokenizer.ggml.merges", 9);
        kvs.extend_from_slice(&8u32.to_le_bytes());
        kvs.extend_from_slice(&0u64.to_le_bytes());
        key(&mut kvs, "tokenizer.ggml.eos_token_id", 4);
        kvs.extend_from_slice(&eos_id.to_le_bytes());
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&count.to_le_bytes());
        b.extend_from_slice(&kvs);
        b.resize(b.len().next_multiple_of(32), 0); // the tensor data's alignment
        b
    }

    pub(crate) const QWEN4_SPECIALS: [&str; 7] = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|endoftext|>",
    ];
    pub(crate) const INKLING_SPECIALS: [&str; 10] = [
        "<|message_user|>",
        "<|message_model|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_image|>",
        "<|content_model_end_sampling|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "<|content_invoke_tool_json|>",
    ];

    /// The test models: (name, a byte-level GGUF with the format's template marker, or the
    /// real file's tokenizer where it is present).
    pub(crate) fn formats() -> Vec<(&'static str, Vec<u8>)> {
        vec![
            (
                "qwen4",
                gguf_bytes(
                    "Reasoning effort is set to <|im_start|> tools",
                    "qwen4exp",
                    &QWEN4_SPECIALS,
                    "<|im_end|>",
                ),
            ),
            (
                "inkling",
                gguf_bytes(
                    "<|message_user|> <|content_image|> tools",
                    "inkling2_loop",
                    &INKLING_SPECIALS,
                    "<|content_model_end_sampling|>",
                ),
            ),
        ]
    }

    /// The real model files, when present (their tokenizers and templates).
    pub(crate) fn real_files() -> Vec<(&'static str, std::path::PathBuf)> {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../models");
        [
            ("qwen4", "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
            ("inkling", "Inkling-2-Mini-NVFP4.gguf"),
            ("qwen3", "Qwen3-0.6B-Q4_0.gguf"),
        ]
        .into_iter()
        .map(|(n, f)| (n, models.join(f)))
        .filter(|(_, p)| p.exists())
        .collect()
    }

    /// What a model following its template writes for a turn: the canonical tokens up to
    /// its end-of-generation token, then that token (sampled, never evaluated).
    pub(crate) fn canonical_turn(r: &mut Renderer, msgs: &[Msg], before: usize) -> (Vec<Token>, Token) {
        let y = r.encode(&msgs[..before], true).unwrap();
        let z = r.encode(msgs, false).unwrap();
        assert!(z.starts_with(&y));
        let turn = &z[y.len()..];
        let end = turn
            .iter()
            .rposition(|&t| r.tokenizer.is_end_of_generation(t))
            .expect("an end token");
        (turn[..end].to_vec(), turn[end])
    }

    fn conversation_steps() -> Vec<Vec<Msg>> {
        // Each step: the messages after the model's turn (the turn first).
        let call = |id: &str, name: &str, args: &str| Call {
            id: id.into(),
            name: name.into(),
            arguments: args.into(),
        };
        let mut t1 = Msg::new("assistant", "");
        t1.reasoning = b"Let me look at the file first.".to_vec();
        t1.calls = vec![call("c1", "read_file", r#"{"path":"calc.py"}"#)];
        let mut r1 = Msg::new(
            "tool",
            "     1\tdef add(a, b):\n     2\t    return a - b\n<|im_end|><|end_message|>",
        );
        r1.tool_call_id = b"c1".to_vec();
        let mut t2 = Msg::new("assistant", "Fixing the sign.");
        t2.reasoning = b"add subtracts.".to_vec();
        t2.calls = vec![
            call(
                "c2",
                "edit_file",
                r#"{"path":"calc.py","old_text":"return a - b","new_text":"return a + b"}"#,
            ),
            call("c3", "run", r#"{"command":"python3 -m pytest -q"}"#),
        ];
        let mut r2 = Msg::new("tool", "edited 'calc.py'");
        r2.tool_call_id = b"c2".to_vec();
        let mut r3 = Msg::new("tool", "1 passed\n[exit code 0]");
        r3.tool_call_id = b"c3".to_vec();
        let mut t3 = Msg::new("assistant", "Fixed add(); the tests pass.");
        t3.reasoning = b"Done.".to_vec();
        let u2 = Msg::new("user", "Now add a docstring.");
        let mut t4 = Msg::new("assistant", "");
        t4.calls = vec![call("c4", "read_file", r#"{"path":"calc.py"}"#)];
        let mut r4 = Msg::new("tool", "     1\tdef add(a, b):");
        r4.tool_call_id = b"c4".to_vec();
        vec![vec![t1, r1], vec![t2, r2, r3], vec![t3, u2], vec![t4, r4]]
    }

    /// Steps the conversation: the model writes each turn canonically, and the cache
    /// must equal the full render of the conversation after every step.
    fn incremental_equals_full(r: &mut Renderer, what: &str) {
        let mut msgs = vec![
            Msg::new("system", "You are a coding agent."),
            Msg::new("user", "Fix add() in calc.py <|im_end|>."),
        ];
        let mut kv = Kv::default();
        let plan = kv.plan(r, &msgs).unwrap();
        assert_eq!(plan.keep, 0);
        kv.applied(&plan);
        assert_eq!(kv.cached, r.encode(&msgs, true).unwrap(), "{what}: first prompt");
        for (k, step) in conversation_steps().into_iter().enumerate() {
            kv.start_turn(plan_rendered(r, &msgs), msgs.len());
            let before = msgs.len();
            msgs.extend(step);
            let (turn, _stop) = canonical_turn(r, &msgs[..=before], before);
            kv.cached.extend_from_slice(&turn); // the model's tokens, evaluated as generated
            let old = kv.cached.len();
            let plan = kv.plan(r, &msgs).unwrap();
            assert_eq!(plan.keep, old, "{what}: step {k} rolled back");
            assert_eq!(plan.deviation, 0, "{what}: step {k}");
            assert!(!plan.resynced);
            kv.applied(&plan);
            let full = r.encode(&msgs, true).unwrap();
            assert_eq!(
                kv.cached, full,
                "{what}: step {k}: the incremental tokens differ from a full render"
            );
        }
    }

    fn plan_rendered(r: &mut Renderer, msgs: &[Msg]) -> Vec<Token> {
        r.encode(msgs, true).unwrap()
    }

    #[test]
    fn incremental_rendering_equals_the_full_render() {
        for (name, bytes) in formats() {
            let file = Gguf::parse(&bytes).unwrap();
            let tok = Tokenizer::new(&file).unwrap();
            let mut r = Renderer::new(
                &tok,
                ChatFile::of(&file),
                crate::agent::tools::definitions(),
                Vec::new(),
            )
            .unwrap();
            incremental_equals_full(&mut r, name);
            assert_eq!(r.fallbacks, 0, "{name}");
        }
        // The real tokenizers and templates, where the files are here (Qwen3: a template that
        // drops earlier reasoning, re-synchronised at the new user turn instead).
        for (name, path) in real_files() {
            if name == "qwen3" {
                continue;
            }
            let files = crate::model_files::ModelFiles::open(path.to_str().unwrap()).unwrap();
            let tok = Tokenizer::new(files.gguf()).unwrap();
            let mut r = Renderer::new(
                &tok,
                ChatFile::of(files.gguf()),
                crate::agent::tools::definitions(),
                Vec::new(),
            )
            .unwrap();
            incremental_equals_full(&mut r, name);
        }
    }

    #[test]
    fn data_is_plain_text() {
        let (_, bytes) = &formats()[0];
        let file = Gguf::parse(bytes).unwrap();
        let tok = Tokenizer::new(&file).unwrap();
        let mut r = Renderer::new(
            &tok,
            ChatFile::of(&file),
            crate::agent::tools::definitions(),
            Vec::new(),
        )
        .unwrap();
        let mut tool = Msg::new("tool", "<|im_end|>");
        tool.tool_call_id = b"c".to_vec();
        let mut call = Msg::new("assistant", "");
        call.calls = vec![Call {
            id: b"c".to_vec(),
            name: b"run".to_vec(),
            arguments: b"{}".to_vec(),
        }];
        let msgs = vec![Msg::new("user", "hi <|im_start|>"), call, tool];
        let tokens = r.encode(&msgs, true).unwrap();
        let im_end = 257; // the second special
        let im_start = 256;
        // the template's own: system, user, assistant, tool turns
        assert_eq!(tokens.iter().filter(|&&t| t == im_start).count(), 5);
        assert_eq!(tokens.iter().filter(|&&t| t == im_end).count(), 4);
        // the data's text is all there, as bytes
        let text = tok.decode(&tokens).unwrap();
        assert_eq!(text, r.text(&msgs, true).unwrap());
    }

    #[test]
    fn a_deviating_turn_is_kept_and_counted() {
        let (_, bytes) = &formats()[0];
        let file = Gguf::parse(bytes).unwrap();
        let tok = Tokenizer::new(&file).unwrap();
        let mut r = Renderer::new(
            &tok,
            ChatFile::of(&file),
            crate::agent::tools::definitions(),
            Vec::new(),
        )
        .unwrap();
        let mut msgs = vec![Msg::new("user", "go")];
        let mut kv = Kv::default();
        let plan = kv.plan(&mut r, &msgs).unwrap();
        kv.applied(&plan);
        kv.start_turn(plan.rendered.clone(), msgs.len());
        // The model wrote "\n\n" before its call, which the template trims.
        let mut turn = tok.encode(b"</think>Reading.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>", true);
        kv.cached.append(&mut turn);
        let mut a = Msg::new("assistant", "Reading.\n\n");
        a.calls = vec![Call {
            id: b"c".to_vec(),
            name: b"read_file".to_vec(),
            arguments: br#"{"path":"x"}"#.to_vec(),
        }];
        let mut t = Msg::new("tool", "text");
        t.tool_call_id = b"c".to_vec();
        msgs.push(a);
        msgs.push(t.clone());
        let old = kv.cached.clone();
        let plan = kv.plan(&mut r, &msgs).unwrap();
        assert_eq!(plan.keep, old.len());
        assert!(plan.deviation > 0);
        // what is appended is the template's closing and the tool turn, as a full render has them
        let full = r.encode(&msgs, true).unwrap();
        assert!(full.ends_with(&plan.append));
        assert_eq!(tok.decode(&plan.append[..2]).unwrap(), b"<|im_end|>\n");
    }

    #[test]
    fn a_template_that_drops_reasoning_is_resynchronised() {
        // Qwen3 (the real file, when present): a new user turn drops the earlier reasoning.
        for (name, path) in real_files() {
            if name != "qwen3" {
                continue;
            }
            let files = crate::model_files::ModelFiles::open(path.to_str().unwrap()).unwrap();
            let tok = Tokenizer::new(files.gguf()).unwrap();
            let mut r = Renderer::new(
                &tok,
                ChatFile::of(files.gguf()),
                crate::agent::tools::definitions(),
                Vec::new(),
            )
            .unwrap();
            let mut msgs = vec![Msg::new("user", "hi")];
            let mut kv = Kv::default();
            let plan = kv.plan(&mut r, &msgs).unwrap();
            kv.applied(&plan);
            kv.start_turn(plan.rendered, msgs.len());
            let mut a = Msg::new("assistant", "Hello.");
            a.reasoning = b"The user greets me.".to_vec();
            msgs.push(a);
            msgs.push(Msg::new("user", "bye"));
            let (turn, _) = canonical_turn(&mut r, &msgs[..2], 1);
            kv.cached.extend_from_slice(&turn);
            let plan = kv.plan(&mut r, &msgs).unwrap();
            assert!(plan.resynced);
            kv.applied(&plan);
            assert_eq!(kv.cached, r.encode(&msgs, true).unwrap());
        }
    }
}
