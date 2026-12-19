//! One request's generation on the session: the prompt evaluated with
//! whatever prefix the session already holds reused, tokens sampled until an
//! end, a stop string or the limit, the text split into the answer, the
//! reasoning and tool calls as it goes, and the calls parsed at the end.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::multimodal;

use crate::chat::json::{self, Json};
use crate::chat::{self, find, find_from};
use crate::tokenizer::{Token, Tokenizer};

use super::engine::Engine;
use super::request::{Content, Fail, IMAGE_TOKEN, Request, RequestImage, object, string};

/// The session and the tokens it holds.
pub struct Session {
    pub engine: Engine,
    /// The tokens the session holds; an image's rows are runs of IMAGE_TOKEN.
    pub cached: Vec<Token>,
    /// The images among them: where each starts, and the image (its bytes say which).
    pub cached_images: Vec<(usize, Arc<RequestImage>)>,
    /// Encoded images kept for reuse (the latest few), by their files' bytes.
    pub encoded: Vec<(Arc<RequestImage>, Arc<multimodal::Rows>)>,
}

/// Encoded images kept for a conversation's next turns.
const ENCODED_KEPT: usize = 4;

/// The images of a prompt with where each starts.
fn image_starts(prompt: &[Token], images: &[Arc<RequestImage>]) -> Vec<(usize, Arc<RequestImage>)> {
    let mut out = Vec::with_capacity(images.len());
    let mut i = 0;
    let mut next = 0;
    while i < prompt.len() && next < images.len() {
        if prompt[i] == IMAGE_TOKEN {
            let img = &images[next];
            out.push((i, Arc::clone(img)));
            i += img.width * img.height;
            next += 1;
        } else {
            i += 1;
        }
    }
    out
}

/// The tokens two prompts share from the start, media compared by their kind and bytes
/// (and never split: a prefix ends before an image or after it).
fn common_prefix(
    a: &[Token],
    a_images: &[(usize, Arc<RequestImage>)],
    b: &[Token],
    b_images: &[(usize, Arc<RequestImage>)],
) -> usize {
    let mut i = 0;
    let (mut ia, mut ib) = (0, 0);
    while i < a.len() && i < b.len() && a[i] == b[i] {
        if a[i] == IMAGE_TOKEN {
            let (Some((sa, xa)), Some((sb, xb))) = (a_images.get(ia), b_images.get(ib)) else {
                return i;
            };
            let same = *sa == i
                && *sb == i
                && xa.width == xb.width
                && xa.height == xb.height
                && matches!(xa.content, Content::Audio(_)) == matches!(xb.content, Content::Audio(_))
                && (Arc::ptr_eq(xa, xb) || xa.bytes == xb.bytes);
            if !same {
                return i;
            }
            let n = xa.width * xa.height;
            if i + n > a.len() || i + n > b.len() {
                return i;
            }
            i += n;
            ia += 1;
            ib += 1;
        } else {
            i += 1;
        }
    }
    i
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
    /// Speculative decoding: guesses made and accepted.
    pub drafted: usize,
    pub accepted: usize,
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
    fn prefill(&mut self, prompt: &[Token], images: &[Arc<RequestImage>]) -> Result<usize, Fail> {
        if images.is_empty() && self.cached_images.is_empty() {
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
            self.engine.checkpoint_prompt(prompt.len());
            return Ok(common);
        }
        let starts = image_starts(prompt, images);
        let mut common = common_prefix(prompt, &starts, &self.cached, &self.cached_images);
        if common == prompt.len() {
            common -= 1;
        }
        common = common.min(self.engine.position());
        // Never inside an image: back to its start (its rows are evaluated together).
        for (start, img) in &starts {
            if *start < common && common < start + img.width * img.height {
                common = *start;
            }
        }
        self.engine.rollback(common)?;
        let common = self.engine.position();
        self.cached = prompt[..common].to_vec();
        self.cached_images = starts.iter().filter(|(s, _)| *s < common).cloned().collect();
        // The rest: runs of text, and the images (encoded, or reused from an earlier request).
        let mut i = common;
        while i < prompt.len() {
            if prompt[i] == IMAGE_TOKEN {
                let Some((_, img)) = starts.iter().find(|(s, _)| *s == i) else {
                    return Err(b"an image's rows out of place".to_vec());
                };
                let reuse = self
                    .encoded
                    .iter()
                    .find(|(e, _)| e.bytes == img.bytes)
                    .map(|(_, rows)| Arc::clone(rows));
                let rows = match reuse {
                    Some(rows) => rows,
                    None => {
                        let rows = Arc::new(match &img.content {
                            Content::Image(rgb) => multimodal::Rows {
                                kind: multimodal::Kind::Image,
                                embeddings: self.engine.encode(rgb)?,
                            },
                            Content::Audio(samples) => multimodal::Rows {
                                kind: multimodal::Kind::Audio,
                                embeddings: self.engine.encode_audio(samples)?,
                            },
                        });
                        if self.encoded.len() == ENCODED_KEPT {
                            self.encoded.remove(0);
                        }
                        self.encoded.push((Arc::clone(img), Arc::clone(&rows)));
                        rows
                    }
                };
                self.engine.eval_rows(&rows)?;
                i += img.width * img.height;
            } else {
                let end = prompt[i..]
                    .iter()
                    .position(|&t| t == IMAGE_TOKEN)
                    .map_or(prompt.len(), |p| i + p);
                self.engine.eval(&prompt[i..end])?;
                i = end;
            }
        }
        self.cached = prompt.to_vec();
        self.cached_images = starts;
        self.engine.checkpoint_prompt(prompt.len());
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
        let reused = self.prefill(&r.prompt, &r.images)?;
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
            drafted: 0,
            accepted: 0,
        };
        let mut sampler = self.engine.sampler(&r.sampler)?;
        let mut split = Splitter::new(r.separate_reasoning, r.reasoning_open, r.tools, r.hold_content, &r.stop);
        if self.engine.drafting() {
            self.engine.observe_prompt(&r.prompt)?;
            // Feeds a token: false when the answer is over (an end token is not kept).
            let cached = &mut self.cached;
            let mut take = |t: Token, g: &mut Generated| -> Result<bool, Fail> {
                if tokenizer.is_end_of_generation(t) {
                    return Ok(false);
                }
                let piece = piece_of(t)?;
                if split.ends_turn(g, piece) {
                    return Ok(false);
                }
                g.tokens += 1;
                cached.push(t);
                Ok(match split.feed(g, piece, tokenizer.is_control(t), &mut emit) {
                    Fed::Go => true,
                    Fed::Abort => {
                        g.finish_reason = "abort";
                        false
                    }
                    Fed::Stop => false,
                })
            };
            if r.max_tokens > 0 && stopping.load(Ordering::SeqCst) {
                g.finish_reason = "length"; // shutting down, as below
            } else if r.max_tokens > 0 {
                let first = self.engine.sample(&mut sampler)?;
                if take(first, &mut g)? {
                    let mut speculator = self.engine.speculate(&mut sampler, first)?;
                    'answer: while g.tokens < r.max_tokens {
                        if stopping.load(Ordering::SeqCst) {
                            g.finish_reason = "length";
                            break;
                        }
                        for t in speculator.step().map_err(|e| e.0.into_bytes())? {
                            if g.tokens >= r.max_tokens || !take(t, &mut g)? {
                                break 'answer;
                            }
                        }
                    }
                    let stats = *speculator.stats();
                    g.drafted = stats.drafted;
                    g.accepted = stats.accepted;
                }
            }
            drop(take);
            self.engine.end_speculation(r.prompt.len() + g.tokens)?;
        }
        while !self.engine.drafting() && g.tokens < r.max_tokens {
            if stopping.load(Ordering::SeqCst) {
                // Shutting down: end this answer here, as a truncation.
                g.finish_reason = "length";
                break;
            }
            let next = self.engine.sample(&mut sampler)?;
            if tokenizer.is_end_of_generation(next) {
                break;
            }
            let piece = piece_of(next)?;
            if split.ends_turn(&g, piece) {
                break;
            }
            g.tokens += 1;
            self.cached.push(next);
            match split.feed(&mut g, piece, tokenizer.is_control(next), &mut emit) {
                Fed::Go => {}
                Fed::Abort => {
                    g.finish_reason = "abort";
                    break;
                }
                Fed::Stop => break,
            }
            if g.tokens < r.max_tokens {
                self.engine.eval(&[next])?;
            }
        }
        split.finish(&mut g, &mut emit);
        if g.finish_reason != "abort" && !stopping.load(Ordering::SeqCst) {
            g.finish_reason = if split.stopped_by_string() || g.tokens < r.max_tokens {
                "stop"
            } else {
                "length"
            };
        }
        g.gen_seconds = gen_start.elapsed().as_secs_f64();
        Ok(g)
    }
}

/// The tag that ends the reasoning block a prompt ends inside, if it does: Qwen3.5's
/// and Qwen4's generation prompts open <think>; Gemma 4's, after tool results with
/// thinking on, open its thought channel (`<|channel>thought\n`).
pub fn open_reasoning(prompt: &[u8]) -> Option<&'static [u8]> {
    if prompt.ends_with(b"<think>\n") || prompt.ends_with(b"<think>") {
        Some(b"</think>")
    } else if prompt.ends_with(b"<|channel>thought\n") {
        Some(b"<channel|>")
    } else if prompt.ends_with(GLIMMER_HEADER) {
        Some(GLIMMER_HEADER)
    } else {
        None
    }
}

/// Muse Glimmer's generation prompt: the model writes its message's header
/// (" to=<recipient>") and then <|message|>. As `open_reasoning`'s answer it tells
/// the `Splitter` the answer starts in a header.
pub const GLIMMER_HEADER: &[u8] = b"<|start|>assistant";

/// Where a Muse Glimmer message goes, by its header's recipient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlimmerBlock {
    /// Not a Muse Glimmer answer.
    None,
    /// Inside a header, before <|message|>.
    Header,
    /// A message's text: the reasoning ("self"), the answer or an update, or a call.
    Body,
}

/// What feeding a token to a `Splitter` asks of the generation loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fed {
    /// Go on: evaluate the token and sample the next.
    Go,
    /// emit returned false (the client is gone).
    Abort,
    /// A stop string ended the answer.
    Stop,
}

/// Splits generated tokens, as they come, into the answer, the reasoning and
/// the tool-call blocks of a `Generated` (the server's streaming, and `brisk
/// agent`'s): <think>...</think> (Qwen3/DeepSeek), <|channel>thought\n...<channel|>
/// (Gemma 4), <|content_thinking|>...<|end_message|> (Inkling); <tool_call>
/// blocks (Qwen), <|tool_call>...<tool_call|> (Gemma 4) and Inkling's
/// <|message_model|>name<|content_invoke_tool_json|>{...}<|end_message|>.
pub struct Splitter<'r> {
    separate_reasoning: bool,
    tools: bool,
    hold_content: bool,
    stop: &'r [Vec<u8>],
    longest_stop: usize,
    /// Decoded text not yet emitted (incomplete UTF-8, or a possible stop-string prefix).
    pending: Vec<u8>,
    stopped_by_string: bool,
    /// Inside a <think> block (the tags are single tokens).
    reasoning: bool,
    /// The tag that ends the reasoning block opened (</think>, <channel|>, <|end_message|>).
    reasoning_end: &'static [u8],
    /// Inside a <tool_call> block (Qwen: also single tokens).
    call: bool,
    /// Inkling: after a <|message_model|> header, the text before the block's content tag
    /// (a call's function name, which its JSON repeats) is held until that tag.
    header: bool,
    header_text: Vec<u8>,
    /// The newlines the templates put after the tags are dropped.
    skip_newlines: bool,
    /// Gemma 4: "thought\n" after <|channel>.
    skip_channel_name: bool,
    /// Muse Glimmer: in a header or a message (`GlimmerBlock::None`: another model).
    glimmer: GlimmerBlock,
    /// Muse Glimmer: a call's message ended (<|eom|>): the turn is over at the next token.
    glimmer_called: bool,
}

impl<'r> Splitter<'r> {
    /// `open`: the prompt ends inside a reasoning block the model continues, which
    /// this tag ends (`open_reasoning`).
    pub fn new(
        separate_reasoning: bool,
        open: Option<&'static [u8]>,
        tools: bool,
        hold_content: bool,
        stop: &'r [Vec<u8>],
    ) -> Splitter<'r> {
        Splitter {
            separate_reasoning,
            tools,
            hold_content,
            stop,
            longest_stop: stop.iter().map(Vec::len).max().unwrap_or(0),
            pending: Vec::new(),
            stopped_by_string: false,
            reasoning: separate_reasoning && open.is_some() && open != Some(GLIMMER_HEADER),
            reasoning_end: open.filter(|&o| o != GLIMMER_HEADER).unwrap_or(b"</think>"),
            call: false,
            header: false,
            header_text: Vec::new(),
            skip_newlines: false,
            skip_channel_name: false,
            glimmer: if open == Some(GLIMMER_HEADER) {
                GlimmerBlock::Header
            } else {
                GlimmerBlock::None
            },
            glimmer_called: false,
        }
    }

    /// Gemma 4 asks for the result after a call: its turn is over.
    /// Muse Glimmer's turn is over once a call's message has ended.
    pub fn ends_turn(&self, g: &Generated, piece: &[u8]) -> bool {
        (!g.calls.is_empty() && !self.call && piece == b"<|tool_response>") || self.glimmer_called
    }

    pub fn stopped_by_string(&self) -> bool {
        self.stopped_by_string
    }

    /// Inside a tool-call block (its last call is incomplete if the answer stops here).
    pub fn in_call(&self) -> bool {
        self.call
    }

    /// Inside a reasoning block: the tag that ends it.
    pub fn reasoning_end(&self) -> Option<&'static [u8]> {
        self.reasoning.then_some(self.reasoning_end)
    }

    fn flush(&self, g: &mut Generated, piece: &[u8], emit: &mut dyn FnMut(&[u8], bool) -> bool) -> bool {
        if self.call {
            if let Some(c) = g.calls.last_mut() {
                c.extend_from_slice(piece);
            }
            return true;
        }
        if self.reasoning {
            g.reasoning.extend_from_slice(piece);
        } else {
            g.text.extend_from_slice(piece);
        }
        if self.hold_content && !self.reasoning {
            true
        } else {
            emit(piece, self.reasoning)
        }
    }

    /// Takes the next generated token (its piece, and whether it is a control token).
    pub fn feed(
        &mut self,
        g: &mut Generated,
        piece: &[u8],
        control: bool,
        emit: &mut dyn FnMut(&[u8], bool) -> bool,
    ) -> Fed {
        if self.glimmer != GlimmerBlock::None {
            return self.feed_glimmer(g, piece, control, emit);
        }
        // Qwen3/DeepSeek: <think>...</think>. Gemma 4: <|channel>thought\n...<channel|> (the name after
        // the opening token is dropped up to its newline).
        // Inkling: <|content_thinking|>...<|end_message|> (its other block headers are control tokens).
        let think_tag = self.separate_reasoning
            && matches!(
                piece,
                b"<think>" | b"</think>" | b"<|channel>" | b"<channel|>" | b"<|content_thinking|>" | b"<|end_message|>"
            );
        // Inkling: <|message_model|>name<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>
        let inkling_call = self.tools && piece == b"<|content_invoke_tool_json|>";
        if self.tools && control {
            if self.header && !inkling_call {
                // not a call: the held text (normally none) belongs to the block
                self.pending.extend_from_slice(&self.header_text);
            }
            self.header = piece == b"<|message_model|>";
            self.header_text.clear();
        } else if self.header {
            self.header_text.extend_from_slice(piece);
            return Fed::Go;
        }
        let call_tag = self.tools
            && (inkling_call
                || (self.call && piece == b"<|end_message|>")
                || matches!(
                    piece,
                    b"<tool_call>" | b"</tool_call>" | b"<|tool_call>" | b"<tool_call|>"
                ));
        if think_tag || call_tag {
            if !self.pending.is_empty() {
                // Whatever was held back belongs to the block that just ended.
                let pending = std::mem::take(&mut self.pending);
                if !self.flush(g, &pending, emit) {
                    return Fed::Abort;
                }
            }
            if think_tag {
                self.reasoning = piece == b"<think>" || piece == b"<|channel>" || piece == b"<|content_thinking|>";
                match piece {
                    b"<think>" => self.reasoning_end = b"</think>",
                    b"<|channel>" => self.reasoning_end = b"<channel|>",
                    b"<|content_thinking|>" => self.reasoning_end = b"<|end_message|>",
                    _ => {}
                }
                self.skip_channel_name = piece == b"<|channel>";
            }
            if call_tag {
                self.call = piece == b"<tool_call>" || piece == b"<|tool_call>" || inkling_call;
                if self.call {
                    g.calls.push(Vec::new());
                }
            }
            self.skip_newlines = true;
            return Fed::Go;
        }
        // A call keeps its control tokens (Gemma 4's <|"|> string marks).
        if !control || self.call {
            let mut text = piece;
            if self.skip_channel_name {
                match text.iter().position(|&c| c == b'\n') {
                    None => text = &[],
                    Some(nl) => {
                        text = &text[nl + 1..];
                        self.skip_channel_name = false;
                    }
                }
            }
            if self.skip_newlines {
                while let [b'\n', rest @ ..] = text {
                    text = rest;
                }
                self.skip_newlines = text.is_empty();
            }
            self.pending.extend_from_slice(text);
        }
        // Stop strings: the last longest_stop - 1 bytes are always held back,
        // so a stop string can only appear within `pending`.
        for s in self.stop {
            if let Some(at) = find(&self.pending, s) {
                self.pending.truncate(at);
                self.stopped_by_string = true;
            }
        }
        let mut ready = complete_utf8_prefix(&self.pending);
        if !self.stopped_by_string && self.longest_stop > 1 {
            ready = ready.min(self.pending.len().saturating_sub(self.longest_stop - 1));
        }
        if ready > 0 {
            let piece: Vec<u8> = self.pending.drain(..ready).collect();
            if !self.flush(g, &piece, emit) {
                return Fed::Abort;
            }
        }
        if self.stopped_by_string {
            return Fed::Stop;
        }
        Fed::Go
    }

    /// Muse Glimmer: `<|start|>assistant to=<recipient><|message|>...` messages
    /// ended by <|eom|> or <|eot|>; "self" is the reasoning, "user" (or no
    /// recipient) and "commentary" the answer, any other recipient a call (its
    /// <atem:function_calls> markup, parsed by `tool_calls_of`).
    fn feed_glimmer(
        &mut self,
        g: &mut Generated,
        piece: &[u8],
        control: bool,
        emit: &mut dyn FnMut(&[u8], bool) -> bool,
    ) -> Fed {
        let flush_pending = |s: &mut Self, g: &mut Generated, emit: &mut dyn FnMut(&[u8], bool) -> bool| {
            if s.pending.is_empty() {
                return true;
            }
            let pending = std::mem::take(&mut s.pending);
            s.flush(g, &pending, emit)
        };
        if control && piece == b"<|start|>" {
            if !flush_pending(self, g, emit) {
                return Fed::Abort;
            }
            self.reasoning = false;
            self.call = false;
            self.glimmer = GlimmerBlock::Header;
            self.header_text.clear();
            return Fed::Go;
        }
        if self.glimmer == GlimmerBlock::Header {
            if !(control && piece == b"<|message|>") {
                self.header_text.extend_from_slice(piece);
                return Fed::Go;
            }
            // "assistant to=<recipient>", or " to=<recipient>" after the generation prompt
            let header = std::mem::take(&mut self.header_text);
            let recipient = match find(&header, b"to=") {
                Some(at) => trim(&header[at + 3..]).to_vec(),
                None => Vec::new(),
            };
            self.glimmer = GlimmerBlock::Body;
            match recipient.as_slice() {
                b"self" => {
                    self.reasoning = self.separate_reasoning;
                    self.reasoning_end = b"<|eom|>";
                }
                b"" | b"user" | b"commentary" => {}
                _ if self.tools => {
                    self.call = true;
                    g.calls.push(Vec::new());
                }
                _ => {}
            }
            return Fed::Go;
        }
        if control && (piece == b"<|eom|>" || piece == b"<|eot|>") {
            if !flush_pending(self, g, emit) {
                return Fed::Abort;
            }
            if self.call {
                self.call = false;
                self.glimmer_called = true;
            }
            self.reasoning = false;
            return Fed::Go;
        }
        if !control || self.call {
            self.pending.extend_from_slice(piece);
        }
        for s in self.stop {
            if let Some(at) = find(&self.pending, s) {
                self.pending.truncate(at);
                self.stopped_by_string = true;
            }
        }
        let mut ready = complete_utf8_prefix(&self.pending);
        if !self.stopped_by_string && self.longest_stop > 1 {
            ready = ready.min(self.pending.len().saturating_sub(self.longest_stop - 1));
        }
        if ready > 0 {
            let piece: Vec<u8> = self.pending.drain(..ready).collect();
            if !self.flush(g, &piece, emit) {
                return Fed::Abort;
            }
        }
        if self.stopped_by_string {
            return Fed::Stop;
        }
        Fed::Go
    }

    /// The end of the answer: what was held back is flushed (unless the answer
    /// was aborted), and the calls' text trimmed.
    pub fn finish(&mut self, g: &mut Generated, emit: &mut dyn FnMut(&[u8], bool) -> bool) {
        if !self.pending.is_empty() && g.finish_reason != "abort" {
            let pending = std::mem::take(&mut self.pending);
            self.flush(g, &pending, emit);
        }
        for c in &mut g.calls {
            *c = trim(c).to_vec();
        }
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

/// An attribute's text with the template's escapes undone (esc_attr).
fn unescape_attr(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        let (text, len): (&[u8], usize) = if rest.starts_with(b"&amp;") {
            (b"&", 5)
        } else if rest.starts_with(b"&quot;") {
            (b"\"", 6)
        } else if rest.starts_with(b"&#39;") {
            (b"'", 5)
        } else if rest.starts_with(b"&lt;") {
            (b"<", 4)
        } else if rest.starts_with(b"&gt;") {
            (b">", 4)
        } else {
            (&s[i..i + 1], 1)
        };
        out.extend_from_slice(text);
        i += len;
    }
    out
}

/// Muse Glimmer's call markup as {"name": ..., "arguments": {...}}: strings as
/// written, other JSON values (numbers, booleans, objects, arrays) typed, unless
/// `raw` (the text asked for). None if it does not parse.
fn atem_call(c: &[u8], raw: bool) -> Result<Option<Vec<u8>>, Fail> {
    const INVOKE: &[u8] = b"<atem:invoke name=\"";
    const PARAM: &[u8] = b"<atem:parameter name=\"";
    const PARAM_END: &[u8] = b"</atem:parameter>";
    let Some(at) = find(c, INVOKE) else {
        return Ok(None);
    };
    let name_start = at + INVOKE.len();
    let Some(name_end) = find_from(c, b"\">", name_start) else {
        return Ok(None);
    };
    let Some(invoke_end) = find_from(c, b"</atem:invoke>", name_end) else {
        return Ok(None);
    };
    let mut args = Vec::new();
    let mut from = name_end + 2;
    while let Some(p) = find_from(c, PARAM, from).filter(|&p| p < invoke_end) {
        let key_start = p + PARAM.len();
        let Some(key_end) = find_from(c, b"\">", key_start) else {
            return Ok(None);
        };
        let Some(v_end) = find_from(c, PARAM_END, key_end) else {
            return Ok(None);
        };
        let value = &c[key_end + 2..v_end];
        let parsed = match json::parse(value) {
            _ if raw => Json::Str(value.to_vec()),
            None | Some(Json::Str(_)) => Json::Str(value.to_vec()),
            Some(v) => v,
        };
        json::object_set(&mut args, unescape_attr(&c[key_start..key_end]), parsed);
        from = v_end + PARAM_END.len();
    }
    let mut text = b"{\"name\": ".to_vec();
    text.extend_from_slice(&dump(&Json::Str(unescape_attr(&c[name_start..name_end])))?);
    text.extend_from_slice(b", \"arguments\": ");
    text.extend_from_slice(&dump(&Json::Object(args))?);
    text.push(b'}');
    Ok(Some(text))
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
        if c.starts_with(b"<atem:function_calls>") {
            // Muse Glimmer: <atem:invoke name="f"><atem:parameter name="k">v</atem:parameter>...
            if let Some(text) = atem_call(&c, r.raw_parameters)? {
                if add_call(&mut calls, r, id, &text, "arguments")? {
                    continue;
                }
            }
            keep_in_text(g, &[&c]);
            continue;
        }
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
                // Numbers, objects and arrays keep their type (unless the text is asked for).
                let parsed = match json::parse(value) {
                    _ if r.raw_parameters => Json::Str(value.to_vec()),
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

    #[test]
    fn a_prompt_may_end_inside_a_reasoning_block() {
        assert_eq!(
            open_reasoning(b"<|im_start|>assistant\n<think>\n"),
            Some(&b"</think>"[..])
        );
        assert_eq!(
            open_reasoning(b"<|im_start|>assistant\n<think>"),
            Some(&b"</think>"[..])
        );
        // Gemma 4 with thinking on, after tool results: its thought channel, already named
        assert_eq!(
            open_reasoning(b"<tool_response|><|channel>thought\n"),
            Some(&b"<channel|>"[..])
        );
        assert_eq!(open_reasoning(b"<|turn>model\n"), None);
        assert_eq!(open_reasoning(b"<think>\n\n</think>\n\n"), None);
    }

    fn image(bytes: &[u8], width: usize, height: usize) -> Arc<RequestImage> {
        Arc::new(RequestImage {
            bytes: bytes.to_vec(),
            content: Content::Image(crate::image::Rgb {
                width: 1,
                height: 1,
                data: vec![0; 3],
            }),
            width,
            height,
        })
    }

    #[test]
    fn prefixes_compare_images_by_their_bytes() {
        const I: Token = IMAGE_TOKEN;
        let a = image(b"first", 2, 2);
        let a_again = image(b"first", 2, 2);
        let b = image(b"second", 2, 2);
        let prompt = [1, 2, I, I, I, I, 3, 4];
        let cached = [1, 2, I, I, I, I, 3, 5];
        let starts = |img: &Arc<RequestImage>| vec![(2usize, Arc::clone(img))];
        // the same image (another request's copy of its bytes): the prefix runs past it
        assert_eq!(common_prefix(&prompt, &starts(&a), &cached, &starts(&a_again)), 7);
        // another image of the same size at the same place: the prefix ends before it
        assert_eq!(common_prefix(&prompt, &starts(&a), &cached, &starts(&b)), 2);
        // an image against text, and text against nothing
        assert_eq!(common_prefix(&prompt, &starts(&a), &[1, 2, 9], &[]), 2);
        assert_eq!(common_prefix(&[1, 2], &[], &[], &[]), 0);
        // the same bytes as a different grid (another projector setting) are not the same rows
        let wide = image(b"first", 4, 1);
        assert_eq!(common_prefix(&prompt, &starts(&a), &cached, &starts(&wide)), 2);
        // an image cut off by the end of one prompt is not shared
        assert_eq!(common_prefix(&prompt[..4], &starts(&a), &cached, &starts(&a_again)), 2);
        // starts are found in order
        let two = [I, I, 7, I, I, I, I];
        let found = image_starts(&two, &[image(b"x", 2, 1), image(b"y", 2, 2)]);
        assert_eq!(found.iter().map(|(s, _)| *s).collect::<Vec<_>>(), vec![0, 3]);
    }

    #[test]
    fn prefixes_compare_audio_by_its_bytes() {
        const I: Token = IMAGE_TOKEN;
        let clip = |bytes: &[u8], rows: usize| {
            Arc::new(RequestImage {
                bytes: bytes.to_vec(),
                content: Content::Audio(vec![0.0; 640 * rows]),
                width: rows,
                height: 1,
            })
        };
        let prompt = [1, I, I, I, 3];
        let cached = [1, I, I, I, 4];
        let at = |c: &Arc<RequestImage>| vec![(1usize, Arc::clone(c))];
        // the same clip (its file's bytes) is reused, another clip of as many rows is not
        assert_eq!(
            common_prefix(&prompt, &at(&clip(b"a", 3)), &cached, &at(&clip(b"a", 3))),
            4
        );
        assert_eq!(
            common_prefix(&prompt, &at(&clip(b"a", 3)), &cached, &at(&clip(b"b", 3))),
            1
        );
        // nor an image of the same bytes and rows (a different medium)
        let as_image = image(b"a", 3, 1);
        assert_eq!(common_prefix(&prompt, &at(&clip(b"a", 3)), &cached, &at(&as_image)), 1);
    }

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
            drafted: 0,
            accepted: 0,
        }
    }

    fn dumped(calls: &[Json]) -> String {
        String::from_utf8(dump(&Json::Array(calls.to_vec())).unwrap()).unwrap()
    }

    #[test]
    fn muse_glimmer_messages_split_and_a_call_ends_the_turn() {
        let stop = Vec::new();
        let mut s = Splitter::new(
            true,
            open_reasoning(b"<|start|>system<|message|>x<|eot|><|start|>assistant"),
            true,
            false,
            &stop,
        );
        let mut g = generated("", &[]);
        let mut shown = Vec::new();
        let mut emit = |p: &[u8], _: bool| {
            shown.extend_from_slice(p);
            true
        };
        // (piece, control) as the model writes them: reasoning, an update, then a call
        let tokens: &[(&str, bool)] = &[
            (" to", false),
            ("=self", false),
            ("<|message|>", true),
            ("Read it", false),
            (" first.", false),
            ("<|eom|>", true),
            ("<|start|>", true),
            ("assistant to=commentary", false),
            ("<|message|>", true),
            ("Looking.", false),
            ("<|eom|>", true),
            ("<|start|>", true),
            ("assistant to=read_file", false),
            ("<|message|>", true),
            ("<atem:function_calls>\n<atem:invoke name=\"read_file\">\n", false),
            ("<atem:parameter name=\"file_path\">a <b>.py</atem:parameter>\n", false),
            ("<atem:parameter name=\"start_line\">3</atem:parameter>\n", false),
            ("</atem:invoke>\n</atem:function_calls>", false),
        ];
        for &(piece, control) in tokens {
            assert!(!s.ends_turn(&g, piece.as_bytes()));
            assert_eq!(s.feed(&mut g, piece.as_bytes(), control, &mut emit), Fed::Go);
        }
        assert!(s.in_call());
        assert!(!s.ends_turn(&g, b"<|eom|>"));
        s.feed(&mut g, b"<|eom|>", true, &mut emit);
        assert!(!s.in_call());
        assert!(s.ends_turn(&g, b"<|start|>")); // the call's message ended the turn
        s.finish(&mut g, &mut emit);
        assert_eq!(g.reasoning, b"Read it first.");
        assert_eq!(g.text, b"Looking.");
        let r = Request {
            tools: true,
            tool_names: vec![b"read_file".to_vec()],
            ..Default::default()
        };
        let calls = tool_calls_of(&mut g, &r, "c").unwrap();
        assert_eq!(
            dumped(&calls),
            r#"[{"id":"c-0","type":"function","function":{"name":"read_file","arguments":"{\"file_path\":\"a <b>.py\",\"start_line\":3}"}}]"#
        );
        // an answer to the user ends with the turn's end token (the loop's), no call
        let mut s = Splitter::new(true, Some(GLIMMER_HEADER), true, false, &stop);
        let mut g = generated("", &[]);
        for &(piece, control) in &[(" to=user", false), ("<|message|>", true), ("Done.", false)] {
            s.feed(&mut g, piece.as_bytes(), control, &mut |_: &[u8], _: bool| true);
        }
        s.finish(&mut g, &mut |_: &[u8], _: bool| true);
        assert_eq!((g.text.as_slice(), g.calls.len()), (&b"Done."[..], 0));
        // a call that does not parse stays in the text
        let mut g = generated("", &["<atem:function_calls>\n<atem:invoke name=\"read_file"]);
        assert!(tool_calls_of(&mut g, &r, "c").unwrap().is_empty());
        assert!(g.text.starts_with(b"<atem:function_calls>"));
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
    fn raw_parameters_keep_the_text() {
        let r = Request {
            tools: true,
            raw_parameters: true,
            tool_names: vec![b"write_file".to_vec()],
            ..Default::default()
        };
        let mut g = generated(
            "",
            &[
                "<function=write_file>\n<parameter=content>\n{\"a\": 1.50}\n\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>",
            ],
        );
        let calls = tool_calls_of(&mut g, &r, "c").unwrap();
        assert_eq!(
            dumped(&calls),
            r#"[{"id":"c-0","type":"function","function":{"name":"write_file","arguments":"{\"content\":\"{\\\"a\\\": 1.50}\\n\",\"n\":\"3\"}"}}]"#
        );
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
