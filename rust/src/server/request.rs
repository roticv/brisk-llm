//! What a request asks for, read from its JSON as the C++ server read it with
//! nlohmann/json: the same fields, defaults and checks, and the same error
//! messages (nlohmann's own for a field of the wrong type).

use std::sync::Arc;

use crate::audio;
use crate::chat::json::{self, Json};
use crate::chat::{self, ChatFile, Format, Message, Options, ToolCall};
use crate::image::{self, Rgb};
use crate::multimodal::{self, Piece};
use crate::projector::Projector;
use crate::tokenizer::{Token, Tokenizer};

use super::engine::SamplerConfig;

/// An error message (bytes: it may quote the request).
pub type Fail = Vec<u8>;

// ---- nlohmann's accessors ----

/// type_error 302, as get<T>() throws it.
fn type_error(expected: &str, j: &Json) -> Fail {
    format!(
        "[json.exception.type_error.302] type must be {expected}, but is {}",
        j.type_name()
    )
    .into_bytes()
}

/// The member `key` as value() looks it up: a type_error 306 for a value that is no object.
fn member<'a>(obj: &'a Json, key: &str) -> Result<Option<&'a Json>, Fail> {
    if !obj.is_object() {
        return Err(format!(
            "[json.exception.type_error.306] cannot use value() with {}",
            obj.type_name()
        )
        .into_bytes());
    }
    Ok(obj.get(key))
}

/// value(key, "default").
pub fn value_str(obj: &Json, key: &str, default: &[u8]) -> Result<Vec<u8>, Fail> {
    match member(obj, key)? {
        None => Ok(default.to_vec()),
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(j) => Err(type_error("string", j)),
    }
}

/// value(key, bool).
pub fn value_bool(obj: &Json, key: &str, default: bool) -> Result<bool, Fail> {
    match member(obj, key)? {
        None => Ok(default),
        Some(Json::Bool(b)) => Ok(*b),
        Some(j) => Err(type_error("boolean", j)),
    }
}

/// value(key, 0.5f): any number, or a boolean (nlohmann converts those to the arithmetic types but its own).
fn value_f32(obj: &Json, key: &str, default: f32) -> Result<f32, Fail> {
    match member(obj, key)? {
        None => Ok(default),
        Some(Json::UInt(u)) => Ok(*u as f32),
        Some(Json::Int(i)) => Ok(*i as f32),
        Some(Json::Float(f)) => Ok(*f as f32),
        Some(Json::Bool(b)) => Ok(f32::from(u8::from(*b))),
        Some(j) => Err(type_error("number", j)),
    }
}

/// value(key, 20u), converted as static_cast does (a float saturates, as on ARM).
fn value_u32(obj: &Json, key: &str, default: u32) -> Result<u32, Fail> {
    match member(obj, key)? {
        None => Ok(default),
        Some(Json::UInt(u)) => Ok(*u as u32),
        Some(Json::Int(i)) => Ok(*i as u32),
        Some(Json::Float(f)) => Ok(*f as u32),
        Some(Json::Bool(b)) => Ok(u32::from(*b)),
        Some(j) => Err(type_error("number", j)),
    }
}

/// get<std::uint64_t>() (or size_t) of a number.
fn number_u64(j: &Json) -> u64 {
    match j {
        Json::UInt(u) => *u,
        Json::Int(i) => *i as u64,
        Json::Float(f) => *f as u64,
        _ => 0,
    }
}

fn is_number(j: &Json) -> bool {
    matches!(j, Json::UInt(_) | Json::Int(_) | Json::Float(_))
}

fn array_of<'a>(obj: &'a Json, key: &str) -> Option<&'a [Json]> {
    match obj.get(key) {
        Some(Json::Array(items)) => Some(items),
        _ => None,
    }
}

fn dump(j: &Json) -> Result<Vec<u8>, Fail> {
    json::dump(j).map_err(String::into_bytes)
}

pub fn object(entries: Vec<(&str, Json)>) -> Json {
    Json::Object(entries.into_iter().map(|(k, v)| (k.as_bytes().to_vec(), v)).collect())
}

pub fn string(s: impl Into<Vec<u8>>) -> Json {
    Json::Str(s.into())
}

// ---- chat requests ----

#[derive(Default)]
struct OwnedCall {
    name: Vec<u8>,
    arguments: Vec<u8>,
    id: Vec<u8>,
}

#[derive(Default)]
struct OwnedMessage {
    role: Vec<u8>,
    content: Vec<u8>,
    tool_call_id: Vec<u8>,
    reasoning: Vec<u8>,
    tool_calls: Vec<OwnedCall>,
}

/// A chat request rendered: the prompt, and the tool definitions it offered (as JSON text).
pub struct ChatRequest {
    pub text: Vec<u8>,
    pub tools: Vec<Vec<u8>>,
    /// The media's bytes (`image_url` and `input_audio` parts), in the order of their markers in `text`.
    pub images: Vec<Vec<u8>>,
}

/// Renders an OpenAI chat request (messages, tools, enable_thinking, ...) into the model's prompt.
pub fn render_chat_request(file: &ChatFile, body: &Json) -> Result<ChatRequest, Fail> {
    render_chat_request_with(file, body, None)
}

/// The bytes of an `image_url` part's `data:` URL (base64), or of an
/// `input_audio` part's data (`data` or `url`: a data: URL or bare base64, as
/// llama-server takes it; its `format` is not needed: the bytes say).
fn image_bytes(part: &Json) -> Result<Vec<u8>, Fail> {
    if let Some(audio) = part.get("input_audio") {
        let data = match (audio.get("data"), audio.get("url")) {
            (Some(Json::Str(d)), _) | (None, Some(Json::Str(d))) => d.clone(),
            _ => return Err(b"an input_audio part needs data".to_vec()),
        };
        if data.starts_with(b"http://") || data.starts_with(b"https://") {
            return Err(b"audio must be base64 or a data: URL; remote URLs are not fetched".to_vec());
        }
        if !data.starts_with(b"data:") {
            return base64_decode(&data).ok_or_else(|| b"invalid base64 in an input_audio part".to_vec());
        }
        return data_url(&data);
    }
    let url = match part.get("image_url") {
        Some(Json::Str(u)) => u.clone(),
        Some(obj) if obj.is_object() => value_str(obj, "url", b"")?,
        _ => return Err(b"an image_url part needs a url".to_vec()),
    };
    if !url.starts_with(b"data:") {
        return Err(b"images must be data: URLs (base64); remote URLs are not fetched".to_vec());
    }
    data_url(&url)
}

/// A base64 `data:` URL's bytes.
fn data_url(url: &[u8]) -> Result<Vec<u8>, Fail> {
    let rest = &url[b"data:".len()..];
    let Some(comma) = rest.iter().position(|&c| c == b',') else {
        return Err(b"malformed data: URL".to_vec());
    };
    if !rest[..comma].ends_with(b";base64") {
        return Err(b"data: URLs must be base64".to_vec());
    }
    base64_decode(&rest[comma + 1..]).ok_or_else(|| b"invalid base64 in a data: URL".to_vec())
}

/// Standard base64 (padding optional, whitespace skipped).
pub fn base64_decode(text: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0;
    let mut padding = 0;
    for &c in text {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                padding += 1;
                continue;
            }
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        if padding != 0 {
            return None; // data after padding
        }
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    if padding > 2 || bits >= 6 {
        return None;
    }
    Some(out)
}

/// As `render_chat_request`; with a marker, `image_url` parts become the marker in
/// their message's text (the parts joined with newlines, but none next to a marker,
/// as llama.cpp joins them) and their bytes are returned. Without one they are refused.
pub fn render_chat_request_with(file: &ChatFile, body: &Json, marker: Option<&[u8]>) -> Result<ChatRequest, Fail> {
    let mut images = Vec::new();
    let Some(items) = array_of(body, "messages") else {
        return Err(b"'messages' must be an array".to_vec());
    };
    let mut messages = Vec::with_capacity(items.len());
    for m in items {
        let mut msg = OwnedMessage {
            role: value_str(m, "role", b"")?,
            tool_call_id: value_str(m, "tool_call_id", b"")?,
            ..Default::default()
        };
        if let Some(Json::Str(r)) = m.get("reasoning_content") {
            msg.reasoning = r.clone();
        }
        if let Some(Json::Array(calls)) = m.get("tool_calls") {
            for c in calls {
                let f = c.get("function").unwrap_or(c);
                let name = value_str(f, "name", b"")?;
                let arguments = match f.get("arguments") {
                    Some(Json::Str(s)) => s.clone(),
                    Some(args) => dump(args)?,
                    None => b"{}".to_vec(),
                };
                let id = value_str(c, "id", b"")?;
                msg.tool_calls.push(OwnedCall { name, arguments, id });
            }
        }
        match m.get("content") {
            None | Some(Json::Null) => {}
            Some(Json::Str(s)) => msg.content = s.clone(),
            Some(Json::Array(parts)) => {
                let mut has_image = false;
                for part in parts {
                    if matches!(value_str(part, "type", b"")?.as_slice(), b"image_url" | b"input_audio") {
                        has_image = true;
                    }
                }
                if !has_image {
                    // Content parts: the text ones are joined.
                    for part in parts {
                        if value_str(part, "type", b"")? == b"text" {
                            msg.content.extend_from_slice(&value_str(part, "text", b"")?);
                        }
                    }
                } else {
                    let Some(marker) = marker else {
                        return Err(b"this server takes no images or audio (start it with --mmproj)".to_vec());
                    };
                    let mut last_was_image = false;
                    for part in parts {
                        match value_str(part, "type", b"")?.as_slice() {
                            b"text" => {
                                if !last_was_image && !msg.content.is_empty() {
                                    msg.content.push(b'\n');
                                }
                                msg.content.extend_from_slice(&value_str(part, "text", b"")?);
                                last_was_image = false;
                            }
                            b"image_url" | b"input_audio" => {
                                images.push(image_bytes(part)?);
                                msg.content.extend_from_slice(marker);
                                last_was_image = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
            Some(_) => return Err(b"message content must be a string or an array of parts".to_vec()),
        }
        messages.push(msg);
    }
    let mut tools = Vec::new();
    if let Some(defs) = array_of(body, "tools") {
        // Normalised as llama.cpp does before rendering: type, then name, description and
        // parameters (an empty object when missing); other keys dropped.
        for t in defs {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name") else {
                return Err(b"each tool needs a function name".to_vec());
            };
            let tool = object(vec![
                ("type", string("function")),
                (
                    "function",
                    object(vec![
                        ("name", name.clone()),
                        ("description", string(value_str(f, "description", b"")?)),
                        (
                            "parameters",
                            f.get("parameters").cloned().unwrap_or(Json::Object(Vec::new())),
                        ),
                    ]),
                ),
            ]);
            tools.push(dump(&tool)?);
        }
    }
    let mut co = Options::default();
    let kwargs = body.get("chat_template_kwargs").filter(|k| k.is_object());
    let reasoning = body.get("reasoning").filter(|r| r.is_object());
    // Qwen3's reasoning: enable_thinking at the top level or in chat_template_kwargs (both are in use).
    if let Some(k) = kwargs {
        co.think = value_bool(k, "enable_thinking", true)?;
    }
    co.think = value_bool(body, "enable_thinking", co.think)?;
    if let Some(r) = reasoning {
        co.think = value_str(r, "effort", b"medium")? != b"none";
    }
    // Qwen4's reasoning effort: reasoning_effort at the top level or in chat_template_kwargs, or reasoning.effort.
    // (Inkling's template also takes a number.)
    let inkling = matches!(chat::format_of(file), Ok(chat::Format::Inkling));
    for e in [
        kwargs.and_then(|k| k.get("reasoning_effort")),
        body.get("reasoning_effort"),
    ]
    .into_iter()
    .flatten()
    {
        match e {
            Json::Str(e) => {
                co.reasoning_effort = e.clone();
                co.reasoning_effort_number = None;
            }
            Json::Int(_) | Json::UInt(_) | Json::Float(_) if inkling => {
                co.reasoning_effort_number = Some(match *e {
                    Json::Int(i) => i as f64,
                    Json::UInt(u) => u as f64,
                    Json::Float(f) => f,
                    _ => unreachable!(),
                });
            }
            _ => {}
        }
    }
    if let Some(r) = reasoning.filter(|r| r.get("effort").is_some()) {
        co.reasoning_effort = value_str(r, "effort", b"high")?;
        co.reasoning_effort_number = None;
    }
    // Only Qwen4's template reads the effort with enable_thinking; others ignore one of them, as
    // llama.cpp's Jinja does, so the conflict with thinking turned off is refused there alone.
    if !co.think
        && !co.reasoning_effort.is_empty()
        && chat::qwen4_effort(&co.reasoning_effort) != b"off"
        && matches!(chat::format_of(file), Ok(chat::Format::Qwen4))
    {
        return Err(b"thinking is disabled but a reasoning effort is set".to_vec());
    }
    // Gemma 4 thinks only when asked (its template's default), by any of the three forms.
    co.think_requested = value_bool(body, "enable_thinking", false)?
        || match kwargs {
            Some(k) => value_bool(k, "enable_thinking", false)?,
            None => false,
        }
        || match reasoning {
            Some(r) => value_str(r, "effort", b"none")? != b"none",
            None => false,
        };
    co.tools = tools.iter().map(Vec::as_slice).collect();
    let messages: Vec<Message> = messages
        .iter()
        .map(|m| Message {
            role: &m.role,
            content: &m.content,
            tool_call_id: &m.tool_call_id,
            reasoning: &m.reasoning,
            tool_calls: m
                .tool_calls
                .iter()
                .map(|c| ToolCall {
                    name: &c.name,
                    arguments: &c.arguments,
                    id: &c.id,
                })
                .collect(),
        })
        .collect();
    let text = chat::render_file(file, &messages, co)?;
    Ok(ChatRequest { text, tools, images })
}

// ---- requests ----

/// An image or audio clip of a request: its file's bytes (what identifies
/// it), decoded, and the grid of rows it encodes to (audio: rows x 1).
#[derive(Debug)]
pub struct RequestImage {
    pub bytes: Vec<u8>,
    pub content: Content,
    pub width: usize,
    pub height: usize,
}

/// A decoded medium.
#[derive(Debug)]
pub enum Content {
    Image(Rgb),
    /// Mono samples at `audio::SAMPLE_RATE`.
    Audio(Vec<f32>),
}

/// The id that stands for a medium's rows in `Request::prompt`.
pub const IMAGE_TOKEN: Token = brisk_engine::speculative::MEDIA_ROW;

/// What a request asks for, after the OpenAI fields are read.
#[derive(Debug, Default)]
pub struct Request {
    /// The prompt's tokens; an image's rows are runs of IMAGE_TOKEN (width x height each, in `images` order).
    pub prompt: Vec<Token>,
    pub images: Vec<Arc<RequestImage>>,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub stop: Vec<Vec<u8>>,
    pub stream: bool,
    /// A <think> block goes to reasoning_content rather than inline in content.
    pub separate_reasoning: bool,
    /// The prompt ends inside a reasoning block the model continues: the tag that ends it
    /// (Qwen3.5 and Qwen4's <think>; Gemma 4's thought channel after tool results).
    pub reasoning_open: Option<&'static [u8]>,
    /// The request offered tools: <tool_call> blocks (Qwen) are parsed into tool_calls.
    pub tools: bool,
    /// A call is only a call when it names one of these.
    pub tool_names: Vec<Vec<u8>>,
    /// Llama 3 with tools: the whole answer may be a call, so content waits for the end.
    pub hold_content: bool,
    /// Qwen's XML calls: every parameter value kept as the text the model wrote (`brisk
    /// agent`, whose tools take file contents) rather than parsed as JSON where it parses.
    pub raw_parameters: bool,
}

/// What reading a request needs of the model.
pub struct Model<'a> {
    pub tokenizer: &'a Tokenizer,
    pub chat: ChatFile<'a>,
    pub format: Option<Format>,
    pub context: usize,
    /// The vision projector (`--mmproj`), if the server has one.
    pub projector: Option<&'a Projector>,
}

/// A seed for a request that sends none.
fn time_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

pub fn parse_request(model: &Model, body: &Json, chat: bool) -> Result<Request, Fail> {
    let mut r = Request::default();
    // A marker no client text contains: random per request.
    let marker = format!("<__brisk_image_{:016x}__>", time_seed() ^ 0x9E37_79B9_7F4A_7C15).into_bytes();
    let mut image_files = Vec::new();
    let text = if chat {
        let rendered = render_chat_request_with(&model.chat, body, model.projector.map(|_| marker.as_slice()))?;
        image_files = rendered.images;
        let text = rendered.text;
        r.reasoning_open = super::generate::open_reasoning(&text);
        r.tools = !rendered.tools.is_empty();
        for t in &rendered.tools {
            // The normalised definition's function name, when it is a string.
            if let Some(tj) = json::parse(t) {
                let f = tj.get("function").unwrap_or(&tj);
                if let Some(Json::Str(name)) = f.get("name") {
                    r.tool_names.push(name.clone());
                }
            }
        }
        r.hold_content = r.tools && model.format == Some(Format::Llama3);
        text
    } else {
        match body.get("prompt") {
            Some(Json::Str(p)) => p.clone(),
            _ => return Err(b"'prompt' must be a string".to_vec()),
        }
    };
    if image_files.is_empty() {
        r.prompt = model.tokenizer.encode(&text, true);
        if model.tokenizer.bos() >= 0 {
            r.prompt.insert(0, model.tokenizer.bos());
        }
    } else {
        let projector = model.projector.expect("images are only read with a projector");
        let mut kinds = Vec::with_capacity(image_files.len());
        for bytes in image_files {
            // As llama.cpp: the bytes say whether a part is audio or an image.
            let (content, width, height) = if audio::decode::is_audio(&bytes) {
                let a = projector.audio.as_ref().map_err(|e| e.clone().into_bytes())?;
                let samples = audio::decode_file(&bytes).map_err(String::into_bytes)?;
                let rows = audio::rows_for(samples.len(), &a.model.config);
                if rows == 0 {
                    return Err(b"audio: the clip is too short to encode".to_vec());
                }
                kinds.push(multimodal::Kind::Audio);
                (Content::Audio(samples), rows, 1)
            } else if !image::is_image(&bytes) {
                return Err(b"unsupported media: images must be PNG or JPEG, audio WAV".to_vec());
            } else {
                let rgb = image::decode(&bytes).map_err(String::into_bytes)?;
                let (width, height) = multimodal::grid_of(projector, &rgb);
                kinds.push(multimodal::Kind::Image);
                (Content::Image(rgb), width, height)
            };
            r.images.push(Arc::new(RequestImage {
                bytes,
                content,
                width,
                height,
            }));
        }
        for piece in multimodal::tokenize_at(model.tokenizer, &text, &marker, projector, &kinds) {
            match piece {
                Piece::Tokens(t) => r.prompt.extend_from_slice(&t),
                Piece::Media(i) => {
                    let Some(img) = r.images.get(i) else {
                        return Err(b"an image marker without an image".to_vec());
                    };
                    let n = img.width * img.height;
                    r.prompt.extend(std::iter::repeat_n(IMAGE_TOKEN, n));
                }
            }
        }
    }
    if r.prompt.is_empty() {
        return Err(b"the prompt is empty".to_vec());
    }
    let context = model.context;
    if r.prompt.len() + 1 > context {
        return Err(format!("the prompt has {} tokens; the context holds {context}", r.prompt.len()).into_bytes());
    }
    let room = context - r.prompt.len();
    let mut max_tokens = room;
    match (body.get("max_completion_tokens"), body.get("max_tokens")) {
        (Some(n), _) if is_number(n) => max_tokens = number_u64(n) as usize,
        (_, Some(n)) if is_number(n) => max_tokens = number_u64(n) as usize,
        _ => {}
    }
    r.max_tokens = max_tokens.min(room);
    // Sampling defaults when the client sends none: a mild temperature, as the API does.
    r.sampler.temperature = value_f32(body, "temperature", 0.7)?;
    r.sampler.top_p = value_f32(body, "top_p", 0.95)?;
    r.sampler.top_k = value_u32(body, "top_k", 20)?;
    r.sampler.seed = match body.get("seed") {
        Some(n) if is_number(n) => number_u64(n),
        _ => time_seed(),
    };
    match body.get("stop") {
        Some(Json::Str(s)) => r.stop.push(s.clone()),
        Some(Json::Array(items)) => {
            for s in items {
                if let Json::Str(s) = s {
                    r.stop.push(s.clone());
                }
            }
        }
        _ => {}
    }
    r.stream = value_bool(body, "stream", false)?;
    // reasoning_format: "separate" (the default, as llama-server and the DeepSeek API do) or "inline".
    r.separate_reasoning = value_str(body, "reasoning_format", b"separate")? != b"inline";
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Json {
        json::parse(text.as_bytes()).unwrap()
    }

    fn err(r: Result<impl std::fmt::Debug, Fail>) -> String {
        String::from_utf8(r.unwrap_err()).unwrap()
    }

    #[test]
    fn accessors_fail_as_nlohmann() {
        let j = parse(r#"{"s": "x", "n": 1, "f": -1.5, "b": true, "z": null}"#);
        assert_eq!(value_str(&j, "s", b"d").unwrap(), b"x");
        assert_eq!(value_str(&j, "missing", b"d").unwrap(), b"d");
        assert_eq!(
            err(value_str(&j, "n", b"")),
            "[json.exception.type_error.302] type must be string, but is number"
        );
        assert_eq!(
            err(value_bool(&j, "z", false)),
            "[json.exception.type_error.302] type must be boolean, but is null"
        );
        assert_eq!(
            err(value_str(&parse("[1]"), "role", b"")),
            "[json.exception.type_error.306] cannot use value() with array"
        );
        assert_eq!(value_f32(&j, "b", 0.7).unwrap(), 1.0);
        assert_eq!(value_u32(&j, "f", 20).unwrap(), 0);
        assert_eq!(number_u64(&parse("-1")), u64::MAX);
        assert_eq!(
            err(value_f32(&j, "s", 0.7)),
            "[json.exception.type_error.302] type must be number, but is string"
        );
    }

    #[test]
    fn base64_as_data_urls_use_it() {
        assert_eq!(base64_decode(b"aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode(b"aGVsbG8").unwrap(), b"hello");
        assert_eq!(base64_decode(b"aGVs\nbG8h").unwrap(), b"hello!");
        assert_eq!(base64_decode(b"").unwrap(), b"");
        assert!(base64_decode(b"aGVsbG8=x").is_none());
        assert!(base64_decode(b"a").is_none());
        assert!(base64_decode(b"a===").is_none());
        assert!(base64_decode(b"aGV*").is_none());
    }

    #[test]
    fn image_parts_become_markers() {
        let file = ChatFile {
            template: b"{% for message in messages %}<|im_start|>",
            architecture: Some(b"qwen3"),
        };
        let png = "data:image/png;base64,iVBORw0KGgo=";
        let body = parse(&format!(
            r#"{{"messages": [{{"role": "user", "content": [{{"type": "text", "text": "a"}},
               {{"type": "image_url", "image_url": {{"url": "{png}"}}}}, {{"type": "text", "text": "b"}},
               {{"type": "text", "text": "c"}}, {{"type": "image_url", "image_url": "{png}"}}]}}]}}"#
        ));
        let r = render_chat_request_with(&file, &body, Some(b"<M>")).unwrap();
        // joined as llama.cpp joins parts with media: newlines between texts, none next to a marker
        assert!(
            r.text.windows(10).any(|w| w == b"a<M>b\nc<M>"),
            "{}",
            String::from_utf8_lossy(&r.text)
        );
        assert_eq!(r.images, vec![b"\x89PNG\r\n\x1a\n".to_vec(); 2]);
        // without a projector, or with remote or malformed URLs: refused
        let err = |b: &Json, m: Option<&[u8]>| {
            String::from_utf8(render_chat_request_with(&file, b, m).err().unwrap()).unwrap()
        };
        assert!(err(&body, None).contains("--mmproj"));
        let remote = parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]}"#,
        );
        assert!(err(&remote, Some(b"<M>")).contains("not fetched"));
        let plain = parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png,abc"}}]}]}"#,
        );
        assert!(err(&plain, Some(b"<M>")).contains("base64"));
        let missing = parse(r#"{"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}"#);
        assert!(err(&missing, Some(b"<M>")).contains("needs a url"));
    }

    #[test]
    fn input_audio_parts_become_markers() {
        let file = ChatFile {
            template: b"{% for message in messages %}<|im_start|>",
            architecture: Some(b"qwen3"),
        };
        // "RIFF" in base64: bare, as a data: URL (audio/), under "url", and an audio data: URL in image_url
        let body = parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
               {"type": "text", "text": "a"}, {"type": "input_audio", "input_audio": {"data": "data:audio/wav;base64,UklGRg=="}},
               {"type": "input_audio", "input_audio": {"url": "UklGRg=="}},
               {"type": "image_url", "image_url": {"url": "data:audio/wav;base64,UklGRg=="}}]}]}"#,
        );
        let r = render_chat_request_with(&file, &body, Some(b"<M>")).unwrap();
        assert!(
            r.text.windows(10).any(|w| w == b"<M>a<M><M>"),
            "{}",
            String::from_utf8_lossy(&r.text)
        );
        assert_eq!(r.images, vec![b"RIFF".to_vec(); 4]);
        let err = |b: &Json, m: Option<&[u8]>| {
            String::from_utf8(render_chat_request_with(&file, b, m).err().unwrap()).unwrap()
        };
        assert!(err(&body, None).contains("--mmproj"));
        let bad = parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "!!"}}]}]}"#,
        );
        assert!(err(&bad, Some(b"<M>")).contains("invalid base64"));
        let remote = parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"url": "https://example.com/a.wav"}}]}]}"#,
        );
        assert!(err(&remote, Some(b"<M>")).contains("remote URLs are not fetched"));
        let none =
            parse(r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]}"#);
        assert!(err(&none, Some(b"<M>")).contains("needs data"));
        let plain = parse(
            r#"{"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "data:audio/wav,abc"}}]}]}"#,
        );
        assert!(err(&plain, Some(b"<M>")).contains("base64"));
    }

    #[test]
    fn chat_requests_are_checked_in_order() {
        let file = ChatFile {
            template: b"<|im_start|><think>",
            architecture: Some(b"qwen3"),
        };
        let r = |text: &str| render_chat_request(&file, &parse(text)).map(|c| c.text);
        assert_eq!(err(r(r#"{"messages": "no"}"#)), "'messages' must be an array");
        assert_eq!(
            err(r(r#"{"messages": [{"role": 1}]}"#)),
            "[json.exception.type_error.302] type must be string, but is number"
        );
        assert_eq!(
            err(r(r#"{"messages": [{"role": "user", "content": 3}]}"#)),
            "message content must be a string or an array of parts"
        );
        assert_eq!(
            err(r(r#"{"messages": [], "tools": [{"function": {}}]}"#)),
            "each tool needs a function name"
        );
        // A reasoning effort with thinking off conflicts only where the template reads it (Qwen4).
        let conflict = r#"{"messages": [], "enable_thinking": false, "reasoning_effort": "high"}"#;
        assert!(r(conflict).is_ok());
        let qwen4 = ChatFile {
            template: b"<|im_start|>Reasoning effort is set to",
            architecture: Some(b"qwen4exp"),
        };
        assert_eq!(
            err(render_chat_request(&qwen4, &parse(conflict)).map(|c| c.text)),
            "thinking is disabled but a reasoning effort is set"
        );
        let text = r(
            r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image"},
                         {"type": "text", "text": "b"}]}]}"#,
        )
        .unwrap();
        assert!(text.windows(2).any(|w| w == b"ab"));
    }
}
