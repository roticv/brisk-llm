//! Chat prompts: a conversation rendered in a model family's turn format
//! (ported from src/chat.cpp, which is now a wrapper over this).
//!
//! Each family's rendering follows the chat_template of its GGUF files,
//! restricted to what brisk's requests carry, and is byte-identical to what
//! llama.cpp's Jinja engine renders for it (tests/compare_chat.py). Text is
//! bytes throughout: a conversation need not be UTF-8, and is passed through
//! as sent. The JSON of tool definitions and calls is reformatted as the
//! templates' tojson does, from nlohmann's parse and number printing (`json`).

pub mod json;

use json::Json;

use crate::gguf::Gguf;

/// A function call an assistant message made (OpenAI's tool_calls).
#[derive(Clone, Debug, Default)]
pub struct ToolCall<'a> {
    pub name: &'a [u8],
    /// JSON text.
    pub arguments: &'a [u8],
    pub id: &'a [u8],
}

#[derive(Clone, Debug, Default)]
pub struct Message<'a> {
    /// "system", "user", "assistant" or "tool" (a call's result).
    pub role: &'a [u8],
    pub content: &'a [u8],
    /// Assistant only.
    pub tool_calls: Vec<ToolCall<'a>>,
    /// Tool only: which call this answers.
    pub tool_call_id: &'a [u8],
    /// Assistant only: the reasoning_content sent back.
    pub reasoning: &'a [u8],
}

impl<'a> Message<'a> {
    pub fn new(role: &'a str, content: &'a str) -> Message<'a> {
        Message {
            role: role.as_bytes(),
            content: content.as_bytes(),
            ..Default::default()
        }
    }
}

/// A turn format, numbered as src/chat.h's ChatFormat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Format {
    ChatML,
    Qwen3,
    Llama3,
    Gemma3,
    Gemma4,
    Mistral,
    DeepSeek,
    Phi,
    BitNet,
    SmolLM3,
    Qwen35,
    Qwen4,
    Inkling,
    Glimmer,
}

impl Format {
    pub const ALL: [Format; 14] = [
        Format::ChatML,
        Format::Qwen3,
        Format::Llama3,
        Format::Gemma3,
        Format::Gemma4,
        Format::Mistral,
        Format::DeepSeek,
        Format::Phi,
        Format::BitNet,
        Format::SmolLM3,
        Format::Qwen35,
        Format::Qwen4,
        Format::Inkling,
        Format::Glimmer,
    ];

    pub fn from_u32(v: u32) -> Option<Format> {
        Format::ALL.get(v as usize).copied()
    }

    /// Whether the format renders tools, tool calls and tool results.
    pub fn has_tools(self) -> bool {
        matches!(
            self,
            Format::ChatML
                | Format::Qwen3
                | Format::Llama3
                | Format::Gemma4
                | Format::Qwen35
                | Format::Qwen4
                | Format::Inkling
                | Format::Glimmer
        )
    }
}

/// As src/chat.h's ChatOptions.
#[derive(Clone, Debug)]
pub struct Options<'a> {
    /// Qwen3: leave the reasoning block to the model (false: an empty one is prefilled).
    pub think: bool,
    /// Gemma 4, Qwen3.5: thinking is off in their templates unless asked for.
    pub think_requested: bool,
    /// End with the assistant's turn header.
    pub generation_prompt: bool,
    /// Tool definitions as JSON text (OpenAI's {"type": "function", "function": ...}).
    pub tools: Vec<&'a [u8]>,
    /// ChatML: the system prompt the template supplies when the conversation has none.
    pub default_system: Vec<u8>,
    /// Gemma 4 12B: the template prefills an empty thought block (thinking off).
    pub empty_thought: bool,
    /// Qwen4: xhigh, high, low or off (empty: high, or off when `think` is false);
    /// OpenAI's names none, minimal and medium are mapped to off, low and high.
    /// Inkling: the template's names (none, minimal, low, medium, high, xhigh, max).
    pub reasoning_effort: Vec<u8>,
    /// Inkling: the effort given as a number (0 to 0.99) rather than a name.
    pub reasoning_effort_number: Option<f64>,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            think: true,
            think_requested: false,
            generation_prompt: true,
            tools: Vec::new(),
            default_system: Vec::new(),
            empty_thought: false,
            reasoning_effort: Vec::new(),
            reasoning_effort_number: None,
        }
    }
}

/// An error message (bytes: it may quote the conversation).
pub type Error = Vec<u8>;
pub type Result<T> = std::result::Result<T, Error>;

fn fail<T>(message: impl AsRef<[u8]>) -> Result<T> {
    Err(message.as_ref().to_vec())
}

/// Appends each part's bytes.
macro_rules! put {
    ($out:expr, $($part:expr),+ $(,)?) => {
        {
            $( $out.extend_from_slice(AsRef::<[u8]>::as_ref(&$part)); )+
        }
    };
}

// ---- byte-string helpers ----

pub(crate) fn find_from(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > hay.len() {
        return None;
    }
    if needle.is_empty() {
        return Some(from);
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| i + from)
}

pub(crate) fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    find_from(hay, needle, 0)
}

fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).rposition(|w| w == needle)
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    find(hay, needle).is_some()
}

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\n' | b'\t' | b'\r')
}

/// C's isspace in the C locale.
fn is_c_space(c: u8) -> bool {
    matches!(c, b' ' | b'\n' | b'\t' | b'\r' | 0x0B | 0x0C)
}

fn trim(s: &[u8]) -> &[u8] {
    let start = s.iter().position(|&c| !is_space(c)).unwrap_or(s.len());
    let end = s.iter().rposition(|&c| !is_space(c)).map_or(start, |i| i + 1);
    &s[start..end.max(start)]
}

fn strip_newlines(mut s: &[u8], front: bool, back: bool) -> &[u8] {
    while front && s.first() == Some(&b'\n') {
        s = &s[1..];
    }
    while back && s.last() == Some(&b'\n') {
        s = &s[..s.len() - 1];
    }
    s
}

/// Qwen's content with a reasoning block removed: the templates keep only the
/// text after </think> of earlier assistant turns.
fn after_think(content: &[u8]) -> &[u8] {
    match rfind(content, b"</think>") {
        None => content,
        Some(end) => strip_newlines(&content[end + 8..], true, false),
    }
}

/// The reasoning of an earlier Qwen3 answer: its reasoning_content, or the text
/// of its <think> block (the template's split on </think>, then on <think>).
fn qwen3_reasoning<'a>(m: &Message<'a>) -> &'a [u8] {
    if !m.reasoning.is_empty() {
        return m.reasoning;
    }
    let Some(end) = rfind(m.content, b"</think>") else {
        return b"";
    };
    think_block(&m.content[..end])
}

/// The text of the last <think> block in what precedes a </think>.
fn think_block(before: &[u8]) -> &[u8] {
    let r = strip_newlines(before, false, true);
    match rfind(r, b"<think>") {
        Some(open) => strip_newlines(&r[open + 7..], true, false),
        None => r,
    }
}

fn check_role(m: &Message, tools: bool) -> Result<()> {
    if m.role == b"tool" && tools {
        return Ok(());
    }
    if m.role != b"system" && m.role != b"user" && m.role != b"assistant" {
        let mut e = b"chat: unknown role '".to_vec();
        put!(e, m.role, "'");
        return Err(e);
    }
    Ok(())
}

fn is_role(messages: &[Message], i: usize, role: &str) -> bool {
    messages.get(i).is_some_and(|m| m.role == role.as_bytes())
}

// ---- JSON as the templates write it ----

/// JSON as Jinja's tojson filter writes it (Python's json.dumps): insertion
/// order, ", " and ": " separators, and with indent, one entry per line.
fn python_json_value(j: &Json, indent: usize, level: usize, out: &mut Vec<u8>) -> Result<()> {
    let nl = |level: usize| {
        let mut s = Vec::new();
        if indent > 0 {
            s.push(b'\n');
            s.extend(std::iter::repeat_n(b' ', indent * level));
        }
        s
    };
    let sep: &[u8] = if indent > 0 { b"," } else { b", " };
    match j {
        Json::Object(entries) if !entries.is_empty() => {
            out.push(b'{');
            for (i, (key, value)) in entries.iter().enumerate() {
                if i > 0 {
                    put!(out, sep);
                }
                put!(out, nl(level + 1));
                json::dump_string(key, out)?;
                put!(out, ": ");
                python_json_value(value, indent, level + 1, out)?;
            }
            put!(out, nl(level), "}");
        }
        Json::Array(items) if !items.is_empty() => {
            out.push(b'[');
            for (i, value) in items.iter().enumerate() {
                if i > 0 {
                    put!(out, sep);
                }
                put!(out, nl(level + 1));
                python_json_value(value, indent, level + 1, out)?;
            }
            put!(out, nl(level), "]");
        }
        other => json::dump_into(other, out)?,
    }
    Ok(())
}

/// JSON text reformatted as tojson; text that is not JSON as given.
fn python_json(text: &[u8], indent: usize) -> Result<Vec<u8>> {
    match json::parse(text) {
        None => Ok(text.to_vec()),
        Some(j) => {
            let mut out = Vec::new();
            python_json_value(&j, indent, 0, &mut out)?;
            Ok(out)
        }
    }
}

fn dump(j: &Json) -> Result<Vec<u8>> {
    json::dump(j).map_err(String::into_bytes)
}

/// Qwen's rendering of a call: {"name": "...", "arguments": {...}}
fn qwen_tool_call(c: &ToolCall) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    put!(
        out,
        "{\"name\": \"",
        c.name,
        "\", \"arguments\": ",
        python_json(c.arguments, 0)?,
        "}"
    );
    Ok(out)
}

// ---- today's date (the C library's, in the local time zone and the process's locale) ----

#[repr(C)]
struct Tm {
    fields: [std::ffi::c_int; 9],
    // tm_gmtoff and tm_zone (macOS, glibc), with room to spare.
    rest: [u64; 8],
}

unsafe extern "C" {
    fn time(t: *mut std::ffi::c_long) -> std::ffi::c_long; // time_t is a long on the 64-bit targets
    fn localtime_r(t: *const std::ffi::c_long, out: *mut Tm) -> *mut Tm;
    fn strftime(s: *mut u8, max: usize, format: *const u8, tm: *const Tm) -> usize;
}

/// strftime of the local time now; `format` NUL-terminated.
fn today(format: &[u8]) -> Vec<u8> {
    let mut tm = Tm {
        fields: [0; 9],
        rest: [0; 8],
    };
    let mut buf = [0u8; 64];
    // SAFETY: plain C library calls on local buffers of sufficient size.
    let len = unsafe {
        let now = time(std::ptr::null_mut());
        if localtime_r(&now, &mut tm).is_null() {
            return Vec::new();
        }
        strftime(buf.as_mut_ptr(), buf.len(), format.as_ptr(), &tm)
    };
    buf[..len].to_vec()
}

// ---- the formats ----

/// ChatML (Qwen2.5, Qwen3): every message is <|im_start|>role\ncontent<|im_end|>\n.
fn render_chatml(messages: &[Message], o: &Options, qwen3: bool) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut first = 0;
    if !o.tools.is_empty() {
        // Qwen's tools block: the system message (if any) then the function signatures and the call format.
        put!(out, "<|im_start|>system\n");
        if is_role(messages, 0, "system") {
            put!(out, messages[0].content, "\n\n");
            first = 1;
        } else if !o.default_system.is_empty() {
            put!(out, o.default_system, "\n\n");
        }
        put!(
            out,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        );
        for t in &o.tools {
            put!(out, "\n", python_json(t, 0)?);
        }
        put!(
            out,
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments within ",
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": ",
            "<args-json-object>}\n</tool_call><|im_end|>\n"
        );
    } else if !o.default_system.is_empty() && !is_role(messages, 0, "system") {
        put!(out, "<|im_start|>system\n", o.default_system, "<|im_end|>\n");
    }
    // Qwen3 keeps the reasoning of the answers after the last real user query (the
    // turns of a tool loop); a user turn that is only a <tool_response> block does not count.
    let last_query = last_query(messages, |c| c);
    for i in first..messages.len() {
        let m = &messages[i];
        check_role(m, true)?;
        if m.role == b"tool" {
            // Consecutive results share one user turn.
            if i == first || messages[i - 1].role != b"tool" {
                put!(out, "<|im_start|>user");
            }
            put!(out, "\n<tool_response>\n", m.content, "\n</tool_response>");
            if !is_role(messages, i + 1, "tool") {
                put!(out, "<|im_end|>\n");
            }
            continue;
        }
        put!(out, "<|im_start|>", m.role, "\n");
        let assistant = qwen3 && m.role == b"assistant";
        let mut content = if assistant { after_think(m.content) } else { m.content };
        if assistant && i > last_query {
            let reasoning = qwen3_reasoning(m);
            if i + 1 == messages.len() || !trim(reasoning).is_empty() {
                put!(
                    out,
                    "<think>\n",
                    strip_newlines(reasoning, true, true),
                    "\n</think>\n\n"
                );
                content = strip_newlines(content, true, false);
            }
        }
        put!(out, content);
        for (c, call) in m.tool_calls.iter().enumerate() {
            if c > 0 || !content.is_empty() {
                put!(out, "\n");
            }
            put!(out, "<tool_call>\n", qwen_tool_call(call)?, "\n</tool_call>");
        }
        put!(out, "<|im_end|>\n");
    }
    if o.generation_prompt {
        put!(out, "<|im_start|>assistant\n");
        if qwen3 && !o.think {
            put!(out, "<think>\n\n</think>\n\n");
        }
    }
    Ok(out)
}

/// The index of the last user message that is not only a <tool_response> block
/// (its content seen through `view`), or the last message's.
fn last_query(messages: &[Message], view: impl Fn(&[u8]) -> &[u8]) -> usize {
    for i in (0..messages.len()).rev() {
        let c = view(messages[i].content);
        if messages[i].role == b"user" && !(c.starts_with(b"<tool_response>") && c.ends_with(b"</tool_response>")) {
            return i;
        }
    }
    messages.len().saturating_sub(1)
}

/// Llama 3: <|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>.
fn render_llama3(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    // The system header is always there, with the template's dates; the tools go in
    // the first user message (the template's tools_in_user_message default).
    let mut out = b"<|start_header_id|>system<|end_header_id|>\n\n".to_vec();
    if !o.tools.is_empty() {
        put!(out, "Environment: ipython\n");
    }
    put!(
        out,
        "Cutting Knowledge Date: December 2023\nToday Date: ",
        today(b"%d %b %Y\0"),
        "\n\n"
    );
    let mut first = 0;
    if is_role(messages, 0, "system") {
        put!(out, trim(messages[0].content));
        first = 1;
    }
    put!(out, "<|eot_id|>");
    if !o.tools.is_empty() {
        if first >= messages.len() {
            return fail("chat: Llama 3 puts the tools in the first user message, and there is none");
        }
        put!(
            out,
            "<|start_header_id|>user<|end_header_id|>\n\n",
            "Given the following functions, please respond with a JSON for a function call with its proper ",
            "arguments that best answers the given prompt.\n\n",
            "Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its ",
            "value}.Do not use variables.\n\n"
        );
        for t in &o.tools {
            put!(out, python_json(t, 4)?, "\n\n");
        }
        put!(out, trim(messages[first].content), "<|eot_id|>");
        first += 1;
    }
    for m in &messages[first..] {
        check_role(m, true)?;
        if !m.tool_calls.is_empty() {
            if m.tool_calls.len() != 1 {
                return fail("chat: Llama 3 makes one tool call at a time");
            }
            let call = &m.tool_calls[0];
            put!(
                out,
                "<|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"",
                call.name,
                "\", \"parameters\": ",
                python_json(call.arguments, 0)?,
                "}<|eot_id|>"
            );
            continue;
        }
        if m.role == b"tool" {
            // The template passes a result through tojson, which quotes a string (a string is iterable in Jinja).
            put!(
                out,
                "<|start_header_id|>ipython<|end_header_id|>\n\n",
                dump(&Json::Str(m.content.to_vec()))?,
                "<|eot_id|>"
            );
            continue;
        }
        put!(
            out,
            "<|start_header_id|>",
            m.role,
            "<|end_header_id|>\n\n",
            trim(m.content),
            "<|eot_id|>"
        );
    }
    if o.generation_prompt {
        put!(out, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    Ok(out)
}

/// Gemma 3: <start_of_turn>user|model\ncontent<end_of_turn>\n; a leading system
/// message is prepended to the first user turn with a blank line.
fn render_gemma3(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pending_system: &[u8] = b"";
    for (i, m) in messages.iter().enumerate() {
        check_role(m, false)?;
        if m.role == b"system" {
            if i != 0 {
                return fail("chat: Gemma 3 takes a system message only first");
            }
            pending_system = trim(m.content);
            continue;
        }
        let role = if m.role == b"assistant" { "model" } else { "user" };
        put!(out, "<start_of_turn>", role, "\n");
        if !pending_system.is_empty() && m.role == b"user" {
            put!(out, pending_system, "\n\n");
            pending_system = b"";
        }
        put!(out, trim(m.content), "<end_of_turn>\n");
    }
    if o.generation_prompt {
        put!(out, "<start_of_turn>model\n");
    }
    Ok(out)
}

// Gemma 4's value syntax (the template's format_argument): JSON with keys in
// sorted order (values here come `sorted`, as the template's dictsort), strings
// between <|"|> marks, and object keys bare unless escaped.
fn gemma4_value(v: &Json, escape_keys: bool, out: &mut Vec<u8>) -> Result<()> {
    match v {
        Json::Str(s) => put!(out, "<|\"|>", s, "<|\"|>"),
        Json::Object(entries) => {
            out.push(b'{');
            for (i, (key, value)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                if escape_keys {
                    put!(out, "<|\"|>", key, "<|\"|>");
                } else {
                    put!(out, key);
                }
                out.push(b':');
                gemma4_value(value, escape_keys, out)?;
            }
            out.push(b'}');
        }
        Json::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                gemma4_value(item, escape_keys, out)?;
            }
            out.push(b']');
        }
        other => json::dump_into(other, out)?, // null, booleans, numbers
    }
    Ok(())
}

fn upper(s: &[u8]) -> Vec<u8> {
    s.to_ascii_uppercase()
}

fn gemma4_type(schema: &Json) -> Vec<u8> {
    schema.get("type").and_then(Json::as_str).map(upper).unwrap_or_default()
}

/// A nonempty string member.
fn nonempty_str<'j>(v: &'j Json, key: &str) -> Option<&'j [u8]> {
    v.get(key).and_then(Json::as_str).filter(|s| !s.is_empty())
}

/// The text of a value the template prints as a string: a string's own, others as JSON.
fn text_of(v: &Json) -> Result<Vec<u8>> {
    match v {
        Json::Str(s) => Ok(s.clone()),
        other => dump(other),
    }
}

/// nlohmann's type_error 305: indexing what is not an array.
fn index_error(v: &Json) -> Error {
    format!(
        "[json.exception.type_error.305] cannot use operator[] with a numeric argument with {}",
        v.type_name()
    )
    .into_bytes()
}

fn gemma4_required(list: &Json, out: &mut Vec<u8>) -> Result<()> {
    put!(out, "required:[");
    match list {
        Json::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                put!(out, "<|\"|>", text_of(item)?, "<|\"|>");
            }
        }
        // As chat.cpp's loop over size() and [i] on another type: nothing for
        // null or an empty object, nlohmann's error for anything else.
        Json::Null => {}
        Json::Object(entries) if entries.is_empty() => {}
        other => return Err(index_error(other)),
    }
    put!(out, "]");
    Ok(())
}

const GEMMA4_STANDARD_KEYS: [&[u8]; 5] = [b"description", b"type", b"properties", b"required", b"nullable"];

/// The template's format_parameters: each property as key:{description,enum/items,nullable,properties,required,type}.
fn gemma4_parameters(properties: &Json, filter_keys: bool, out: &mut Vec<u8>) -> Result<()> {
    let Json::Object(entries) = properties else {
        return Ok(());
    };
    let mut first = true;
    for (key, value) in entries {
        if filter_keys && GEMMA4_STANDARD_KEYS.contains(&key.as_slice()) {
            continue;
        }
        if !first {
            out.push(b',');
        }
        first = false;
        put!(out, key, ":{");
        let mut comma = false;
        let mut part = |out: &mut Vec<u8>| {
            if comma {
                out.push(b',');
            }
            comma = true;
        };
        let ty = gemma4_type(value);
        if let Some(description) = value
            .get("description")
            .filter(|d| !matches!(d, Json::Null) && d.as_str() != Some(b""))
        {
            part(out);
            put!(out, "description:<|\"|>", text_of(description)?, "<|\"|>");
        }
        if ty == b"STRING" {
            if let Some(e @ Json::Array(items)) = value.get("enum") {
                if !items.is_empty() {
                    part(out);
                    put!(out, "enum:");
                    gemma4_value(e, true, out)?;
                }
            }
        } else if ty == b"ARRAY" {
            if let Some(Json::Object(items)) = value.get("items") {
                if !items.is_empty() {
                    part(out);
                    put!(out, "items:{");
                    let mut item_first = true;
                    for (ik, iv) in items {
                        if matches!(iv, Json::Null) {
                            continue;
                        }
                        if !item_first {
                            out.push(b',');
                        }
                        item_first = false;
                        match ik.as_slice() {
                            b"properties" => {
                                put!(out, "properties:{");
                                gemma4_parameters(iv, false, out)?;
                                put!(out, "}");
                            }
                            b"required" => gemma4_required(iv, out)?,
                            b"type" => {
                                put!(out, "type:");
                                let up = |t: &Json| match t {
                                    Json::Str(s) => Json::Str(upper(s)),
                                    other => other.clone(),
                                };
                                let types = match iv {
                                    Json::Str(_) => up(iv),
                                    // nlohmann iterates an array's or object's values, or a scalar itself.
                                    Json::Array(ts) => Json::Array(ts.iter().map(up).collect()),
                                    Json::Object(ts) => Json::Array(ts.iter().map(|(_, t)| up(t)).collect()),
                                    scalar => Json::Array(vec![up(scalar)]),
                                };
                                gemma4_value(&types, true, out)?;
                            }
                            _ => {
                                put!(out, ik, ":");
                                gemma4_value(iv, true, out)?;
                            }
                        }
                    }
                    put!(out, "}");
                }
            }
        }
        if let Some(Json::Bool(true)) = value.get("nullable") {
            part(out);
            put!(out, "nullable:true");
        }
        if ty == b"OBJECT" {
            if let Some(props @ Json::Object(_)) = value.get("properties") {
                part(out);
                put!(out, "properties:{");
                gemma4_parameters(props, false, out)?;
                put!(out, "}");
            } else if value.is_object() {
                part(out);
                put!(out, "properties:{");
                gemma4_parameters(value, true, out)?;
                put!(out, "}");
            }
            if let Some(required @ Json::Array(items)) = value.get("required") {
                if !items.is_empty() {
                    part(out);
                    gemma4_required(required, out)?;
                }
            }
        }
        part(out);
        put!(out, "type:<|\"|>", ty, "<|\"|>}");
    }
    Ok(())
}

/// nlohmann's value(key, ""): a string member or "", its errors for other types.
fn value_str<'j>(v: &'j Json, key: &str) -> Result<&'j [u8]> {
    if !v.is_object() {
        return fail(format!(
            "[json.exception.type_error.306] cannot use value() with {}",
            v.type_name()
        ));
    }
    match v.get(key) {
        None => Ok(b""),
        Some(Json::Str(s)) => Ok(s),
        Some(other) => fail(format!(
            "[json.exception.type_error.302] type must be string, but is {}",
            other.type_name()
        )),
    }
}

/// The template's format_function_declaration, for one OpenAI tool definition.
fn gemma4_declaration(tool_json: &[u8]) -> Result<Vec<u8>> {
    let Some(tool) = json::parse(tool_json) else {
        return fail("chat: a tool definition is not JSON");
    };
    let tool = tool.sorted(); // as the template's dictsort
    let f = tool.get("function").unwrap_or(&tool);
    let mut out = Vec::new();
    put!(
        out,
        "declaration:",
        value_str(f, "name")?,
        "{description:<|\"|>",
        value_str(f, "description")?,
        "<|\"|>"
    );
    if let Some(params) = f.get("parameters").filter(|p| p.is_object() && !p.is_empty()) {
        put!(out, ",parameters:{");
        if let Some(props) = params.get("properties").filter(|p| p.is_object() && !p.is_empty()) {
            put!(out, "properties:{");
            gemma4_parameters(props, false, &mut out)?;
            put!(out, "},");
        }
        if let Some(required @ Json::Array(items)) = params.get("required") {
            if !items.is_empty() {
                gemma4_required(required, &mut out)?;
                put!(out, ",");
            }
        }
        let ty = gemma4_type(params);
        if !ty.is_empty() {
            put!(out, "type:<|\"|>", ty, "<|\"|>}");
        }
    }
    if let Some(r) = f.get("response").filter(|r| r.is_object()) {
        put!(out, ",response:{");
        if let Some(description) = nonempty_str(r, "description") {
            put!(out, "description:<|\"|>", description, "<|\"|>,");
        }
        if gemma4_type(r) == b"OBJECT" {
            put!(out, "type:<|\"|>OBJECT<|\"|>}");
        }
    }
    put!(out, "}");
    Ok(trim(&out).to_vec())
}

/// The template's strip_thinking: the <|channel>...<channel|> parts of an answer removed.
fn gemma4_strip_thinking(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos <= text.len() {
        let end = find_from(text, b"<channel|>", pos);
        let part = &text[pos..end.unwrap_or(text.len())];
        put!(out, find(part, b"<|channel>").map_or(part, |open| &part[..open]));
        match end {
            None => break,
            Some(end) => pos = end + 10,
        }
    }
    trim(&out).to_vec()
}

/// Gemma 4: <|turn>role\ncontent<turn|>\n per message; the system turn also opens
/// thinking (<|think|>) and carries the tool declarations; an assistant's calls and
/// the results that follow render inline in its turn, with no model header before
/// the continuation. Follows the file's template, which llama.cpp's engine checks.
fn render_gemma4(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let think = o.think && o.think_requested;
    let mut first = 0;
    let mut prev_type = ""; // the template's ns.prev_message_type
    let leading_system = is_role(messages, 0, "system");
    if think || !o.tools.is_empty() || leading_system {
        put!(out, "<|turn>system\n");
        if think {
            put!(out, "<|think|>\n");
            prev_type = "think";
        }
        if leading_system {
            put!(out, trim(messages[0].content));
            first = 1;
        }
        for t in &o.tools {
            put!(out, "<|tool>", gemma4_declaration(t)?, "<tool|>");
        }
        if !o.tools.is_empty() {
            prev_type = "tool";
        }
        put!(out, "<turn|>\n");
    }
    let last_user = (first..messages.len()).rev().find(|&i| messages[i].role == b"user");
    let mut prev_role: &[u8] = b""; // the previous non-tool message's role
    for i in first..messages.len() {
        let m = &messages[i];
        check_role(m, true)?;
        if m.role == b"tool" {
            continue; // rendered with the call it answers
        }
        if m.role == b"system" {
            return fail("chat: Gemma 4 takes a system message only first");
        }
        prev_type = "";
        let model = m.role == b"assistant";
        if !(model && prev_role == b"assistant") {
            put!(out, "<|turn>", if model { b"model".as_slice() } else { m.role }, "\n");
        }
        if !m.reasoning.is_empty() && last_user.is_some_and(|last| i > last) {
            put!(out, "<|channel>thought\n", m.reasoning, "\n<channel|>");
        }
        for c in &m.tool_calls {
            put!(out, "<|tool_call>call:", c.name, "{");
            match json::parse(c.arguments) {
                Some(Json::Object(args)) => {
                    let mut entries = args;
                    entries.sort_by(|a, b| a.0.cmp(&b.0));
                    for (k, (key, value)) in entries.iter().enumerate() {
                        if k > 0 {
                            out.push(b',');
                        }
                        put!(out, key, ":");
                        gemma4_value(&value.sorted(), false, &mut out)?;
                    }
                }
                Some(Json::Null) => {}
                _ if c.arguments.is_empty() => {}
                _ => return fail("chat: Gemma 4 tool-call arguments must be a JSON object"),
            }
            put!(out, "}<tool_call|>");
            prev_type = "tool_call";
        }
        let mut responded = false;
        if !m.tool_calls.is_empty() {
            for result in messages[i + 1..].iter().take_while(|r| r.role == b"tool") {
                let mut name: &[u8] = b"unknown";
                for c in &m.tool_calls {
                    if !c.id.is_empty() && c.id == result.tool_call_id {
                        name = c.name;
                    }
                }
                put!(
                    out,
                    "<|tool_response>response:",
                    name,
                    "{value:<|\"|>",
                    result.content,
                    "<|\"|>}<tool_response|>"
                );
                responded = true;
                prev_type = "tool_response";
            }
        }
        let content = if model {
            gemma4_strip_thinking(m.content)
        } else {
            trim(m.content).to_vec()
        };
        put!(out, content);
        let next_role = messages[i + 1..]
            .iter()
            .map(|n| n.role)
            .find(|r| *r != b"tool")
            .unwrap_or(b"");
        let continues = model && next_role == b"assistant" && (m.tool_calls.is_empty() || responded);
        if prev_type == "tool_call" && !responded {
            put!(out, "<|tool_response>");
        } else if continues {
        } else if !(responded && content.is_empty() && next_role.is_empty()) {
            put!(out, "<turn|>\n");
        }
        prev_role = m.role;
    }
    if o.generation_prompt {
        if prev_type != "tool_response" && prev_type != "tool_call" {
            put!(out, "<|turn>model\n");
            // The 12B template prefills an empty thought block when thinking is off (the E2B/E4B ones do not).
            if o.empty_thought && !think {
                put!(out, "<|channel>thought\n<channel|>");
            }
        } else if prev_type == "tool_response" && think {
            put!(out, "<|channel>thought\n");
        }
    }
    Ok(out)
}

/// A tool call's argument value as the XML calling formats (Qwen3.5, Qwen4) write it.
fn xml_parameter(value: &Json, python_bools: bool, out: &mut Vec<u8>) -> Result<()> {
    match value {
        Json::Str(s) => put!(out, s),
        Json::Bool(b) if python_bools => put!(out, if *b { "True" } else { "False" }),
        other => python_json_value(other, 0, 0, out)?,
    }
    Ok(())
}

/// Qwen3.5: ChatML with every message's content trimmed, thinking off unless
/// asked for (the generation prompt then opens a <think> block the model
/// continues, otherwise prefills an empty one), the reasoning of answers after
/// the last user query kept, and tools in an XML calling format:
/// <tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>.
fn render_qwen35(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut first = 0;
    if !o.tools.is_empty() {
        put!(
            out,
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
        );
        for t in &o.tools {
            put!(out, "\n", python_json(t, 0)?);
        }
        put!(
            out,
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n",
            "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n",
            "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple ",
            "lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n",
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be ",
            "nested within <tool_call></tool_call> XML tags\n",
            "- Required parameters MUST be specified\n",
            "- You may provide optional reasoning for your function call in natural language BEFORE the function ",
            "call, but NOT after\n",
            "- If there is no function call available, answer the question like normal with your current knowledge ",
            "and do not tell the user about function calls\n</IMPORTANT>"
        );
        if is_role(messages, 0, "system") {
            let content = trim(messages[0].content);
            if !content.is_empty() {
                put!(out, "\n\n", content);
            }
            first = 1;
        }
        put!(out, "<|im_end|>\n");
    } else if is_role(messages, 0, "system") {
        put!(out, "<|im_start|>system\n", trim(messages[0].content), "<|im_end|>\n");
        first = 1;
    }
    let last_query = last_query(messages, trim);
    for i in first..messages.len() {
        let m = &messages[i];
        check_role(m, true)?;
        let mut content = trim(m.content);
        if m.role == b"system" {
            return fail("chat: Qwen3.5 takes a system message only first");
        }
        if m.role == b"user" {
            put!(out, "<|im_start|>user\n", content, "<|im_end|>\n");
        } else if m.role == b"assistant" {
            let mut reasoning = m.reasoning;
            if let Some(end) = find(content, b"</think>").filter(|_| m.reasoning.is_empty()) {
                reasoning = think_block(&content[..end]);
                content = strip_newlines(&content[end + 8..], true, false);
            }
            put!(out, "<|im_start|>assistant\n");
            if i > last_query {
                put!(out, "<think>\n", trim(reasoning), "\n</think>\n\n");
            }
            put!(out, content);
            for (c, call) in m.tool_calls.iter().enumerate() {
                let lead = match (c, content.is_empty()) {
                    (0, true) => "",
                    (0, false) => "\n\n",
                    _ => "\n",
                };
                put!(out, lead, "<tool_call>\n<function=", call.name, ">\n");
                if let Some(Json::Object(args)) = json::parse(call.arguments) {
                    for (key, value) in &args {
                        put!(out, "<parameter=", key, ">\n");
                        xml_parameter(value, true, &mut out)?;
                        put!(out, "\n</parameter>\n");
                    }
                }
                put!(out, "</function>\n</tool_call>");
            }
            put!(out, "<|im_end|>\n");
        } else {
            // tool: consecutive results share one user turn
            if i == first || messages[i - 1].role != b"tool" {
                put!(out, "<|im_start|>user");
            }
            put!(out, "\n<tool_response>\n", content, "\n</tool_response>");
            if !is_role(messages, i + 1, "tool") {
                put!(out, "<|im_end|>\n");
            }
        }
    }
    if o.generation_prompt {
        put!(out, "<|im_start|>assistant\n");
        put!(
            out,
            if o.think && o.think_requested {
                "<think>\n"
            } else {
                "<think>\n\n</think>\n\n"
            }
        );
    }
    Ok(out)
}

/// Removes every occurrence of `tag`, searching again from the start after each.
fn erase_all(s: &mut Vec<u8>, tag: &[u8]) {
    while let Some(at) = find(s, tag) {
        s.drain(at..at + tag.len());
    }
}

fn trim_end_c_space(s: &mut Vec<u8>) {
    while s.last().is_some_and(|&c| is_c_space(c)) {
        s.pop();
    }
}

const SMOLLM3_THINK_PERSONA: &str = "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as \
an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final \
precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, \
reassessment, reflection, backtracking, and iteration to develop well-considered thinking process. Please structure \
your response into two main sections: Thought and Solution using the specified format: <think> Thought section \
</think> Solution section. In the Thought section, detail your reasoning process in steps. Each step should include \
detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying \
the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based \
on various attempts, explorations, and reflections from the Thought section, systematically present the final \
solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary \
steps needed to reach the conclusion.\n\n";

/// SmolLM3: ChatML with a system turn the template composes (a metadata block
/// with the knowledge cutoff, today's date and the reasoning mode, then custom
/// instructions or the default persona). The file's template leaves that turn
/// without <|im_end|> when there are no tools, and it is followed as written.
/// "/think" and "/no_think" in the system message set the mode; "/system_override"
/// passes the system message through unchanged.
fn render_smollm3(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let mut out = b"<|im_start|>system\n".to_vec();
    let mut think = o.think;
    let mut custom = Vec::new();
    let mut first = 0;
    let mut override_system = false;
    if is_role(messages, 0, "system") {
        let sys = messages[0].content;
        if contains(sys, b"/no_think") {
            think = false;
        } else if contains(sys, b"/think") {
            think = true;
        }
        custom = sys.to_vec();
        erase_all(&mut custom, b"/no_think");
        erase_all(&mut custom, b"/think");
        trim_end_c_space(&mut custom);
        override_system = contains(sys, b"/system_override");
        first = 1;
    }
    if override_system {
        erase_all(&mut custom, b"/system_override");
        trim_end_c_space(&mut custom);
        put!(out, custom, "<|im_end|>\n");
    } else {
        put!(
            out,
            "## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: ",
            today(b"%d %B %Y\0"),
            "\nReasoning Mode: ",
            if think { "/think" } else { "/no_think" },
            "\n\n## Custom Instructions\n\n"
        );
        if !custom.is_empty() {
            put!(out, custom, "\n\n");
        } else if think {
            put!(out, SMOLLM3_THINK_PERSONA);
        } else {
            put!(
                out,
                "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n"
            );
        }
    }
    let no_think: &str = if think { "" } else { "<think>\n\n</think>\n" };
    for m in &messages[first..] {
        check_role(m, true)?;
        if m.role == b"system" {
            return fail("chat: SmolLM3 takes a system message only first");
        }
        if m.role == b"assistant" {
            put!(
                out,
                "<|im_start|>assistant\n",
                no_think,
                strip_newlines(m.content, true, false),
                "<|im_end|>\n"
            );
        } else {
            // user, and tool results as user turns
            put!(out, "<|im_start|>user\n", m.content, "<|im_end|>\n");
        }
    }
    if o.generation_prompt {
        put!(out, "<|im_start|>assistant\n", no_think);
    }
    Ok(out)
}

/// BitNet b1.58 2B4T: "Role: content<|eot_id|>" per message, "Assistant: " to prompt.
fn render_bitnet(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for m in messages {
        check_role(m, false)?;
        let mut role = m.role.to_vec();
        role[0] = role[0].to_ascii_uppercase();
        put!(out, role, ": ", trim(m.content), "<|eot_id|>");
    }
    if o.generation_prompt {
        put!(out, "Assistant: ");
    }
    Ok(out)
}

/// Mistral's [INST] format (v0.3), as llama.cpp renders it: the system message
/// precedes the first user message with a newline; "[INST] text [/INST]" per
/// user turn, the answer followed by </s>. The BOS token comes from the tokenizer.
fn render_mistral(messages: &[Message]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pending_system: &[u8] = b"";
    for (i, m) in messages.iter().enumerate() {
        check_role(m, false)?;
        if m.role == b"system" {
            if i != 0 {
                return fail("chat: Mistral takes a system message only first");
            }
            pending_system = m.content;
            continue;
        }
        if m.role == b"user" {
            put!(out, "[INST] ");
            if !pending_system.is_empty() {
                put!(out, pending_system, "\n");
                pending_system = b"";
            }
            put!(out, m.content, " [/INST]");
        } else {
            put!(out, m.content, "</s>");
        }
    }
    Ok(out)
}

/// DeepSeek R1 (distills): the system message as plain text, then
/// <｜User｜>text<｜Assistant｜>answer<｜end▁of▁sentence｜> per exchange.
fn render_deepseek(messages: &[Message]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        check_role(m, false)?;
        if m.role == b"system" {
            if i != 0 {
                return fail("chat: DeepSeek takes a system message only first");
            }
            put!(out, m.content);
        } else if m.role == b"user" {
            put!(out, "<｜User｜>", m.content, "<｜Assistant｜>");
        } else {
            put!(out, m.content, "<｜end▁of▁sentence｜>");
        }
    }
    Ok(out)
}

/// Phi-4-mini: <|role|>content<|end|> per message, as its file's template has it
/// (llama.cpp's built-in renderer adds Phi-3's newlines; the file does not).
fn render_phi(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for m in messages {
        check_role(m, false)?;
        put!(out, "<|", m.role, "|>", m.content, "<|end|>");
    }
    if o.generation_prompt {
        put!(out, "<|assistant|>");
    }
    Ok(out)
}

/// Qwen4: a system turn the template always opens with the reasoning effort
/// (and the tools), then each message as its own ChatML turn, contents as sent
/// (user and system untrimmed). An assistant turn is
/// <think>reasoning</think>content then its <tool_call> blocks, reasoning kept
/// in every turn (the template's preserve_thinking default); a tool result is a
/// turn of role tool. The generation prompt opens <think>, closed at once when
/// the effort is off. (The template's reordering of tool results by
/// tool_call_id is not reproduced: results are rendered in the order sent.)
fn render_qwen4(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let effort: &[u8] = match o.reasoning_effort.as_slice() {
        b"" if o.think => b"high",
        b"" => b"off",
        e => qwen4_effort(e),
    };
    if !matches!(effort, b"xhigh" | b"high" | b"low" | b"off") {
        let mut e = b"chat: Qwen4 takes reasoning effort xhigh, high, low or off, not '".to_vec();
        put!(e, effort, "'");
        return Err(e);
    }
    let off = effort == b"off";
    let mut out = b"<|im_start|>system\nReasoning effort is set to ".to_vec();
    put!(out, effort, ".");
    if !o.tools.is_empty() {
        put!(
            out,
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        );
        for t in &o.tools {
            put!(out, python_json(t, 0)?, "\n");
        }
        put!(
            out,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</",
            "parameter>\n</function>\n</tool_call>"
        );
    }
    put!(out, "<|im_end|>\n");
    for m in messages {
        check_role(m, true)?;
        if m.role == b"system" || m.role == b"developer" || m.role == b"user" {
            let role = if m.role == b"developer" {
                b"system".as_slice()
            } else {
                m.role
            };
            put!(out, "<|im_start|>", role, "\n", m.content, "<|im_end|>\n");
        } else if m.role == b"assistant" {
            let reasoning = trim(m.reasoning);
            put!(out, "<|im_start|>assistant\n<think>");
            if !(off && reasoning.is_empty()) {
                put!(out, reasoning);
            }
            put!(out, "</think>", trim(m.content));
            for call in &m.tool_calls {
                put!(out, "<tool_call>\n<function=", call.name, ">\n");
                match json::parse(call.arguments) {
                    Some(Json::Object(args)) => {
                        for (key, value) in &args {
                            put!(out, "<parameter=", key, ">\n");
                            xml_parameter(value, false, &mut out)?;
                            put!(out, "\n</parameter>\n");
                        }
                    }
                    Some(Json::Null) => {}
                    Some(Json::Str(s)) if trim(&s).is_empty() => {}
                    _ if trim(call.arguments).is_empty() => {}
                    _ => return fail("chat: Qwen4 tool call arguments must be a JSON object"),
                }
                put!(out, "</function>\n</tool_call>");
            }
            put!(out, "<|im_end|>\n");
        } else {
            // tool
            put!(out, "<|im_start|>tool\n", m.content, "\n<|im_end|>\n");
        }
    }
    if o.generation_prompt {
        put!(out, "<|im_start|>assistant\n<think>");
        if off {
            put!(out, "</think>");
        }
    }
    Ok(out)
}

/// Qwen4's names for OpenAI's reasoning efforts.
pub fn qwen4_effort(effort: &[u8]) -> &[u8] {
    match effort {
        b"none" => b"off",
        b"minimal" => b"low",
        b"medium" => b"high",
        e => e,
    }
}

/// Inkling's effort as its template prints it: a name from its table (or a
/// number in [0, 0.99]; empty: 0.9, "high"), 0 as "0", others as Python
/// prints a float.
fn inkling_effort(o: &Options) -> Result<Vec<u8>> {
    let number = match (o.reasoning_effort_number, o.reasoning_effort.as_slice()) {
        (Some(v), _) => v,
        (None, b"") => 0.9,
        (None, name) => match trim(name) {
            b"none" => 0.0,
            b"minimal" => 0.1,
            b"low" => 0.2,
            b"medium" => 0.7,
            b"high" => 0.9,
            b"xhigh" | b"max" => 0.99,
            _ => {
                let mut e = b"chat: Unknown reasoning_effort: ".to_vec();
                put!(e, name);
                return Err(e);
            }
        },
    };
    if !(0.0..=0.99).contains(&number) {
        return fail("chat: reasoning_effort must be in [0.0, 0.99]");
    }
    if number == 0.0 {
        return Ok(b"0".to_vec());
    }
    let mut text = format!("{number}");
    if !text.contains('.') && !text.contains('e') {
        text.push_str(".0"); // Python's float repr
    }
    Ok(text.into_bytes())
}

/// Inkling 2: one block per message part, each `<role><|content_*|>...<|end_message|>`;
/// a system turn stating the thinking effort before the first message that is
/// not a system one (or at the end); tools declared first as sorted, compact
/// JSON; an assistant's reasoning as a thinking block, its calls as
/// `<|message_model|>name<|content_invoke_tool_json|>{"name":..,"args":{..}}`,
/// and `<|content_model_end_sampling|>` closing its turn. The template has no
/// generation prompt: the model writes its own headers.
fn render_inkling(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let effort = inkling_effort(o)?;
    let mut out = Vec::new();
    if !o.tools.is_empty() {
        let mut specs = Vec::new();
        for t in &o.tools {
            let Some(tool) = json::parse(t) else {
                return fail("chat: a tool definition is not JSON");
            };
            let f = tool.get("function").unwrap_or(&tool);
            let text_or = |key: &str, empty: Json| match f.get(key) {
                Some(v) if !v.is_empty() && !matches!(v, Json::Null) => v.clone(),
                _ => empty,
            };
            let Some(name) = f.get("name") else {
                return fail("chat: each tool needs a function name");
            };
            let kind = match tool.get("type") {
                Some(v) if !v.is_empty() => v.clone(),
                _ => Json::Str(b"function".to_vec()),
            };
            specs.push(Json::Object(vec![
                (b"description".to_vec(), text_or("description", Json::Str(Vec::new()))),
                (b"name".to_vec(), name.clone()),
                (b"parameters".to_vec(), text_or("parameters", Json::Object(Vec::new()))),
                (b"type".to_vec(), kind),
            ]));
        }
        put!(
            out,
            "<|message_system|>tool_declare<|content_xml|>",
            dump(&Json::Array(specs).sorted())?,
            "<|end_message|>"
        );
    }
    let emit_effort = |out: &mut Vec<u8>| {
        put!(
            out,
            "<|message_system|><|content_text|>Thinking effort level: ",
            effort,
            "<|end_message|>"
        );
    };
    let mut effort_emitted = false;
    for m in messages {
        let role_token: &[u8] = match m.role {
            b"user" => b"<|message_user|>",
            b"assistant" => b"<|message_model|>",
            b"system" => b"<|message_system|>",
            b"tool" => b"<|message_tool|>",
            other => {
                let mut e = b"chat: Unknown message role: ".to_vec();
                put!(e, other);
                return Err(e);
            }
        };
        if !effort_emitted && m.role != b"system" {
            emit_effort(&mut out);
            effort_emitted = true;
        }
        let mut header = role_token.to_vec();
        if m.role == b"tool" && !m.tool_call_id.is_empty() {
            // the name of the call it answers (the last one with that id)
            for prev in messages {
                if prev.role == b"assistant" {
                    for c in &prev.tool_calls {
                        if c.id == m.tool_call_id {
                            header = role_token.to_vec();
                            put!(header, c.name);
                        }
                    }
                }
            }
        }
        let assistant = m.role == b"assistant";
        if assistant && !m.reasoning.is_empty() {
            put!(out, header, "<|content_thinking|>", m.reasoning, "<|end_message|>");
        }
        if !m.content.is_empty() || !(assistant && (!m.tool_calls.is_empty() || !m.reasoning.is_empty())) {
            put!(out, header, "<|content_text|>", m.content, "<|end_message|>");
        }
        if assistant {
            for c in &m.tool_calls {
                let args = match json::parse(c.arguments) {
                    Some(Json::Object(entries)) => entries,
                    _ if trim(c.arguments).is_empty() => Vec::new(),
                    Some(Json::Null) => Vec::new(),
                    _ => return fail("chat: tool call arguments must be an object"),
                };
                let mut sorted = args;
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                put!(
                    out,
                    "<|message_model|>",
                    c.name,
                    "<|content_invoke_tool_json|>{\"name\":"
                );
                json::dump_string(c.name, &mut out).map_err(String::into_bytes)?;
                put!(out, ",\"args\":{");
                for (i, (key, value)) in sorted.iter().enumerate() {
                    if i > 0 {
                        put!(out, ",");
                    }
                    json::dump_string(key, &mut out).map_err(String::into_bytes)?;
                    put!(out, ":", dump(value)?);
                }
                put!(out, "}}<|end_message|>");
            }
            put!(out, "<|content_model_end_sampling|>");
        }
    }
    if !effort_emitted {
        emit_effort(&mut out);
    }
    Ok(out)
}

// ---- Muse Glimmer ----

/// Its template's esc: text the caller supplies cannot form a control token
/// ("<|" broken) or a media placeholder.
fn glimmer_esc(text: &[u8], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < text.len() {
        let rest = &text[i..];
        if rest.starts_with(b"<|") {
            out.extend_from_slice(b"< |");
            i += 2;
        } else if rest.starts_with(b"<image>") {
            out.extend_from_slice(b"< image>");
            i += 7;
        } else if rest.starts_with(b"<video>") {
            out.extend_from_slice(b"< video>");
            i += 7;
        } else {
            out.push(text[i]);
            i += 1;
        }
    }
}

/// esc_header: esc, with line breaks as spaces (a message header's text).
fn glimmer_esc_header(text: &[u8], out: &mut Vec<u8>) {
    let mut e = Vec::new();
    glimmer_esc(text, &mut e);
    out.extend(e.iter().map(|&c| if c == b'\r' || c == b'\n' { b' ' } else { c }));
}

/// esc_attr: esc_header, with the HTML attribute escapes.
fn glimmer_esc_attr(text: &[u8], out: &mut Vec<u8>) {
    let mut e = Vec::new();
    glimmer_esc_header(text, &mut e);
    for &c in &e {
        match c {
            b'&' => out.extend_from_slice(b"&amp;"),
            b'"' => out.extend_from_slice(b"&quot;"),
            b'\'' => out.extend_from_slice(b"&#39;"),
            b'<' => out.extend_from_slice(b"&lt;"),
            b'>' => out.extend_from_slice(b"&gt;"),
            _ => out.push(c),
        }
    }
}

/// The reasoning effort as its template's map gives it (low 8, medium 32, high
/// 256, xhigh 512; default xhigh); OpenAI's none and minimal are low.
fn glimmer_effort(o: &Options) -> Result<&'static str> {
    Ok(match o.reasoning_effort.as_slice() {
        b"" | b"xhigh" | b"max" => "512",
        b"high" => "256",
        b"medium" => "32",
        b"low" | b"minimal" | b"none" | b"off" => "8",
        other => {
            let mut e = b"chat: unsupported reasoning effort '".to_vec();
            put!(e, other, "' (low, medium, high or xhigh)");
            return Err(e);
        }
    })
}

/// One function's schema line, as the template's fn_line writes it (not deferred).
fn glimmer_fn_line(f: &Json, out: &mut Vec<u8>) -> Result<()> {
    let Some(Json::Str(name)) = f.get("name") else {
        return fail("chat: each tool needs a function name");
    };
    let desc = match f.get("description") {
        Some(Json::Str(d)) => d.clone(),
        _ => Vec::new(),
    };
    let params = match f.get("parameters") {
        Some(p) if !matches!(p, Json::Null) && !p.is_empty() => p.clone(),
        _ => Json::Object(Vec::new()),
    };
    let p = match &params {
        Json::Object(entries) if entries.is_empty() => {
            b"{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_vec()
        }
        Json::Object(entries) if !entries.iter().any(|(k, _)| k == b"additionalProperties") => {
            let mut j = Vec::new();
            python_json_value(&params, 0, 0, &mut j)?;
            j.pop(); // its closing brace
            put!(j, ", \"additionalProperties\": false}");
            j
        }
        _ => {
            let mut j = Vec::new();
            python_json_value(&params, 0, 0, &mut j)?;
            j
        }
    };
    let quoted = |s: &[u8]| -> Result<Vec<u8>> {
        let mut q = Vec::new();
        json::dump_string(s, &mut q).map_err(String::into_bytes)?;
        Ok(q)
    };
    put!(out, "\n{\"name\": ");
    glimmer_esc(&quoted(name)?, out);
    put!(out, ", \"description\": ");
    glimmer_esc(&quoted(&desc)?, out);
    put!(out, ", \"parameters\": ");
    glimmer_esc(&p, out);
    put!(out, "}");
    Ok(())
}

/// The system message's tool section (the template's render_tool_defs, trimmed;
/// plain function tools, no namespaces or deferred loading).
fn glimmer_tool_defs(tools: &[Json], out: &mut Vec<u8>) -> Result<()> {
    put!(
        out,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n",
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n",
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n",
        "Here are the functions available in JSONSchema format:\n",
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas"
    );
    for t in tools {
        glimmer_fn_line(t.get("function").unwrap_or(t), out)?;
    }
    put!(
        out,
        "\n\n",
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n",
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n",
        "to=example_tool_name_1.example_function_name_1\n\n",
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n",
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls>\n\n",
        "to=example_tool_name_2.example_function_name_2\n\n",
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n",
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n",
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls>\n\n",
        "Tool Use Constraints:\n",
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
    );
    Ok(())
}

/// The recipients section (render_valid_recipients, trimmed).
fn glimmer_recipients(tools: &[Json], out: &mut Vec<u8>) -> Result<()> {
    let mut recipients: Vec<Vec<u8>> = vec![b"\"self\"".to_vec(), b"\"commentary\"".to_vec()];
    put!(
        out,
        "Use the appropriate recipient for each message:\n\n",
        "- \"self\": private reasoning and tool planning.\n",
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
    );
    if let Some(first) = tools.first() {
        let f = first.get("function").unwrap_or(first);
        let Some(Json::Str(name)) = f.get("name") else {
            return fail("chat: each tool needs a function name");
        };
        let mut r = b"\"".to_vec();
        let mut label = b"[func_name] (e.g., ".to_vec();
        put!(label, name, ")");
        glimmer_esc_header(&label, &mut r);
        r.push(b'"');
        recipients.push(r);
        put!(out, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push(b"\"user\"".to_vec());
    put!(
        out,
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n",
        "\n# Valid recipients: ",
        recipients.join(&b", "[..]),
        "."
    );
    Ok(())
}

/// A call as its template's render_atem writes it: the arguments in their given
/// order; strings as they are, other values as JSON.
fn glimmer_atem(c: &ToolCall, out: &mut Vec<u8>) -> Result<()> {
    let args = match json::parse(c.arguments) {
        Some(Json::Object(entries)) => entries,
        _ if trim(c.arguments).is_empty() => Vec::new(),
        Some(Json::Null) => Vec::new(),
        _ => return fail("chat: tool call arguments must be an object"),
    };
    put!(out, "<atem:function_calls>\n<atem:invoke name=\"");
    glimmer_esc_attr(c.name, out);
    put!(out, "\">\n");
    for (k, v) in &args {
        put!(out, "<atem:parameter name=\"");
        glimmer_esc_attr(k, out);
        put!(out, "\">");
        match v {
            Json::Bool(b) => put!(out, if *b { "true" } else { "false" }),
            Json::Null => put!(out, "null"),
            Json::Str(text) => glimmer_esc(text, out),
            Json::Object(_) | Json::Array(_) => {
                let mut j = Vec::new();
                python_json_value(v, 0, 0, &mut j)?;
                glimmer_esc(&j, out);
            }
            other => glimmer_esc(&dump(other)?, out),
        }
        put!(out, "</atem:parameter>\n");
    }
    put!(out, "</atem:invoke>\n</atem:function_calls>");
    Ok(())
}

/// Muse Glimmer 1.5: a harmony-like turn of messages, each
/// `<|start|>role[ to=recipient]<|message|>...` ended by <|eom|> (more of the
/// turn follows) or <|eot|>: reasoning to "self", a call to the tool's name with
/// <atem:...> markup, the answer to "user". The system message is built by the
/// template (identity, cutoff, date, instructions, tools, reasoning strength,
/// recipients); the prompt ends with "<|start|>assistant".
fn render_glimmer(messages: &[Message], o: &Options) -> Result<Vec<u8>> {
    let effort = glimmer_effort(o)?;
    let mut tools = Vec::new();
    for t in &o.tools {
        let Some(tool) = json::parse(t) else {
            return fail("chat: a tool definition is not JSON");
        };
        tools.push(tool);
    }
    let (instructions, rest) = match messages.first() {
        Some(m) if m.role == b"system" || m.role == b"developer" => {
            let mut text = Vec::new();
            glimmer_esc(m.content, &mut text);
            let mut text = String::from_utf8_lossy(&text).into_owned();
            for (from, to) in [
                ("Reasoning effort", "Reasoning strength"),
                ("Reasoning Effort", "Reasoning Strength"),
                ("reasoning effort", "reasoning strength"),
                ("REASONING EFFORT", "REASONING STRENGTH"),
            ] {
                text = text.replace(from, to);
            }
            (Some(text.into_bytes()), &messages[1..])
        }
        _ => (None, messages),
    };
    let mut parts: Vec<Vec<u8>> = vec![
        b"You are an open source large language model trained by Meta Superintelligence Labs".to_vec(),
        b"Knowledge cutoff: 2026-02-28.".to_vec(),
    ];
    let mut date = b"Current date: ".to_vec();
    put!(date, today(b"%Y-%m-%d\0"), ".");
    parts.push(date);
    if let Some(i) = &instructions {
        if !i.is_empty() {
            parts.push(i.clone());
        }
    }
    if !tools.is_empty() {
        let mut defs = Vec::new();
        glimmer_tool_defs(&tools, &mut defs)?;
        parts.push(trim(&defs).to_vec());
    }
    let lower = instructions.as_deref().unwrap_or(b"").to_ascii_lowercase();
    if !contains(&lower, b"reasoning strength:") {
        let mut r = b"Reasoning strength: ".to_vec();
        put!(r, effort, ".");
        parts.push(r);
    }
    let mut recipients = Vec::new();
    glimmer_recipients(&tools, &mut recipients)?;
    parts.push(trim(&recipients).to_vec());
    let mut out = Vec::new();
    put!(out, "<|start|>system<|message|>", parts.join(&b"\n\n"[..]), "<|eot|>");
    for (i, m) in rest.iter().enumerate() {
        let same_next = rest.get(i + 1).is_some_and(|n| n.role == m.role);
        let end_token: &str = if same_next { "<|eom|>" } else { "<|eot|>" };
        match m.role {
            b"system" | b"developer" => {
                put!(out, "<|start|>", m.role, "<|message|>");
                glimmer_esc(m.content, &mut out);
                put!(out, "<|eot|>");
            }
            b"user" => {
                put!(out, "<|start|>user<|message|>");
                glimmer_esc(m.content, &mut out);
                put!(out, "<|eot|>");
            }
            b"tool" => {
                // the name of the call it answers (the last with that id, in any message)
                let mut name: &[u8] = m.tool_call_id;
                for prev in messages {
                    for c in &prev.tool_calls {
                        if !m.tool_call_id.is_empty() && c.id == m.tool_call_id {
                            name = c.name;
                        }
                    }
                }
                if name.is_empty() {
                    return fail("chat: a tool message has no name and no matching tool_call_id");
                }
                put!(out, "<|start|>tool ");
                glimmer_esc_header(name, &mut out);
                put!(out, "<|message|><tool_output name=\"");
                glimmer_esc_attr(name, &mut out);
                put!(out, "\">\n");
                glimmer_esc(m.content, &mut out);
                put!(out, "\n</tool_output><|eot|>");
            }
            b"assistant" => {
                if !m.reasoning.is_empty() {
                    put!(out, "<|start|>assistant to=self<|message|>");
                    glimmer_esc(m.reasoning, &mut out);
                    put!(out, "<|eom|>");
                }
                let mut body = Vec::new();
                glimmer_esc(m.content, &mut body);
                if !m.tool_calls.is_empty() {
                    if !body.is_empty() {
                        put!(out, "<|start|>assistant to=commentary<|message|>", body, "<|eom|>");
                    }
                    for (k, c) in m.tool_calls.iter().enumerate() {
                        put!(out, "<|start|>assistant to=");
                        glimmer_esc_header(c.name, &mut out);
                        put!(out, "<|message|>");
                        glimmer_atem(c, &mut out)?;
                        put!(
                            out,
                            if k + 1 == m.tool_calls.len() {
                                end_token
                            } else {
                                "<|eom|>"
                            }
                        );
                    }
                } else if !body.is_empty() || m.reasoning.is_empty() {
                    put!(out, "<|start|>assistant to=user<|message|>", body, "<|eot|>");
                }
            }
            other => {
                let mut e = b"chat: Unknown message role: ".to_vec();
                put!(e, other);
                return Err(e);
            }
        }
    }
    if o.generation_prompt {
        put!(out, "<|start|>assistant");
    }
    Ok(out)
}

/// The conversation in the format, without the BOS token (the tokenizer adds that).
pub fn render(format: Format, messages: &[Message], options: &Options) -> Result<Vec<u8>> {
    if !options.tools.is_empty() && !format.has_tools() {
        return fail("chat: tools are not supported for this model's template (Qwen and Llama 3 files take them)");
    }
    if messages
        .iter()
        .any(|m| (m.role == b"tool" || !m.tool_calls.is_empty()) && !format.has_tools())
    {
        return fail("chat: tool messages are not supported for this model's template");
    }
    match format {
        Format::Qwen3 => render_chatml(messages, options, true),
        Format::ChatML => render_chatml(messages, options, false),
        Format::Llama3 => render_llama3(messages, options),
        Format::Gemma3 => render_gemma3(messages, options),
        Format::Gemma4 => render_gemma4(messages, options),
        Format::Mistral => render_mistral(messages),
        Format::DeepSeek => render_deepseek(messages),
        Format::Phi => render_phi(messages, options),
        Format::BitNet => render_bitnet(messages, options),
        Format::SmolLM3 => render_smollm3(messages, options),
        Format::Qwen35 => render_qwen35(messages, options),
        Format::Qwen4 => render_qwen4(messages, options),
        Format::Inkling => render_inkling(messages, options),
        Format::Glimmer => render_glimmer(messages, options),
    }
}

// ---- what a file's template asks for ----

/// What the chat code reads of a model file.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChatFile<'a> {
    /// tokenizer.chat_template (empty when the file has none).
    pub template: &'a [u8],
    /// general.architecture, when it is a string.
    pub architecture: Option<&'a [u8]>,
}

impl<'a> ChatFile<'a> {
    pub fn of(file: &Gguf<'a>) -> ChatFile<'a> {
        ChatFile {
            template: file.get_str("tokenizer.chat_template").unwrap_or(b""),
            architecture: file.get_str("general.architecture"),
        }
    }
}

/// The format of a file: chosen from its chat_template (several families
/// share one: SmolLM2 is a Llama that speaks ChatML), with the architecture
/// as the fallback.
pub fn format_of(file: &ChatFile) -> Result<Format> {
    let tmpl = file.template;
    let has = |s: &str| contains(tmpl, s.as_bytes());
    if has("<|message_user|>") && has("<|content_image|>") {
        return Ok(Format::Inkling); // llama.cpp's is_inkling_template
    }
    if has("<|start|>assistant to=") && has("<atem:function_calls>") {
        return Ok(Format::Glimmer);
    }
    if has("<|im_start|>") {
        if has("Reasoning Mode:") {
            return Ok(Format::SmolLM3);
        }
        if has("Reasoning effort is set to") {
            return Ok(Format::Qwen4);
        }
        if has("<function=") {
            return Ok(Format::Qwen35);
        }
        return Ok(if has("<think>") { Format::Qwen3 } else { Format::ChatML });
    }
    if has("<|start_header_id|>") {
        return Ok(Format::Llama3);
    }
    if has("<start_of_turn>") {
        return Ok(Format::Gemma3);
    }
    if has("<|turn>") {
        return Ok(Format::Gemma4);
    }
    if has("[INST]") {
        return Ok(Format::Mistral);
    }
    if has("<|assistant|>") && has("<|end|>") {
        return Ok(Format::Phi);
    }
    if has("<｜User｜>") {
        return Ok(Format::DeepSeek);
    }
    if has("capitalize") {
        return Ok(Format::BitNet);
    }
    // No template, or an unknown one: the family's usual format (by src/model.cpp's architecture_of).
    let architecture = file.architecture;
    Ok(match architecture.unwrap_or(b"") {
        b"qwen3" => Format::Qwen3,
        b"qwen2" | b"lfm2" => Format::ChatML,
        b"llama" => Format::Llama3,
        b"gemma3" => Format::Gemma3,
        b"gemma4" => Format::Gemma4,
        b"bitnet" | b"bitnet-b1.58" => Format::BitNet,
        b"phi3" => Format::Phi,
        b"smollm3" => Format::SmolLM3,
        b"qwen35" => Format::Qwen35,
        b"qwen4exp" => Format::Qwen4,
        b"inkling2_loop" => Format::Inkling,
        b"muse-glimmer" => Format::Glimmer,
        other => {
            let mut e = b"model: unsupported architecture '".to_vec();
            put!(
                e,
                if architecture.is_some() { other } else { b"(none)" },
                "'; qwen3, qwen2, llama, gemma3, gemma4, bitnet, phi3, lfm2, smollm3, qwen35, qwen4exp, inkling2_loop and muse-glimmer \
                 are supported"
            );
            return Err(e);
        }
    })
}

/// The system prompt a ChatML template inserts when the conversation has none
/// (Qwen2.5, SmolLM2), or empty.
pub fn default_system_of<'a>(file: &ChatFile<'a>) -> &'a [u8] {
    let tmpl = file.template;
    // The literal the template emits when messages[0] is not a system message:
    // '<|im_start|>system\n<prompt><|im_end|>' inside quotes, without a '+' (a content expression).
    // The newline is either literal (SmolLM2) or the escape \n (Qwen2.5).
    for open in [b"<|im_start|>system\n".as_slice(), b"<|im_start|>system\\n".as_slice()] {
        let mut at = find(tmpl, open);
        while let Some(a) = at {
            let start = a + open.len();
            let Some(close) = find_from(tmpl, b"<|im_end|>", start) else {
                break;
            };
            let body = &tmpl[start..close];
            if !body.is_empty() && !body.iter().any(|c| matches!(c, b'\'' | b'"' | b'{')) {
                return body;
            }
            at = find_from(tmpl, open, a + 1);
        }
    }
    b""
}

/// Whether a file's own template takes tools (SmolLM2's ChatML template does not;
/// SmolLM3's takes xml_tools / python_tools variables, not the OpenAI tools list).
pub fn template_has_tools(file: &ChatFile) -> Result<bool> {
    Ok(format_of(file)?.has_tools() && contains(file.template, b"tools"))
}

/// The conversation in a file's format, with its template's default system
/// prompt (ChatML) and empty thought block (Gemma 4 12B).
pub fn render_file(file: &ChatFile, messages: &[Message], mut options: Options) -> Result<Vec<u8>> {
    let format = format_of(file)?;
    if format == Format::ChatML {
        options.default_system = default_system_of(file).to_vec();
    }
    if format == Format::Gemma4 {
        options.empty_thought = contains(file.template, b"'<|channel>thought\\n<channel|>'");
    }
    if !options.tools.is_empty() && !template_has_tools(file)? {
        return fail("chat: this model's template has no tool format (Qwen, Llama 3.x and Gemma 4 files take tools)");
    }
    render(format, messages, &options)
}

// ---- Gemma 4's tool-call arguments ----

/// A recursive-descent parse of Gemma 4's argument syntax into JSON.
struct Gemma4Parser<'a> {
    s: &'a [u8],
    pos: usize,
    ok: bool,
}

const QUOTE: &[u8] = b"<|\"|>";

impl Gemma4Parser<'_> {
    fn skip(&mut self) {
        while self.pos < self.s.len() && is_c_space(self.s[self.pos]) {
            self.pos += 1;
        }
    }

    fn take(&mut self, lit: &[u8]) -> bool {
        self.skip();
        if !self.s[self.pos..].starts_with(lit) {
            return false;
        }
        self.pos += lit.len();
        true
    }

    fn fail(&mut self) -> Json {
        self.ok = false;
        Json::Null
    }

    fn value(&mut self, depth: usize) -> Json {
        if depth > json::MAX_DEPTH {
            return self.fail();
        }
        self.skip();
        if self.take(QUOTE) {
            let Some(end) = find_from(self.s, QUOTE, self.pos) else {
                return self.fail();
            };
            let text = self.s[self.pos..end].to_vec();
            self.pos = end + QUOTE.len();
            return Json::Str(text);
        }
        if self.take(b"null") {
            return Json::Null;
        }
        if self.take(b"true") {
            return Json::Bool(true);
        }
        if self.take(b"false") {
            return Json::Bool(false);
        }
        if self.take(b"{") {
            let mut entries = Vec::new();
            if self.take(b"}") {
                return Json::Object(entries);
            }
            loop {
                self.skip();
                let key;
                if self.take(QUOTE) {
                    // an escaped key
                    let Some(end) = find_from(self.s, QUOTE, self.pos) else {
                        return self.fail();
                    };
                    key = self.s[self.pos..end].to_vec();
                    self.pos = end + QUOTE.len();
                    if !self.take(b":") {
                        return self.fail();
                    }
                } else {
                    let start = self.pos;
                    while self.pos < self.s.len() && !matches!(self.s[self.pos], b':' | b'}' | b',') {
                        self.pos += 1;
                    }
                    key = trim(&self.s[start..self.pos]).to_vec();
                    if key.is_empty() || !self.take(b":") {
                        return self.fail();
                    }
                }
                let value = self.value(depth + 1);
                json::object_set(&mut entries, key, value);
                if !self.ok {
                    return Json::Object(entries);
                }
                if !self.take(b",") {
                    break;
                }
            }
            if !self.take(b"}") {
                return self.fail();
            }
            return Json::Object(entries);
        }
        if self.take(b"[") {
            let mut items = Vec::new();
            if self.take(b"]") {
                return Json::Array(items);
            }
            loop {
                items.push(self.value(depth + 1));
                if !self.ok {
                    return Json::Array(items);
                }
                if !self.take(b",") {
                    break;
                }
            }
            if !self.take(b"]") {
                return self.fail();
            }
            return Json::Array(items);
        }
        // a number
        let start = self.pos;
        while self.pos < self.s.len()
            && matches!(self.s[self.pos], b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' | b'-' | b'+' | b'.')
        {
            self.pos += 1;
        }
        match json::parse(&self.s[start..self.pos]) {
            Some(n @ (Json::Int(_) | Json::UInt(_) | Json::Float(_))) => n,
            _ => self.fail(),
        }
    }
}

/// Gemma 4's tool-call argument syntax ({key:<|"|>text<|"|>,n:3}) as JSON
/// text, or empty when it does not parse.
pub fn gemma4_arguments_to_json(text: &[u8]) -> Result<Vec<u8>> {
    let mut p = Gemma4Parser {
        s: text,
        pos: 0,
        ok: true,
    };
    let v = p.value(0);
    p.skip();
    if !p.ok || !v.is_object() || p.pos != text.len() {
        return Ok(Vec::new());
    }
    dump(&v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_str(format: Format, messages: &[Message], options: &Options) -> String {
        String::from_utf8(render(format, messages, options).unwrap()).unwrap()
    }

    fn error_of(r: Result<Vec<u8>>) -> String {
        String::from_utf8(r.unwrap_err()).unwrap()
    }

    #[test]
    fn chatml_with_a_default_system_prompt() {
        let options = Options {
            default_system: b"You are Qwen.".to_vec(),
            ..Default::default()
        };
        assert_eq!(
            render_str(Format::ChatML, &[Message::new("user", "Hi")], &options),
            "<|im_start|>system\nYou are Qwen.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn qwen3_keeps_the_reasoning_after_the_last_query() {
        let mut answer = Message::new("assistant", "<think>\nhmm\n</think>\n\nHello.");
        answer.tool_calls.push(ToolCall {
            name: b"f",
            arguments: br#"{"x": 1e-5, "y": [1, {"z": "\u00e9\n"}]}"#,
            id: b"",
        });
        let messages = [Message::new("user", "Hi"), answer];
        let options = Options {
            think: false,
            generation_prompt: false,
            ..Default::default()
        };
        assert_eq!(
            render_str(Format::Qwen3, &messages, &options),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nhmm\n</think>\n\nHello.\n<tool_call>\n\
             {\"name\": \"f\", \"arguments\": {\"x\": 1e-05, \"y\": [1, {\"z\": \"é\\n\"}]}}\n</tool_call><|im_end|>\n"
        );
    }

    #[test]
    fn python_json_indents_as_tojson() {
        assert_eq!(
            python_json(br#"{"a": [], "b": {}, "c": [1, 2.50], "d": {"e": null}}"#, 4).unwrap(),
            b"{\n    \"a\": [],\n    \"b\": {},\n    \"c\": [\n        1,\n        2.5\n    ],\n    \"d\": {\n        \
              \"e\": null\n    }\n}"
        );
        assert_eq!(python_json(b"not json", 0).unwrap(), b"not json");
    }

    #[test]
    fn llama3_tool_results_are_quoted() {
        let mut result = Message::new("tool", "");
        result.content = b"bad \xFF";
        let e = error_of(render(
            Format::Llama3,
            &[Message::new("user", "Hi"), result],
            &Options::default(),
        ));
        assert_eq!(e, "[json.exception.type_error.316] invalid UTF-8 byte at index 4: 0xFF");
    }

    #[test]
    fn gemma4_declaration_sorts_and_marks_strings() {
        let tool = br#"{"type": "function", "function": {"name": "f", "description": "D",
            "parameters": {"type": "object", "required": ["b"], "properties": {
                "b": {"type": "string", "enum": ["x", "y"], "description": "B"},
                "a": {"type": "array", "items": {"type": ["string", "null"], "required": "q"}}}}}}"#;
        assert_eq!(
            error_of(gemma4_declaration(tool)),
            "[json.exception.type_error.305] cannot use operator[] with a numeric argument with string"
        );
        let tool = br#"{"type": "function", "function": {"name": "f", "description": "D",
            "parameters": {"type": "object", "required": ["b"], "properties": {
                "b": {"type": "string", "enum": ["x", "y"], "description": "B"},
                "a": {"type": "array", "nullable": true, "items": {"type": ["string", 3]}}}}}}"#;
        assert_eq!(
            String::from_utf8(gemma4_declaration(tool).unwrap()).unwrap(),
            "declaration:f{description:<|\"|>D<|\"|>,parameters:{properties:{a:{items:{type:[<|\"|>STRING<|\"|>,3]},\
             nullable:true,type:<|\"|>ARRAY<|\"|>},b:{description:<|\"|>B<|\"|>,enum:[<|\"|>x<|\"|>,<|\"|>y<|\"|>],\
             type:<|\"|>STRING<|\"|>}},required:[<|\"|>b<|\"|>],type:<|\"|>OBJECT<|\"|>}}"
        );
        assert_eq!(
            error_of(gemma4_declaration(br#"{"function": {"name": 5}}"#)),
            "[json.exception.type_error.302] type must be string, but is number"
        );
    }

    #[test]
    fn gemma4_arguments_parse_to_json() {
        let json = |s: &str| String::from_utf8(gemma4_arguments_to_json(s.as_bytes()).unwrap()).unwrap();
        assert_eq!(
            json(r#"{city:<|"|>Paris, "FR"<|"|>,days:3, x : -1.5e3 ,<|"|>k:y<|"|>:[true,null,{}],days:4}"#),
            r#"{"city":"Paris, \"FR\"","days":4,"x":-1500.0,"k:y":[true,null,{}]}"#
        );
        assert_eq!(json("{a:01}"), "");
        assert_eq!(json("[1]"), "");
        assert_eq!(json("{a:1} x"), "");
        assert_eq!(json("{:1}"), "");
        assert!(gemma4_arguments_to_json(b"{a:<|\"|>\xFF<|\"|>}").is_err());
    }

    #[test]
    fn qwen4_checks_the_effort() {
        let options = Options {
            reasoning_effort: b"max".to_vec(),
            ..Default::default()
        };
        assert_eq!(
            error_of(render(Format::Qwen4, &[Message::new("user", "Hi")], &options)),
            "chat: Qwen4 takes reasoning effort xhigh, high, low or off, not 'max'"
        );
    }

    #[test]
    fn smollm3_erases_tags_from_the_start_each_time() {
        let messages = [
            Message::new("system", "Be /th/thinkink brief /system_override \x0b"),
            Message::new("user", "Hi"),
        ];
        assert_eq!(
            render_str(Format::SmolLM3, &messages, &Options::default()),
            "<|im_start|>system\nBe  brief<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn tools_need_a_format_that_takes_them() {
        let options = Options {
            tools: vec![b"{}"],
            ..Default::default()
        };
        assert_eq!(
            error_of(render(Format::Gemma3, &[Message::new("user", "Hi")], &options)),
            "chat: tools are not supported for this model's template (Qwen and Llama 3 files take them)"
        );
        assert_eq!(
            error_of(render(Format::Phi, &[Message::new("tool", "x")], &Options::default())),
            "chat: tool messages are not supported for this model's template"
        );
        assert_eq!(
            error_of(render(
                Format::ChatML,
                &[Message::new("robot", "x")],
                &Options::default()
            )),
            "chat: unknown role 'robot'"
        );
    }

    #[test]
    fn formats_from_the_template_then_the_architecture() {
        let file = |template: &'static str, architecture: Option<&'static str>| ChatFile {
            template: template.as_bytes(),
            architecture: architecture.map(str::as_bytes),
        };
        let qwen25 = file(
            "{{ '<|im_start|>system\\nYou are Qwen.<|im_end|>' }}{{ '<|im_start|>system\\n' + x + '<|im_end|>' }} tools",
            None,
        );
        assert_eq!(format_of(&qwen25).unwrap(), Format::ChatML);
        assert_eq!(default_system_of(&qwen25), b"You are Qwen.");
        assert!(template_has_tools(&qwen25).unwrap());
        assert_eq!(format_of(&file("<|im_start|><think>", None)).unwrap(), Format::Qwen3);
        assert_eq!(format_of(&file("", Some("lfm2"))).unwrap(), Format::ChatML);
        assert_eq!(
            String::from_utf8(format_of(&file("", None)).unwrap_err()).unwrap(),
            "model: unsupported architecture '(none)'; qwen3, qwen2, llama, gemma3, gemma4, bitnet, phi3, lfm2, smollm3, \
             qwen35, qwen4exp, inkling2_loop and muse-glimmer are supported"
        );
        let smollm2 = file("<|im_start|>system\nYou are SmolLM.<|im_end|>", Some("llama"));
        assert!(!template_has_tools(&smollm2).unwrap());
        let options = Options {
            tools: vec![b"{}"],
            ..Default::default()
        };
        assert_eq!(
            String::from_utf8(render_file(&smollm2, &[Message::new("user", "Hi")], options).unwrap_err()).unwrap(),
            "chat: this model's template has no tool format (Qwen, Llama 3.x and Gemma 4 files take tools)"
        );
    }

    /// Inkling: the effort turn before the first non-system message (0.9 by
    /// default, a name from the template's table, or a number), each message a
    /// block, reasoning kept, no generation prompt.
    #[test]
    fn glimmer_messages_recipients_and_calls() {
        let calls = [ToolCall {
            name: b"read_file",
            arguments: br#"{"file_path": "a.py", "n": 3, "o": {"x": true}}"#,
            id: b"c0",
        }];
        let messages = [
            Message::new("system", "Be <|brief|>."),
            Message::new("user", "Fix it"),
            Message {
                role: b"assistant",
                reasoning: b"Look first.",
                tool_calls: calls.to_vec(),
                ..Default::default()
            },
            Message {
                role: b"tool",
                content: b"1\tx = 1",
                tool_call_id: b"c0",
                ..Default::default()
            },
        ];
        let tool = br#"{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}}}"#;
        let o = Options {
            tools: vec![tool],
            reasoning_effort: b"high".to_vec(),
            ..Options::default()
        };
        let text = render_str(Format::Glimmer, &messages, &o);
        assert!(text.starts_with("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: "), "{text}");
        assert!(text.contains(".\n\nBe < |brief|>.\n\nIn this environment"), "{text}");
        assert!(text.contains(r#"{"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "additionalProperties": false}}"#), "{text}");
        assert!(
            text.contains("Reasoning strength: 256.\n\nUse the appropriate recipient"),
            "{text}"
        );
        assert!(
            text.contains(
                r#"# Valid recipients: "self", "commentary", "[func_name] (e.g., read_file)", "user".<|eot|>"#
            ),
            "{text}"
        );
        assert!(text.ends_with(concat!(
            "<|start|>user<|message|>Fix it<|eot|>",
            "<|start|>assistant to=self<|message|>Look first.<|eom|>",
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n",
            "<atem:parameter name=\"file_path\">a.py</atem:parameter>\n<atem:parameter name=\"n\">3</atem:parameter>\n",
            "<atem:parameter name=\"o\">{\"x\": true}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
            "<|start|>tool read_file<|message|><tool_output name=\"read_file\">\n1\tx = 1\n</tool_output><|eot|>",
            "<|start|>assistant"
        )), "{text}");
        assert!(
            render(
                Format::Glimmer,
                &[Message::new("user", "x")],
                &Options {
                    reasoning_effort: b"huge".to_vec(),
                    ..Options::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn inkling_blocks_and_effort() {
        let messages = [
            Message::new("system", "Be brief."),
            Message::new("user", "Hi"),
            Message {
                reasoning: b"Greet.",
                ..Message::new("assistant", "Hello.")
            },
            Message::new("user", "Bye"),
        ];
        assert_eq!(
            render_str(Format::Inkling, &messages, &Options::default()),
            "<|message_system|><|content_text|>Be brief.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>Hi<|end_message|>\
             <|message_model|><|content_thinking|>Greet.<|end_message|>\
             <|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|>\
             <|message_user|><|content_text|>Bye<|end_message|>"
        );
        let effort = |name: &str, number: Option<f64>| {
            let o = Options {
                reasoning_effort: name.as_bytes().to_vec(),
                reasoning_effort_number: number,
                ..Options::default()
            };
            render(Format::Inkling, &[Message::new("user", "x")], &o)
        };
        let level = |r: Result<Vec<u8>>| {
            let text = String::from_utf8(r.unwrap()).unwrap();
            let start = text.find("level: ").unwrap() + 7;
            text[start..text.find("<|end_message|>").unwrap()].to_string()
        };
        assert_eq!(level(effort("none", None)), "0");
        assert_eq!(level(effort("minimal", None)), "0.1");
        assert_eq!(level(effort(" medium ", None)), "0.7");
        assert_eq!(level(effort("max", None)), "0.99");
        assert_eq!(level(effort("", Some(0.5))), "0.5");
        assert_eq!(level(effort("", Some(0.0))), "0");
        assert_eq!(
            error_of(effort("extreme", None)),
            "chat: Unknown reasoning_effort: extreme"
        );
        assert_eq!(
            error_of(effort("", Some(1.0))),
            "chat: reasoning_effort must be in [0.0, 0.99]"
        );
        // only system messages: the effort comes last
        assert!(
            render_str(Format::Inkling, &[Message::new("system", "S")], &Options::default())
                .ends_with("Thinking effort level: 0.9<|end_message|>")
        );
        assert_eq!(
            error_of(render(
                Format::Inkling,
                &[Message::new("developer", "x")],
                &Options::default()
            )),
            "chat: Unknown message role: developer"
        );
    }
}
