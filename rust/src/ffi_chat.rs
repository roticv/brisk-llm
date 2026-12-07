//! The C ABI of `chat` (declared in src/rust_ffi_chat.h). Conventions as in
//! `ffi`; a conversation crosses as arrays of borrowed byte strings (it need
//! not be UTF-8), a file as the two metadata strings the chat code reads
//! (the C++ side has them indexed already; reparsing the file's metadata for
//! each request costs milliseconds on a large model).

use crate::chat::{self, ChatFile, Format, Message, Options, ToolCall};
use crate::ffi::{RsBuf, RsStr, finish, guard};

/// A model file's chat_template and architecture (`has_architecture` false
/// when the file has no string general.architecture).
#[repr(C)]
pub struct RsChatFile {
    pub template: RsStr,
    pub architecture: RsStr,
    pub has_architecture: bool,
}

impl RsChatFile {
    /// # Safety
    /// The strings must be readable.
    unsafe fn get<'a>(&self) -> ChatFile<'a> {
        ChatFile {
            template: unsafe { self.template.bytes() },
            architecture: self.has_architecture.then(|| unsafe { self.architecture.bytes() }),
        }
    }
}

#[repr(C)]
pub struct RsToolCall {
    pub name: RsStr,
    pub arguments: RsStr,
    pub id: RsStr,
}

#[repr(C)]
pub struct RsChatMessage {
    pub role: RsStr,
    pub content: RsStr,
    pub tool_call_id: RsStr,
    pub reasoning: RsStr,
    pub tool_calls: *const RsToolCall,
    pub n_tool_calls: usize,
}

#[repr(C)]
pub struct RsChatOptions {
    pub think: bool,
    pub think_requested: bool,
    pub generation_prompt: bool,
    pub empty_thought: bool,
    pub tools: *const RsStr,
    pub n_tools: usize,
    pub default_system: RsStr,
    pub reasoning_effort: RsStr,
}

/// # Safety
/// `ptr` must point to `len` readable items (or `len` be 0).
unsafe fn items<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// # Safety
/// As `brisk_rs_chat_render`'s arguments.
unsafe fn conversation<'a>(
    messages: *const RsChatMessage,
    n_messages: usize,
    options: &'a RsChatOptions,
) -> (Vec<Message<'a>>, Options<'a>) {
    let messages = unsafe { items(messages, n_messages) }
        .iter()
        .map(|m| Message {
            role: unsafe { m.role.bytes() },
            content: unsafe { m.content.bytes() },
            tool_call_id: unsafe { m.tool_call_id.bytes() },
            reasoning: unsafe { m.reasoning.bytes() },
            tool_calls: unsafe { items(m.tool_calls, m.n_tool_calls) }
                .iter()
                .map(|c| ToolCall {
                    name: unsafe { c.name.bytes() },
                    arguments: unsafe { c.arguments.bytes() },
                    id: unsafe { c.id.bytes() },
                })
                .collect(),
        })
        .collect();
    let options = Options {
        think: options.think,
        think_requested: options.think_requested,
        generation_prompt: options.generation_prompt,
        tools: unsafe { items(options.tools, options.n_tools) }
            .iter()
            .map(|t| unsafe { t.bytes() })
            .collect(),
        default_system: unsafe { options.default_system.bytes() }.to_vec(),
        empty_thought: options.empty_thought,
        reasoning_effort: unsafe { options.reasoning_effort.bytes() }.to_vec(),
    };
    (messages, options)
}

/// Runs `f` as `guard` does, its error being bytes (it may quote the conversation).
///
/// # Safety
/// `err` must be null or writable.
pub(crate) unsafe fn run(err: *mut RsBuf, f: impl FnOnce() -> chat::Result<()>) -> bool {
    let mut message = None;
    let result = guard(|| {
        f().map_err(|e| {
            message = Some(e);
            String::new()
        })
    });
    match message {
        Some(bytes) => {
            if !err.is_null() {
                unsafe { err.write(RsBuf::from_vec(bytes)) };
            }
            false
        }
        None => unsafe { finish(err, result) },
    }
}

/// The conversation in `format` (ChatFormat's value).
///
/// # Safety
/// `messages` must point to `n_messages` messages, each with its tool calls,
/// and `options` to options, all readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_chat_render(
    format: u32,
    messages: *const RsChatMessage,
    n_messages: usize,
    options: *const RsChatOptions,
    out: *mut RsBuf,
    err: *mut RsBuf,
) -> bool {
    unsafe {
        run(err, || {
            let format = Format::from_u32(format).ok_or_else(|| b"chat: unknown format".to_vec())?;
            let (messages, options) = conversation(messages, n_messages, &*options);
            let text = chat::render(format, &messages, &options)?;
            out.write(RsBuf::from_vec(text));
            Ok(())
        })
    }
}

/// The conversation in a file's format.
///
/// # Safety
/// As `brisk_rs_chat_render`; `file` must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_chat_render_file(
    file: *const RsChatFile,
    messages: *const RsChatMessage,
    n_messages: usize,
    options: *const RsChatOptions,
    out: *mut RsBuf,
    err: *mut RsBuf,
) -> bool {
    unsafe {
        run(err, || {
            let file = (*file).get();
            let (messages, options) = conversation(messages, n_messages, &*options);
            let text = chat::render_file(&file, &messages, options)?;
            out.write(RsBuf::from_vec(text));
            Ok(())
        })
    }
}

/// # Safety
/// `file` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_chat_format_of(file: *const RsChatFile, out: *mut u32, err: *mut RsBuf) -> bool {
    unsafe {
        run(err, || {
            out.write(chat::format_of(&(*file).get())? as u32);
            Ok(())
        })
    }
}

/// # Safety
/// `file` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_chat_default_system(
    file: *const RsChatFile,
    out: *mut RsBuf,
    err: *mut RsBuf,
) -> bool {
    unsafe {
        run(err, || {
            out.write(RsBuf::from_vec(chat::default_system_of(&(*file).get()).to_vec()));
            Ok(())
        })
    }
}

/// # Safety
/// `file` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_chat_template_has_tools(
    file: *const RsChatFile,
    out: *mut bool,
    err: *mut RsBuf,
) -> bool {
    unsafe {
        run(err, || {
            out.write(chat::template_has_tools(&(*file).get())?);
            Ok(())
        })
    }
}

/// Whether ChatFormat `format` renders tools (false for a value that is no format).
#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_chat_format_has_tools(format: u32) -> bool {
    Format::from_u32(format).is_some_and(Format::has_tools)
}

/// Gemma 4's tool-call arguments as JSON text (empty when they do not parse).
///
/// # Safety
/// `text` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gemma4_arguments_to_json(text: RsStr, out: *mut RsBuf, err: *mut RsBuf) -> bool {
    unsafe {
        run(err, || {
            out.write(RsBuf::from_vec(chat::gemma4_arguments_to_json(text.bytes())?));
            Ok(())
        })
    }
}

/// An OpenAI chat request's JSON rendered into a file's prompt, as `brisk serve` renders it
/// (`brisk template --json`); the errors are the server's (nlohmann's for JSON that does not parse).
///
/// # Safety
/// `file` and `request` must be readable; `out` and `err` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_chat_render_request(
    file: *const RsChatFile,
    request: RsStr,
    out: *mut RsBuf,
    err: *mut RsBuf,
) -> bool {
    unsafe {
        run(err, || {
            let body = chat::json::parse_or_error(request.bytes())?;
            let rendered = crate::server::request::render_chat_request(&(*file).get(), &body)?;
            out.write(RsBuf::from_vec(rendered.text));
            Ok(())
        })
    }
}
