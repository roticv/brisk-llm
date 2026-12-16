//! The `brisk` command line: info, tokenize, generate, perplexity, serve,
//! template and pull. `main` (src/main.rs) hands over its arguments and the
//! Metal backend, where the build has one. Output goes through the C
//! library's stdio (`cio`) so it is byte-for-byte what the C++ CLI printed,
//! printf formatting included; error messages are its exceptions' texts.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::sync::Arc;
use std::time::Instant;

use brisk_engine::argmax;
use brisk_engine::engine::Engine;
use brisk_engine::sampler::{Sampler, SamplerConfig};
use brisk_engine::session::Session;
use brisk_engine::speculative::{Drafter, HeadDrafter, LookupDrafter, ModelDrafter, Speculator};
use brisk_kernels::dispatch;
use libc::{c_char, c_double, c_int, c_uint};

use crate::chat::{self, ChatFile, Message};
use crate::cio::{self, flush_out, stderr, write_out};
use crate::gguf::{Array, Type, Value, tensor_type_name, type_name};
use crate::memory::{KvChoice, auto_kv, check_memory, estimate_memory, estimate_memory_kv, gb, resolve_kv};
use crate::metal::MetalBackend;
use crate::model;
use crate::model_config::{Architecture, KvType};
use crate::model_files::{MappedFile, ModelFiles, clear_errno};
use crate::tokenizer::{Token, Tokenizer};
use crate::{audio, catalog, image, multimodal, projector, server};

/// An error: the message `main` prints after "error: " (bytes: a chat
/// template's errors may quote the conversation).
pub(crate) type Fail = Vec<u8>;
pub(crate) type Result<T> = std::result::Result<T, Fail>;

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(message.into().into_bytes())
}

trait OrFail<T> {
    fn or_fail(self) -> Result<T>;
}

impl<T> OrFail<T> for std::result::Result<T, String> {
    fn or_fail(self) -> Result<T> {
        self.map_err(String::into_bytes)
    }
}

impl<T> OrFail<T> for std::result::Result<T, brisk_engine::Error> {
    fn or_fail(self) -> Result<T> {
        self.map_err(|e| e.0.into_bytes())
    }
}

const STRING_PREVIEW: usize = 80;
const ARRAY_PREVIEW: usize = 4;

const USAGE: &str =
    "usage: brisk info [--tensors | --memory [<context>]] <model.gguf>   (--memory: what a session needs)
       brisk tokenize <model.gguf> [--no-special] (--batch <strings.bin> | <text>)
       brisk generate <model.gguf> (-p <prompt> | -f <prompt-file>) [options]
       brisk perplexity <model.gguf> -f <text-file> [-t <threads>] [--gpu]
       brisk encode <mmproj.gguf> <image> [-t <threads>] [--gpu] [--rgb <file>] [--pixels <file>] [--embeddings <file>]
                  an image through a vision projector (diagnostics: the decoded, preprocessed and encoded image);
                  an audio clip: [--pcm <file>] [--features <file>] [--embeddings <file>]
       brisk serve <model.gguf> [--host <addr>] [--port <n>] [-t <threads>] [--gpu] [--ctx <tokens>] [--kv <auto|f16|q8>]
                  [--name <id>] [-v] [--no-prefetch] [--mlock] [--queue <n>] [--mmproj <mmproj.gguf>]
                  OpenAI-compatible API (/v1/chat/completions, /v1/models); the weights are paged in at start
       brisk template <model.gguf> (<role> <content>)...   the rendered chat prompt
       brisk agent <model.gguf> [options] (<task> | -f <task-file>)   a coding agent in a project directory
                  (brisk agent alone lists its options)
       brisk pull [<name>...] [--dir <dir>]   download a verified model file (no name: list them)

generate options:
  -n <count>            most tokens to generate (default 128)
  -t <threads>          CPU threads to use (default: all cores)
  --gpu                 run on the Metal GPU (Apple silicon; Q4_0 models)
  --kv <auto|f16|q8>    the GPU's K/V cache: f16, or llama.cpp's q8_0 (half the memory; Qwen4 and
                        Inkling 2); auto (default) takes q8 only when f16 would not fit in memory
  --warmup              evaluate the prompt once untimed first (benchmarking)
  --chat                treat the prompt as a user message
  --no-think            with --chat, answer without a reasoning block
  --think               with --chat, ask for one where the template's default is off (Gemma 4)
  --temp <t>            sampling temperature; 0 always picks the likeliest token (default 0)
  --top-k <k>           sample from the k likeliest tokens; 0 = all (default 20)
  --top-p <p>           sample from the smallest set reaching probability p (default 0.95)
  --seed <n>            random seed (default 0)
  --ids                 print token ids (prompt line, then generated line) instead of text
  --no-stop             keep generating past the end-of-turn token
  --dump-logits <file>  write the float32 logits that follow the prompt
  --draft <model|lookup> speculative decoding: guess with a smaller model, the model's
                        own prediction head (Qwen4: mtp-*.gguf), or by looking up
                        repeats in the text (greedy sampling only)
  --draft-tokens <k>    guesses per round (default 5; 1 for a prediction head)
  --mmproj <file>       a vision projector for the model (llama.cpp's mmproj GGUF: Qwen3.5, Qwen4,
                        Gemma 4, Inkling 2); Gemma 4's also take audio
  --image <file>        a PNG or JPEG image (repeatable); it goes where the prompt says <__media__>,
                        or before the prompt
  --audio <file>        a WAV audio clip (repeatable, Gemma 4); placed as images are, the images and
                        clips taking the markers in command-line order
";

fn usage() -> Result<i32> {
    cio::write_err(USAGE.as_bytes());
    Ok(2)
}

/// `std::thread::hardware_concurrency()` as the C++ standard library computes it.
pub(crate) fn hardware_concurrency() -> usize {
    // SAFETY: a plain query.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as usize } else { 0 }
}

fn c_text(text: &str) -> CString {
    cio::c_string(text)
}

/// `std::stoul` / `std::stoi` (libc++): strtoul/strtol from the start of the
/// text, failing as they throw ("stoul: no conversion", "stoi: out of range").
fn stoul(value: &str) -> Result<usize> {
    let c = c_text(value);
    let mut end: *mut c_char = std::ptr::null_mut();
    clear_errno();
    // SAFETY: a NUL-terminated string.
    let r = unsafe { libc::strtoul(c.as_ptr(), &mut end, 10) };
    let range = errno() == libc::ERANGE;
    if range {
        return fail("stoul: out of range");
    }
    if end.cast_const() == c.as_ptr() {
        return fail("stoul: no conversion");
    }
    Ok(r as usize)
}

fn stoi(value: &str) -> Result<i32> {
    let c = c_text(value);
    let mut end: *mut c_char = std::ptr::null_mut();
    clear_errno();
    // SAFETY: a NUL-terminated string.
    let r = unsafe { libc::strtol(c.as_ptr(), &mut end, 10) };
    if errno() == libc::ERANGE {
        return fail("stoi: out of range");
    }
    if end.cast_const() == c.as_ptr() {
        return fail("stoi: no conversion");
    }
    if r < i32::MIN as libc::c_long || r > i32::MAX as libc::c_long {
        return fail("stoi: out of range");
    }
    Ok(r as i32)
}

fn errno() -> c_int {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// The integer flags' values as the C++ parse_number took them: digits only
/// (no sign), the whole text, within the type's range.
pub(crate) fn parse_unsigned(flag: &str, value: &str, max: u64) -> Result<u64> {
    let invalid = || format!("invalid value '{value}' for {flag}").into_bytes();
    if value.starts_with('-') {
        return Err(invalid());
    }
    let c = c_text(value);
    let mut end: *mut c_char = std::ptr::null_mut();
    clear_errno();
    // SAFETY: a NUL-terminated string.
    let parsed = unsafe { libc::strtoull(c.as_ptr(), &mut end, 10) };
    if errno() == libc::ERANGE || end.cast_const() == c.as_ptr() {
        return Err(invalid());
    }
    if parsed > max {
        return Err(invalid());
    }
    // SAFETY: `end` points into `c`.
    let used = unsafe { end.cast_const().offset_from(c.as_ptr()) } as usize;
    if used != value.len() {
        return Err(invalid());
    }
    Ok(parsed)
}

/// A float flag's value as the C++ parse_number took it (std::stod, then float).
pub(crate) fn parse_float(flag: &str, value: &str) -> Result<f32> {
    let invalid = || format!("invalid value '{value}' for {flag}").into_bytes();
    let c = c_text(value);
    let mut end: *mut c_char = std::ptr::null_mut();
    clear_errno();
    // SAFETY: a NUL-terminated string.
    let parsed = unsafe { libc::strtod(c.as_ptr(), &mut end) };
    if errno() == libc::ERANGE || end.cast_const() == c.as_ptr() {
        return Err(invalid());
    }
    // SAFETY: `end` points into `c`.
    let used = unsafe { end.cast_const().offset_from(c.as_ptr()) } as usize;
    if used != value.len() {
        return Err(invalid());
    }
    Ok(parsed as f32)
}

/// A file's bytes as the C++ read them (an ifstream: "cannot open" only when
/// opening fails; what cannot be read ends the text).
fn read_file(path: &str) -> Option<Vec<u8>> {
    let c = c_text(path);
    // SAFETY: NUL-terminated path and mode.
    let f = unsafe { libc::fopen(c.as_ptr(), c"rb".as_ptr()) };
    if f.is_null() {
        return None;
    }
    let mut out = Vec::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        // SAFETY: an open stream and a writable buffer.
        let got = unsafe { libc::fread(buf.as_mut_ptr().cast(), 1, buf.len(), f) };
        if got == 0 {
            break;
        }
        out.extend_from_slice(&buf[..got]);
    }
    // SAFETY: our stream.
    unsafe { libc::fclose(f) };
    Some(out)
}

pub(crate) fn read_text_file(path: &str) -> Result<Vec<u8>> {
    read_file(path).ok_or_else(|| format!("cannot open '{path}'").into_bytes())
}

pub(crate) fn open_files(path: &str) -> Result<ModelFiles> {
    ModelFiles::open(path).or_fail()
}

// ---- info ----

fn print_string(s: &[u8]) {
    let shown = &s[..s.len().min(STRING_PREVIEW)];
    // SAFETY: printf with literal formats and matching arguments.
    unsafe {
        libc::printf(c"\"".as_ptr());
        for &c in shown {
            if c == b'\n' {
                libc::printf(c"\\n".as_ptr());
            } else {
                libc::putchar(c as c_int);
            }
        }
        libc::printf(
            c"\"%s".as_ptr(),
            if s.len() > shown.len() {
                c"...".as_ptr()
            } else {
                c"".as_ptr()
            },
        );
    }
}

fn print_array(array: &Array) -> Result<()> {
    let name = c_text(type_name(array.elem_type));
    // SAFETY: printf with matching arguments.
    unsafe { libc::printf(c"[%s x %llu]".as_ptr(), name.as_ptr(), array.count as libc::c_ulonglong) };
    if array.elem_type != Type::String {
        return Ok(());
    }
    let items = array.strings().map_err(|e| e.to_string().into_bytes())?;
    for item in items.iter().take(ARRAY_PREVIEW) {
        // SAFETY: a literal format.
        unsafe { libc::printf(c" ".as_ptr()) };
        print_string(item);
    }
    if items.len() > ARRAY_PREVIEW {
        // SAFETY: a literal format.
        unsafe { libc::printf(c" ...".as_ptr()) };
    }
    Ok(())
}

fn print_value(value: &Value) -> Result<()> {
    // SAFETY: printf with matching arguments.
    unsafe {
        match *value {
            Value::String(s) => print_string(s),
            Value::Array(ref a) => print_array(a)?,
            Value::Bool(b) => {
                libc::printf(c"%s".as_ptr(), if b { c"true".as_ptr() } else { c"false".as_ptr() });
            }
            Value::F32(f) => {
                libc::printf(c"%g".as_ptr(), f as c_double);
            }
            Value::F64(d) => {
                libc::printf(c"%g".as_ptr(), d as c_double);
            }
            Value::U64(u) => {
                libc::printf(c"%llu".as_ptr(), u as libc::c_ulonglong);
            }
            Value::I64(i) => {
                libc::printf(c"%lld".as_ptr(), i as libc::c_longlong);
            }
            Value::U8(u) => {
                libc::printf(c"%llu".as_ptr(), u as libc::c_ulonglong);
            }
            Value::U16(u) => {
                libc::printf(c"%llu".as_ptr(), u as libc::c_ulonglong);
            }
            Value::U32(u) => {
                libc::printf(c"%llu".as_ptr(), u as libc::c_ulonglong);
            }
            Value::I8(i) => {
                libc::printf(c"%lld".as_ptr(), i as libc::c_longlong);
            }
            Value::I16(i) => {
                libc::printf(c"%lld".as_ptr(), i as libc::c_longlong);
            }
            Value::I32(i) => {
                libc::printf(c"%lld".as_ptr(), i as libc::c_longlong);
            }
        }
    }
    Ok(())
}

fn cmd_info(path: &str, list_tensors: bool) -> Result<i32> {
    let files = open_files(path)?;
    let file = files.gguf();
    // SAFETY: printf with matching arguments throughout.
    unsafe {
        libc::printf(
            c"GGUF v%u, %zu metadata entries, %zu tensors\n\n".as_ptr(),
            file.version as c_uint,
            file.metadata.len(),
            file.tensors.len(),
        );
        for (key, value) in &file.metadata {
            libc::printf(c"%-44.*s ".as_ptr(), key.len() as c_int, key.as_ptr());
            print_value(value)?;
            libc::printf(c"\n".as_ptr());
        }
    }

    #[derive(Default)]
    struct Total {
        tensors: usize,
        elements: u64,
        bytes: u64,
    }
    let mut totals: BTreeMap<&str, Total> = BTreeMap::new();
    // SAFETY: as above.
    unsafe { libc::printf(c"\n".as_ptr()) };
    for t in &file.tensors {
        let total = totals.entry(tensor_type_name(t.kind)).or_default();
        total.tensors += 1;
        total.elements = total.elements.wrapping_add(t.n_elements());
        total.bytes += t.data.len() as u64;
        if !list_tensors {
            continue;
        }
        let shape = t.dims.iter().map(u64::to_string).collect::<Vec<_>>().join(" x ");
        let (kind, shape) = (c_text(tensor_type_name(t.kind)), c_text(&shape));
        // SAFETY: as above.
        unsafe {
            libc::printf(
                c"%-44.*s %-6s %-18s %10.2f MB\n".as_ptr(),
                t.name.len() as c_int,
                t.name.as_ptr(),
                kind.as_ptr(),
                shape.as_ptr(),
                t.data.len() as f64 / 1e6,
            );
        }
    }
    // SAFETY: as above.
    unsafe {
        if list_tensors {
            libc::printf(c"\n".as_ptr());
        }
        for (kind, total) in &totals {
            let kind = c_text(kind);
            libc::printf(
                c"%-6s %4zu tensors %8.1f M weights %9.1f MB\n".as_ptr(),
                kind.as_ptr(),
                total.tensors,
                total.elements as f64 / 1e6,
                total.bytes as f64 / 1e6,
            );
        }
    }
    Ok(0)
}

// ---- tokenize ----

fn print_ids(ids: &[Token]) {
    // SAFETY: printf with matching arguments.
    unsafe {
        for (i, &id) in ids.iter().enumerate() {
            libc::printf(if i != 0 { c" %d".as_ptr() } else { c"%d".as_ptr() }, id as c_int);
        }
        libc::printf(c"\n".as_ptr());
    }
}

/// A prompt with media as `--ids` shows it: text ids, an image as "[image w x h: n tokens]",
/// an audio clip as "[audio: n tokens]".
fn print_pieces(pieces: &[multimodal::Piece], grids: &[(usize, usize)], audio: &[bool]) {
    let mut first = true;
    for piece in pieces {
        match piece {
            multimodal::Piece::Tokens(ids) => {
                for &id in ids {
                    // SAFETY: printf with matching arguments.
                    unsafe { libc::printf(if first { c"%d".as_ptr() } else { c" %d".as_ptr() }, id as c_int) };
                    first = false;
                }
            }
            multimodal::Piece::Media(i) if audio[*i] => {
                // SAFETY: printf with matching arguments.
                unsafe {
                    libc::printf(
                        if first {
                            c"[audio: %zu tokens]".as_ptr()
                        } else {
                            c" [audio: %zu tokens]".as_ptr()
                        },
                        grids[*i].0,
                    )
                };
                first = false;
            }
            multimodal::Piece::Media(i) => {
                let (w, h) = grids[*i];
                // SAFETY: printf with matching arguments.
                unsafe {
                    libc::printf(
                        if first {
                            c"[image %zu x %zu: %zu tokens]".as_ptr()
                        } else {
                            c" [image %zu x %zu: %zu tokens]".as_ptr()
                        },
                        w,
                        h,
                        w * h,
                    )
                };
                first = false;
            }
        }
    }
    // SAFETY: a literal format.
    unsafe { libc::printf(c"\n".as_ptr()) };
}

/// `batch_path` names a file of [u32 length][bytes] records, one line of ids
/// printed per record; it exists so tests can cover text with any bytes in it.
fn cmd_tokenize(model_path: &str, parse_special: bool, batch_path: &str, text: &str) -> Result<i32> {
    let files = open_files(model_path)?;
    let tokenizer = Tokenizer::new(files.gguf()).or_fail()?;
    if batch_path.is_empty() {
        print_ids(&tokenizer.encode(text.as_bytes(), parse_special));
        return Ok(0);
    }
    let batch = MappedFile::open(batch_path).or_fail()?;
    let bytes = batch.bytes();
    let mut pos = 0;
    while pos + 4 <= bytes.len() {
        let len = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        pos += 4;
        if len > bytes.len() - pos {
            return fail("truncated strings file");
        }
        print_ids(&tokenizer.encode(&bytes[pos..pos + len], parse_special));
        pos += len;
    }
    Ok(0)
}

// ---- generate ----

struct GenerateOptions {
    model_path: String,
    /// --kv: the GPU's K/V cache type.
    kv: KvChoice,
    prompt: Vec<u8>,
    max_tokens: usize,
    /// Wrap the prompt as a single user turn.
    chat: bool,
    /// With chat: let the model reason before answering.
    think: bool,
    /// --think: ask for it where the template's default is off (Gemma 4).
    think_requested: bool,
    /// Print token ids instead of text.
    print_ids: bool,
    /// Stop when the model ends its turn.
    stop_at_end: bool,
    /// If set, the logits after the prompt are written here.
    logits_path: String,
    threads: usize,
    /// Run the model on the Metal GPU.
    gpu: bool,
    /// Evaluate the prompt once untimed before the timed run.
    warmup: bool,
    /// "lookup", or a path to a smaller model with the same tokenizer.
    draft: String,
    /// Guesses per round; 0: the drafter's default (a prediction head 1, others 5).
    draft_tokens: usize,
    sampler: SamplerConfig,
    /// A projector (--mmproj) and the media it encodes (--image, --audio), in order.
    mmproj: String,
    media: Vec<(multimodal::Kind, String)>,
}

fn seconds_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

pub(crate) type Backend = Box<dyn Engine + Send>;

/// A session for `model` on the CPU or the GPU.
pub(crate) fn session_for(
    metal: Option<MetalBackend>,
    gpu: bool,
    files: &Arc<ModelFiles>,
    model: &Arc<brisk_engine::model::Model>,
    threads: usize,
    max_context: usize,
    kv: KvType,
) -> Result<Backend> {
    if gpu {
        let Some(backend) = metal else {
            return fail("this build has no GPU backend");
        };
        files.prefetch(false); // the GPU pins the weights: read them in at the disk's speed first
        return (backend.session)(model, files, max_context, kv).or_fail();
    }
    if kv != KvType::F16 {
        return fail("--kv q8 needs --gpu (the CPU's cache is halves)");
    }
    Ok(Box::new(
        Session::new(Arc::clone(model), threads, max_context).or_fail()?,
    ))
}

fn kernel_set_name() -> &'static str {
    dispatch::kernel_set_name()
}

fn write_piece(tokenizer: &Tokenizer, id: Token) -> Result<()> {
    match tokenizer.piece(id) {
        Some(piece) => {
            write_out(piece);
            flush_out();
            Ok(())
        }
        None => fail("tokenizer: invalid token id"),
    }
}

/// Prints generated tokens: text pieces as they are, control tokens not at all,
/// except that Inkling's thinking block (`<|content_thinking|>` ...
/// `<|end_message|>`, both control tokens) is shown between `<think>` tags, as
/// Qwen's reasoning prints, so it does not run into the answer.
#[derive(Default)]
struct Printer {
    thinking: bool,
}

impl Printer {
    fn show(&mut self, tokenizer: &Tokenizer, id: Token) -> Result<()> {
        if !tokenizer.is_control(id) {
            return write_piece(tokenizer, id);
        }
        match tokenizer.piece(id) {
            Some(b"<|content_thinking|>") => {
                self.thinking = true;
                write_out(b"<think>\n");
            }
            Some(b"<|end_message|>") if self.thinking => {
                self.thinking = false;
                write_out(b"\n</think>\n\n");
            }
            _ => return Ok(()),
        }
        flush_out();
        Ok(())
    }
}

/// A decoded medium of the command line.
enum Decoded {
    Image(image::Rgb),
    Audio(Vec<f32>),
}

fn cmd_generate(o: &GenerateOptions, metal: Option<MetalBackend>) -> Result<i32> {
    let load_start = Instant::now();
    let files = Arc::new(open_files(&o.model_path)?);
    let file = files.gguf();
    let tokenizer = Tokenizer::new(file).or_fail()?;

    // Image and audio input: the projector, and each medium decoded (encoded once the model is loaded).
    let projector = if o.mmproj.is_empty() {
        if !o.media.is_empty() {
            return fail("--image and --audio need a projector (--mmproj)");
        }
        None
    } else {
        Some(projector::load(&o.mmproj).or_fail()?)
    };
    let mut decoded = Vec::with_capacity(o.media.len());
    for (kind, path) in &o.media {
        let bytes = read_file(path).ok_or_else(|| format!("cannot open '{path}'").into_bytes())?;
        let medium = match kind {
            multimodal::Kind::Image => {
                Decoded::Image(image::decode(&bytes).map_err(|e| format!("{path}: {e}").into_bytes())?)
            }
            multimodal::Kind::Audio => {
                Decoded::Audio(audio::decode_file(&bytes).map_err(|e| format!("{path}: {e}").into_bytes())?)
            }
        };
        decoded.push(medium);
    }
    let kinds: Vec<multimodal::Kind> = o.media.iter().map(|m| m.0).collect();
    let mut user_text = o.prompt.clone();
    if !decoded.is_empty() {
        if !o.draft.is_empty() {
            return fail("--draft does not take image or audio input yet");
        }
        if multimodal::count_markers(&user_text) == 0 {
            // As llama-mtmd-cli: the media before the prompt.
            let mut t = multimodal::MARKER.repeat(decoded.len());
            t.extend_from_slice(&user_text);
            user_text = t;
        }
        let markers = multimodal::count_markers(&user_text);
        if markers != decoded.len() {
            return fail(format!(
                "the prompt has {markers} media markers (<__media__>) for {} images and audio clips in all",
                decoded.len()
            ));
        }
    }

    let mut text = user_text.clone();
    if o.chat {
        let chat_file = ChatFile::of(file);
        let inkling = matches!(chat::format_of(&chat_file), Ok(chat::Format::Inkling));
        let options = chat::Options {
            think: o.think,
            think_requested: o.think_requested,
            // Inkling's template has no switch: --no-think asks for the lowest effort.
            reasoning_effort: if inkling && !o.think {
                b"none".to_vec()
            } else {
                Vec::new()
            },
            ..chat::Options::default()
        };
        let user = Message {
            role: b"user",
            content: &user_text,
            ..Message::default()
        };
        text = chat::render_file(&chat_file, &[user], options)?;
    }
    let config = model::parse_config(file).or_fail()?;
    // The prompt: text tokens, and with media the pieces around them.
    let (prompt, pieces, grids) = match &projector {
        Some(p) if !decoded.is_empty() => {
            if kinds.contains(&multimodal::Kind::Image) {
                p.check_model(&config).or_fail()?;
            }
            let mut grids: Vec<(usize, usize)> = Vec::with_capacity(decoded.len());
            for d in &decoded {
                grids.push(match d {
                    Decoded::Image(img) => multimodal::grid_of(p, img),
                    Decoded::Audio(samples) => {
                        let a = p.audio_for(&config).or_fail()?;
                        (audio::rows_for(samples.len(), &a.model.config), 1)
                    }
                });
            }
            let pieces = multimodal::tokenize(&tokenizer, &text, p, &kinds);
            let tokens: Vec<Token> = pieces
                .iter()
                .flat_map(|piece| match piece {
                    multimodal::Piece::Tokens(t) => t.clone(),
                    multimodal::Piece::Media(_) => Vec::new(),
                })
                .collect();
            (tokens, pieces, grids)
        }
        _ => {
            let mut prompt = tokenizer.encode(&text, true);
            if tokenizer.bos() >= 0 {
                prompt.insert(0, tokenizer.bos());
            }
            let pieces = vec![multimodal::Piece::Tokens(prompt.clone())];
            (prompt, pieces, Vec::new())
        }
    };
    let sizes: Vec<usize> = grids.iter().map(|(w, h)| w * h).collect();
    let prompt_len = multimodal::token_count(&pieces, &sizes);
    if prompt_len == 0 {
        return fail("the prompt is empty");
    }
    if prompt_len + o.max_tokens > config.context_length as usize {
        return fail("prompt plus generated tokens exceed the model's context length");
    }
    if o.print_ids {
        if grids.is_empty() {
            print_ids(&prompt);
        } else {
            let audio: Vec<bool> = kinds.iter().map(|k| *k == multimodal::Kind::Audio).collect();
            print_pieces(&pieces, &grids, &audio);
        }
    }

    // Room for the prompt, the answer, and a round of speculative guesses.
    let max_context = prompt_len + o.max_tokens + if o.draft_tokens != 0 { o.draft_tokens } else { 5 } + 1;
    let kv = resolve_kv(file, &config, o.gpu, max_context, o.kv, "generate").or_fail()?;
    let model = Arc::new(model::load(&files, !o.gpu).or_fail()?);
    let load_seconds = seconds_since(load_start);
    let mut media = Vec::with_capacity(decoded.len());
    if let Some(p) = &projector {
        let gpu = if o.gpu { metal } else { None };
        let mut encoder = None;
        let mut audio_encoder = None;
        for ((_, path), d) in o.media.iter().zip(&decoded) {
            let cpath = c_text(path);
            match d {
                Decoded::Image(img) => {
                    if encoder.is_none() {
                        encoder = Some(multimodal::encoder_for(p, o.threads, gpu).or_fail()?);
                    }
                    let encoder = encoder.as_deref_mut().expect("made above");
                    let encoded = multimodal::encode(p, img, encoder).or_fail()?;
                    let e = &encoded.embeddings;
                    // SAFETY: fprintf with matching arguments.
                    unsafe {
                        libc::fprintf(
                            stderr(),
                            c"image %s: %zu x %zu -> %zu x %zu pixels, %zu x %zu tokens, encoded in %.2f s\n".as_ptr(),
                            cpath.as_ptr(),
                            img.width,
                            img.height,
                            encoded.pixel_width,
                            encoded.pixel_height,
                            e.width,
                            e.height,
                            encoded.seconds,
                        );
                    }
                    media.push(multimodal::Rows {
                        kind: multimodal::Kind::Image,
                        embeddings: encoded.embeddings,
                    });
                }
                Decoded::Audio(samples) => {
                    let a = p.audio_for(&config).or_fail()?;
                    if audio_encoder.is_none() {
                        audio_encoder = Some(multimodal::audio_encoder_for(a, o.threads, gpu).or_fail()?);
                    }
                    let encoder = audio_encoder.as_deref_mut().expect("made above");
                    let encoded = multimodal::encode_audio(a, samples, encoder, o.threads).or_fail()?;
                    // SAFETY: fprintf with matching arguments.
                    unsafe {
                        libc::fprintf(
                            stderr(),
                            c"audio %s: %.2f s, %zu segments, %zu tokens, encoded in %.2f s\n".as_ptr(),
                            cpath.as_ptr(),
                            samples.len() as f64 / audio::SAMPLE_RATE as f64,
                            encoded.segments,
                            encoded.embeddings.rows(),
                            encoded.seconds,
                        );
                    }
                    media.push(multimodal::Rows {
                        kind: multimodal::Kind::Audio,
                        embeddings: encoded.embeddings,
                    });
                }
            }
        }
    }
    let mut session = session_for(metal, o.gpu, &files, &model, o.threads, max_context, kv)?;

    // The drafter is made before the prompt is evaluated: a prediction head follows every batch.
    let mut drafter: Option<Box<dyn Drafter>> = None;
    let mut draft_tokens = if o.draft_tokens != 0 { o.draft_tokens } else { 5 };
    let mut back_off = true; // plain rounds after a round of rejected guesses
    if !o.draft.is_empty() {
        // Speculative decoding reproduces greedy output exactly, so it only applies there.
        if o.sampler.temperature > 0.0 {
            return fail("--draft requires greedy sampling (--temp 0)");
        }
        if o.draft == "lookup" {
            drafter = Some(Box::new(LookupDrafter::new()));
        } else {
            let draft_files = Arc::new(open_files(&o.draft)?);
            let draft_model = Arc::new(model::load(&draft_files, !o.gpu).or_fail()?);
            let dc = &draft_model.config;
            if dc.vocab_size != model.config.vocab_size {
                return fail("the draft model's vocabulary differs from the target's");
            }
            if dc.mtp {
                // The target's own multi-token prediction head.
                if config.architecture != Architecture::Qwen4 || dc.residual_dim() != config.residual_dim() {
                    return fail("the prediction head does not belong to this model");
                }
                // (its one layer's cache stays in halves)
                let head = session_for(
                    metal,
                    o.gpu,
                    &draft_files,
                    &draft_model,
                    o.threads,
                    max_context,
                    KvType::F16,
                )?;
                drafter = Some(Box::new(HeadDrafter::new(
                    &mut *session,
                    head,
                    config.residual_dim() as usize,
                    config.vocab_size as usize,
                )));
                // Its first guess lands ~95% of the time, the ones chained after it ~45%: on both
                // backends one guess per round was fastest (Qwen4: GPU 21.5 to 25.3 tokens/s).
                draft_tokens = if o.draft_tokens != 0 { o.draft_tokens } else { 1 };
                back_off = false; // a miss costs one more token in the verifying batch
            } else {
                drafter = Some(Box::new(
                    ModelDrafter::new(Arc::clone(&draft_model), o.threads, max_context).or_fail()?,
                ));
            }
        }
    }

    if o.warmup {
        // Like llama-bench: an untimed pass first, so the timed one sees warmed
        // clocks and resident weights.
        multimodal::eval(&mut *session, &pieces, &media).or_fail()?;
        session.rollback(0).or_fail()?;
    }
    let prompt_start = Instant::now();
    let first_logits = multimodal::eval(&mut *session, &pieces, &media).or_fail()?;
    let prompt_seconds = seconds_since(prompt_start);

    if !o.logits_path.is_empty() {
        let bytes: Vec<u8> = first_logits.iter().flat_map(|v| v.to_ne_bytes()).collect();
        if std::fs::write(&o.logits_path, &bytes).is_err() {
            return fail(format!("cannot write '{}'", o.logits_path));
        }
    }
    // Kept as the session returned them (valid until its next call), as the C++ span was.
    let first_logits = (first_logits.as_ptr(), first_logits.len());

    let mut sampler = Sampler::new(o.sampler);
    let mut generated: Vec<Token> = Vec::new();
    let mut printer = Printer::default();

    if let Some(drafter) = drafter.as_deref_mut() {
        let generate_start = Instant::now();
        drafter.observe(&*session, &prompt).or_fail()?;
        // The first token comes from the prompt's logits, as without a drafter; it is
        // the first round's carry. (Re-evaluating the prompt's last token with the
        // guesses instead would take it through the small-batch kernels rather than
        // the prompt's batch: other rounding, and at a near tie another output than
        // greedy decoding's.)
        // SAFETY: the logits of the prompt's eval; the session was not called since.
        let first = argmax(unsafe { std::slice::from_raw_parts(first_logits.0, first_logits.1) }) as Token;
        let mut done = o.max_tokens == 0 || (o.stop_at_end && tokenizer.is_end_of_generation(first));
        if !done {
            generated.push(first);
            if !o.print_ids {
                printer.show(&tokenizer, first)?;
            }
            drafter.observe(&*session, &[first]).or_fail()?;
        }
        let mut speculator = Speculator::new(&mut *session, drafter, first, draft_tokens, back_off);
        while !done && generated.len() < o.max_tokens {
            for next in speculator.step().or_fail()? {
                if (o.stop_at_end && tokenizer.is_end_of_generation(next)) || generated.len() >= o.max_tokens {
                    done = true;
                    break;
                }
                generated.push(next);
                if !o.print_ids {
                    printer.show(&tokenizer, next)?;
                }
            }
        }
        let generate_seconds = seconds_since(generate_start);
        if o.print_ids {
            print_ids(&generated);
        } else {
            // SAFETY: a literal format.
            unsafe { libc::printf(c"\n".as_ptr()) };
        }
        flush_out();
        let st = *speculator.stats();
        let kernels = kernel_set_name();
        // SAFETY: fprintf with matching arguments.
        unsafe {
            libc::fprintf(
                stderr(),
                c"load %.2f s | prompt %zu tokens, %.1f tokens/s | generation %zu tokens, %.1f tokens/s | %zu drafted rounds + %zu plain, %zu of %zu guesses accepted | %zu threads, %.*s kernels\n"
                    .as_ptr(),
                load_seconds,
                prompt_len,
                prompt_len as f64 / prompt_seconds,
                generated.len(),
                generated.len() as f64 / generate_seconds,
                st.rounds,
                st.plain,
                st.accepted,
                st.drafted,
                o.threads,
                kernels.len() as c_int,
                kernels.as_ptr(),
            );
        }
        return Ok(0);
    }

    // Without a drafter: sample from the logits after each token.
    // SAFETY: the logits of the prompt's eval; the session was not called since.
    let mut logits: &[f32] = unsafe { std::slice::from_raw_parts(first_logits.0, first_logits.1) };
    let generate_start = Instant::now();
    while generated.len() < o.max_tokens {
        let next = sampler.sample(logits);
        if o.stop_at_end && tokenizer.is_end_of_generation(next) {
            break;
        }
        generated.push(next);
        if !o.print_ids {
            printer.show(&tokenizer, next)?;
        }
        // The logits after the final token are never used, so skip computing them.
        if generated.len() < o.max_tokens {
            logits = session.eval(&[next]).or_fail()?;
        }
    }
    let generate_seconds = seconds_since(generate_start);

    if let Some(p) = session.profile() {
        if std::env::var_os("BRISK_PROFILE").is_some() {
            // SAFETY: fprintf with matching arguments.
            unsafe {
                libc::fprintf(
                    stderr(),
                    c"profile: matmul %.2f s | quantize %.2f s | attention %.2f s | norm+rope %.2f s | activation %.2f s\n"
                        .as_ptr(),
                    p.matmul - p.quantize,
                    p.quantize,
                    p.attention,
                    p.norm_rope,
                    p.activation,
                );
            }
        }
    }

    if o.print_ids {
        print_ids(&generated);
    } else {
        // SAFETY: a literal format.
        unsafe { libc::printf(c"\n".as_ptr()) };
    }
    flush_out();

    // The last generated token is not evaluated, so one fewer pass was timed.
    let timed = if generated.is_empty() {
        0
    } else {
        generated.len() - usize::from(generated.len() == o.max_tokens)
    };
    let kernels = kernel_set_name();
    // SAFETY: fprintf with matching arguments.
    unsafe {
        libc::fprintf(
            stderr(),
            c"load %.2f s | prompt %zu tokens, %.1f tokens/s | generation %zu tokens, %.1f tokens/s | %zu threads, %.*s kernels\n"
                .as_ptr(),
            load_seconds,
            prompt_len,
            prompt_len as f64 / prompt_seconds,
            generated.len(),
            if timed > 0 { timed as f64 / generate_seconds } else { 0.0 },
            o.threads,
            kernels.len() as c_int,
            kernels.as_ptr(),
        );
    }
    Ok(0)
}

// ---- perplexity ----

/// Scores a text: the model's perplexity over it, the standard check that an
/// implementation is right, since kernel errors raise it and rounding noise averages out.
fn cmd_perplexity(
    model_path: &str,
    text: &[u8],
    threads: usize,
    gpu: bool,
    metal: Option<MetalBackend>,
) -> Result<i32> {
    let files = Arc::new(open_files(model_path)?);
    let file = files.gguf();
    let tokenizer = Tokenizer::new(file).or_fail()?;
    let tokens = tokenizer.encode(text, true);
    if tokens.len() < 2 {
        return fail("the text is too short to score");
    }
    let config = model::parse_config(file).or_fail()?;
    if tokens.len() > config.context_length as usize {
        return fail("the text exceeds the context length");
    }
    check_memory(
        &estimate_memory(file, &config, !gpu, tokens.len()),
        tokens.len(),
        "perplexity",
    )
    .or_fail()?;
    let model = Arc::new(model::load(&files, !gpu).or_fail()?);
    let mut session = session_for(metal, gpu, &files, &model, threads, tokens.len(), KvType::F16)?;
    let start = Instant::now();
    let log_likelihood = session.log_likelihood(&tokens).or_fail()?;
    let scored = (tokens.len() - 1) as f64;
    // SAFETY: printf with matching arguments.
    unsafe {
        libc::printf(
            c"tokens %zu | nll %.4f | perplexity %.4f | %.1f s\n".as_ptr(),
            tokens.len(),
            -log_likelihood / scored,
            (-log_likelihood / scored).exp(),
            seconds_since(start),
        );
    }
    Ok(0)
}

// ---- encode ----

/// Writes u32 a, u32 b, then the values' bytes (the reference tool's dump format).
fn write_dump(path: &str, dims: [usize; 2], bytes: &[u8]) -> Result<()> {
    let mut out = Vec::with_capacity(8 + bytes.len());
    out.extend_from_slice(&(dims[0] as u32).to_le_bytes());
    out.extend_from_slice(&(dims[1] as u32).to_le_bytes());
    out.extend_from_slice(bytes);
    std::fs::write(path, &out).map_err(|_| format!("cannot write '{path}'").into_bytes())
}

fn float_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// An image through a projector: the sizes and the encode time, and optionally
/// the decoded RGB, the preprocessed planes and the embeddings as files (u32
/// width or rows, u32 height or width, then the data), as tests/ref/mtmd_ref writes them.
fn cmd_encode(args: &[String], metal: Option<MetalBackend>) -> Result<i32> {
    if args.len() < 3 {
        return usage();
    }
    let mut threads = hardware_concurrency();
    let mut gpu = false;
    let (mut rgb_path, mut pixels_path, mut embd_path) = (String::new(), String::new(), String::new());
    let mut i = 3;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--gpu" {
            gpu = true;
        } else if i + 1 < args.len()
            && matches!(
                flag,
                "-t" | "--rgb" | "--pixels" | "--embeddings" | "--pcm" | "--features"
            )
        {
            i += 1;
            let value = args[i].clone();
            match flag {
                "-t" => threads = parse_unsigned("-t", &value, usize::MAX as u64)? as usize,
                "--rgb" => rgb_path = value,
                "--pixels" | "--features" => pixels_path = value,
                "--pcm" => rgb_path = value,
                _ => embd_path = value,
            }
        } else {
            return usage();
        }
        i += 1;
    }
    let projector = projector::load(&args[1]).or_fail()?;
    let bytes = read_file(&args[2]).ok_or_else(|| format!("cannot open '{}'", args[2]).into_bytes())?;
    if audio::decode::is_audio(&bytes) {
        return encode_audio_file(
            &projector,
            &bytes,
            threads,
            gpu,
            metal,
            [&rgb_path, &pixels_path, &embd_path],
        );
    }
    let img = image::decode(&bytes).or_fail()?;
    if !rgb_path.is_empty() {
        write_dump(&rgb_path, [img.width, img.height], &img.data)?;
    }
    if !pixels_path.is_empty() {
        let (planes, w, h) = image::preprocess(&img, &projector.preprocess);
        write_dump(&pixels_path, [w, h], &float_bytes(&planes))?;
    }
    if gpu && metal.and_then(|m| m.encoder).is_none() {
        return fail("this build has no GPU encoder");
    }
    let mut encoder = multimodal::encoder_for(&projector, threads, if gpu { metal } else { None }).or_fail()?;
    let encoded = multimodal::encode(&projector, &img, &mut *encoder).or_fail()?;
    let e = &encoded.embeddings;
    if !embd_path.is_empty() {
        write_dump(&embd_path, [e.rows(), e.dim], &float_bytes(&e.data))?;
    }
    // SAFETY: printf with matching arguments.
    unsafe {
        libc::printf(
            c"%zu x %zu -> %zu x %zu pixels, %zu x %zu tokens of %zu, encoded in %.3f s\n".as_ptr(),
            img.width,
            img.height,
            encoded.pixel_width,
            encoded.pixel_height,
            e.width,
            e.height,
            e.dim,
            encoded.seconds,
        );
    }
    Ok(0)
}

/// `brisk encode` of an audio clip: --pcm the decoded samples (u32 n, u32 1,
/// floats), --features each segment's (u32 frames, u32 width, floats, in
/// turn), --embeddings the rows.
fn encode_audio_file(
    projector: &projector::Projector,
    bytes: &[u8],
    threads: usize,
    gpu: bool,
    metal: Option<MetalBackend>,
    [pcm_path, features_path, embd_path]: [&String; 3],
) -> Result<i32> {
    let a = projector.audio.as_ref().map_err(|e| e.clone().into_bytes())?;
    let samples = audio::decode_file(bytes).or_fail()?;
    if !pcm_path.is_empty() {
        write_dump(pcm_path, [samples.len(), 1], &float_bytes(&samples))?;
    }
    let c = &a.model.config;
    if !features_path.is_empty() {
        let mut out = Vec::new();
        for (s, e) in audio::segments(samples.len(), c.kind) {
            let (f, frames) = audio::features(&samples[s..e], c, threads);
            out.extend_from_slice(&(frames as u32).to_le_bytes());
            out.extend_from_slice(&c.feature_dim.to_le_bytes());
            out.extend_from_slice(&float_bytes(&f));
        }
        if std::fs::write(features_path, &out).is_err() {
            return fail(format!("cannot write '{features_path}'"));
        }
    }
    if gpu && metal.and_then(|m| m.audio_encoder).is_none() {
        return fail("this build has no GPU audio encoder");
    }
    let mut encoder = multimodal::audio_encoder_for(a, threads, if gpu { metal } else { None }).or_fail()?;
    let encoded = multimodal::encode_audio(a, &samples, &mut *encoder, threads).or_fail()?;
    let e = &encoded.embeddings;
    if !embd_path.is_empty() {
        write_dump(embd_path, [e.rows(), e.dim], &float_bytes(&e.data))?;
    }
    // SAFETY: printf with matching arguments.
    unsafe {
        libc::printf(
            c"%.3f s of audio, %zu segments, %zu tokens of %zu, encoded in %.3f s\n".as_ptr(),
            samples.len() as f64 / audio::SAMPLE_RATE as f64,
            encoded.segments,
            e.rows(),
            e.dim,
            encoded.seconds,
        );
    }
    Ok(0)
}

// ---- the commands ----

fn run(args: &[String], metal: Option<MetalBackend>) -> Result<i32> {
    if args.is_empty() {
        return usage();
    }
    let command = args[0].as_str();

    if command == "info" {
        let list_tensors = args.len() > 1 && args[1] == "--tensors";
        let memory = args.len() > 1 && args[1] == "--memory";
        if memory {
            // brisk info --memory <model> [<context>]: what a session needs, CPU and GPU, against what is free.
            if args.len() < 3 || args.len() > 4 {
                return usage();
            }
            let files = open_files(&args[2])?;
            let file = files.gguf();
            let config = model::parse_config(file).or_fail()?;
            let context = if args.len() == 4 {
                stoul(&args[3])?
            } else {
                (config.context_length as usize).min(8192)
            };
            let cpu = c_text(&estimate_memory(file, &config, true, context).describe());
            let gpu_f16 = estimate_memory(file, &config, false, context);
            let gpu = c_text(&gpu_f16.describe());
            let mem = crate::memory::memory();
            // SAFETY: printf with matching arguments.
            unsafe {
                libc::printf(
                    c"context %zu tokens\nCPU: %s\nGPU: %s\n".as_ptr(),
                    context,
                    cpu.as_ptr(),
                    gpu.as_ptr(),
                );
            }
            if config.kv_q8_supported() {
                // The GPU with the cache in q8_0 (--kv q8), and what --kv auto would take.
                let gpu_q8 = estimate_memory_kv(file, &config, false, context, KvType::Q8);
                let auto = auto_kv(gpu_f16.total(), gpu_q8.total(), mem);
                write_out(
                    format!(
                        "GPU, --kv q8: {}\n--kv auto (the default) on the GPU now: {}\n",
                        gpu_q8.describe(),
                        if auto == KvType::Q8 { "q8" } else { "f16" }
                    )
                    .as_bytes(),
                );
            }
            write_out(
                format!(
                    "available now: {} free, at most {} with other programs' memory compressed or swapped out\n",
                    gb(mem.available),
                    gb(mem.limit)
                )
                .as_bytes(),
            );
            return Ok(0);
        }
        if args.len() != if list_tensors { 3 } else { 2 } {
            return usage();
        }
        return cmd_info(args.last().unwrap(), list_tensors);
    }

    if command == "pull" {
        // brisk pull [<name>...] [--dir <dir>]: downloads verified files; no name lists them.
        let mut dir = "models".to_string();
        let mut names = Vec::new();
        let mut i = 1;
        while i < args.len() {
            if args[i] == "--dir" && i + 1 < args.len() {
                i += 1;
                dir = args[i].clone();
            } else {
                names.push(args[i].clone());
            }
            i += 1;
        }
        let dir_c = c_text(&dir);
        if names.is_empty() {
            // SAFETY: printf with matching arguments throughout.
            unsafe {
                libc::printf(
                    c"%-18s %9s  %-40s %s\n".as_ptr(),
                    c"name".as_ptr(),
                    c"size".as_ptr(),
                    c"file".as_ptr(),
                    c"notes".as_ptr(),
                );
            }
            for e in &catalog::CATALOG {
                let dir_path = std::path::Path::new(&dir);
                let mut present = dir_path.join(e.file).exists();
                for i in 1..e.shard_bytes.len() {
                    // a split model: every shard
                    present = present && dir_path.join(catalog::shard_name(e.file, i + 1).or_fail()?).exists();
                }
                // SAFETY: as above.
                unsafe {
                    libc::printf(
                        c"%-18.*s %7.2f GB  %-40.*s %.*s%s\n".as_ptr(),
                        e.name.len() as c_int,
                        e.name.as_ptr(),
                        e.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        e.file.len() as c_int,
                        e.file.as_ptr(),
                        e.note.len() as c_int,
                        e.note.as_ptr(),
                        if present { c" [present]".as_ptr() } else { c"".as_ptr() },
                    );
                }
            }
            // SAFETY: as above.
            unsafe {
                libc::printf(
                    c"\nbrisk pull <name> downloads into %s/ (resumable); then: brisk generate %s/<file> --chat -p \"...\"\n"
                        .as_ptr(),
                    dir_c.as_ptr(),
                    dir_c.as_ptr(),
                );
            }
            return Ok(0);
        }
        for name in &names {
            let Some(e) = catalog::find(name) else {
                return fail(format!("unknown model '{name}'; brisk pull lists the names"));
            };
            // SAFETY: fprintf with matching arguments.
            unsafe {
                libc::fprintf(
                    stderr(),
                    c"pulling %.*s (%.2f GB)\n".as_ptr(),
                    e.file.len() as c_int,
                    e.file.as_ptr(),
                    e.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            let path = catalog::pull(e, std::path::Path::new(&dir), false).or_fail()?;
            let path = c_text(&path.to_string_lossy());
            // SAFETY: printf with matching arguments.
            unsafe { libc::printf(c"%s\n".as_ptr(), path.as_ptr()) };
        }
        return Ok(0);
    }

    if command == "serve" {
        if args.len() < 2 {
            return usage();
        }
        let mut o = server::Options {
            model_path: args[1].clone().into_bytes(),
            host: b"127.0.0.1".to_vec(),
            port: 8080,
            threads: hardware_concurrency(),
            gpu: false,
            max_context: 0,
            kv: KvChoice::Auto,
            name: Vec::new(),
            verbose: false,
            prefetch: true,
            lock: false,
            max_queue: 8,
            mmproj: Vec::new(),
        };
        let mut i = 2;
        while i < args.len() {
            let flag = &args[i];
            let mut value = || -> Result<String> {
                if i + 1 >= args.len() {
                    return fail(format!("{flag} needs a value"));
                }
                i += 1;
                Ok(args[i].clone())
            };
            match flag.as_str() {
                "--host" => o.host = value()?.into_bytes(),
                "--port" => o.port = stoi(&value()?)?,
                "-t" => o.threads = stoul(&value()?)?,
                "--gpu" => o.gpu = true,
                "--ctx" => o.max_context = stoul(&value()?)?,
                "--kv" => o.kv = KvChoice::parse(&value()?).or_else(fail)?,
                "--name" => o.name = value()?.into_bytes(),
                "-v" | "--verbose" => o.verbose = true,
                "--no-prefetch" => o.prefetch = false,
                "--mlock" => o.lock = true,
                // requests that may wait (default 8); more get a 503
                "--queue" => o.max_queue = stoul(&value()?)?,
                "--mmproj" => o.mmproj = value()?.into_bytes(),
                _ => return usage(),
            }
            i += 1;
        }
        server::serve(o, metal)?;
        return Ok(0);
    }

    if command == "template" {
        // brisk template <model> (<role> <content>)...: the rendered chat prompt, for checks against llama.cpp.
        // brisk template <model> --json <request.json>: the same from an OpenAI chat request (tools, thinking).
        if args.len() == 4 && args[2] == "--json" {
            let files = open_files(&args[1])?;
            // unreadable: empty, which the JSON parse refuses
            let request = read_file(&args[3]).unwrap_or_default();
            let body = chat::json::parse_or_error(&request)?;
            let rendered = server::request::render_chat_request(&ChatFile::of(files.gguf()), &body)?;
            write_out(&rendered.text);
            return Ok(0);
        }
        if args.len() < 4 || args.len() % 2 != 0 {
            return usage();
        }
        let files = open_files(&args[1])?;
        let messages: Vec<Message> = args[2..]
            .chunks_exact(2)
            .map(|pair| Message {
                role: pair[0].as_bytes(),
                content: pair[1].as_bytes(),
                ..Message::default()
            })
            .collect();
        let text = chat::render_file(&ChatFile::of(files.gguf()), &messages, chat::Options::default())?;
        write_out(&text);
        return Ok(0);
    }

    if command == "tokenize" {
        if args.len() < 3 {
            return usage();
        }
        let mut parse_special = true;
        let mut batch_path = String::new();
        let mut text = String::new();
        let mut have_input = false;
        let mut i = 2;
        while i < args.len() {
            if args[i] == "--no-special" {
                parse_special = false;
            } else if args[i] == "--batch" && i + 1 < args.len() && !have_input {
                i += 1;
                batch_path = args[i].clone();
                have_input = true;
            } else if !have_input {
                text = args[i].clone();
                have_input = true;
            } else {
                return usage();
            }
            i += 1;
        }
        if !have_input {
            return usage();
        }
        return cmd_tokenize(&args[1], parse_special, &batch_path, &text);
    }

    if command == "encode" {
        return cmd_encode(args, metal);
    }

    if command == "agent" {
        if args.len() < 2 {
            cio::write_err(crate::agent::USAGE.as_bytes());
            return Ok(2);
        }
        return crate::agent::main(&args[1..], metal);
    }

    if command == "perplexity" {
        if args.len() < 4 || args[2] != "-f" {
            return usage();
        }
        let mut threads = hardware_concurrency();
        let mut gpu = false;
        let mut i = 4;
        while i < args.len() {
            if args[i] == "-t" && i + 1 < args.len() {
                i += 1;
                threads = parse_unsigned("-t", &args[i], usize::MAX as u64)? as usize;
            } else if args[i] == "--gpu" {
                gpu = true;
            } else {
                return usage();
            }
            i += 1;
        }
        let text = read_text_file(&args[3])?;
        return cmd_perplexity(&args[1], &text, threads, gpu, metal);
    }

    if command == "generate" {
        if args.len() < 2 {
            return usage();
        }
        let mut o = GenerateOptions {
            model_path: args[1].clone(),
            kv: KvChoice::Auto,
            prompt: Vec::new(),
            max_tokens: 128,
            chat: false,
            think: true,
            think_requested: false,
            print_ids: false,
            stop_at_end: true,
            logits_path: String::new(),
            threads: hardware_concurrency(),
            gpu: false,
            warmup: false,
            draft: String::new(),
            draft_tokens: 0,
            sampler: SamplerConfig::default(),
            mmproj: String::new(),
            media: Vec::new(),
        };
        let mut have_prompt = false;
        let mut i = 2;
        while i < args.len() {
            let flag = args[i].as_str();
            let has_value = i + 1 < args.len();
            match flag {
                "--chat" => o.chat = true,
                "--no-think" => o.think = false,
                "--think" => o.think_requested = true,
                "--ids" => o.print_ids = true,
                "--no-stop" => o.stop_at_end = false,
                "--gpu" => o.gpu = true,
                "--warmup" => o.warmup = true,
                _ if !has_value => return usage(),
                "-p" | "-f" | "-n" | "-t" | "--temp" | "--top-k" | "--top-p" | "--seed" | "--dump-logits"
                | "--draft" | "--draft-tokens" | "--mmproj" | "--image" | "--audio" | "--kv" => {
                    i += 1;
                    let value = args[i].as_str();
                    match flag {
                        "-p" => {
                            o.prompt = value.as_bytes().to_vec();
                            have_prompt = true;
                        }
                        "-f" => {
                            o.prompt = read_text_file(value)?;
                            have_prompt = true;
                        }
                        "-n" => o.max_tokens = parse_unsigned(flag, value, usize::MAX as u64)? as usize,
                        "-t" => o.threads = parse_unsigned(flag, value, usize::MAX as u64)? as usize,
                        "--temp" => o.sampler.temperature = parse_float(flag, value)?,
                        "--top-k" => o.sampler.top_k = parse_unsigned(flag, value, u32::MAX as u64)? as u32,
                        "--top-p" => o.sampler.top_p = parse_float(flag, value)?,
                        "--seed" => o.sampler.seed = parse_unsigned(flag, value, u64::MAX)?,
                        "--dump-logits" => o.logits_path = value.to_string(),
                        "--draft" => o.draft = value.to_string(),
                        "--kv" => o.kv = KvChoice::parse(value).or_else(fail)?,
                        "--mmproj" => o.mmproj = value.to_string(),
                        "--image" => o.media.push((multimodal::Kind::Image, value.to_string())),
                        "--audio" => o.media.push((multimodal::Kind::Audio, value.to_string())),
                        _ => o.draft_tokens = parse_unsigned(flag, value, usize::MAX as u64)? as usize,
                    }
                }
                _ => return usage(),
            }
            i += 1;
        }
        if !have_prompt {
            return usage();
        }
        return cmd_generate(&o, metal);
    }

    usage()
}

/// The program: runs `args` (without the program name) and returns the exit
/// status, printing "error: <message>" for a failure as the C++ main did.
pub fn main(args: Vec<String>, metal: Option<MetalBackend>) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&args, metal)));
    let message = match result {
        Ok(Ok(code)) => return code,
        Ok(Err(message)) => message,
        Err(panic) => {
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".to_string());
            format!("internal error (Rust panic: {what})").into_bytes()
        }
    };
    // As fprintf(stderr, "error: %s\n", e.what()): the message up to a NUL.
    let end = message.iter().position(|&b| b == 0).unwrap_or(message.len());
    let mut line = b"error: ".to_vec();
    line.extend_from_slice(&message[..end]);
    line.push(b'\n');
    cio::write_err(&line);
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(r: Result<impl std::fmt::Debug>) -> String {
        String::from_utf8(r.unwrap_err()).unwrap()
    }

    // As libc++'s std::stoul and std::stoi: a prefix parses, leading space and a sign are taken.
    #[test]
    fn stoul_and_stoi_as_libcxx() {
        assert_eq!(stoul("12x").unwrap(), 12);
        assert_eq!(stoul(" 7").unwrap(), 7);
        assert_eq!(stoul("-1").unwrap(), usize::MAX);
        assert_eq!(text(stoul("abc")), "stoul: no conversion");
        assert_eq!(text(stoul("")), "stoul: no conversion");
        assert_eq!(text(stoul("99999999999999999999999")), "stoul: out of range");
        assert_eq!(stoi("8080").unwrap(), 8080);
        assert_eq!(text(stoi("x")), "stoi: no conversion");
        assert_eq!(text(stoi("99999999999")), "stoi: out of range");
    }

    // As the C++ parse_number: the whole text, no sign, within the type.
    #[test]
    fn numbers_as_parse_number() {
        assert_eq!(parse_unsigned("-n", "64", u64::MAX).unwrap(), 64);
        assert_eq!(parse_unsigned("-n", " 2", u64::MAX).unwrap(), 2);
        assert_eq!(text(parse_unsigned("-n", "-1", u64::MAX)), "invalid value '-1' for -n");
        assert_eq!(text(parse_unsigned("-n", "1x", u64::MAX)), "invalid value '1x' for -n");
        assert_eq!(text(parse_unsigned("-n", "", u64::MAX)), "invalid value '' for -n");
        assert!(parse_unsigned("--top-k", "4294967295", u32::MAX as u64).is_ok());
        assert!(parse_unsigned("--top-k", "4294967296", u32::MAX as u64).is_err());
        assert!(parse_unsigned("--seed", "18446744073709551616", u64::MAX).is_err());
        assert_eq!(parse_float("--temp", "0.7").unwrap(), 0.7f32);
        assert_eq!(
            text(parse_float("--temp", "1e-400")),
            "invalid value '1e-400' for --temp"
        );
        assert!(parse_float("--temp", "0.7 ").is_err());
    }
}
