//! `brisk agent`: a coding agent in the process. The model, prompted with
//! the project's tools in its own chat format, reads, edits and tests code in
//! a project directory: each turn it either calls tools (their results are
//! appended and it goes on) or answers, which ends the task (or, at a
//! terminal, waits for the user's next message).
//!
//! The session's cache is kept between steps, so a step evaluates only the
//! new tokens (`convo`); the tools are in `tools`; the splitting of the
//! model's output into reasoning, answer and calls, and the parsing of the
//! calls, are the server's (`server::generate`).

pub mod convo;
pub mod input;
pub mod regex;
pub mod sandbox;
pub mod tools;

use std::cell::{Cell, RefCell};
use std::io::{IsTerminal, Write};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use brisk_engine::engine::Engine;
use brisk_engine::sampler::{Sampler, SamplerConfig};
use brisk_engine::speculative::Speculator;

use crate::chat::json::{self, Json};
use crate::chat::{self, ChatFile, Format};
use crate::cli::{self, hardware_concurrency, open_files, parse_float, parse_unsigned, session_for};
use crate::gguf::{Gguf, Value};
use crate::memory::{KvChoice, resolve_kv};
use crate::metal::MetalBackend;
use crate::model;
use crate::server::generate::{Fed, Generated, Splitter, tool_calls_of};
use crate::server::request::Request;
use crate::tokenizer::{Token, Tokenizer};
use convo::{Call, Kv, Msg, Renderer};
use input::{Prompted, Signal};
use tools::{Approval, Tools};

type Result<T> = cli::Result<T>;

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(message.into().into_bytes())
}

pub const USAGE: &str = "usage: brisk agent <model.gguf> [options] [<task> | -f <task-file>]
  a coding agent: the model reads, edits and tests the code in a project directory with tools
  (read_file, list_dir, grep, edit_file, write_file, run); at a terminal, the task may be left out
  (the first message is asked for) and further messages follow (/help: the keys; an empty line,
  /exit or Ctrl-D ends the conversation; Ctrl-C stops the model or a command)

options:
  --dir <project>       the project directory (default: the current one); paths cannot leave it
  --gpu                 run on the Metal GPU
  -t <threads>          CPU threads (default: all cores)
  --ctx <tokens>        the context (default 32768, at most the model's)
  --kv <auto|f16|q8>    the GPU's K/V cache (q8: llama.cpp's q8_0, half the memory; Qwen4 and
                        Inkling 2); auto (default) takes q8 only when f16 would not fit
  --yes                 run the model's commands without asking
  --allow <prefix>      run commands starting with <prefix> without asking (repeatable;
                        not commands that chain or redirect: ; & | < > ` $ ( ))
  --sandbox <on|off>    confine commands (default on): they write only in the project and a
                        private TMPDIR, and have no network (macOS: sandbox-exec; Linux:
                        Landlock, network blocking from Linux 6.7)
  --net                 let sandboxed commands use the network (installs, downloads)
  --writable <dir>      let sandboxed commands write in <dir> too (repeatable; e.g. ~/.cargo)
  --max-steps <n>       model turns per user message (default 50)
  --effort <level>      reasoning effort (Qwen4: xhigh, high, low, off; Inkling: none, minimal,
                        low, medium, high, xhigh, max; Gemma 4: on, off; Muse Glimmer: low,
                        medium, high, xhigh); default the template's (high; Gemma 4: off;
                        Muse Glimmer: xhigh)
  --temp, --top-k, --top-p, --seed   sampling (defaults: the model's published ones)
  --draft <model|lookup|none> speculative decoding; output keeps its distribution (default:
                        a Qwen4 model's mtp-*.gguf beside it, if it fits in memory)
  --draft-tokens <k>    guesses per round
  --log <file.jsonl>    a transcript: messages, tool calls, results, timings
  -v                    a line of statistics per step
";

/// A prompt is evaluated in batches of at most this many tokens, so Ctrl-C can stop it between them.
const PREFILL_BATCH: usize = 512;
/// What the next user message starts with after an interrupted turn.
const INTERRUPTED_NOTE: &str = "[The user interrupted your previous turn with Ctrl-C.]\n\n";
/// The result of a call the user's interrupt kept from running.
const NOT_RUN: &str = "error: not run: the user interrupted the turn (Ctrl-C) before this call ran";

/// The most tokens one turn of the model may take.
const TURN_TOKENS: usize = 16384;
/// Tokens of reasoning in a turn after which the reasoning is closed for the
/// model (`BUDGET_NOTE` and the block's end tag in its own turn), so the turn's
/// last TURN_TOKENS - REASONING_BUDGET tokens are left for acting: a model that
/// deliberated through a whole turn ended the run without writing anything
/// (Qwen's "thinking budget": close the block, let the model go on).
const REASONING_BUDGET: usize = 12288;
/// A turn whose call blocks all failed to parse gets MALFORMED_NOTE as the user's
/// message (at most this many turns in a row) instead of ending as an answer.
const MALFORMED_RETRIES: usize = 3;
const MALFORMED_NOTE: &str = "Your tool call could not be parsed, so it was not run. Write the call again in exactly \
     the format the tool definitions use, with every required argument and every string closed.";
const BUDGET_NOTE: &[u8] = b"\n\nI have thought about this long enough. Now I act on what I have worked out so far.\n";
/// A step needs at least this much room left in the context to start.
const RESERVE: usize = 512;
const DEFAULT_CONTEXT: usize = 32768;

const SYSTEM_PROMPT: &str = "You are a coding agent working in a software project on the user's computer. \
The project's files are in the current directory (the project root); use paths relative to it. \
Use the tools to look at the code (list_dir, grep, read_file), to change it (edit_file for changes to an \
existing file, write_file for a new file or a complete rewrite) and to run commands such as tests or builds \
(run, with /bin/sh in the project root). \
Look before you change anything, keep changes small and focused on the task, follow the code's existing style, \
and after changing code run the project's tests when it has them. Do not ask the user questions while working. \
When the task is done, or cannot be done, stop calling tools and reply with a short summary of what you changed \
and the result.";

struct Options {
    model: String,
    dir: String,
    gpu: bool,
    threads: usize,
    ctx: usize,
    /// --kv: the GPU's K/V cache type.
    kv: KvChoice,
    yes: bool,
    allow: Vec<String>,
    /// --sandbox (on by default), --net, --writable.
    sandbox: bool,
    net: bool,
    writable: Vec<String>,
    max_steps: usize,
    effort: Vec<u8>,
    temp: Option<f32>,
    top_k: Option<u32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    draft: String,
    draft_tokens: usize,
    log: String,
    verbose: bool,
    /// None: ask for it (at a terminal).
    task: Option<Vec<u8>>,
}

fn parse_args(args: &[String]) -> Result<Options> {
    if args.is_empty() {
        return fail(USAGE);
    }
    let mut o = Options {
        model: args[0].clone(),
        dir: ".".to_string(),
        gpu: false,
        threads: hardware_concurrency(),
        ctx: 0,
        kv: KvChoice::Auto,
        yes: false,
        allow: Vec::new(),
        sandbox: true,
        net: false,
        writable: Vec::new(),
        max_steps: 50,
        effort: Vec::new(),
        temp: None,
        top_k: None,
        top_p: None,
        seed: None,
        draft: String::new(),
        draft_tokens: 0,
        log: String::new(),
        verbose: false,
        task: None,
    };
    let mut have_task = false;
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--gpu" => o.gpu = true,
            "--yes" | "-y" => o.yes = true,
            "--net" => o.net = true,
            "-v" | "--verbose" => o.verbose = true,
            "--dir" | "-t" | "--ctx" | "--kv" | "--allow" | "--max-steps" | "--effort" | "--temp" | "--top-k"
            | "--top-p" | "--seed" | "--draft" | "--draft-tokens" | "--log" | "-f" | "--sandbox" | "--writable" => {
                let Some(value) = args.get(i + 1) else {
                    return fail(format!("{flag} needs a value"));
                };
                i += 1;
                let n = |max: u64| parse_unsigned(flag, value, max);
                match flag {
                    "--dir" => o.dir = value.clone(),
                    "-t" => o.threads = n(4096)? as usize,
                    "--ctx" => o.ctx = n(1 << 24)? as usize,
                    "--kv" => o.kv = KvChoice::parse(value).or_else(fail)?,
                    "--allow" => o.allow.push(value.clone()),
                    "--sandbox" => {
                        o.sandbox = match value.as_str() {
                            "on" => true,
                            "off" => false,
                            _ => return fail(format!("--sandbox takes on or off, not '{value}'")),
                        }
                    }
                    "--writable" => o.writable.push(value.clone()),
                    "--max-steps" => o.max_steps = n(1_000_000)? as usize,
                    "--effort" => o.effort = value.as_bytes().to_vec(),
                    "--temp" => o.temp = Some(parse_float(flag, value)?),
                    "--top-k" => o.top_k = Some(n(u32::MAX as u64)? as u32),
                    "--top-p" => o.top_p = Some(parse_float(flag, value)?),
                    "--seed" => o.seed = Some(n(u64::MAX)?),
                    "--draft" => o.draft = value.clone(),
                    "--draft-tokens" => o.draft_tokens = n(63)? as usize,
                    "--log" => o.log = value.clone(),
                    _ => {
                        if have_task {
                            return fail("give the task once (an argument or -f)");
                        }
                        o.task = Some(cli::read_text_file(value)?);
                        have_task = true;
                    }
                }
            }
            _ if flag.starts_with('-') && flag.len() > 1 => return fail(format!("unknown option {flag}\n{USAGE}")),
            _ => {
                if have_task {
                    return fail("give the task once (an argument or -f; quote it)");
                }
                o.task = Some(flag.as_bytes().to_vec());
                have_task = true;
            }
        }
        i += 1;
    }
    if o.task.as_ref().is_some_and(|t| t.iter().all(u8::is_ascii_whitespace)) {
        return fail(format!("no task given\n{USAGE}"));
    }
    if o.max_steps == 0 {
        return fail("--max-steps must be at least 1");
    }
    Ok(o)
}

/// A number from the file's metadata, whatever its type.
fn metadata_f64(file: &Gguf, key: &str) -> Option<f64> {
    Some(match file.get(key)? {
        Value::F32(v) => v as f64,
        Value::F64(v) => v,
        Value::U8(v) => v as f64,
        Value::I8(v) => v as f64,
        Value::U16(v) => v as f64,
        Value::I16(v) => v as f64,
        Value::U32(v) => v as f64,
        Value::I32(v) => v as f64,
        Value::U64(v) => v as f64,
        Value::I64(v) => v as f64,
        _ => return None,
    })
}

/// The sampling defaults: the model's published ones, which GGUF files carry as
/// `general.sampling.*` (from the publisher's generation_config.json); Qwen4 with
/// its reasoning off: the model card's non-thinking settings. Where the file has
/// none: temperature 0.7, top-k 20, top-p 0.95 (the server's defaults).
pub fn default_sampling(file: &Gguf, format: Format, effort: &[u8]) -> (SamplerConfig, &'static str) {
    let mut c = SamplerConfig {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.95,
        seed: 0,
    };
    if format == Format::Qwen4 && matches!(chat::qwen4_effort(effort), b"off") {
        c.temperature = 0.7;
        c.top_p = 0.8;
        c.top_k = 20;
        return (c, "Qwen4's model card, non-thinking mode");
    }
    let temp = metadata_f64(file, "general.sampling.temp");
    if let Some(t) = temp {
        c.temperature = t as f32;
        // what the file does not give is not truncated (the generation config's default)
        c.top_k = metadata_f64(file, "general.sampling.top_k").map_or(0, |k| k.clamp(0.0, u32::MAX as f64) as u32);
        c.top_p = metadata_f64(file, "general.sampling.top_p").map_or(1.0, |p| p as f32);
        return (
            c,
            "the model file's general.sampling (the publisher's generation config)",
        );
    }
    if format == Format::Glimmer {
        c.temperature = 1.0;
        c.top_p = 0.95;
        c.top_k = 64;
        return (c, "Muse Glimmer's model card");
    }
    (c, "brisk's defaults (the file publishes none)")
}

// ---- display ----

/// What the user sees: the answer streamed, reasoning dimmed (a terminal) or
/// between <think> tags, each call and a short summary of its result.
struct Display {
    color: bool,
    quiet: bool,
    thinking: bool,
    /// Something was printed on the current line.
    open_line: bool,
}

impl Display {
    fn piece(&mut self, text: &[u8], reasoning: bool) {
        if self.quiet || text.is_empty() {
            return;
        }
        let mut out = std::io::stdout().lock();
        if reasoning != self.thinking {
            let mark: &[u8] = match (reasoning, self.color) {
                (true, true) => b"\x1b[2m",
                (true, false) => b"<think>\n",
                (false, true) => b"\x1b[0m\n",
                (false, false) => b"\n</think>\n",
            };
            let _ = out.write_all(mark);
            self.thinking = reasoning;
        }
        let _ = out.write_all(text);
        let _ = out.flush();
        self.open_line = !text.ends_with(b"\n");
    }

    fn end_turn(&mut self) {
        if self.quiet {
            return;
        }
        self.piece(b"", false);
        if self.thinking {
            self.thinking = false;
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(if self.color { b"\x1b[0m" } else { b"\n</think>" });
            self.open_line = true;
        }
        if self.open_line {
            println!();
            self.open_line = false;
        }
    }

    fn status(&mut self, line: &str) {
        if self.quiet {
            return;
        }
        let mut err = std::io::stderr().lock();
        if self.color {
            let _ = writeln!(err, "\x1b[36m{line}\x1b[0m");
        } else {
            let _ = writeln!(err, "{line}");
        }
    }
}

/// A call's arguments in a few words.
fn call_brief(name: &[u8], arguments: &[u8]) -> String {
    let args = json::parse(arguments);
    let get = |k: &str| -> Option<String> {
        match args.as_ref()?.get(k)? {
            Json::Str(s) => Some(String::from_utf8_lossy(s).into_owned()),
            other => json::dump(other).ok().map(|b| String::from_utf8_lossy(&b).into_owned()),
        }
    };
    let name = String::from_utf8_lossy(name);
    let mut detail = match name.as_ref() {
        "run" => get("command").map(|c| format!("$ {c}")),
        "grep" => get("pattern").map(|p| format!("/{p}/ {}", get("path").unwrap_or_default())),
        "read_file" => get("file_path")
            .or_else(|| get("file"))
            .or_else(|| get("path"))
            .map(|p| match (get("start_line"), get("end_line")) {
                (None, None) => p,
                (s, e) => format!("{p}:{}-{}", s.unwrap_or_default(), e.unwrap_or_default()),
            }),
        _ => get("file_path").or_else(|| get("file")).or_else(|| get("path")),
    }
    .unwrap_or_default();
    if detail.len() > 160 {
        let mut cut = 157;
        while !detail.is_char_boundary(cut) {
            cut -= 1;
        }
        detail.truncate(cut);
        detail.push_str("...");
    }
    format!("{name} {}", detail.replace('\n', " "))
}

// ---- the transcript ----

struct Log {
    file: Option<std::fs::File>,
    start: Instant,
}

fn text(b: &[u8]) -> Json {
    Json::Str(String::from_utf8_lossy(b).into_owned().into_bytes())
}

fn obj(entries: Vec<(&str, Json)>) -> Json {
    Json::Object(entries.into_iter().map(|(k, v)| (k.as_bytes().to_vec(), v)).collect())
}

fn num(v: f64) -> Json {
    Json::Float((v * 1000.0).round() / 1000.0)
}

fn count(v: usize) -> Json {
    Json::UInt(v as u64)
}

impl Log {
    fn write(&mut self, kind: &str, mut fields: Vec<(&str, Json)>) {
        let Some(f) = self.file.as_mut() else {
            return;
        };
        fields.insert(0, ("type", text(kind.as_bytes())));
        fields.insert(1, ("t", num(self.start.elapsed().as_secs_f64())));
        if let Ok(mut line) = json::dump(&obj(fields)) {
            line.push(b'\n');
            let _ = f.write_all(&line);
        }
    }

    fn message(&mut self, m: &Msg) {
        if self.file.is_none() {
            return;
        }
        let mut fields = vec![("role", text(m.role.as_bytes())), ("content", text(&m.content))];
        if !m.reasoning.is_empty() {
            fields.push(("reasoning", text(&m.reasoning)));
        }
        if !m.calls.is_empty() {
            let calls = m
                .calls
                .iter()
                .map(|c| {
                    obj(vec![
                        ("id", text(&c.id)),
                        ("name", text(&c.name)),
                        ("arguments", text(&c.arguments)),
                    ])
                })
                .collect();
            fields.push(("tool_calls", Json::Array(calls)));
        }
        if !m.tool_call_id.is_empty() {
            fields.push(("tool_call_id", text(&m.tool_call_id)));
        }
        self.write("message", fields);
    }
}

// ---- the loop ----

/// Totals of a conversation.
#[derive(Clone, Debug, Default)]
pub struct Totals {
    pub steps: usize,
    /// Prompt tokens evaluated (new ones, and any re-evaluated), and the time.
    pub prompt_tokens: usize,
    pub prompt_seconds: f64,
    /// Generated tokens and the time.
    pub generated: usize,
    pub gen_seconds: f64,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub tool_seconds: f64,
    /// Tokens of the model's turns that differ from the template's rendering (kept).
    pub deviation: usize,
    /// Steps that re-synchronised the cache to a full render (and the tokens that cost).
    pub resyncs: usize,
    pub resync_tokens: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Why it stopped: done, max-steps, context-full, turn-limit.
    pub end: &'static str,
}

/// Where the agent looks for an interrupt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    /// Before each batch of a prompt.
    Prefill,
    /// Before each token (each round, drafting).
    Token,
    /// While a command runs, and after each call.
    Tool,
}

/// Ctrl-C, as the agent sees it (`input`'s flag; a script in the tests).
pub trait Interrupt {
    fn check(&self, at: Point) -> Signal;
    /// The interrupt was handled.
    fn clear(&self) {}
}

/// No interrupts (no terminal).
pub struct Never;

impl Interrupt for Never {
    fn check(&self, _: Point) -> Signal {
        Signal::None
    }
}

/// The SIGINT flag.
pub struct CtrlC;

impl Interrupt for CtrlC {
    fn check(&self, _: Point) -> Signal {
        input::signal()
    }
    fn clear(&self) {
        input::clear()
    }
}

pub use crate::draft::Draft;

/// The agent over a session.
pub struct Agent<'a> {
    pub session: &'a mut dyn Engine,
    pub tokenizer: &'a Tokenizer,
    pub renderer: Renderer<'a>,
    pub tools: Tools,
    pub sampler: SamplerConfig,
    pub draft: Option<Draft>,
    pub context: usize,
    pub max_steps: usize,
    pub verbose: bool,
    pub kv: Kv,
    pub msgs: Vec<Msg>,
    pub totals: Totals,
    display: Display,
    log: Log,
    /// The cached tokens the drafter has observed.
    drafter_seen: usize,
    /// One generator for the whole conversation (unsorted: untruncated sampling, as
    /// Inkling's published setting, skips sorting the vocabulary).
    token_sampler: Sampler,
    pub interrupt: Rc<dyn Interrupt + 'a>,
    /// The last turn was interrupted: the next user message says so.
    note: bool,
}

/// The model's turn as it came out.
struct Turn {
    generated: Generated,
    /// The turn ran out of room (the turn's limit or the context).
    cut: bool,
    /// Ctrl-C stopped it (Signal::None: it ended).
    interrupted: Signal,
    /// It stopped inside a call (whose text is then incomplete).
    in_call: bool,
}

/// How a prompt's evaluation ended.
enum Prefilled {
    Logits(Vec<f32>),
    /// The context cannot hold the conversation and an answer.
    Full,
    Interrupted(Signal),
}

fn engine_error(e: brisk_engine::Error) -> Vec<u8> {
    e.0.into_bytes()
}

/// A call's function name, from its block (Qwen's XML, or JSON), so that calls of tools
/// the agent does not have still parse (and get an error back rather than ending the turn).
fn call_name(c: &[u8]) -> Option<Vec<u8>> {
    if let Some(rest) = c.strip_prefix(b"<function=") {
        let end = rest.iter().position(|&b| b == b'>')?;
        return Some(rest[..end].to_vec());
    }
    if let Some(rest) = c.strip_prefix(b"call:") {
        let end = rest.iter().position(|&b| b == b'{').unwrap_or(rest.len());
        return Some(rest[..end].to_vec());
    }
    match json::parse(c)?.get("name")? {
        Json::Str(s) => Some(s.clone()),
        _ => None,
    }
}

impl<'a> Agent<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session: &'a mut dyn Engine,
        tokenizer: &'a Tokenizer,
        renderer: Renderer<'a>,
        tools: Tools,
        sampler: SamplerConfig,
        draft: Option<Draft>,
        context: usize,
        max_steps: usize,
        quiet: bool,
        log_file: Option<std::fs::File>,
    ) -> Agent<'a> {
        let color = !quiet && std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
        let mut msgs = vec![Msg::new("system", SYSTEM_PROMPT)];
        msgs[0]
            .content
            .extend_from_slice(format!(" The operating system is {}.", std::env::consts::OS).as_bytes());
        Agent {
            session,
            tokenizer,
            renderer,
            tools,
            sampler,
            draft,
            context,
            max_steps,
            verbose: false,
            kv: Kv::default(),
            msgs,
            totals: Totals::default(),
            display: Display {
                color,
                quiet,
                thinking: false,
                open_line: false,
            },
            log: Log {
                file: log_file,
                start: Instant::now(),
            },
            drafter_seen: 0,
            token_sampler: Sampler::unsorted(sampler),
            interrupt: Rc::new(Never),
            note: false,
        }
    }

    fn log_start(&mut self, model: &str, draft: &str, sampling_source: &str) {
        let s = self.sampler;
        let fields = vec![
            ("model", text(model.as_bytes())),
            ("format", text(format!("{:?}", self.renderer.format).as_bytes())),
            ("dir", text(self.tools.root().to_string_lossy().as_bytes())),
            ("context", count(self.context)),
            ("effort", text(&self.renderer.effort)),
            ("temperature", num(s.temperature as f64)),
            ("top_k", count(s.top_k as usize)),
            ("top_p", num(s.top_p as f64)),
            ("seed", Json::UInt(s.seed)),
            ("sampling_source", text(sampling_source.as_bytes())),
            ("draft", text(draft.as_bytes())),
            ("system", text(&self.msgs[0].content)),
        ];
        self.log.write("start", fields);
    }

    /// Evaluates what the conversation adds since the session's last turn (in batches,
    /// stopping between them at Ctrl-C) and returns the logits for the model's next token.
    fn prefill(&mut self) -> Result<Prefilled> {
        let plan = self.kv.plan(&mut self.renderer, &self.msgs)?;
        if plan.keep + plan.append.len() + RESERVE > self.context {
            self.display.status(&format!(
                "context full: the conversation needs {} tokens and {} more for an answer; the context holds {} \
                 (--ctx; this version does not trim or summarise)",
                plan.keep + plan.append.len(),
                RESERVE,
                self.context
            ));
            return Ok(Prefilled::Full);
        }
        let start = Instant::now();
        if self.kv.cached.len() > plan.keep {
            self.session.rollback(plan.keep).map_err(engine_error)?;
            if let Some(d) = self.draft.as_mut() {
                // The drafter forgets what was dropped (a prediction head: follows the target).
                self.drafter_seen = self.drafter_seen.min(plan.keep);
                d.drafter
                    .truncate(&*self.session, self.drafter_seen)
                    .map_err(engine_error)?;
            }
        }
        // A recurrent model may only be able to restart: what it lost is evaluated again.
        let at = self.session.position().min(plan.keep);
        let mut tokens: Vec<Token> = self.kv.cached[at..plan.keep].to_vec();
        tokens.extend_from_slice(&plan.append);
        let mut logits = Vec::new();
        let mut done = 0;
        while done < tokens.len() {
            let signal = self.interrupt.check(Point::Prefill);
            if signal != Signal::None {
                // What the session holds: the plan's tokens up to here.
                let mut held = self.kv.cached[..plan.keep].to_vec();
                held.extend_from_slice(&plan.append);
                held.truncate(self.session.position());
                self.kv.reset(held);
                self.totals.prompt_tokens += done;
                self.totals.prompt_seconds += start.elapsed().as_secs_f64();
                self.log.write(
                    "prefill",
                    vec![
                        ("evaluated", count(done)),
                        ("kept", count(plan.keep)),
                        ("seconds", num(start.elapsed().as_secs_f64())),
                        ("interrupted", Json::Bool(true)),
                    ],
                );
                return Ok(Prefilled::Interrupted(signal));
            }
            let end = (done + PREFILL_BATCH).min(tokens.len());
            logits = self.session.eval(&tokens[done..end]).map_err(engine_error)?.to_vec();
            done = end;
        }
        let seconds = start.elapsed().as_secs_f64();
        if plan.resynced {
            self.totals.resyncs += 1;
            self.totals.resync_tokens += tokens.len();
        }
        self.totals.deviation += plan.deviation;
        self.totals.prompt_tokens += tokens.len();
        self.totals.prompt_seconds += seconds;
        if self.verbose {
            self.display.status(&format!(
                "  [prefill: {} tokens in {:.2} s ({:.0}/s), {} kept{}{}]",
                tokens.len(),
                seconds,
                tokens.len() as f64 / seconds.max(1e-9),
                plan.keep,
                if plan.resynced {
                    ", re-synchronised to a full render"
                } else {
                    ""
                },
                if plan.deviation > 0 {
                    format!(
                        ", {} tokens of the last turn kept as written (the template renders them otherwise)",
                        plan.deviation
                    )
                } else {
                    String::new()
                }
            ));
        }
        self.log.write(
            "prefill",
            vec![
                ("evaluated", count(tokens.len())),
                ("kept", count(plan.keep)),
                ("seconds", num(seconds)),
                ("resynced", Json::Bool(plan.resynced)),
                ("deviation", count(plan.deviation)),
            ],
        );
        self.kv.applied(&plan);
        let message = self.msgs.len();
        self.kv.start_turn(plan.rendered, message);
        Ok(Prefilled::Logits(logits))
    }

    /// The model's turn: tokens sampled (or drafted and verified) until it ends its turn.
    fn generate(&mut self, mut logits: Vec<f32>) -> Result<Turn> {
        let start = Instant::now();
        let tokenizer = self.tokenizer;
        // The prompt's end, as text: whether the turn starts inside a reasoning block.
        let mut tail = Vec::new();
        for &t in &self.kv.cached[self.kv.cached.len().saturating_sub(4)..] {
            tail.extend_from_slice(tokenizer.piece(t).unwrap_or(b""));
        }
        let reasoning_open = crate::server::generate::open_reasoning(&tail);
        let stop_strings: Vec<Vec<u8>> = Vec::new();
        let hold = self.renderer.format == Format::Llama3;
        let mut split = Splitter::new(true, reasoning_open, true, hold, &stop_strings);
        let mut g = Generated {
            text: Vec::new(),
            reasoning: Vec::new(),
            calls: Vec::new(),
            tokens: 0,
            finish_reason: "stop",
            reused: 0,
            prompt_seconds: 0.0,
            gen_seconds: 0.0,
            drafted: 0,
            accepted: 0,
        };
        let limit = TURN_TOKENS.min(self.context.saturating_sub(self.session.position() + 1));
        let display = &mut self.display;
        let mut emit = |piece: &[u8], reasoning: bool| {
            display.piece(piece, reasoning);
            true
        };
        let turn_start = self.kv.cached.len();
        let mut produced: Vec<Token> = Vec::new();
        let mut cut = false;
        let mut interrupted = Signal::None;
        let interrupt = Rc::clone(&self.interrupt);
        // Inside a reasoning block: its end tag (as the splitter last saw it).
        let reasoning_end: Cell<Option<&'static [u8]>> = Cell::new(None);
        // The reasoning closed for the model once (REASONING_BUDGET).
        let mut budget_spent = false;
        let budget_note = |end: &[u8]| {
            let mut t = tokenizer.encode(BUDGET_NOTE, false);
            t.extend(tokenizer.encode(end, true));
            t
        };
        // Feeds a token: false when the turn is over (its end token is not kept). An
        // `injected` token (the budget's note) is the agent's: never the turn's end.
        let mut take = |t: Token, g: &mut Generated, produced: &mut Vec<Token>, injected: bool| -> Result<bool> {
            if !injected && tokenizer.is_end_of_generation(t) {
                return Ok(false);
            }
            let piece = tokenizer
                .piece(t)
                .ok_or_else(|| b"tokenizer: invalid token id".to_vec())?;
            if !injected && split.ends_turn(g, piece) {
                return Ok(false);
            }
            g.tokens += 1;
            produced.push(t);
            let _ = split.feed(g, piece, tokenizer.is_control(t), &mut emit) == Fed::Go;
            reasoning_end.set(split.reasoning_end());
            Ok(true)
        };
        match self.draft.as_mut() {
            None => {
                let sampler = &mut self.token_sampler;
                loop {
                    if produced.len() >= limit {
                        cut = true;
                        break;
                    }
                    if !budget_spent && produced.len() >= REASONING_BUDGET {
                        if let Some(end) = reasoning_end.get() {
                            budget_spent = true;
                            let note = budget_note(end);
                            for &t in &note {
                                take(t, &mut g, &mut produced, true)?;
                            }
                            logits = self.session.eval(&note).map_err(engine_error)?.to_vec();
                            continue;
                        }
                    }
                    interrupted = interrupt.check(Point::Token);
                    if interrupted != Signal::None {
                        break;
                    }
                    let next = sampler.sample(&logits);
                    if !take(next, &mut g, &mut produced, false)? {
                        break;
                    }
                    logits = self.session.eval(&[next]).map_err(engine_error)?.to_vec();
                }
            }
            Some(d) => {
                let mut first = self.token_sampler.sample(&logits);
                interrupted = interrupt.check(Point::Token);
                // The drafter sees what the session evaluated since its last turn (a prediction
                // head: only the first prompt, to know it has started; it follows every batch itself).
                let seen = self.drafter_seen.min(turn_start);
                if d.head && self.drafter_seen > 0 {
                    d.drafter.observe(&*self.session, &[]).map_err(engine_error)?;
                } else {
                    d.drafter
                        .observe(&*self.session, &self.kv.cached[seen..])
                        .map_err(engine_error)?;
                }
                let mut go = interrupted == Signal::None && take(first, &mut g, &mut produced, false)?;
                loop {
                    // The reasoning end tag, when the turn stopped for the budget.
                    let mut close: Option<&'static [u8]> = None;
                    if go {
                        d.drafter.observe(&*self.session, &[first]).map_err(engine_error)?;
                        let mut speculator = Speculator::new(
                            &mut *self.session,
                            &mut *d.drafter,
                            &mut self.token_sampler,
                            first,
                            d.tokens,
                            d.back_off,
                        )
                        .limit(self.context);
                        'turn: loop {
                            if produced.len() >= limit {
                                cut = true;
                                break;
                            }
                            if !budget_spent && produced.len() >= REASONING_BUDGET {
                                close = reasoning_end.get();
                                if close.is_some() {
                                    break;
                                }
                            }
                            interrupted = interrupt.check(Point::Token);
                            if interrupted != Signal::None {
                                break;
                            }
                            for t in speculator.step().map_err(engine_error)? {
                                if !take(t, &mut g, &mut produced, false)? {
                                    break 'turn;
                                }
                            }
                        }
                        let st = *speculator.stats();
                        self.totals.drafted += st.drafted;
                        self.totals.accepted += st.accepted;
                    }
                    // The session holds the turn's tokens up to its carry, or guesses past its end
                    // (or, interrupted, every token produced but the carry): it is brought to exactly
                    // the tokens produced.
                    let pos = self.session.position();
                    let want = turn_start + produced.len();
                    if pos > want {
                        self.session.rollback(want).map_err(engine_error)?;
                    } else if pos < want {
                        self.session.eval(&produced[pos - turn_start..]).map_err(engine_error)?;
                    }
                    // The drafter has observed every token settled, the turn's end among them: it
                    // keeps the turn's tokens only. (A prediction head follows the target's batches,
                    // but learns of a rollback only when told.)
                    d.drafter.truncate(&*self.session, want).map_err(engine_error)?;
                    let Some(end) = close else {
                        break;
                    };
                    // The budget: the note and the end tag, then drafting resumes from there.
                    budget_spent = true;
                    let note = budget_note(end);
                    for &t in &note {
                        take(t, &mut g, &mut produced, true)?;
                    }
                    let logits = self.session.eval(&note).map_err(engine_error)?.to_vec();
                    d.drafter.observe(&*self.session, &note).map_err(engine_error)?;
                    first = self.token_sampler.sample(&logits);
                    interrupted = interrupt.check(Point::Token);
                    go = interrupted == Signal::None && take(first, &mut g, &mut produced, false)?;
                }
            }
        }
        let in_call = split.in_call();
        split.finish(&mut g, &mut emit);
        self.kv.cached.extend_from_slice(&produced);
        self.drafter_seen = self.kv.cached.len();
        g.gen_seconds = start.elapsed().as_secs_f64();
        self.totals.generated += produced.len();
        self.totals.gen_seconds += g.gen_seconds;
        Ok(Turn {
            generated: g,
            cut,
            interrupted,
            in_call,
        })
    }

    /// The model's turn as a message, and its calls.
    /// `incomplete`: the last call's text was cut off (an interrupted turn), and is dropped.
    /// Also how many of its call blocks did not parse (left in its text).
    fn assistant_message(&self, mut g: Generated, incomplete: bool) -> Result<(Msg, usize)> {
        if incomplete {
            g.calls.pop();
        }
        let blocks = g.calls.len();
        let mut names: Vec<Vec<u8>> = tools::definitions()
            .iter()
            .filter_map(|d| {
                json::parse(d)?
                    .get("function")?
                    .get("name")?
                    .as_str()
                    .map(<[u8]>::to_vec)
            })
            .collect();
        for c in &g.calls {
            if let Some(n) = call_name(c) {
                names.push(n);
            }
        }
        let r = Request {
            tools: true,
            tool_names: names,
            raw_parameters: true,
            hold_content: self.renderer.format == Format::Llama3,
            ..Request::default()
        };
        let id = format!("call{}", self.totals.steps);
        let calls = tool_calls_of(&mut g, &r, &id)?;
        let unparsed = blocks.saturating_sub(calls.len());
        let mut m = Msg::new("assistant", g.text);
        m.reasoning = g.reasoning;
        for c in calls {
            let f = c.get("function");
            let field = |j: Option<&Json>, k: &str| -> Vec<u8> {
                j.and_then(|j| j.get(k))
                    .and_then(Json::as_str)
                    .map(<[u8]>::to_vec)
                    .unwrap_or_default()
            };
            m.calls.push(Call {
                id: field(Some(&c), "id"),
                name: field(f, "name"),
                arguments: field(f, "arguments"),
            });
        }
        Ok((m, unparsed))
    }

    /// The user's next message (after `note`, when the last turn was interrupted), or
    /// false: the conversation ends.
    fn ask_user(&mut self, next_user: &mut dyn FnMut() -> Prompted) -> bool {
        self.interrupt.clear();
        match next_user() {
            Prompted::Message(text) => {
                let mut content = Vec::new();
                if std::mem::take(&mut self.note) {
                    content.extend_from_slice(INTERRUPTED_NOTE.as_bytes());
                }
                content.extend_from_slice(&text);
                let m = Msg::new("user", content);
                self.log.message(&m);
                self.msgs.push(m);
                true
            }
            Prompted::End => {
                self.totals.end = "done";
                false
            }
            Prompted::Exit => {
                self.totals.end = "interrupted";
                false
            }
        }
    }

    /// Ctrl-C stopped the turn (`what` was going on): back to the prompt, or the end.
    fn interrupted(&mut self, signal: Signal, what: &str) {
        self.display.end_turn();
        self.display.status(&format!("[interrupted: {what}]"));
        self.log.write("interrupt", vec![("during", text(what.as_bytes()))]);
        self.note = true;
        if signal == Signal::Exit {
            self.totals.end = "interrupted";
        }
    }

    /// Runs the conversation from `task` (None: the first message is asked for);
    /// `next_user` gives the user's next message after each answer or interrupt,
    /// `approve` asks about commands.
    pub fn run(
        &mut self,
        task: Option<&[u8]>,
        next_user: &mut dyn FnMut() -> Prompted,
        approve: &mut dyn FnMut(&str) -> Approval,
    ) -> Result<()> {
        self.log.message(&self.msgs[0].clone());
        match task {
            Some(t) => {
                let m = Msg::new("user", t);
                self.log.message(&m);
                self.msgs.push(m);
            }
            None => {
                if !self.ask_user(next_user) {
                    return Ok(());
                }
            }
        }
        let mut steps_this_turn = 0;
        // Turns in a row whose only calls did not parse (each answered with a note).
        let mut malformed = 0;
        // After an interrupt: the user's next message (false: the conversation ends).
        macro_rules! back_to_the_prompt {
            ($signal:expr, $what:expr) => {{
                self.interrupted($signal, $what);
                if $signal == Signal::Exit || !self.ask_user(next_user) {
                    return Ok(());
                }
                steps_this_turn = 0;
                continue;
            }};
        }
        loop {
            if steps_this_turn == self.max_steps {
                self.display.status(&format!(
                    "stopped: {} model turns without a final answer (--max-steps)",
                    self.max_steps
                ));
                self.totals.end = "max-steps";
                return Ok(());
            }
            let logits = match self.prefill()? {
                Prefilled::Logits(l) => l,
                Prefilled::Full => {
                    self.totals.end = "context-full";
                    return Ok(());
                }
                Prefilled::Interrupted(signal) => back_to_the_prompt!(signal, "while the prompt was evaluated"),
            };
            steps_this_turn += 1;
            self.totals.steps += 1;
            let turn = self.generate(logits)?;
            self.display.end_turn();
            let gen_tokens = turn.generated.tokens;
            let gen_seconds = turn.generated.gen_seconds;
            let interrupted = turn.interrupted;
            let (msg, unparsed) =
                self.assistant_message(turn.generated, interrupted != Signal::None && turn.in_call)?;
            if self.verbose {
                self.display.status(&format!(
                    "  [step {}: {} tokens in {:.2} s ({:.1}/s), context {} of {}]",
                    self.totals.steps,
                    gen_tokens,
                    gen_seconds,
                    gen_tokens as f64 / gen_seconds.max(1e-9),
                    self.session.position(),
                    self.context
                ));
            }
            self.log.write(
                "turn",
                vec![
                    ("step", count(self.totals.steps)),
                    ("tokens", count(gen_tokens)),
                    ("seconds", num(gen_seconds)),
                    ("position", count(self.session.position())),
                    ("cut", Json::Bool(turn.cut)),
                    ("interrupted", Json::Bool(interrupted != Signal::None)),
                ],
            );
            self.log.message(&msg);
            let calls = msg.calls.clone();
            self.msgs.push(msg);
            if interrupted != Signal::None {
                // Calls the model finished writing get a result saying they did not run, so the
                // conversation stays well formed.
                self.not_run(&calls);
                back_to_the_prompt!(interrupted, "the model's turn was stopped; what it wrote is kept");
            }
            if turn.cut {
                let full = self.session.position() + 1 >= self.context;
                self.display.status(if full {
                    "stopped: the context is full (--ctx; this version does not trim or summarise)"
                } else {
                    "stopped: the model's turn reached the turn limit without ending"
                });
                self.totals.end = if full { "context-full" } else { "turn-limit" };
                return Ok(());
            }
            if calls.is_empty() && unparsed > 0 && malformed < MALFORMED_RETRIES {
                // A call that did not parse is not an answer: the model is told, and goes on.
                malformed += 1;
                self.display
                    .status("[the tool call did not parse: the model is told to write it again]");
                let m = Msg::new("user", MALFORMED_NOTE);
                self.log.message(&m);
                self.msgs.push(m);
                continue;
            }
            if !calls.is_empty() {
                malformed = 0;
            }
            if calls.is_empty() {
                // An answer: the user's next message, or the end.
                if !self.ask_user(next_user) {
                    return Ok(());
                }
                steps_this_turn = 0;
                continue;
            }
            let mut stopped = Signal::None;
            for (k, c) in calls.iter().enumerate() {
                self.display
                    .status(&format!("-> {}", call_brief(&c.name, &c.arguments)));
                let start = Instant::now();
                let name = String::from_utf8_lossy(&c.name).into_owned();
                let interrupt = Rc::clone(&self.interrupt);
                let outcome = self.tools.call(&name, &c.arguments, approve, &|| {
                    interrupt.check(Point::Tool) != Signal::None
                });
                let seconds = start.elapsed().as_secs_f64();
                self.totals.tool_calls += 1;
                self.totals.tool_seconds += seconds;
                if !outcome.ok {
                    self.totals.tool_errors += 1;
                }
                let mut summary = outcome.summary.replace('\n', " ");
                if summary.len() > 200 {
                    let mut cut = 197;
                    while !summary.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    summary.truncate(cut);
                    summary.push_str("...");
                }
                self.display
                    .status(&format!("   {} {summary}", if outcome.ok { "ok:" } else { "failed:" }));
                self.log.write(
                    "tool",
                    vec![
                        ("id", text(&c.id)),
                        ("name", text(&c.name)),
                        ("arguments", text(&c.arguments)),
                        ("ok", Json::Bool(outcome.ok)),
                        ("seconds", num(seconds)),
                    ],
                );
                let mut m = Msg::new("tool", outcome.text.into_bytes());
                m.tool_call_id = c.id.clone();
                self.log.message(&m);
                self.msgs.push(m);
                stopped = self.interrupt.check(Point::Tool);
                if stopped != Signal::None {
                    self.not_run(&calls[k + 1..]);
                    break;
                }
            }
            if stopped != Signal::None {
                back_to_the_prompt!(stopped, "a tool call was stopped");
            }
        }
    }

    /// Results for calls that did not run.
    fn not_run(&mut self, calls: &[Call]) {
        for c in calls {
            let mut m = Msg::new("tool", NOT_RUN);
            m.tool_call_id = c.id.clone();
            self.log.message(&m);
            self.msgs.push(m);
        }
    }

    fn log_end(&mut self, wall: f64) {
        let t = self.totals.clone();
        self.log.write(
            "end",
            vec![
                ("end", text(t.end.as_bytes())),
                ("steps", count(t.steps)),
                ("prompt_tokens", count(t.prompt_tokens)),
                ("prompt_seconds", num(t.prompt_seconds)),
                ("generated_tokens", count(t.generated)),
                ("gen_seconds", num(t.gen_seconds)),
                ("tool_calls", count(t.tool_calls)),
                ("tool_errors", count(t.tool_errors)),
                ("tool_seconds", num(t.tool_seconds)),
                ("deviation", count(t.deviation)),
                ("resyncs", count(t.resyncs)),
                ("resync_tokens", count(t.resync_tokens)),
                ("drafted", count(t.drafted)),
                ("accepted", count(t.accepted)),
                ("context_used", count(self.session.position())),
                ("context", count(self.context)),
                ("render_fallbacks", count(self.renderer.fallbacks)),
                ("wall_seconds", num(wall)),
            ],
        );
    }

    fn summary_line(&self, load: f64, wall: f64) -> String {
        let t = &self.totals;
        let mut s = format!(
            "agent: {} | {} steps | load {:.1} s | prompt {} tokens evaluated, {:.1} tokens/s | generation {} tokens, {:.1} tokens/s | {} tool calls ({} failed), {:.1} s | context {} of {}",
            t.end,
            t.steps,
            load,
            t.prompt_tokens,
            t.prompt_tokens as f64 / t.prompt_seconds.max(1e-9),
            t.generated,
            t.generated as f64 / t.gen_seconds.max(1e-9),
            t.tool_calls,
            t.tool_errors,
            t.tool_seconds,
            self.session.position(),
            self.context,
        );
        if t.drafted > 0 {
            s.push_str(&format!(" | {} of {} guesses accepted", t.accepted, t.drafted));
        }
        if t.resyncs > 0 {
            s.push_str(&format!(" | {} re-renders ({} tokens)", t.resyncs, t.resync_tokens));
        }
        s.push_str(&format!(" | {wall:.1} s"));
        s
    }
}

/// Asks about a command on the terminal; Ctrl-C (or the end of input) is a no.
fn ask_terminal(reader: &mut input::Reader, command: &str) -> Approval {
    let prefix = tools::prefix_of(command);
    loop {
        eprint!("run `{command}`? [y]es, [n]o, [a]lways for commands starting with '{prefix}': ");
        let _ = std::io::stderr().flush();
        let Some(answer) = reader.answer() else {
            eprintln!();
            return Approval::No;
        };
        match answer.to_ascii_lowercase().as_str() {
            "y" | "yes" => return Approval::Yes,
            "n" | "no" | "" => return Approval::No,
            "a" | "always" => return Approval::Always,
            _ => {}
        }
    }
}

/// `brisk agent <model> ...` (`args` without the command name).
pub fn main(args: &[String], metal: Option<MetalBackend>) -> Result<i32> {
    let wall = Instant::now();
    let o = parse_args(args)?;
    let interactive = std::io::stdin().is_terminal();
    if o.task.is_none() && !interactive {
        return fail(format!(
            "no task given (without a terminal, give it as an argument or with -f)\n{USAGE}"
        ));
    }
    let mut tools = Tools::new(std::path::Path::new(&o.dir), o.yes, o.allow.clone(), interactive).or_else(fail)?;
    // The commands' sandbox: one that cannot be set up stops the agent, rather than run them unconfined.
    let sandbox = if o.sandbox {
        let writable: Vec<std::path::PathBuf> = o.writable.iter().map(std::path::PathBuf::from).collect();
        let s = sandbox::Sandbox::new(tools.root(), &writable, o.net).or_else(|e| {
            fail(format!(
                "the sandbox for commands cannot be set up: {e} (--sandbox off runs them unconfined)"
            ))
        })?;
        Some(s)
    } else {
        None
    };
    let sandbox_note = match &sandbox {
        Some(s) => s.describe(),
        None => "commands NOT sandboxed (--sandbox off)".to_string(),
    };
    tools.set_sandbox(sandbox);
    let mut log_file = None;
    if !o.log.is_empty() {
        log_file = Some(std::fs::File::create(&o.log).or_else(|e| fail(format!("cannot write '{}': {e}", o.log)))?);
    }
    let files = Arc::new(open_files(&o.model)?);
    let file = files.gguf();
    let tokenizer = Tokenizer::new(file).or_else(fail)?;
    let chat_file = ChatFile::of(file);
    let renderer = Renderer::new(&tokenizer, chat_file, tools::definitions(), o.effort.clone())?;
    // the effort is checked by rendering once
    renderer.text(&[Msg::new("user", "x")], true)?;
    let config = model::parse_config(file).or_else(fail)?;
    let context = if o.ctx != 0 {
        o.ctx.min(config.context_length as usize)
    } else {
        DEFAULT_CONTEXT.min(config.context_length as usize)
    };
    let (mut sampler, source) = default_sampling(file, renderer.format, &o.effort);
    if let Some(t) = o.temp {
        sampler.temperature = t;
    }
    if let Some(k) = o.top_k {
        sampler.top_k = k;
    }
    if let Some(p) = o.top_p {
        sampler.top_p = p;
    }
    sampler.seed = o.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    });
    let drafter = crate::draft::bytes(&o.draft, context);
    let kv = resolve_kv(file, &config, o.gpu, context, o.kv, drafter, "agent").or_else(fail)?;
    let draft_spec = crate::draft::resolve(&o.draft, &o.model, file, &config, o.gpu, context, kv);
    let model = Arc::new(model::load(&files, !o.gpu).or_else(fail)?);
    let mut session = session_for(metal, o.gpu, &files, &model, o.threads, context, kv)?;
    let draft = match &draft_spec {
        None => None,
        Some(spec) => Some(crate::draft::load(
            spec,
            o.draft_tokens,
            &mut *session,
            &model,
            &files,
            metal,
            o.gpu,
            o.threads,
            context,
            false,
        )?),
    };
    let load_seconds = wall.elapsed().as_secs_f64();
    let mut agent = Agent::new(
        &mut *session,
        &tokenizer,
        renderer,
        tools,
        sampler,
        draft,
        context,
        o.max_steps,
        false,
        log_file,
    );
    agent.verbose = o.verbose;
    agent.log_start(&o.model, draft_spec.as_deref().unwrap_or(""), source);
    agent.display.status(&format!(
        "brisk agent: {} in {} | context {} | temperature {}, top-k {}, top-p {} ({source}){} | {sandbox_note}",
        o.model,
        agent.tools.root().display(),
        context,
        sampler.temperature,
        sampler.top_k,
        sampler.top_p,
        if o.yes {
            " | commands run without asking (--yes)"
        } else if !interactive {
            " | no terminal: commands outside --allow are refused"
        } else {
            ""
        }
    ));
    // At a terminal: Ctrl-C stops the model or a command (the terminal is put back on exit).
    let terminal = if interactive {
        agent.interrupt = Rc::new(CtrlC);
        Some(input::Terminal::setup())
    } else {
        None
    };
    let mut stdin = input::Stdin;
    let reader = RefCell::new(input::Reader::new(&mut stdin));
    if o.task.is_none() {
        agent.display.status("type the task (/help: the keys)");
    }
    let mut next_user = || -> Prompted {
        if !interactive {
            return Prompted::End;
        }
        let mut err = std::io::stderr();
        reader.borrow_mut().message(&mut err)
    };
    let mut approve = |c: &str| ask_terminal(&mut reader.borrow_mut(), c);
    let result = agent.run(o.task.as_deref(), &mut next_user, &mut approve);
    agent.display.end_turn();
    if let Err(e) = &result {
        agent.totals.end = "error";
        agent.log.write("error", vec![("message", text(e))]);
    }
    let wall_seconds = wall.elapsed().as_secs_f64();
    agent.log_end(wall_seconds);
    drop(terminal);
    eprintln!("{}", agent.summary_line(load_seconds, wall_seconds));
    result?;
    Ok(0)
}

#[cfg(test)]
mod tests;
