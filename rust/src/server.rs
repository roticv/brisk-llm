//! `brisk serve`: an OpenAI-compatible HTTP server over one model
//! (/v1/chat/completions, streamed with SSE or not, /v1/completions,
//! /v1/models, /health), on axum. Ported from the C++ server (cpp-httplib and
//! nlohmann/json), whose responses it reproduces byte for byte: bodies are
//! built and dumped with `chat::json`, nlohmann's exact format.
//!
//! One session serves every request: requests take turns in arrival order
//! (`queue`), and each reuses the prefix of its prompt that the session
//! already holds. The engine (`engine`) is the CPU session or the Metal one;
//! generation runs on a blocking thread, streaming its pieces to the response
//! through a channel.
//! SIGINT and SIGTERM stop the server cleanly: the answer in flight ends at its
//! next token as a truncation, waiting requests are refused, and serving
//! returns once every response is complete.

pub mod engine;
pub mod generate;
pub mod queue;
pub mod request;

use std::convert::Infallible;
use std::io::Write;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use tokio::sync::{Notify, mpsc};

use crate::chat::json::{self, Json};
use crate::chat::{self, ChatFile, Format};
use crate::gguf::Gguf;
use crate::tokenizer::Tokenizer;

use crate::metal::MetalBackend;
use engine::Engine;
use generate::{Generated, Session, tool_calls_of};
use queue::{Queue, Turn};
use request::{Fail, Request, object, string};

/// As src/serve.h's ServeOptions.
#[derive(Clone, Debug)]
pub struct Options {
    pub model_path: Vec<u8>,
    pub host: Vec<u8>,
    pub port: i32,
    /// CPU threads.
    pub threads: usize,
    pub gpu: bool,
    /// Tokens the session holds (0: the model's limit, capped at 8192).
    pub max_context: usize,
    /// --kv: the GPU's K/V cache type.
    pub kv: crate::memory::KvChoice,
    /// The model name /v1/models reports (empty: the file's basename).
    pub name: Vec<u8>,
    /// Log each request's tokens and timings to stderr.
    pub verbose: bool,
    /// Page the weights in at start (the first request would otherwise pay for it).
    pub prefetch: bool,
    /// Also pin them in memory (mlock).
    pub lock: bool,
    /// Requests that may wait for the session; beyond that a 503 with Retry-After.
    pub max_queue: usize,
    /// A vision projector (llama.cpp's mmproj GGUF) for image input; empty: none.
    pub mmproj: Vec<u8>,
    /// Speculative decoding: a draft model, Qwen4's prediction head or `lookup`; empty: none.
    pub draft: String,
    /// Guesses per round (0: the drafter's default).
    pub draft_tokens: usize,
}

/// The largest request body read (cpp-httplib's limit; larger ones get a 413).
const MAX_BODY: usize = 100 << 20;

struct Server {
    options: Options,
    name: Vec<u8>,
    context: usize,
    tokenizer: Tokenizer,
    template: Vec<u8>,
    architecture: Option<Vec<u8>>,
    format: Option<Format>,
    queue: Queue,
    projector: Option<Arc<crate::projector::Projector>>,
    session: Mutex<Session>,
    /// Set by SIGINT/SIGTERM.
    stopping: AtomicBool,
}

/// Raw bytes to stderr (names and paths need not be UTF-8).
fn log(parts: &[&[u8]]) {
    let mut err = std::io::stderr().lock();
    for p in parts {
        let _ = err.write_all(p);
    }
}

/// A file name without its directory and its .gguf extension.
fn basename_of(path: &[u8]) -> Vec<u8> {
    let name = match path.iter().rposition(|&c| c == b'/') {
        Some(slash) => &path[slash + 1..],
        None => path,
    };
    match name.strip_suffix(b".gguf") {
        Some(stem) if name.len() > 5 => stem.to_vec(),
        _ => name.to_vec(),
    }
}

/// Loads the model as the options say and serves until SIGINT or SIGTERM.
pub fn serve(options: Options, metal: Option<MetalBackend>) -> Result<(), Fail> {
    let mut engine = Engine::open(metal, &options.model_path)?;
    let (tokenizer, template, architecture) = {
        let file = Gguf::parse(engine.gguf_bytes()).map_err(|e| e.to_string().into_bytes())?;
        let tokenizer = Tokenizer::new(&file).map_err(String::into_bytes)?;
        let chat = ChatFile::of(&file);
        (tokenizer, chat.template.to_vec(), chat.architecture.map(<[u8]>::to_vec))
    };
    let projector = if options.mmproj.is_empty() {
        None
    } else {
        let p = crate::projector::load(&String::from_utf8_lossy(&options.mmproj)).map_err(String::into_bytes)?;
        // All the shards: a split file's tensors (token_embd) may lie past the first.
        let config = crate::model::parse_config(engine.gguf()).map_err(String::into_bytes)?;
        let mut p = p;
        p.check_model(&config).map_err(String::into_bytes)?;
        // Audio the model cannot take is refused per request, with the reason.
        if let Err(e) = p.audio_for(&config) {
            p.audio = Err(e);
        }
        Some(Arc::new(p))
    };
    if !options.draft.is_empty() && options.draft != "none" && projector.is_some() {
        // An image's rows are placeholder tokens a drafter cannot follow.
        return Err(b"--draft and --mmproj cannot be used together (yet)".to_vec());
    }
    let context = engine.load(
        options.threads,
        options.gpu,
        options.max_context,
        options.kv,
        &options.draft,
        options.draft_tokens,
        projector.is_some(),
    )?;
    engine.projector = projector.clone();
    let name = if options.name.is_empty() {
        basename_of(&options.model_path)
    } else {
        options.name.clone()
    };
    if options.prefetch {
        // On a Pi the first request would otherwise spend 10+ seconds paging the
        // weights in from the SD card, which looks like a broken server.
        let start = Instant::now();
        let bytes = engine.prefetch(options.lock)?;
        log(&[format!(
            "brisk serve: {:.2} GB of weights paged in{} in {:.1} s\n",
            bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if options.lock { " and locked" } else { "" },
            start.elapsed().as_secs_f64()
        )
        .as_bytes()]);
        // One token through the model: the caches and scratch are touched for the
        // first time here rather than in the first request.
        let warm = Instant::now();
        let first = if tokenizer.bos() >= 0 { tokenizer.bos() } else { 0 };
        engine.eval(&[first])?;
        engine.rollback(0)?;
        log(&[format!("brisk serve: warm-up pass in {:.1} s\n", warm.elapsed().as_secs_f64()).as_bytes()]);
    }
    let format = chat::format_of(&ChatFile {
        template: &template,
        architecture: architecture.as_deref(),
    })
    .ok();
    let server = Arc::new(Server {
        queue: Queue::new(options.max_queue),
        options,
        name,
        context,
        tokenizer,
        template,
        architecture,
        format,
        projector,
        session: Mutex::new(Session {
            engine,
            cached: Vec::new(),
            cached_images: Vec::new(),
            encoded: Vec::new(),
        }),
        stopping: AtomicBool::new(false),
    });
    run(server)
}

fn run(server: Arc<Server>) -> Result<(), Fail> {
    // A client that hangs up mid-answer must not kill the process: writes to its
    // socket fail instead (main restores SIGPIPE's default disposition, as a C
    // program has it, and a vectored write to a socket takes no MSG_NOSIGNAL).
    // SAFETY: setting a signal's disposition to SIG_IGN.
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };
    let o = &server.options;
    let host = String::from_utf8_lossy(&o.host).into_owned();
    let port = o.port;
    log(&[
        b"brisk serve: ",
        &server.name,
        format!(
            " on http://{host}:{port} (context {} tokens, {})\n",
            server.context,
            if o.gpu { "GPU" } else { "CPU" }
        )
        .as_bytes(),
    ]);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()
        .map_err(|e| format!("cannot start the server: {e}").into_bytes())?;
    let cannot_listen = || format!("cannot listen on {host}:{port}").into_bytes();
    let result = runtime.block_on(async {
        let stop = Arc::new(Notify::new());
        for kind in [
            tokio::signal::unix::SignalKind::interrupt(),
            tokio::signal::unix::SignalKind::terminate(),
        ] {
            let mut signal = tokio::signal::unix::signal(kind).map_err(|e| e.to_string().into_bytes())?;
            let (server, stop) = (server.clone(), stop.clone());
            tokio::spawn(async move {
                while signal.recv().await.is_some() {
                    // The generation in flight ends at its next token, the listener
                    // closes, and serving returns once the responses are complete.
                    server.stopping.store(true, Ordering::SeqCst);
                    log(&[b"brisk serve: stopping after the request in flight\n"]);
                    stop.notify_one();
                }
            });
        }
        let port = u16::try_from(port).map_err(|_| cannot_listen())?;
        let listener = tokio::net::TcpListener::bind((host.as_str(), port))
            .await
            .map_err(|_| cannot_listen())?;
        let app = Router::new()
            .route("/health", get(health).fallback(fallback))
            .route("/v1/models", get(models).fallback(fallback))
            .route("/v1/chat/completions", post(chat_completions).fallback(fallback))
            .route("/v1/completions", post(completions).fallback(fallback))
            .fallback(fallback)
            .layer(DefaultBodyLimit::max(MAX_BODY))
            .with_state(server.clone());
        axum::serve(listener, app)
            .with_graceful_shutdown(async move { stop.notified().await })
            .await
            .map_err(|e| e.to_string().into_bytes())
    });
    // Dropping the runtime waits for the generations still running on its blocking threads.
    drop(runtime);
    result?;
    log(&[b"brisk serve: stopped\n"]);
    Ok(())
}

type Shared = State<Arc<Server>>;

/// What cpp-httplib answers for a route it does not have: 404, or 400 for a method it does not know.
async fn fallback(method: Method) -> Response {
    const KNOWN: [&str; 10] = [
        "GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH", "PRI",
    ];
    let status = if KNOWN.contains(&method.as_str()) {
        StatusCode::NOT_FOUND
    } else {
        StatusCode::BAD_REQUEST
    };
    let mut res = Response::new(Body::empty());
    *res.status_mut() = status;
    res.headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
    res
}

fn respond(status: u16, content_type: &'static str, body: Vec<u8>) -> Response {
    let mut res = Response::new(Body::from(body));
    *res.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    res.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    res
}

/// A JSON response; a body that cannot be dumped (text that is not UTF-8)
/// becomes a 500 with nlohmann's message, as the C++ server's exception handler made it.
fn json_response(status: u16, body: &Json) -> Response {
    match json::dump(body) {
        Ok(text) => respond(status, "application/json", text),
        Err(e) => error(500, e.as_bytes(), None),
    }
}

/// An OpenAI-shaped error.
fn error(status: u16, message: &[u8], kind: Option<&str>) -> Response {
    let kind = kind.unwrap_or(if status == 400 {
        "invalid_request_error"
    } else {
        "server_error"
    });
    let body = object(vec![(
        "error",
        object(vec![("message", string(message)), ("type", string(kind))]),
    )]);
    match json::dump(&body) {
        Ok(text) => respond(status, "application/json", text),
        Err(e) => error(500, e.as_bytes(), None),
    }
}

async fn health(State(server): Shared) -> Response {
    let held = server.queue.held();
    json_response(
        200,
        &object(vec![
            ("status", string("ok")),
            ("busy", Json::Bool(held > 0)),
            ("queued", Json::UInt(held.saturating_sub(1) as u64)),
            ("queue_limit", Json::UInt(server.options.max_queue as u64)),
        ]),
    )
}

async fn models(State(server): Shared) -> Response {
    json_response(
        200,
        &object(vec![
            ("object", string("list")),
            (
                "data",
                Json::Array(vec![object(vec![
                    ("id", string(server.name.clone())),
                    ("object", string("model")),
                    ("owned_by", string("brisk")),
                ])]),
            ),
        ]),
    )
}

async fn chat_completions(State(server): Shared, body: Bytes) -> Response {
    handle(server, body, true).await
}

async fn completions(State(server): Shared, body: Bytes) -> Response {
    handle(server, body, false).await
}

/// The time since the epoch in the system clock's ticks (microseconds with libc++,
/// nanoseconds with libstdc++), as the C++ server's ids used it.
fn clock_ticks() -> u128 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    if cfg!(target_vendor = "apple") {
        since.as_micros()
    } else {
        since.as_nanos()
    }
}

fn new_id(chat: bool) -> String {
    format!(
        "{}{}",
        if chat { "chatcmpl-" } else { "cmpl-" },
        clock_ticks() % 1_000_000_000
    )
}

fn created() -> Json {
    Json::Int(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64,
    )
}

fn usage(r: &Request, g: &Generated) -> Json {
    let prompt = r.prompt.len() as u64;
    let completion = g.tokens as u64;
    object(vec![
        ("prompt_tokens", Json::UInt(prompt)),
        ("completion_tokens", Json::UInt(completion)),
        ("total_tokens", Json::UInt(prompt + completion)),
    ])
}

impl Server {
    fn read(&self, body: &Json, chat: bool) -> Result<Request, Fail> {
        let model = request::Model {
            tokenizer: &self.tokenizer,
            chat: ChatFile {
                template: &self.template,
                architecture: self.architecture.as_deref(),
            },
            format: self.format,
            context: self.context,
            projector: self.projector.as_deref(),
        };
        request::parse_request(&model, body, chat)
    }

    /// One streamed (or not) chunk.
    fn chunk(&self, id: &str, chat: bool, delta_or_text: Json, finish: Option<&str>) -> Json {
        let mut choice = vec![
            (b"index".to_vec(), Json::Int(0)),
            (b"finish_reason".to_vec(), finish.map_or(Json::Null, string)),
        ];
        choice.push((if chat { b"delta".to_vec() } else { b"text".to_vec() }, delta_or_text));
        object(vec![
            ("id", string(id)),
            (
                "object",
                string(if chat {
                    "chat.completion.chunk"
                } else {
                    "text_completion"
                }),
            ),
            ("created", created()),
            ("model", string(self.name.clone())),
            ("choices", Json::Array(vec![Json::Object(choice)])),
        ])
    }

    fn log_request(&self, r: &Request, g: &Generated) {
        let fresh = r.prompt.len() - g.reused;
        let rate = if g.gen_seconds > 0.0 {
            g.tokens as f64 / g.gen_seconds
        } else {
            0.0
        };
        let guesses = if g.drafted > 0 {
            format!(" | {} of {} guesses accepted", g.accepted, g.drafted)
        } else {
            String::new()
        };
        log(&[format!(
            "request: prompt {} tokens ({} reused, {fresh} evaluated in {:.2} s) | generated {} tokens, {rate:.1} \
             tokens/s{guesses} | {}\n",
            r.prompt.len(),
            g.reused,
            g.prompt_seconds,
            g.tokens,
            g.finish_reason
        )
        .as_bytes()]);
    }

    fn generate(&self, r: &Request, emit: impl FnMut(&[u8], bool) -> bool) -> Result<Generated, Fail> {
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let g = session.generate(&self.tokenizer, r, &self.stopping, emit)?;
        if self.options.verbose {
            self.log_request(r, &g);
        }
        Ok(g)
    }

    /// A request answered whole, once its turn has come.
    fn complete(&self, r: &Request, id: &str, chat: bool, ticket: u64) -> Response {
        let turn = Turn::new(&self.queue, ticket, &self.stopping);
        if !turn.ok {
            return error(503, b"the server is shutting down", Some("server_stopping"));
        }
        let mut g = match self.generate(r, |_, _| true) {
            Ok(g) => g,
            Err(e) => return error(500, &e, None),
        };
        let calls = if chat {
            match tool_calls_of(&mut g, r, id) {
                Ok(calls) => calls,
                Err(e) => return error(500, &e, None),
            }
        } else {
            Vec::new()
        };
        if !calls.is_empty() && g.finish_reason == "stop" {
            g.finish_reason = "tool_calls";
        }
        let mut choice = vec![("index", Json::Int(0)), ("finish_reason", string(g.finish_reason))];
        if chat {
            let mut message = vec![
                ("role", string("assistant")),
                ("content", string(std::mem::take(&mut g.text))),
            ];
            if !g.reasoning.is_empty() {
                message.push(("reasoning_content", string(std::mem::take(&mut g.reasoning))));
            }
            if !calls.is_empty() {
                message.push(("tool_calls", Json::Array(calls)));
            }
            choice.push(("message", object(message)));
        } else {
            let mut text = std::mem::take(&mut g.reasoning);
            text.extend_from_slice(&g.text);
            choice.push(("text", string(text)));
        }
        json_response(
            200,
            &object(vec![
                ("id", string(id)),
                (
                    "object",
                    string(if chat { "chat.completion" } else { "text_completion" }),
                ),
                ("created", created()),
                ("model", string(self.name.clone())),
                ("choices", Json::Array(vec![object(choice)])),
                ("usage", usage(r, &g)),
            ]),
        )
    }

    /// A request streamed: one SSE event per decoded piece, then the finish chunk
    /// and [DONE]. Runs once its turn has come; `out` goes to the client.
    fn stream(&self, r: &Request, id: &str, chat: bool, ticket: u64, out: mpsc::UnboundedSender<Bytes>) {
        let turn = Turn::new(&self.queue, ticket, &self.stopping);
        let send = |j: &Json| match json::dump(j) {
            Ok(text) => {
                let mut event = b"data: ".to_vec();
                event.extend_from_slice(&text);
                event.extend_from_slice(b"\n\n");
                out.send(Bytes::from(event)).is_ok()
            }
            Err(_) => false, // text that is not UTF-8 cannot be sent: the stream ends
        };
        if !turn.ok {
            // Stopping before its turn came: an error event, then the end.
            send(&object(vec![(
                "error",
                object(vec![
                    ("message", string("the server is shutting down")),
                    ("type", string("server_stopping")),
                ]),
            )]));
            return;
        }
        if chat {
            send(&self.chunk(
                id,
                chat,
                object(vec![("role", string("assistant")), ("content", string(""))]),
                None,
            ));
        }
        let emitted = self.generate(r, |piece, reasoning| {
            let delta = if chat {
                object(vec![(
                    if reasoning { "reasoning_content" } else { "content" },
                    string(piece),
                )])
            } else {
                string(piece)
            };
            send(&self.chunk(id, chat, delta, None))
        });
        // An engine error ends the stream where it is: the status was sent long ago.
        let Ok(mut g) = emitted else {
            return;
        };
        if chat && g.finish_reason != "abort" {
            // The calls (and, for Llama 3, the held-back content) go out once the answer is known.
            let streamed = if r.hold_content { 0 } else { g.text.len() };
            let Ok(mut calls) = tool_calls_of(&mut g, r, id) else {
                return;
            };
            if g.text.len() > streamed {
                send(&self.chunk(id, chat, object(vec![("content", string(&g.text[streamed..]))]), None));
            }
            if !calls.is_empty() {
                for (i, c) in calls.iter_mut().enumerate() {
                    if let Json::Object(entries) = c {
                        entries.push((b"index".to_vec(), Json::UInt(i as u64)));
                    }
                }
                send(&self.chunk(id, chat, object(vec![("tool_calls", Json::Array(calls))]), None));
                if g.finish_reason == "stop" {
                    g.finish_reason = "tool_calls";
                }
            }
        }
        if g.finish_reason != "abort" {
            let last = self.chunk(
                id,
                chat,
                if chat { Json::Object(Vec::new()) } else { string("") },
                Some(g.finish_reason),
            );
            let Json::Object(mut entries) = last else {
                unreachable!()
            };
            entries.push((b"usage".to_vec(), usage(r, &g)));
            send(&Json::Object(entries));
            let _ = out.send(Bytes::from_static(b"data: [DONE]\n\n"));
        }
    }
}

/// The body of a streamed response: the events as the generation sends them.
struct EventStream(mpsc::UnboundedReceiver<Bytes>);

impl http_body::Body for EventStream {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Infallible>>> {
        self.0
            .poll_recv(cx)
            .map(|event| event.map(|e| Ok(http_body::Frame::data(e))))
    }
}

async fn handle(server: Arc<Server>, body: Bytes, chat: bool) -> Response {
    let body = match json::parse_or_error(&body) {
        Ok(body) => body,
        Err(e) => return error(400, &[b"invalid JSON: ".as_slice(), &e].concat(), None),
    };
    let r = match server.read(&body, chat) {
        Ok(r) => r,
        Err(e) => return error(400, &e, None),
    };
    drop(body);
    let id = new_id(chat);
    let Some(ticket) = server.queue.enter() else {
        let message = format!(
            "the server is busy: {} requests are already waiting",
            server.options.max_queue
        );
        let mut res = error(503, message.as_bytes(), Some("server_busy"));
        res.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("2"));
        return res;
    };
    if !r.stream {
        let answer = tokio::task::spawn_blocking(move || server.complete(&r, &id, chat, ticket)).await;
        return answer.unwrap_or_else(|e| error(500, format!("internal error: {e}").as_bytes(), None));
    }
    // Streaming: the whole generation runs on a blocking thread, sending each event as it comes.
    let (out, events) = mpsc::unbounded_channel();
    tokio::task::spawn_blocking(move || server.stream(&r, &id, chat, ticket, out));
    let mut res = Response::new(Body::new(EventStream(events)));
    let headers = res.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_basenames_without_the_extension() {
        assert_eq!(basename_of(b"models/Qwen3-0.6B-Q4_0.gguf"), b"Qwen3-0.6B-Q4_0");
        assert_eq!(basename_of(b"x.gguf"), b"x");
        assert_eq!(basename_of(b".gguf"), b".gguf");
        assert_eq!(basename_of(b"/a/b/model.bin"), b"model.bin");
    }

    #[test]
    fn errors_are_openai_shaped() {
        let res = error(400, b"bad", None);
        assert_eq!(res.status(), 400);
        assert_eq!(res.headers()[header::CONTENT_TYPE], "application/json");
        // A message that is not UTF-8 cannot be dumped: a 500 with nlohmann's message.
        assert_eq!(error(400, b"\xFF", None).status(), 500);
    }
}
