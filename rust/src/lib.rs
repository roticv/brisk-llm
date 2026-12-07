//! brisk-llm's Rust half. The C++ engine (model, kernels, Metal) links this
//! crate as a static library and reaches it through the `extern "C"`
//! functions in `ffi`; the C++ headers it replaces keep their interfaces as
//! thin wrappers (`src/rust_ffi.h` declares the functions).
//!
//! What lives here is what reads untrusted input: model files from the
//! internet (`gguf`), downloads (`catalog`), user text (`unicode`,
//! `tokenizer`), conversations (`chat`), and the network (`server`, which
//! drives the C++ engine through a table of functions it is given).

pub mod catalog;
pub mod chat;
pub mod ffi;
mod ffi_chat;
mod ffi_server;
mod ffi_tokenizer;
pub mod gguf;
pub mod server;
pub mod tokenizer;
pub mod unicode;
