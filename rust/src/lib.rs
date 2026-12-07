//! brisk-llm's Rust half. The C++ engine (model, threading, Metal) links this
//! crate as a static library and reaches it through the `extern "C"`
//! functions in `ffi`; the C++ headers it replaces keep their interfaces as
//! thin wrappers (`src/rust_ffi.h` declares the functions).
//!
//! What lives here is what reads untrusted input: model files from the
//! internet (`gguf`, and `model_config`, the configuration their metadata
//! gives), downloads (`catalog`), user text (`unicode`, `tokenizer`),
//! conversations (`chat`), and the network (`server`, which drives the C++
//! engine through a table of functions it is given). The quantised formats
//! and the CPU kernels are the `brisk_kernels` crate (`kernels/`), reached
//! from C++ through `ffi_quant` and `ffi_kernels`.

pub mod catalog;
pub mod chat;
pub mod ffi;
mod ffi_chat;
mod ffi_kernels;
mod ffi_model;
mod ffi_quant;
mod ffi_server;
mod ffi_tokenizer;
pub mod gguf;
pub mod model_config;
pub mod server;
pub mod tokenizer;
pub mod unicode;
