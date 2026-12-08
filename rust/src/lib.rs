//! brisk-llm's program. The C++ binary's `main` calls `brisk_rs_main`
//! (`ffi_engine`), which runs the command line (`cli`), passing the table of
//! functions that drive the C++ Metal backend (`metal`), when the build has
//! one; this crate is linked into it as a static library.
//!
//! Here is what reads untrusted input: model files from the internet
//! (`model_files` maps them, `gguf` parses them, `model_config` reads and
//! checks the configuration their metadata gives, `model` loads the tensors
//! it implies), downloads (`catalog`), user text (`unicode`, `tokenizer`),
//! conversations (`chat`), and the network (`server`). The CPU engine that
//! runs a loaded model is the `brisk_engine` crate (`engine/`), and the
//! quantised formats and CPU kernels are `brisk_kernels` (`kernels/`): crates
//! of their own so that their hot loops build without overflow checks. The
//! C++ that remains (the Metal backend, its tests and the benchmarks) reaches
//! the parser, tokenizer and kernels through the `extern "C"` functions in
//! `ffi`, `ffi_tokenizer`, `ffi_quant` and `ffi_kernels` (declared in
//! `src/rust_ffi*.h`).

pub mod catalog;
pub mod chat;
mod cio;
mod cli;
pub mod ffi;
mod ffi_engine;
mod ffi_kernels;
mod ffi_model;
mod ffi_quant;
mod ffi_tokenizer;
pub mod gguf;
pub mod memory;
pub mod metal;
pub mod model;
pub mod model_config;
pub mod model_files;
pub mod server;
pub mod tokenizer;
pub mod unicode;
