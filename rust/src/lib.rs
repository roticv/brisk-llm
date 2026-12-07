//! brisk-llm's Rust half. The C++ engine (model, kernels, Metal) links this
//! crate as a static library and reaches it through the `extern "C"`
//! functions in `ffi`; the C++ headers it replaces keep their interfaces as
//! thin wrappers (`src/rust_ffi.h` declares the functions).
//!
//! What lives here is what reads untrusted input: model files from the
//! internet (`gguf`), downloads (`catalog`).

pub mod catalog;
pub mod ffi;
pub mod gguf;
