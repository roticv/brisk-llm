//! brisk-llm's program. The binary's `main` (`src/main.rs`) runs the command
//! line (`cli`), passing the Metal backend (`metal`; the `brisk-metal` crate)
//! where the build has one.
//!
//! Here is what reads untrusted input: model files from the internet
//! (`model_files` maps them, `gguf` parses them, `model_config` reads and
//! checks the configuration their metadata gives, `model` loads the tensors
//! it implies), downloads (`catalog`), user text (`unicode`, `tokenizer`),
//! conversations (`chat`), and the network (`server`). The CPU engine that
//! runs a loaded model is the `brisk_engine` crate (`engine/`), and the
//! quantised formats and CPU kernels are `brisk_kernels` (`kernels/`): crates
//! of their own so that their hot loops build without overflow checks.

pub mod agent;
pub mod audio;
pub mod catalog;
pub mod chat;
mod cio;
pub mod cli;
pub mod draft;
pub mod gguf;
pub mod image;
pub mod memory;
pub mod metal;
pub mod model;
pub mod model_config;
pub mod model_files;
pub mod multimodal;
pub mod projector;
pub mod server;
pub mod tokenizer;
pub mod unicode;
