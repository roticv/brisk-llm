//! The GPU backend as the command line and the server take it: a function
//! that starts a session for a loaded model (`MetalBackend`), which `main`
//! passes in where the build has one (the `brisk-metal` crate, macOS only).
//! The library itself does not depend on it, so the static library the C++
//! tests and benchmarks link holds no Metal code.

use std::sync::Arc;

use brisk_engine::Result;
use brisk_engine::engine::Engine;
use brisk_engine::model::Model;

use crate::model_files::ModelFiles;

/// Starts a GPU session for `model`, loaded (without repacking) from `files`,
/// holding `max_context` tokens (0: the model's context).
pub type MetalBackend = fn(&Arc<Model>, &Arc<ModelFiles>, usize) -> Result<Box<dyn Engine + Send>>;
