//! The GPU backend as the command line and the server take it: functions
//! that start a session for a loaded model and run a vision encoder
//! (`MetalBackend`), which `main` passes in where the build has one (the
//! `brisk-metal` crate, macOS only). The library itself does not depend on it.

use std::sync::Arc;

use brisk_engine::Result;
use brisk_engine::audio::{AudioEncoder, AudioModel};
use brisk_engine::config::KvType;
use brisk_engine::engine::Engine;
use brisk_engine::model::Model;
use brisk_engine::vision::{ImageEncoder, VisionModel};

use crate::model_files::ModelFiles;

/// Starts a GPU session for `model`, loaded (without repacking) from `files`,
/// holding `max_context` tokens (0: the model's context) with its K/V cache in `KvType`.
pub type SessionFn = fn(&Arc<Model>, &Arc<ModelFiles>, usize, KvType) -> Result<Box<dyn Engine + Send>>;

/// Starts a GPU session for a DFlash drafter: its model, loaded from its own
/// files, reading the target's token embedding and output projection in the
/// target's files; `max_context` positions.
pub type DflashFn = fn(&Arc<Model>, &Arc<ModelFiles>, &Arc<ModelFiles>, usize) -> Result<Box<dyn Engine + Send>>;

/// Starts a GPU vision encoder for a projector's model.
pub type EncoderFn = fn(&Arc<VisionModel>) -> Result<Box<dyn ImageEncoder + Send>>;

/// Starts a GPU audio encoder for a projector's audio model.
pub type AudioEncoderFn = fn(&Arc<AudioModel>) -> Result<Box<dyn AudioEncoder + Send>>;

#[derive(Clone, Copy)]
pub struct MetalBackend {
    pub session: SessionFn,
    /// None: images are encoded on the CPU.
    pub encoder: Option<EncoderFn>,
    /// None: audio is encoded on the CPU.
    pub audio_encoder: Option<AudioEncoderFn>,
    /// None: no DFlash drafting.
    pub dflash: Option<DflashFn>,
}
