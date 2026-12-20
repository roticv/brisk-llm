//! A vision projector file (`--mmproj`, llama.cpp's "mmproj" GGUF files of
//! architecture `clip`): its configuration, validated as the model configs
//! are (the file comes from the internet: every size the encoder allocates or
//! indexes by is bounded and consistent, or the file gets a clean error), its
//! weights checked against the shapes the configuration implies, and what
//! the prompt needs around an image (the text before and after its rows).
//!
//! Supported: `qwen3vl_merger` (Qwen3.5, Qwen4), `gemma4v` (Gemma 4 E2B,
//! E4B), `gemma4uv` (Gemma 4 12B) and `inkling2v` (Inkling 2) for images;
//! for audio, Gemma 4's `gemma4a` (E2B, E4B) and `gemma4ua` (12B). A file
//! needs a vision encoder; its audio encoder is optional, and when it is
//! unusable (an unsupported type, or broken: missing or misshapen tensors,
//! out-of-range sizes) the file still loads for images and audio input fails
//! with the reason (`Projector::audio`). The encoders themselves are
//! `brisk_engine::vision`, `brisk_engine::vit` and `brisk_engine::audio`; the
//! preprocessing `crate::image` and `crate::audio`.

use std::sync::Arc;

use brisk_engine::audio::{AudioConfig, AudioKind, AudioLayer, AudioModel};
use brisk_engine::model::{Bytes, Floats, Matrix};
use brisk_engine::vision::{Clamp, Linear, ProjectorKind, VisionConfig, VisionLayer, VisionModel, Weight};
use brisk_kernels::{WeightFormat, half};

use crate::gguf::{Gguf, Tensor, Type, Value, tensor_type_name};
use crate::image::Preprocess;
use crate::model_config::{Architecture, ModelConfig};
use crate::model_files::ModelFiles;

type Result<T> = std::result::Result<T, String>;

fn fail<T>(what: impl AsRef<str>) -> Result<T> {
    Err(format!("projector: {}", what.as_ref()))
}

/// Bounds on what sizes the encoder's memory (each far above the files in use:
/// Qwen4's 27 blocks of 1152 with 16 heads, an MLP of 4304, a 48 x 48 position grid).
pub const MAX_VISION_EMBD: u32 = 1 << 13;
pub const MAX_VISION_LAYERS: u32 = 1 << 8;
pub const MAX_VISION_FF: u32 = 1 << 16;
pub const MAX_VISION_HEAD_DIM: u32 = 1 << 9;
pub const MAX_PATCH: u32 = 64;
pub const MAX_POSITION_SIDE: u32 = 1 << 10;
pub const MAX_OUTPUT_DIM: u32 = 1 << 16;
/// The largest pixel budget a file may set (llama.cpp's default for Qwen-VL is
/// 4096 merged patches, 4.2 M pixels; Qwen2.5-VL's processor allows 12.8 M).
pub const MAX_BUDGET_PIXELS: u64 = 1 << 24;
/// The longest of Gemma 4's column and row position tables (its files: 10240, 1120).
pub const MAX_POSITION_TABLE: u64 = 1 << 15;
/// Gemma 4's image tokens (llama.cpp's limits for gemma4v and gemma4uv).
const GEMMA4_MIN_TOKENS: u64 = 70;
const GEMMA4_MAX_TOKENS: u64 = 1120;
/// An image the language model attends to in both directions is evaluated in
/// one batch: llama.cpp's front ends cap such images to a micro-batch (512 by
/// default), and so does brisk (the GPU session's batch).
pub const BIDIRECTIONAL_MAX_TOKENS: u64 = 512;
/// Inkling's image tokens at most (llama.cpp's limit).
const INKLING_MAX_TOKENS: u64 = 4096;
/// Muse Glimmer's image cap in merged tokens: llama.cpp's default for it (32 x
/// 32: 64 x 64 patches, 896 x 896 pixels; the model takes up to 4,096).
const GLIMMER_MAX_TOKENS: u64 = 1024;

/// Bounds on the audio encoder's sizes (gemma4a's files: 128 mel bins,
/// convolutions of 128 and 32 channels, a depthwise kernel of 5).
pub const MAX_MEL_BINS: u32 = 256;
pub const MAX_CONV_CHANNELS: u64 = 1024;
pub const MAX_CONV_KERNEL: u64 = 64;
/// gemma4ua's frame: 640 samples (40 ms at 16 kHz), llama.cpp's constant (the
/// files' num_mel_bins is not it).
pub const GEMMA4UA_FRAME: u32 = 640;

/// A loaded projector.
pub struct Projector {
    pub model: Arc<VisionModel>,
    pub preprocess: Preprocess,
    /// The text that precedes and follows an image's rows in the prompt.
    pub image_begin: &'static str,
    pub image_end: &'static str,
    /// The `general.name` of the file, for messages.
    pub name: String,
    /// The audio encoder, or why there is none to use (the file has none, its
    /// type is not supported, or it is broken).
    pub audio: std::result::Result<Audio, String>,
    /// The memory it takes beside the model, for the memory check: its file
    /// (mapped, read in on first use) and the tensors the loader widened.
    pub bytes: usize,
}

/// A projector's audio encoder.
pub struct Audio {
    pub model: Arc<AudioModel>,
    /// The text that precedes and follows an audio clip's rows in the prompt.
    pub begin: &'static str,
    pub end: &'static str,
}

fn get_f32(file: &Gguf, key: &str) -> Option<f32> {
    match file.get(key) {
        Some(Value::F32(v)) => Some(v),
        _ => None,
    }
}

fn require_u32(file: &Gguf, key: &str) -> Result<u32> {
    match file.get_u32(key) {
        Some(v) => Ok(v),
        None => fail(format!("missing metadata '{key}'")),
    }
}

fn floats3(file: &Gguf, key: &str) -> Result<[f32; 3]> {
    let Some(a) = file.get_array(key) else {
        return fail(format!("missing metadata '{key}'"));
    };
    if a.elem_type != Type::F32 || a.count != 3 {
        return fail(format!("'{key}' must be three floats"));
    }
    let v = a.values::<f32>().map_err(|e| format!("projector: {e}"))?;
    if v.iter().any(|x| !x.is_finite()) {
        return fail(format!("'{key}' is not finite"));
    }
    Ok([v[0], v[1], v[2]])
}

/// The configuration and preprocessing a projector file describes, validated.
pub fn parse_config(file: &Gguf) -> Result<(VisionConfig, Preprocess)> {
    if file.get_str("general.architecture") != Some(b"clip".as_slice()) {
        return fail("not a projector file (general.architecture is not \"clip\")");
    }
    if file.get_bool("clip.has_vision_encoder") != Some(true) {
        return fail("the file has no vision encoder");
    }
    // As llama.cpp: the file's projector type, or (files with several modalities) the vision one's.
    let name = file
        .get_str("clip.projector_type")
        .or_else(|| file.get_str("clip.vision.projector_type"));
    let kind = match name {
        Some(b"qwen3vl_merger") => ProjectorKind::Qwen3VlMerger,
        Some(b"gemma4v") => ProjectorKind::Gemma4V,
        Some(b"gemma4uv") => ProjectorKind::Gemma4UV,
        Some(b"inkling2v") => ProjectorKind::Inkling2V,
        Some(b"muse-glimmer-1.5") => ProjectorKind::MuseGlimmer,
        Some(other) => {
            return fail(format!(
                "projector type '{}' is not supported (qwen3vl_merger, gemma4v, gemma4uv, inkling2v and \
                 muse-glimmer-1.5 are)",
                String::from_utf8_lossy(other)
            ));
        }
        None => return fail("missing metadata 'clip.projector_type'"),
    };
    match kind {
        ProjectorKind::Qwen3VlMerger => parse_qwen(file),
        ProjectorKind::Gemma4V | ProjectorKind::Gemma4UV => parse_gemma4(file, kind),
        ProjectorKind::Inkling2V => parse_inkling(file),
        ProjectorKind::MuseGlimmer => parse_muse_glimmer(file),
    }
}

fn require_eps(file: &Gguf) -> Result<f32> {
    let Some(eps) = get_f32(file, "clip.vision.attention.layer_norm_epsilon") else {
        return fail("missing metadata 'clip.vision.attention.layer_norm_epsilon'");
    };
    if !(eps.is_finite() && eps > 0.0 && eps < 1.0) {
        return fail("the layer norm epsilon is out of range");
    }
    Ok(eps)
}

/// The ViT's width, heads, MLP width and depth, checked (head sizes a multiple of 4: two rotary sections).
fn vit_shape(file: &Gguf) -> Result<(u32, u32, u32, u32)> {
    let embd = require_u32(file, "clip.vision.embedding_length")?;
    let heads = require_u32(file, "clip.vision.attention.head_count")?;
    let ff = require_u32(file, "clip.vision.feed_forward_length")?;
    let layers = require_u32(file, "clip.vision.block_count")?;
    if embd == 0 || embd > MAX_VISION_EMBD || heads == 0 || embd % heads != 0 {
        return fail("unsupported embedding width or head count");
    }
    let head_dim = embd / heads;
    if head_dim % 4 != 0 || head_dim > MAX_VISION_HEAD_DIM {
        return fail("the head size must be a multiple of 4 (two rotary sections) and at most 512");
    }
    if ff == 0 || ff > MAX_VISION_FF || layers == 0 || layers > MAX_VISION_LAYERS {
        return fail("unsupported MLP width or block count");
    }
    Ok((embd, heads, ff, layers))
}

fn require_output(file: &Gguf) -> Result<u32> {
    let output_dim = require_u32(file, "clip.vision.projection_dim")?;
    if output_dim == 0 || output_dim > MAX_OUTPUT_DIM {
        return fail("unsupported projection width");
    }
    Ok(output_dim)
}

fn require_patch(file: &Gguf) -> Result<u32> {
    let patch = require_u32(file, "clip.vision.patch_size")?;
    if patch == 0 || patch > MAX_PATCH {
        return fail("unsupported patch size");
    }
    Ok(patch)
}

fn mean_std(file: &Gguf) -> Result<([f32; 3], [f32; 3])> {
    let mean = floats3(file, "clip.vision.image_mean")?;
    let std = floats3(file, "clip.vision.image_std")?;
    if std.iter().any(|s| s.abs() < 1e-6) {
        return fail("'clip.vision.image_std' has a zero");
    }
    Ok((mean, std))
}

/// The side of a square grid of position rows (tensor dims {embd, side^2}).
fn square_positions(file: &Gguf) -> Result<u32> {
    let Some(position) = file.tensor("v.position_embd.weight") else {
        return fail("missing tensor 'v.position_embd.weight'");
    };
    let rows = position.dims.get(1).copied().unwrap_or(0);
    let side = (rows as f64).sqrt() as u64;
    if position.dims.len() != 2 || side * side != rows || side == 0 || side > u64::from(MAX_POSITION_SIDE) {
        return fail("the position embedding is not a square grid");
    }
    Ok(side as u32)
}

fn parse_qwen(file: &Gguf) -> Result<(VisionConfig, Preprocess)> {
    let (embd, heads, ff, layers) = vit_shape(file)?;
    let patch = require_patch(file)?;
    let merge = file.get_u32("clip.vision.spatial_merge_size").unwrap_or(2);
    let output_dim = require_output(file)?;
    let eps = require_eps(file)?;
    if merge != 2 {
        return fail("spatial_merge_size must be 2");
    }
    if file.get_bool("clip.use_gelu") != Some(true) {
        return fail("only GELU encoders are supported (clip.use_gelu)");
    }
    if let Some(a) = file.get_array("clip.vision.is_deepstack_layers") {
        if a.elem_type != Type::Bool {
            return fail("'clip.vision.is_deepstack_layers' must be booleans");
        }
        if a.data.iter().take(a.count as usize).any(|&b| b != 0) {
            return fail("deepstack layers are not supported");
        }
    }
    let (mean, std) = mean_std(file)?;
    let side = square_positions(file)?;
    // The pixel budget: the file's, or llama.cpp's for Qwen-VL (8 to 4096 merged patches).
    let unit = u64::from(patch) * u64::from(merge);
    let area = unit * unit;
    let min_pixels = file
        .get_u32("clip.vision.image_min_pixels")
        .map(u64::from)
        .unwrap_or(8 * area);
    let max_pixels = file
        .get_u32("clip.vision.image_max_pixels")
        .map(u64::from)
        .unwrap_or(4096 * area);
    if min_pixels > max_pixels || max_pixels < area || max_pixels > MAX_BUDGET_PIXELS {
        return fail("the image pixel budget is out of range");
    }
    let config = VisionConfig {
        kind: ProjectorKind::Qwen3VlMerger,
        embedding_dim: embd,
        head_count: heads,
        feed_forward_dim: ff,
        layer_count: layers,
        eps,
        patch_size: patch,
        merge,
        output_dim,
        position_side: side,
        rope_base: 10000.0,
    };
    let preprocess = Preprocess {
        align: unit as usize,
        min_pixels: min_pixels as usize,
        max_pixels: max_pixels as usize,
        mean,
        std,
        round_half_even: true,
        pad: false,
        glimmer: false,
    };
    Ok((config, preprocess))
}

/// Gemma 4: gemma4v (a ViT, 3 x 3 pooling) or gemma4uv (no ViT; the patches
/// are the file's patch size times the pooling, one token each).
fn parse_gemma4(file: &Gguf, kind: ProjectorKind) -> Result<(VisionConfig, Preprocess)> {
    let uv = kind == ProjectorKind::Gemma4UV;
    let (embd, heads, ff, layers) = if uv {
        let embd = require_u32(file, "clip.vision.embedding_length")?;
        if embd == 0 || embd > MAX_VISION_EMBD {
            return fail("unsupported embedding width or head count");
        }
        (embd, 1, 0, 0)
    } else {
        vit_shape(file)?
    };
    let patch = require_patch(file)?;
    let pool = file.get_u32("clip.vision.projector.scale_factor").unwrap_or(3);
    if pool == 0 || pool > 8 {
        return fail("unsupported pooling (clip.vision.projector.scale_factor)");
    }
    let output_dim = require_output(file)?;
    let eps = require_eps(file)?;
    let (mean, std) = mean_std(file)?;
    let Some(position) = file.tensor("v.position_embd.weight") else {
        return fail("missing tensor 'v.position_embd.weight'");
    };
    let table = position.dims.get(1).copied().unwrap_or(0);
    if position.dims.len() != 3 || position.dims[2] != 2 || table == 0 || table > MAX_POSITION_TABLE {
        return fail("the position embedding is not two tables (columns, rows)");
    }
    // The tokens (each patch x pool pixels a side): llama.cpp's 70 to 1120, at most
    // one batch's when the model attends to the image both ways.
    let unit = u64::from(patch) * u64::from(pool);
    let area = unit * unit;
    let (patch, merge) = if uv { (patch * pool, 1) } else { (patch, pool) };
    if patch > MAX_PATCH * 3 {
        return fail("unsupported patch size");
    }
    let config = VisionConfig {
        kind,
        embedding_dim: embd,
        head_count: heads,
        feed_forward_dim: ff,
        layer_count: layers,
        eps,
        patch_size: patch,
        merge,
        output_dim,
        position_side: table as u32,
        rope_base: 100.0,
    };
    let max_tokens = if config.bidirectional() {
        GEMMA4_MAX_TOKENS.min(BIDIRECTIONAL_MAX_TOKENS)
    } else {
        GEMMA4_MAX_TOKENS
    };
    let max_pixels = max_tokens * area;
    if max_pixels > MAX_BUDGET_PIXELS {
        return fail("the image pixel budget is out of range");
    }
    // The widest image within the budget must have its positions.
    let longest = max_pixels / unit / u64::from(patch);
    if longest > table {
        return fail("the position tables are shorter than an image may be wide");
    }
    let preprocess = Preprocess {
        align: unit as usize,
        min_pixels: (GEMMA4_MIN_TOKENS * area) as usize,
        max_pixels: max_pixels as usize,
        mean,
        std,
        round_half_even: false,
        pad: false,
        glimmer: false,
    };
    Ok((config, preprocess))
}

fn parse_inkling(file: &Gguf) -> Result<(VisionConfig, Preprocess)> {
    let (embd, heads, ff, layers) = vit_shape(file)?;
    let patch = require_patch(file)?;
    let merge = require_u32(file, "clip.vision.spatial_merge_size")?;
    if !(2..=4).contains(&merge) {
        return fail("spatial_merge_size must be 2 to 4");
    }
    let output_dim = require_output(file)?;
    let eps = require_eps(file)?;
    let (mean, std) = mean_std(file)?;
    let side = square_positions(file)?;
    let unit = u64::from(patch) * u64::from(merge);
    let max_pixels = INKLING_MAX_TOKENS * unit * unit;
    if max_pixels > MAX_BUDGET_PIXELS {
        return fail("the image pixel budget is out of range");
    }
    let config = VisionConfig {
        kind: ProjectorKind::Inkling2V,
        embedding_dim: embd,
        head_count: heads,
        feed_forward_dim: ff,
        layer_count: layers,
        eps,
        patch_size: patch,
        merge,
        output_dim,
        position_side: side,
        rope_base: 10000.0,
    };
    let preprocess = Preprocess {
        align: unit as usize,
        min_pixels: 0,
        max_pixels: max_pixels as usize,
        mean,
        std,
        round_half_even: false,
        pad: true,
        glimmer: false,
    };
    Ok((config, preprocess))
}

fn parse_muse_glimmer(file: &Gguf) -> Result<(VisionConfig, Preprocess)> {
    let (embd, heads, ff, layers) = vit_shape(file)?;
    let patch = require_patch(file)?;
    // (llama.cpp's default when the file does not say)
    let merge = file.get_u32("clip.vision.spatial_merge_size").unwrap_or(2);
    if merge != 2 {
        return fail("spatial_merge_size must be 2");
    }
    let output_dim = require_output(file)?;
    let eps = require_eps(file)?;
    let (mean, std) = mean_std(file)?;
    // the positions' side is also the attention windows' side
    let side = square_positions(file)?;
    let unit = u64::from(patch) * u64::from(merge);
    let max_pixels = GLIMMER_MAX_TOKENS * unit * unit;
    if max_pixels > MAX_BUDGET_PIXELS {
        return fail("the image pixel budget is out of range");
    }
    let config = VisionConfig {
        kind: ProjectorKind::MuseGlimmer,
        embedding_dim: embd,
        head_count: heads,
        feed_forward_dim: ff,
        layer_count: layers,
        eps,
        patch_size: patch,
        merge,
        output_dim,
        position_side: side,
        rope_base: 10000.0,
    };
    let preprocess = Preprocess {
        align: unit as usize,
        min_pixels: 0,
        max_pixels: max_pixels as usize,
        mean,
        std,
        round_half_even: false,
        pad: false,
        glimmer: true,
    };
    Ok((config, preprocess))
}

const F32: u32 = 0;
const F16: u32 = 1;
const BF16: u32 = 30;

fn quant_format(kind: u32) -> Option<WeightFormat> {
    Some(match kind {
        2 => WeightFormat::Q4_0,
        3 => WeightFormat::Q4_1,
        6 => WeightFormat::Q5_0,
        8 => WeightFormat::Q8_0,
        12 => WeightFormat::Q4_K,
        13 => WeightFormat::Q5_K,
        14 => WeightFormat::Q6_K,
        _ => return None,
    })
}

struct Loader<'f> {
    file: &'f Gguf<'f>,
    owned: Vec<Box<[f32]>>,
}

impl<'f> Loader<'f> {
    fn tensor(&self, name: &str) -> Result<&'f Tensor<'f>> {
        match self.file.tensor(name) {
            Some(t) => Ok(t),
            None => fail(format!("missing tensor '{name}'")),
        }
    }

    fn own(&mut self, values: Box<[f32]>) -> Floats {
        // SAFETY: the box is kept in the model and never moves its contents.
        let view = unsafe { Floats::new(values.as_ptr(), values.len()) };
        self.owned.push(values);
        view
    }

    /// The tensor's values as floats (any float type, widened or copied as needed).
    fn widened(&self, t: &Tensor, count: usize) -> Result<Box<[f32]>> {
        let mut out = vec![0.0f32; count].into_boxed_slice();
        match t.kind {
            F32 => {
                for (o, c) in out.iter_mut().zip(t.data[..count * 4].chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            // SAFETY: the tensor holds `count` 16-bit values (checked by the caller's element count).
            F16 => unsafe { half::widen_f16(t.data.as_ptr(), out.as_mut_ptr(), count) },
            // SAFETY: as above.
            BF16 => unsafe { half::widen_bf16(t.data.as_ptr(), out.as_mut_ptr(), count) },
            kind => {
                return fail(format!(
                    "tensor '{}' has type {}; F32, F16 or BF16 is needed",
                    String::from_utf8_lossy(t.name),
                    tensor_type_name(kind)
                ));
            }
        }
        Ok(out)
    }

    /// A float vector of `len` values.
    fn vector(&mut self, name: &str, len: usize) -> Result<Floats> {
        let t = self.tensor(name)?;
        if t.dims.len() != 1 && !(t.dims.len() == 2 && t.dims[1] == 1) || t.n_elements() != len as u64 {
            return fail(format!("tensor '{name}' has an unexpected shape"));
        }
        self.floats(t, len)
    }

    fn floats(&mut self, t: &Tensor, len: usize) -> Result<Floats> {
        if t.kind == F32 && t.data.len() >= len * 4 && t.data.as_ptr() as usize % 4 == 0 {
            // SAFETY: `len` floats inside the tensor's bytes, aligned, in the mapping the model keeps alive.
            return Ok(unsafe { Floats::new(t.data.as_ptr().cast(), len) });
        }
        let values = self.widened(t, len)?;
        Ok(self.own(values))
    }

    /// A rows x cols matrix (GGUF dims {cols, rows}) with an optional bias of `rows`.
    fn linear(&mut self, name: &str, rows: usize, cols: usize, bias: bool) -> Result<Linear> {
        let w = format!("{name}.weight");
        let t = self.tensor(&w)?;
        if t.dims.len() != 2 || t.dims[0] != cols as u64 || t.dims[1] != rows as u64 {
            return fail(format!("tensor '{w}' has an unexpected shape"));
        }
        let weight = match t.kind {
            F32 => Weight::F32(self.floats(t, rows * cols)?),
            F16 => {
                if t.data.len() < rows * cols * 2 || t.data.as_ptr() as usize % 2 != 0 {
                    return fail(format!("tensor '{w}' has unexpected data"));
                }
                // SAFETY: the tensor's bytes, in the mapping the model keeps alive.
                Weight::F16(unsafe { Bytes::new(t.data.as_ptr(), rows * cols * 2) })
            }
            BF16 => {
                let values = self.widened(t, rows * cols)?;
                Weight::F32(self.own(values))
            }
            kind => {
                let Some(format) = quant_format(kind) else {
                    return fail(format!(
                        "tensor '{w}' has type {}, which the encoder does not take",
                        tensor_type_name(kind)
                    ));
                };
                if cols % format.block_elements() != 0 {
                    return fail(format!("tensor '{w}' row length is not a multiple of its block size"));
                }
                let mut m = Matrix {
                    format,
                    rows,
                    cols,
                    ..Matrix::default()
                };
                let bytes = rows * m.row_bytes();
                if t.data.len() != bytes || t.data.as_ptr() as usize % 4 != 0 {
                    return fail(format!("tensor '{w}' has unexpected quantised data"));
                }
                // SAFETY: the tensor's bytes, in the mapping the model keeps alive.
                m.bytes = unsafe { Bytes::new(t.data.as_ptr(), bytes) };
                Weight::Quant(m)
            }
        };
        let bias = if bias {
            self.vector(&format!("{name}.bias"), rows)?
        } else {
            Floats::EMPTY
        };
        Ok(Linear {
            weight,
            bias,
            rows,
            cols,
            clamp: None,
        })
    }

    /// A one-float tensor's value, if the file has it.
    fn scalar(&mut self, name: &str) -> Result<Option<f32>> {
        let Some(t) = self.file.tensor(name) else {
            return Ok(None);
        };
        if t.n_elements() != 1 {
            return fail(format!("tensor '{name}' has an unexpected shape"));
        }
        Ok(Some(self.widened(t, 1)?[0]))
    }

    /// A Gemma 4 projection with its clamps (`<name>.input_min` etc.), when the file has any.
    fn clamped(&mut self, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        let mut l = self.linear(name, rows, cols, false)?;
        let get = |l: &mut Loader, part: &str, default: f32| -> Result<(f32, bool)> {
            Ok(match l.scalar(&format!("{name}.{part}"))? {
                Some(v) => (v, true),
                None => (default, false),
            })
        };
        let (in_min, a) = get(self, "input_min", -f32::MAX)?;
        let (in_max, b) = get(self, "input_max", f32::MAX)?;
        let (out_min, c) = get(self, "output_min", -f32::MAX)?;
        let (out_max, d) = get(self, "output_max", f32::MAX)?;
        if a || b || c || d {
            if [in_min, in_max, out_min, out_max].iter().any(|v| v.is_nan()) || in_min > in_max || out_min > out_max {
                return fail(format!("the clamps of '{name}' are not ranges"));
            }
            l.clamp = Some(Clamp {
                in_min,
                in_max,
                out_min,
                out_max,
            });
        }
        Ok(l)
    }
}

/// Loads and checks a projector file.
pub fn load(path: &str) -> Result<Projector> {
    let files = Arc::new(ModelFiles::open(path)?);
    let keep_alive = Arc::clone(&files) as Arc<dyn std::any::Any + Send + Sync>;
    // SAFETY: the index's bytes are `files`' mappings, which keep_alive holds.
    let mut p = unsafe { load_parsed(files.gguf(), keep_alive) }?;
    p.bytes += std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
    Ok(p)
}

/// Loads and checks a parsed projector file.
///
/// # Safety
/// `file`'s bytes must stay valid and unchanged for as long as `keep_alive`
/// lives (the model keeps views into them).
pub unsafe fn load_parsed(file: &Gguf, keep_alive: Arc<dyn std::any::Any + Send + Sync>) -> Result<Projector> {
    let (config, preprocess) = parse_config(file)?;
    let mut l = Loader {
        file,
        owned: Vec::new(),
    };
    let kind = config.kind;
    let mut model = match kind {
        ProjectorKind::Qwen3VlMerger => load_qwen(&mut l, config)?,
        ProjectorKind::Gemma4V => load_gemma4v(&mut l, config)?,
        ProjectorKind::Gemma4UV => load_gemma4uv(&mut l, config)?,
        ProjectorKind::Inkling2V => load_inkling(&mut l, config)?,
        ProjectorKind::MuseGlimmer => load_muse_glimmer(&mut l, config)?,
    };
    model.owned = std::mem::take(&mut l.owned);
    let widened: usize = model.owned.iter().map(|v| v.len() * 4).sum();
    model.keep_alive = Some(keep_alive);
    let name = file
        .get_str("general.name")
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .unwrap_or_default();
    // The text around an image's rows, as libmtmd's per-projector markers.
    let (image_begin, image_end) = match kind {
        ProjectorKind::Qwen3VlMerger => ("<|vision_start|>", "<|vision_end|>"),
        ProjectorKind::Gemma4V | ProjectorKind::Gemma4UV => ("<|image>", "<image|>"),
        ProjectorKind::Inkling2V => ("<|content_image|>", ""),
        ProjectorKind::MuseGlimmer => ("<|image_start|>", "<|image_end|>"),
    };
    // SAFETY: as this function's own contract.
    let audio = match unsafe { load_audio(file, keep_alive_of(&model)) } {
        Ok(Some(model)) => Ok(Audio {
            model: Arc::new(model),
            begin: "<|audio>",
            end: "<audio|>",
        }),
        Ok(None) => Err("the projector has no audio encoder".to_string()),
        Err(e) => Err(format!("the projector's audio encoder is unusable: {e}")),
    };
    Ok(Projector {
        model: Arc::new(model),
        preprocess,
        image_begin,
        image_end,
        name,
        audio,
        bytes: widened,
    })
}

fn keep_alive_of(model: &VisionModel) -> Arc<dyn std::any::Any + Send + Sync> {
    Arc::clone(model.keep_alive.as_ref().expect("set by load_parsed"))
}

/// The audio encoder's configuration the file describes, validated; None when
/// it has no audio encoder.
pub fn parse_audio_config(file: &Gguf) -> Result<Option<AudioConfig>> {
    if file.get_bool("clip.has_audio_encoder") != Some(true) {
        return Ok(None);
    }
    let kind = match file.get_str("clip.audio.projector_type") {
        Some(b"gemma4a") => AudioKind::Gemma4A,
        Some(b"gemma4ua") => AudioKind::Gemma4UA,
        Some(other) => {
            return fail(format!(
                "audio projector type '{}' is not supported (gemma4a and gemma4ua are)",
                String::from_utf8_lossy(other)
            ));
        }
        None => return fail("missing metadata 'clip.audio.projector_type'"),
    };
    let output_dim = require_u32(file, "clip.audio.projection_dim")?;
    if output_dim == 0 || output_dim > MAX_OUTPUT_DIM {
        return fail("unsupported audio projection width");
    }
    // llama.cpp's constant for both (the files' layer_norm_epsilon is a conversion mistake).
    let eps = 1e-6;
    if kind == AudioKind::Gemma4UA {
        return Ok(Some(AudioConfig {
            kind,
            feature_dim: GEMMA4UA_FRAME,
            embedding_dim: GEMMA4UA_FRAME,
            head_count: 0,
            feed_forward_dim: 0,
            layer_count: 0,
            conv_channels: [0, 0],
            conv_kernel: 0,
            hidden_dim: GEMMA4UA_FRAME,
            output_dim,
            eps,
        }));
    }
    let embd = require_u32(file, "clip.audio.embedding_length")?;
    let heads = require_u32(file, "clip.audio.attention.head_count")?;
    let ff = require_u32(file, "clip.audio.feed_forward_length")?;
    let layers = require_u32(file, "clip.audio.block_count")?;
    let mel = require_u32(file, "clip.audio.num_mel_bins")?;
    if embd == 0 || embd > MAX_VISION_EMBD || heads == 0 || embd % heads != 0 || embd / heads > MAX_VISION_HEAD_DIM {
        return fail("unsupported audio embedding width or head count");
    }
    if embd % 2 != 0 {
        return fail("the audio embedding width must be even (sine and cosine halves)");
    }
    if ff == 0 || ff > MAX_VISION_FF || layers == 0 || layers > MAX_VISION_LAYERS {
        return fail("unsupported audio MLP width or block count");
    }
    if mel == 0 || mel > MAX_MEL_BINS {
        return fail("the mel bin count must be in [1, 256]");
    }
    // The shapes the metadata does not give: the convolutions' channels, the
    // depthwise kernel, the conformer's output width.
    let dims = |name: &str| -> Result<Vec<u64>> {
        match file.tensor(name) {
            Some(t) => Ok(t.dims.clone()),
            None => fail(format!("missing tensor '{name}'")),
        }
    };
    let conv0 = dims("a.conv1d.0.weight")?;
    let conv1 = dims("a.conv1d.1.weight")?;
    let channels_ok = |c: u64| c > 0 && c <= MAX_CONV_CHANNELS;
    if conv0.len() != 4 || conv0[..3] != [3, 3, 1] || !channels_ok(conv0[3]) {
        return fail("tensor 'a.conv1d.0.weight' is not a 3 x 3 convolution of one channel");
    }
    if conv1.len() != 4 || conv1[..3] != [3, 3, conv0[3]] || !channels_ok(conv1[3]) {
        return fail("tensor 'a.conv1d.1.weight' is not a 3 x 3 convolution of the first's channels");
    }
    let dw = dims("a.blk.0.conv_dw.weight")?;
    if dw.len() != 2 || dw[0] == 0 || dw[0] > MAX_CONV_KERNEL || dw[1] != u64::from(embd) {
        return fail("tensor 'a.blk.0.conv_dw.weight' is not a depthwise kernel of the width");
    }
    let out = dims("a.pre_encode.out.weight")?;
    if out.len() != 2 || out[0] != u64::from(embd) || out[1] == 0 || out[1] > u64::from(MAX_VISION_EMBD) {
        return fail("tensor 'a.pre_encode.out.weight' has an unexpected shape");
    }
    Ok(Some(AudioConfig {
        kind,
        feature_dim: mel,
        embedding_dim: embd,
        head_count: heads,
        feed_forward_dim: ff,
        layer_count: layers,
        conv_channels: [conv0[3] as u32, conv1[3] as u32],
        conv_kernel: dw[0] as u32,
        hidden_dim: out[1] as u32,
        output_dim,
        eps,
    }))
}

/// Loads and checks the audio encoder, if the file has one.
///
/// # Safety
/// As `load_parsed`.
unsafe fn load_audio(file: &Gguf, keep_alive: Arc<dyn std::any::Any + Send + Sync>) -> Result<Option<AudioModel>> {
    let Some(config) = parse_audio_config(file)? else {
        return Ok(None);
    };
    let mut l = Loader {
        file,
        owned: Vec::new(),
    };
    let mut m = AudioModel {
        conv: [Floats::EMPTY; 2],
        conv_norm: [Floats::EMPTY; 2],
        input_projection: Linear::NONE,
        layers: Vec::new(),
        output_projection: Linear::NONE,
        soft_emb_norm: Floats::EMPTY,
        projection: Linear::NONE,
        owned: Vec::new(),
        keep_alive: None,
        config,
    };
    let c = m.config.clone();
    match c.kind {
        AudioKind::Gemma4UA => {
            // llama.cpp's gemma4ua multiplies without clamps.
            m.projection = l.linear(
                "mm.a.input_projection",
                c.output_dim as usize,
                c.feature_dim as usize,
                false,
            )?;
        }
        AudioKind::Gemma4A => load_gemma4a(&mut l, &mut m)?,
    }
    m.owned = std::mem::take(&mut l.owned);
    m.keep_alive = Some(keep_alive);
    Ok(Some(m))
}

fn load_gemma4a(l: &mut Loader, m: &mut AudioModel) -> Result<()> {
    let c = m.config.clone();
    let embd = c.embedding_dim as usize;
    let ff = c.feed_forward_dim as usize;
    let d = c.head_dim();
    let kernel = c.conv_kernel as usize;
    // What llama.cpp's graph would also use that no file has: refused rather than ignored.
    let mut unsupported = vec![
        "a.conv1d.0.bias".to_string(),
        "a.conv1d.1.bias".to_string(),
        "a.input_projection.bias".to_string(),
    ];
    for i in 0..c.layer_count {
        for part in ["per_dim_k_scale.weight", "attn_out.bias", "conv_dw.bias"] {
            unsupported.push(format!("a.blk.{i}.{part}"));
        }
    }
    if let Some(name) = unsupported.iter().find(|n| l.file.tensor(n).is_some()) {
        return fail(format!("tensor '{name}' is not supported"));
    }
    let mut channels = 1usize;
    let mut freq = c.feature_dim as usize;
    for i in 0..2 {
        let out = c.conv_channels[i] as usize;
        let t = l.tensor(&format!("a.conv1d.{i}.weight"))?;
        m.conv[i] = l.floats(t, out * channels * 9)?;
        m.conv_norm[i] = l.vector(&format!("a.conv1d.{i}.norm.weight"), out)?;
        channels = out;
        freq = brisk_engine::audio::conv_out(freq);
    }
    m.input_projection = l.clamped("a.input_projection", embd, channels * freq)?;
    for i in 0..c.layer_count {
        let n = |s: &str| format!("a.blk.{i}.{s}");
        let dw = {
            let name = n("conv_dw.weight");
            let t = l.tensor(&name)?;
            if t.dims != [kernel as u64, embd as u64] {
                return fail(format!("tensor '{name}' has an unexpected shape"));
            }
            l.floats(t, kernel * embd)?
        };
        m.layers.push(AudioLayer {
            ffn_norm: l.vector(&n("ffn_norm.weight"), embd)?,
            ffn_up: l.clamped(&n("ffn_up"), ff, embd)?,
            ffn_down: l.clamped(&n("ffn_down"), embd, ff)?,
            ffn_post_norm: l.vector(&n("ffn_post_norm.weight"), embd)?,
            attn_pre_norm: l.vector(&n("attn_pre_norm.weight"), embd)?,
            q: l.clamped(&n("attn_q"), embd, embd)?,
            k: l.clamped(&n("attn_k"), embd, embd)?,
            v: l.clamped(&n("attn_v"), embd, embd)?,
            per_dim_scale: l.vector(&n("per_dim_scale.weight"), d)?,
            k_rel: l.clamped(&n("attn_k_rel"), embd, embd)?,
            out: l.clamped(&n("attn_out"), embd, embd)?,
            attn_post_norm: l.vector(&n("attn_post_norm.weight"), embd)?,
            // The GGUF names of the two convolution norms are swapped (llama.cpp loads them crosswise).
            conv_pre_norm: l.vector(&n("conv_norm.weight"), embd)?,
            conv_pw1: l.clamped(&n("conv_pw1"), 2 * embd, embd)?,
            conv_dw: dw,
            conv_post_norm: l.vector(&n("norm_conv.weight"), embd)?,
            conv_pw2: l.clamped(&n("conv_pw2"), embd, embd)?,
            ffn_norm_1: l.vector(&n("ffn_norm_1.weight"), embd)?,
            ffn_up_1: l.clamped(&n("ffn_up_1"), ff, embd)?,
            ffn_down_1: l.clamped(&n("ffn_down_1"), embd, ff)?,
            ffn_post_norm_1: l.vector(&n("ffn_post_norm_1.weight"), embd)?,
            ln2: l.vector(&n("ln2.weight"), embd)?,
        });
    }
    let hidden = c.hidden_dim as usize;
    m.output_projection = l.clamped("a.pre_encode.out", hidden, embd)?;
    m.output_projection.bias = l.vector("a.pre_encode.out.bias", hidden)?;
    if l.file.tensor("mm.a.soft_emb_norm.weight").is_some() {
        m.soft_emb_norm = l.vector("mm.a.soft_emb_norm.weight", hidden)?;
    }
    m.projection = l.clamped("mm.a.input_projection", c.output_dim as usize, hidden)?;
    Ok(())
}

/// A model with only the configuration (the parts filled in by the loaders).
fn bare(config: VisionConfig) -> VisionModel {
    VisionModel {
        config,
        patch: Linear::NONE,
        position: Floats::EMPTY,
        class: Floats::EMPTY,
        pre_ln_weight: Floats::EMPTY,
        pre_ln_bias: Floats::EMPTY,
        patch_norms: [(Floats::EMPTY, Floats::EMPTY); 3],
        std_bias: Floats::EMPTY,
        std_scale: Floats::EMPTY,
        layers: Vec::new(),
        post_ln_weight: Floats::EMPTY,
        post_ln_bias: Floats::EMPTY,
        merger_in: Linear::NONE,
        merger_mid: Linear::NONE,
        merger_out: Linear::NONE,
        owned: Vec::new(),
        keep_alive: None,
    }
}

/// The patch convolution's kernel (GGUF dims {p, p, 3, embd}) as an embd x 3 p^2 matrix.
fn patch_kernel(l: &mut Loader, name: &str, p: usize, embd: usize) -> Result<Linear> {
    let t = l.tensor(name)?;
    if t.dims != [p as u64, p as u64, 3, embd as u64] {
        return fail(format!("tensor '{name}' has an unexpected shape"));
    }
    Ok(Linear {
        weight: Weight::F32(l.floats(t, embd * 3 * p * p)?),
        bias: Floats::EMPTY,
        rows: embd,
        cols: 3 * p * p,
        clamp: None,
    })
}

fn load_gemma4v(l: &mut Loader, config: VisionConfig) -> Result<VisionModel> {
    let embd = config.embedding_dim as usize;
    let d = config.head_dim();
    let ff = config.feed_forward_dim as usize;
    let p = config.patch_size as usize;
    let side = config.position_side as usize;
    let mut m = bare(config);
    m.patch = patch_kernel(l, "v.patch_embd.weight", p, embd)?;
    m.position = {
        let t = l.tensor("v.position_embd.weight")?;
        if t.dims != [embd as u64, side as u64, 2] {
            return fail("tensor 'v.position_embd.weight' has an unexpected shape");
        }
        l.floats(t, 2 * side * embd)?
    };
    for i in 0..m.config.layer_count {
        let n = |s: &str| format!("v.blk.{i}.{s}");
        m.layers.push(VisionLayer {
            ln1_weight: l.vector(&n("ln1.weight"), embd)?,
            q: l.clamped(&n("attn_q"), embd, embd)?,
            k: l.clamped(&n("attn_k"), embd, embd)?,
            v: l.clamped(&n("attn_v"), embd, embd)?,
            q_norm: l.vector(&n("attn_q_norm.weight"), d)?,
            k_norm: l.vector(&n("attn_k_norm.weight"), d)?,
            out: l.clamped(&n("attn_out"), embd, embd)?,
            attn_post_norm: l.vector(&n("attn_post_norm.weight"), embd)?,
            ln2_weight: l.vector(&n("ln2.weight"), embd)?,
            gate: l.clamped(&n("ffn_gate"), ff, embd)?,
            up: l.clamped(&n("ffn_up"), ff, embd)?,
            down: l.clamped(&n("ffn_down"), embd, ff)?,
            ffn_post_norm: l.vector(&n("ffn_post_norm.weight"), embd)?,
            ..VisionLayer::empty()
        });
    }
    if l.file.tensor("v.std_bias").is_some() || l.file.tensor("v.std_scale").is_some() {
        m.std_bias = l.vector("v.std_bias", embd)?;
        m.std_scale = l.vector("v.std_scale", embd)?;
    }
    m.merger_out = l.clamped("mm.input_projection", m.config.output_dim as usize, embd)?;
    Ok(m)
}

fn load_gemma4uv(l: &mut Loader, config: VisionConfig) -> Result<VisionModel> {
    let embd = config.embedding_dim as usize;
    let p = config.patch_size as usize;
    let side = config.position_side as usize;
    let patch_dim = 3 * p * p;
    let mut m = bare(config);
    m.patch = l.linear("v.patch_embd", embd, patch_dim, true)?;
    m.position = {
        let t = l.tensor("v.position_embd.weight")?;
        if t.dims != [embd as u64, side as u64, 2] {
            return fail("tensor 'v.position_embd.weight' has an unexpected shape");
        }
        l.floats(t, 2 * side * embd)?
    };
    for (i, dim) in [(1, patch_dim), (2, embd), (3, embd)] {
        m.patch_norms[i - 1] = (
            l.vector(&format!("v.patch_norm.{i}.weight"), dim)?,
            l.vector(&format!("v.patch_norm.{i}.bias"), dim)?,
        );
    }
    m.merger_out = l.linear("mm.input_projection", m.config.output_dim as usize, embd, false)?;
    Ok(m)
}

/// Muse Glimmer: the two temporal patch kernels summed (a still image is two
/// identical frames), the positions, the ViT's LayerNorms and blocks, and the
/// three-layer adapter (mm.0, mm.1, mm.2).
fn load_muse_glimmer(l: &mut Loader, config: VisionConfig) -> Result<VisionModel> {
    let embd = config.embedding_dim as usize;
    let ff = config.feed_forward_dim as usize;
    let p = config.patch_size as usize;
    let side = config.position_side as usize;
    let merged = config.merged_dim();
    let out_dim = config.output_dim as usize;
    let mut m = bare(config);
    let k0 = patch_kernel(l, "v.patch_embd.weight", p, embd)?;
    let k1 = patch_kernel(l, "v.patch_embd.weight.1", p, embd)?;
    let (Weight::F32(a), Weight::F32(b)) = (k0.weight, k1.weight) else {
        return fail("the patch kernels are not float");
    };
    let sum: Box<[f32]> = a.as_slice().iter().zip(b.as_slice()).map(|(x, y)| x + y).collect();
    m.patch = Linear {
        weight: Weight::F32(l.own(sum)),
        ..k0
    };
    m.position = {
        let t = l.tensor("v.position_embd.weight")?;
        if t.dims != [embd as u64, (side * side) as u64] {
            return fail("tensor 'v.position_embd.weight' has an unexpected shape");
        }
        l.floats(t, side * side * embd)?
    };
    m.pre_ln_weight = l.vector("v.pre_ln.weight", embd)?;
    m.pre_ln_bias = l.vector("v.pre_ln.bias", embd)?;
    m.post_ln_weight = l.vector("v.post_ln.weight", embd)?;
    m.post_ln_bias = l.vector("v.post_ln.bias", embd)?;
    for i in 0..m.config.layer_count {
        let n = |s: &str| format!("v.blk.{i}.{s}");
        m.layers.push(VisionLayer {
            ln1_weight: l.vector(&n("ln1.weight"), embd)?,
            ln1_bias: l.vector(&n("ln1.bias"), embd)?,
            q: l.linear(&n("attn_q"), embd, embd, true)?,
            k: l.linear(&n("attn_k"), embd, embd, true)?,
            v: l.linear(&n("attn_v"), embd, embd, true)?,
            out: l.linear(&n("attn_out"), embd, embd, true)?,
            ln2_weight: l.vector(&n("ln2.weight"), embd)?,
            ln2_bias: l.vector(&n("ln2.bias"), embd)?,
            up: l.linear(&n("ffn_up"), ff, embd, true)?,
            down: l.linear(&n("ffn_down"), embd, ff, true)?,
            ..VisionLayer::empty()
        });
    }
    let width = |l: &Loader, name: &str, cols: usize| -> Result<usize> {
        let t = l.tensor(name)?;
        if t.dims.len() != 2 || t.dims[0] != cols as u64 || t.dims[1] == 0 || t.dims[1] > u64::from(MAX_VISION_FF) {
            return fail(format!("tensor '{name}' has an unexpected shape"));
        }
        Ok(t.dims[1] as usize)
    };
    let h0 = width(l, "mm.0.weight", merged)?;
    let h1 = width(l, "mm.1.weight", h0)?;
    m.merger_in = l.linear("mm.0", h0, merged, false)?;
    m.merger_mid = l.linear("mm.1", h1, h0, false)?;
    m.merger_out = l.linear("mm.2", out_dim, h1, false)?;
    Ok(m)
}

fn load_inkling(l: &mut Loader, config: VisionConfig) -> Result<VisionModel> {
    let embd = config.embedding_dim as usize;
    let ff = config.feed_forward_dim as usize;
    let p = config.patch_size as usize;
    let side = config.position_side as usize;
    let merged = config.merged_dim();
    let mut m = bare(config);
    m.patch = patch_kernel(l, "v.patch_embd.weight", p, embd)?;
    if l.file.tensor("v.patch_embd.bias").is_some() {
        m.patch.bias = l.vector("v.patch_embd.bias", embd)?;
    }
    m.position = {
        let t = l.tensor("v.position_embd.weight")?;
        if t.dims != [embd as u64, (side * side) as u64] {
            return fail("tensor 'v.position_embd.weight' has an unexpected shape");
        }
        l.floats(t, side * side * embd)?
    };
    // The class token: its embedding plus its position, as the graph adds them.
    let class = l.vector("v.class_embd", embd)?;
    let class_pos = l.vector("v.class_position_embd.weight", embd)?;
    let sum: Box<[f32]> = class
        .as_slice()
        .iter()
        .zip(class_pos.as_slice())
        .map(|(a, b)| a + b)
        .collect();
    m.class = l.own(sum);
    m.pre_ln_weight = l.vector("v.pre_ln.weight", embd)?;
    m.pre_ln_bias = l.vector("v.pre_ln.bias", embd)?;
    for i in 0..m.config.layer_count {
        let n = |s: &str| format!("v.blk.{i}.{s}");
        m.layers.push(VisionLayer {
            ln1_weight: l.vector(&n("ln1.weight"), embd)?,
            ln1_bias: l.vector(&n("ln1.bias"), embd)?,
            q: l.linear(&n("attn_q"), embd, embd, true)?,
            k: l.linear(&n("attn_k"), embd, embd, true)?,
            v: l.linear(&n("attn_v"), embd, embd, true)?,
            out: l.linear(&n("attn_out"), embd, embd, true)?,
            ls1: l.vector(&n("ls1.weight"), embd)?,
            ln2_weight: l.vector(&n("ln2.weight"), embd)?,
            ln2_bias: l.vector(&n("ln2.bias"), embd)?,
            up: l.linear(&n("ffn_up"), ff, embd, true)?,
            down: l.linear(&n("ffn_down"), embd, ff, true)?,
            ls2: l.vector(&n("ls2.weight"), embd)?,
            ..VisionLayer::empty()
        });
    }
    let hidden = {
        let t = l.tensor("mm.1.weight")?;
        if t.dims.len() != 2 || t.dims[0] != merged as u64 || t.dims[1] == 0 || t.dims[1] > u64::from(MAX_VISION_FF) {
            return fail("tensor 'mm.1.weight' has an unexpected shape");
        }
        t.dims[1] as usize
    };
    let bias1 = l.file.tensor("mm.1.bias").is_some();
    let bias2 = l.file.tensor("mm.2.bias").is_some();
    m.merger_in = l.linear("mm.1", hidden, merged, bias1)?;
    m.merger_out = l.linear("mm.2", m.config.output_dim as usize, hidden, bias2)?;
    Ok(m)
}

fn load_qwen(l: &mut Loader, config: VisionConfig) -> Result<VisionModel> {
    let embd = config.embedding_dim as usize;
    let p = config.patch_size as usize;
    let patch_dim = 3 * p * p;
    // The two temporal kernels of the patch convolution, summed: a still image is
    // two identical frames. GGUF dims {p, p, 3, embd}: (column, row, channel) per output.
    let mut patch = vec![0.0f32; embd * patch_dim].into_boxed_slice();
    for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        let t = l.tensor(name)?;
        if t.dims != [p as u64, p as u64, 3, embd as u64] {
            return fail(format!("tensor '{name}' has an unexpected shape"));
        }
        let values = l.widened(t, embd * patch_dim)?;
        for (s, v) in patch.iter_mut().zip(values.iter()) {
            *s += v;
        }
    }
    let patch = Linear {
        weight: Weight::F32(l.own(patch)),
        bias: l.vector("v.patch_embd.bias", embd)?,
        rows: embd,
        cols: patch_dim,
        clamp: None,
    };
    let side = config.position_side as usize;
    let position = {
        let t = l.tensor("v.position_embd.weight")?;
        if t.dims != [embd as u64, (side * side) as u64] {
            return fail("tensor 'v.position_embd.weight' has an unexpected shape");
        }
        l.floats(t, side * side * embd)?
    };
    let ff = config.feed_forward_dim as usize;
    let mut layers = Vec::with_capacity(config.layer_count as usize);
    for i in 0..config.layer_count {
        let n = |s: &str| format!("v.blk.{i}.{s}");
        layers.push(VisionLayer {
            ln1_weight: l.vector(&n("ln1.weight"), embd)?,
            ln1_bias: l.vector(&n("ln1.bias"), embd)?,
            qkv: l.linear(&n("attn_qkv"), 3 * embd, embd, true)?,
            out: l.linear(&n("attn_out"), embd, embd, true)?,
            ln2_weight: l.vector(&n("ln2.weight"), embd)?,
            ln2_bias: l.vector(&n("ln2.bias"), embd)?,
            up: l.linear(&n("ffn_up"), ff, embd, true)?,
            down: l.linear(&n("ffn_down"), embd, ff, true)?,
            ..VisionLayer::empty()
        });
    }
    let merged = config.merged_dim();
    let out_dim = config.output_dim as usize;
    let mut m = bare(config);
    m.patch = patch;
    m.position = position;
    m.layers = layers;
    m.post_ln_weight = l.vector("v.post_ln.weight", embd)?;
    m.post_ln_bias = l.vector("v.post_ln.bias", embd)?;
    m.merger_in = l.linear("mm.0", merged, merged, true)?;
    m.merger_out = l.linear("mm.2", out_dim, merged, true)?;
    Ok(m)
}

impl Projector {
    /// The audio encoder, if the language model can take its rows.
    pub fn audio_for(&self, c: &ModelConfig) -> Result<&Audio> {
        let audio = match &self.audio {
            Ok(a) => a,
            Err(e) => return fail(e),
        };
        if c.architecture != Architecture::Gemma4 || c.mtp {
            return fail("an audio projector is for Gemma 4 models");
        }
        if audio.model.config.output_dim != c.embedding_dim {
            return fail(format!(
                "the projector's audio output ({}) does not match the model's embedding width ({})",
                audio.model.config.output_dim, c.embedding_dim
            ));
        }
        Ok(audio)
    }

    /// Whether the language model can take this projector's images.
    pub fn check_model(&self, c: &ModelConfig) -> Result<()> {
        let kind = self.model.config.kind;
        match kind {
            ProjectorKind::Qwen3VlMerger => {
                if !matches!(c.architecture, Architecture::Qwen35 | Architecture::Qwen4) || c.mtp {
                    return fail("a qwen3vl_merger projector is for Qwen3.5 and Qwen4 models");
                }
                if c.rope_sections.iter().all(|&s| s == 0) {
                    return fail(
                        "the model has no multi-section rotary positions (rope.dimension_sections) for images",
                    );
                }
            }
            ProjectorKind::Gemma4V | ProjectorKind::Gemma4UV => {
                if c.architecture != Architecture::Gemma4 || c.mtp {
                    return fail(format!("a {} projector is for Gemma 4 models", kind.name()));
                }
            }
            ProjectorKind::Inkling2V => {
                if c.architecture != Architecture::Inkling2 || c.mtp {
                    return fail("an inkling2v projector is for Inkling 2 models");
                }
            }
            ProjectorKind::MuseGlimmer => {
                if c.architecture != Architecture::Glimmer {
                    return fail("a muse-glimmer-1.5 projector is for Muse Glimmer models");
                }
            }
        }
        if self.model.config.output_dim != c.embedding_dim {
            return fail(format!(
                "the projector's output ({}) does not match the model's embedding width ({})",
                self.model.config.output_dim, c.embedding_dim
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    enum Val {
        U32(u32),
        F32(f32),
        Bool(bool),
        Str(&'static str),
        ArrF32(Vec<f32>),
        ArrBool(Vec<bool>),
    }

    /// A projector file under construction: metadata, and tensors (F32 = 0 or F16 = 1).
    #[derive(Clone)]
    struct Builder {
        kv: Vec<(String, Val)>,
        tensors: Vec<(String, Vec<u64>, u32)>,
        /// Tensors whose values are given (the rest are a pattern).
        values: Vec<(String, Vec<f32>)>,
    }

    impl Builder {
        fn set(mut self, key: &str, v: Val) -> Builder {
            match self.kv.iter_mut().find(|(k, _)| k == key) {
                Some(e) => e.1 = v,
                None => self.kv.push((key.to_string(), v)),
            }
            self
        }

        fn unset(mut self, key: &str) -> Builder {
            self.kv.retain(|(k, _)| k != key);
            self
        }

        fn tensor(mut self, name: &str, dims: &[u64], kind: u32) -> Builder {
            self.tensors.retain(|(n, _, _)| n != name);
            self.tensors.push((name.to_string(), dims.to_vec(), kind));
            self
        }

        fn untensor(mut self, name: &str) -> Builder {
            self.tensors.retain(|(n, _, _)| n != name);
            self
        }

        /// An F32 tensor with the given values.
        fn valued(mut self, name: &str, dims: &[u64], values: &[f32]) -> Builder {
            self = self.tensor(name, dims, 0);
            self.values.retain(|(n, _)| n != name);
            self.values.push((name.to_string(), values.to_vec()));
            self
        }

        fn bytes(&self) -> Vec<u8> {
            fn string(b: &mut Vec<u8>, s: &str) {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            }
            let mut b = b"GGUF".to_vec();
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            b.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
            for (k, v) in &self.kv {
                string(&mut b, k);
                match v {
                    Val::U32(x) => {
                        b.extend_from_slice(&4u32.to_le_bytes());
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    Val::F32(x) => {
                        b.extend_from_slice(&6u32.to_le_bytes());
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    Val::Bool(x) => {
                        b.extend_from_slice(&7u32.to_le_bytes());
                        b.push(u8::from(*x));
                    }
                    Val::Str(s) => {
                        b.extend_from_slice(&8u32.to_le_bytes());
                        string(&mut b, s);
                    }
                    Val::ArrF32(a) => {
                        b.extend_from_slice(&9u32.to_le_bytes());
                        b.extend_from_slice(&6u32.to_le_bytes());
                        b.extend_from_slice(&(a.len() as u64).to_le_bytes());
                        a.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
                    }
                    Val::ArrBool(a) => {
                        b.extend_from_slice(&9u32.to_le_bytes());
                        b.extend_from_slice(&7u32.to_le_bytes());
                        b.extend_from_slice(&(a.len() as u64).to_le_bytes());
                        a.iter().for_each(|&x| b.push(u8::from(x)));
                    }
                }
            }
            let width = |kind: u32| if kind == 1 { 2 } else { 4 };
            let mut offset = 0u64;
            for (name, dims, kind) in &self.tensors {
                string(&mut b, name);
                b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                dims.iter().for_each(|d| b.extend_from_slice(&d.to_le_bytes()));
                b.extend_from_slice(&kind.to_le_bytes());
                b.extend_from_slice(&offset.to_le_bytes());
                offset += (dims.iter().product::<u64>() * width(*kind)).next_multiple_of(32);
            }
            while b.len() % 32 != 0 {
                b.push(0);
            }
            for (i, (name, dims, kind)) in self.tensors.iter().enumerate() {
                let n = dims.iter().product::<u64>();
                let given = self.values.iter().find(|(v, _)| v == name).map(|(_, v)| v);
                for j in 0..n {
                    let v = match given {
                        Some(g) => g[j as usize % g.len()],
                        None => 0.01 * ((i as u64 * 7 + j) % 13) as f32,
                    };
                    if *kind == 1 {
                        b.extend_from_slice(&half::float_to_half(v).to_le_bytes());
                    } else {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                }
                while b.len() % 32 != 0 {
                    b.push(0);
                }
            }
            b
        }

        fn config(&self) -> Result<(VisionConfig, Preprocess)> {
            let bytes = self.bytes();
            let file = Gguf::parse(&bytes).map_err(|e| e.to_string())?;
            parse_config(&file)
        }

        fn error(&self) -> String {
            match self.config() {
                Ok(c) => panic!("parsed: {:?}", c.0),
                Err(e) => e,
            }
        }

        fn load(&self, name: &str) -> Result<Projector> {
            let path = std::env::temp_dir().join(format!("brisk-projector-test-{}-{name}.gguf", std::process::id()));
            std::fs::write(&path, self.bytes()).unwrap();
            let result = load(path.to_str().unwrap());
            let _ = std::fs::remove_file(&path);
            result
        }
    }

    /// A tiny qwen3vl_merger: 16 wide, 2 heads, MLP 24, 1 block, patches of 2, output 8, a 3 x 3 position grid.
    fn tiny(kind: u32) -> Builder {
        let mut b = Builder {
            kv: Vec::new(),
            tensors: Vec::new(),
            values: Vec::new(),
        }
        .set("general.architecture", Val::Str("clip"))
        .set("clip.has_vision_encoder", Val::Bool(true))
        .set("clip.projector_type", Val::Str("qwen3vl_merger"))
        .set("clip.vision.embedding_length", Val::U32(16))
        .set("clip.vision.attention.head_count", Val::U32(2))
        .set("clip.vision.feed_forward_length", Val::U32(24))
        .set("clip.vision.block_count", Val::U32(1))
        .set("clip.vision.patch_size", Val::U32(2))
        .set("clip.vision.spatial_merge_size", Val::U32(2))
        .set("clip.vision.projection_dim", Val::U32(8))
        .set("clip.vision.attention.layer_norm_epsilon", Val::F32(1e-6))
        .set("clip.use_gelu", Val::Bool(true))
        .set("clip.vision.image_mean", Val::ArrF32(vec![0.5; 3]))
        .set("clip.vision.image_std", Val::ArrF32(vec![0.5; 3]))
        .set("clip.vision.is_deepstack_layers", Val::ArrBool(vec![false]))
        .tensor("v.patch_embd.weight", &[2, 2, 3, 16], kind)
        .tensor("v.patch_embd.weight.1", &[2, 2, 3, 16], kind)
        .tensor("v.patch_embd.bias", &[16], 0)
        .tensor("v.position_embd.weight", &[16, 9], 0)
        .tensor("v.post_ln.weight", &[16], 0)
        .tensor("v.post_ln.bias", &[16], 0)
        .tensor("mm.0.weight", &[64, 64], kind)
        .tensor("mm.0.bias", &[64], 0)
        .tensor("mm.2.weight", &[64, 8], kind)
        .tensor("mm.2.bias", &[8], 0);
        for (name, dims) in [
            ("ln1.weight", vec![16]),
            ("ln1.bias", vec![16]),
            ("ln2.weight", vec![16]),
            ("ln2.bias", vec![16]),
            ("attn_qkv.weight", vec![16, 48]),
            ("attn_qkv.bias", vec![48]),
            ("attn_out.weight", vec![16, 16]),
            ("attn_out.bias", vec![16]),
            ("ffn_up.weight", vec![16, 24]),
            ("ffn_up.bias", vec![24]),
            ("ffn_down.weight", vec![24, 16]),
            ("ffn_down.bias", vec![16]),
        ] {
            let k = if dims.len() == 2 { kind } else { 0 };
            b = b.tensor(&format!("v.blk.0.{name}"), &dims, k);
        }
        b
    }

    #[test]
    fn parses_and_loads_a_projector() {
        let (c, p) = tiny(0).config().unwrap();
        assert_eq!(
            (c.embedding_dim, c.head_dim(), c.merged_dim(), c.position_side),
            (16, 8, 64, 3)
        );
        assert_eq!((p.align, p.min_pixels, p.max_pixels), (4, 8 * 16, 4096 * 16));
        for kind in [0, 1] {
            let proj = tiny(kind).load(&format!("ok{kind}")).unwrap();
            assert_eq!(proj.model.layers.len(), 1);
            assert_eq!(proj.image_begin, "<|vision_start|>");
            // and it encodes: a 4 x 4 image is one merged token
            let img = crate::image::Rgb {
                width: 9,
                height: 5,
                data: vec![128; 9 * 5 * 3],
            };
            let mut encoder = crate::multimodal::encoder_for(&proj, 1, None).unwrap();
            let e = crate::multimodal::encode(&proj, &img, &mut *encoder).unwrap();
            assert_eq!(e.embeddings.dim, 8);
            assert!(e.embeddings.data.iter().all(|v| v.is_finite()));
        }
        // the file's own pixel budget
        let (_, p) = tiny(0)
            .set("clip.vision.image_min_pixels", Val::U32(64))
            .set("clip.vision.image_max_pixels", Val::U32(1024))
            .config()
            .unwrap();
        assert_eq!((p.min_pixels, p.max_pixels), (64, 1024));
    }

    #[test]
    fn hostile_projectors_fail_cleanly() {
        let cases: Vec<(Builder, &str)> = vec![
            (
                tiny(0).set("general.architecture", Val::Str("llama")),
                "not a projector file",
            ),
            (
                tiny(0).set("clip.has_vision_encoder", Val::Bool(false)),
                "no vision encoder",
            ),
            (
                tiny(0).set("clip.projector_type", Val::Str("llava")),
                "'llava' is not supported",
            ),
            (tiny(0).unset("clip.projector_type"), "clip.projector_type"),
            (tiny(0).unset("clip.vision.embedding_length"), "missing metadata"),
            (
                tiny(0).set("clip.vision.embedding_length", Val::F32(16.0)),
                "missing metadata",
            ),
            (
                tiny(0).set("clip.vision.attention.head_count", Val::U32(0)),
                "head count",
            ),
            (
                tiny(0).set("clip.vision.attention.head_count", Val::U32(3)),
                "head count",
            ),
            (
                tiny(0).set("clip.vision.attention.head_count", Val::U32(8)),
                "multiple of 4",
            ),
            (
                tiny(0).set("clip.vision.embedding_length", Val::U32(1 << 20)),
                "embedding width",
            ),
            (tiny(0).set("clip.vision.block_count", Val::U32(0)), "block count"),
            (
                tiny(0).set("clip.vision.block_count", Val::U32(u32::MAX)),
                "block count",
            ),
            (
                tiny(0).set("clip.vision.feed_forward_length", Val::U32(u32::MAX)),
                "MLP width",
            ),
            (tiny(0).set("clip.vision.patch_size", Val::U32(0)), "patch size"),
            (tiny(0).set("clip.vision.patch_size", Val::U32(1 << 30)), "patch size"),
            (
                tiny(0).set("clip.vision.spatial_merge_size", Val::U32(3)),
                "merge_size must be 2",
            ),
            (
                tiny(0).set("clip.vision.projection_dim", Val::U32(0)),
                "projection width",
            ),
            (
                tiny(0).set("clip.vision.attention.layer_norm_epsilon", Val::F32(f32::NAN)),
                "epsilon",
            ),
            (
                tiny(0).set("clip.vision.attention.layer_norm_epsilon", Val::F32(-1.0)),
                "epsilon",
            ),
            (tiny(0).set("clip.use_gelu", Val::Bool(false)), "GELU"),
            (
                tiny(0).set("clip.vision.is_deepstack_layers", Val::ArrBool(vec![true])),
                "deepstack",
            ),
            (
                tiny(0).set("clip.vision.image_mean", Val::ArrF32(vec![0.5; 2])),
                "three floats",
            ),
            (tiny(0).set("clip.vision.image_mean", Val::U32(1)), "image_mean"),
            (
                tiny(0).set("clip.vision.image_std", Val::ArrF32(vec![0.5, 0.0, 0.5])),
                "has a zero",
            ),
            (
                tiny(0).set("clip.vision.image_std", Val::ArrF32(vec![0.5, f32::INFINITY, 0.5])),
                "not finite",
            ),
            (tiny(0).tensor("v.position_embd.weight", &[16, 8], 0), "square grid"),
            (tiny(0).tensor("v.position_embd.weight", &[16], 0), "square grid"),
            (tiny(0).untensor("v.position_embd.weight"), "missing tensor"),
            (tiny(0).set("clip.vision.image_max_pixels", Val::U32(8)), "budget"),
            (tiny(0).set("clip.vision.image_min_pixels", Val::U32(1 << 20)), "budget"),
            (
                tiny(0).set("clip.vision.image_max_pixels", Val::U32(u32::MAX)),
                "budget",
            ),
            (
                tiny(0).set("clip.vision.image_max_pixels", Val::U32((1 << 24) + 1)),
                "budget",
            ),
        ];
        for (b, want) in cases {
            let e = b.error();
            assert!(e.starts_with("projector: ") && e.contains(want), "{e:?} lacks {want:?}");
        }
        // what loading checks: the tensors against the configuration
        let load_cases: Vec<(Builder, &str)> = vec![
            (
                tiny(0).untensor("v.patch_embd.weight.1"),
                "missing tensor 'v.patch_embd.weight.1'",
            ),
            (
                tiny(0).tensor("v.patch_embd.weight", &[2, 2, 3, 15], 0),
                "unexpected shape",
            ),
            (
                tiny(0).tensor("v.blk.0.attn_qkv.weight", &[16, 47], 0),
                "unexpected shape",
            ),
            (tiny(0).tensor("v.blk.0.attn_qkv.bias", &[47], 0), "unexpected shape"),
            (tiny(0).tensor("mm.2.weight", &[64, 9], 0), "unexpected shape"),
            (tiny(0).untensor("mm.0.bias"), "missing tensor 'mm.0.bias'"),
            (tiny(0).untensor("v.blk.0.ln2.weight"), "missing tensor"),
            (tiny(0).tensor("v.blk.0.ln1.weight", &[2, 8], 0), "unexpected shape"),
        ];
        for (i, (b, want)) in load_cases.into_iter().enumerate() {
            let e = match b.load(&format!("bad{i}")) {
                Ok(_) => panic!("loaded case {i}"),
                Err(e) => e,
            };
            assert!(e.contains(want), "{e:?} lacks {want:?}");
        }
    }

    fn base(kind: &'static str) -> Builder {
        Builder {
            kv: Vec::new(),
            tensors: Vec::new(),
            values: Vec::new(),
        }
        .set("general.architecture", Val::Str("clip"))
        .set("clip.has_vision_encoder", Val::Bool(true))
        .set("clip.has_audio_encoder", Val::Bool(true))
        .set("clip.vision.projector_type", Val::Str(kind))
        .set("clip.audio.projector_type", Val::Str("gemma4a"))
        .set("clip.vision.embedding_length", Val::U32(16))
        .set("clip.vision.attention.head_count", Val::U32(2))
        .set("clip.vision.feed_forward_length", Val::U32(24))
        .set("clip.vision.block_count", Val::U32(1))
        .set("clip.vision.patch_size", Val::U32(2))
        .set("clip.vision.projection_dim", Val::U32(8))
        .set("clip.vision.attention.layer_norm_epsilon", Val::F32(1e-6))
        .set("clip.vision.image_mean", Val::ArrF32(vec![0.0; 3]))
        .set("clip.vision.image_std", Val::ArrF32(vec![1.0; 3]))
        // an audio encoder's tensor, ignored
        .tensor("a.blk.0.attn_q.weight", &[16, 16], 0)
    }

    /// A tiny gemma4v: 16 wide, 2 heads of 8, MLP 24, 1 block, patches of 2, pooling 3,
    /// output 8; position tables of 3360 (the widest image within 1120 tokens).
    fn tiny_gemma4v() -> Builder {
        let mut b = base("gemma4v")
            .tensor("v.patch_embd.weight", &[2, 2, 3, 16], 0)
            .tensor("v.position_embd.weight", &[16, 3360, 2], 0)
            .tensor("mm.input_projection.weight", &[16, 8], 1);
        for (name, dims) in [
            ("ln1.weight", vec![16]),
            ("ln2.weight", vec![16]),
            ("attn_q.weight", vec![16, 16]),
            ("attn_k.weight", vec![16, 16]),
            ("attn_v.weight", vec![16, 16]),
            ("attn_out.weight", vec![16, 16]),
            ("attn_q_norm.weight", vec![8]),
            ("attn_k_norm.weight", vec![8]),
            ("attn_post_norm.weight", vec![16]),
            ("ffn_post_norm.weight", vec![16]),
            ("ffn_gate.weight", vec![16, 24]),
            ("ffn_up.weight", vec![16, 24]),
            ("ffn_down.weight", vec![24, 16]),
        ] {
            let k = if dims.len() == 2 { 1 } else { 0 };
            b = b.tensor(&format!("v.blk.0.{name}"), &dims, k);
        }
        b.valued("v.blk.0.attn_q.input_min", &[1], &[-2.0])
            .valued("v.blk.0.attn_q.input_max", &[1], &[2.0])
            .valued("v.blk.0.attn_q.output_max", &[1], &[5.0])
    }

    /// A tiny gemma4uv: patches of 2 x 3 = 6 (108 values), no blocks; tables of 512.
    fn tiny_gemma4uv() -> Builder {
        base("gemma4uv")
            .set("clip.vision.block_count", Val::U32(0))
            .set("clip.vision.attention.head_count", Val::U32(0))
            .set("clip.vision.feed_forward_length", Val::U32(0))
            .tensor("v.patch_embd.weight", &[108, 16], 0)
            .tensor("v.patch_embd.bias", &[16], 0)
            .tensor("v.patch_norm.1.weight", &[108], 0)
            .tensor("v.patch_norm.1.bias", &[108], 0)
            .tensor("v.patch_norm.2.weight", &[16], 0)
            .tensor("v.patch_norm.2.bias", &[16], 0)
            .tensor("v.patch_norm.3.weight", &[16], 0)
            .tensor("v.patch_norm.3.bias", &[16], 0)
            .tensor("v.position_embd.weight", &[16, 512, 2], 0)
            .tensor("mm.input_projection.weight", &[16, 8], 0)
    }

    /// A tiny inkling2v: 16 wide, 2 heads, 1 block, patches of 2 merged 2 x 2, a 3 x 3 position grid.
    fn tiny_inkling() -> Builder {
        let mut b = base("inkling2v")
            .unset("clip.has_audio_encoder")
            .unset("clip.audio.projector_type")
            .untensor("a.blk.0.attn_q.weight")
            .set("clip.vision.spatial_merge_size", Val::U32(2))
            .set("clip.vision.attention.layer_norm_epsilon", Val::F32(1e-5))
            .set("clip.vision.image_mean", Val::ArrF32(vec![0.5; 3]))
            .set("clip.vision.image_std", Val::ArrF32(vec![0.5; 3]))
            .tensor("v.class_embd", &[16], 0)
            .tensor("v.class_position_embd.weight", &[16], 0)
            .tensor("v.patch_embd.weight", &[2, 2, 3, 16], 0)
            .tensor("v.position_embd.weight", &[16, 9], 0)
            .tensor("v.pre_ln.weight", &[16], 0)
            .tensor("v.pre_ln.bias", &[16], 0)
            .tensor("mm.1.weight", &[64, 32], 0)
            .tensor("mm.2.weight", &[32, 8], 0);
        for (name, dims) in [
            ("ln1.weight", vec![16]),
            ("ln1.bias", vec![16]),
            ("ln2.weight", vec![16]),
            ("ln2.bias", vec![16]),
            ("ls1.weight", vec![16]),
            ("ls2.weight", vec![16]),
            ("attn_q.weight", vec![16, 16]),
            ("attn_q.bias", vec![16]),
            ("attn_k.weight", vec![16, 16]),
            ("attn_k.bias", vec![16]),
            ("attn_v.weight", vec![16, 16]),
            ("attn_v.bias", vec![16]),
            ("attn_out.weight", vec![16, 16]),
            ("attn_out.bias", vec![16]),
            ("ffn_up.weight", vec![16, 24]),
            ("ffn_up.bias", vec![24]),
            ("ffn_down.weight", vec![24, 16]),
            ("ffn_down.bias", vec![16]),
        ] {
            b = b.tensor(&format!("v.blk.0.{name}"), &dims, 0);
        }
        b
    }

    #[test]
    fn parses_and_loads_gemma4_and_inkling_projectors() {
        let img = crate::image::Rgb {
            width: 9,
            height: 5,
            data: vec![128; 9 * 5 * 3],
        };
        // gemma4v: aligned to 2 x 3 = 6 pixels, 70 to 1120 tokens (512 when the model attends to
        // the image both ways: an output that is not E2B's or E4B's), halves away from zero
        let (c, p) = tiny_gemma4v().config().unwrap();
        assert_eq!(
            (c.kind, c.patch_size, c.merge, c.position_side),
            (ProjectorKind::Gemma4V, 2, 3, 3360)
        );
        assert_eq!(
            (p.align, p.min_pixels, p.max_pixels, p.round_half_even, p.pad),
            (6, 70 * 36, 512 * 36, false, false)
        );
        assert!(c.bidirectional());
        let (c, p) = tiny_gemma4v()
            .set("clip.vision.projection_dim", Val::U32(1536))
            .config()
            .unwrap();
        assert!(!c.bidirectional());
        assert_eq!(p.max_pixels, 1120 * 36);
        let proj = tiny_gemma4v().load("g4v").unwrap();
        assert_eq!((proj.image_begin, proj.image_end), ("<|image>", "<image|>"));
        let q = &proj.model.layers[0].q;
        assert_eq!(
            q.clamp,
            Some(Clamp {
                in_min: -2.0,
                in_max: 2.0,
                out_min: -f32::MAX,
                out_max: 5.0
            })
        );
        assert!(proj.model.layers[0].k.clamp.is_none());
        // gemma4uv: one token per 6-pixel patch; bidirectional, so capped at 512 tokens
        let (c, p) = tiny_gemma4uv().config().unwrap();
        assert_eq!((c.patch_size, c.merge, c.layer_count), (6, 1, 0));
        assert_eq!((p.align, p.max_pixels), (6, 512 * 36));
        let proj_uv = tiny_gemma4uv().load("g4uv").unwrap();
        // inkling2v: padded to 4 pixels, up to 4096 tokens
        let (c, p) = tiny_inkling().config().unwrap();
        assert_eq!((c.kind, c.merge, c.position_side), (ProjectorKind::Inkling2V, 2, 3));
        assert_eq!((p.align, p.min_pixels, p.max_pixels, p.pad), (4, 0, 4096 * 16, true));
        let proj_ink = tiny_inkling().load("ink").unwrap();
        assert_eq!((proj_ink.image_begin, proj_ink.image_end), ("<|content_image|>", ""));
        // each encodes
        // 9 x 5 grows to the 70-token minimum (72 x 42 pixels) for Gemma 4; Inkling pads it to 12 x 8
        for (proj, grid) in [(&proj, (12, 7)), (&proj_uv, (12, 7)), (&proj_ink, (3, 2))] {
            assert_eq!(
                crate::multimodal::grid_of(proj, &img),
                grid,
                "{:?}",
                proj.model.config.kind
            );
            let mut encoder = crate::multimodal::encoder_for(proj, 1, None).unwrap();
            let e = crate::multimodal::encode(proj, &img, &mut *encoder).unwrap().embeddings;
            assert_eq!((e.width, e.height, e.dim), (grid.0, grid.1, 8));
            assert!(e.data.iter().all(|v| v.is_finite()));
        }
        // the older key for the type
        let older = tiny_inkling()
            .unset("clip.vision.projector_type")
            .set("clip.projector_type", Val::Str("inkling2v"));
        assert!(older.config().is_ok());
    }

    #[test]
    fn hostile_gemma4_and_inkling_projectors_fail_cleanly() {
        let cases: Vec<(Builder, &str)> = vec![
            (
                tiny_gemma4v().set("clip.vision.attention.head_count", Val::U32(0)),
                "head count",
            ),
            (
                tiny_gemma4v().set("clip.vision.attention.head_count", Val::U32(8)),
                "multiple of 4",
            ),
            (
                tiny_gemma4v().set("clip.vision.block_count", Val::U32(0)),
                "block count",
            ),
            (tiny_gemma4v().set("clip.vision.patch_size", Val::U32(0)), "patch size"),
            (
                tiny_gemma4v().set("clip.vision.projector.scale_factor", Val::U32(0)),
                "pooling",
            ),
            (
                tiny_gemma4v().set("clip.vision.projector.scale_factor", Val::U32(1 << 20)),
                "pooling",
            ),
            (tiny_gemma4v().set("clip.vision.patch_size", Val::U32(64)), "budget"),
            (
                tiny_gemma4v().tensor("v.position_embd.weight", &[16, 3360], 0),
                "two tables",
            ),
            (
                tiny_gemma4v().tensor("v.position_embd.weight", &[16, 3360, 3], 0),
                "two tables",
            ),
            (
                tiny_gemma4v().tensor("v.position_embd.weight", &[16, 100, 2], 0),
                "shorter",
            ),
            (tiny_gemma4v().untensor("v.position_embd.weight"), "missing tensor"),
            (
                tiny_gemma4v().set("clip.vision.projection_dim", Val::U32(0)),
                "projection width",
            ),
            (
                tiny_gemma4v().set("clip.vision.attention.layer_norm_epsilon", Val::F32(f32::NAN)),
                "epsilon",
            ),
            (
                tiny_gemma4v().set("clip.vision.image_std", Val::ArrF32(vec![1.0, 0.0, 1.0])),
                "has a zero",
            ),
            (
                tiny_gemma4uv().set("clip.vision.embedding_length", Val::U32(0)),
                "embedding width",
            ),
            (
                tiny_gemma4uv().tensor("v.position_embd.weight", &[16, 100, 2], 0),
                "shorter",
            ),
            (
                tiny_inkling().set("clip.vision.spatial_merge_size", Val::U32(1)),
                "spatial_merge_size",
            ),
            (
                tiny_inkling().unset("clip.vision.spatial_merge_size"),
                "spatial_merge_size",
            ),
            (
                tiny_inkling().tensor("v.position_embd.weight", &[16, 8], 0),
                "square grid",
            ),
            (tiny_inkling().set("clip.vision.patch_size", Val::U32(64)), "budget"),
            (
                tiny_inkling().set("clip.vision.feed_forward_length", Val::U32(0)),
                "MLP width",
            ),
        ];
        for (b, want) in cases {
            let e = b.error();
            assert!(e.starts_with("projector: ") && e.contains(want), "{e:?} lacks {want:?}");
        }
        let load_cases: Vec<(Builder, &str)> = vec![
            (
                tiny_gemma4v().untensor("v.blk.0.ffn_gate.weight"),
                "missing tensor 'v.blk.0.ffn_gate.weight'",
            ),
            (
                tiny_gemma4v().tensor("v.blk.0.attn_q_norm.weight", &[16], 0),
                "unexpected shape",
            ),
            (
                tiny_gemma4v().valued("v.blk.0.attn_q.input_min", &[1], &[3.0]),
                "not ranges",
            ),
            (
                tiny_gemma4v().valued("v.blk.0.attn_q.output_max", &[1], &[f32::NAN]),
                "not ranges",
            ),
            (
                tiny_gemma4v().valued("v.blk.0.attn_q.output_max", &[2], &[1.0]),
                "unexpected shape",
            ),
            (
                tiny_gemma4v().tensor("v.position_embd.weight", &[8, 3360, 2], 0),
                "unexpected shape",
            ),
            (
                tiny_gemma4v().tensor("v.std_bias", &[16], 0),
                "missing tensor 'v.std_scale'",
            ),
            (
                tiny_gemma4v().tensor("mm.input_projection.weight", &[16, 9], 1),
                "unexpected shape",
            ),
            (
                tiny_gemma4uv().tensor("v.patch_embd.weight", &[107, 16], 0),
                "unexpected shape",
            ),
            (
                tiny_gemma4uv().untensor("v.patch_norm.3.bias"),
                "missing tensor 'v.patch_norm.3.bias'",
            ),
            (
                tiny_gemma4uv().tensor("v.position_embd.weight", &[15, 512, 2], 0),
                "unexpected shape",
            ),
            (tiny_inkling().untensor("v.class_embd"), "missing tensor 'v.class_embd'"),
            (
                tiny_inkling().tensor("v.blk.0.ls1.weight", &[15], 0),
                "unexpected shape",
            ),
            (tiny_inkling().tensor("mm.1.weight", &[63, 32], 0), "unexpected shape"),
            (
                tiny_inkling().tensor("mm.1.weight", &[64, 1 << 20], 0),
                "unexpected shape",
            ),
            (tiny_inkling().tensor("mm.2.weight", &[31, 8], 0), "unexpected shape"),
            (tiny_inkling().untensor("v.pre_ln.bias"), "missing tensor"),
        ];
        for (i, (b, want)) in load_cases.into_iter().enumerate() {
            let e = match b.load(&format!("hbad{i}")) {
                Ok(_) => panic!("loaded case {i}"),
                Err(e) => e,
            };
            assert!(e.contains(want), "case {i}: {e:?} lacks {want:?}");
        }
    }

    /// A tiny gemma4a on a gemma4v file: 16 mel bins, convolutions of 4 and 3 channels (12 values a
    /// row), width 12, 2 heads, MLP 20, 1 block, depthwise kernel 5, hidden 10, output 8.
    fn tiny_gemma4a() -> Builder {
        let mut b = tiny_gemma4v()
            .set("clip.audio.embedding_length", Val::U32(12))
            .set("clip.audio.attention.head_count", Val::U32(2))
            .set("clip.audio.feed_forward_length", Val::U32(20))
            .set("clip.audio.block_count", Val::U32(1))
            .set("clip.audio.num_mel_bins", Val::U32(16))
            .set("clip.audio.projection_dim", Val::U32(8))
            .tensor("a.conv1d.0.weight", &[3, 3, 1, 4], 0)
            .tensor("a.conv1d.0.norm.weight", &[4], 0)
            .tensor("a.conv1d.1.weight", &[3, 3, 4, 3], 0)
            .tensor("a.conv1d.1.norm.weight", &[3], 0)
            .tensor("a.input_projection.weight", &[12, 12], 0)
            .tensor("a.pre_encode.out.weight", &[12, 10], 1)
            .tensor("a.pre_encode.out.bias", &[10], 0)
            .tensor("mm.a.input_projection.weight", &[10, 8], 1);
        for (name, dims) in [
            ("ffn_norm.weight", vec![12]),
            ("ffn_up.weight", vec![12, 20]),
            ("ffn_down.weight", vec![20, 12]),
            ("ffn_post_norm.weight", vec![12]),
            ("attn_pre_norm.weight", vec![12]),
            ("attn_q.weight", vec![12, 12]),
            ("attn_k.weight", vec![12, 12]),
            ("attn_v.weight", vec![12, 12]),
            ("attn_out.weight", vec![12, 12]),
            ("attn_k_rel.weight", vec![12, 12]),
            ("per_dim_scale.weight", vec![6]),
            ("attn_post_norm.weight", vec![12]),
            ("conv_norm.weight", vec![12]),
            ("conv_pw1.weight", vec![12, 24]),
            ("conv_dw.weight", vec![5, 12]),
            ("norm_conv.weight", vec![12]),
            ("conv_pw2.weight", vec![12, 12]),
            ("ffn_norm_1.weight", vec![12]),
            ("ffn_up_1.weight", vec![12, 20]),
            ("ffn_down_1.weight", vec![20, 12]),
            ("ffn_post_norm_1.weight", vec![12]),
            ("ln2.weight", vec![12]),
        ] {
            let k = if dims.len() == 2 && !name.starts_with("conv_dw") {
                1
            } else {
                0
            };
            b = b.tensor(&format!("a.blk.0.{name}"), &dims, k);
        }
        b.valued("a.blk.0.ffn_up.input_min", &[1], &[-1.5])
            .valued("a.blk.0.ffn_up.output_max", &[1], &[2.0])
    }

    /// A tiny gemma4ua on a gemma4uv file: frames of 640, output 8.
    fn tiny_gemma4ua() -> Builder {
        tiny_gemma4uv()
            .untensor("a.blk.0.attn_q.weight")
            .set("clip.audio.projector_type", Val::Str("gemma4ua"))
            .set("clip.audio.projection_dim", Val::U32(8))
            .set("clip.audio.block_count", Val::U32(0))
            .tensor("mm.a.input_projection.weight", &[640, 8], 1)
    }

    #[test]
    fn parses_loads_and_encodes_audio() {
        let samples: Vec<f32> = (0..7000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        for (b, rows) in [(tiny_gemma4a(), 11), (tiny_gemma4ua(), 11)] {
            let p = b.load("audio").unwrap();
            let a = p.audio.as_ref().unwrap();
            assert_eq!((a.begin, a.end), ("<|audio>", "<audio|>"));
            let c = &a.model.config;
            assert_eq!(crate::audio::rows_for(samples.len(), c), rows, "{:?}", c.kind);
            let mut enc = crate::multimodal::audio_encoder_for(a, 2, None).unwrap();
            let e = crate::multimodal::encode_audio(a, &samples, &mut *enc, 2).unwrap();
            assert_eq!((e.embeddings.width, e.embeddings.dim, e.segments), (rows, 8, 1));
            assert!(e.embeddings.data.iter().all(|v| v.is_finite()));
        }
        let p = tiny_gemma4a().load("audio-clamp").unwrap();
        let m = &p.audio.as_ref().unwrap().model;
        assert_eq!(
            (m.config.conv_channels, m.config.conv_kernel, m.config.hidden_dim),
            ([4, 3], 5, 10)
        );
        let up = m.layers[0].ffn_up.clamp.unwrap();
        assert_eq!((up.in_min, up.out_max), (-1.5, 2.0));
        assert!(m.layers[0].ffn_down.clamp.is_none());
        // no audio encoder, or an unsupported one: images still load
        let none = tiny_gemma4v().load("no-audio").unwrap();
        assert!(none.audio.as_ref().err().unwrap().contains("unusable"));
        let p = tiny_inkling().load("ink-audio").unwrap();
        assert!(p.audio.as_ref().err().unwrap().contains("no audio encoder"));
        let p = tiny_gemma4a()
            .set("clip.audio.projector_type", Val::Str("whisper"))
            .load("whisper")
            .unwrap();
        assert!(p.audio.as_ref().err().unwrap().contains("'whisper' is not supported"));
    }

    #[test]
    fn hostile_audio_parts_fail_cleanly_and_keep_images() {
        let cases: Vec<(Builder, &str)> = vec![
            (
                tiny_gemma4a().unset("clip.audio.projector_type"),
                "missing metadata 'clip.audio.projector_type'",
            ),
            (
                tiny_gemma4a().unset("clip.audio.projection_dim"),
                "missing metadata 'clip.audio.projection_dim'",
            ),
            (
                tiny_gemma4a().set("clip.audio.projection_dim", Val::U32(0)),
                "projection width",
            ),
            (
                tiny_gemma4a().set("clip.audio.attention.head_count", Val::U32(0)),
                "head count",
            ),
            (
                tiny_gemma4a().set("clip.audio.attention.head_count", Val::U32(5)),
                "head count",
            ),
            (
                tiny_gemma4a().set("clip.audio.embedding_length", Val::U32(1 << 20)),
                "head count",
            ),
            (
                tiny_gemma4a()
                    .set("clip.audio.embedding_length", Val::U32(9))
                    .set("clip.audio.attention.head_count", Val::U32(1)),
                "even",
            ),
            (tiny_gemma4a().set("clip.audio.block_count", Val::U32(0)), "block count"),
            (
                tiny_gemma4a().set("clip.audio.block_count", Val::U32(1 << 20)),
                "block count",
            ),
            (
                tiny_gemma4a().set("clip.audio.feed_forward_length", Val::U32(0)),
                "MLP width",
            ),
            (tiny_gemma4a().set("clip.audio.num_mel_bins", Val::U32(0)), "mel bin"),
            (tiny_gemma4a().set("clip.audio.num_mel_bins", Val::U32(300)), "mel bin"),
            (
                tiny_gemma4a().untensor("a.conv1d.0.weight"),
                "missing tensor 'a.conv1d.0.weight'",
            ),
            (
                tiny_gemma4a().tensor("a.conv1d.0.weight", &[3, 3, 2, 4], 0),
                "one channel",
            ),
            (
                tiny_gemma4a().tensor("a.conv1d.0.weight", &[3, 3, 1, 1 << 20], 0),
                "one channel",
            ),
            (
                tiny_gemma4a().tensor("a.conv1d.1.weight", &[3, 3, 5, 3], 0),
                "first's channels",
            ),
            (
                tiny_gemma4a().tensor("a.blk.0.conv_dw.weight", &[100, 12], 0),
                "depthwise",
            ),
            (
                tiny_gemma4a().tensor("a.blk.0.conv_dw.weight", &[5, 11], 0),
                "depthwise",
            ),
            (
                tiny_gemma4a().tensor("a.pre_encode.out.weight", &[11, 10], 1),
                "a.pre_encode.out.weight",
            ),
            (
                tiny_gemma4a().tensor("a.input_projection.weight", &[13, 12], 0),
                "unexpected shape",
            ),
            (
                tiny_gemma4a().tensor("a.blk.0.per_dim_scale.weight", &[12], 0),
                "unexpected shape",
            ),
            (
                tiny_gemma4a().untensor("a.blk.0.ln2.weight"),
                "missing tensor 'a.blk.0.ln2.weight'",
            ),
            (
                tiny_gemma4a().untensor("a.pre_encode.out.bias"),
                "missing tensor 'a.pre_encode.out.bias'",
            ),
            (
                tiny_gemma4a().tensor("mm.a.input_projection.weight", &[10, 9], 1),
                "unexpected shape",
            ),
            (
                tiny_gemma4a().tensor("a.conv1d.0.bias", &[4], 0),
                "'a.conv1d.0.bias' is not supported",
            ),
            (
                tiny_gemma4a().tensor("a.blk.0.per_dim_k_scale.weight", &[6], 0),
                "is not supported",
            ),
            (
                tiny_gemma4a().valued("a.blk.0.attn_q.input_min", &[1], &[5.0]).valued(
                    "a.blk.0.attn_q.input_max",
                    &[1],
                    &[1.0],
                ),
                "not ranges",
            ),
            (
                tiny_gemma4ua().tensor("mm.a.input_projection.weight", &[128, 8], 1),
                "unexpected shape",
            ),
            (
                tiny_gemma4ua().untensor("mm.a.input_projection.weight"),
                "missing tensor",
            ),
        ];
        for (i, (b, want)) in cases.into_iter().enumerate() {
            let p = match b.load(&format!("abad{i}")) {
                Ok(p) => p,
                Err(e) => panic!("case {i}: the images failed too: {e}"),
            };
            let e = match &p.audio {
                Ok(_) => panic!("case {i}: audio loaded"),
                Err(e) => e,
            };
            assert!(
                e.contains("unusable") && e.contains(want),
                "case {i}: {e:?} lacks {want:?}"
            );
            assert_eq!(p.model.config.output_dim, 8);
        }
    }

    /// Writes the tiny projectors as fuzz seeds (BRISK_WRITE_SEEDS=<dir> cargo test -- --ignored seeds).
    #[test]
    #[ignore]
    fn write_fuzz_seeds() {
        let Some(dir) = std::env::var_os("BRISK_WRITE_SEEDS") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        for (name, b) in [
            (
                "gemma4v_projector.gguf",
                tiny_gemma4v().tensor("v.position_embd.weight", &[16, 1536, 2], 0),
            ),
            ("gemma4uv_projector.gguf", tiny_gemma4uv()),
            ("inkling2v_projector.gguf", tiny_inkling()),
            (
                "gemma4a_projector.gguf",
                tiny_gemma4a().tensor("v.position_embd.weight", &[16, 1536, 2], 0),
            ),
            ("gemma4ua_projector.gguf", tiny_gemma4ua()),
        ] {
            assert!(b.config().is_ok());
            std::fs::write(dir.join(name), b.bytes()).unwrap();
        }
    }
}
