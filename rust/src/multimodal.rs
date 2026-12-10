//! Prompts with images, as llama.cpp's libmtmd builds them: the text holds a
//! marker (`MARKER`) where each image goes; each marker becomes the
//! projector's opening text (Qwen: `<|vision_start|>`), the image's rows,
//! and its closing text (`<|vision_end|>`), the text around tokenized piece by
//! piece with special tokens parsed. And the encoding of an image: decoded,
//! preprocessed (`crate::image`), and run through the projector's encoder on
//! the CPU (`brisk_engine::vision`) or the GPU.

use std::sync::Arc;
use std::time::Instant;

use brisk_engine::Token;
use brisk_engine::engine::{Engine, ImageInput};
use brisk_engine::vision::{CpuEncoder, Embeddings, Encoder, ImageEncoder, Pixels};

use crate::image::{self, Rgb};
use crate::metal::MetalBackend;
use crate::projector::Projector;
use crate::tokenizer::Tokenizer;

/// Where an image goes in a prompt's text (libmtmd's default marker).
pub const MARKER: &[u8] = b"<__media__>";

/// A prompt's parts in order: text tokens, or an image (its index).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Tokens(Vec<Token>),
    Image(usize),
}

/// The marker's occurrences in `text`.
pub fn count_markers(text: &[u8]) -> usize {
    text.windows(MARKER.len()).filter(|w| *w == MARKER).count()
}

/// Splits a rendered prompt at its markers into pieces: image i at the i-th
/// marker, wrapped in the projector's opening and closing text. A BOS (when
/// the tokenizer has one) starts the first piece.
pub fn tokenize(tokenizer: &Tokenizer, text: &[u8], projector: &Projector) -> Vec<Piece> {
    tokenize_at(tokenizer, text, MARKER, projector)
}

/// As `tokenize`, with another marker.
pub fn tokenize_at(tokenizer: &Tokenizer, text: &[u8], marker: &[u8], projector: &Projector) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let mut current: Vec<Token> = Vec::new();
    if tokenizer.bos() >= 0 {
        current.push(tokenizer.bos());
    }
    let mut rest = text;
    let mut image = 0;
    loop {
        let at = rest.windows(marker.len()).position(|w| w == marker);
        let segment = &rest[..at.unwrap_or(rest.len())];
        tokenizer.encode_into(segment, true, &mut current);
        let Some(at) = at else {
            break;
        };
        tokenizer.encode_into(projector.image_begin.as_bytes(), true, &mut current);
        pieces.push(Piece::Tokens(std::mem::take(&mut current)));
        pieces.push(Piece::Image(image));
        image += 1;
        tokenizer.encode_into(projector.image_end.as_bytes(), true, &mut current);
        rest = &rest[at + marker.len()..];
    }
    if !current.is_empty() {
        pieces.push(Piece::Tokens(current));
    }
    pieces.retain(|p| !matches!(p, Piece::Tokens(t) if t.is_empty()));
    pieces
}

/// The image's rows once encoded: width x height (merged patches) for a decoded image.
pub fn grid_of(projector: &Projector, img: &Rgb) -> (usize, usize) {
    let (w, h) = image::target_size(img.width, img.height, &projector.preprocess);
    let unit = projector.preprocess.align;
    (w / unit, h / unit)
}

/// An encoded image and what it took.
pub struct Encoded {
    pub embeddings: Embeddings,
    /// The preprocessed size in pixels.
    pub pixel_width: usize,
    pub pixel_height: usize,
    pub seconds: f64,
}

/// The encoder for a projector: the GPU's when `gpu` has one, else the CPU's.
pub fn encoder_for(
    projector: &Projector,
    threads: usize,
    gpu: Option<MetalBackend>,
) -> Result<Box<dyn ImageEncoder + Send>, String> {
    if let Some(make) = gpu.and_then(|b| b.encoder) {
        return make(&projector.model).map_err(|e| e.0);
    }
    Ok(Box::new(CpuEncoder {
        model: Arc::clone(&projector.model),
        encoder: Encoder::new(threads),
    }))
}

/// Preprocesses and encodes a decoded image.
pub fn encode(projector: &Projector, img: &Rgb, encoder: &mut dyn ImageEncoder) -> Result<Encoded, String> {
    let start = Instant::now();
    let (planes, w, h) = image::preprocess(img, &projector.preprocess);
    let pixels = Pixels {
        data: &planes,
        width: w,
        height: h,
    };
    let embeddings = encoder.encode(&pixels).map_err(|e| e.0)?;
    Ok(Encoded {
        embeddings,
        pixel_width: w,
        pixel_height: h,
        seconds: start.elapsed().as_secs_f64(),
    })
}

/// Evaluates a prompt's pieces in order; returns the logits after the last.
pub fn eval<'s>(
    session: &'s mut (dyn Engine + Send),
    pieces: &[Piece],
    images: &[Embeddings],
) -> Result<&'s [f32], String> {
    let mut last: Option<(*const f32, usize)> = None;
    for piece in pieces {
        let logits = match piece {
            Piece::Tokens(tokens) => session.eval(tokens).map_err(|e| e.0)?,
            Piece::Image(i) => {
                let e = &images[*i];
                session
                    .eval_image(&ImageInput {
                        rows: &e.data,
                        width: e.width,
                        height: e.height,
                    })
                    .map_err(|e| e.0)?
            }
        };
        last = Some((logits.as_ptr(), logits.len()));
    }
    let Some((ptr, len)) = last else {
        return Err("the prompt is empty".to_string());
    };
    // SAFETY: the session's logits from its last call, valid until its next one
    // (the returned borrow keeps the session borrowed).
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// The tokens a prompt's pieces take in the session.
pub fn token_count(pieces: &[Piece], images: &[(usize, usize)]) -> usize {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Tokens(t) => t.len(),
            Piece::Image(i) => images[*i].0 * images[*i].1,
        })
        .sum()
}
