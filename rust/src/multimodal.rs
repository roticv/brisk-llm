//! Prompts with images and audio, as llama.cpp's libmtmd builds them: the text holds a
//! marker (`MARKER`) where each image or audio clip goes (in order); an audio
//! marker becomes `<|audio>`, the clip's rows (each 30 s segment encoded on
//! its own, for gemma4a) and `<audio|>`; an image marker becomes the
//! projector's opening text (Qwen: `<|vision_start|>`, Gemma 4: `<|image>`,
//! Inkling: `<|content_image|>`), the image's rows, and its closing text
//! (`<|vision_end|>`, `<image|>`, none), the text around tokenized piece by
//! piece with special tokens parsed. Inkling's chat format gives each image
//! a message block of its own (`split_media_blocks`). And the encoding of an image: decoded,
//! preprocessed (`crate::image`), and run through the projector's encoder on
//! the CPU (`brisk_engine::vision`) or the GPU.

use std::sync::Arc;
use std::time::Instant;

use brisk_engine::Token;
use brisk_engine::audio::{AudioEncoder, CpuAudioEncoder, Features};
use brisk_engine::engine::{AudioInput, Engine, ImageInput};
use brisk_engine::speculative::MEDIA_ROW;
use brisk_engine::vision::{CpuEncoder, Embeddings, Encoder, ImageEncoder, Pixels, ProjectorKind};

use crate::audio;
use crate::image::{self, Rgb};
use crate::metal::MetalBackend;
use crate::projector::{Audio, Projector};
use crate::tokenizer::Tokenizer;

/// Where an image goes in a prompt's text (libmtmd's default marker).
pub const MARKER: &[u8] = b"<__media__>";

/// A prompt's parts in order: text tokens, or a medium (its index).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Tokens(Vec<Token>),
    Media(usize),
}

/// What a medium is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Image,
    Audio,
}

/// An encoded medium: its rows and what it is.
#[derive(Debug, Clone)]
pub struct Rows {
    pub kind: Kind,
    pub embeddings: Embeddings,
}

/// The marker's occurrences in `text`.
pub fn count_markers(text: &[u8]) -> usize {
    text.windows(MARKER.len()).filter(|w| *w == MARKER).count()
}

/// Splits a rendered prompt at its markers into pieces: medium i (of kind
/// kinds[i]; past its end, an image) at the i-th marker, wrapped in the
/// projector's opening and closing text for its kind. A BOS (when the
/// tokenizer has one) starts the first piece.
pub fn tokenize(tokenizer: &Tokenizer, text: &[u8], projector: &Projector, kinds: &[Kind]) -> Vec<Piece> {
    tokenize_at(tokenizer, text, MARKER, projector, kinds)
}

/// As `tokenize`, with another marker.
pub fn tokenize_at(
    tokenizer: &Tokenizer,
    text: &[u8],
    marker: &[u8],
    projector: &Projector,
    kinds: &[Kind],
) -> Vec<Piece> {
    let split;
    let text = if projector.model.config.kind == ProjectorKind::Inkling2V {
        split = split_media_blocks(text, marker);
        &split[..]
    } else {
        text
    };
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
        let (begin, end) = match (kinds.get(image), &projector.audio) {
            (Some(Kind::Audio), Ok(a)) => (a.begin, a.end),
            _ => (projector.image_begin, projector.image_end),
        };
        tokenizer.encode_into(begin.as_bytes(), true, &mut current);
        pieces.push(Piece::Tokens(std::mem::take(&mut current)));
        pieces.push(Piece::Media(image));
        image += 1;
        tokenizer.encode_into(end.as_bytes(), true, &mut current);
        rest = &rest[at + marker.len()..];
    }
    if !current.is_empty() {
        pieces.push(Piece::Tokens(current));
    }
    pieces.retain(|p| !matches!(p, Piece::Tokens(t) if t.is_empty()));
    pieces
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    hay.get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| i + from)
}

fn rfind(hay: &[u8], needle: &[u8], before: usize) -> Option<usize> {
    hay[..before].windows(needle.len()).rposition(|w| w == needle)
}

/// Inkling's chat format (llama.cpp's common/parsers/inkling.cpp): a message
/// is a list of blocks, so an image marker inside a text block
/// `<header><|content_text|>...<|end_message|>` gets a block of its own, the
/// text around it the rest: `<header>M<|end_message|><header><|content_text|>
/// text<|end_message|>` (the image's opening `<|content_image|>` comes with
/// its rows). Markers outside such a block stay as they are.
pub fn split_media_blocks(text: &[u8], marker: &[u8]) -> Vec<u8> {
    const TEXT: &[u8] = b"<|content_text|>";
    const END: &[u8] = b"<|end_message|>";
    const HEADER: &[u8] = b"<|message_";
    let mut out = Vec::with_capacity(text.len() + 64);
    let mut pos = 0;
    while let Some(m) = find(text, marker, pos) {
        // The text block around the marker: its <|content_text|> (after pos), header and end.
        let block = rfind(text, TEXT, m)
            .filter(|&t| t >= pos && find(&text[..m], END, t).is_none())
            .and_then(|t| rfind(text, HEADER, t).map(|h| (h, t)))
            .and_then(|(h, t)| find(text, END, m).map(|e| (h, t, e)));
        let Some((h, t, e)) = block else {
            out.extend_from_slice(&text[pos..m + marker.len()]);
            pos = m + marker.len();
            continue;
        };
        let header = &text[h..t];
        out.extend_from_slice(&text[pos..t]);
        // The block's body in segments: each marker one, the text between the others.
        let body = &text[t + TEXT.len()..e];
        let mut segments: Vec<(&[u8], bool)> = Vec::new();
        let mut at = 0;
        while let Some(k) = find(body, marker, at) {
            if k > at {
                segments.push((&body[at..k], false));
            }
            segments.push((&body[k..k + marker.len()], true));
            at = k + marker.len();
        }
        if at < body.len() {
            segments.push((&body[at..], false));
        }
        let mut prev_text = false;
        for (k, &(seg, media)) in segments.iter().enumerate() {
            if k > 0 && (media || !prev_text) {
                out.extend_from_slice(END);
                out.extend_from_slice(header);
                if !media {
                    out.extend_from_slice(TEXT);
                }
            } else if k == 0 && !media {
                out.extend_from_slice(TEXT);
            }
            out.extend_from_slice(seg);
            prev_text = !media;
        }
        pos = e;
    }
    out.extend_from_slice(&text[pos..]);
    out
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

/// The encoder for a projector: the GPU's when `gpu` has one, else the CPU's
/// (also with BRISK_CPU_IMAGE_ENCODER set: diagnostics).
pub fn encoder_for(
    projector: &Projector,
    threads: usize,
    gpu: Option<MetalBackend>,
) -> Result<Box<dyn ImageEncoder + Send>, String> {
    let gpu = gpu.filter(|_| std::env::var_os("BRISK_CPU_IMAGE_ENCODER").is_none());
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

/// Appends an encoded medium's rows to a session; the logits after them.
pub fn eval_rows<'s>(session: &'s mut (dyn Engine + Send), rows: &Rows) -> Result<&'s [f32], String> {
    let e = &rows.embeddings;
    match rows.kind {
        Kind::Image => session.eval_image(&ImageInput {
            rows: &e.data,
            width: e.width,
            height: e.height,
            bidirectional: e.bidirectional,
        }),
        Kind::Audio => session.eval_audio(&AudioInput {
            rows: &e.data,
            count: e.rows(),
        }),
    }
    .map_err(|e| e.0)
}

/// Evaluates a prompt's pieces in order; returns the logits after the last.
pub fn eval<'s>(session: &'s mut (dyn Engine + Send), pieces: &[Piece], media: &[Rows]) -> Result<&'s [f32], String> {
    let mut last: Option<(*const f32, usize)> = None;
    for piece in pieces {
        let logits = match piece {
            Piece::Tokens(tokens) => session.eval(tokens).map_err(|e| e.0)?,
            Piece::Media(i) => eval_rows(session, &media[*i])?,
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

/// The tokens a prompt's pieces take in the session (media[i]: medium i's rows).
pub fn token_count(pieces: &[Piece], media: &[usize]) -> usize {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Tokens(t) => t.len(),
            Piece::Media(i) => media[*i],
        })
        .sum()
}

/// A prompt's pieces one token per position, as a drafter observes them: a
/// medium's rows (media[i]: medium i's count) as `MEDIA_ROW`.
pub fn positions(pieces: &[Piece], media: &[usize]) -> Vec<Token> {
    let mut out = Vec::with_capacity(token_count(pieces, media));
    for p in pieces {
        match p {
            Piece::Tokens(t) => out.extend_from_slice(t),
            Piece::Media(i) => out.resize(out.len() + media[*i], MEDIA_ROW),
        }
    }
    out
}

/// The audio encoder for a projector's audio: the GPU's when `gpu` has one,
/// else the CPU's (also with BRISK_CPU_AUDIO_ENCODER set: diagnostics).
pub fn audio_encoder_for(
    audio: &Audio,
    threads: usize,
    gpu: Option<MetalBackend>,
) -> Result<Box<dyn AudioEncoder + Send>, String> {
    let gpu = gpu.filter(|_| std::env::var_os("BRISK_CPU_AUDIO_ENCODER").is_none());
    if let Some(make) = gpu.and_then(|b| b.audio_encoder) {
        return make(&audio.model).map_err(|e| e.0);
    }
    Ok(Box::new(CpuAudioEncoder {
        model: Arc::clone(&audio.model),
        encoder: Encoder::new(threads),
    }))
}

/// An encoded audio clip and what it took.
pub struct EncodedAudio {
    pub embeddings: Embeddings,
    pub segments: usize,
    pub seconds: f64,
}

/// Preprocesses and encodes a decoded clip (mono samples at
/// `audio::SAMPLE_RATE`): each segment on its own, the rows concatenated.
pub fn encode_audio(
    audio: &Audio,
    samples: &[f32],
    encoder: &mut dyn AudioEncoder,
    threads: usize,
) -> Result<EncodedAudio, String> {
    let start = Instant::now();
    let c = &audio.model.config;
    let segments = audio::segments(samples.len(), c.kind);
    if segments.is_empty() {
        return Err("audio: the clip is too short to encode".to_string());
    }
    let mut out = Embeddings {
        dim: c.output_dim as usize,
        height: 1,
        ..Embeddings::default()
    };
    for &(s, e) in &segments {
        let (data, frames) = audio::features(&samples[s..e], c, threads);
        let rows = encoder.encode(&Features { data: &data, frames }).map_err(|e| e.0)?;
        out.data.extend_from_slice(&rows.data);
        out.width += rows.width;
    }
    Ok(EncodedAudio {
        embeddings: out,
        segments: segments.len(),
        seconds: start.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_media_get_blocks_of_their_own() {
        let m = b"<M>".as_slice();
        let t = |s: &str| String::from_utf8(split_media_blocks(s.as_bytes(), m)).unwrap();
        let h = "<|message_user|>";
        // an image before the text
        assert_eq!(
            t(&format!(
                "<|message_system|><|content_text|>x<|end_message|>{h}<|content_text|><M>Describe.<|end_message|><|message_model|>"
            )),
            format!(
                "<|message_system|><|content_text|>x<|end_message|>{h}<M><|end_message|>{h}<|content_text|>Describe.<|end_message|><|message_model|>"
            )
        );
        // text, two images, text
        assert_eq!(
            t(&format!("{h}<|content_text|>Look:<M><M>ok<|end_message|>")),
            format!(
                "{h}<|content_text|>Look:<|end_message|>{h}<M><|end_message|>{h}<M><|end_message|>{h}<|content_text|>ok<|end_message|>"
            )
        );
        // an image alone, and one after the text
        assert_eq!(
            t(&format!("{h}<|content_text|><M><|end_message|>")),
            format!("{h}<M><|end_message|>")
        );
        assert_eq!(
            t(&format!("{h}<|content_text|>a<M><|end_message|>")),
            format!("{h}<|content_text|>a<|end_message|>{h}<M><|end_message|>")
        );
        // two messages with images
        assert_eq!(
            t(&format!(
                "{h}<|content_text|><M>a<|end_message|>{h}<|content_text|>b<M><|end_message|>"
            )),
            format!(
                "{h}<M><|end_message|>{h}<|content_text|>a<|end_message|>{h}<|content_text|>b<|end_message|>{h}<M><|end_message|>"
            )
        );
        // outside a text block (a raw prompt): unchanged
        assert_eq!(t("<M>hello"), "<M>hello");
        assert_eq!(t("<|end_message|><M>x"), "<|end_message|><M>x");
    }
}
