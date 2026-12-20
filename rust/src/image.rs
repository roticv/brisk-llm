//! Image input: decoding a PNG or JPEG file into 8-bit RGB, and the vision
//! encoders' preprocessing (`Preprocess`), as llama.cpp's libmtmd does it for
//! the dynamic-resolution encoders (Qwen-VL, Gemma 4): the size rounded to
//! whole merged patches and brought within the encoder's pixel budget with the
//! aspect ratio kept, a Pillow-compatible bicubic resize, then the file's
//! per-channel mean and standard deviation; or (Inkling) the image kept at its
//! size, shrunk only past the budget, and padded to whole merged patches.
//!
//! The bytes are untrusted (a file named on the command line, or a request's
//! `data:` URL): the decoders are memory-safe Rust (`png`, `zune-jpeg`), the
//! dimensions are capped before anything is allocated for them, and every
//! failure is an error message. Decoding follows stb_image (what llama.cpp
//! uses) where it decides anything: an alpha channel is dropped, not
//! composited; grey is copied to the three channels; 16-bit samples keep their
//! high byte; EXIF orientation is ignored.

use png::{ColorType, Transformations};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

/// The widest or tallest image accepted.
pub const MAX_SIDE: usize = 1 << 14;
/// The most pixels accepted (96 MB of RGB).
pub const MAX_PIXELS: usize = 1 << 25;

/// An 8-bit RGB image, row-major, 3 bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

fn fail<T>(what: impl AsRef<str>) -> Result<T, String> {
    Err(format!("image: {}", what.as_ref()))
}

fn check_size(width: usize, height: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return fail("the image has no pixels");
    }
    if width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS {
        return fail(format!(
            "{width} x {height} is too large (at most {MAX_SIDE} a side and {MAX_PIXELS} pixels)"
        ));
    }
    Ok(())
}

/// Whether the bytes start with a PNG or JPEG signature.
pub fn is_image(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(&[0xFF, 0xD8, 0xFF])
}

/// Decodes a PNG or JPEG file (recognised by its signature) to RGB.
pub fn decode(bytes: &[u8]) -> Result<Rgb, String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        decode_jpeg(bytes)
    } else {
        fail("unsupported format (PNG and JPEG are supported)")
    }
}

fn decode_png(bytes: &[u8]) -> Result<Rgb, String> {
    let limits = png::Limits {
        bytes: MAX_PIXELS * 8, // the widest output (16-bit RGBA) before stripping
    };
    let mut decoder = png::Decoder::new_with_limits(std::io::Cursor::new(bytes), limits);
    decoder.set_transformations(Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| format!("image: PNG: {e}"))?;
    let (width, height) = {
        let info = reader.info();
        (info.width as usize, info.height as usize)
    };
    check_size(width, height)?;
    let Some(size) = reader.output_buffer_size() else {
        return fail("PNG: the image is too large");
    };
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).map_err(|e| format!("image: PNG: {e}"))?;
    let (fw, fh) = (frame.width as usize, frame.height as usize);
    if fw != width || fh != height {
        return fail("PNG: the first frame is not the whole image");
    }
    let channels = match frame.color_type {
        ColorType::Grayscale => 1,
        ColorType::GrayscaleAlpha => 2,
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
        ColorType::Indexed => return fail("PNG: a palette was not expanded"),
    };
    let line = frame.line_size;
    if line < width * channels || buf.len() < line * height {
        return fail("PNG: unexpected row layout");
    }
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let row = &buf[y * line..y * line + width * channels];
        for px in row.chunks_exact(channels) {
            if channels >= 3 {
                data.extend_from_slice(&px[..3]);
            } else {
                data.extend_from_slice(&[px[0], px[0], px[0]]);
            }
        }
    }
    Ok(Rgb { width, height, data })
}

fn decode_jpeg(bytes: &[u8]) -> Result<Rgb, String> {
    let options = DecoderOptions::default()
        .set_max_width(MAX_SIDE)
        .set_max_height(MAX_SIDE)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(|e| format!("image: JPEG: {e:?}"))?;
    let Some(info) = decoder.info() else {
        return fail("JPEG: no image header");
    };
    let (width, height) = (info.width as usize, info.height as usize);
    check_size(width, height)?;
    let data = decoder.decode().map_err(|e| format!("image: JPEG: {e:?}"))?;
    if data.len() != width * height * 3 {
        return fail("JPEG: unexpected output size");
    }
    Ok(Rgb { width, height, data })
}

/// What an encoder's preprocessing needs (from the projector file).
#[derive(Debug, Clone, PartialEq)]
pub struct Preprocess {
    /// The output's sides are multiples of this (patch size x merge).
    pub align: usize,
    /// The resized image's pixel budget.
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Sides rounded half to even (Qwen, as Python's round) or half away from zero (Gemma 4).
    pub round_half_even: bool,
    /// Inkling: no resize within the budget; the image padded (bottom and
    /// right) to whole merged patches with the raw value -1, and normalised
    /// on the 0-255 scale: (v - 255 mean) / (255 std).
    pub pad: bool,
    /// Muse Glimmer: stretched (Lanczos) to the grid of merged patches whose
    /// shape is nearest the image's, of at most max_pixels / align^2 of them.
    pub glimmer: bool,
}

/// The resized size: each side rounded to a multiple of `align` (halves to
/// even), then, if outside the budget, both scaled by the same factor and
/// floored (over) or ceiled (under) to multiples. llama.cpp's
/// `calc_size_preserved_ratio`, in its float arithmetic.
pub fn target_size(width: usize, height: usize, p: &Preprocess) -> (usize, usize) {
    if p.glimmer {
        return glimmer_grid(width, height, p.align, p.max_pixels / (p.align * p.align));
    }
    if p.pad {
        let (w, h) = content_size(width, height, p);
        return (w.next_multiple_of(p.align), h.next_multiple_of(p.align));
    }
    calc_size(width, height, p.align, p.min_pixels, p.max_pixels, p.round_half_even)
}

/// Inkling: the size the image is drawn at before padding: its own, or
/// within the budget when its padded size is over it (no minimum).
pub fn content_size(width: usize, height: usize, p: &Preprocess) -> (usize, usize) {
    let padded = width.next_multiple_of(p.align) as u64 * height.next_multiple_of(p.align) as u64;
    if p.max_pixels > 0 && padded > p.max_pixels as u64 {
        calc_size(width, height, p.align, 0, p.max_pixels, p.round_half_even)
    } else {
        (width, height)
    }
}

/// Muse Glimmer's size (llama.cpp's `muse_glimmer_grid_size`, after
/// transformers' get_aspect_ratio_preserving_size): of the grids at the floor
/// and ceiling of the image's size in `unit` cells (scaled down to at most
/// `max_tokens` cells), the one within the cap whose height / width is nearest
/// the image's, the larger on a tie.
fn glimmer_grid(width: usize, height: usize, unit: usize, max_tokens: usize) -> (usize, usize) {
    let mut nph = height as f64 / unit as f64;
    let mut npw = width as f64 / unit as f64;
    let ratio = if nph > 0.0 { npw / nph } else { 1.0 };
    if nph * npw > max_tokens as f64 {
        nph = (max_tokens as f64 / ratio).sqrt();
        npw = nph * ratio;
    }
    let target = height as f64 / width as f64;
    let mut best: Option<(i64, i64, f64)> = None;
    for h in [nph.floor() as i64, nph.ceil() as i64] {
        for w in [npw.floor() as i64, npw.ceil() as i64] {
            if h < 1 || w < 1 || h * w > max_tokens as i64 {
                continue;
            }
            let d = (h as f64 / w as f64 - target).abs();
            let better = match best {
                None => true,
                Some((bh, bw, bd)) => d < bd || (d == bd && h * w > bh * bw),
            };
            if better {
                best = Some((h, w, d));
            }
        }
    }
    let (h, w) = match best {
        Some((h, w, _)) => (h, w),
        // no candidate under the cap: rounded and clamped
        None => ((nph.round() as i64).max(1), (npw.round() as i64).max(1)),
    };
    (w as usize * unit, h as usize * unit)
}

/// llama.cpp's `calc_size_preserved_ratio` (no longest edge).
fn calc_size(
    width: usize,
    height: usize,
    align: usize,
    min_pixels: usize,
    max_pixels: usize,
    even: bool,
) -> (usize, usize) {
    let f = align as f32;
    let round = |q: f32| if even { q.round_ties_even() } else { q.round() };
    let round_by = |x: f32| round(x / f) as i64 * align as i64;
    let ceil_by = |x: f32| (x / f).ceil() as i64 * align as i64;
    let floor_by = |x: f32| (x / f).floor() as i64 * align as i64;
    let align = align as i64;
    let (w, h) = (width as f32, height as f32);
    let mut w_bar = align.max(round_by(w));
    let mut h_bar = align.max(round_by(h));
    if max_pixels > 0 && h_bar * w_bar > max_pixels as i64 {
        let beta = (h * width as f32 / max_pixels as f32).sqrt();
        h_bar = align.max(floor_by(h / beta));
        w_bar = align.max(floor_by(w / beta));
    } else if min_pixels > 0 && h_bar * w_bar < min_pixels as i64 {
        let beta = (min_pixels as f32 / (h * width as f32)).sqrt();
        h_bar = ceil_by(h * beta);
        w_bar = ceil_by(w * beta);
    }
    (w_bar.max(align) as usize, h_bar.max(align) as usize)
}

/// Pillow's resampling filters, by their support (llama.cpp's `resize_pillow`).
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// The resampling filters (Pillow's, as llama.cpp's `resize_pillow`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Bicubic,
    Lanczos,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Filter::Bicubic => bicubic(x),
            Filter::Lanczos => lanczos(x),
        }
    }
}

/// Lanczos-3: sinc(x) sinc(x / 3) on [-3, 3).
fn lanczos(x: f64) -> f64 {
    let sinc = |v: f64| {
        if v == 0.0 {
            1.0
        } else {
            let pv = v * std::f64::consts::PI;
            pv.sin() / pv
        }
    };
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

fn bicubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// Per output pixel: the first input pixel, the count, and the fixed-point
/// weights (ksize per output).
fn weights(in_size: usize, out_size: usize, filter: Filter) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut pre = vec![0.0f64; out_size * ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let count = xmax.saturating_sub(xmin);
        let mut ww = 0.0;
        for x in 0..count {
            let w = filter.weight((x as f64 + xmin as f64 - center + 0.5) * ss);
            pre[xx * ksize + x] = w;
            ww += w;
        }
        if ww != 0.0 {
            for x in 0..count {
                pre[xx * ksize + x] /= ww;
            }
        }
        bounds.push((xmin, count));
    }
    let fxp = (1u64 << PRECISION_BITS) as f64;
    let kk = pre
        .iter()
        .map(|&w| (w * fxp + if w < 0.0 { -0.5 } else { 0.5 }) as i32)
        .collect();
    (bounds, kk, ksize)
}

fn clip8(v: i64) -> u8 {
    v.clamp(0, 255) as u8
}

/// A Pillow-compatible bicubic resize (horizontal pass, then vertical, 8-bit between).
pub fn resize(img: &Rgb, width: usize, height: usize) -> Rgb {
    resize_with(img, width, height, Filter::Bicubic)
}

/// A Pillow-compatible resize with `filter` (horizontal pass, then vertical, 8-bit between).
pub fn resize_with(img: &Rgb, width: usize, height: usize, filter: Filter) -> Rgb {
    let mut cur = img.clone();
    if width != img.width {
        let (bounds, kk, ksize) = weights(img.width, width, filter);
        let mut out = vec![0u8; width * img.height * 3];
        for y in 0..img.height {
            let src = &cur.data[y * img.width * 3..(y + 1) * img.width * 3];
            for (xx, &(xmin, count)) in bounds.iter().enumerate() {
                let k = &kk[xx * ksize..xx * ksize + count];
                let mut ss = [1i64 << (PRECISION_BITS - 1); 3];
                for (x, &w) in k.iter().enumerate() {
                    let p = &src[(xmin + x) * 3..(xmin + x) * 3 + 3];
                    for c in 0..3 {
                        ss[c] += p[c] as i64 * w as i64;
                    }
                }
                for c in 0..3 {
                    out[(y * width + xx) * 3 + c] = clip8(ss[c] >> PRECISION_BITS);
                }
            }
        }
        cur = Rgb {
            width,
            height: img.height,
            data: out,
        };
    }
    if height != img.height {
        let (bounds, kk, ksize) = weights(img.height, height, filter);
        let row = cur.width * 3;
        let mut out = vec![0u8; row * height];
        let mut acc = vec![0i64; row];
        for (yy, &(ymin, count)) in bounds.iter().enumerate() {
            acc.fill(1i64 << (PRECISION_BITS - 1));
            for (y, &w) in kk[yy * ksize..yy * ksize + count].iter().enumerate() {
                let src = &cur.data[(ymin + y) * row..(ymin + y + 1) * row];
                for (a, &p) in acc.iter_mut().zip(src) {
                    *a += p as i64 * w as i64;
                }
            }
            for (o, &a) in out[yy * row..(yy + 1) * row].iter_mut().zip(&acc) {
                *o = clip8(a >> PRECISION_BITS);
            }
        }
        cur = Rgb {
            width: cur.width,
            height,
            data: out,
        };
    }
    cur
}

/// The encoder's input: three planes (R, G, B) of (v / 255 - mean) / std.
pub fn normalize(img: &Rgb, p: &Preprocess) -> Vec<f32> {
    let n = img.width * img.height;
    let mut out = vec![0.0f32; 3 * n];
    for i in 0..n {
        for c in 0..3 {
            let v = img.data[i * 3 + c] as f32 / 255.0f32;
            out[c * n + i] = (v - p.mean[c]) / p.std[c];
        }
    }
    out
}

/// Decoded, resized and normalised: (planes, width, height).
pub fn preprocess(img: &Rgb, p: &Preprocess) -> (Vec<f32>, usize, usize) {
    if p.pad {
        return pad(img, p);
    }
    let (w, h) = target_size(img.width, img.height, p);
    let filter = if p.glimmer { Filter::Lanczos } else { Filter::Bicubic };
    let resized = resize_with(img, w, h, filter);
    (normalize(&resized, p), w, h)
}

/// Inkling's preprocessing: (shrunk if over the budget,) padded with the raw
/// value -1, then (v - 255 mean) / (255 std) on the 0-255 scale, as
/// llama.cpp's fused rescale and normalisation.
fn pad(img: &Rgb, p: &Preprocess) -> (Vec<f32>, usize, usize) {
    let (cw, ch) = content_size(img.width, img.height, p);
    let content = if (cw, ch) != (img.width, img.height) {
        resize(img, cw, ch)
    } else {
        img.clone()
    };
    let (w, h) = (cw.next_multiple_of(p.align), ch.next_multiple_of(p.align));
    let n = w * h;
    let mut out = vec![0.0f32; 3 * n];
    for c in 0..3 {
        let (mean, std) = (p.mean[c] * 255.0f32, p.std[c] * 255.0f32);
        let plane = &mut out[c * n..(c + 1) * n];
        for y in 0..h {
            for x in 0..w {
                let v = if x < cw && y < ch {
                    content.data[(y * cw + x) * 3 + c] as f32
                } else {
                    -1.0f32
                };
                plane[y * w + x] = (v - mean) / std;
            }
        }
    }
    (out, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen() -> Preprocess {
        Preprocess {
            align: 32,
            min_pixels: 8 * 1024,
            max_pixels: 4096 * 1024,
            mean: [0.5; 3],
            std: [0.5; 3],
            round_half_even: true,
            pad: false,
            glimmer: false,
        }
    }

    #[test]
    fn sizes_follow_llama_cpp() {
        let p = qwen();
        // rounded to multiples of 32, halves to even (7.5 -> 8, 8.5 -> 8)
        assert_eq!(target_size(320, 240, &p), (320, 256));
        assert_eq!(target_size(272, 272, &p), (256, 256));
        assert_eq!(target_size(160, 400, &p), (160, 384));
        // a tiny image grows to the minimum budget
        assert_eq!(target_size(12, 9, &p), (128, 96));
        assert_eq!(target_size(1, 1, &p), (96, 96));
        // a large one shrinks under the maximum
        let (w, h) = target_size(2600, 1800, &p);
        assert!(w * h <= p.max_pixels && w % 32 == 0 && h % 32 == 0, "{w} x {h}");
        assert_eq!((w, h), (2432, 1696));
        // a very thin one keeps at least one unit a side
        assert_eq!(target_size(16384, 2, &p).1, 32);
    }

    #[test]
    fn gemma4_and_inkling_sizes_follow_llama_cpp() {
        let gemma = Preprocess {
            align: 48,
            min_pixels: 70 * 48 * 48,
            max_pixels: 1120 * 48 * 48,
            round_half_even: false,
            ..qwen()
        };
        // the sizes llama.cpp chose for the test images
        assert_eq!(target_size(320, 240, &gemma), (480, 384));
        assert_eq!(target_size(416, 120, &gemma), (768, 240));
        assert_eq!(target_size(160, 400, &gemma), (288, 672));
        assert_eq!(target_size(640, 360, &gemma), (624, 384));
        assert_eq!(target_size(2600, 1800, &gemma), (1920, 1296));
        assert_eq!(target_size(12, 9, &gemma), (480, 384));
        // halves: away from zero (Gemma 4) or to even (Qwen): 2.5 units
        let plain = |even| Preprocess {
            align: 48,
            min_pixels: 0,
            max_pixels: 0,
            round_half_even: even,
            ..qwen()
        };
        assert_eq!(target_size(120, 48, &plain(false)), (144, 48));
        assert_eq!(target_size(120, 48, &plain(true)), (96, 48));
        // Inkling: padded, shrunk only past 4096 tokens of 40 x 40
        let ink = Preprocess {
            align: 40,
            min_pixels: 0,
            max_pixels: 4096 * 1600,
            round_half_even: false,
            pad: true,
            glimmer: false,
            ..qwen()
        };
        assert_eq!(target_size(320, 240, &ink), (320, 240));
        assert_eq!(target_size(416, 120, &ink), (440, 120));
        assert_eq!(target_size(12, 9, &ink), (40, 40));
        assert_eq!(content_size(4000, 3000, &ink), (2920, 2200));
        assert_eq!(target_size(4000, 3000, &ink), (2920, 2200));
        assert_eq!(target_size(16384, 2, &ink), (16400, 40));
    }

    #[test]
    fn inkling_pads_with_minus_one() {
        let p = Preprocess {
            align: 4,
            min_pixels: 0,
            max_pixels: 1 << 20,
            round_half_even: false,
            pad: true,
            glimmer: false,
            ..qwen()
        };
        let img = Rgb {
            width: 3,
            height: 2,
            data: vec![
                255, 0, 51, 0, 255, 102, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
            ],
        };
        let (planes, w, h) = preprocess(&img, &p);
        assert_eq!((w, h, planes.len()), (4, 4, 48));
        let at = |c: usize, x: usize, y: usize| planes[c * 16 + y * 4 + x];
        assert_eq!(at(0, 0, 0), 1.0);
        assert_eq!(at(1, 0, 0), -1.0);
        assert_eq!(at(2, 0, 0), (51.0f32 - 127.5) / 127.5);
        let pad = (-1.0f32 - 127.5) / 127.5;
        assert_eq!((at(0, 3, 0), at(2, 0, 2), at(1, 3, 3)), (pad, pad, pad));
    }

    #[test]
    fn resize_is_identity_at_the_same_size_and_keeps_flat_colours() {
        let img = Rgb {
            width: 5,
            height: 3,
            data: (0..45).map(|i| (i * 5) as u8).collect(),
        };
        assert_eq!(resize(&img, 5, 3), img);
        let flat = Rgb {
            width: 7,
            height: 9,
            data: [10u8, 200, 77].repeat(63),
        };
        let out = resize(&flat, 32, 13);
        assert_eq!((out.width, out.height), (32, 13));
        assert!(out.data.chunks(3).all(|p| p == [10, 200, 77]));
        let out = resize(&flat, 3, 2);
        assert!(out.data.chunks(3).all(|p| p == [10, 200, 77]));
    }

    #[test]
    fn normalises_into_planes() {
        let img = Rgb {
            width: 2,
            height: 1,
            data: vec![0, 255, 51, 255, 0, 102],
        };
        let out = normalize(&img, &qwen());
        let want = [-1.0, 1.0, 1.0, -1.0, -0.6, -0.2];
        assert!(out.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{out:?}");
    }

    fn png_bytes(width: u32, height: u32, color: png::ColorType, depth: png::BitDepth, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut e = png::Encoder::new(&mut out, width, height);
            e.set_color(color);
            e.set_depth(depth);
            let mut w = e.write_header().unwrap();
            w.write_image_data(data).unwrap();
        }
        out
    }

    #[test]
    fn decodes_png_colour_types_as_stb_image_does() {
        let rgb = png_bytes(2, 1, png::ColorType::Rgb, png::BitDepth::Eight, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(decode(&rgb).unwrap().data, vec![1, 2, 3, 4, 5, 6]);
        let rgba = png_bytes(1, 1, png::ColorType::Rgba, png::BitDepth::Eight, &[9, 8, 7, 0]);
        assert_eq!(decode(&rgba).unwrap().data, vec![9, 8, 7]); // alpha dropped, not composited
        let grey = png_bytes(
            2,
            1,
            png::ColorType::GrayscaleAlpha,
            png::BitDepth::Eight,
            &[50, 1, 60, 2],
        );
        assert_eq!(decode(&grey).unwrap().data, vec![50, 50, 50, 60, 60, 60]);
        let wide = png_bytes(
            1,
            1,
            png::ColorType::Rgb,
            png::BitDepth::Sixteen,
            &[0x12, 0x34, 0xAB, 0xCD, 0xFF, 0x01],
        );
        assert_eq!(decode(&wide).unwrap().data, vec![0x12, 0xAB, 0xFF]); // the high bytes
        let bits = png_bytes(8, 1, png::ColorType::Grayscale, png::BitDepth::One, &[0b1010_0000]);
        assert_eq!(&decode(&bits).unwrap().data[..6], &[255, 255, 255, 0, 0, 0]);
    }

    #[test]
    fn corrupt_and_hostile_images_fail_cleanly() {
        let good = png_bytes(4, 4, png::ColorType::Rgb, png::BitDepth::Eight, &[7u8; 48]);
        assert!(decode(&good).is_ok());
        // cut in the header or the image data (a cut trailer after complete data still decodes)
        for cut in [8, 20, 33, good.len() - 20] {
            assert!(decode(&good[..cut]).is_err(), "cut at {cut}");
        }
        let mut flipped = good.clone();
        let at = flipped.len() - 20;
        flipped[at] ^= 0xFF; // inside the compressed data or its checksum
        assert!(decode(&flipped).is_err());
        assert!(decode(b"").is_err());
        assert!(decode(b"GIF89a....").is_err());
        assert!(decode(&[0xFF, 0xD8, 0xFF]).is_err());
        assert!(decode(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 16, b'J', b'F', b'I', b'F', 0]).is_err());
        // a header claiming a huge image is refused before anything that size is allocated
        let mut huge = good.clone();
        huge[16..20].copy_from_slice(&(1u32 << 20).to_be_bytes());
        huge[20..24].copy_from_slice(&(1u32 << 20).to_be_bytes());
        let crc = crc32(&huge[12..29]);
        huge[29..33].copy_from_slice(&crc.to_be_bytes());
        let e = decode(&huge).unwrap_err();
        assert!(e.contains("too large") || e.contains("limit"), "{e}");
    }

    #[test]
    fn decodes_the_test_jpegs() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/images/");
        for (name, w, h) in [("traffic.jpg", 160, 400), ("sunset.jpg", 640, 360)] {
            let bytes = std::fs::read(format!("{root}{name}")).unwrap();
            let img = decode(&bytes).unwrap();
            assert_eq!((img.width, img.height, img.data.len()), (w, h, w * h * 3), "{name}");
            for cut in [2, 100, bytes.len() / 2] {
                // truncated: an error, or (JPEG decoders pad a cut stream) an image of the same size
                if let Ok(img) = decode(&bytes[..cut]) {
                    assert_eq!((img.width, img.height), (w, h));
                }
            }
        }
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }

    #[test]
    fn glimmer_grids_are_llama_cpps() {
        // (image, llama.cpp's resized size): 28-pixel cells, at most 1,024 of them
        let p = Preprocess {
            align: 28,
            min_pixels: 0,
            max_pixels: 1024 * 28 * 28,
            mean: [0.5; 3],
            std: [0.5; 3],
            round_half_even: false,
            pad: false,
            glimmer: true,
        };
        for ((w, h), want) in [
            ((640, 360), (644, 364)),
            ((320, 240), (336, 252)),
            ((2600, 1800), (1064, 728)),
            ((160, 400), (168, 420)),
        ] {
            assert_eq!(target_size(w, h, &p), want, "{w} x {h}");
        }
    }

    #[test]
    fn lanczos_keeps_a_flat_image_flat() {
        let img = Rgb {
            width: 37,
            height: 23,
            data: vec![123; 37 * 23 * 3],
        };
        for (w, h) in [(28, 56), (84, 28), (37, 23)] {
            let out = resize_with(&img, w, h, Filter::Lanczos);
            assert_eq!((out.width, out.height), (w, h));
            assert!(out.data.iter().all(|&v| v == 123), "{w} x {h}");
        }
    }
}
