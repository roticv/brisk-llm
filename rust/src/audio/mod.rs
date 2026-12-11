//! Audio input: decoding a file into mono samples at the encoder's rate
//! (`decode`, as llama.cpp's libmtmd does it with miniaudio), and the audio
//! encoders' preprocessing, as llama.cpp's tools/mtmd/mtmd-audio.cpp does it:
//!
//! - **gemma4a**: the clip cut into 30 s segments, each encoded on its own;
//!   per segment a log-mel spectrogram: frames of 512 samples every 160 (the
//!   segment padded by 160 zeros in front and to whole frames behind), a
//!   periodic Hann window of 320 (zero-padded to 512), the magnitude of the
//!   spectrum through an HTK mel filter bank (0 to 8 kHz, no area
//!   normalisation), the natural log of it floored at 0.001.
//! - **gemma4ua**: frames of 640 raw samples (the last zero-padded), one segment.
//!
//! The bytes are untrusted: the decoder is memory-safe Rust, the clip's
//! duration is capped (`MAX_SECONDS`) before its samples are allocated.

pub mod decode;

use brisk_engine::audio::{AudioConfig, AudioKind, conv_out, dot_vec16};

/// The encoders' sample rate.
pub const SAMPLE_RATE: u32 = 16000;
/// The longest clip accepted (brisk's limit: 15,000 rows for either kind).
pub const MAX_SECONDS: f64 = 600.0;
/// gemma4a's segment: 30 s, each encoded on its own (llama.cpp's segment_seconds).
pub const SEGMENT_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
const N_FFT: usize = 512;
const WINDOW: usize = 320;
const HOP: usize = 160;
const MEL_FLOOR: f64 = 0.001;

fn fail<T>(what: impl AsRef<str>) -> Result<T, String> {
    Err(format!("audio: {}", what.as_ref()))
}

/// Decodes a file (WAV) to mono samples at SAMPLE_RATE.
pub fn decode_file(bytes: &[u8]) -> Result<Vec<f32>, String> {
    match decode::decode(bytes, SAMPLE_RATE, MAX_SECONDS) {
        Ok(s) if s.is_empty() => fail("the clip has no samples"),
        Ok(s) => Ok(s),
        Err(e) => Err(e.to_string()),
    }
}

/// The mel frames of a gemma4a segment of `len` samples (llama.cpp's PyTorch
/// frame count: (len + 160 - 321) / 160 + 1, truncated toward zero); 0 for a
/// one-sample segment, which llama.cpp cannot preprocess.
pub fn mel_frames(len: usize) -> usize {
    let pt = (len as i64 + (WINDOW / 2) as i64 - (WINDOW + 1) as i64) / HOP as i64 + 1;
    pt.max(0) as usize
}

/// The segments a clip of `n` samples is encoded in: their sample ranges.
/// gemma4a: 30 s each (a trailing one-sample segment dropped: llama.cpp fails
/// on it, and it carries nothing); gemma4ua: the whole clip.
pub fn segments(n: usize, kind: AudioKind) -> Vec<(usize, usize)> {
    match kind {
        AudioKind::Gemma4UA => vec![(0, n)],
        AudioKind::Gemma4A => (0..n)
            .step_by(SEGMENT_SAMPLES)
            .map(|s| (s, (s + SEGMENT_SAMPLES).min(n)))
            .filter(|&(s, e)| mel_frames(e - s) > 0)
            .collect(),
    }
}

/// The rows a clip of `n` samples encodes to.
pub fn rows_for(n: usize, config: &AudioConfig) -> usize {
    segments(n, config.kind)
        .iter()
        .map(|&(s, e)| match config.kind {
            AudioKind::Gemma4A => conv_out(conv_out(mel_frames(e - s))),
            AudioKind::Gemma4UA => (e - s).div_ceil(config.feature_dim as usize),
        })
        .sum()
}

/// A segment's features: `frames` rows of `config.feature_dim`.
pub fn features(samples: &[f32], config: &AudioConfig, threads: usize) -> (Vec<f32>, usize) {
    match config.kind {
        AudioKind::Gemma4UA => {
            let f = config.feature_dim as usize;
            let frames = samples.len().div_ceil(f);
            let mut out = vec![0.0f32; frames * f];
            out[..samples.len()].copy_from_slice(samples);
            (out, frames)
        }
        AudioKind::Gemma4A => {
            let bank = MelBank::new(config.feature_dim as usize);
            let frames = mel_frames(samples.len());
            (bank.log_mel(samples, threads), frames)
        }
    }
}

/// gemma4a's log-mel spectrogram as llama.cpp's CPU backend computes it
/// (mtmd_audio_log_mel, in float): a DFT matrix with the window folded in
/// (rows window[j] cos and window[j] sin of 2 pi j k / 512, from float
/// sin/cos tables), times each frame; the magnitude sqrt(re^2 + im^2); times
/// the HTK mel filter bank of fill_mel_filterbank_matrix (built in double,
/// stored as float); floored at 0.001; the natural log. Both products are
/// ggml_vec_dot_f32's (tinyBLAS declines them: 514 rows, 257 columns): four
/// four-lane fused accumulators over steps of 16, reduced, the rest fused on. Same operations in the same
/// order: the features match llama.cpp's bit for bit (they feed 8-bit
/// quantised products, which amplify any difference).
pub struct MelBank {
    n_mel: usize,
    /// n_mel x (N_FFT / 2 + 1) weights.
    filters: Vec<f32>,
    /// (N_FFT / 2 + 1) rows of WINDOW values: the real parts' row k, then the imaginary parts'.
    dft: Vec<f32>,
}

const BINS: usize = N_FFT / 2 + 1;

impl MelBank {
    pub fn new(n_mel: usize) -> MelBank {
        let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let sr = SAMPLE_RATE as f64;
        let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sr / 2.0));
        let hz: Vec<f64> = (0..n_mel + 2)
            .map(|i| mel_to_hz(lo + (hi - lo) * (i as f64 / (n_mel + 1) as f64)))
            .collect();
        let step = sr / N_FFT as f64;
        let mut filters = vec![0.0f32; n_mel * BINS];
        for m in 0..n_mel {
            let (l, c, r) = (hz[m], hz[m + 1], hz[m + 2]);
            let (dl, dr) = ((c - l).max(1e-30), (r - c).max(1e-30));
            for k in 0..BINS {
                let f = k as f64 * step;
                let v = if f >= l && f <= c {
                    (f - l) / dl
                } else if f > c && f <= r {
                    (r - f) / dr
                } else {
                    0.0
                };
                filters[m * BINS + k] = v as f32;
            }
        }
        // The tables as fill_sin_cos_table makes them: the float sine of the angle rounded to float.
        let angle = |i: usize| (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64) as f32;
        let window: Vec<f32> = (0..WINDOW)
            .map(|i| 0.5f32 - 0.5f32 * ((2.0f32 * std::f32::consts::PI * i as f32) / WINDOW as f32).cos())
            .collect();
        let mut dft = vec![0.0f32; 2 * BINS * WINDOW];
        for k in 0..BINS {
            for j in 0..WINDOW {
                let q = (j * k) % N_FFT;
                dft[k * WINDOW + j] = window[j] * angle(q).cos();
                dft[(BINS + k) * WINDOW + j] = window[j] * angle(q).sin();
            }
        }
        MelBank { n_mel, filters, dft }
    }

    /// One frame's log-mel row (`frame`: N_FFT samples; the window is zero past WINDOW).
    fn frame(&self, frame: &[f32], mag: &mut [f32], row: &mut [f32]) {
        // The window's zeros add nothing to either sum (a product of zero added to a lane).
        let x = &frame[..WINDOW];
        for k in 0..BINS {
            let (re_row, im_row) = (
                &self.dft[k * WINDOW..(k + 1) * WINDOW],
                &self.dft[(BINS + k) * WINDOW..(BINS + k + 1) * WINDOW],
            );
            let (re, im) = (dot_vec16(re_row, x), dot_vec16(im_row, x));
            mag[k] = (re * re + im * im).sqrt();
        }
        for (m, out) in row.iter_mut().enumerate() {
            let v = dot_vec16(mag, &self.filters[m * BINS..(m + 1) * BINS]);
            *out = v.max(MEL_FLOOR as f32).ln();
        }
    }

    /// The log-mel features of one segment: mel_frames(len) rows of n_mel.
    pub fn log_mel(&self, samples: &[f32], threads: usize) -> Vec<f32> {
        let frames = mel_frames(samples.len());
        let pad_left = WINDOW / 2;
        let needed = if frames == 0 { 0 } else { (frames - 1) * HOP + N_FFT };
        let total = needed.max(samples.len() + pad_left);
        let mut padded = vec![0.0f32; total];
        padded[pad_left..pad_left + samples.len()].copy_from_slice(samples);
        let n_mel = self.n_mel;
        let mut out = vec![0.0f32; frames * n_mel];
        let threads = threads.clamp(1, 64);
        let per = frames.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (c, chunk) in out.chunks_mut(per * n_mel).enumerate() {
                let padded = &padded;
                scope.spawn(move || {
                    let mut mag = vec![0.0f32; BINS];
                    for (i, row) in chunk.chunks_exact_mut(n_mel).enumerate() {
                        let t = c * per + i;
                        self.frame(&padded[t * HOP..t * HOP + N_FFT], &mut mag, row);
                    }
                });
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The log-mel of one frame by a direct DFT in double (llama.cpp's definition).
    fn reference(frame: &[f32], n_mel: usize) -> Vec<f64> {
        let bank = MelBank::new(n_mel);
        let mut mag = vec![0.0f64; N_FFT / 2 + 1];
        for (k, m) in mag.iter_mut().enumerate() {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (j, &x) in frame.iter().enumerate().take(WINDOW) {
                let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / WINDOW as f64).cos();
                let t = -2.0 * std::f64::consts::PI * (j * k) as f64 / N_FFT as f64;
                re += w * x as f64 * t.cos();
                im += w * x as f64 * t.sin();
            }
            *m = (re * re + im * im).sqrt();
        }
        bank.filters
            .chunks_exact(BINS)
            .map(|w| {
                let s: f64 = w.iter().zip(&mag).map(|(&a, &b)| a as f64 * b).sum();
                s.max(MEL_FLOOR).ln()
            })
            .collect()
    }

    #[test]
    fn frame_counts_match_llama_cpp() {
        assert_eq!(mel_frames(1), 0);
        assert_eq!(mel_frames(2), 1);
        assert_eq!(mel_frames(160), 1);
        assert_eq!(mel_frames(SEGMENT_SAMPLES), 2999);
        assert_eq!(segments(SEGMENT_SAMPLES + 1, AudioKind::Gemma4A).len(), 1);
        assert_eq!(segments(SEGMENT_SAMPLES + 2, AudioKind::Gemma4A).len(), 2);
        assert_eq!(conv_out(conv_out(2999)), 750);
    }

    #[test]
    fn mel_matches_a_double_reference() {
        let n = 16000;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin() + 0.05 * ((i * 7919 % 101) as f32 / 50.0 - 1.0)
            })
            .collect();
        let bank = MelBank::new(128);
        let mel = bank.log_mel(&samples, 3);
        let frames = mel_frames(n);
        assert_eq!(mel.len(), frames * 128);
        let mut padded = vec![0.0f32; 160];
        padded.extend_from_slice(&samples);
        padded.resize((frames - 1) * HOP + N_FFT, 0.0);
        let mut worst = 0.0f64;
        for t in [0, 1, 50, frames - 1] {
            let r = reference(&padded[t * HOP..t * HOP + N_FFT], 128);
            for (m, &v) in r.iter().enumerate() {
                worst = worst.max((mel[t * 128 + m] as f64 - v).abs());
            }
        }
        // float sums against double: the quiet bins' logs carry the float rounding
        assert!(worst < 1e-4, "{worst}");
        // one thread gives the same
        assert_eq!(bank.log_mel(&samples, 1), mel);
    }
}
