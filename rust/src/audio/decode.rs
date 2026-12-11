//! Audio input: decoding a WAV file into mono `f32` samples at the encoder's
//! sample rate, as llama.cpp's libmtmd does before its audio encoder sees it
//! (`audio_helpers::decode_audio_from_buf` in tools/mtmd/mtmd-helper.cpp, at
//! llama.cpp 230c2d5d, miniaudio 0.11.26).
//!
//! llama.cpp opens the bytes with `ma_decoder_init_memory` and
//! `ma_decoder_config_init(ma_format_f32, 1, rate)`, asks
//! `ma_decoder_get_length_in_pcm_frames` for the output length, sizes its
//! buffer to that, and fills it with `ma_decoder_read_pcm_frames`. Inside
//! miniaudio that is:
//!
//! 1. dr_wav parses the RIFF chunks and converts each sample to `f32` itself
//!    (the decoder asks the WAV backend for `f32`, so miniaudio's own format
//!    converter is never used);
//! 2. the data converter, for N > 1 channels into 1, mixes first
//!    (`ma_channel_converter_process_pcm_frames__mono_out`: a plain average);
//! 3. then resamples the mono stream with the linear resampler and its 4th
//!    order low-pass filter (two biquads), if the rates differ.
//!
//! Each step below names the function it mirrors and keeps its operation
//! order, so the output matches miniaudio bit for bit. One platform caveat:
//! clang contracts `a*b + c` inside one C expression into a fused
//! multiply-add by default (`-ffp-contract=on`) on arm64, which changes the
//! biquad's rounding; [`fmadd`] does the same on aarch64 and plain
//! multiply-then-add elsewhere (what an x86-64 build without FMA does).
//!
//! The bytes are untrusted: every header field is bounds-checked, nothing is
//! allocated from a header value before the duration limit has been checked,
//! allocation failures are errors, and no input panics. Only uncompressed
//! PCM (8-bit unsigned, 16/24/32-bit signed) and IEEE float (32/64-bit) WAV
//! is decoded, including `WAVE_FORMAT_EXTENSIBLE`; FLAC and MP3, which
//! llama.cpp also accepts, are recognised and refused with their own message.

use std::cmp::Ordering;
use std::f64::consts::PI;
use std::fmt;

/// The lowest sample rate accepted (file or target). dr_wav takes anything
/// from 1 Hz; below 1 kHz nothing intelligible survives, so such a header is
/// far more likely broken than real.
pub const MIN_SAMPLE_RATE: u32 = 1000;
/// The highest sample rate accepted: dr_wav's own limit
/// (`MA_DR_WAV_MAX_SAMPLE_RATE`), so nothing llama.cpp rejects is accepted.
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// The most channels accepted (7.1). dr_wav allows 256; nothing real that a
/// speech model is fed has more than 8.
pub const MAX_CHANNELS: u16 = 8;

/// dr_wav's s16 scale, 2^-15 (written `0.000030517578125f` in C).
const S16_SCALE: f32 = 1.0 / 32768.0;

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Why an audio file could not be decoded.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioError {
    /// Not a file llama.cpp would treat as audio (see [`is_audio`]).
    NotAudio,
    /// A well-formed file in a format or of a shape not decoded here (FLAC,
    /// MP3, ADPCM, too many channels, ...).
    Unsupported(String),
    /// A malformed or truncated file.
    Corrupt(String),
    /// Longer than the caller's limit.
    TooLong { seconds: f64, max: f64 },
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AudioError::NotAudio => write!(f, "audio: not a WAV, FLAC or MP3 file"),
            AudioError::Unsupported(what) => write!(f, "audio: {what}"),
            AudioError::Corrupt(what) => write!(f, "audio: corrupt WAV file: {what}"),
            AudioError::TooLong { seconds, max } => {
                write!(f, "audio: {seconds:.1} s long, the limit is {max:.1} s")
            }
        }
    }
}

impl std::error::Error for AudioError {}

fn corrupt<T>(what: impl Into<String>) -> Result<T, AudioError> {
    Err(AudioError::Corrupt(what.into()))
}

fn unsupported<T>(what: impl Into<String>) -> Result<T, AudioError> {
    Err(AudioError::Unsupported(what.into()))
}

/// Whether llama.cpp would hand these bytes to its audio decoder
/// (`audio_helpers::is_audio_file`): RIFF/WAVE, "fLaC", "ID3", or an MPEG
/// frame sync word, in a buffer of at least 12 bytes.
pub fn is_audio(bytes: &[u8]) -> bool {
    if bytes.len() < 12 {
        return false;
    }
    is_wav(bytes) || is_flac(bytes) || is_mp3(bytes)
}

fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn is_flac(bytes: &[u8]) -> bool {
    bytes.starts_with(b"fLaC")
}

fn is_mp3(bytes: &[u8]) -> bool {
    bytes.starts_with(b"ID3") || (bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] & 0xE0 == 0xE0)
}

/// Decodes an audio file into mono `f32` samples at `target_rate` Hz, the way
/// llama.cpp's libmtmd does, refusing files over `max_seconds` long (checked
/// from the header, before anything is decoded or allocated).
pub fn decode(bytes: &[u8], target_rate: u32, max_seconds: f64) -> Result<Vec<f32>, AudioError> {
    if !is_audio(bytes) {
        return Err(AudioError::NotAudio);
    }
    if !is_wav(bytes) {
        // miniaudio would try dr_flac / dr_mp3 here.
        let codec = if is_flac(bytes) { "FLAC" } else { "MP3" };
        return unsupported(format!(
            "{codec} audio is not supported yet, only WAV; convert it first (e.g. ffmpeg -i in -ar 16000 -ac 1 out.wav)"
        ));
    }
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&target_rate) {
        return unsupported(format!("target sample rate {target_rate} Hz is out of range"));
    }

    let wav = parse_wav(bytes)?;
    let frames = wav.frame_count();
    let seconds = frames as f64 / f64::from(wav.sample_rate);
    // Written so that a NaN limit refuses everything.
    if !matches!(
        seconds.partial_cmp(&max_seconds),
        Some(Ordering::Less | Ordering::Equal)
    ) {
        return Err(AudioError::TooLong {
            seconds,
            max: max_seconds,
        });
    }

    let mono = wav.to_mono()?;
    if wav.sample_rate == target_rate {
        return Ok(mono);
    }
    let out_len = frame_count_after_resampling(target_rate, wav.sample_rate, frames as u64);
    let out_len = usize::try_from(out_len).map_err(|_| AudioError::Unsupported("audio too long".into()))?;
    resample(&mono, wav.sample_rate, target_rate, out_len)
}

/// A zero-filled buffer, failing instead of aborting when memory runs out.
fn zeroed(len: usize) -> Result<Vec<f32>, AudioError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| AudioError::Unsupported(format!("cannot allocate {len} samples")))?;
    v.resize(len, 0.0);
    Ok(v)
}

/// How a sample is stored, after `WAVE_FORMAT_EXTENSIBLE` is resolved to its
/// sub-format (dr_wav's `translatedFormatTag` plus `bitsPerSample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleFormat {
    U8,
    S16,
    S24,
    S32,
    F32,
    F64,
}

impl SampleFormat {
    fn bytes(self) -> usize {
        match self {
            SampleFormat::U8 => 1,
            SampleFormat::S16 => 2,
            SampleFormat::S24 => 3,
            SampleFormat::S32 | SampleFormat::F32 => 4,
            SampleFormat::F64 => 8,
        }
    }

    /// One sample to `f32`, as dr_wav's `ma_dr_wav_*_to_f32` do it (exact
    /// expressions kept: u8 and s16 scale in `f32`, s24 and s32 in `f64`).
    /// `b` is exactly `self.bytes()` long.
    fn to_f32(self, b: &[u8]) -> f32 {
        match self {
            // ma_dr_wav_u8_to_f32
            SampleFormat::U8 => (i32::from(b[0]) - 128) as f32 * 0.0078125,
            // ma_dr_wav_s16_to_f32
            SampleFormat::S16 => f32::from(i16::from_le_bytes([b[0], b[1]])) * S16_SCALE,
            // ma_dr_wav_s24_to_f32
            SampleFormat::S24 => {
                let x = i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8;
                (f64::from(x) * 0.000_000_119_209_289_550_781_25) as f32
            }
            // ma_dr_wav_s32_to_f32
            SampleFormat::S32 => (f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0) as f32,
            // ma_dr_wav_read_pcm_frames_f32__ieee: a raw copy
            SampleFormat::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            // ma_dr_wav_f64_to_f32
            SampleFormat::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
        }
    }
}

/// The parts of a WAV file the decoder needs. `data` holds whole frames only.
struct Wav<'a> {
    channels: u16,
    sample_rate: u32,
    format: SampleFormat,
    data: &'a [u8],
}

impl Wav<'_> {
    fn frame_bytes(&self) -> usize {
        usize::from(self.channels) * self.format.bytes()
    }

    fn frame_count(&self) -> usize {
        self.data.len() / self.frame_bytes()
    }

    /// Every frame converted to `f32` and mixed down to one channel. For more
    /// than one channel this is miniaudio's `mono_out` channel conversion
    /// path (taken whenever the output is one channel with the default map,
    /// whatever the input layout): the samples summed in order into an `f32`
    /// starting at zero, then divided by the channel count. One channel is
    /// passed through untouched (miniaudio's passthrough path; adding to zero
    /// would turn -0.0 into +0.0).
    fn to_mono(&self) -> Result<Vec<f32>, AudioError> {
        let mut mono = zeroed(self.frame_count())?;
        let sample_bytes = self.format.bytes();
        let channels = f32::from(self.channels);
        for (out, frame) in mono.iter_mut().zip(self.data.chunks_exact(self.frame_bytes())) {
            *out = if self.channels == 1 {
                self.format.to_f32(frame)
            } else {
                let mut t = 0.0f32;
                for sample in frame.chunks_exact(sample_bytes) {
                    t += self.format.to_f32(sample);
                }
                t / channels
            };
        }
        Ok(mono)
    }
}

/// A read position over the file that behaves like miniaudio's memory
/// decoder callbacks under dr_wav: reads must be satisfied in full, seeks
/// forward are clamped to the end of the file
/// (`ma_decoder__on_seek_memory`).
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn read(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let out = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(out)
    }

    fn read_u16(&mut self) -> Option<u16> {
        self.read(2).map(|b| u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Option<u32> {
        self.read(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn skip(&mut self, n: u64) {
        let left = (self.bytes.len() - self.pos) as u64;
        self.pos += usize::try_from(n.min(left)).unwrap_or(0);
    }
}

/// The fields of a `fmt ` chunk dr_wav uses.
struct Fmt {
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
    sub_format_tag: u16,
}

/// Parses a `fmt ` chunk body of `size` bytes as dr_wav does in
/// `ma_dr_wav_init__internal`: 16 bytes required; past that a `cbSize`,
/// which must be 22 for `WAVE_FORMAT_EXTENSIBLE` (whose sub-format GUID's
/// first two bytes become the format tag) and is skipped otherwise; the
/// declared size must cover what was read.
fn parse_fmt(r: &mut Reader<'_>, size: u32) -> Result<Fmt, AudioError> {
    if size < 16 {
        return corrupt(format!("fmt chunk is {size} bytes, needs 16"));
    }
    let truncated = || AudioError::Corrupt("truncated fmt chunk".into());
    let format_tag = r.read_u16().ok_or_else(truncated)?;
    let channels = r.read_u16().ok_or_else(truncated)?;
    let sample_rate = r.read_u32().ok_or_else(truncated)?;
    let _avg_bytes_per_sec = r.read_u32().ok_or_else(truncated)?;
    let block_align = r.read_u16().ok_or_else(truncated)?;
    let bits_per_sample = r.read_u16().ok_or_else(truncated)?;
    let mut sub_format_tag = 0;
    if size > 16 {
        let extended = r.read_u16().ok_or_else(truncated)?;
        if extended > 0 {
            if format_tag == WAVE_FORMAT_EXTENSIBLE {
                if extended != 22 {
                    return corrupt(format!(
                        "WAVE_FORMAT_EXTENSIBLE with a {extended}-byte extension, needs 22"
                    ));
                }
                let ext = r.read(22).ok_or_else(truncated)?;
                // validBitsPerSample (2), channelMask (4), then the GUID.
                sub_format_tag = u16::from_le_bytes([ext[6], ext[7]]);
            } else {
                r.skip(u64::from(extended));
            }
        }
        let read = 18 + u64::from(extended);
        let Some(leftover) = u64::from(size).checked_sub(read) else {
            return corrupt("fmt chunk extension is larger than the chunk");
        };
        r.skip(leftover);
    }
    r.skip(u64::from(size % 2));
    Ok(Fmt {
        format_tag,
        channels,
        sample_rate,
        block_align,
        bits_per_sample,
        sub_format_tag,
    })
}

/// Walks the RIFF chunks as `ma_dr_wav_init__internal` does without metadata
/// (what `ma_decoder` uses): the RIFF size is ignored; chunks are visited in
/// order, each followed by its pad byte if odd-sized; the walk stops at the
/// `data` chunk (so `fmt ` must come before it, and anything after it is
/// ignored) or when no complete chunk header is left. A `data` size past the
/// end of the file (including the 0xFFFFFFFF "unknown" size) is cut to the
/// end of the file, then to whole frames.
fn parse_wav(bytes: &[u8]) -> Result<Wav<'_>, AudioError> {
    let mut r = Reader { bytes, pos: 12 };
    let mut fmt = None;
    let mut data = None;
    while let Some(id) = r.read(4) {
        let Some(size) = r.read_u32() else { break };
        match id {
            b"fmt " => fmt = Some(parse_fmt(&mut r, size)?),
            b"data" => {
                data = Some((r.pos, u64::from(size)));
                break;
            }
            b"fact" => {
                // dr_wav reads (and, for PCM/float, ignores) the sample count.
                if size < 4 || r.read(4).is_none() {
                    return corrupt("truncated fact chunk");
                }
                r.skip(u64::from(size - 4) + u64::from(size % 2));
            }
            _ => r.skip(u64::from(size) + u64::from(size % 2)),
        }
    }
    let Some((data_pos, data_size)) = data else {
        return corrupt("no data chunk");
    };
    let Some(fmt) = fmt else {
        return corrupt("no fmt chunk before the data chunk");
    };

    // dr_wav's own sanity checks.
    if fmt.sample_rate == 0 || fmt.channels == 0 || fmt.bits_per_sample == 0 || fmt.block_align == 0 {
        return corrupt("zero sample rate, channel count, sample size or block size");
    }
    if fmt.sample_rate > MAX_SAMPLE_RATE || fmt.bits_per_sample > 64 || fmt.channels > 256 {
        return corrupt(format!(
            "{} Hz, {} channels, {} bits per sample",
            fmt.sample_rate, fmt.channels, fmt.bits_per_sample
        ));
    }
    // Ours.
    if fmt.sample_rate < MIN_SAMPLE_RATE {
        return unsupported(format!(
            "sample rate {} Hz is below {MIN_SAMPLE_RATE} Hz",
            fmt.sample_rate
        ));
    }
    if fmt.channels > MAX_CHANNELS {
        return unsupported(format!(
            "{} channels (at most {MAX_CHANNELS} are supported)",
            fmt.channels
        ));
    }

    let tag = if fmt.format_tag == WAVE_FORMAT_EXTENSIBLE {
        fmt.sub_format_tag
    } else {
        fmt.format_tag
    };
    let format = match (tag, fmt.bits_per_sample) {
        (WAVE_FORMAT_PCM, 8) => SampleFormat::U8,
        (WAVE_FORMAT_PCM, 16) => SampleFormat::S16,
        (WAVE_FORMAT_PCM, 24) => SampleFormat::S24,
        (WAVE_FORMAT_PCM, 32) => SampleFormat::S32,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => SampleFormat::F32,
        (WAVE_FORMAT_IEEE_FLOAT, 64) => SampleFormat::F64,
        (WAVE_FORMAT_PCM, bits) => return unsupported(format!("{bits}-bit PCM WAV")),
        (WAVE_FORMAT_IEEE_FLOAT, bits) => return unsupported(format!("{bits}-bit float WAV")),
        (tag, _) => {
            return unsupported(format!(
                "WAV encoding {} (only PCM and float are supported)",
                codec_name(tag)
            ));
        }
    };
    let frame_bytes = usize::from(fmt.channels) * format.bytes();
    if usize::from(fmt.block_align) != frame_bytes {
        return corrupt(format!(
            "block size {} does not match {} channels of {} bits",
            fmt.block_align, fmt.channels, fmt.bits_per_sample
        ));
    }

    // data_pos <= bytes.len(): it is the reader's position after a full read.
    let available = bytes.len() - data_pos;
    let size = usize::try_from(data_size).unwrap_or(usize::MAX).min(available);
    let size = size - size % frame_bytes;
    if size == 0 {
        // llama.cpp fails too: a zero length makes ma_decoder_read_pcm_frames
        // return MA_INVALID_ARGS.
        return corrupt("no complete audio frames");
    }
    let data = &bytes[data_pos..data_pos + size];
    Ok(Wav {
        channels: fmt.channels,
        sample_rate: fmt.sample_rate,
        format,
        data,
    })
}

fn codec_name(tag: u16) -> String {
    let name = match tag {
        0x0002 => "MS ADPCM",
        0x0006 => "A-law",
        0x0007 => "mu-law",
        0x0011 => "IMA ADPCM",
        0x0031 => "GSM 6.10",
        0x0050 | 0x0055 => "MPEG",
        _ => return format!("0x{tag:04X}"),
    };
    format!("{name} (0x{tag:04X})")
}

/// The output length llama.cpp sizes its buffer to:
/// `ma_calculate_frame_count_after_resampling`, quirks included (the
/// rounding-up test compares mismatched quantities, so it fires essentially
/// only for integer down-sampling ratios). Uses the unreduced rates. Frames
/// the resampler does not produce stay zero in llama.cpp's buffer; frames past
/// this length are never produced.
fn frame_count_after_resampling(rate_out: u32, rate_in: u32, frames_in: u64) -> u64 {
    if rate_in == 0 || rate_out == 0 || frames_in == 0 {
        return 0;
    }
    if rate_in == rate_out {
        return frames_in;
    }
    let (rate_in, rate_out, frames_in) = (u128::from(rate_in), u128::from(rate_out), u128::from(frames_in));
    let mut out = frames_in * rate_out / rate_in;
    let from_frac = (out * (rate_in / rate_out)) / rate_out;
    let preliminary = out * (rate_in % rate_out) + from_frac;
    if preliminary <= frames_in {
        out += 1;
    }
    u64::try_from(out).unwrap_or(u64::MAX)
}

/// `a*b + c` the way the compiled miniaudio evaluates it inside one C
/// expression: fused on aarch64 (clang's default `-ffp-contract=on` emits
/// `fmadd`), separately rounded elsewhere.
#[inline]
fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// One second-order low-pass section: `ma_lpf2` = `ma_biquad`, transposed
/// direct form II, coefficients computed in `f64` and stored as `f32`.
#[derive(Debug, Clone)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    r1: f32,
    r2: f32,
}

impl Biquad {
    /// `ma_lpf2__get_biquad_config` then `ma_biquad_reinit`'s normalisation.
    fn low_pass(sample_rate: u32, cutoff: f64, q: f64) -> Self {
        let w = 2.0 * PI * cutoff / f64::from(sample_rate);
        let s = w.sin();
        let c = (PI * 0.5 - w).sin(); // ma_cosd
        let a = s / (2.0 * q);
        let (b0, b1, b2) = ((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0);
        let (a0, a1, a2) = (1.0 + a, -2.0 * c, 1.0 - a);
        Biquad {
            b0: (b0 / a0) as f32,
            b1: (b1 / a0) as f32,
            b2: (b2 / a0) as f32,
            a1: (a1 / a0) as f32,
            a2: (a2 / a0) as f32,
            r1: 0.0,
            r2: 0.0,
        }
    }

    /// `ma_biquad_process_pcm_frame_f32__direct_form_2_transposed`:
    /// `y = b0*x + r1; r1 = b1*x - a1*y + r2; r2 = b2*x - a2*y;`
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = fmadd(self.b0, x, self.r1);
        self.r1 = fmadd(self.b1, x, -(self.a1 * y)) + self.r2;
        self.r2 = fmadd(self.b2, x, -(self.a2 * y));
        y
    }
}

/// The order of the resampler's low-pass filter: `MA_DEFAULT_RESAMPLER_LPF_ORDER`
/// (`ma_decoder_config_init` uses `ma_resampler_config_init`'s default).
const LPF_ORDER: u32 = 4;

/// miniaudio's mono `f32` linear resampler (`ma_linear_resampler`): the rates
/// reduced by their GCD; a fixed-point read position (`in_time_int` whole
/// input frames still to load, `in_time_frac` in units of 1/`rate_out`)
/// starting with one frame to load and a zero previous sample, so the output
/// lags the input by one frame; linear interpolation between the last two
/// loaded frames; a Butterworth low-pass at half the lower rate (`ma_lpf`:
/// order 4 = two biquads), applied to each input frame as it is loaded when
/// down-sampling, and to each output frame when up-sampling.
struct LinearResampler {
    rate_out: u32,
    advance_int: u32,
    advance_frac: u32,
    in_time_int: u32,
    in_time_frac: u32,
    x0: f32,
    x1: f32,
    downsample: bool,
    lpf: Vec<Biquad>,
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl LinearResampler {
    /// `ma_linear_resampler_init_preallocated` + `ma_linear_resampler_set_rate_internal`
    /// + `ma_lpf_reinit__internal`. Both rates must be nonzero.
    fn new(rate_in: u32, rate_out: u32) -> Self {
        let g = gcd(rate_in, rate_out);
        let (rate_in, rate_out) = (rate_in / g, rate_out / g);
        let lpf_rate = rate_in.max(rate_out);
        let cutoff = f64::from(rate_in.min(rate_out)) * 0.5 * 1.0; // lpfNyquistFactor = 1
        let lpf = (0..LPF_ORDER / 2)
            .map(|i| {
                // Even order: a = (1 + 2i) * pi / (2 * order); q = 1 / (2 cos a).
                let a = f64::from(1 + i * 2) * (PI / f64::from(LPF_ORDER * 2));
                let q = 1.0 / (2.0 * (PI * 0.5 - a).sin());
                Biquad::low_pass(lpf_rate, cutoff, q)
            })
            .collect();
        LinearResampler {
            rate_out,
            advance_int: rate_in / rate_out,
            advance_frac: rate_in % rate_out,
            in_time_int: 1,
            in_time_frac: 0,
            x0: 0.0,
            x1: 0.0,
            downsample: rate_in > rate_out,
            lpf,
        }
    }

    /// `ma_lpf_process_pcm_frame_f32`: the sections in order.
    fn filter(&mut self, mut x: f32) -> f32 {
        for bq in &mut self.lpf {
            x = bq.process(x);
        }
        x
    }

    /// The next output frame, loading input frames as needed
    /// (`ma_linear_resampler_process_pcm_frames_f32_{down,up}sample`), or
    /// `None` once a frame is needed and the input is exhausted: miniaudio
    /// never pads the end of the input.
    fn next(&mut self, input: &mut impl Iterator<Item = f32>) -> Option<f32> {
        while self.in_time_int > 0 {
            let x = input.next()?;
            self.x0 = self.x1;
            self.x1 = if self.downsample { self.filter(x) } else { x };
            self.in_time_int -= 1;
        }
        // ma_linear_resampler_interpolate_frame_f32 / ma_mix_f32_fast.
        let a = self.in_time_frac as f32 / self.rate_out as f32;
        let r0 = self.x1 - self.x0;
        let r1 = r0 * a;
        let mut y = self.x0 + r1;
        if !self.downsample {
            y = self.filter(y);
        }
        self.in_time_int += self.advance_int;
        self.in_time_frac += self.advance_frac;
        if self.in_time_frac >= self.rate_out {
            self.in_time_frac -= self.rate_out;
            self.in_time_int += 1;
        }
        Some(y)
    }
}

/// Resamples a mono stream into a buffer of exactly `out_len` frames (what
/// llama.cpp allocates): as many as the resampler produces, then zeros.
/// Feeding the whole stream at once gives the same samples as miniaudio's
/// chunked reads, since the resampler only ever consumes the frames it needs.
fn resample(input: &[f32], rate_in: u32, rate_out: u32, out_len: usize) -> Result<Vec<f32>, AudioError> {
    let mut out = zeroed(out_len)?;
    let mut rs = LinearResampler::new(rate_in, rate_out);
    let mut frames = input.iter().copied();
    for slot in &mut out {
        match rs.next(&mut frames) {
            Some(y) => *slot = y,
            None => break,
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KSUBTYPE_TAIL: [u8; 14] = [
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut v = id.to_vec();
        v.extend_from_slice(&(body.len() as u32).to_le_bytes());
        v.extend_from_slice(body);
        if body.len() % 2 == 1 {
            v.push(0);
        }
        v
    }

    fn fmt_body(tag: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let align = channels * bits / 8;
        let mut v = Vec::new();
        v.extend_from_slice(&tag.to_le_bytes());
        v.extend_from_slice(&channels.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        v.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
        v.extend_from_slice(&align.to_le_bytes());
        v.extend_from_slice(&bits.to_le_bytes());
        v
    }

    fn ext_fmt_body(sub: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let mut v = fmt_body(WAVE_FORMAT_EXTENSIBLE, channels, rate, bits);
        v.extend_from_slice(&22u16.to_le_bytes());
        v.extend_from_slice(&bits.to_le_bytes());
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&sub.to_le_bytes());
        v.extend_from_slice(&KSUBTYPE_TAIL);
        v
    }

    fn riff(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body: Vec<u8> = chunks.concat();
        let mut v = b"RIFF".to_vec();
        v.extend_from_slice(&(body.len() as u32 + 4).to_le_bytes());
        v.extend_from_slice(b"WAVE");
        v.extend_from_slice(&body);
        v
    }

    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        riff(&[
            chunk(b"fmt ", &fmt_body(tag, channels, rate, bits)),
            chunk(b"data", data),
        ])
    }

    fn s16(samples: &[i16]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    fn dec(bytes: &[u8]) -> Result<Vec<f32>, AudioError> {
        decode(bytes, 16000, 60.0)
    }

    #[test]
    fn detects_audio_like_llama_cpp() {
        assert!(is_audio(b"RIFF\0\0\0\0WAVEfmt "));
        assert!(is_audio(b"fLaC\0\0\0\0\0\0\0\0"));
        assert!(is_audio(b"ID3\x04\0\0\0\0\0\0\0\0"));
        assert!(is_audio(&[0xFF, 0xFB, 0x90, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert!(!is_audio(b"RIFF\0\0\0\0AVI LIST"));
        assert!(!is_audio(b"RIFF\0\0\0\0WAV")); // under 12 bytes
        assert!(!is_audio(b"\x89PNG\r\n\x1a\n\0\0\0\0"));
        assert_eq!(dec(b"hello world!!"), Err(AudioError::NotAudio));
    }

    #[test]
    fn flac_and_mp3_are_refused_by_name() {
        let flac = dec(b"fLaC\0\0\0\x22\0\0\0\0\0\0").unwrap_err();
        assert!(
            matches!(&flac, AudioError::Unsupported(m) if m.starts_with("FLAC")),
            "{flac}"
        );
        let mp3 = dec(b"ID3\x04\0\0\0\0\0\0\0\0\0").unwrap_err();
        assert!(
            matches!(&mp3, AudioError::Unsupported(m) if m.starts_with("MP3")),
            "{mp3}"
        );
        let sync = dec(&[0xFF, 0xF3, 0x64, 0xC4, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap_err();
        assert!(
            matches!(&sync, AudioError::Unsupported(m) if m.starts_with("MP3")),
            "{sync}"
        );
    }

    #[test]
    fn integer_and_float_formats_convert_like_dr_wav() {
        let u8_wav = wav(1, 1, 16000, 8, &[0, 128, 255, 64]);
        assert_eq!(dec(&u8_wav).unwrap(), [-1.0, 0.0, 127.0 / 128.0, -0.5]);

        let s16_wav = wav(1, 1, 16000, 16, &s16(&[i16::MIN, 0, i16::MAX, 16384]));
        assert_eq!(dec(&s16_wav).unwrap(), [-1.0, 0.0, 32767.0 / 32768.0, 0.5]);

        let s24: Vec<u8> = [-8_388_608i32, 0, 8_388_607, 4_194_304, -1]
            .iter()
            .flat_map(|s| s.to_le_bytes()[..3].to_vec())
            .collect();
        let s24_wav = wav(1, 1, 16000, 24, &s24);
        let expect = [
            -1.0,
            0.0,
            (8_388_607.0f64 / 8_388_608.0) as f32,
            0.5,
            (-1.0f64 / 8_388_608.0) as f32,
        ];
        assert_eq!(dec(&s24_wav).unwrap(), expect);

        let s32: Vec<u8> = [i32::MIN, 0, i32::MAX, 1 << 30]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let s32_wav = wav(1, 1, 16000, 32, &s32);
        assert_eq!(dec(&s32_wav).unwrap(), [-1.0, 0.0, 1.0, 0.5]); // i32::MAX rounds to 1.0 in f32

        let f32s = [0.25f32, -0.75, 1.5, -0.0];
        let f32_wav = wav(
            3,
            1,
            16000,
            32,
            &f32s.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>(),
        );
        let got = dec(&f32_wav).unwrap();
        assert_eq!(got, f32s);
        assert!(got[3].is_sign_negative(), "mono passes -0.0 through untouched");

        let f64s = [0.1f64, -0.5, 1e-40];
        let f64_wav = wav(
            3,
            1,
            16000,
            64,
            &f64s.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>(),
        );
        assert_eq!(dec(&f64_wav).unwrap(), [0.1f32, -0.5, 1e-40f64 as f32]);
    }

    #[test]
    fn extensible_formats_use_the_sub_format() {
        let data = s16(&[1000, -1000, 2000, 0]);
        let ext = riff(&[chunk(b"fmt ", &ext_fmt_body(1, 2, 16000, 16)), chunk(b"data", &data)]);
        let plain = wav(1, 2, 16000, 16, &data);
        assert_eq!(dec(&ext).unwrap(), dec(&plain).unwrap());

        let f: Vec<u8> = [0.5f32, 0.25].iter().flat_map(|s| s.to_le_bytes()).collect();
        let ext_f = riff(&[chunk(b"fmt ", &ext_fmt_body(3, 1, 16000, 32)), chunk(b"data", &f)]);
        assert_eq!(dec(&ext_f).unwrap(), [0.5, 0.25]);

        let alaw = riff(&[chunk(b"fmt ", &ext_fmt_body(6, 1, 16000, 8)), chunk(b"data", &[1, 2])]);
        assert!(matches!(dec(&alaw), Err(AudioError::Unsupported(m)) if m.contains("A-law")));

        // An EXTENSIBLE header whose extension is not 22 bytes is refused, as dr_wav does.
        let mut bad = fmt_body(WAVE_FORMAT_EXTENSIBLE, 1, 16000, 16);
        bad.extend_from_slice(&10u16.to_le_bytes());
        bad.extend_from_slice(&[0; 10]);
        assert!(matches!(
            dec(&riff(&[chunk(b"fmt ", &bad), chunk(b"data", &[0; 4])])),
            Err(AudioError::Corrupt(_))
        ));
    }

    #[test]
    fn channels_are_averaged_in_order() {
        let stereo = wav(1, 2, 16000, 16, &s16(&[16384, -8192, 100, 300]));
        let l = 16384.0f32 * S16_SCALE;
        let r = -8192.0f32 * S16_SCALE;
        let l2 = 100.0f32 * S16_SCALE;
        let r2 = 300.0f32 * S16_SCALE;
        assert_eq!(dec(&stereo).unwrap(), [(l + r) / 2.0, (l2 + r2) / 2.0]);

        let six: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let bytes: Vec<u8> = six.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut t = 0.0f32;
        for s in &six {
            t += s;
        }
        assert_eq!(dec(&wav(3, 6, 16000, 32, &bytes)).unwrap(), [t / 6.0]);

        let nine = wav(1, 9, 16000, 16, &s16(&[0; 9]));
        assert!(matches!(dec(&nine), Err(AudioError::Unsupported(_))));
    }

    #[test]
    fn odd_chunks_padding_and_trailing_chunks() {
        let data = s16(&[1, 2, 3]);
        let file = riff(&[
            chunk(b"LIST", b"abc"), // odd size: a pad byte follows
            chunk(b"fmt ", &fmt_body(1, 1, 16000, 16)),
            chunk(b"fact", &3u32.to_le_bytes()),
            chunk(b"junk", b"x"),
            chunk(b"data", &data),
            chunk(b"LIST", b"after the data"),
        ]);
        assert_eq!(dec(&file).unwrap().len(), 3);

        // An odd-length data chunk (u8) followed by its pad byte and another chunk.
        let file = riff(&[
            chunk(b"fmt ", &fmt_body(1, 1, 16000, 8)),
            chunk(b"data", &[128, 255, 0]),
            chunk(b"id3 ", b"zz"),
        ]);
        assert_eq!(dec(&file).unwrap(), [0.0, 127.0 / 128.0, -1.0]);

        // A fmt chunk with a cbSize of 0 and trailing bytes the size covers.
        let mut f = fmt_body(1, 1, 16000, 16);
        f.extend_from_slice(&[0, 0, 9, 9]);
        assert_eq!(
            dec(&riff(&[chunk(b"fmt ", &f), chunk(b"data", &data)])).unwrap().len(),
            3
        );
    }

    #[test]
    fn data_larger_than_the_file_is_cut_to_whole_frames() {
        let mut file = wav(1, 2, 16000, 16, &s16(&[1, 2, 3, 4, 5]));
        // data size field: claims 1000 bytes; 10 are present, 2.5 frames.
        let pos = file.len() - 10 - 4;
        file[pos..pos + 4].copy_from_slice(&1000u32.to_le_bytes());
        assert_eq!(dec(&file).unwrap().len(), 2);
        file[pos..pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(dec(&file).unwrap().len(), 2);
        // The data size limits the frames when the file is longer.
        file[pos..pos + 4].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(dec(&file).unwrap().len(), 1);
    }

    #[test]
    fn hostile_headers_are_errors() {
        let good_fmt = chunk(b"fmt ", &fmt_body(1, 1, 16000, 16));
        let data = chunk(b"data", &s16(&[1, 2]));
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("header only", b"RIFF\0\0\0\0WAVE".to_vec()),
            ("no data", riff(std::slice::from_ref(&good_fmt))),
            ("no fmt", riff(std::slice::from_ref(&data))),
            ("data before fmt", riff(&[data.clone(), good_fmt.clone()])),
            ("empty data", riff(&[good_fmt.clone(), chunk(b"data", &[])])),
            ("partial frame", riff(&[good_fmt.clone(), chunk(b"data", &[1])])),
            (
                "short fmt",
                riff(&[chunk(b"fmt ", &[1, 0, 1, 0, 0x80, 0x3E]), data.clone()]),
            ),
            (
                "zero channels",
                riff(&[chunk(b"fmt ", &fmt_body(1, 0, 16000, 16)), data.clone()]),
            ),
            (
                "zero rate",
                riff(&[chunk(b"fmt ", &fmt_body(1, 1, 0, 16)), data.clone()]),
            ),
            (
                "rate too high",
                riff(&[chunk(b"fmt ", &fmt_body(1, 1, 400_000, 16)), data.clone()]),
            ),
            (
                "rate too low",
                riff(&[chunk(b"fmt ", &fmt_body(1, 1, 999, 16)), data.clone()]),
            ),
            (
                "300 channels",
                riff(&[chunk(b"fmt ", &fmt_body(1, 300, 16000, 16)), data.clone()]),
            ),
            (
                "12-bit",
                riff(&[chunk(b"fmt ", &fmt_body(1, 1, 16000, 12)), data.clone()]),
            ),
            (
                "zero bits",
                riff(&[chunk(b"fmt ", &fmt_body(1, 1, 16000, 0)), data.clone()]),
            ),
            (
                "adpcm",
                riff(&[chunk(b"fmt ", &fmt_body(2, 1, 16000, 4)), data.clone()]),
            ),
            (
                "short fact",
                riff(&[good_fmt.clone(), chunk(b"fact", &[1, 2]), data.clone()]),
            ),
        ];
        for (name, bytes) in &cases {
            assert!(dec(bytes).is_err(), "{name} decoded");
        }

        // Inconsistent block align.
        let mut f = fmt_body(1, 2, 16000, 16);
        f[12..14].copy_from_slice(&6u16.to_le_bytes());
        assert!(matches!(
            dec(&riff(&[chunk(b"fmt ", &f), data.clone()])),
            Err(AudioError::Corrupt(_))
        ));

        // fmt chunk claiming 4 GiB, unknown chunk claiming 4 GiB, cbSize past the chunk.
        let mut huge_fmt = b"fmt ".to_vec();
        huge_fmt.extend_from_slice(&u32::MAX.to_le_bytes());
        huge_fmt.extend_from_slice(&fmt_body(1, 1, 16000, 16));
        huge_fmt.extend_from_slice(&0u16.to_le_bytes());
        assert!(dec(&riff(&[huge_fmt, data.clone()])).is_err());
        let mut huge = b"junk".to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(dec(&riff(&[good_fmt.clone(), huge, data.clone()])).is_err());
        let mut f = fmt_body(1, 1, 16000, 16);
        f.extend_from_slice(&100u16.to_le_bytes());
        assert!(dec(&riff(&[chunk(b"fmt ", &f), data.clone()])).is_err());

        // Every truncation of a valid file, and every single-byte corruption
        // of its header, must return without panicking.
        let file = wav(1, 2, 44100, 16, &s16(&[7; 64]));
        for n in 0..file.len() {
            let _ = dec(&file[..n]);
        }
        for i in 0..44 {
            for v in [0u8, 1, 0x7F, 0x80, 0xFF] {
                let mut f = file.clone();
                f[i] = v;
                let _ = dec(&f);
                let _ = decode(&f, 384_000, 1e9);
                let _ = decode(&f, 1000, 1e9);
            }
        }
    }

    #[test]
    fn duration_limit() {
        let one_second = wav(1, 1, 16000, 16, &vec![0; 32000]);
        assert_eq!(decode(&one_second, 16000, 1.0).unwrap().len(), 16000);
        assert_eq!(
            decode(&one_second, 16000, 0.5),
            Err(AudioError::TooLong { seconds: 1.0, max: 0.5 })
        );
        assert!(matches!(
            decode(&one_second, 16000, f64::NAN),
            Err(AudioError::TooLong { .. })
        ));
        assert!(matches!(decode(&one_second, 0, 10.0), Err(AudioError::Unsupported(_))));
        // A data size that claims hours is cut to the file before the check.
        let mut file = one_second.clone();
        let pos = file.len() - 32000 - 4;
        file[pos..pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode(&file, 16000, 1.0).unwrap().len(), 16000);
    }

    #[test]
    fn output_length_matches_miniaudio() {
        // Integer down-sampling ratios get one extra (zero-tailed) frame.
        assert_eq!(frame_count_after_resampling(16000, 48000, 223_355), 74452);
        assert_eq!(frame_count_after_resampling(16000, 48000, 3), 2);
        assert_eq!(frame_count_after_resampling(16000, 44100, 44100), 16000);
        assert_eq!(frame_count_after_resampling(16000, 8000, 3), 6);
        assert_eq!(frame_count_after_resampling(16000, 16000, 5), 5);
        assert_eq!(frame_count_after_resampling(16000, 8000, 0), 0);
        assert_eq!(frame_count_after_resampling(384_000, 1000, u64::MAX), u64::MAX);
    }

    /// The resampler restated in closed form: output k interpolates between
    /// (filtered) inputs n-1 and n, n = floor(k * in / out), weight
    /// (k * in mod out) / out, with input -1 taken as zero; output stops when
    /// input n does not exist.
    fn reference_resample(input: &[f32], rate_in: u32, rate_out: u32, out_len: usize) -> Vec<f32> {
        let g = gcd(rate_in, rate_out);
        let (ri, ro) = (u64::from(rate_in / g), u64::from(rate_out / g));
        let mut rs = LinearResampler::new(rate_in, rate_out); // for its filter only
        let down = ri > ro;
        let src: Vec<f32> = if down {
            input.iter().map(|&x| rs.filter(x)).collect()
        } else {
            input.to_vec()
        };
        let mut out = vec![0.0; out_len];
        for (k, slot) in out.iter_mut().enumerate() {
            let pos = k as u64 * ri;
            let n = (pos / ro) as usize;
            if n >= src.len() {
                break;
            }
            let x0 = if n == 0 { 0.0 } else { src[n - 1] };
            let a = (pos % ro) as f32 / ro as f32;
            let y = x0 + (src[n] - x0) * a;
            *slot = if down { y } else { rs.filter(y) };
        }
        out
    }

    fn test_signal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 0.37).sin() * 0.6 + (i as f32 * 0.051).cos() * 0.3) * 0.9)
            .collect()
    }

    #[test]
    fn resampler_matches_closed_form() {
        let x = test_signal(5000);
        for (ri, ro) in [
            (44100, 16000),
            (48000, 16000),
            (8000, 16000),
            (22050, 16000),
            (11025, 16000),
            (16000, 44100),
        ] {
            let len = frame_count_after_resampling(ro, ri, x.len() as u64) as usize;
            let got = resample(&x, ri, ro, len).unwrap();
            let want = reference_resample(&x, ri, ro, len);
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{ri}->{ro} frame {i}");
            }
        }
    }

    #[test]
    fn low_pass_passes_dc_and_cuts_above_nyquist() {
        // Down-sampling 48 kHz -> 16 kHz: a constant comes through at unit gain...
        let dc = vec![0.5f32; 4800];
        let out = resample(&dc, 48000, 16000, 1601).unwrap();
        assert!((out[1500] - 0.5).abs() < 1e-4, "{}", out[1500]);
        // ...a 20 kHz tone (above the new 8 kHz Nyquist) is mostly removed.
        let tone: Vec<f32> = (0..4800)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * (20.0 / 48.0)).sin())
            .collect();
        let out = resample(&tone, 48000, 16000, 1601).unwrap();
        let peak = out[800..1500].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak < 0.05, "{peak}");
        // The first output frame is the zero "previous" sample.
        assert_eq!(out[0], 0.0);
    }

    /// Samples from llama.cpp's miniaudio (the C harness, clang -O3 arm64) for
    /// two generated files: 44.1 kHz stereo s16 and 8 kHz mono s16, s[i] =
    /// (i * 7919 + c * 3001) % 20000 - 10000.
    fn generated(channels: u16, rate: u32, frames: usize) -> Vec<u8> {
        let mut v = Vec::new();
        for i in 0..frames {
            for c in 0..usize::from(channels) {
                v.push(((i * 7919 + c * 3001) % 20000) as i16 - 10000);
            }
        }
        wav(1, channels, rate, 16, &s16(&v))
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn matches_miniaudio_known_values() {
        let down = dec(&generated(2, 44100, 441)).unwrap();
        assert_eq!(down.len(), MINIAUDIO_DOWN.0);
        for &(i, bits) in MINIAUDIO_DOWN.1 {
            assert_eq!(down[i].to_bits(), bits, "44.1 kHz stereo frame {i}");
        }
        let up = dec(&generated(1, 8000, 80)).unwrap();
        assert_eq!(up.len(), MINIAUDIO_UP.0);
        for &(i, bits) in MINIAUDIO_UP.1 {
            assert_eq!(up[i].to_bits(), bits, "8 kHz mono frame {i}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    const MINIAUDIO_DOWN: (usize, &[(usize, u32)]) = (
        160,
        &[
            (0, 0x00000000),
            (1, 0xBDA13860),
            (2, 0x3D02CB4C),
            (3, 0x3CF8C18C),
            (4, 0x3CF9AF67),
            (5, 0x3C9EF0F1),
            (6, 0x3C017BDC),
            (7, 0x3C697870),
            (8, 0xBC854FE9),
            (9, 0x3C183902),
            (10, 0xBD00A0CB),
            (11, 0xBB9C3D09),
            (12, 0xBD377573),
            (13, 0xBCC849E0),
            (14, 0xBD42C65B),
            (15, 0xBCBDA0B2),
            (16, 0x3D7B86BF),
            (17, 0xBD6A4D49),
            (18, 0x3D0E58BB),
            (19, 0xBD4414C6),
            (20, 0x3D6D129A),
            (21, 0x3D20A693),
            (22, 0x3C4BBA42),
            (23, 0x3D088148),
            (154, 0xBB897B9C),
            (155, 0xBD21AF86),
            (156, 0xBCC3996A),
            (157, 0xBD2D006C),
            (158, 0xBC94D084),
            (159, 0x3D6B1A0A),
        ],
    );
    #[cfg(target_arch = "aarch64")]
    const MINIAUDIO_UP: (usize, &[(usize, u32)]) = (
        160,
        &[
            (0, 0x00000000),
            (1, 0xBC6AF3BF),
            (2, 0xBDB036CF),
            (3, 0xBE582FB7),
            (4, 0xBE8699F2),
            (5, 0xBE183346),
            (6, 0x3D0A7037),
            (7, 0x3E08B1F3),
            (8, 0x3DAC19B0),
            (9, 0xBD92878C),
            (10, 0xBE1F94D5),
            (11, 0xBD32F54B),
            (12, 0x3E1ACC0B),
            (13, 0x3E813E03),
            (14, 0x3E4A3E02),
            (15, 0x3D28BF63),
            (16, 0xBD268952),
            (17, 0x3D30AE5B),
            (18, 0x3DBF7ED2),
            (19, 0xBD4B0A2A),
            (20, 0xBE35FA9C),
            (21, 0xBD9225FF),
            (22, 0x3E127B02),
            (23, 0x3E7CD3C8),
            (154, 0x3D40F924),
            (155, 0xBDC4FE6E),
            (156, 0xBE64EF3F),
            (157, 0xBDEFDA1B),
            (158, 0x3DC68F49),
            (159, 0x3E4D948C),
        ],
    );
}
