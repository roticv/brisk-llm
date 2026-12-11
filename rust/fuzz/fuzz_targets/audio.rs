//! Audio decoding (WAV; FLAC and MP3 refused) and the encoders' preprocessing:
//! any input must decode or fail with an error, never panic; decoded clips
//! respect the duration limit, and their gemma4a log-mel features and gemma4ua
//! frames have the shapes the token counts promise.
//! Run on a copy of the corpus (cargo fuzz adds its finds to the directory):
//!   cp -r ../../tests/audio /tmp/audio-corpus && cargo +nightly fuzz run audio /tmp/audio-corpus -- -max_len=65536
#![no_main]

use brisk_engine::audio::{AudioConfig, AudioKind};
use brisk_rs::audio::{self, decode};
use libfuzzer_sys::fuzz_target;

fn config(kind: AudioKind) -> AudioConfig {
    let a = kind == AudioKind::Gemma4A;
    AudioConfig {
        kind,
        feature_dim: if a { 128 } else { 640 },
        embedding_dim: 1024,
        head_count: 8,
        feed_forward_dim: 4096,
        layer_count: 12,
        conv_channels: [128, 32],
        conv_kernel: 5,
        hidden_dim: 1536,
        output_dim: 1536,
        eps: 1e-6,
    }
}

fuzz_target!(|data: &[u8]| {
    const MAX: f64 = 0.5;
    let Ok(samples) = decode::decode(data, audio::SAMPLE_RATE, MAX) else {
        return;
    };
    assert!(decode::is_audio(data));
    assert!(samples.len() as f64 <= MAX * audio::SAMPLE_RATE as f64 + 2.0);
    for kind in [AudioKind::Gemma4A, AudioKind::Gemma4UA] {
        let c = config(kind);
        let mut rows = 0;
        for (s, e) in audio::segments(samples.len(), kind) {
            let (f, frames) = audio::features(&samples[s..e], &c, 1);
            assert_eq!(f.len(), frames * c.feature_dim as usize);
            rows += c.rows_for(frames);
        }
        assert_eq!(rows, audio::rows_for(samples.len(), &c));
    }
});
