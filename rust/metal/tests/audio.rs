//! The GPU audio encoders against the CPU ones (tiny random models, F32 and
//! F16). Skipped when there is no Metal device.
#![cfg(target_os = "macos")]

use std::sync::Arc;

use brisk_engine::audio::{AudioEncoder, AudioKind, Features, test_model};
use brisk_engine::vision::Encoder;

#[test]
fn gpu_audio_encoders_match_the_cpu() {
    if !brisk_metal::available() {
        eprintln!("no Metal device: skipped");
        return;
    }
    for kind in [AudioKind::Gemma4A, AudioKind::Gemma4UA] {
        for half in [false, true] {
            let model = Arc::new(test_model(kind, half, 7));
            let dim = model.config.feature_dim as usize;
            // 37 frames (gemma4a: 10 rows, a partial attention block), and a single frame
            for frames in [37usize, 1] {
                let mut state = 5u64;
                let f: Vec<f32> = (0..frames * dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((state >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 5.0
                    })
                    .collect();
                let features = Features { data: &f, frames };
                let cpu = Encoder::new(2).encode_audio(&model, &features).unwrap();
                let mut gpu_encoder = brisk_metal::AudioEncoder::new(Arc::clone(&model)).unwrap();
                let gpu = gpu_encoder.encode(&features).unwrap();
                assert_eq!((gpu.width, gpu.height, gpu.dim), (cpu.width, cpu.height, cpu.dim));
                let dot: f64 = gpu.data.iter().zip(&cpu.data).map(|(&g, &c)| g as f64 * c as f64).sum();
                let norm = |v: &[f32]| v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
                let cos = dot / (norm(&gpu.data) * norm(&cpu.data));
                assert!(cos > 0.99999, "{kind:?} half {half} frames {frames}: cosine {cos}");
                for (i, (g, c)) in gpu.data.iter().zip(&cpu.data).enumerate() {
                    assert!(
                        (g - c).abs() < 1e-2 * (1.0 + c.abs()),
                        "{kind:?} half {half} frames {frames} at {i}: {g} vs {c}"
                    );
                }
                let again = gpu_encoder.encode(&features).unwrap();
                assert_eq!(again.data, gpu.data);
            }
        }
    }
}
