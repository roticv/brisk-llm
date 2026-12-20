//! The GPU vision encoder against the CPU one, on a small encoder with random
//! weights (F32 and F16), an image whose patch grid needs the position table
//! resized and whose sizes fill no kernel tile. Skipped when there is no Metal device.
#![cfg(target_os = "macos")]

use std::sync::Arc;

use brisk_engine::vision::{Encoder, ImageEncoder, Pixels, test_model};

#[test]
fn gpu_encoder_matches_the_cpu() {
    if !brisk_metal::available() {
        eprintln!("no Metal device: skipped");
        return;
    }
    for half in [false, true] {
        let model = Arc::new(test_model(half, 11));
        let (w, h) = (24, 12); // 12 x 6 patches, 6 x 3 merged tokens
        let mut state = 5u64;
        let px: Vec<f32> = (0..3 * w * h)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let pixels = Pixels {
            data: &px,
            width: w,
            height: h,
        };
        let cpu = Encoder::new(2).encode(&model, &pixels).unwrap();
        let mut gpu_encoder = brisk_metal::VisionEncoder::new(Arc::clone(&model)).unwrap();
        let gpu = gpu_encoder.encode(&pixels).unwrap();
        assert_eq!((gpu.width, gpu.height, gpu.dim), (cpu.width, cpu.height, cpu.dim));
        for (i, (g, c)) in gpu.data.iter().zip(&cpu.data).enumerate() {
            assert!((g - c).abs() < 1e-3 * (1.0 + c.abs()), "half {half} at {i}: {g} vs {c}");
        }
        // the same encoder again (its buffers are made per image)
        let again = gpu_encoder.encode(&pixels).unwrap();
        assert_eq!(again.data, gpu.data);
    }
}

/// Gemma 4's (gemma4v with active clamps and pooling, gemma4uv) and Inkling's
/// GPU encoders against the CPU ones (random F32 and F16 weights).
#[test]
fn gpu_encoders_of_gemma4_and_inkling_match_the_cpu() {
    use brisk_engine::vision::ProjectorKind;
    if !brisk_metal::available() {
        eprintln!("no Metal device: skipped");
        return;
    }
    for (kind, w, h) in [
        (ProjectorKind::Gemma4V, 24, 18),     // 12 x 9 patches, 4 x 3 tokens
        (ProjectorKind::Gemma4UV, 30, 12),    // 5 x 2 tokens
        (ProjectorKind::Inkling2V, 12, 20),   // 6 x 10 patches (positions resized), 3 x 5 tokens
        (ProjectorKind::MuseGlimmer, 16, 12), // 8 x 6 patches in 3 x 3 windows, 4 x 3 tokens
    ] {
        for half in [false, true] {
            let model = Arc::new(brisk_engine::vit::test_model(kind, half, 11));
            let mut state = 5u64;
            let px: Vec<f32> = (0..3 * w * h)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 40) as f32 / (1u64 << 24) as f32
                })
                .collect();
            let pixels = Pixels {
                data: &px,
                width: w,
                height: h,
            };
            let cpu = Encoder::new(2).encode(&model, &pixels).unwrap();
            let mut gpu_encoder = brisk_metal::VisionEncoder::new(Arc::clone(&model)).unwrap();
            let gpu = gpu_encoder.encode(&pixels).unwrap();
            assert_eq!(
                (gpu.width, gpu.height, gpu.dim, gpu.bidirectional),
                (cpu.width, cpu.height, cpu.dim, cpu.bidirectional)
            );
            // The GPU holds the operands of its products in half precision; Gemma 4's
            // unscaled attention makes the tiny model sensitive to it.
            let dot: f64 = gpu.data.iter().zip(&cpu.data).map(|(&g, &c)| g as f64 * c as f64).sum();
            let norm = |v: &[f32]| v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
            let cos = dot / (norm(&gpu.data) * norm(&cpu.data));
            assert!(cos > 0.99999, "{kind:?} half {half}: cosine {cos}");
            for (i, (g, c)) in gpu.data.iter().zip(&cpu.data).enumerate() {
                assert!(
                    (g - c).abs() < 1e-2 * (1.0 + c.abs()),
                    "{kind:?} half {half} at {i}: {g} vs {c}"
                );
            }
            let again = gpu_encoder.encode(&pixels).unwrap();
            assert_eq!(again.data, gpu.data);
        }
    }
}
