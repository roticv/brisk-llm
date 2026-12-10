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
