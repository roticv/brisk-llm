//! A projector file (`--mmproj`): any input must parse and load or fail with an
//! error, never panic; a configuration that parses must satisfy what the encoder
//! and the preprocessing assume; a projector that loads encodes a small image
//! (or fails with an error).
//! Run: cargo +nightly fuzz run projector ../../tests/fuzz_corpus -- -max_len=8192
#![no_main]

use std::sync::Arc;

use brisk_rs::gguf::Gguf;
use brisk_rs::projector;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let bytes = Arc::new(data.to_vec());
    let Ok(file) = Gguf::parse(&bytes) else {
        return;
    };
    let Ok((c, p)) = projector::parse_config(&file) else {
        return;
    };
    assert!(c.embedding_dim % c.head_count == 0 && c.head_dim() % 4 == 0);
    assert!(c.merge >= 1 && c.patch_size > 0 && c.position_side > 0);
    assert!(p.align > 0 && p.min_pixels <= p.max_pixels && p.max_pixels as u64 <= projector::MAX_BUDGET_PIXELS);
    assert!(p.std.iter().all(|s| s.abs() >= 1e-6) && p.mean.iter().all(|m| m.is_finite()));
    let keep = Arc::clone(&bytes) as Arc<dyn std::any::Any + Send + Sync>;
    // SAFETY: the index borrows `bytes`, which `keep` holds for the model's life.
    let Ok(proj) = (unsafe { projector::load_parsed(&file, keep) }) else {
        return;
    };
    let img = brisk_rs::image::Rgb {
        width: 7,
        height: 5,
        data: vec![100; 7 * 5 * 3],
    };
    // Small files hold small models; the budget's minimum can still ask for many tokens.
    let (w, h) = brisk_rs::image::target_size(img.width, img.height, &proj.preprocess);
    if w * h > 1 << 16 {
        return;
    }
    let mut encoder = brisk_rs::multimodal::encoder_for(&proj, 1, None).unwrap();
    let _ = brisk_rs::multimodal::encode(&proj, &img, &mut *encoder);
});
