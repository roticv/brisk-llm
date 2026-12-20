//! Image decoding (PNG, JPEG) and the encoders' preprocessing: any input must
//! decode or fail with an error, never panic; a decoded image has its stated
//! size, and a small one preprocesses to whole merged patches within the budget.
//! Run: cargo +nightly fuzz run image ../../tests/images -- -max_len=65536
#![no_main]

use brisk_rs::image::{self, Preprocess};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(img) = image::decode(data) else {
        return;
    };
    assert_eq!(img.data.len(), img.width * img.height * 3);
    if img.width * img.height > 1 << 16 {
        return;
    }
    // Qwen's budget (halves to even), Gemma 4's (halves away), Inkling's (padding, no minimum).
    for (align, min_tokens, max_tokens, even, pad) in [
        (32, 8, 4096, true, false),
        (48, 70, 1120, false, false),
        (40, 0, 4096, false, true),
    ] {
        let p = Preprocess {
            align,
            min_pixels: min_tokens * align * align,
            max_pixels: max_tokens * align * align,
            mean: [0.5; 3],
            std: [0.5; 3],
            round_half_even: even,
            pad,
            glimmer: false,
        };
        let (planes, w, h) = image::preprocess(&img, &p);
        assert!(w % align == 0 && h % align == 0 && w * h <= p.max_pixels && planes.len() == 3 * w * h);
        assert_eq!((w, h), image::target_size(img.width, img.height, &p));
    }
});
