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
    let p = Preprocess {
        align: 32,
        min_pixels: 8 * 1024,
        max_pixels: 4096 * 1024,
        mean: [0.5; 3],
        std: [0.5; 3],
    };
    let (planes, w, h) = image::preprocess(&img, &p);
    assert!(w % 32 == 0 && h % 32 == 0 && w * h <= p.max_pixels && planes.len() == 3 * w * h);
});
