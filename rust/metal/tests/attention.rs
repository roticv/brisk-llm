//! Checks the drafted round's attention kernel (`attention_round` with
//! `attention_combine`) against a float reference: causal, a sliding window over
//! a ring of rows, a bidirectional block, heads of 64 and 128, several splits, prompts in blocks.
//! Skipped when there is no Metal device.
#![cfg(target_os = "macos")]

use brisk_kernels::half::{float_to_half, half_to_float};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }
}

fn check(n: usize, heads: usize, kv_heads: usize, d: usize, position0: usize, window: usize, span_end: usize) -> bool {
    let rows = if window != 0 { window + 512 } else { position0 + n + 64 };
    let mut rng = Rng(0x9E37_79B9 + (n * 131 + heads * 17 + d + position0) as u64);
    let q: Vec<f32> = (0..n * heads * d).map(|_| rng.next() * 2.0).collect();
    // keys and values as the cache holds them (halves)
    let round = |x: f32| half_to_float(float_to_half(x));
    let k: Vec<f32> = (0..kv_heads * rows * d).map(|_| round(rng.next() * 2.0)).collect();
    let v: Vec<f32> = (0..kv_heads * rows * d).map(|_| round(rng.next())).collect();
    let group = heads / kv_heads;
    let scale = 1.0 / (d as f64).sqrt();
    let mut ok = true;
    for chunk in [128usize, 256] {
        let got = brisk_metal::attention_round(
            &q, &k, &v, n, heads, kv_heads, d, position0, rows, window, span_end, chunk,
        )
        .expect("attention_round");
        let mut worst = 0.0f64;
        for t in 0..n {
            let own = position0 + t + 1;
            let visible = own.max(span_end);
            let start = if window != 0 && own > window { own - window } else { 0 };
            for h in 0..heads {
                let kv = h / group;
                let qr = &q[(t * heads + h) * d..][..d];
                let scores: Vec<f64> = (start..visible)
                    .map(|pos| {
                        let kr = &k[(kv * rows + pos % rows) * d..][..d];
                        // the kernel's queries are halves
                        qr.iter()
                            .zip(kr)
                            .map(|(&a, &b)| round(a) as f64 * b as f64)
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = w.iter().sum();
                for e in 0..d {
                    let want: f64 = (start..visible)
                        .zip(&w)
                        .map(|(pos, wi)| wi * v[(kv * rows + pos % rows) * d + e] as f64)
                        .sum::<f64>()
                        / sum;
                    worst = worst.max((want - got[(t * heads + h) * d + e] as f64).abs());
                }
            }
        }
        // the probabilities are halves on the matrix unit: errors of about 1e-3 of the values
        let good = worst < 5e-3;
        println!(
            "n {n} heads {heads}/{kv_heads} d {d} position {position0} window {window} span_end {span_end} chunk {chunk}: max abs error {worst:.2e} {}",
            if good { "ok" } else { "FAILED" }
        );
        ok &= good;
    }
    ok
}

#[test]
fn attention_round_matches_the_reference() {
    if !brisk_metal::available() {
        println!("no Metal device, skipped");
        return;
    }
    let mut ok = true;
    ok &= check(8, 32, 2, 128, 1000, 0, 0); // Muse Glimmer's global layers
    ok &= check(5, 16, 4, 64, 300, 0, 0); // 64-wide heads, 5 tokens
    ok &= check(8, 32, 2, 128, 3000, 2048, 0); // a sliding layer: the window over a ring
    ok &= check(8, 32, 8, 128, 500, 0, 508); // a DFlash block: every query sees the block
    ok &= check(2, 8, 8, 128, 40, 0, 0); // fewer positions than a split, 2 tokens
    ok &= check(40, 32, 2, 128, 700, 0, 0); // a prompt: blocks of 8 tokens, one partial
    ok &= check(24, 16, 4, 64, 2900, 2048, 0); // a prompt over a sliding window, blocks of 24
    assert!(ok);
}
