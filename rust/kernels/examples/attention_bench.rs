//! Times the attention kernels alone at prompt-sized shapes: scores for a
//! tile of queries against all cached keys, then the weighted value sum.
//!
//! Usage: cargo run --release -p brisk-kernels --example attention_bench -- [positions]

mod common;

use std::time::Instant;

use brisk_kernels::f32::{scores_f32, softmax_f32, weighted_sum_f32};
use brisk_kernels::half::float_to_half;
use common::{Mt19937, Normal, arg_usize, seconds};

/// 64 bytes of halves, aligned to a cache line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u16; 32]);

fn halves(lines: &[Line]) -> &[u16] {
    // SAFETY: a Line is 32 u16s with no padding.
    unsafe { std::slice::from_raw_parts(lines.as_ptr().cast(), lines.len() * 32) }
}

fn main() {
    let positions = arg_usize(1, 497);
    let (dim, heads, tile) = (128, 2, 16);
    let kv_dim = dim; // head-major cache: rows are contiguous
    let mut rng = Mt19937::new(1);
    let mut normal = Normal::default();
    // The cache holds halves, on cache-line boundaries: each position's row
    // (256 bytes) then spans four lines, not five. Where malloc happened to
    // put the C++ benchmark's buffers decided this; on the Pi a misaligned
    // value cache cost weighted_sum up to 15%.
    let mut cache = |n: usize| {
        let mut lines = vec![Line([0; 32]); n.div_ceil(32)];
        // SAFETY: the lines are plain u16s, at least n of them.
        let halves = unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr().cast::<u16>(), n) };
        for h in halves {
            *h = float_to_half(normal.sample(&mut rng));
        }
        lines
    };
    let keys_lines = cache(positions * kv_dim);
    let values_lines = cache(positions * kv_dim);
    let keys: &[u16] = halves(&keys_lines);
    let values: &[u16] = halves(&values_lines);
    let queries: Vec<f32> = (0..tile * heads * dim).map(|_| normal.sample(&mut rng)).collect();
    let mut scores = vec![0.0f32; tile * heads * positions];
    let mut out = vec![0.0f32; tile * heads * dim];
    let nq = tile * heads;
    let q: Vec<*const f32> = (0..nq).map(|i| queries[i * dim..].as_ptr()).collect();
    let rows: Vec<*mut f32> = (0..nq)
        .map(|i| scores.as_mut_ptr().wrapping_add(i * positions))
        .collect();

    let bench = |name: &str, macs: f64, f: &mut dyn FnMut()| {
        let mut reps = 0;
        let start = Instant::now();
        while seconds(start) < 1.0 {
            f();
            reps += 1;
        }
        let secs = seconds(start);
        println!(
            "{name:<14} {:7.2} GMAC/s  ({positions} positions, {nq} queries)",
            macs * reps as f64 / secs / 1e9
        );
    };
    let macs = nq as f64 * positions as f64 * dim as f64;
    // SAFETY (all three): the queries, score rows, cache and outputs have the shapes passed.
    bench("scores", macs, &mut || unsafe {
        scores_f32(
            q.as_ptr(),
            nq,
            keys.as_ptr(),
            kv_dim,
            positions,
            dim,
            0.1,
            rows.as_ptr(),
        );
    });
    bench("softmax", 0.0, &mut || {
        for &row in &rows {
            unsafe { softmax_f32(row, positions) };
        }
    });
    bench("weighted_sum", macs, &mut || {
        for t in 0..tile {
            unsafe {
                weighted_sum_f32(
                    values.as_ptr(),
                    kv_dim,
                    positions,
                    rows[t * heads],
                    positions,
                    heads,
                    dim,
                    out.as_mut_ptr().add(t * heads * dim),
                )
            };
        }
    });
}
