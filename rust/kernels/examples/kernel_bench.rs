//! Measures the Q4_0 kernels on one thread, in isolation from the rest of the
//! engine: single-row (memory-bound) and batched (compute-bound) throughput.
//!
//! Usage: cargo run --release -p brisk-kernels --example kernel_bench -- [rows] [cols]

mod common;

use std::time::Instant;

use brisk_kernels::dispatch::{self, KernelSet};
use brisk_kernels::half::float_to_half;
use brisk_kernels::quant::{quantize_q8_0, repack_q4_0x4};
use brisk_kernels::{BLOCK_SIZE, BlockQ4_0, BlockQ4_0x4, BlockQ8_0, WeightFormat};
use common::{Mt19937, Normal, arg_usize, seconds};

const TOKENS: usize = 64;

fn main() {
    let rows = arg_usize(1, 2048);
    let cols = arg_usize(2, 1024);
    let blocks = cols / BLOCK_SIZE;

    let mut rng = Mt19937::new(1);
    let mut w = vec![BlockQ4_0 { d: 0, qs: [0; 16] }; rows * blocks];
    for b in &mut w {
        b.d = float_to_half(0.01);
        for q in &mut b.qs {
            *q = rng.byte();
        }
    }
    let mut normal = Normal::default();
    let x: Vec<f32> = (0..TOKENS * cols).map(|_| normal.sample(&mut rng)).collect();
    let mut xq = vec![BlockQ8_0 { d: 0, qs: [0; 32] }; TOKENS * blocks];
    for t in 0..TOKENS {
        // SAFETY: token t's `cols` floats and `blocks` blocks.
        unsafe { quantize_q8_0(x[t * cols..].as_ptr(), xq[t * blocks..].as_mut_ptr(), cols) };
    }
    let mut out = vec![0.0f32; TOKENS * rows];

    let weight_mb = (w.len() * size_of::<BlockQ4_0>()) as f64 / 1e6;
    let mut packed = vec![BlockQ4_0x4 { d: [0; 4], qs: [0; 64] }; rows / 4 * blocks];
    // SAFETY: rows / 4 * 4 rows of `blocks` blocks in, a quarter as many groups out.
    unsafe { repack_q4_0x4(w.as_ptr(), rows / 4 * 4, blocks, packed.as_mut_ptr()) };
    println!("{rows} x {cols} Q4_0 matrix ({weight_mb:.1} MB), one thread");

    let mut variants: Vec<(&str, WeightFormat, KernelSet)> = vec![(
        "generic",
        WeightFormat::Q4_0,
        dispatch::generic_kernels(WeightFormat::Q4_0).unwrap(),
    )];
    for format in [WeightFormat::Q4_0, WeightFormat::Q4_0x4] {
        for (name, set) in dispatch::neon_kernels(format) {
            variants.push((name, format, set));
        }
    }
    for (name, format, set) in variants {
        let weights = if format == WeightFormat::Q4_0x4 {
            packed.as_ptr().cast()
        } else {
            w.as_ptr().cast()
        };
        // SAFETY (both loops): the matrix, activations and outputs have the shapes passed.
        // Single row: report weight bytes streamed per second.
        let mut reps = 0;
        let mut start = Instant::now();
        while seconds(start) < 0.5 {
            unsafe { (set.matvec)(weights, rows, cols, xq.as_ptr().cast(), out.as_mut_ptr()) };
            reps += 1;
        }
        let single_gbps = weight_mb * reps as f64 / seconds(start) / 1e3;

        // Batched: report multiply-adds per second (activation preparation included).
        let mut prepared: Vec<u8> = Vec::new();
        reps = 0;
        start = Instant::now();
        while seconds(start) < 1.0 {
            let mut input = xq.as_ptr().cast();
            unsafe {
                if let (Some(prepare), Some(bytes)) = (set.prepare, set.prepared_bytes) {
                    prepared.resize(bytes(TOKENS, blocks), 0);
                    prepare(xq.as_ptr().cast(), TOKENS, blocks, prepared.as_mut_ptr().cast());
                    input = prepared.as_ptr().cast();
                }
                (set.matmul)(weights, rows, cols, input, TOKENS, out.as_mut_ptr(), rows);
            }
            reps += 1;
        }
        let gmacs = (rows * cols * TOKENS) as f64 * reps as f64 / seconds(start) / 1e9;
        let format_name = if format == WeightFormat::Q4_0x4 {
            "Q4_0x4"
        } else {
            "Q4_0"
        };
        println!(
            "{name:<8} {format_name:<7} single-row {single_gbps:6.2} GB/s   batched ({TOKENS} tokens) {gmacs:6.2} GMAC/s"
        );
    }
}
