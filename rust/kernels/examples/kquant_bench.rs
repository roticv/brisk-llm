//! Batched (64-token) throughput of the K-quant CPU kernels against Q4_0's, one
//! thread, in multiply-adds per second: the prompt-processing rate per core.
//! Every NEON kernel set the CPU has (none off AArch64).
//!
//! Usage: cargo run --release -p brisk-kernels --example kquant_bench -- [rows] [cols]

mod common;

use std::time::Instant;

use brisk_kernels::dispatch;
use brisk_kernels::half::float_to_half;
use brisk_kernels::quant::{quantize_q8_0, quantize_q8_k};
use brisk_kernels::{BlockQ8_0, BlockQ8_K, WeightFormat};
use common::{Mt19937, Normal, arg_usize, seconds};

const TOKENS: usize = 64;

fn main() {
    let rows = arg_usize(1, 1024);
    let cols = arg_usize(2, 2048);
    let mut rng = Mt19937::new(1);
    let mut normal = Normal::default();
    let x: Vec<f32> = (0..TOKENS * cols).map(|_| normal.sample(&mut rng)).collect();

    for format in [
        WeightFormat::Q4_0,
        WeightFormat::Q5_0,
        WeightFormat::Q8_0,
        WeightFormat::Q4_K,
        WeightFormat::Q6_K,
    ] {
        let blocks = cols / format.block_elements();
        let size = format.block_bytes();
        let mut w: Vec<u8> = (0..rows * blocks * size).map(|_| rng.byte()).collect();
        let d = float_to_half(0.01).to_ne_bytes();
        for blk in w.chunks_exact_mut(size) {
            // sane scales
            if format == WeightFormat::Q6_K {
                blk[208..210].copy_from_slice(&d);
            } else {
                blk[..2].copy_from_slice(&d);
                if format == WeightFormat::Q4_K {
                    blk[2..4].copy_from_slice(&d);
                }
            }
        }
        let k = format.takes_q8_k();
        let act = if k {
            size_of::<BlockQ8_K>()
        } else {
            size_of::<BlockQ8_0>()
        };
        let mut xq = vec![0u8; TOKENS * blocks * act];
        for t in 0..TOKENS {
            // SAFETY: token t's `cols` floats and `blocks` blocks.
            unsafe {
                let xt = x[t * cols..].as_ptr();
                if k {
                    quantize_q8_k(xt, xq.as_mut_ptr().cast::<BlockQ8_K>().add(t * blocks), cols, 8);
                } else {
                    quantize_q8_0(xt, xq.as_mut_ptr().cast::<BlockQ8_0>().add(t * blocks), cols);
                }
            }
        }
        let mut out = vec![0.0f32; TOKENS * rows];
        for (name, set) in dispatch::neon_kernels(format) {
            // SAFETY: the matrix, activations and outputs have the shapes passed.
            unsafe {
                let mut prepared: Vec<u8> = Vec::new();
                let mut input = xq.as_ptr().cast();
                if let (Some(prepare), Some(bytes)) = (set.prepare, set.prepared_bytes) {
                    prepared.resize(bytes(TOKENS, blocks), 0);
                    prepare(xq.as_ptr().cast(), TOKENS, blocks, prepared.as_mut_ptr().cast());
                    input = prepared.as_ptr().cast();
                }
                let mut reps = 0;
                let start = Instant::now();
                while seconds(start) < 1.0 {
                    (set.matmul)(w.as_ptr().cast(), rows, cols, input, TOKENS, out.as_mut_ptr(), rows);
                    reps += 1;
                }
                let macs = rows as f64 * cols as f64 * TOKENS as f64 * reps as f64;
                let format_name = format!("{format:?}");
                println!(
                    "{format_name:<5} {name:<8} batched {:5.2} GMAC/s",
                    macs / seconds(start) / 1e9
                );
            }
        }
    }
}
