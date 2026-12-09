//! Prototype of a lookup-table kernel for ternary weights x int8 activations
//! (the T-MAC / bitnet.cpp idea) against brisk's current baseline-NEON ternary
//! kernel, one thread, batched over 64 tokens: multiply-adds per second and the
//! largest deviation of the result. AArch64 only.
//!
//! Layout for the lookup kernel: for every group of 16 rows and every pair of
//! columns, one byte per row holding the pair's index w0 * 3 + w1 (codes
//! 0..2); two indices per byte would halve the bytes but cost an unpack, so the
//! prototype keeps one per byte. Per token and column pair, a 16-entry table of
//! the 9 sums (-x0-x1 .. x0+x1) is built once and `tbl` reads 16 rows' partial
//! sums with one instruction; nothing goes through the multiplier.
//!
//! Usage: cargo run --release -p brisk-kernels --example ternary_lut_bench -- [rows] [cols]
#![allow(clippy::needless_range_loop)] // register arrays indexed in step, as the C++ did

mod common;

#[cfg(target_arch = "aarch64")]
mod lut {
    use std::arch::aarch64::*;
    use std::time::Instant;

    use brisk_kernels::dispatch::{self, KernelSet};
    use brisk_kernels::half::float_to_half;
    use brisk_kernels::quant::{quantize_q8_k, repack_tq2_0x16};
    use brisk_kernels::{BlockQ8_K, BlockTQ2_0, BlockTQ2_0x16, WeightFormat};

    use super::common::{Mt19937, Normal, arg_usize, seconds};

    const TOKENS: usize = 64;

    /// Tables for one token: per column pair, the 9 sums (-x0-x1 .. x0+x1) at index
    /// w0 * 3 + w1 (w = code - 1), as a 16-byte table of low bytes and one of high
    /// bytes. Built once per token and shared by every row group.
    unsafe fn build_tables_i16(x: *const i8, pairs: usize, tables: *mut u8 /* [pairs][32] */) {
        // SAFETY: `2 * pairs` activations and `32 * pairs` table bytes.
        unsafe {
            for p in 0..pairs {
                let (x0, x1) = (*x.add(2 * p) as i32, *x.add(2 * p + 1) as i32);
                let mut table = [0i16; 16];
                for a in 0..3 {
                    for b in 0..3 {
                        table[(a * 3 + b) as usize] = ((a - 1) * x0 + (b - 1) * x1) as i16;
                    }
                }
                let t0 = vld1q_s16(table.as_ptr());
                let t1 = vld1q_s16(table.as_ptr().add(8));
                vst1q_s8(
                    tables.add(32 * p).cast(),
                    vuzp1q_s8(vreinterpretq_s8_s16(t0), vreinterpretq_s8_s16(t1)),
                );
                vst1q_s8(
                    tables.add(32 * p + 16).cast(),
                    vuzp2q_s8(vreinterpretq_s8_s16(t0), vreinterpretq_s8_s16(t1)),
                );
            }
        }
    }

    unsafe fn build_tables_i8(x: *const i8, pairs: usize, tables: *mut u8 /* [pairs][16] */) {
        // SAFETY: `2 * pairs` activations and `16 * pairs` table bytes.
        unsafe {
            for p in 0..pairs {
                let (x0, x1) = ((*x.add(2 * p) >> 1) as i32, (*x.add(2 * p + 1) >> 1) as i32);
                let mut table = [0i8; 16];
                for a in 0..3 {
                    for b in 0..3 {
                        table[(a * 3 + b) as usize] = ((a - 1) * x0 + (b - 1) * x1) as i8;
                    }
                }
                std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), tables.add(16 * p), 16);
            }
        }
    }

    /// Exact: int16 tables as two byte tables (low and high bytes), accumulated in int16 lanes.
    #[inline(always)]
    unsafe fn lut_rows16_i16(
        idx: *const u8, /* [pairs][16] */
        pairs: usize,
        tables: *const u8,
        out: &mut [i32; 16],
    ) {
        // SAFETY: `16 * pairs` indices and `32 * pairs` table bytes.
        unsafe {
            let mut acc = [vdupq_n_s32(0); 4];
            let mut lo = vdupq_n_s16(0);
            let mut hi = vdupq_n_s16(0);
            for p in 0..pairs {
                let tlo = vld1q_s8(tables.add(32 * p).cast());
                let thi = vld1q_s8(tables.add(32 * p + 16).cast());
                let i = vld1q_u8(idx.add(16 * p));
                let vlo = vqtbl1q_s8(tlo, i);
                let vhi = vqtbl1q_s8(thi, i);
                // Interleave low/high bytes back into int16 for rows 0..7 and 8..15.
                lo = vaddq_s16(lo, vreinterpretq_s16_s8(vzip1q_s8(vlo, vhi)));
                hi = vaddq_s16(hi, vreinterpretq_s16_s8(vzip2q_s8(vlo, vhi)));
                if p & 63 == 63 {
                    // widen before an int16 lane could overflow (64 pairs x 254)
                    acc[0] = vaddw_s16(acc[0], vget_low_s16(lo));
                    acc[1] = vaddw_s16(acc[1], vget_high_s16(lo));
                    acc[2] = vaddw_s16(acc[2], vget_low_s16(hi));
                    acc[3] = vaddw_s16(acc[3], vget_high_s16(hi));
                    lo = vdupq_n_s16(0);
                    hi = vdupq_n_s16(0);
                }
            }
            acc[0] = vaddw_s16(acc[0], vget_low_s16(lo));
            acc[1] = vaddw_s16(acc[1], vget_high_s16(lo));
            acc[2] = vaddw_s16(acc[2], vget_low_s16(hi));
            acc[3] = vaddw_s16(acc[3], vget_high_s16(hi));
            for k in 0..4 {
                vst1q_s32(out.as_mut_ptr().add(4 * k), acc[k]);
            }
        }
    }

    /// Approximate: activations halved to 7 bits so a pair's sum fits int8; one table, widening adds.
    #[inline(always)]
    unsafe fn lut_rows16_i8(idx: *const u8, pairs: usize, tables: *const u8, out: &mut [i32; 16]) {
        // SAFETY: `16 * pairs` indices and table bytes.
        unsafe {
            let mut acc = [vdupq_n_s32(0); 4];
            let mut lo = vdupq_n_s16(0);
            let mut hi = vdupq_n_s16(0);
            for p in 0..pairs {
                let t = vld1q_s8(tables.add(16 * p).cast());
                let v = vqtbl1q_s8(t, vld1q_u8(idx.add(16 * p)));
                lo = vaddw_s8(lo, vget_low_s8(v));
                hi = vaddw_s8(hi, vget_high_s8(v));
                if p & 127 == 127 {
                    acc[0] = vaddw_s16(acc[0], vget_low_s16(lo));
                    acc[1] = vaddw_s16(acc[1], vget_high_s16(lo));
                    acc[2] = vaddw_s16(acc[2], vget_low_s16(hi));
                    acc[3] = vaddw_s16(acc[3], vget_high_s16(hi));
                    lo = vdupq_n_s16(0);
                    hi = vdupq_n_s16(0);
                }
            }
            acc[0] = vaddw_s16(acc[0], vget_low_s16(lo));
            acc[1] = vaddw_s16(acc[1], vget_high_s16(lo));
            acc[2] = vaddw_s16(acc[2], vget_low_s16(hi));
            acc[3] = vaddw_s16(acc[3], vget_high_s16(hi));
            for k in 0..4 {
                vst1q_s32(out.as_mut_ptr().add(4 * k), vshlq_n_s32::<1>(acc[k])); // the halving undone
            }
        }
    }

    /// `std::max` as C++ defines it.
    fn cxx_max(a: f64, b: f64) -> f64 {
        if a < b { b } else { a }
    }

    /// What the lookup variants read.
    struct Lut<'a> {
        x8: &'a [i8],
        idx: &'a [u8],
        xq: &'a [BlockQ8_K],
        reference: &'a [f32],
        rows: usize,
        cols: usize,
        blocks: usize,
        pairs: usize,
        macs: f64,
    }

    impl Lut<'_> {
        /// Integer results per (token, row group) are scaled per 256-block... the prototype
        /// uses one weight scale per row (all blocks share d here) and the token's per-block activation
        /// scales are folded by scoring per block: to keep the prototype simple the activation scale is
        /// applied per 256-column block by running the kernel per block.
        fn run(
            &self,
            name: &str,
            build: unsafe fn(*const i8, usize, *mut u8),
            table_bytes: usize,
            kernel: unsafe fn(*const u8, usize, *const u8, &mut [i32; 16]),
            out: &mut [f32],
        ) {
            let (rows, cols, blocks, pairs) = (self.rows, self.cols, self.blocks, self.pairs);
            let mut tables = vec![0u8; pairs * table_bytes];
            let mut reps = 0;
            let start = Instant::now();
            while seconds(start) < 1.0 {
                for t in 0..TOKENS {
                    // SAFETY: token t's `cols` activations, `pairs` tables, and per row group
                    // and block, 128 pairs of 16 indices; `out` holds TOKENS * rows floats.
                    unsafe {
                        build(self.x8.as_ptr().add(t * cols), pairs, tables.as_mut_ptr());
                        for g in 0..rows / 16 {
                            let mut sums = [0.0f32; 16];
                            for b in 0..blocks {
                                let mut part = [0i32; 16];
                                kernel(
                                    self.idx.as_ptr().add((g * pairs + b * 128) * 16),
                                    128,
                                    tables.as_ptr().add(b * 128 * table_bytes),
                                    &mut part,
                                );
                                let scale = self.xq.get_unchecked(t * blocks + b).d;
                                for l in 0..16 {
                                    sums[l] = scale.mul_add(part[l] as f32, sums[l]); // contracted, as the C++ compilers do
                                }
                            }
                            for l in 0..16 {
                                *out.get_unchecked_mut(t * rows + g * 16 + l) = sums[l] * 0.05;
                            }
                        }
                    }
                }
                reps += 1;
            }
            let (mut worst, mut scale) = (0.0f64, 0.0f64);
            for i in 0..out.len() {
                worst = cxx_max(worst, (out[i] as f64 - self.reference[i] as f64).abs());
                scale = cxx_max(scale, (self.reference[i] as f64).abs());
            }
            println!(
                "{name:<26} {:6.2} GMAC/s   max |diff| {worst:.4} of {scale:.2}",
                self.macs * reps as f64 / seconds(start) / 1e9
            );
        }
    }

    pub fn main() {
        let rows = arg_usize(1, 2048);
        let cols = arg_usize(2, 2048);
        let blocks = cols / 256;
        let pairs = cols / 2;
        let mut rng = Mt19937::new(1);

        // Random ternary weights as codes 0..2, in TQ2_0 blocks for brisk's kernel and as row-group indices for the lookup.
        let codes: Vec<u8> = (0..rows * cols).map(|_| (rng.next_u32() % 3) as u8).collect();
        let mut w = vec![BlockTQ2_0 { qs: [0; 64], d: 0 }; rows * blocks];
        for r in 0..rows {
            for b in 0..blocks {
                let blk = &mut w[r * blocks + b];
                blk.d = float_to_half(0.05);
                // TQ2_0: byte j + m (j in {0, 32}, m < 32) holds at bits 2l element j * 4 + 32 * l + m.
                for e in 0..256 {
                    let (j, within) = ((e / 128) * 32, e % 128);
                    let (l, m) = (within / 32, within % 32);
                    blk.qs[j + m] |= codes[r * cols + b * 256 + e] << (2 * l);
                }
            }
        }
        let mut idx = vec![0u8; rows / 16 * pairs * 16]; // [group][pair][16 rows]
        for g in 0..rows / 16 {
            for p in 0..pairs {
                for l in 0..16 {
                    let r = g * 16 + l;
                    idx[(g * pairs + p) * 16 + l] = codes[r * cols + 2 * p] * 3 + codes[r * cols + 2 * p + 1];
                }
            }
        }

        let mut normal = Normal::default();
        let x: Vec<f32> = (0..TOKENS * cols).map(|_| normal.sample(&mut rng)).collect();
        let mut xq = vec![
            BlockQ8_K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16]
            };
            TOKENS * blocks
        ];
        for t in 0..TOKENS {
            // SAFETY: token t's `cols` floats and `blocks` blocks.
            unsafe { quantize_q8_k(x[t * cols..].as_ptr(), xq[t * blocks..].as_mut_ptr(), cols, 8) };
        }
        // The lookup kernel takes each token's int8 row contiguous (and the per-block scales separately).
        let mut x8 = vec![0i8; TOKENS * cols];
        for t in 0..TOKENS {
            for b in 0..blocks {
                x8[t * cols + b * 256..][..256].copy_from_slice(&xq[t * blocks + b].qs);
            }
        }

        let macs = rows as f64 * cols as f64 * TOKENS as f64;
        println!("{rows} x {cols} ternary, {TOKENS} tokens, one thread");

        // Reference: brisk's kernel (the "neon" set).
        let mut reference = vec![0.0f32; TOKENS * rows];
        let mut out = vec![0.0f32; TOKENS * rows];
        let ks: KernelSet = dispatch::neon_kernels(WeightFormat::TQ2_0)
            .into_iter()
            .find(|&(name, _)| name == "neon")
            .unwrap()
            .1;
        // SAFETY (every kernel call below): the matrices, activations and outputs have the shapes passed.
        {
            let mut reps = 0;
            let start = Instant::now();
            while seconds(start) < 1.0 {
                unsafe {
                    (ks.matmul)(
                        w.as_ptr().cast(),
                        rows,
                        cols,
                        xq.as_ptr().cast(),
                        TOKENS,
                        reference.as_mut_ptr(),
                        rows,
                    )
                };
                reps += 1;
            }
            println!(
                "{:<26} {:6.2} GMAC/s",
                "brisk neon (vmull chain)",
                macs * reps as f64 / seconds(start) / 1e9
            );
        }

        // Lookup variants (`Lut::run`).
        let lut = Lut {
            x8: &x8,
            idx: &idx,
            xq: &xq,
            reference: &reference,
            rows,
            cols,
            blocks,
            pairs,
            macs,
        };
        lut.run("lookup, int16 tables", build_tables_i16, 32, lut_rows16_i16, &mut out);
        lut.run(
            "lookup, int8 tables (7-bit x)",
            build_tables_i8,
            16,
            lut_rows16_i8,
            &mut out,
        );

        let lookup_kernels = || -> KernelSet { dispatch::neon_kernels(WeightFormat::TQ2_0x16).last().unwrap().1 };
        let repack = || {
            let mut packed = vec![
                BlockTQ2_0x16 {
                    qs: [0; 1024],
                    d: [0; 16]
                };
                rows / 16 * blocks
            ];
            unsafe { repack_tq2_0x16(w.as_ptr(), rows, blocks, packed.as_mut_ptr()) };
            packed
        };
        // The engine's kernel on the same weights: the TQ2_0x16 layout with its prepare step (7-bit activations).
        {
            let packed = repack();
            let mut xq7 = vec![
                BlockQ8_K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16]
                };
                TOKENS * blocks
            ];
            for t in 0..TOKENS {
                unsafe { quantize_q8_k(x[t * cols..].as_ptr(), xq7[t * blocks..].as_mut_ptr(), cols, 7) };
            }
            let lk = lookup_kernels();
            let (prepare, bytes) = (lk.prepare.unwrap(), lk.prepared_bytes.unwrap());
            let mut prepared = vec![0u8; unsafe { bytes(TOKENS, blocks) }];
            let mut reps = 0;
            let start = Instant::now();
            while seconds(start) < 1.0 {
                unsafe {
                    prepare(xq7.as_ptr().cast(), TOKENS, blocks, prepared.as_mut_ptr().cast());
                    (lk.matmul)(
                        packed.as_ptr().cast(),
                        rows,
                        cols,
                        prepared.as_ptr().cast(),
                        TOKENS,
                        out.as_mut_ptr(),
                        rows,
                    );
                }
                reps += 1;
            }
            let mut worst = 0.0f64;
            for i in 0..out.len() {
                worst = cxx_max(worst, (out[i] as f64 - reference[i] as f64).abs());
            }
            println!(
                "{:<26} {:6.2} GMAC/s   max |diff| {worst:.4}",
                "engine TQ2_0x16 + prepare",
                macs * reps as f64 / seconds(start) / 1e9
            );
        }

        // One token (generation): weight bytes streamed per second by each matvec.
        {
            let bytes = rows as f64 * cols as f64 / 4.0;
            let mut reps = 0;
            let mut start = Instant::now();
            while seconds(start) < 1.0 {
                unsafe { (ks.matvec)(w.as_ptr().cast(), rows, cols, xq.as_ptr().cast(), out.as_mut_ptr()) };
                reps += 1;
            }
            println!(
                "{:<26} {:6.2} GB/s (matvec)",
                "brisk neon (vmull chain)",
                bytes * reps as f64 / seconds(start) / 1e9
            );
            let packed = repack();
            let mut xq7 = vec![
                BlockQ8_K {
                    d: 0.0,
                    qs: [0; 256],
                    bsums: [0; 16]
                };
                blocks
            ];
            unsafe { quantize_q8_k(x.as_ptr(), xq7.as_mut_ptr(), cols, 7) };
            let lk = lookup_kernels();
            let (prepare, prepared_bytes) = (lk.prepare.unwrap(), lk.prepared_bytes.unwrap());
            let mut prepared = vec![0u8; unsafe { prepared_bytes(1, blocks) }];
            reps = 0;
            start = Instant::now();
            while seconds(start) < 1.0 {
                unsafe {
                    prepare(xq7.as_ptr().cast(), 1, blocks, prepared.as_mut_ptr().cast());
                    (lk.matvec)(
                        packed.as_ptr().cast(),
                        rows,
                        cols,
                        prepared.as_ptr().cast(),
                        out.as_mut_ptr(),
                    );
                }
                reps += 1;
            }
            println!(
                "{:<26} {:6.2} GB/s (matvec)",
                "engine TQ2_0x16 + prepare",
                bytes * reps as f64 / seconds(start) / 1e9
            );
        }
    }
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    lut::main();
    #[cfg(not(target_arch = "aarch64"))]
    eprintln!("ternary_lut_bench: AArch64 only (the prototype is NEON)");
}
