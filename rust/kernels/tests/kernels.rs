//! Every kernel set against the generic one, and the repacked layouts against
//! their sources. (The C++ tests/kernels_test.cpp checks all of them against a
//! float reference through the C ABI; these run with `cargo test`, in debug,
//! with overflow checks on.)

use brisk_kernels::dispatch::{self, KernelSet};
use brisk_kernels::half::float_to_half;
use brisk_kernels::quant::*;
use brisk_kernels::*;

/// A small deterministic generator (no dependency for tests).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
    fn float(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

const COLS: usize = 1024;

fn group_rows(f: WeightFormat) -> usize {
    match f {
        WeightFormat::TQ2_0x16 => 16,
        WeightFormat::Q4_0x4
        | WeightFormat::Q5_0x4
        | WeightFormat::TQ2_0x4
        | WeightFormat::Q4_Kx4
        | WeightFormat::Q6_Kx4 => 4,
        _ => 1,
    }
}

/// Random weights with small sane scales: plain formats directly, grouped ones by repacking.
fn weights(f: WeightFormat, rows: usize, rng: &mut Rng) -> Vec<u8> {
    let source = match f {
        WeightFormat::Q4_0x4 => WeightFormat::Q4_0,
        WeightFormat::Q5_0x4 => WeightFormat::Q5_0,
        WeightFormat::TQ2_0x4 | WeightFormat::TQ2_0x16 => WeightFormat::TQ2_0,
        WeightFormat::Q4_Kx4 => WeightFormat::Q4_K,
        WeightFormat::Q6_Kx4 => WeightFormat::Q6_K,
        other => other,
    };
    let blocks = COLS / source.block_elements();
    let size = source.block_bytes();
    let mut w: Vec<u8> = (0..rows * blocks * size).map(|_| rng.byte()).collect();
    let halves: &[usize] = match source {
        WeightFormat::Q4_0 | WeightFormat::Q5_0 | WeightFormat::Q8_0 => &[0],
        WeightFormat::Q4_1 | WeightFormat::Q4_K | WeightFormat::Q5_K => &[0, 2],
        WeightFormat::Q6_K => &[208],
        WeightFormat::TQ2_0 => &[64],
        _ => unreachable!(),
    };
    for block in w.chunks_exact_mut(size) {
        if source == WeightFormat::TQ2_0 {
            for b in &mut block[..64] {
                let codes = [*b & 3, (*b >> 2) & 3, (*b >> 4) & 3, (*b >> 6) & 3].map(|c| c % 3);
                *b = codes[0] | codes[1] << 2 | codes[2] << 4 | codes[3] << 6;
            }
        }
        for &off in halves {
            let d = float_to_half(0.001 + 0.001 * rng.float().abs());
            block[off..off + 2].copy_from_slice(&d.to_ne_bytes());
        }
    }
    if source == f {
        return w;
    }
    let mut out = vec![0u8; rows * blocks * f.block_bytes()];
    unsafe {
        match f {
            WeightFormat::Q4_0x4 => repack_q4_0x4(w.as_ptr().cast(), rows, blocks, out.as_mut_ptr().cast()),
            WeightFormat::Q5_0x4 => repack_q5_0x4(w.as_ptr().cast(), rows, blocks, out.as_mut_ptr().cast()),
            WeightFormat::TQ2_0x4 => repack_tq2_0x4(w.as_ptr().cast(), rows, blocks, out.as_mut_ptr().cast()),
            WeightFormat::TQ2_0x16 => repack_tq2_0x16(w.as_ptr().cast(), rows, blocks, out.as_mut_ptr().cast()),
            WeightFormat::Q4_Kx4 => repack_q4_kx4(w.as_ptr().cast(), rows, blocks, out.as_mut_ptr().cast()),
            WeightFormat::Q6_Kx4 => repack_q6_kx4(w.as_ptr().cast(), rows, blocks, out.as_mut_ptr().cast()),
            _ => unreachable!(),
        }
    }
    out
}

/// Runs a set's matvec on every token and its matmul on all of them.
fn run(set: &KernelSet, f: WeightFormat, w: &[u8], rows: usize, x: &[u8], n: usize) -> (Vec<f32>, Vec<f32>) {
    let blocks = COLS / f.block_elements();
    let act = if f.takes_q8_k() {
        std::mem::size_of::<BlockQ8_K>()
    } else {
        std::mem::size_of::<BlockQ8_0>()
    };
    let mut single = vec![0.0f32; n * rows];
    let mut batched = vec![0.0f32; n * rows];
    unsafe {
        for t in 0..n {
            let xt = x[t * blocks * act..].as_ptr().cast();
            let out = single[t * rows..].as_mut_ptr();
            if set.prepared_matvec {
                let mut one = vec![0u8; (set.prepared_bytes.unwrap())(1, blocks)];
                (set.prepare.unwrap())(xt, 1, blocks, one.as_mut_ptr().cast());
                (set.matvec)(w.as_ptr().cast(), rows, COLS, one.as_ptr().cast(), out);
            } else {
                (set.matvec)(w.as_ptr().cast(), rows, COLS, xt, out);
            }
        }
        let prepared: Vec<u8>;
        let input = if let (Some(prepare), Some(bytes)) = (set.prepare, set.prepared_bytes) {
            let mut buffer = vec![0u8; bytes(n, blocks)];
            prepare(x.as_ptr().cast(), n, blocks, buffer.as_mut_ptr().cast());
            prepared = buffer;
            prepared.as_ptr().cast()
        } else {
            x.as_ptr().cast()
        };
        (set.matmul)(w.as_ptr().cast(), rows, COLS, input, n, batched.as_mut_ptr(), rows);
    }
    (single, batched)
}

#[test]
fn every_kernel_set_agrees_with_the_generic_one() {
    let mut rng = Rng(7);
    let n = 7;
    for &f in &WeightFormat::ALL[1..] {
        let rows = 3 * 16;
        let w = weights(f, rows, &mut rng);
        let blocks = COLS / f.block_elements();
        let xf: Vec<f32> = (0..n * COLS).map(|_| rng.float()).collect();
        let x: Vec<u8> = if f.takes_q8_k() {
            let mut q = vec![0u8; n * blocks * std::mem::size_of::<BlockQ8_K>()];
            for t in 0..n {
                let out = q.as_mut_ptr().cast::<BlockQ8_K>();
                unsafe { quantize_q8_k(xf[t * COLS..].as_ptr(), out.add(t * blocks), COLS, f.activation_bits()) };
            }
            q
        } else {
            let mut q = vec![0u8; n * blocks * std::mem::size_of::<BlockQ8_0>()];
            for t in 0..n {
                let out = q.as_mut_ptr().cast::<BlockQ8_0>();
                unsafe { quantize_q8_0(xf[t * COLS..].as_ptr(), out.add(t * blocks), COLS) };
            }
            q
        };
        let generic = dispatch::generic_kernels(f).unwrap();
        let (reference, batched) = run(&generic, f, &w, rows, &x, n);
        assert_eq!(reference, batched, "format {f:?}: generic matvec and matmul differ");
        let mut sets = dispatch::neon_kernels(f);
        sets.push(("best", dispatch::kernels_for(f).unwrap()));
        for (name, set) in sets {
            let (single, batched) = run(&set, f, &w, rows, &x, n);
            for (i, (&r, (&s, &b))) in reference.iter().zip(single.iter().zip(batched.iter())).enumerate() {
                let tolerance = 1e-4 * (1.0 + r.abs());
                assert!((s - r).abs() <= tolerance, "{f:?} {name} matvec {i}: {s} vs {r}");
                assert!((b - r).abs() <= tolerance, "{f:?} {name} matmul {i}: {b} vs {r}");
            }
        }
    }
}

#[test]
fn repacked_rows_dequantise_as_their_sources() {
    let mut rng = Rng(11);
    let rows = 32;
    let mut a = vec![0.0f32; COLS];
    let mut b = vec![0.0f32; COLS];
    for &(plain, grouped) in &[
        (WeightFormat::Q4_0, WeightFormat::Q4_0x4),
        (WeightFormat::Q5_0, WeightFormat::Q5_0x4),
        (WeightFormat::TQ2_0, WeightFormat::TQ2_0x4),
        (WeightFormat::TQ2_0, WeightFormat::TQ2_0x16),
        (WeightFormat::Q4_K, WeightFormat::Q4_Kx4),
        (WeightFormat::Q6_K, WeightFormat::Q6_Kx4),
    ] {
        let seed = rng.next();
        let w = weights(plain, rows, &mut Rng(seed));
        let packed = weights(grouped, rows, &mut Rng(seed));
        let g = group_rows(grouped);
        let blocks = COLS / plain.block_elements();
        let group_bytes = g * blocks * grouped.block_bytes();
        for r in 0..rows {
            let row = w[r * blocks * plain.block_bytes()..].as_ptr();
            let group = packed[(r / g) * group_bytes..].as_ptr();
            unsafe {
                match plain {
                    WeightFormat::Q4_0 => dequantize_q4_0(row.cast(), a.as_mut_ptr(), COLS),
                    WeightFormat::Q5_0 => dequantize_q5_0(row.cast(), a.as_mut_ptr(), COLS),
                    WeightFormat::TQ2_0 => dequantize_tq2_0(row.cast(), a.as_mut_ptr(), COLS),
                    WeightFormat::Q4_K => dequantize_q4_k(row.cast(), a.as_mut_ptr(), COLS),
                    WeightFormat::Q6_K => dequantize_q6_k(row.cast(), a.as_mut_ptr(), COLS),
                    _ => unreachable!(),
                }
                match grouped {
                    WeightFormat::Q4_0x4 => dequantize_q4_0x4_row(group.cast(), r % g, b.as_mut_ptr(), COLS),
                    WeightFormat::Q5_0x4 => dequantize_q5_0x4_row(group.cast(), r % g, b.as_mut_ptr(), COLS),
                    WeightFormat::TQ2_0x4 => dequantize_tq2_0x4_row(group.cast(), r % g, b.as_mut_ptr(), COLS),
                    WeightFormat::TQ2_0x16 => dequantize_tq2_0x16_row(group.cast(), r % g, b.as_mut_ptr(), COLS),
                    WeightFormat::Q4_Kx4 => dequantize_q4_kx4_row(group.cast(), r % g, b.as_mut_ptr(), COLS),
                    WeightFormat::Q6_Kx4 => dequantize_q6_kx4_row(group.cast(), r % g, b.as_mut_ptr(), COLS),
                    _ => unreachable!(),
                }
            }
            assert_eq!(a, b, "{grouped:?} row {r}");
        }
        if grouped == WeightFormat::TQ2_0x16 {
            let mut reference = vec![0u8; packed.len()];
            unsafe { repack_tq2_0x16_scalar(w.as_ptr().cast(), rows, blocks, reference.as_mut_ptr().cast()) };
            assert_eq!(
                reference, packed,
                "the vector TQ2_0x16 repack differs from the scalar one"
            );
        }
    }
}

#[test]
fn quantize_q8_0_rounds_as_llama_cpp() {
    let x: Vec<f32> = (0..32).map(|i| (i - 16) as f32 * 0.5).collect(); // amax 8 at i = 0
    let mut q = BlockQ8_0 { d: 0, qs: [0; 32] };
    unsafe { quantize_q8_0(x.as_ptr(), &mut q, 32) };
    assert_eq!(q.d, float_to_half(8.0 / 127.0));
    assert_eq!((q.qs[0], q.qs[16], q.qs[31]), (-127, 0, 119)); // 7.5 / (8/127) = 119.06
}

#[test]
fn iq4_nl_indexes_the_table() {
    let mut block = BlockQ4_0 { d: 0x4000, qs: [0; 16] }; // d = 2
    block.qs[0] = 0x0F; // weight 0: index 15 (113), weight 16: index 0 (-127)
    block.qs[1] = 0x78; // weight 1: index 8 (1), weight 17: index 7 (-10)
    let mut out = [0.0f32; 32];
    unsafe { dequantize_iq4_nl(&block, out.as_mut_ptr(), 32) };
    assert_eq!((out[0], out[16], out[1], out[17]), (226.0, -254.0, 2.0, -20.0));
}

#[test]
fn formats_round_trip_their_numbers() {
    for (i, &f) in WeightFormat::ALL.iter().enumerate() {
        assert_eq!(WeightFormat::from_u32(i as u32), Some(f));
        assert_eq!(f as u32, i as u32);
    }
    assert_eq!(WeightFormat::from_u32(15), None);
    assert!(dispatch::kernels_for(WeightFormat::F32).is_none());
}
