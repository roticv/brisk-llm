//! Every kernel set (generic, each NEON set the CPU has, and the one selected)
//! against a float reference from the dequantised weights and against the
//! generic set, the repacked layouts against their sources, and the activation
//! quantisers and formats. These run with `cargo test`, in debug, with
//! overflow checks on.

#![allow(clippy::needless_range_loop)] // rows and tokens index several arrays in step

#[path = "../examples/common/mod.rs"]
mod common;

use brisk_kernels::dispatch::{self, KernelSet};
use brisk_kernels::half::float_to_half;
use brisk_kernels::quant::*;
use brisk_kernels::*;
use common::{Mt19937, Normal};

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
        WeightFormat::NVFP4 => &[],
        _ => unreachable!(),
    };
    for block in w.chunks_exact_mut(size) {
        if source == WeightFormat::NVFP4 {
            nvfp4_scales(block, || rng.byte());
        }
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

/// Sane NVFP4 sub-block scales (UE4M3 exponents 4-11: 2^-4 .. 2^3 after
/// halving), with the special bytes now and then: 0 and 0x7F decode as zero,
/// and 0xFF (the sign bit set on 0x7F) as 240, as ggml decodes them.
fn nvfp4_scales(block: &mut [u8], mut byte: impl FnMut() -> u8) {
    for d in &mut block[..4] {
        let r = byte();
        *d = match r % 64 {
            0 => 0,
            1 => 0x7F,
            2 => 0x80 | (0x20 + byte() % 0x40), // the sign bit is ignored
            _ => 0x20 + byte() % 0x40,
        };
    }
}

/// `n` rows of `COLS` floats quantised as `f`'s kernels take them.
fn quantize_activations(f: WeightFormat, xf: &[f32], n: usize) -> Vec<u8> {
    let blocks = f.activation_blocks(COLS);
    if f.takes_q8_k() {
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
    }
}

/// Runs a set's matvec on every token and its matmul on all of them.
fn run(set: &KernelSet, f: WeightFormat, w: &[u8], rows: usize, x: &[u8], n: usize) -> (Vec<f32>, Vec<f32>) {
    let blocks = f.activation_blocks(COLS);
    let act = if f.takes_q8_k() {
        std::mem::size_of::<BlockQ8_K>()
    } else {
        std::mem::size_of::<BlockQ8_0>()
    };
    // Outputs a kernel fails to write stay far off any reference.
    let mut single = vec![12345.0f32; n * rows];
    let mut batched = vec![12345.0f32; n * rows];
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
        let xf: Vec<f32> = (0..n * COLS).map(|_| rng.float()).collect();
        let x = quantize_activations(f, &xf, n);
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

/// ggml's `ggml_ue4m3_to_fp32` (ldexpf of the mantissa, then halved) against
/// the table, for every byte; and a block's layout: sub-block s's low nibbles
/// are its elements 0-7, the high ones 8-15.
#[test]
fn nvfp4_decodes_as_ggml() {
    for x in 0..=255u8 {
        let expected = if x == 0 || x == 0x7F {
            0.0f32
        } else {
            let exp = ((x >> 3) & 0xF) as i32;
            let man = (x & 7) as f32;
            let raw = if exp == 0 {
                man * 2f32.powi(-9)
            } else {
                (1.0 + man / 8.0) * 2f32.powi(exp - 7)
            };
            raw * 0.5
        };
        assert_eq!(ue4m3_half(x).to_bits(), expected.to_bits(), "byte {x:#x}");
    }
    assert_eq!(ue4m3_half(0x38), 0.5); // 1.0, halved
    assert_eq!(ue4m3_half(0xFF), 240.0); // 0x7F with the sign bit: 480, halved

    let mut block = BlockNVFP4 {
        d: [0x38, 0x40, 0x30, 0x7F],
        qs: [0; 32],
    };
    for (i, q) in block.qs.iter_mut().enumerate() {
        *q = (i % 16) as u8 | (((i + 3) % 16) as u8) << 4;
    }
    let mut out = [0.0f32; 64];
    unsafe { dequantize_nvfp4(&block, out.as_mut_ptr(), 64) };
    for s in 0..4 {
        let d = ue4m3_half(block.d[s]);
        for j in 0..8 {
            let q = block.qs[8 * s + j];
            assert_eq!(out[16 * s + j], E2M1_DOUBLED[(q & 15) as usize] as f32 * d);
            assert_eq!(out[16 * s + 8 + j], E2M1_DOUBLED[(q >> 4) as usize] as f32 * d);
        }
    }
    assert_eq!(out[1], 0.5); // code 1: E2M1 0.5 (doubled 1) times scale 1.0 (halved 0.5)
    assert!(out[48..].iter().all(|&v| v == 0.0)); // the NaN scale decodes as zero
}

#[test]
fn iq4_nl_indexes_the_table() {
    let mut block = BlockQ4_0 { d: 0x4000, qs: [0; 16] }; // d = 2
    block.qs[0] = 0x0F; // weight 0: index 15 (113), weight 16: index 0 (-127)
    block.qs[1] = 0x78; // weight 1: index 8 (1), weight 17: index 7 (-10)
    let mut out = [0.0f32; 32];
    unsafe { dequantize_iq4_nl(&block, out.as_mut_ptr(), 32) };
    assert_eq!((out[0], out[16], out[1], out[17]), (226.0, -254.0, 2.0, -20.0));
    assert_eq!((out[2], out[18]), (-254.0, -254.0)); // zero bytes: index 0 twice
}

#[test]
fn formats_round_trip_their_numbers() {
    for (i, &f) in WeightFormat::ALL.iter().enumerate() {
        assert_eq!(f as u32, i as u32);
    }
    assert!(dispatch::kernels_for(WeightFormat::F32).is_none());
}

/// Row `r` of `rows` in format `f`, dequantised.
fn dequantize_row(f: WeightFormat, w: &[u8], r: usize, out: &mut [f32]) {
    let blocks = COLS / f.block_elements();
    let g = group_rows(f);
    // A plain row, or the group holding row r (`block_bytes` is per row for the grouped layouts).
    let p = w[(r / g) * g * blocks * f.block_bytes()..].as_ptr();
    let (o, i) = (out.as_mut_ptr(), r % g);
    unsafe {
        match f {
            WeightFormat::Q4_0 => dequantize_q4_0(p.cast(), o, COLS),
            WeightFormat::Q4_1 => dequantize_q4_1(p.cast(), o, COLS),
            WeightFormat::Q5_0 => dequantize_q5_0(p.cast(), o, COLS),
            WeightFormat::Q8_0 => dequantize_q8_0(p.cast(), o, COLS),
            WeightFormat::Q4_K => dequantize_q4_k(p.cast(), o, COLS),
            WeightFormat::Q5_K => dequantize_q5_k(p.cast(), o, COLS),
            WeightFormat::Q6_K => dequantize_q6_k(p.cast(), o, COLS),
            WeightFormat::TQ2_0 => dequantize_tq2_0(p.cast(), o, COLS),
            WeightFormat::TQ2_0x16 => dequantize_tq2_0x16_row(p.cast(), i, o, COLS),
            WeightFormat::TQ2_0x4 => dequantize_tq2_0x4_row(p.cast(), i, o, COLS),
            WeightFormat::Q4_Kx4 => dequantize_q4_kx4_row(p.cast(), i, o, COLS),
            WeightFormat::Q6_Kx4 => dequantize_q6_kx4_row(p.cast(), i, o, COLS),
            WeightFormat::Q4_0x4 => dequantize_q4_0x4_row(p.cast(), i, o, COLS),
            WeightFormat::Q5_0x4 => dequantize_q5_0x4_row(p.cast(), i, o, COLS),
            WeightFormat::NVFP4 => dequantize_nvfp4(p.cast(), o, COLS),
            WeightFormat::F32 => unreachable!(),
        }
    }
}

/// Activation rows of the float-reference test.
const TOKENS: usize = 7;

/// Every kernel for `f` (generic, each NEON set, the selected one; single-row
/// and batched) must land within 8-bit activation rounding of a float
/// reference computed from the dequantised weights, and batched must agree
/// with single-row.
fn check_format(f: WeightFormat, rows: usize, w: &[u8], x: &[f32]) {
    let mut dequant = vec![0.0f32; COLS];
    let mut reference = vec![0.0f32; TOKENS * rows];
    let mut row_norm = vec![0.0f32; rows];
    for r in 0..rows {
        dequantize_row(f, w, r, &mut dequant);
        row_norm[r] = dequant.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt() as f32;
        for t in 0..TOKENS {
            let xt = &x[t * COLS..][..COLS];
            reference[t * rows + r] = dequant.iter().zip(xt).map(|(&d, &v)| d as f64 * v as f64).sum::<f64>() as f32;
        }
    }
    let x_max: Vec<f32> = (0..TOKENS)
        .map(|t| x[t * COLS..][..COLS].iter().fold(0.0f32, |m, v| m.max(v.abs())))
        .collect();
    let activations = quantize_activations(f, x, TOKENS);

    let mut sets = vec![("generic", dispatch::generic_kernels(f).unwrap())];
    sets.extend(dispatch::neon_kernels(f));
    sets.push(("selected", dispatch::kernels_for(f).unwrap()));
    for (name, set) in sets {
        let (single, batched) = run(&set, f, w, rows, &activations, TOKENS);
        for t in 0..TOKENS {
            for r in 0..rows {
                let i = t * rows + r;
                let reference = reference[i];
                // Each 8-bit activation is off by up to half a step (max|x| / 254); over a
                // row the errors add like a random walk, so the bound is the row's 2-norm
                // times that step, with a 4x margin.
                let step = if f.activation_bits() == 7 { 126.0 } else { 254.0 };
                let tolerance = 0.02 + 4.0 * row_norm[r] * x_max[t] / step;
                assert!(
                    (single[i] - reference).abs() <= tolerance
                        && (batched[i] - single[i]).abs() <= 1e-4 * (1.0 + reference.abs()),
                    "format {f:?} {name} token {t} row {r}: single {} batched {} reference {reference}",
                    single[i],
                    batched[i]
                );
            }
        }
    }
}

fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// The checks and data of the C++ kernels_test this replaces: normally
/// distributed activations, random weights with small scales.
#[test]
fn every_kernel_set_matches_a_float_reference() {
    let mut rng = Mt19937::new(7);
    let mut normal = Normal::default();
    let x: Vec<f32> = (0..TOKENS * COLS).map(|_| normal.sample(&mut rng)).collect();
    let mut scale = |rng: &mut Mt19937| float_to_half(0.001 + 0.001 * normal.sample(rng).abs());

    for f in [
        WeightFormat::Q4_0,
        WeightFormat::Q4_1,
        WeightFormat::Q5_0,
        WeightFormat::Q8_0,
        WeightFormat::Q4_K,
        WeightFormat::Q5_K,
        WeightFormat::Q6_K,
        WeightFormat::TQ2_0,
        WeightFormat::NVFP4,
    ] {
        let rows = 37;
        let size = f.block_bytes();
        let mut w: Vec<u8> = (0..rows * (COLS / f.block_elements()) * size)
            .map(|_| rng.byte())
            .collect();
        if f == WeightFormat::NVFP4 {
            let mut bytes = Rng(11);
            for block in w.chunks_exact_mut(size) {
                nvfp4_scales(block, || bytes.byte());
            }
            check_format(f, rows, &w, &x);
            continue;
        }
        // Keep the scales small and sane: overwrite each block's half-precision fields.
        let halves: &[usize] = match f {
            WeightFormat::Q4_0 | WeightFormat::Q5_0 | WeightFormat::Q8_0 => &[0],
            WeightFormat::Q4_1 | WeightFormat::Q4_K | WeightFormat::Q5_K => &[0, 2],
            WeightFormat::Q6_K => &[208],
            WeightFormat::TQ2_0 => &[64],
            _ => unreachable!(),
        };
        for block in w.chunks_exact_mut(size) {
            let d = scale(&mut rng).to_ne_bytes();
            for &off in halves {
                block[off..off + 2].copy_from_slice(&d);
            }
        }
        check_format(f, rows, &w, &x);
    }

    let (mut a, mut b) = (vec![0.0f32; COLS], vec![0.0f32; COLS]);
    let blocks_k = COLS / SUPER_BLOCK_SIZE;

    // Q4_Kx4 and Q6_Kx4 from repacked random rows; the repacked rows must dequantise identically.
    {
        let rows = 36;
        let q4: Vec<BlockQ4_K> = (0..rows * blocks_k)
            .map(|_| {
                let d = scale(&mut rng);
                BlockQ4_K {
                    d,
                    dmin: d,
                    scales: std::array::from_fn(|_| rng.byte()),
                    qs: std::array::from_fn(|_| rng.byte()),
                }
            })
            .collect();
        let mut packed4 = vec![0u8; rows / 4 * blocks_k * std::mem::size_of::<BlockQ4_Kx4>()];
        unsafe { repack_q4_kx4(q4.as_ptr(), rows, blocks_k, packed4.as_mut_ptr().cast()) };
        let q6: Vec<BlockQ6_K> = (0..rows * blocks_k)
            .map(|_| {
                let d = scale(&mut rng);
                let scales = std::array::from_fn(|_| rng.byte() as i8);
                let ql = std::array::from_fn(|_| rng.byte());
                let qh = std::array::from_fn(|_| rng.byte());
                BlockQ6_K { ql, qh, scales, d }
            })
            .collect();
        let mut packed6 = vec![0u8; rows / 4 * blocks_k * std::mem::size_of::<BlockQ6_Kx4>()];
        unsafe { repack_q6_kx4(q6.as_ptr(), rows, blocks_k, packed6.as_mut_ptr().cast()) };
        for r in 0..rows {
            dequantize_row(WeightFormat::Q4_K, bytes_of(&q4), r, &mut a);
            dequantize_row(WeightFormat::Q4_Kx4, &packed4, r, &mut b);
            assert_eq!(a, b, "Q4_Kx4 row {r}");
            dequantize_row(WeightFormat::Q6_K, bytes_of(&q6), r, &mut a);
            dequantize_row(WeightFormat::Q6_Kx4, &packed6, r, &mut b);
            assert_eq!(a, b, "Q6_Kx4 row {r}");
        }
        check_format(WeightFormat::Q4_Kx4, rows, &packed4, &x);
        check_format(WeightFormat::Q6_Kx4, rows, &packed6, &x);
    }

    // TQ2_0x4 from repacked random ternary rows (values 0..2 only, as the format defines).
    {
        let rows = 36;
        let plain: Vec<BlockTQ2_0> = (0..rows * blocks_k)
            .map(|_| {
                let d = scale(&mut rng);
                let qs = std::array::from_fn(|_| (0..4).fold(0u8, |v, l| v | ((rng.next_u32() % 3) as u8) << (2 * l)));
                BlockTQ2_0 { qs, d }
            })
            .collect();
        let mut packed = vec![0u8; rows / 4 * blocks_k * std::mem::size_of::<BlockTQ2_0x4>()];
        unsafe { repack_tq2_0x4(plain.as_ptr(), rows, blocks_k, packed.as_mut_ptr().cast()) };
        for r in 0..rows {
            dequantize_row(WeightFormat::TQ2_0, bytes_of(&plain), r, &mut a);
            dequantize_row(WeightFormat::TQ2_0x4, &packed, r, &mut b);
            assert_eq!(a, b, "TQ2_0x4 row {r}");
        }
        check_format(WeightFormat::TQ2_0x4, rows, &packed, &x);

        // ... and the 16-row lookup layout (48 rows: three groups).
        let rows = 48;
        let plain16: Vec<BlockTQ2_0> = (0..rows * blocks_k).map(|i| plain[i % plain.len()]).collect();
        let mut packed16 = vec![0u8; rows / 16 * blocks_k * std::mem::size_of::<BlockTQ2_0x16>()];
        let mut scalar = packed16.clone();
        unsafe {
            repack_tq2_0x16(plain16.as_ptr(), rows, blocks_k, packed16.as_mut_ptr().cast());
            repack_tq2_0x16_scalar(plain16.as_ptr(), rows, blocks_k, scalar.as_mut_ptr().cast());
        }
        assert!(packed16 == scalar, "repack_tq2_0x16 differs from the scalar reference");
        for r in 0..rows {
            dequantize_row(WeightFormat::TQ2_0, bytes_of(&plain16), r, &mut a);
            dequantize_row(WeightFormat::TQ2_0x16, &packed16, r, &mut b);
            assert_eq!(a, b, "TQ2_0x16 row {r}");
        }
        check_format(WeightFormat::TQ2_0x16, rows, &packed16, &x);
    }

    // Q4_0x4 and Q5_0x4 are built by repacking random Q4_0 and Q5_0 rows (a
    // multiple of 4 of them); the repacked rows must dequantise identically to
    // the originals.
    let rows = 36;
    let blocks = COLS / BLOCK_SIZE;
    let plain: Vec<BlockQ4_0> = (0..rows * blocks)
        .map(|_| {
            let d = scale(&mut rng);
            BlockQ4_0 {
                d,
                qs: std::array::from_fn(|_| rng.byte()),
            }
        })
        .collect();
    let mut packed = vec![0u8; rows / 4 * blocks * std::mem::size_of::<BlockQ4_0x4>()];
    unsafe { repack_q4_0x4(plain.as_ptr(), rows, blocks, packed.as_mut_ptr().cast()) };
    for r in 0..rows {
        dequantize_row(WeightFormat::Q4_0, bytes_of(&plain), r, &mut a);
        dequantize_row(WeightFormat::Q4_0x4, &packed, r, &mut b);
        assert_eq!(a, b, "Q4_0x4 row {r}");
    }
    check_format(WeightFormat::Q4_0x4, rows, &packed, &x);

    let plain5: Vec<BlockQ5_0> = (0..rows * blocks)
        .map(|_| {
            let d = scale(&mut rng);
            let qh = std::array::from_fn(|_| rng.byte());
            BlockQ5_0 {
                d,
                qh,
                qs: std::array::from_fn(|_| rng.byte()),
            }
        })
        .collect();
    let mut packed5 = vec![0u8; rows / 4 * blocks * std::mem::size_of::<BlockQ5_0x4>()];
    unsafe { repack_q5_0x4(plain5.as_ptr(), rows, blocks, packed5.as_mut_ptr().cast()) };
    for r in 0..rows {
        dequantize_row(WeightFormat::Q5_0, bytes_of(&plain5), r, &mut a);
        dequantize_row(WeightFormat::Q5_0x4, &packed5, r, &mut b);
        assert_eq!(a, b, "Q5_0x4 row {r}");
    }
    check_format(WeightFormat::Q5_0x4, rows, &packed5, &x);
}

/// The i8mm Q4_K kernel on rows in place computes the dot-product kernel's
/// float expression per block from exact integer sums: bit-identical, for
/// every token count (the 8-, 4- and 2-token tiles and a token left over) and
/// rows left over from the 4-row tiles.
#[test]
fn q4_k_in_place_i8mm_is_bit_identical_to_dotprod() {
    let sets = dispatch::neon_kernels(WeightFormat::Q4_K);
    let (Some(dot), Some(mm)) = (
        sets.iter().find(|(name, _)| *name == "dotprod"),
        sets.iter().find(|(name, _)| *name == "i8mm"),
    ) else {
        return; // this CPU has no i8mm
    };
    let mut rng = Rng(23);
    let f = WeightFormat::Q4_K;
    for (rows, n) in [(4 * 9 + 2, 1), (40, 2), (38, 7), (36, 16), (4 * 33 + 3, 21), (8, 13)] {
        let w = weights(f, rows, &mut rng);
        let xf: Vec<f32> = (0..n * COLS)
            .map(|_| rng.float() * if rng.byte() < 8 { 40.0 } else { 1.0 })
            .collect();
        let x = quantize_activations(f, &xf, n);
        let (a_single, a_batched) = run(&dot.1, f, &w, rows, &x, n);
        let (b_single, b_batched) = run(&mm.1, f, &w, rows, &x, n);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a_single), bits(&b_single), "rows {rows} n {n}: matvec");
        assert_eq!(bits(&a_batched), bits(&b_batched), "rows {rows} n {n}: matmul");
    }
}

/// A bfloat16 row dotted as read is the float row's dot product, bit for bit
/// (widening is exact and the sums are the same), every length's tail included.
#[test]
fn bf16_dot_is_the_widened_rows_dot() {
    let mut rng = Rng(31);
    for n in [1usize, 3, 4, 15, 16, 17, 255, 256, 260, 8192] {
        let w: Vec<u16> = (0..n).map(|_| (rng.float().to_bits() >> 16) as u16).collect();
        let x: Vec<f32> = (0..n).map(|_| rng.float() * 3.0).collect();
        let widened: Vec<f32> = w.iter().map(|&b| brisk_kernels::half::bfloat_to_float(b)).collect();
        let (a, b) = unsafe {
            (
                brisk_kernels::f32::dot_f32(widened.as_ptr(), x.as_ptr(), n),
                brisk_kernels::f32::dot_bf16_f32(w.as_ptr(), x.as_ptr(), n),
            )
        };
        assert_eq!(a.to_bits(), b.to_bits(), "n {n}");
    }
}

/// Every NVFP4 kernel (single-row and batched, every token count up to 9 and
/// an odd row count, so the tiles' leftovers run) computes exactly the
/// generic kernel's values: the same integer sums, scaled and accumulated per
/// sub-block lane in the same order.
#[test]
fn nvfp4_kernels_are_bit_identical() {
    let f = WeightFormat::NVFP4;
    let mut rng = Rng(5);
    let rows = 37;
    let w = weights(f, rows, &mut rng);
    for n in 1..=9 {
        let xf: Vec<f32> = (0..n * COLS).map(|_| rng.float() * 3.0).collect();
        let x = quantize_activations(f, &xf, n);
        let (reference, batched) = run(&dispatch::generic_kernels(f).unwrap(), f, &w, rows, &x, n);
        assert_eq!(reference, batched);
        let mut sets = dispatch::neon_kernels(f);
        sets.push(("best", dispatch::kernels_for(f).unwrap()));
        for (name, set) in sets {
            let (single, batched) = run(&set, f, &w, rows, &x, n);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&single), bits(&reference), "{name} matvec, {n} tokens");
            assert_eq!(bits(&batched), bits(&reference), "{name} matmul, {n} tokens");
        }
    }
}
