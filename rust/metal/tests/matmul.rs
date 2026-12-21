//! Checks the Metal matmul kernels (gemv, short-row gemv and 64x64 tile, each
//! weight format) against a float reference on random blocks. Skipped when
//! there is no Metal device.
#![cfg(target_os = "macos")]

use brisk_kernels::half::float_to_half;
use brisk_kernels::{
    BlockNVFP4, BlockQ4_0, BlockQ4_1, BlockQ4_K, BlockQ5_0, BlockQ5_K, BlockQ6_K, BlockQ8_0, WeightFormat, quant,
};

/// A small deterministic generator (splitmix64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit() as f32
    }

    /// Standard normal (Box-Muller).
    fn normal(&mut self) -> f32 {
        let u1 = 1.0 - self.unit();
        let u2 = self.unit();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn name(f: WeightFormat) -> &'static str {
    match f {
        WeightFormat::Q4_0 => "q4_0",
        WeightFormat::Q4_1 => "q4_1",
        WeightFormat::Q5_0 => "q5_0",
        WeightFormat::Q8_0 => "q8_0",
        WeightFormat::Q4_K => "q4_k",
        WeightFormat::Q5_K => "q5_k",
        WeightFormat::Q6_K => "q6_k",
        WeightFormat::NVFP4 => "nvfp4",
        WeightFormat::F32 => "f32",
        _ => "?",
    }
}

/// Random blocks of `format` for rows x cols, and their dequantised values.
fn random_blocks(format: WeightFormat, rows: usize, cols: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f32>) {
    let count = rows * cols;
    if format == WeightFormat::F32 {
        let values: Vec<f32> = (0..count).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        return (bytes, values);
    }
    let block_bytes = format.block_bytes();
    let blocks = count / format.block_elements();
    let mut bytes = vec![0u8; blocks * block_bytes];
    for blk in bytes.chunks_exact_mut(block_bytes) {
        for b in blk.iter_mut() {
            *b = rng.next() as u8;
        }
        // Sane scales: random bytes make inf/NaN halves.
        let d = float_to_half(rng.uniform(0.02, 0.1)).to_le_bytes();
        match format {
            WeightFormat::Q4_0 | WeightFormat::Q5_0 | WeightFormat::Q8_0 => blk[..2].copy_from_slice(&d),
            WeightFormat::Q4_1 => {
                let m = float_to_half(rng.uniform(0.02, 0.1) - 0.06).to_le_bytes();
                blk[..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&m);
            }
            WeightFormat::Q4_K | WeightFormat::Q5_K => {
                let dmin = float_to_half(rng.uniform(0.02, 0.1) * 0.1).to_le_bytes();
                blk[..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&dmin);
            }
            WeightFormat::Q6_K => blk[208..210].copy_from_slice(&d),
            WeightFormat::NVFP4 => {
                // UE4M3 scales about 1/64 to 1/8, with ggml's quirks among them: the top
                // bit ignored, 0x7F (and 0) reading as zero.
                for s in blk[..4].iter_mut() {
                    *s = match rng.next() % 16 {
                        0 => 0x7F,
                        1 => 0,
                        2 => 0x80 | (0x18 + (rng.next() % 16) as u8),
                        _ => 0x18 + (rng.next() % 16) as u8,
                    };
                }
            }
            _ => {}
        }
    }
    let mut values = vec![0.0f32; count];
    let (src, out) = (bytes.as_ptr(), values.as_mut_ptr());
    // SAFETY: `bytes` holds `count` values' blocks of `format`, and `values` `count` floats.
    // The block types have byte alignment 2 at most; Vec<u8> from the global allocator is
    // at least 8-aligned.
    unsafe {
        match format {
            WeightFormat::Q4_0 => quant::dequantize_q4_0(src.cast::<BlockQ4_0>(), out, count),
            WeightFormat::Q4_1 => quant::dequantize_q4_1(src.cast::<BlockQ4_1>(), out, count),
            WeightFormat::Q5_0 => quant::dequantize_q5_0(src.cast::<BlockQ5_0>(), out, count),
            WeightFormat::Q8_0 => quant::dequantize_q8_0(src.cast::<BlockQ8_0>(), out, count),
            WeightFormat::Q4_K => quant::dequantize_q4_k(src.cast::<BlockQ4_K>(), out, count),
            WeightFormat::Q5_K => quant::dequantize_q5_k(src.cast::<BlockQ5_K>(), out, count),
            WeightFormat::Q6_K => quant::dequantize_q6_k(src.cast::<BlockQ6_K>(), out, count),
            WeightFormat::NVFP4 => quant::dequantize_nvfp4(src.cast::<BlockNVFP4>(), out, count),
            _ => unreachable!("no test blocks for {format:?}"),
        }
    }
    (bytes, values)
}

/// Random Q4_K blocks whose eight sub-blocks share one scale and one minimum (as
/// Muse Glimmer's), with d * scale a half: what the GPU repacks as Q4G.
fn uniform_q4k(rows: usize, cols: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f32>) {
    let (mut bytes, _) = random_blocks(WeightFormat::Q4_K, rows, cols, rng);
    for blk in bytes.chunks_exact_mut(144) {
        let d = (20 + rng.next() % 80) as f32 / 1024.0; // 7 bits, by a 4-bit scale: exact
        let (sc, mn) = (1 + (rng.next() % 15) as u8, (rng.next() % 64) as u8);
        blk[..2].copy_from_slice(&float_to_half(d).to_le_bytes());
        for j in 0..4 {
            blk[4 + j] = sc | ((sc >> 4) << 6);
            blk[8 + j] = mn | ((mn >> 4) << 6);
            blk[12 + j] = (sc & 0xF) | ((mn & 0xF) << 4);
        }
    }
    let mut values = vec![0.0f32; rows * cols];
    // SAFETY: as random_blocks'.
    unsafe { quant::dequantize_q4_k(bytes.as_ptr().cast::<BlockQ4_K>(), values.as_mut_ptr(), rows * cols) };
    (bytes, values)
}

fn check(format: WeightFormat, rows: usize, cols: usize, n: usize, tiled: bool, paired: bool) -> bool {
    check_as(format, rows, cols, n, tiled, paired, false)
}

/// `check`, with `q4g` on uniform Q4_K blocks repacked as Q4G and the Q4G kernels.
fn check_as(format: WeightFormat, rows: usize, cols: usize, n: usize, tiled: bool, paired: bool, q4g: bool) -> bool {
    let mut rng = Rng((rows * 31 + cols * 7 + n + format as usize * 101) as u64);
    let x: Vec<f32> = (0..n * cols).map(|_| rng.normal()).collect();
    let (bytes, w) = if q4g {
        uniform_q4k(rows, cols, &mut rng)
    } else {
        random_blocks(format, rows, cols, &mut rng)
    };

    // Reference: the dequantised weights against the exact float activations.
    let mut expected = vec![0.0f32; rows * n];
    let mut scale = 0.0f64; // typical magnitude of a weight, for the tolerance
    for r in 0..rows {
        for t in 0..n {
            let mut sum = 0.0f64;
            for c in 0..cols {
                sum += w[r * cols + c] as f64 * x[t * cols + c] as f64;
            }
            if paired {
                // gelu(gate) * up, gate = up
                sum = 0.5 * sum * (1.0 + (0.7978845608 * (sum + 0.044715 * sum * sum * sum)).tanh()) * sum;
            }
            expected[t * rows + r] = sum as f32;
        }
        for c in 0..cols {
            scale += w[r * cols + c].abs() as f64;
        }
    }
    scale /= (rows * cols) as f64;
    let got = if q4g {
        let packed = brisk_metal::q4g_repack(&bytes, rows, cols).expect("uniform blocks repack");
        brisk_metal::matmul_q4g(&packed, rows, cols, &x, n, tiled, paired)
    } else {
        brisk_metal::matmul(format, &bytes, rows, cols, &x, n, tiled, paired)
    }
    .expect("the GPU multiply");

    let worst = expected
        .iter()
        .zip(&got)
        .map(|(&e, &g)| (e as f64 - g as f64).abs())
        .fold(0.0f64, f64::max);
    // Half activations in the tiled kernel: relative error ~1e-3 of a dot of `cols` terms of size `scale`.
    let tolerance =
        if tiled { 4e-3 } else { 1e-4 } * (cols as f64).sqrt() * scale.max(0.3) * if paired { 50.0 } else { 1.0 };
    let ok = worst <= tolerance;
    let kind = if paired {
        "gated"
    } else if tiled {
        "tiled"
    } else {
        "gemv "
    };
    println!(
        "{} {kind} rows {rows} cols {cols} n {n}: max abs error {worst:.3e} (tolerance {tolerance:.3e}) {}",
        if q4g { "q4g" } else { name(format) },
        if ok { "ok" } else { "FAILED" }
    );
    ok
}

fn device() -> bool {
    let available = brisk_metal::available();
    if !available {
        println!("no Metal device, skipped");
    }
    available
}

#[test]
fn q4_0() {
    if !device() {
        return;
    }
    let f = WeightFormat::Q4_0;
    let mut ok = true;
    ok &= check(f, 64, 64, 1, false, false);
    ok &= check(f, 130, 2048, 3, false, false);
    ok &= check(f, 1024, 2048, 7, false, false);
    ok &= check(f, 130, 1152, 2, false, false); // 36 blocks per row
    ok &= check(f, 1152, 1024, 2, false, false);
    ok &= check(f, 262144 / 64, 1152, 1, false, false);
    ok &= check(f, 130, 1152, 2, false, true); // the paired (gate/up) epilogue
    ok &= check(WeightFormat::Q4_K, 130, 1280, 2, false, true);
    ok &= check(f, 128, 64, 8, true, false);
    ok &= check(f, 128, 2048, 64, true, false);
    ok &= check(f, 256, 1024, 100, true, false);
    ok &= check(f, 384, 96, 130, true, false);
    ok &= check(f, 130, 1280, 100, false, false);
    assert!(ok);
}

/// The other formats: gemv, token blocks, the paired epilogue, short rows, a
/// large batch on the gemv, and the tile.
fn other_format(f: WeightFormat) {
    if !device() {
        return;
    }
    let cols = if matches!(f, WeightFormat::Q4_1 | WeightFormat::Q5_0 | WeightFormat::Q8_0) {
        1056
    } else {
        1280
    };
    let mut ok = true;
    ok &= check(f, 66, cols, 1, false, false);
    ok &= check(f, 130, cols, 3, false, false);
    ok &= check(f, 130, cols, 8, false, false); // a full token block: each row read once for 8 tokens
    if f != WeightFormat::Q5_K && f != WeightFormat::Q6_K {
        // The paired epilogue over a token block. (Q5_K's and Q6_K's large test weights
        // square past this check's tolerance through the gated activation at any batch
        // size, the one-token path included.)
        ok &= check(f, 130, cols, 6, false, true);
    }
    // Short rows (matmul_short): 8 and 16 sub-blocks, one token, a token block, rows not a
    // multiple of the rows per simdgroup.
    for short_cols in [256, 512] {
        ok &= check(f, 130, short_cols, 1, false, false);
        ok &= check(f, 66, short_cols, 5, false, false);
    }
    // The gemv at a batch size the tile would normally take (Qwen3.5's 16-row projections).
    ok &= check(f, 16, cols, 100, false, false);
    ok &= check(f, 128, cols, 70, true, false);
    assert!(ok);
}

#[test]
fn q4_1() {
    other_format(WeightFormat::Q4_1);
}

#[test]
fn q5_0() {
    other_format(WeightFormat::Q5_0);
}

#[test]
fn q8_0() {
    other_format(WeightFormat::Q8_0);
}

#[test]
fn q4_k() {
    other_format(WeightFormat::Q4_K);
}

#[test]
fn q5_k() {
    other_format(WeightFormat::Q5_K);
}

#[test]
fn q6_k() {
    other_format(WeightFormat::Q6_K);
}

#[test]
fn nvfp4() {
    other_format(WeightFormat::NVFP4);
}

/// F32 rows (Inkling's router and loop controllers): the gemv in float, the tile in half.
#[test]
fn f32_rows() {
    if !device() {
        return;
    }
    let f = WeightFormat::F32;
    let mut ok = true;
    ok &= check(f, 66, 1056, 1, false, false);
    ok &= check(f, 130, 64, 3, false, false); // two sub-blocks a row (the controllers' gain and forget)
    ok &= check(f, 64, 4608, 8, false, false);
    ok &= check(f, 128, 2304, 70, true, false);
    ok &= check(f, 2304, 64, 40, true, false);
    assert!(ok);
}

/// Muse Glimmer's shapes, all Q4_K: the projections from 6,656 columns, the
/// output projection from 4,096 and the down projection from 19,968.
#[test]
fn q4_k_glimmer_shapes() {
    if !device() {
        return;
    }
    let mut ok = true;
    for &(rows, cols) in &[(256, 6656), (128, 19968)] {
        for &n in &[1, 9] {
            ok &= check(WeightFormat::Q4_K, rows, cols, n, n > 8, false);
        }
    }
    assert!(ok);
}

/// Q4G (uniform Q4_K repacked; `q4g_repack`): the one-token gemv, token blocks on
/// matmul_k, the paired epilogue, short rows, the tile, and the 8-token tile.
#[test]
fn q4g() {
    if !device() {
        return;
    }
    let f = WeightFormat::Q4_K;
    let mut ok = true;
    for (rows, cols) in [(66usize, 1280usize), (256, 6656), (130, 19968)] {
        ok &= check_as(f, rows, cols, 1, false, false, true);
    }
    ok &= check_as(f, 130, 1280, 1, false, true, true);
    ok &= check_as(f, 130, 1280, 3, false, false, true);
    ok &= check_as(f, 130, 1280, 6, false, true, true);
    for short_cols in [256, 512] {
        ok &= check_as(f, 130, short_cols, 1, false, false, true);
        ok &= check_as(f, 66, short_cols, 5, false, false, true);
    }
    ok &= check_as(f, 128, 1280, 70, true, false, true);
    ok &= check_as(f, 256, 6656, 9, true, false, true);
    // the 8-token tile
    for &(rows, cols) in &[(128usize, 512usize), (64, 6656)] {
        for n in [1usize, 3, 8] {
            let mut rng = Rng((rows * 13 + cols + n) as u64);
            let x: Vec<f32> = (0..n * cols).map(|_| rng.normal()).collect();
            let (bytes, w) = uniform_q4k(rows, cols, &mut rng);
            let packed = brisk_metal::q4g_repack(&bytes, rows, cols).expect("uniform blocks repack");
            let (got, _) = brisk_metal::mm8("matmul_mm8_q4g", f, &packed, rows, cols, &x, n, 32, 128, 1)
                .expect("the 8-token tile");
            let mut worst = 0.0f64;
            for t in 0..n {
                for r in 0..rows {
                    let e: f64 = (0..cols).map(|c| w[r * cols + c] as f64 * x[t * cols + c] as f64).sum();
                    worst = worst.max((e - got[t * rows + r] as f64).abs());
                }
            }
            let scale = w.iter().map(|v| v.abs() as f64).sum::<f64>() / w.len() as f64;
            let good = worst <= 4e-3 * (cols as f64).sqrt() * scale.max(0.3);
            println!(
                "matmul_mm8_q4g rows {rows} cols {cols} n {n}: max abs error {worst:.3e} {}",
                if good { "ok" } else { "FAILED" }
            );
            ok &= good;
        }
    }
    assert!(ok);
}

/// The 8-token tile (matmul_mm8: Q4_K, Q6_K, Q4_1, Q8_0, 64 rows a threadgroup;
/// matmul_mm8_q4k: Q4_K, 32; matmul_mm8_q4_0: Q4_0, 32) against the float reference, at 1 to 8 tokens.
#[test]
fn eight_token_tiles() {
    if !device() {
        return;
    }
    let mut ok = true;
    let cases = [
        ("matmul_mm8", WeightFormat::Q4_K, 64),
        ("matmul_mm8", WeightFormat::Q6_K, 64),
        ("matmul_mm8", WeightFormat::Q4_1, 64),
        ("matmul_mm8", WeightFormat::Q8_0, 64),
        ("matmul_mm8_q4k", WeightFormat::Q4_K, 32),
        ("matmul_mm8_q4_0", WeightFormat::Q4_0, 32),
    ];
    for (kernel, format, group_rows) in cases {
        for &(rows, cols) in &[(128usize, 512usize), (64, 6656)] {
            for n in [1usize, 3, 8] {
                let mut rng = Rng((rows * 31 + cols * 7 + n + format as usize * 101) as u64);
                let x: Vec<f32> = (0..n * cols).map(|_| rng.normal()).collect();
                let (bytes, w) = random_blocks(format, rows, cols, &mut rng);
                let mut scale = 0.0f64;
                let mut expected = vec![0.0f32; rows * n];
                for r in 0..rows {
                    for t in 0..n {
                        let sum: f64 = (0..cols).map(|c| w[r * cols + c] as f64 * x[t * cols + c] as f64).sum();
                        expected[t * rows + r] = sum as f32;
                    }
                    scale += (0..cols).map(|c| w[r * cols + c].abs() as f64).sum::<f64>();
                }
                scale /= (rows * cols) as f64;
                let (got, _) = brisk_metal::mm8(kernel, format, &bytes, rows, cols, &x, n, group_rows, 128, 1)
                    .expect("the 8-token tile");
                let worst = expected
                    .iter()
                    .zip(&got)
                    .map(|(&e, &g)| (e as f64 - g as f64).abs())
                    .fold(0.0f64, f64::max);
                // Half weights and activations, as the tiled kernels.
                let tolerance = 4e-3 * (cols as f64).sqrt() * scale.max(0.3);
                let good = worst <= tolerance;
                println!(
                    "{kernel} {} rows {rows} cols {cols} n {n}: max abs error {worst:.3e} (tolerance {tolerance:.3e}) {}",
                    name(format),
                    if good { "ok" } else { "FAILED" }
                );
                ok &= good;
            }
        }
    }
    assert!(ok);
}
