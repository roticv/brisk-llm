//! GPU time of the 8-token tile (a speculative round's verification, a DFlash
//! block) on Muse Glimmer's Q4_K shapes, for matmul_mm8 and any variants named
//! in KERNELS (comma-separated, `name` or `name:rows_per_group:threads`), each
//! checked against matmul_mm8 on random weights first.
//! `KERNELS=matmul_mm8 cargo run --release -p brisk-metal --example mm8_bench` (in rust/).

#[cfg(target_os = "macos")]
fn main() -> brisk_engine::Result<()> {
    use brisk_kernels::WeightFormat;
    let f = WeightFormat::Q4_K;
    let kernels: Vec<(String, usize, usize)> = std::env::var("KERNELS")
        .unwrap_or_else(|_| "matmul_mm8".to_string())
        .split(',')
        .map(|k| {
            let mut parts = k.split(':');
            let name = parts.next().unwrap_or("matmul_mm8").to_string();
            let rows = parts.next().and_then(|v| v.parse().ok()).unwrap_or(64);
            let threads = parts.next().and_then(|v| v.parse().ok()).unwrap_or(128);
            (name, rows, threads)
        })
        .collect();
    // Correctness: random Q4_K blocks with small scales, 8 tokens of random activations.
    let (rows, cols) = (256usize, 1024usize);
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut w = vec![0u8; rows * cols / 256 * 144];
    for (i, b) in w.iter_mut().enumerate() {
        *b = match i % 144 {
            1 | 3 => 0x20, // d, dmin: halves near 0.01
            0 | 2 => (next() & 0xFF) as u8,
            _ => (next() & 0xFF) as u8,
        };
    }
    let x: Vec<f32> = (0..8 * cols)
        .map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0)
        .collect();
    for n in [1, 3, 8] {
        let (want, _) = brisk_metal::mm8("matmul_mm8", f, &w, rows, cols, &x, n, 64, 128, 1)?;
        for (name, per, threads) in &kernels {
            let (got, _) = brisk_metal::mm8(name, f, &w, rows, cols, &x, n, *per, *threads, 1)?;
            let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let scale = want.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            println!("check {name} n {n}: max diff {worst:.4} (values up to {scale:.2})");
        }
    }
    let shapes = [
        ("gate|up 19968x6656", 19968usize, 6656usize),
        ("down 6656x19968", 6656, 19968),
        ("q 4096x6656", 4096, 6656),
        ("output 202048x6656", 202048, 6656),
    ];
    brisk_metal::mm8("matmul_mm8", f, &[], 19968, 6656, &[], 8, 64, 128, 20)?; // the clock ramps up
    for (label, rows, cols) in shapes {
        let gb = (rows * cols / 256 * 144) as f64 / 1e9;
        for (name, per, threads) in &kernels {
            let mut line = format!("{label:<20} {name:<16}");
            for n in [1, 4, 8] {
                let (_, secs) = brisk_metal::mm8(name, f, &[], rows, cols, &[], n, *per, *threads, 40)?;
                line += &format!("  n{n} {:6.2} ms ({:4.0} GB/s)", secs * 1e3, gb / secs);
            }
            println!("{line}");
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {}
