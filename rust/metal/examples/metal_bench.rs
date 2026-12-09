//! Throughput of the Metal Q4_0 matmul kernels on the shapes of Qwen3-1.7B:
//! `cargo run --release -p brisk-metal --example metal_bench` (in rust/).

#[cfg(target_os = "macos")]
fn main() -> brisk_engine::Result<()> {
    let shapes = [
        ("q/o 2048x2048", 2048, 2048),
        ("gate/up 6144x2048", 6144, 2048),
        ("down 2048x6144", 2048, 6144),
    ];
    // Warm-up: the GPU clock ramps up over the first few milliseconds of work.
    brisk_metal::matmul_q4_0_seconds(6144, 2048, 512, true, 50)?;
    for (name, rows, cols) in shapes {
        for n in [1usize, 64, 128, 512] {
            let tiled = n >= 8;
            let secs = brisk_metal::matmul_q4_0_seconds(rows, cols, n, tiled, 20)?;
            let gflops = 2.0 * (rows * cols * n) as f64 / secs / 1e9;
            let gbs = ((rows * cols) as f64 / 32.0 * 18.0) / secs / 1e9;
            println!(
                "{name:<18} n {n:4} {}: {:7.3} ms  {gflops:7.0} GFLOPS  {gbs:6.1} GB/s weights",
                if tiled { "tiled" } else { "gemv " },
                secs * 1e3
            );
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("metal_bench: Metal is macOS only");
}
