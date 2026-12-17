//! Throughput of the grouped (mixture-of-experts) tile on Qwen4's expert shapes:
//! 512 tokens, 8 of 256 Q4_K experts each, uniform random routing (as llama.cpp's
//! `test-backend-ops perf -o MUL_MAT_ID`).
//! `cargo run --release -p brisk-metal --example grouped_bench` (in rust/).

#[cfg(target_os = "macos")]
fn main() -> brisk_engine::Result<()> {
    use brisk_kernels::WeightFormat::Q4_K;
    // Warm-up: the GPU clock ramps up over the first few milliseconds of work.
    brisk_metal::grouped_seconds(Q4_K, 256, 8, 512, 2048, 512, 20, 7)?;
    for (name, rows, cols) in [("gate/up 512x2048", 512usize, 2048usize), ("down 2048x512", 2048, 512)] {
        let secs = brisk_metal::grouped_seconds(Q4_K, 256, 8, rows, cols, 512, 50, 7)?;
        let tflops = 2.0 * (rows * cols * 512 * 8) as f64 / secs / 1e12;
        println!("{name}: {:.3} ms  {tflops:.2} TFLOPS", secs * 1e3);
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("grouped_bench: Metal is macOS only");
}
