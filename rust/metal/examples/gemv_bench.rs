//! GPU gemv time on Qwen4-35B-A3B's one-token shapes with the weights cold (each
//! multiply reads another copy of the matrix, as a token reads its matrices), and
//! a sweep over rows, which separates a dispatch's fixed cost from its reading:
//! on the M4 a gemv of about 2 MB takes 30-40 us against about 22 at bandwidth,
//! and about the same 22 when its weights are already in the cache.
//! `cargo run --release -p brisk-metal --example gemv_bench` (in rust/).

#[cfg(target_os = "macos")]
fn main() -> brisk_engine::Result<()> {
    use brisk_kernels::WeightFormat;

    let run = |name: &str, f: WeightFormat, rows: usize, cols: usize| -> brisk_engine::Result<()> {
        let mb = (rows * cols / f.block_elements() * f.block_bytes()) as f64 / 1e6;
        let secs = brisk_metal::gemv_cold_seconds(f, rows, cols, 1, if mb > 100.0 { 20 } else { 400 })?;
        println!(
            "{name:<28} {:8.1} us  {:6.1} GB/s  ({mb:.2} MB)",
            secs * 1e6,
            mb / 1e3 / secs
        );
        Ok(())
    };
    brisk_metal::gemv_cold_seconds(WeightFormat::Q8_0, 12288, 2048, 1, 200)?; // the GPU clock ramps up first
    run("output 248320x2048 q8_0", WeightFormat::Q8_0, 248320, 2048)?;
    run("qkv+gate 12288x2048 q8_0", WeightFormat::Q8_0, 12288, 2048)?;
    run("attn q 8192x2048 q8_0", WeightFormat::Q8_0, 8192, 2048)?;
    run("ssm_out 2048x4096 q8_0", WeightFormat::Q8_0, 2048, 4096)?;
    run("mixer down 260x8192 q8_0", WeightFormat::Q8_0, 260, 8192)?;
    run("mixer up 8192x256 q8_0", WeightFormat::Q8_0, 8192, 256)?;
    run("shared gate 512x2048 q8_0", WeightFormat::Q8_0, 512, 2048)?;
    run("shared down 2048x512 q8_0", WeightFormat::Q8_0, 2048, 512)?;
    run("expert gate 512x2048 q4_k", WeightFormat::Q4_K, 512, 2048)?;
    run("expert down 2048x512 q4_k", WeightFormat::Q4_K, 2048, 512)?;
    for f in [WeightFormat::Q4_K, WeightFormat::Q8_0] {
        let mut rows = 256;
        while rows <= 32768 {
            let name = format!("{} {rows}x2048", if f == WeightFormat::Q4_K { "q4_k" } else { "q8_0" });
            run(&name, f, rows, 2048)?;
            rows *= 2;
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("gemv_bench: Metal is macOS only");
}
