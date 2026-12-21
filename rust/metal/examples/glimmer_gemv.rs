//! Cold single-token gemv time on Muse Glimmer's Q4_K shapes, and on the same
//! matrices repacked as Q4G (each multiply reads another copy of the matrix, as
//! a token reads its matrices).
//! `cargo run --release -p brisk-metal --example glimmer_gemv` (in rust/).

#[cfg(target_os = "macos")]
fn main() -> brisk_engine::Result<()> {
    use brisk_kernels::WeightFormat;
    let f = WeightFormat::Q4_K;
    brisk_metal::gemv_cold_seconds(f, 19968, 6656, 1, 50)?; // the GPU clock ramps up first
    for (label, rows, cols) in [
        ("gate|up 19968x6656", 19968usize, 6656usize),
        ("down 6656x19968", 6656, 19968),
        ("q 4096x6656", 4096, 6656),
        ("o 6656x4096", 6656, 4096),
        ("k 256x6656", 256, 6656),
        ("output 202048x6656", 202048, 6656),
    ] {
        let mb = (rows * cols / 256 * 144) as f64 / 1e6;
        let iterations = if mb > 300.0 { 10 } else { 60 };
        let q4k = brisk_metal::gemv_cold_seconds(f, rows, cols, 1, iterations)?;
        let q4g = brisk_metal::gemv_q4g_cold_seconds(rows, cols, 1, iterations)?;
        println!(
            "{label:<20} Q4_K {:8.1} us {:6.1} GB/s ({mb:.1} MB)   Q4G {:8.1} us",
            q4k * 1e6,
            mb / 1e3 / q4k,
            q4g * 1e6
        );
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {}
