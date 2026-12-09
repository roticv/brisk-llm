//! Measures sequential read bandwidth, which bounds token generation speed:
//! every weight is read once per token, so tokens/s <= bandwidth / model bytes.
//!
//! Usage: cargo run --release -p brisk-kernels --example membw -- [max_threads] [mb_per_thread]

// The threads spin as the C++ did, without a hint: the wait must end as soon as `go` flips.
#![allow(clippy::missing_spin_loop)]

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::time::Instant;

const REPS: usize = 8;

/// Sums the buffer as 64-bit words in four independent chains, so the loop is
/// limited by memory rather than by the add dependency chain.
fn read_pass(p: &[u64]) -> u64 {
    let (mut a, mut b, mut c, mut d) = (0u64, 0u64, 0u64, 0u64);
    let mut chunks = p.chunks_exact(4);
    for q in &mut chunks {
        a = a.wrapping_add(q[0]);
        b = b.wrapping_add(q[1]);
        c = c.wrapping_add(q[2]);
        d = d.wrapping_add(q[3]);
    }
    for &v in chunks.remainder() {
        a = a.wrapping_add(v);
    }
    a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
}

fn measure_gbps(threads: usize, bytes_per_thread: usize) -> f64 {
    let words = bytes_per_thread / size_of::<u64>();
    let bufs: Vec<Vec<u64>> = (0..threads).map(|_| vec![1u64; words]).collect(); // touches every page

    let mut best = 0.0f64;
    for _ in 0..REPS {
        let ready = AtomicI32::new(0);
        let go = AtomicBool::new(false);
        let sink = AtomicU64::new(0);
        let secs = std::thread::scope(|s| {
            let pool: Vec<_> = bufs
                .iter()
                .map(|buf| {
                    let (ready, go, sink) = (&ready, &go, &sink);
                    s.spawn(move || {
                        ready.fetch_add(1, Ordering::SeqCst);
                        while !go.load(Ordering::Acquire) {}
                        sink.fetch_add(read_pass(black_box(buf)), Ordering::SeqCst);
                    })
                })
                .collect();
            while ready.load(Ordering::SeqCst) < threads as i32 {}
            let start = Instant::now();
            go.store(true, Ordering::Release);
            for th in pool {
                th.join().unwrap();
            }
            start.elapsed().as_secs_f64()
        });
        if sink.load(Ordering::SeqCst) != (threads * words) as u64 {
            eprintln!("checksum mismatch");
            std::process::exit(1);
        }
        let gbps = threads as f64 * bytes_per_thread as f64 / secs / 1e9;
        best = best.max(gbps);
    }
    best
}

/// An argument as `atoi`/`strtoull` read it: optional sign, leading digits, 0 if none.
fn arg(index: usize) -> Option<i64> {
    let a = std::env::args().nth(index)?;
    let t = a.trim_start();
    let (neg, rest) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let v: i64 = digits.parse().unwrap_or(0);
    Some(if neg { -v } else { v })
}

fn main() {
    let hw = std::thread::available_parallelism().map_or(0, |n| n.get() as i64);
    let max_threads = arg(1).unwrap_or(if hw > 0 { hw } else { 4 });
    let mb = arg(2).unwrap_or(128);
    if max_threads <= 0 || mb <= 0 {
        eprintln!("usage: membw [max_threads] [mb_per_thread]");
        std::process::exit(2);
    }

    println!("threads,mb_per_thread,read_gb_per_s");
    for t in 1..=max_threads as usize {
        println!("{t},{mb},{:.2}", measure_gbps(t, mb as usize * 1024 * 1024));
    }
}
