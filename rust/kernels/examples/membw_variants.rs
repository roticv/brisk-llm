//! Tries several ways of streaming memory to find the access pattern that gets
//! closest to the hardware's read bandwidth. AArch64 only.
//!
//! Usage: cargo run --release -p brisk-kernels --example membw_variants -- [mb]

mod common;

#[cfg(target_arch = "aarch64")]
mod variants {
    use std::arch::aarch64::*;
    use std::arch::asm;
    use std::time::Instant;

    const REPS: usize = 5;

    #[inline(never)]
    pub unsafe fn scalar_sum(p: *const u8, n: usize) -> u64 {
        let q = p.cast::<u64>();
        let (mut a, mut b, mut c, mut d) = (0u64, 0u64, 0u64, 0u64);
        let mut i = 0;
        // SAFETY: `n` readable bytes, 8-aligned (a mapping).
        unsafe {
            while i + 4 <= n / 8 {
                a = a.wrapping_add(*q.add(i));
                b = b.wrapping_add(*q.add(i + 1));
                c = c.wrapping_add(*q.add(i + 2));
                d = d.wrapping_add(*q.add(i + 3));
                i += 4;
            }
        }
        a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
    }

    #[inline(never)]
    pub unsafe fn neon_sum<const PREFETCH_DISTANCE: usize, const NON_TEMPORAL: bool>(p: *const u8, n: usize) -> u64 {
        // SAFETY: `n` readable bytes; a prefetch past the end does not fault.
        unsafe {
            let (mut acc0, mut acc1, mut acc2, mut acc3) =
                (vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0), vdupq_n_u64(0));
            let mut i = 0;
            while i + 64 <= n {
                if PREFETCH_DISTANCE > 0 {
                    // __builtin_prefetch(p + i + distance): a read, kept in all cache levels.
                    asm!("prfm pldl1keep, [{0}]", in(reg) p.wrapping_add(i + PREFETCH_DISTANCE), options(nostack, preserves_flags));
                }
                let (v0, v1, v2, v3): (uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t);
                if NON_TEMPORAL {
                    // ldnp: non-temporal pair load, a hint not to keep the lines in cache
                    asm!("ldnp {0:q}, {1:q}, [{2}]", out(vreg) v0, out(vreg) v1, in(reg) p.add(i), options(nostack, preserves_flags));
                    asm!("ldnp {0:q}, {1:q}, [{2}]", out(vreg) v2, out(vreg) v3, in(reg) p.add(i + 32), options(nostack, preserves_flags));
                } else {
                    v0 = vld1q_u64(p.add(i).cast());
                    v1 = vld1q_u64(p.add(i + 16).cast());
                    v2 = vld1q_u64(p.add(i + 32).cast());
                    v3 = vld1q_u64(p.add(i + 48).cast());
                }
                acc0 = vaddq_u64(acc0, v0);
                acc1 = vaddq_u64(acc1, v1);
                acc2 = vaddq_u64(acc2, v2);
                acc3 = vaddq_u64(acc3, v3);
                i += 64;
            }
            let acc = vaddq_u64(vaddq_u64(acc0, acc1), vaddq_u64(acc2, acc3));
            vgetq_lane_u64::<0>(acc).wrapping_add(vgetq_lane_u64::<1>(acc))
        }
    }

    type Sum = unsafe fn(*const u8, usize) -> u64;

    fn run(name: &str, f: Sum, p: *const u8, n: usize, expected: u64) {
        let mut best = 0.0f64;
        for _ in 0..REPS {
            let start = Instant::now();
            // SAFETY: `p` holds `n` bytes.
            let got = unsafe { f(p, n) };
            let secs = start.elapsed().as_secs_f64();
            if expected != 0 && got != expected {
                eprintln!("{name}: checksum mismatch");
                std::process::exit(1);
            }
            best = best.max(n as f64 / secs / 1e9);
        }
        println!("{name:<34} {best:6.2} GB/s");
    }

    fn allocate(n: usize, huge: bool) -> *mut u8 {
        // SAFETY: a fresh private anonymous mapping, filled before use.
        unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                n,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            );
            if p == libc::MAP_FAILED {
                eprintln!("mmap: {}", std::io::Error::last_os_error());
                std::process::exit(1);
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            if huge {
                libc::madvise(p, n, libc::MADV_HUGEPAGE);
            }
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            let _ = huge;
            std::ptr::write_bytes(p.cast::<u8>(), 1, n);
            p.cast()
        }
    }

    pub fn main() {
        let mb = super::common::arg_usize(1, 256);
        let n = mb << 20;

        let p = allocate(n, false);
        // SAFETY: the mapping holds `n` bytes.
        let expected = unsafe { scalar_sum(p, n) };
        run("scalar 64-bit sum", scalar_sum, p, n, expected);
        run("neon 4x16B", neon_sum::<0, false>, p, n, expected);
        run("neon + prefetch 256B", neon_sum::<256, false>, p, n, expected);
        run("neon + prefetch 512B", neon_sum::<512, false>, p, n, expected);
        run("neon + prefetch 1024B", neon_sum::<1024, false>, p, n, expected);
        run("neon + prefetch 2048B", neon_sum::<2048, false>, p, n, expected);
        run("neon non-temporal", neon_sum::<0, true>, p, n, expected);
        run(
            "neon non-temporal + prefetch 512B",
            neon_sum::<512, true>,
            p,
            n,
            expected,
        );
        // SAFETY: unmapped once, after its last use.
        unsafe { libc::munmap(p.cast(), n) };

        let h = allocate(n, true);
        run("huge pages: neon 4x16B", neon_sum::<0, false>, h, n, expected);
        run(
            "huge pages: neon + prefetch 512B",
            neon_sum::<512, false>,
            h,
            n,
            expected,
        );
        // SAFETY: as above.
        unsafe { libc::munmap(h.cast(), n) };
    }
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    variants::main();
    #[cfg(not(target_arch = "aarch64"))]
    eprintln!("membw_variants: AArch64 only");
}
