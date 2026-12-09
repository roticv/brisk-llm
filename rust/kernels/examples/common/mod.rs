//! What the benchmarks (and the kernel tests, which include this file) share:
//! the C++ benchmarks' random numbers, reproduced exactly so that the data,
//! and with it results such as ternary_lut_bench's deviations, stay the same
//! as theirs; argument parsing as `strtoull`/`atoi` did it; and timing.
#![allow(dead_code)] // each example uses a part

use std::time::Instant;

/// `std::mt19937`: the 32-bit Mersenne Twister.
pub struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Mt19937 {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1812433253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Mt19937 { state, index: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7FFF_FFFF);
                let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_B0DF;
                }
                self.state[i] = v;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^ (y >> 18)
    }

    /// `static_cast<std::uint8_t>(rng())`.
    pub fn byte(&mut self) -> u8 {
        self.next_u32() as u8
    }

    /// `std::generate_canonical<float, 24>(rng)`: one draw over 2^32.
    fn canonical(&mut self) -> f32 {
        let c = self.next_u32() as f32 / 4294967296.0;
        // libstdc++ keeps the result below 1 (the conversion can round up to 2^32); libc++ does not.
        if cfg!(target_os = "linux") && c >= 1.0 {
            1.0 - f32::EPSILON / 2.0
        } else {
            c
        }
    }
}

/// `std::normal_distribution<float>(0, 1)`: the polar method, as the C++
/// standard library the benchmarks were built with does it (libc++ on macOS,
/// libstdc++ on Linux: they keep different halves of each pair).
#[derive(Default)]
pub struct Normal {
    saved: Option<f32>,
}

impl Normal {
    pub fn sample(&mut self, rng: &mut Mt19937) -> f32 {
        if let Some(v) = self.saved.take() {
            return v;
        }
        loop {
            let u = 2.0 * rng.canonical() - 1.0;
            let v = 2.0 * rng.canonical() - 1.0;
            // Both compilers fuse one product into the add: clang the first, GCC the second.
            let s = if cfg!(target_os = "linux") {
                v.mul_add(v, u * u)
            } else {
                u.mul_add(u, v * v)
            };
            if s > 1.0 || s == 0.0 {
                continue;
            }
            let f = (-2.0 * s.ln() / s).sqrt();
            if cfg!(target_os = "linux") {
                self.saved = Some(u * f);
                return v * f;
            }
            self.saved = Some(v * f);
            return u * f;
        }
    }
}

/// An argument as `strtoull(arg, nullptr, 10)` reads it (leading digits; 0 if none), or `default`.
pub fn arg_usize(index: usize, default: usize) -> usize {
    match std::env::args().nth(index) {
        Some(a) => {
            let t = a.trim_start();
            let digits: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().unwrap_or(if digits.is_empty() { 0 } else { usize::MAX })
        }
        None => default,
    }
}

/// Seconds since `start`.
pub fn seconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
}
