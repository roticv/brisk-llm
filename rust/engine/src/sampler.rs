//! Picks the next token from the logits: greedily, or by temperature with
//! top-k and top-p, from a seeded generator. Seeded runs reproduce the C++
//! engine's choices on macOS: the generator is `std::mt19937_64`, the uniform
//! draw libc++'s `uniform_real_distribution<double>`, and the top-k cut
//! libc++'s `partial_sort` (whose order of equal logits decides ties).

use crate::cxx::partial_sort;
use crate::{Token, argmax};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerConfig {
    /// 0 or below picks the most likely token every time.
    pub temperature: f32,
    /// Keep only the k most likely tokens; 0 keeps all.
    pub top_k: u32,
    /// Then keep the smallest set whose probability reaches p.
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> SamplerConfig {
        SamplerConfig {
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            seed: 0,
        }
    }
}

/// `std::mt19937_64`.
pub struct Mt19937_64 {
    state: [u64; 312],
    index: usize,
}

impl Mt19937_64 {
    const N: usize = 312;
    const M: usize = 156;

    pub fn new(seed: u64) -> Mt19937_64 {
        let mut state = [0u64; 312];
        state[0] = seed;
        for i in 1..Self::N {
            let prev = state[i - 1];
            state[i] = 6364136223846793005u64
                .wrapping_mul(prev ^ (prev >> 62))
                .wrapping_add(i as u64);
        }
        Mt19937_64 { state, index: 0 }
    }

    pub fn next_u64(&mut self) -> u64 {
        const UPPER: u64 = !0u64 << 31;
        const LOWER: u64 = (1u64 << 31) - 1;
        let i = self.index;
        let j = (i + 1) % Self::N;
        let yp = (self.state[i] & UPPER) | (self.state[j] & LOWER);
        let k = (i + Self::M) % Self::N;
        self.state[i] = self.state[k] ^ (yp >> 1) ^ (0xB502_6F5A_A966_19E9u64.wrapping_mul(yp & 1));
        let mut z = self.state[i] ^ ((self.state[i] >> 29) & 0x5555_5555_5555_5555);
        self.index = j;
        z ^= (z << 17) & 0x71D6_7FFF_EDA6_0000;
        z ^= (z << 37) & 0xFFF7_EEE0_0000_0000;
        z ^ (z >> 43)
    }

    /// libc++ `generate_canonical<double, 53>`: one draw over 2^64 (which can
    /// round up to 1.0, as there).
    pub fn canonical(&mut self) -> f64 {
        self.next_u64() as f64 / 18446744073709551616.0
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    id: Token,
    /// The logit, then the probability.
    value: f32,
}

pub struct Sampler {
    config: SamplerConfig,
    rng: Mt19937_64,
    candidates: Vec<Candidate>,
}

impl Sampler {
    pub fn new(config: SamplerConfig) -> Sampler {
        Sampler {
            config,
            rng: Mt19937_64::new(config.seed),
            candidates: Vec::new(),
        }
    }

    /// `logits` must not be empty.
    pub fn sample(&mut self, logits: &[f32]) -> Token {
        if self.config.temperature <= 0.0 {
            return argmax(logits) as Token;
        }
        self.candidates.clear();
        self.candidates.extend(
            logits
                .iter()
                .enumerate()
                .map(|(i, &value)| Candidate { id: i as Token, value }),
        );

        let mut keep = self.candidates.len();
        if self.config.top_k > 0 && (self.config.top_k as usize) < keep {
            keep = self.config.top_k as usize;
        }
        partial_sort(&mut self.candidates, keep, |a, b| a.value > b.value);
        self.candidates.truncate(keep);

        // Softmax at the given temperature; candidates are sorted, so the first is the maximum.
        let max = self.candidates[0].value;
        let mut total = 0.0f64;
        for c in &mut self.candidates {
            c.value = ((c.value - max) / self.config.temperature).exp();
            total += c.value as f64;
        }

        // Top-p: cut the tail once the kept probability mass reaches p.
        let mut kept = 0.0f64;
        let mut count = 0;
        while count < self.candidates.len() {
            kept += self.candidates[count].value as f64;
            count += 1;
            if kept >= self.config.top_p as f64 * total {
                break;
            }
        }

        // uniform_real_distribution<double>(0, kept): (kept - 0) * canonical + 0.
        let mut target = kept * self.rng.canonical();
        for c in &self.candidates[..count] {
            target -= c.value as f64;
            if target < 0.0 {
                return c.id;
            }
        }
        self.candidates[count - 1].id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_64_matches_the_standard() {
        // The 10000th output of a default-seeded std::mt19937_64 (C++11 [rand.predef]).
        let mut g = Mt19937_64::new(5489);
        for _ in 0..9999 {
            g.next_u64();
        }
        assert_eq!(g.next_u64(), 9981545732273789042);
    }

    #[test]
    fn greedy_takes_the_first_largest() {
        let mut s = Sampler::new(SamplerConfig::default());
        assert_eq!(s.sample(&[1.0, 3.0, 3.0, 2.0]), 1);
    }

    #[test]
    fn sampling_stays_within_top_k() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            seed: 7,
        });
        for _ in 0..200 {
            let t = s.sample(&[0.0, 5.0, 4.0, 1.0]);
            assert!(t == 1 || t == 2);
        }
    }
}
