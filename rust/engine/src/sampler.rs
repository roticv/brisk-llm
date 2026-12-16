//! Picks the next token from the logits: greedily, or by temperature with
//! top-k and top-p, from a seeded generator. Seeded runs reproduce the C++
//! engine's choices on macOS: the generator is `std::mt19937_64`, the uniform
//! draw libc++'s `uniform_real_distribution<double>`, and the top-k cut
//! libc++'s `partial_sort` (whose order of equal logits decides ties).
//! `sample_guessed` draws from the same distribution for speculative decoding.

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
    /// Untruncated sampling drawn straight from the softmax in id order (see `unsorted`).
    unsorted: bool,
    /// The prepared distribution, sorted: its first `count` candidates.
    candidates: Vec<Candidate>,
    count: usize,
    /// The prepared distribution, unsorted: a weight per token id.
    weights: Vec<f64>,
    /// The prepared distribution's total weight (a token's probability is its weight over it).
    total: f64,
}

impl Sampler {
    pub fn new(config: SamplerConfig) -> Sampler {
        Sampler {
            config,
            rng: Mt19937_64::new(config.seed),
            unsorted: false,
            candidates: Vec::new(),
            count: 0,
            weights: Vec::new(),
            total: 0.0,
        }
    }

    /// Like `new`, but untruncated sampling (top-k 0, top-p 1 or more) draws
    /// directly from the softmax, in id order, instead of after sorting the whole
    /// vocabulary for every token (a sort of 200,000 logits costs as much as a tenth
    /// of a token's forward pass): the same distribution, other choices for a seed.
    pub fn unsorted(config: SamplerConfig) -> Sampler {
        let mut s = Sampler::new(config);
        s.unsorted = config.temperature > 0.0 && config.top_k == 0 && config.top_p >= 1.0;
        s
    }

    pub fn greedy(&self) -> bool {
        self.config.temperature <= 0.0
    }

    /// `logits` must not be empty.
    pub fn sample(&mut self, logits: &[f32]) -> Token {
        if self.greedy() {
            return argmax(logits) as Token;
        }
        self.prepare(logits);
        self.draw(logits, None)
    }

    /// Speculative sampling's check of a guess: a token drawn from exactly the
    /// distribution `sample` draws from, but coupled to `guess` so as to agree
    /// with it as often as possible. With p that distribution, it returns the
    /// guess with probability p(guess), and otherwise a draw from p without the
    /// guess (renormalised). So any token y other than the guess comes out with
    /// probability (1 - p(guess)) * p(y) / (1 - p(guess)) = p(y), and the guess
    /// with p(guess): the result is distributed as p whatever the guess was (a
    /// guess p rules out, outside the top-k or top-p cut, is never returned). Greedy:
    /// the likeliest token, as `sample`. `logits` must not be empty.
    pub fn sample_guessed(&mut self, logits: &[f32], guess: Token) -> Token {
        if self.greedy() {
            return argmax(logits) as Token;
        }
        self.prepare(logits);
        let weight = self.weight(guess);
        if weight <= 0.0 {
            return self.draw(logits, None); // the guess has no probability: p without it is p
        }
        if weight >= self.total {
            return guess; // the only token p allows
        }
        // Accept with probability weight / total (canonical() can round up to 1.0: rejected).
        if self.rng.canonical() * self.total < weight {
            return guess;
        }
        self.draw(logits, Some(guess))
    }

    /// Computes the distribution to draw from: softmax at the temperature, then
    /// top-k, then top-p (or, unsorted, the whole softmax).
    fn prepare(&mut self, logits: &[f32]) {
        if self.unsorted {
            let max = logits[argmax(logits)];
            self.weights.clear();
            let mut total = 0.0f64;
            for &v in logits {
                let w = (((v - max) / self.config.temperature) as f64).exp();
                total += w;
                self.weights.push(w);
            }
            self.total = total;
            return;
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
        self.count = count;
        self.total = kept;
    }

    /// The prepared weight of `token` (0: the distribution rules it out).
    fn weight(&self, token: Token) -> f64 {
        if self.unsorted {
            return self.weights.get(token as usize).copied().unwrap_or(0.0);
        }
        self.candidates[..self.count]
            .iter()
            .find(|c| c.id == token)
            .map_or(0.0, |c| c.value as f64)
    }

    /// A draw from the prepared distribution, without `excluded` if given (which
    /// must have a weight below the total). Without it, the draw is the one the C++
    /// engine made.
    fn draw(&mut self, logits: &[f32], excluded: Option<Token>) -> Token {
        let total = match excluded {
            None => self.total,
            Some(x) => {
                // summed afresh rather than subtracted: no cancellation
                if self.unsorted {
                    self.weights
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i as Token != x)
                        .map(|(_, &w)| w)
                        .sum()
                } else {
                    self.candidates[..self.count]
                        .iter()
                        .filter(|c| c.id != x)
                        .map(|c| c.value as f64)
                        .sum()
                }
            }
        };
        let skip = excluded.unwrap_or(Token::MAX);
        // uniform_real_distribution<double>(0, total): (total - 0) * canonical + 0.
        let mut target = total * self.rng.canonical();
        if self.unsorted {
            for (i, &w) in self.weights.iter().enumerate() {
                if i as Token == skip {
                    continue;
                }
                target -= w;
                if target < 0.0 {
                    return i as Token;
                }
            }
            // rounding left some over: the likeliest token
            if excluded.is_none() {
                return argmax(logits) as Token;
            }
            let mut best = None;
            for (i, &w) in self.weights.iter().enumerate() {
                if i as Token != skip && best.is_none_or(|(_, b)| w > b) {
                    best = Some((i, w));
                }
            }
            return best.map_or(0, |(i, _)| i as Token);
        }
        let kept = &self.candidates[..self.count];
        for c in kept {
            if c.id == skip {
                continue;
            }
            target -= c.value as f64;
            if target < 0.0 {
                return c.id;
            }
        }
        // rounding left some over: the last kept token
        kept.iter().rev().find(|c| c.id != skip).unwrap_or(&kept[0]).id
    }
}

#[cfg(test)]
impl Sampler {
    /// The probability `sample` gives each token for `logits` (the RNG untouched).
    pub(crate) fn probabilities(&mut self, logits: &[f32]) -> Vec<f64> {
        let mut p = vec![0.0; logits.len()];
        if self.greedy() {
            p[argmax(logits)] = 1.0;
            return p;
        }
        self.prepare(logits);
        for (t, q) in p.iter_mut().enumerate() {
            *q = self.weight(t as Token) / self.total;
        }
        p
    }
}

/// Checks observed counts against exact probabilities: no count where the
/// probability is 0, and Pearson's chi-square below its p = 1e-6 critical value
/// (cells expecting fewer than 5 merged). Returns (chi-square, degrees of
/// freedom, total-variation distance).
#[cfg(test)]
pub(crate) fn assert_distributed(what: &str, counts: &[u64], probabilities: &[f64]) -> (f64, usize, f64) {
    let n: u64 = counts.iter().sum();
    let n = n as f64;
    let mut chi2 = 0.0;
    let mut bins = 0usize;
    let (mut merged_observed, mut merged_expected) = (0.0, 0.0);
    let mut tv = 0.0;
    for (i, (&c, &p)) in counts.iter().zip(probabilities).enumerate() {
        assert!(
            p > 0.0 || c == 0,
            "{what}: outcome {i} has probability 0 but came {c} times"
        );
        tv += (c as f64 / n - p).abs();
        let e = p * n;
        if e >= 5.0 {
            chi2 += (c as f64 - e).powi(2) / e;
            bins += 1;
        } else {
            merged_observed += c as f64;
            merged_expected += e;
        }
    }
    if merged_expected > 0.0 {
        chi2 += (merged_observed - merged_expected).powi(2) / merged_expected;
        bins += 1;
    }
    let df = bins.saturating_sub(1).max(1);
    // Wilson-Hilferty: the chi-square quantile from the normal's (z = 4.753 for 1e-6).
    let k = df as f64;
    let critical = k * (1.0 - 2.0 / (9.0 * k) + 4.753 * (2.0 / (9.0 * k)).sqrt()).powi(3);
    let tv = tv / 2.0;
    eprintln!("{what}: n {n} chi-square {chi2:.1} df {df} (critical {critical:.1} at p 1e-6), TV {tv:.4}");
    assert!(
        chi2 < critical,
        "{what}: chi-square {chi2} over {critical} with {df} degrees of freedom"
    );
    (chi2, df, tv)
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

    #[test]
    fn sample_matches_the_probabilities() {
        // The plain path against the distribution the speculative path uses.
        let logits = [0.3f32, 2.0, 1.1, -0.5, 1.7, 0.9];
        for (unsorted, config) in [
            (
                false,
                SamplerConfig {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 1,
                },
            ),
            (
                true,
                SamplerConfig {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 1,
                },
            ),
            (
                false,
                SamplerConfig {
                    temperature: 0.7,
                    top_k: 4,
                    top_p: 0.8,
                    seed: 1,
                },
            ),
        ] {
            let mut s = if unsorted {
                Sampler::unsorted(config)
            } else {
                Sampler::new(config)
            };
            let p = s.probabilities(&logits);
            let mut counts = [0u64; 6];
            for _ in 0..200_000 {
                counts[s.sample(&logits) as usize] += 1;
            }
            assert_distributed("sample", &counts, &p);
        }
    }

    #[test]
    fn truncation_keeps_the_top_k_then_the_top_p() {
        // T 1: weights e^(l - 2): 1, e^-0.3 = .741, e^-0.9 = .407, e^-1.1 = .333 (top-k 4);
        // top-p 0.8 of 2.481 = 1.985: 1 + .741 < 1.985 <= 1 + .741 + .407, so three stay.
        let logits = [0.3f32, 2.0, 1.1, -0.5, 1.7, 0.9];
        let mut s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 4,
            top_p: 0.8,
            seed: 1,
        });
        let p = s.probabilities(&logits);
        let total = 1.0 + (-0.3f64).exp() + (-0.9f64).exp();
        assert!((p[1] - 1.0 / total).abs() < 1e-6);
        assert!((p[4] - (-0.3f64).exp() / total).abs() < 1e-6);
        assert!((p[2] - (-0.9f64).exp() / total).abs() < 1e-6);
        assert_eq!((p[0], p[3], p[5]), (0.0, 0.0, 0.0));
    }

    #[test]
    fn a_guessed_draw_keeps_the_distribution() {
        let logits = [0.3f32, 2.0, 1.1, -0.5, 1.7, 0.9];
        for (unsorted, config) in [
            (
                false,
                SamplerConfig {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 3,
                },
            ),
            (
                true,
                SamplerConfig {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 3,
                },
            ),
            (
                false,
                SamplerConfig {
                    temperature: 1.0,
                    top_k: 4,
                    top_p: 0.8,
                    seed: 3,
                },
            ),
        ] {
            let mut s = if unsorted {
                Sampler::unsorted(config)
            } else {
                Sampler::new(config)
            };
            let p = s.probabilities(&logits);
            // every guess: likely, unlikely, and (truncated) ruled out
            for guess in 0..6 {
                let mut counts = [0u64; 6];
                for _ in 0..100_000 {
                    counts[s.sample_guessed(&logits, guess) as usize] += 1;
                }
                if p[guess as usize] == 0.0 {
                    assert_eq!(counts[guess as usize], 0, "a guess outside the kept set was taken");
                }
                assert_distributed(&format!("guess {guess}"), &counts, &p);
            }
        }
        // A distribution with one token left takes its guess without a draw.
        let mut s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            seed: 3,
        });
        assert_eq!(s.sample_guessed(&logits, 1), 1);
        assert_eq!(s.sample_guessed(&logits, 4), 1);
        // Greedy: the likeliest, whatever the guess.
        let mut g = Sampler::new(SamplerConfig::default());
        assert_eq!(g.sample_guessed(&logits, 4), 1);
        assert_eq!(g.sample_guessed(&logits, 1), 1);
    }
}
