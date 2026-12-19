//! brisk-llm's CPU engine: a loaded model's layout (`model`), the forward
//! passes of every architecture (`session`, `qwen4`), the thread pool they
//! split their work over (`pool`), the `Engine` interface the CPU session and
//! the Metal backend share (`engine`), the sampler and speculative decoding.
//!
//! This is its own crate so that its release build can turn off overflow
//! checks, as the kernels' does (see the workspace `Cargo.toml`): the forward
//! passes index buffers in their inner loops, and the sizes they compute come
//! from a configuration `brisk::model_config` validated (every product it
//! takes fits in 64 bits) and tensors `brisk::model` checked against it.
//! Nothing in this crate reads untrusted input.
//!
//! Floating-point results are bit-identical to the C++ engine this replaces:
//! the same operations in the same order, in float or double as there, the
//! same libm calls, and fused multiply-adds (`f32::mul_add`) exactly where
//! clang contracted `a * b + c` within one expression (on AArch64), nowhere
//! else.
#![allow(clippy::too_many_arguments)] // the forward passes pass shapes around as the C++ did
#![allow(clippy::needless_range_loop)] // the loops index several parallel buffers in step, as the C++ did

pub mod audio;
pub mod config;
mod cxx;
pub mod dflash;
pub mod engine;
mod gemma4;
mod inkling2;
pub mod model;
pub mod mrope;
pub mod pool;
mod qwen4;
pub mod sampler;
pub mod session;
pub mod speculative;
pub mod vision;
pub mod vit;

/// A token id (the tokenizer's).
pub type Token = i32;

/// An engine error: the message the C++ engine's exception carried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(s: String) -> Error {
        Error(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error(s.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// An error from the model or its session, prefixed as the C++ engine's were.
pub(crate) fn fail<T>(what: &str) -> Result<T> {
    Err(Error(format!("model: {what}")))
}

/// `a * b + c` as the C++ computed it. On AArch64 clang contracted a
/// multiply and an add written in one expression into one fused instruction
/// (`-ffp-contract=on`), so the port fuses exactly there; elsewhere the
/// portable C++ build kept them separate.
#[inline(always)]
pub(crate) fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

/// `std::max(a, b)`: `a < b ? b : a` (a NaN `a` stays, a NaN `b` does not).
#[inline(always)]
pub(crate) fn cxx_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// The index of the first largest value, as `std::max_element` finds it
/// (`<` comparisons: a NaN is never larger, and a NaN first stays first).
///
/// That is the first index of the largest non-NaN value when the first value
/// is not NaN, which is what this computes in `LANES` independent running
/// maxima (each the first of its lane's largest), merged by value and then
/// index. A single running maximum is a chain of dependent compare-selects
/// whose speed over a vocabulary of logits (0.1-0.2 ms a token) depended on
/// where the loop happened to sit in the binary.
pub fn argmax(values: &[f32]) -> usize {
    const LANES: usize = 8;
    let Some(&first) = values.first() else {
        return 0;
    };
    if first.is_nan() {
        return 0;
    }
    // Each lane keeps the first index of its largest value; -inf with no index
    // until a larger value is seen (strictly larger: NaN and -inf never win).
    let mut lane_value = [f32::NEG_INFINITY; LANES];
    let mut lane_index = [usize::MAX; LANES];
    let chunks = values.chunks_exact(LANES);
    let tail = chunks.remainder();
    for (c, chunk) in chunks.enumerate() {
        for j in 0..LANES {
            let v = chunk[j];
            if lane_value[j] < v {
                lane_value[j] = v;
                lane_index[j] = c * LANES + j;
            }
        }
    }
    let base = values.len() - tail.len();
    for (j, &v) in tail.iter().enumerate() {
        if lane_value[j] < v {
            lane_value[j] = v;
            lane_index[j] = base + j;
        }
    }
    let (mut best, mut best_value) = (usize::MAX, f32::NEG_INFINITY);
    for j in 0..LANES {
        let (v, i) = (lane_value[j], lane_index[j]);
        if i != usize::MAX && (best_value < v || (best_value == v && i < best)) {
            best = i;
            best_value = v;
        }
    }
    // No value above -inf: the first (not NaN) is as large as any.
    if best == usize::MAX { 0 } else { best }
}

/// A vector of `n` copies of `value`, written element by element as a C++
/// `std::vector` constructs them (so the pages are touched now, not on first
/// use in a timed pass, as with a calloc'd `vec!`).
pub(crate) fn filled<T: Clone>(n: usize, value: T) -> Vec<T> {
    let mut v = Vec::new();
    v.resize(n, value);
    v
}

/// The sine and cosine of `x`. Clang combined `std::cos(a)` and `std::sin(a)`
/// of the same angle into one call of the platform's sincos (on macOS
/// `__sincosf_stret`); so does this, rather than trusting LLVM to make the
/// same choice for Rust.
#[inline]
pub(crate) fn sin_cos(x: f32) -> (f32, f32) {
    #[cfg(target_vendor = "apple")]
    {
        #[repr(C)]
        struct SinCos {
            sin: f32,
            cos: f32,
        }
        unsafe extern "C" {
            fn __sincosf_stret(x: f32) -> SinCos;
        }
        // SAFETY: a pure libm function.
        let r = unsafe { __sincosf_stret(x) };
        (r.sin, r.cos)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        (x.sin(), x.cos())
    }
}

/// A raw pointer that tasks on other threads may use: each task of a pool
/// run writes its own disjoint rows through it (the forward passes' parallel
/// loops, which the C++ wrote over shared buffers the same way).
#[derive(Clone, Copy)]
pub(crate) struct Shared<T>(pub *mut T);

// SAFETY: see the type's documentation: the tasks' accesses are disjoint, and
// the pool's run returns only once every task is done.
unsafe impl<T> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    #[inline(always)]
    pub fn of(v: &mut [T]) -> Shared<T> {
        Shared(v.as_mut_ptr())
    }

    /// The pointer (a method, so a closure captures the whole wrapper, not its field).
    #[inline(always)]
    pub fn ptr(self) -> *mut T {
        self.0
    }

    /// The element pointer at `i`.
    #[inline(always)]
    pub fn at(self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
}

#[cfg(test)]
mod tests {
    use super::argmax;

    /// The sequential definition (`std::max_element`).
    fn reference(values: &[f32]) -> usize {
        let Some((&first, rest)) = values.split_first() else {
            return 0;
        };
        let (mut best, mut best_value) = (0, first);
        for (i, &v) in rest.iter().enumerate() {
            if best_value < v {
                best = i + 1;
                best_value = v;
            }
        }
        best
    }

    #[test]
    fn argmax_as_max_element() {
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.0e-40,
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in 0..80 {
            for _ in 0..400 {
                let values: Vec<f32> = (0..len)
                    .map(|_| {
                        let r = next();
                        if r % 4 == 0 {
                            specials[(r >> 8) as usize % specials.len()]
                        } else {
                            ((r >> 16) % 7) as f32 - 3.0 // small range: many ties
                        }
                    })
                    .collect();
                assert_eq!(argmax(&values), reference(&values), "{values:?}");
            }
        }
    }
}
