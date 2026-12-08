//! The C ABI of the CPU kernels (`brisk_kernels`; declared in
//! src/rust_ffi_kernels.h). `src/kernels.h` and `src/kernels_f32.h` wrap these
//! as the C++ API. A kernel set crosses as `brisk_kernels::dispatch::KernelSet`,
//! whose layout the C++ `brisk::kernels::KernelSet` shares: the C++ caller (the
//! kernel tests and benchmarks) then calls the kernels through its function
//! pointers directly.

use brisk_kernels::dispatch::{self, KernelSet};
use brisk_kernels::{WeightFormat, f32 as fk};

use crate::ffi::RsStr;

/// A kernel set and its name ("neon", "dotprod", "i8mm").
#[repr(C)]
pub struct RsNamedKernels {
    pub name: RsStr,
    pub kernels: KernelSet,
}

fn write_set(set: Option<KernelSet>, out: *mut KernelSet) -> bool {
    match set {
        Some(set) => {
            // SAFETY: the caller's contract: `out` is writable.
            unsafe { out.write(set) };
            true
        }
        None => false,
    }
}

/// The best kernels for `format` on this CPU; false (and `out` untouched) for F32 or an unknown number.
///
/// # Safety
/// `out` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_kernels_for(format: u32, out: *mut KernelSet) -> bool {
    write_set(WeightFormat::from_u32(format).and_then(dispatch::kernels_for), out)
}

/// The generic kernels for `format`; false for F32 or an unknown number.
///
/// # Safety
/// `out` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_generic_kernels(format: u32, out: *mut KernelSet) -> bool {
    write_set(WeightFormat::from_u32(format).and_then(dispatch::generic_kernels), out)
}

/// Writes up to `cap` of the NEON kernel sets for `format` the CPU supports
/// (best last) and returns how many there are.
///
/// # Safety
/// `out` must have room for `cap` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_neon_kernels(format: u32, out: *mut RsNamedKernels, cap: usize) -> usize {
    let sets = WeightFormat::from_u32(format)
        .map(dispatch::neon_kernels)
        .unwrap_or_default();
    for (i, &(name, kernels)) in sets.iter().take(cap).enumerate() {
        // SAFETY: the caller's contract.
        unsafe {
            out.add(i).write(RsNamedKernels {
                name: RsStr::of(name.as_bytes()),
                kernels,
            })
        };
    }
    sets.len()
}

/// "generic", "neon", "dotprod" or "i8mm" (static).
#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_kernel_set_name() -> RsStr {
    RsStr::of(dispatch::kernel_set_name().as_bytes())
}

#[unsafe(no_mangle)]
pub extern "C" fn brisk_rs_prefers_q4_0x4() -> bool {
    dispatch::prefers_q4_0x4()
}

// ---- the float routines (kernels_f32.h documents them) ----

/// # Safety
/// `n` floats at `a` and at `b`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_dot_f32(a: *const f32, b: *const f32, n: usize) -> f32 {
    unsafe { fk::dot_f32(a, b, n) }
}

/// # Safety
/// `n` floats at `x` and at `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_axpy_f32(scale: f32, x: *const f32, out: *mut f32, n: usize) {
    unsafe { fk::axpy_f32(scale, x, out, n) }
}

/// # Safety
/// `n` floats at `x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_softmax_f32(x: *mut f32, n: usize) {
    unsafe { fk::softmax_f32(x, n) }
}

/// # Safety
/// `n` floats at `gate` and at `up`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_silu_mul_f32(gate: *mut f32, up: *const f32, n: usize) {
    unsafe { fk::silu_mul_f32(gate, up, n) }
}

/// # Safety
/// `n` floats at `gate` and at `up`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_gelu_mul_f32(gate: *mut f32, up: *const f32, n: usize) {
    unsafe { fk::gelu_mul_f32(gate, up, n) }
}

/// # Safety
/// `n` floats at `x`, `n` halves at `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_store_f16(x: *const f32, out: *mut u16, n: usize) {
    unsafe { fk::store_f16(x, out, n) }
}

/// # Safety
/// `n` halves at `x`, `n` floats at `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_load_f16(x: *const u16, out: *mut f32, n: usize) {
    unsafe { fk::load_f16(x, out, n) }
}

/// # Safety
/// As `brisk::kernels::scores_f32` documents.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_scores_f32(
    queries: *const *const f32,
    nq: usize,
    keys: *const u16,
    key_stride: usize,
    np: usize,
    dim: usize,
    scale: f32,
    scores: *const *mut f32,
) {
    unsafe { fk::scores_f32(queries, nq, keys, key_stride, np, dim, scale, scores) }
}

/// # Safety
/// As `brisk::kernels::weighted_sum_f32` documents.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn brisk_rs_weighted_sum_f32(
    values: *const u16,
    value_stride: usize,
    count: usize,
    weights: *const f32,
    stride: usize,
    heads: usize,
    dim: usize,
    out: *mut f32,
) {
    unsafe { fk::weighted_sum_f32(values, value_stride, count, weights, stride, heads, dim, out) }
}
