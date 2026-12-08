//! AArch64 instructions whose intrinsics are not stable at the crate's
//! minimum Rust (1.85): the half-precision conversions (`vcvt_f32_f16`,
//! `vcvt_f16_f32`: `stdarch_neon_f16`), the 8-bit dot product (`vdotq_s32`:
//! `stdarch_neon_dotprod`) and the 8-bit matrix multiplies (`vmmlaq_s32`,
//! `vusmmlaq_s32`: `stdarch_neon_i8mm`, unstable still). Each wrapper emits
//! exactly the instruction the C++ intrinsic compiled to. They are
//! `pure`/`nomem`, so the compiler may still move, merge or drop them like
//! any arithmetic.
//!
//! `sdot`, `smmla` and `usmmla` must only run on a CPU that has them: they are
//! used only inside functions compiled with the matching target features,
//! which `dispatch` calls only after detecting the features. Each template
//! names its extension (`.arch_extension`) for the assembler, as the wrapper
//! itself is compiled without the feature (in a debug build it is not always
//! inlined, and a generic AArch64 target, as on Linux, lacks the feature).

use std::arch::aarch64::*;
use std::arch::asm;

/// Four halves (as their bits) to floats: `fcvtl`. Base ARMv8 SIMD.
#[inline(always)]
pub unsafe fn cvt_f32_f16(h: uint16x4_t) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: a register-only conversion.
    unsafe {
        asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) out, in(vreg) h, options(pure, nomem, nostack, preserves_flags));
    }
    out
}

/// Four floats to halves (their bits), rounding as the FPCR says (to nearest even): `fcvtn`.
#[inline(always)]
pub unsafe fn cvt_f16_f32(f: float32x4_t) -> uint16x4_t {
    let out: uint16x4_t;
    // SAFETY: a register-only conversion.
    unsafe {
        asm!("fcvtn {0:v}.4h, {1:v}.4s", out(vreg) out, in(vreg) f, options(pure, nomem, nostack, preserves_flags));
    }
    out
}

/// `acc + dot(a, b)` per group of four bytes: `sdot` (FEAT_DotProd).
#[inline(always)]
pub unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    // SAFETY: register-only; the caller runs only where dotprod is present.
    unsafe {
        asm!(".arch_extension dotprod", "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b,
             options(pure, nomem, nostack, preserves_flags));
    }
    acc
}

/// `acc + A B^T` for A, B as 2x8 signed matrices: `smmla` (FEAT_I8MM).
#[inline(always)]
pub unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    // SAFETY: register-only; the caller runs only where i8mm is present.
    unsafe {
        asm!(".arch_extension i8mm", "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b,
             options(pure, nomem, nostack, preserves_flags));
    }
    acc
}

/// `acc + A B^T` with A unsigned, B signed: `usmmla` (FEAT_I8MM).
#[inline(always)]
pub unsafe fn usmmla(acc: int32x4_t, a: uint8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    // SAFETY: register-only; the caller runs only where i8mm is present.
    unsafe {
        asm!(".arch_extension i8mm", "usmmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b,
             options(pure, nomem, nostack, preserves_flags));
    }
    acc
}

/// Four consecutive halves at `h` as floats.
#[inline(always)]
pub unsafe fn half4_to_float4(h: *const u16) -> float32x4_t {
    // SAFETY: the caller provides four halves.
    unsafe { cvt_f32_f16(vld1_u16(h)) }
}

/// One half as a float, in hardware (lane 0 of a widened duplicate, as the C++ did).
#[inline(always)]
pub unsafe fn half_to_f32(h: u16) -> f32 {
    // SAFETY: register-only.
    unsafe { vgetq_lane_f32::<0>(cvt_f32_f16(vdup_n_u16(h))) }
}

/// The widening products of two 8-bit vectors summed in pairs: lane i of the
/// result is `a[i] * b[i] + a[i + 8] * b[i + 8]` (`smull`, `smlal2`).
///
/// The vmull-based kernels are written in `asm!` because with intrinsics
/// LLVM hoists `vget_high_s8` of the weights out of the token loop (they are
/// reused across tokens), turning each `smlal2` into a move of the
/// activation's high half and an `smlal` (20% slower on the M4); and an
/// optimisation barrier on the weights instead costs a register copy per use
/// (35% slower on the Pi 4's Cortex-A72). Inputs are read-only here, so
/// nothing is copied. Integer sums: exact, in any order.
#[inline(always)]
pub unsafe fn mull_sum(a: int8x16_t, b: int8x16_t) -> int16x8_t {
    let out: int16x8_t;
    // SAFETY: register-only, base SIMD.
    unsafe {
        asm!(
            "smull {p:v}.8h, {a:v}.8b, {b:v}.8b",
            "smlal2 {p:v}.8h, {a:v}.16b, {b:v}.16b",
            p = out(vreg) out, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// `mull_sum(a0, b0) + mull_sum(a1, b1)`, accumulated in one register: four
/// products per 16-bit lane (the caller bounds them so they cannot overflow).
#[inline(always)]
pub unsafe fn mull_pair_sum(a0: int8x16_t, b0: int8x16_t, a1: int8x16_t, b1: int8x16_t) -> int16x8_t {
    let out: int16x8_t;
    // SAFETY: register-only, base SIMD.
    unsafe {
        asm!(
            "smull {p:v}.8h, {a0:v}.8b, {b0:v}.8b",
            "smlal2 {p:v}.8h, {a0:v}.16b, {b0:v}.16b",
            "smlal {p:v}.8h, {a1:v}.8b, {b1:v}.8b",
            "smlal2 {p:v}.8h, {a1:v}.16b, {b1:v}.16b",
            p = out(vreg) out, a0 = in(vreg) a0, b0 = in(vreg) b0, a1 = in(vreg) a1, b1 = in(vreg) b1,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}
