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

/// `v`, unchanged, but opaque to the optimiser: an empty `asm!` that is not
/// `pure`, so it cannot be hoisted out of a loop. The vmull-based kernels
/// reuse one weight block across several tokens; without this, LLVM hoists
/// the weights' `vget_high_s8` out of the token loop, which turns every
/// `smlal2` into a `mov` of the activation's high half plus an `smlal` (20%
/// slower on the M4). Emits no instruction.
#[inline(always)]
pub unsafe fn opaque(v: int8x16_t) -> int8x16_t {
    let mut v = v;
    // SAFETY: an empty template.
    unsafe {
        asm!("/* {0:v} */", inout(vreg) v, options(nomem, nostack, preserves_flags));
    }
    v
}
