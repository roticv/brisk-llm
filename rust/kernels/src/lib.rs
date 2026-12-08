//! brisk-llm's quantised weight formats and CPU kernels: the block layouts
//! (byte-compatible with GGUF/ggml and with the C++ structs in `src/quant.h`,
//! which alias file bytes and which the Metal backend reads), their
//! conversions, and the matrix-vector kernels with one implementation per
//! instruction set, chosen at run time (`dispatch`).
//!
//! The CPU engine (`brisk_engine`) calls these directly; the C++ (the Metal
//! backend, the tests and benchmarks) through `brisk`'s `ffi_quant` and
//! `ffi_kernels`. The functions take raw pointers, as the C++ API did.
//! Every `unsafe fn` here has the same contract: pointers are valid for the
//! number of elements or blocks the arguments describe (`count` floats, or
//! `count / block size` blocks; `rows * cols / block size` weight blocks and
//! `n` activation rows of `cols / block size` blocks for the kernels), and
//! outputs do not overlap inputs. Shapes are the caller's to check (the loader,
//! `brisk::model`, checked every matrix's): these functions trust them.
//!
//! This is its own crate so that its release build can turn off overflow
//! checks (see the workspace `Cargo.toml`): the kernels' integer arithmetic
//! is on block counts and quantised values the loader has already bounded,
//! and checks in their inner loops would cost. Debug builds (the tests) keep
//! the checks.
//!
//! Floating-point results are bit-identical to the C++ kernels they replace:
//! the same instructions in the same order, including the fused multiply-adds
//! that clang formed from `a * b + c` within one expression (`fmadd` below,
//! and `vfmaq_f32` where the C++ wrote `vmlaq_f32`).
#![allow(clippy::missing_safety_doc)] // the contract above covers every unsafe fn
#![allow(clippy::too_many_arguments)] // the kernel signatures are the C++ ones
#![allow(clippy::needless_range_loop)] // the kernels index parallel register arrays in step, as the C++ does

pub mod dispatch;
pub mod f32;
pub mod half;
pub mod quant;

#[cfg(target_arch = "aarch64")]
mod arch;
mod generic;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_common;
#[cfg(target_arch = "aarch64")]
mod neon_dotprod;
#[cfg(target_arch = "aarch64")]
mod neon_i8mm;

/// Weights per block for Q4_0, Q4_1, Q5_0 and Q8_0.
pub const BLOCK_SIZE: usize = 32;
/// Weights per block for the K-quants and the ternary formats.
pub const SUPER_BLOCK_SIZE: usize = 256;

/// Storage formats of weight matrices the engine can multiply by, numbered as
/// the C++ `brisk::WeightFormat`. The `x4`/`x16` formats are repacked at load
/// time and never appear in files.
#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeightFormat {
    F32 = 0,
    Q4_0 = 1,
    Q4_1 = 2,
    Q5_0 = 3,
    Q8_0 = 4,
    Q4_K = 5,
    Q5_K = 6,
    Q6_K = 7,
    Q4_0x4 = 8,
    Q5_0x4 = 9,
    TQ2_0 = 10,
    TQ2_0x4 = 11,
    TQ2_0x16 = 12,
    Q4_Kx4 = 13,
    Q6_Kx4 = 14,
}

impl WeightFormat {
    pub const ALL: [WeightFormat; 15] = [
        WeightFormat::F32,
        WeightFormat::Q4_0,
        WeightFormat::Q4_1,
        WeightFormat::Q5_0,
        WeightFormat::Q8_0,
        WeightFormat::Q4_K,
        WeightFormat::Q5_K,
        WeightFormat::Q6_K,
        WeightFormat::Q4_0x4,
        WeightFormat::Q5_0x4,
        WeightFormat::TQ2_0,
        WeightFormat::TQ2_0x4,
        WeightFormat::TQ2_0x16,
        WeightFormat::Q4_Kx4,
        WeightFormat::Q6_Kx4,
    ];

    pub fn from_u32(v: u32) -> Option<WeightFormat> {
        WeightFormat::ALL.get(v as usize).copied()
    }

    /// Weights per block.
    pub fn block_elements(self) -> usize {
        match self {
            WeightFormat::F32 => 1,
            WeightFormat::Q4_0
            | WeightFormat::Q4_0x4
            | WeightFormat::Q4_1
            | WeightFormat::Q5_0
            | WeightFormat::Q5_0x4
            | WeightFormat::Q8_0 => BLOCK_SIZE,
            WeightFormat::Q4_K
            | WeightFormat::Q5_K
            | WeightFormat::Q6_K
            | WeightFormat::TQ2_0
            | WeightFormat::TQ2_0x4
            | WeightFormat::TQ2_0x16
            | WeightFormat::Q4_Kx4
            | WeightFormat::Q6_Kx4 => SUPER_BLOCK_SIZE,
        }
    }

    /// Bytes per block, per row for the grouped layouts.
    pub fn block_bytes(self) -> usize {
        use std::mem::size_of;
        match self {
            WeightFormat::F32 => size_of::<f32>(),
            WeightFormat::Q4_0 => size_of::<BlockQ4_0>(),
            WeightFormat::Q4_0x4 => size_of::<BlockQ4_0x4>() / 4,
            WeightFormat::Q4_1 => size_of::<BlockQ4_1>(),
            WeightFormat::Q5_0 => size_of::<BlockQ5_0>(),
            WeightFormat::Q5_0x4 => size_of::<BlockQ5_0x4>() / 4,
            WeightFormat::Q8_0 => size_of::<BlockQ8_0>(),
            WeightFormat::Q4_K => size_of::<BlockQ4_K>(),
            WeightFormat::Q5_K => size_of::<BlockQ5_K>(),
            WeightFormat::Q6_K => size_of::<BlockQ6_K>(),
            WeightFormat::TQ2_0 => size_of::<BlockTQ2_0>(),
            WeightFormat::TQ2_0x4 => size_of::<BlockTQ2_0x4>() / 4,
            WeightFormat::TQ2_0x16 => size_of::<BlockTQ2_0x16>() / 16,
            WeightFormat::Q4_Kx4 => size_of::<BlockQ4_Kx4>() / 4,
            WeightFormat::Q6_Kx4 => size_of::<BlockQ6_Kx4>() / 4,
        }
    }

    /// True when the format's kernels take Q8_K activations rather than Q8_0.
    pub fn takes_q8_k(self) -> bool {
        matches!(
            self,
            WeightFormat::Q4_K
                | WeightFormat::Q5_K
                | WeightFormat::Q6_K
                | WeightFormat::TQ2_0
                | WeightFormat::TQ2_0x4
                | WeightFormat::TQ2_0x16
                | WeightFormat::Q4_Kx4
                | WeightFormat::Q6_Kx4
        )
    }

    /// Activation bits the format's kernels take: 8, or 7 for the lookup-table
    /// ternary layout (a pair's partial sum must fit a byte).
    pub fn activation_bits(self) -> i32 {
        if self == WeightFormat::TQ2_0x16 { 7 } else { 8 }
    }
}

// The block layouts. Each documents its format in src/quant.h; the sizes are
// pinned here as there, and the C++ header asserts the same.

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; BLOCK_SIZE / 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_0x4 {
    pub d: [u16; 4],
    pub qs: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; BLOCK_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_1 {
    pub d: u16,
    pub m: u16,
    pub qs: [u8; BLOCK_SIZE / 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ5_0 {
    pub d: u16,
    pub qh: [u8; 4],
    pub qs: [u8; BLOCK_SIZE / 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ5_0x4 {
    pub d: [u16; 4],
    pub qs: [u8; 64],
    pub qh: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; SUPER_BLOCK_SIZE / 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ5_K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qh: [u8; SUPER_BLOCK_SIZE / 8],
    pub qs: [u8; SUPER_BLOCK_SIZE / 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ6_K {
    pub ql: [u8; SUPER_BLOCK_SIZE / 2],
    pub qh: [u8; SUPER_BLOCK_SIZE / 4],
    pub scales: [i8; SUPER_BLOCK_SIZE / 16],
    pub d: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockTQ2_0 {
    pub qs: [u8; SUPER_BLOCK_SIZE / 4],
    pub d: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockTQ2_0x4 {
    pub qs: [u8; 256],
    pub d: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockTQ2_0x16 {
    pub qs: [u8; 1024],
    pub d: [u16; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_Kx4 {
    pub qs: [u8; 512],
    pub scales: [[u8; 12]; 4],
    pub d: [u16; 4],
    pub dmin: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ6_Kx4 {
    pub low: [[[u8; 64]; 4]; 2],
    pub high: [[[u8; 32]; 4]; 2],
    pub scales: [[i8; 16]; 4],
    pub d: [u16; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_K {
    pub d: f32,
    pub qs: [i8; SUPER_BLOCK_SIZE],
    pub bsums: [i16; SUPER_BLOCK_SIZE / 16],
}

const _: () = {
    use std::mem::{align_of, size_of};
    assert!(size_of::<BlockQ4_0>() == 18 && align_of::<BlockQ4_0>() == 2);
    assert!(size_of::<BlockQ4_0x4>() == 72 && align_of::<BlockQ4_0x4>() == 2);
    assert!(size_of::<BlockQ8_0>() == 34 && align_of::<BlockQ8_0>() == 2);
    assert!(size_of::<BlockQ4_1>() == 20 && align_of::<BlockQ4_1>() == 2);
    assert!(size_of::<BlockQ5_0>() == 22 && align_of::<BlockQ5_0>() == 2);
    assert!(size_of::<BlockQ5_0x4>() == 88 && align_of::<BlockQ5_0x4>() == 2);
    assert!(size_of::<BlockQ4_K>() == 144 && align_of::<BlockQ4_K>() == 2);
    assert!(size_of::<BlockQ5_K>() == 176 && align_of::<BlockQ5_K>() == 2);
    assert!(size_of::<BlockQ6_K>() == 210 && align_of::<BlockQ6_K>() == 2);
    assert!(size_of::<BlockTQ2_0>() == 66 && align_of::<BlockTQ2_0>() == 2);
    assert!(size_of::<BlockTQ2_0x4>() == 264 && align_of::<BlockTQ2_0x4>() == 2);
    assert!(size_of::<BlockTQ2_0x16>() == 1056 && align_of::<BlockTQ2_0x16>() == 2);
    assert!(size_of::<BlockQ4_Kx4>() == 576 && align_of::<BlockQ4_Kx4>() == 2);
    assert!(size_of::<BlockQ6_Kx4>() == 840 && align_of::<BlockQ6_Kx4>() == 2);
    assert!(size_of::<BlockQ8_K>() == 292 && align_of::<BlockQ8_K>() == 4);
};

/// `a * b + c` as the C++ computed it. On AArch64 clang contracts a multiply
/// and an add written in one expression into one fused instruction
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

/// `-(a * b)` as clang compiled it: `fnmul`, which negates the product, so a
/// NaN `a` comes out with its sign flipped. Written as `(-a) * b`, the same
/// for every `a` and every non-NaN `b` (the callers' `b` is an integer
/// converted to float): LLVM is free to move a negation of the product onto
/// `b` instead, which would leave a NaN `a`'s sign alone.
#[inline(always)]
pub(crate) fn neg_mul(a: f32, b: f32) -> f32 {
    (-a) * b
}
