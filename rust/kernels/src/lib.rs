//! brisk-llm's quantised weight formats and CPU kernels: the block layouts
//! (byte-compatible with GGUF/ggml: they alias file bytes, and the Metal
//! backend reads them), their conversions, and the matrix-vector kernels with
//! one implementation per instruction set, chosen at run time (`dispatch`).
//!
//! The CPU engine (`brisk_engine`) and `brisk`'s loader call these; the tests
//! (`tests/`) and benchmarks (`examples/`) too. The functions take raw
//! pointers, as the C++ API they replace did.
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
pub mod gemm;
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
#[cfg(target_arch = "aarch64")]
mod neon_nvfp4;

/// Weights per block for Q4_0, Q4_1, Q5_0 and Q8_0.
pub const BLOCK_SIZE: usize = 32;
/// Weights per block for the K-quants and the ternary formats.
pub const SUPER_BLOCK_SIZE: usize = 256;
/// Weights per block for NVFP4 (four sub-blocks of 16, each with its own scale).
pub const NVFP4_BLOCK_SIZE: usize = 64;

/// Storage formats of weight matrices the engine can multiply by, numbered as
/// the C++ `brisk::WeightFormat` was. The `x4`/`x16` formats are repacked at
/// load time and never appear in files.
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
    NVFP4 = 15,
}

impl WeightFormat {
    /// Every format, in the order of their numbers.
    pub const ALL: [WeightFormat; 16] = [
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
        WeightFormat::NVFP4,
    ];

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
            WeightFormat::NVFP4 => NVFP4_BLOCK_SIZE,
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
            WeightFormat::NVFP4 => size_of::<BlockNVFP4>(),
        }
    }

    /// Quantised activation blocks per row of `cols` inputs: Q8_K blocks of
    /// 256 or Q8_0 blocks of 32 (two per NVFP4 block).
    pub fn activation_blocks(self, cols: usize) -> usize {
        cols / if self.takes_q8_k() {
            SUPER_BLOCK_SIZE
        } else {
            BLOCK_SIZE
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

// The block layouts, laid out exactly as in GGUF/ggml so that weights are used
// straight from the file (the grouped ones are made at load); the sizes are
// pinned below.

/// 32 weights as 4-bit values in [0, 16) with a shared half-precision scale:
/// weight = (q - 8) * d. The low nibbles hold weights 0-15, the high nibbles 16-31.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; BLOCK_SIZE / 2],
}

/// One block from each of four consecutive rows, interleaved for the NEON
/// kernels: 16-byte vector k (k = 0..3) covers rows 2(k/2) and 2(k/2)+1. Its
/// bytes 0-7 hold row 2(k/2)'s elements 8(k%2)..+7 in the low nibbles and
/// elements 16+8(k%2)..+7 in the high nibbles; bytes 8-15 the same for the
/// next row. So one load, one AND and one shift give two vectors each holding
/// [8 elements of row a | 8 elements of row b], the shape smmla and sdot want.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_0x4 {
    pub d: [u16; 4],
    pub qs: [u8; 64],
}

/// 32 values as signed 8-bit with a shared half-precision scale: value = q * d.
/// Activations are quantised to this format before the integer dot products.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; BLOCK_SIZE],
}

/// 32 weights as 4-bit values with a scale and an offset: weight = q * d + m.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_1 {
    pub d: u16,
    pub m: u16,
    pub qs: [u8; BLOCK_SIZE / 2],
}

/// 32 weights as 5-bit values: the low 4 bits as in Q4_0, the fifth bit of
/// weight i at bit i of qh (as a little-endian 32-bit word): weight = (q - 16) * d.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ5_0 {
    pub d: u16,
    pub qh: [u8; 4],
    pub qs: [u8; BLOCK_SIZE / 2],
}

/// Four Q5_0 rows' block: the low nibbles laid out as in Q4_0x4, and the
/// fifth bits in qh, four bytes per 16-byte nibble vector k: byte 4k + i holds
/// bit j for lane 8 (i % 2) + j of that vector's low-nibble (i < 2) or
/// high-nibble (i >= 2) elements. weight = (q - 16) * d.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ5_0x4 {
    pub d: [u16; 4],
    pub qs: [u8; 64],
    pub qh: [u8; 16],
}

/// 256 weights in 8 sub-blocks of 32. Each sub-block has a 6-bit scale and
/// 6-bit minimum packed into `scales`; weight = d * scale * q - dmin * min.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; SUPER_BLOCK_SIZE / 2],
}

/// Q4_K with a fifth bit per weight: bit j of qh[i] (j = 2 * chunk for the
/// low-nibble sub-block of chunk, 2 * chunk + 1 for the high-nibble one)
/// is the high bit of weight i of that sub-block.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ5_K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qh: [u8; SUPER_BLOCK_SIZE / 8],
    pub qs: [u8; SUPER_BLOCK_SIZE / 2],
}

/// 256 weights as 6-bit values (low 4 bits in ql, high 2 in qh) in 16
/// sub-blocks of 16 with signed 8-bit scales: weight = d * scale * (q - 32).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ6_K {
    pub ql: [u8; SUPER_BLOCK_SIZE / 2],
    pub qh: [u8; SUPER_BLOCK_SIZE / 4],
    pub scales: [i8; SUPER_BLOCK_SIZE / 16],
    pub d: u16,
}

/// 256 ternary weights (-1, 0, 1) as 2-bit values 0..2 with a half-precision
/// scale: weight = (q - 1) * d. Bytes j..j+31 (j = 0 or 32) hold, in bit pairs
/// 2l..2l+1 (l = 0..3), elements 128(j/32) + 32l + m for byte j + m.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockTQ2_0 {
    pub qs: [u8; SUPER_BLOCK_SIZE / 4],
    pub d: u16,
}

/// One TQ2_0 block from each of four consecutive rows, interleaved for smmla.
/// For row pair rp (rows 2rp, 2rp+1), vector v (0..7) of qs[128 * rp ..] packs
/// four chunks: bit pair 2l..2l+1 (l = 0..3) of its 16 bytes holds chunk
/// c = 4v + l, i.e. [row 2rp elements 8c..8c+7 | row 2rp+1 elements 8c..8c+7].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockTQ2_0x4 {
    pub qs: [u8; 256],
    pub d: [u16; 4],
}

/// Ternary weights of 16 consecutive rows, one 256-column block each, for the
/// lookup-table kernel: the block's 128 column pairs, taken two at a time, give
/// 64 chunks of 16 bytes; byte i of chunk k holds row i's index for pair 2k in
/// the low nibble and for pair 2k + 1 in the high, the index being w0 * 3 + w1
/// with the codes 0..2. Then the 16 rows' scales. Same bytes per row as TQ2_0.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockTQ2_0x16 {
    pub qs: [u8; 1024],
    pub d: [u16; 16],
}

/// One Q4_K block from each of four consecutive rows, interleaved for the
/// NEON kernels. A chunk is 8 consecutive elements of a row. For row pair rp
/// (rows 2rp, 2rp+1) and sub-block sb (32 elements = chunks 0..3), the 32 bytes
/// at qs[256 rp + 32 sb] are two 16-byte vectors v = 0, 1; byte k of vector v
/// holds element k % 8 of chunk v (low nibble) and of chunk v + 2 (high
/// nibble), of row 2rp for k < 8 and row 2rp+1 for k >= 8. So one load, one
/// AND and one shift give two [row a chunk | row b chunk] vectors. Scales and
/// minimums are copied per row unchanged.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ4_Kx4 {
    pub qs: [u8; 512],
    pub scales: [[u8; 12]; 4],
    pub d: [u16; 4],
    pub dmin: [u16; 4],
}

/// One Q6_K block from each of four consecutive rows. Per row pair rp and
/// 64-element group g (chunks 0..7): `low[rp][g]` holds the low four bits of
/// each value as four vectors, vector v's low nibbles being chunk v and its
/// high nibbles chunk v + 4, rows split by halves as above; `high[rp][g]`
/// holds the top two bits as two vectors, bit pair l (0..3) of vector v
/// being chunk 4v + l. Values are 0..63 with the offset of 32 still included.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ6_Kx4 {
    pub low: [[[u8; 64]; 4]; 2],
    pub high: [[[u8; 32]; 4]; 2],
    pub scales: [[i8; 16]; 4],
    pub d: [u16; 4],
}

/// 64 weights in four sub-blocks of 16 (NVFP4, as ggml stores it): each
/// sub-block s has an unsigned E4M3 scale d[s] and its 16 E2M1 values in
/// qs[8s..8s+8], the low nibbles holding elements 0-7 and the high nibbles
/// elements 8-15. weight = e2m1(q) * ue4m3(d[s]); the kernels use E2M1
/// doubled (the integers in `quant::E2M1_DOUBLED`) and half the scale
/// (`quant::ue4m3_half`), as ggml does. Multiplies Q8_0 activations, two
/// activation blocks per weight block.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockNVFP4 {
    pub d: [u8; 4],
    pub qs: [u8; NVFP4_BLOCK_SIZE / 2],
}

/// Activations for the K-quants: 256 signed 8-bit values with a float scale,
/// plus the sum of each group of 16, which the kernels need for the offsets.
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
    assert!(size_of::<BlockNVFP4>() == 36 && align_of::<BlockNVFP4>() == 1);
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
