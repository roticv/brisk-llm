//! The kernel sets, one per instruction set, and the choice among them: the
//! best the CPU supports, detected once. `BRISK_KERNELS=generic|neon|dotprod|i8mm`
//! caps the choice, for testing the other paths on a machine that has them all.
//!
//! Weights are `rows` rows of `cols` elements in a quantised format; `cols`
//! is a multiple of the format's block size. Activations are already
//! quantised to the format the weights take (`WeightFormat::takes_q8_k`).

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::WeightFormat;

/// out[r] = dot(row r of w, x).
pub type Matvec = unsafe extern "C" fn(w: *const c_void, rows: usize, cols: usize, x: *const c_void, out: *mut f32);
/// The same for `n` activation rows at once: out[t * out_stride + r] = dot(row r of w, x row t).
pub type Matmul = unsafe extern "C" fn(
    w: *const c_void,
    rows: usize,
    cols: usize,
    x: *const c_void,
    n: usize,
    out: *mut f32,
    out_stride: usize,
);
/// Rearranges `n` activation rows of `blocks` blocks into the form `matmul` takes.
pub type Prepare = unsafe extern "C" fn(x: *const c_void, n: usize, blocks: usize, out: *mut c_void);
/// The bytes `Prepare` writes.
pub type PreparedBytes = unsafe extern "C" fn(n: usize, blocks: usize) -> usize;

/// A format's kernels.
#[derive(Clone, Copy)]
pub struct KernelSet {
    pub matvec: Matvec,
    pub matmul: Matmul,
    pub prepare: Option<Prepare>,
    pub prepared_bytes: Option<PreparedBytes>,
    /// The matvec takes the prepared form too (the lookup-table ternary kernel).
    pub prepared_matvec: bool,
}

impl KernelSet {
    pub fn new(matvec: Matvec, matmul: Matmul) -> KernelSet {
        KernelSet {
            matvec,
            matmul,
            prepare: None,
            prepared_bytes: None,
            prepared_matvec: false,
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn prepared(matvec: Matvec, matmul: Matmul, prepare: Prepare, bytes: PreparedBytes) -> KernelSet {
        KernelSet {
            matvec,
            matmul,
            prepare: Some(prepare),
            prepared_bytes: Some(bytes),
            prepared_matvec: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFeatures {
    /// ARMv8.2 signed/unsigned 8-bit dot product (sdot/udot).
    pub dotprod: bool,
    /// ARMv8.6 8-bit matrix multiply (smmla/usmmla).
    pub i8mm: bool,
}

/// The `BRISK_KERNELS` setting, read once.
fn kernels_env() -> Option<&'static str> {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    ENV.get_or_init(|| std::env::var("BRISK_KERNELS").ok()).as_deref()
}

fn detect() -> CpuFeatures {
    #[cfg(target_arch = "aarch64")]
    {
        CpuFeatures {
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        CpuFeatures::default()
    }
}

/// The CPU's features as capped by `BRISK_KERNELS`, detected once.
pub fn cpu_features() -> CpuFeatures {
    static FEATURES: OnceLock<CpuFeatures> = OnceLock::new();
    *FEATURES.get_or_init(|| {
        let mut f = detect();
        match kernels_env() {
            Some("generic" | "neon") => {
                f.dotprod = false;
                f.i8mm = false;
            }
            Some("dotprod") => f.i8mm = false,
            _ => {}
        }
        f
    })
}

fn prefer_generic() -> bool {
    kernels_env() == Some("generic")
}

/// The generic kernels for `format`; None for F32.
pub fn generic_kernels(format: WeightFormat) -> Option<KernelSet> {
    crate::generic::kernels(format)
}

/// Every NEON kernel set for `format` the CPU supports, best last; empty
/// where only the generic exists (and off AArch64).
pub fn neon_kernels(format: WeightFormat) -> Vec<(&'static str, KernelSet)> {
    #[cfg(target_arch = "aarch64")]
    {
        use crate::neon::*;
        use crate::neon_dotprod::*;
        use crate::neon_i8mm::*;
        let f = cpu_features();
        let (dotprod, i8mm) = (f.dotprod, f.dotprod && f.i8mm);
        let mut out = Vec::new();
        let mut add = |enabled: bool, name: &'static str, set: KernelSet| {
            if enabled {
                out.push((name, set));
            }
        };
        let k = KernelSet::new;
        match format {
            WeightFormat::Q4_0 => {
                add(true, "neon", k(matvec_q4_0_neon, matmul_q4_0_neon));
                add(dotprod, "dotprod", k(matvec_q4_0_dotprod, matmul_q4_0_dotprod));
                add(i8mm, "i8mm", k(matvec_q4_0_dotprod, matmul_q4_0_i8mm));
            }
            WeightFormat::Q4_K => {
                add(true, "neon", k(matvec_q4_k_neon, matmul_q4_k_neon));
                add(dotprod, "dotprod", k(matvec_q4_k_dotprod, matmul_q4_k_dotprod));
                // Rows in place (not repacked: Qwen4's experts); bit-identical to dotprod.
                add(
                    i8mm,
                    "i8mm",
                    KernelSet::prepared(
                        matvec_q4_k_dotprod,
                        matmul_q4_k_i8mm,
                        prepare_k_i8mm,
                        prepared_bytes_k_i8mm,
                    ),
                );
            }
            WeightFormat::Q5_K => {
                add(true, "neon", k(matvec_q5_k_neon, matmul_q5_k_neon));
                add(dotprod, "dotprod", k(matvec_q5_k_dotprod, matmul_q5_k_dotprod));
            }
            WeightFormat::Q6_K => {
                add(true, "neon", k(matvec_q6_k_neon, matmul_q6_k_neon));
                add(dotprod, "dotprod", k(matvec_q6_k_dotprod, matmul_q6_k_dotprod));
            }
            WeightFormat::TQ2_0 => {
                add(true, "neon", k(matvec_tq2_0_neon, matmul_tq2_0_neon));
                add(dotprod, "dotprod", k(matvec_tq2_0_dotprod, matmul_tq2_0_dotprod));
            }
            WeightFormat::Q4_0x4 => add(
                i8mm,
                "i8mm",
                KernelSet::prepared(
                    matvec_q4_0x4_dotprod,
                    matmul_q4_0x4_i8mm,
                    prepare_q4_0x4_i8mm,
                    prepared_bytes_q4_0x4_i8mm,
                ),
            ),
            WeightFormat::TQ2_0x4 => add(
                i8mm,
                "i8mm",
                KernelSet::prepared(
                    matvec_tq2_0x4_dotprod,
                    matmul_tq2_0x4_i8mm,
                    prepare_k_i8mm,
                    prepared_bytes_k_i8mm,
                ),
            ),
            WeightFormat::TQ2_0x16 => add(
                true,
                "neon",
                KernelSet {
                    prepared_matvec: true,
                    ..KernelSet::prepared(
                        matvec_tq2_0x16_neon,
                        matmul_tq2_0x16_neon,
                        prepare_tq2_0x16,
                        prepared_bytes_tq2_0x16,
                    )
                },
            ),
            WeightFormat::Q4_Kx4 => add(
                i8mm,
                "i8mm",
                KernelSet::prepared(
                    matvec_q4_kx4_dotprod,
                    matmul_q4_kx4_i8mm,
                    prepare_k_i8mm,
                    prepared_bytes_k_i8mm,
                ),
            ),
            WeightFormat::Q6_Kx4 => add(
                i8mm,
                "i8mm",
                KernelSet::prepared(
                    matvec_q6_kx4_dotprod,
                    matmul_q6_kx4_i8mm,
                    prepare_k_i8mm,
                    prepared_bytes_k_i8mm,
                ),
            ),
            WeightFormat::Q4_1 => {
                add(true, "neon", k(matvec_q4_1_neon, matmul_q4_1_neon));
                add(dotprod, "dotprod", k(matvec_q4_1_dotprod, matmul_q4_1_dotprod));
            }
            WeightFormat::Q5_0x4 => add(
                i8mm,
                "i8mm",
                KernelSet::prepared(
                    matvec_q5_0x4_dotprod,
                    matmul_q5_0x4_i8mm,
                    prepare_q4_0x4_i8mm,
                    prepared_bytes_q4_0x4_i8mm,
                ),
            ),
            WeightFormat::Q5_0 => {
                add(true, "neon", k(matvec_q5_0_neon, matmul_q5_0_neon));
                add(dotprod, "dotprod", k(matvec_q5_0_dotprod, matmul_q5_0_dotprod));
                add(i8mm, "i8mm", k(matvec_q5_0_dotprod, matmul_q5_0_i8mm));
            }
            WeightFormat::NVFP4 => {
                use crate::neon_nvfp4::*;
                add(true, "neon", k(matvec_nvfp4_neon, matmul_nvfp4_neon));
                add(dotprod, "dotprod", k(matvec_nvfp4_dotprod, matmul_nvfp4_dotprod));
                add(i8mm, "i8mm", k(matvec_nvfp4_dotprod, matmul_nvfp4_dotprod));
            }
            WeightFormat::Q8_0 => {
                add(true, "neon", k(matvec_q8_0_neon, matmul_q8_0_neon));
                add(dotprod, "dotprod", k(matvec_q8_0_dotprod, matmul_q8_0_dotprod));
                add(i8mm, "i8mm", k(matvec_q8_0_dotprod, matmul_q8_0_i8mm));
            }
            WeightFormat::F32 => {}
        }
        out
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = format;
        Vec::new()
    }
}

/// The best kernels for `format` on this CPU; None for F32.
pub fn kernels_for(format: WeightFormat) -> Option<KernelSet> {
    if !prefer_generic() {
        if let Some(&(_, best)) = neon_kernels(format).last() {
            return Some(best);
        }
    }
    generic_kernels(format)
}

/// "generic", "neon", "dotprod" or "i8mm".
pub fn kernel_set_name() -> &'static str {
    if !cfg!(target_arch = "aarch64") || prefer_generic() {
        return "generic";
    }
    let f = cpu_features();
    if f.dotprod && f.i8mm {
        "i8mm"
    } else if f.dotprod {
        "dotprod"
    } else {
        "neon"
    }
}

/// True when Q4_0 (Q5_0, TQ2_0, Q4_K, Q6_K) matrices should be repacked to
/// the four-row interleaved layouts at load for this CPU.
pub fn prefers_q4_0x4() -> bool {
    let f = cpu_features();
    cfg!(target_arch = "aarch64") && f.dotprod && f.i8mm
}
