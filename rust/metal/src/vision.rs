//! A vision encoder on the GPU (`VisionEncoder`): the same computation as
//! `brisk_engine::vision`'s and `brisk_engine::vit`'s CPU encoders (Qwen's
//! merger, Gemma 4's gemma4v and gemma4uv, Inkling's inkling2v, Muse Glimmer's), in
//! float with the weights as the file has them (F32, F16, or Q8_0 and Q4_1 dequantised
//! as the tiles load), the kernels in `src/metal/vision.metal`. The weights are
//! copied into GPU buffers once, when the encoder starts; each image is one
//! command buffer. The patches (and their positions) are gathered on the CPU.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use brisk_engine::Result;
use brisk_engine::model::Floats;
use brisk_engine::vision::{Clamp, Embeddings, ImageEncoder, Linear, Pixels, ProjectorKind, VisionModel, Weight};
use brisk_engine::vit::{self, Gathered};
use brisk_kernels::WeightFormat;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLibrary, MTLResourceOptions,
    MTLSize,
};

use crate::{Device, Pipeline, describe, fail};

pub(crate) type Buffer = ProtocolObject<dyn MTLBuffer>;
pub(crate) type Queue = ProtocolObject<dyn MTLCommandQueue>;
pub(crate) type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

pub(crate) const VISION_SOURCE: &str = include_str!("../../../src/metal/vision.metal");

/// What a product's operands are and its results become (`VisionEncoder::linear_then`).
/// A half operand's offset counts halves.
#[derive(Clone, Copy, Default)]
struct Then {
    /// the exact-erf GELU of each result
    gelu: bool,
    /// the results added to the output (a residual)
    add: bool,
    /// a is half
    half_in: bool,
    /// the results stored as half (not with `add`)
    half_out: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemmParams {
    n: u32,
    rows: u32,
    k: u32,
    lda: u32,
    ldw: u32,
    ldc: u32,
    w_kind: u32,
    w_transposed: u32,
    has_bias: u32,
    accumulate: u32,
    alpha: f32,
    batch_a: u32,
    batch_w: u32,
    batch_c: u32,
    pub(crate) clamp: u32,
    pub(crate) in_lo: f32,
    pub(crate) in_hi: f32,
    pub(crate) out_lo: f32,
    pub(crate) out_hi: f32,
    /// 1: the exact-erf GELU of each product (with its bias), before accumulating.
    act: u32,
    /// 1: a (at its offset in halves) as half.
    a_half: u32,
    /// 1: c (at its offset in halves) as half, not accumulated.
    c_half: u32,
}

impl GemmParams {
    /// No clamp (the clamp fields unused).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plain(
        n: usize,
        rows: usize,
        k: usize,
        lda: usize,
        ldw: usize,
        ldc: usize,
        w_kind: u32,
        w_transposed: u32,
        has_bias: u32,
        alpha: f32,
        batch: [usize; 3],
    ) -> GemmParams {
        GemmParams {
            n: n as u32,
            rows: rows as u32,
            k: k as u32,
            lda: lda as u32,
            ldw: ldw as u32,
            ldc: ldc as u32,
            w_kind,
            w_transposed,
            has_bias,
            accumulate: 0,
            alpha,
            batch_a: batch[0] as u32,
            batch_w: batch[1] as u32,
            batch_c: batch[2] as u32,
            clamp: 0,
            in_lo: 0.0,
            in_hi: 0.0,
            out_lo: 0.0,
            out_hi: 0.0,
            act: 0,
            a_half: 0,
            c_half: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    dim: u32,
    eps: f32,
    /// 1: the output as half (at its offset in halves)
    half_out: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeParams {
    n: u32,
    heads: u32,
    d: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RmsParams {
    pub(crate) dim: u32,
    pub(crate) per: u32,
    pub(crate) ld: u32,
    pub(crate) has_w: u32,
    pub(crate) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PoolParams {
    px: u32,
    py: u32,
    k: u32,
    dim: u32,
    scale: f32,
    has_std: u32,
}

/// A projection's weights on the GPU.
pub(crate) struct GpuLinear {
    pub(crate) weight: Retained<Buffer>,
    /// 0 F32, 1 F16, 2 Q8_0, 3 Q4_1 (as the kernel takes them).
    pub(crate) kind: u32,
    /// Elements (or blocks) per row.
    pub(crate) ldw: u32,
    pub(crate) bias: Option<Retained<Buffer>>,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) clamp: Option<Clamp>,
}

pub(crate) type Buf = Retained<Buffer>;

struct GpuLayer {
    ln1_w: Buf,
    /// LayerNorm biases (Qwen, Inkling); Gemma 4's norms are RMS norms.
    ln1_b: Option<Buf>,
    /// Qwen's fused q | k | v, or the separate ones.
    qkv: Option<GpuLinear>,
    q: Option<GpuLinear>,
    k: Option<GpuLinear>,
    v: Option<GpuLinear>,
    q_norm: Option<Buf>,
    k_norm: Option<Buf>,
    out: GpuLinear,
    attn_post: Option<Buf>,
    ffn_post: Option<Buf>,
    ls1: Option<Buf>,
    ls2: Option<Buf>,
    ln2_w: Buf,
    ln2_b: Option<Buf>,
    gate: Option<GpuLinear>,
    up: GpuLinear,
    down: GpuLinear,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    n: u32,
    heads: u32,
    d: u32,
    ld: u32,
    out_ld: u32,
    scale: f32,
    qb: u32,
    kb: u32,
}

/// The flash kernel's query and key block sizes for heads of d, and its threadgroup memory:
/// the largest blocks that fit in 32 KB.
fn attention_blocks(d: usize) -> Option<(usize, usize, usize)> {
    if d % 8 != 0 || d > 128 {
        return None;
    }
    for (qb, kb) in [(64, 32), (64, 16), (32, 32), (32, 16)] {
        // (the queries, then K and V blocks in the same bytes; scores, probabilities, diagonals)
        let bytes = (qb * d).max(2 * kb * d) * 2 + qb * kb * 4 + qb * kb * 2 + (qb / 8) * 64 * 4 + 2 * qb * 4;
        let bytes = bytes.next_multiple_of(16);
        if bytes <= 32 << 10 {
            return Some((qb, kb, bytes));
        }
    }
    None
}

struct Kernels {
    /// The matrix product for F32, F16, Q8_0 and Q4_1 weights (`gemm_pipelines`).
    gemm: [Retained<Pipeline>; 4],
    attention: Retained<Pipeline>,
    kv_half: Retained<Pipeline>,
    layer_norm: Retained<Pipeline>,
    gelu: Retained<Pipeline>,
    add: Retained<Pipeline>,
    rope: Retained<Pipeline>,
    softmax: Retained<Pipeline>,
    rms: Retained<Pipeline>,
    geglu: Retained<Pipeline>,
    mul_rows: Retained<Pipeline>,
    pool: Retained<Pipeline>,
    merge: Retained<Pipeline>,
    merge_channels: Retained<Pipeline>,
}

/// The GPU encoder of one projector's model.
pub struct VisionEncoder {
    model: Arc<VisionModel>,
    device: Retained<Device>,
    queue: Retained<Queue>,
    k: Kernels,
    patch: GpuLinear,
    layers: Vec<GpuLayer>,
    post_w: Option<Buf>,
    post_b: Option<Buf>,
    merger_in: Option<GpuLinear>,
    /// Muse Glimmer: the adapter's middle layer.
    merger_mid: Option<GpuLinear>,
    merger_out: GpuLinear,
    /// Inkling's pre-block LayerNorm.
    pre_ln: Option<(Buf, Buf)>,
    /// gemma4uv's patch LayerNorms.
    patch_norms: Option<[(Buf, Buf); 3]>,
    /// gemma4v's optional standardisation of the pooled rows.
    std: Option<(Buf, Buf)>,
}

// SAFETY: used from one thread at a time (its owner's); Metal objects do not
// depend on the thread that created them; the model's views are of immutable memory.
unsafe impl Send for VisionEncoder {}

/// The most scores held at once (floats): attention's query blocks are sized to fit.
const MAX_SCORES: usize = 64 << 20;

impl VisionEncoder {
    pub fn new(model: Arc<VisionModel>) -> Result<VisionEncoder> {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Err(fail("no Metal device"));
        };
        let queue = device.newCommandQueue().ok_or_else(|| fail("no command queue"))?;
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(VISION_SOURCE), Some(&MTLCompileOptions::new()))
            .map_err(|e| fail(format!("vision shader compilation failed: {}", describe(&e))))?;
        let pipeline = |name: &str| -> Result<Retained<Pipeline>> {
            let Some(function) = library.newFunctionWithName(&NSString::from_str(name)) else {
                return Err(fail(format!("missing kernel {name}")));
            };
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| fail(format!("pipeline for {name}: {}", describe(&e))))
        };
        let k = Kernels {
            gemm: gemm_pipelines(&device, &library)?,
            attention: {
                // specialised for this model's heads (a placeholder size when the flash kernel does not take them)
                let (qb, kb, _) = attention_blocks(model.config.head_dim()).unwrap_or((32, 16, 0));
                let d = if attention_blocks(model.config.head_dim()).is_some() {
                    model.config.head_dim()
                } else {
                    8
                };
                let constants = MTLFunctionConstantValues::new();
                for (index, value) in [(1usize, d as u32), (2, qb as u32), (3, kb as u32)] {
                    // SAFETY: `value` is a live u32, as the constant's type says; Metal copies it.
                    unsafe {
                        constants.setConstantValue_type_atIndex(
                            NonNull::from(&value).cast::<c_void>(),
                            MTLDataType::UInt,
                            index,
                        )
                    };
                }
                let function = library
                    .newFunctionWithName_constantValues_error(&NSString::from_str("vit_attention"), &constants)
                    .map_err(|e| fail(format!("vit_attention specialisation: {}", describe(&e))))?;
                device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|e| fail(format!("pipeline for vit_attention: {}", describe(&e))))?
            },
            kv_half: pipeline("vit_kv_half")?,
            layer_norm: pipeline("vit_layer_norm")?,
            gelu: pipeline("vit_gelu")?,
            add: pipeline("vit_add")?,
            rope: pipeline("vit_rope")?,
            softmax: pipeline("vit_softmax")?,
            rms: pipeline("vit_rms_norm")?,
            geglu: pipeline("vit_geglu")?,
            mul_rows: pipeline("vit_mul_rows")?,
            pool: pipeline("vit_pool")?,
            merge: pipeline("vit_merge")?,
            merge_channels: pipeline("vit_merge_channels")?,
        };
        let floats = |v: &Floats| copy(&device, v.as_ptr().cast(), v.len() * 4);
        let maybe = |v: &Floats| -> Result<Option<Buf>> { if v.is_empty() { Ok(None) } else { floats(v).map(Some) } };
        let linear = |l: &Linear| -> Result<GpuLinear> {
            let (weight, kind, ldw) = match l.weight {
                Weight::F32(w) => (copy(&device, w.as_ptr().cast(), l.rows * l.cols * 4)?, 0, l.cols),
                Weight::F16(w) => (copy(&device, w.as_ptr(), l.rows * l.cols * 2)?, 1, l.cols),
                Weight::Quant(m) if m.format == WeightFormat::Q8_0 => {
                    (copy(&device, m.bytes.as_ptr(), m.rows * m.row_bytes())?, 2, l.cols / 32)
                }
                Weight::Quant(m) if m.format == WeightFormat::Q4_1 => {
                    (copy(&device, m.bytes.as_ptr(), m.rows * m.row_bytes())?, 3, l.cols / 32)
                }
                Weight::Quant(m) => {
                    return Err(fail(format!(
                        "the GPU encoder takes F32, F16, Q8_0 and Q4_1 weights, not {:?}",
                        m.format
                    )));
                }
            };
            let bias = if l.bias.is_empty() {
                None
            } else {
                Some(floats(&l.bias)?)
            };
            Ok(GpuLinear {
                weight,
                kind,
                ldw: ldw as u32,
                bias,
                rows: l.rows,
                cols: l.cols,
                clamp: l.clamp,
            })
        };
        let opt_linear =
            |l: &Linear| -> Result<Option<GpuLinear>> { if l.is_none() { Ok(None) } else { linear(l).map(Some) } };
        let pair = |w: &Floats, b: &Floats| -> Result<Option<(Buf, Buf)>> {
            if w.is_empty() {
                Ok(None)
            } else {
                Ok(Some((floats(w)?, floats(b)?)))
            }
        };
        if model.config.kind != ProjectorKind::Qwen3VlMerger
            && model.config.layer_count != 0
            && attention_blocks(model.config.head_dim()).is_none()
        {
            return Err(fail(
                "the GPU encoder takes heads of at most 128 (a multiple of 8) for this projector",
            ));
        }
        let mut layers = Vec::with_capacity(model.layers.len());
        for l in &model.layers {
            layers.push(GpuLayer {
                ln1_w: floats(&l.ln1_weight)?,
                ln1_b: maybe(&l.ln1_bias)?,
                qkv: opt_linear(&l.qkv)?,
                q: opt_linear(&l.q)?,
                k: opt_linear(&l.k)?,
                v: opt_linear(&l.v)?,
                q_norm: maybe(&l.q_norm)?,
                k_norm: maybe(&l.k_norm)?,
                out: linear(&l.out)?,
                attn_post: maybe(&l.attn_post_norm)?,
                ffn_post: maybe(&l.ffn_post_norm)?,
                ls1: maybe(&l.ls1)?,
                ls2: maybe(&l.ls2)?,
                ln2_w: floats(&l.ln2_weight)?,
                ln2_b: maybe(&l.ln2_bias)?,
                gate: opt_linear(&l.gate)?,
                up: linear(&l.up)?,
                down: linear(&l.down)?,
            });
        }
        let patch_norms = if model.patch_norms[0].0.is_empty() {
            None
        } else {
            let [a, b, c] = &model.patch_norms;
            Some([
                (floats(&a.0)?, floats(&a.1)?),
                (floats(&b.0)?, floats(&b.1)?),
                (floats(&c.0)?, floats(&c.1)?),
            ])
        };
        Ok(VisionEncoder {
            patch: linear(&model.patch)?,
            post_w: maybe(&model.post_ln_weight)?,
            post_b: maybe(&model.post_ln_bias)?,
            merger_in: opt_linear(&model.merger_in)?,
            merger_mid: opt_linear(&model.merger_mid)?,
            merger_out: linear(&model.merger_out)?,
            pre_ln: pair(&model.pre_ln_weight, &model.pre_ln_bias)?,
            patch_norms,
            std: pair(&model.std_bias, &model.std_scale)?,
            layers,
            model,
            device,
            queue,
            k,
        })
    }

    fn make(&self, bytes: usize) -> Result<Retained<Buffer>> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail(format!("cannot allocate a GPU buffer of {bytes} bytes")))
    }
}

/// `vit_gemm` specialised for each weight kind (`GpuLinear::kind`).
fn gemm_pipelines(device: &Device, library: &ProtocolObject<dyn MTLLibrary>) -> Result<[Retained<Pipeline>; 4]> {
    let gemm = |kind: u32| -> Result<Retained<Pipeline>> {
        let constants = MTLFunctionConstantValues::new();
        // SAFETY: `kind` is a live u32, as the constant's type says; Metal copies it.
        unsafe { constants.setConstantValue_type_atIndex(NonNull::from(&kind).cast::<c_void>(), MTLDataType::UInt, 0) };
        let function = library
            .newFunctionWithName_constantValues_error(&NSString::from_str("vit_gemm"), &constants)
            .map_err(|e| fail(format!("vit_gemm specialisation: {}", describe(&e))))?;
        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| fail(format!("pipeline for vit_gemm: {}", describe(&e))))
    };
    Ok([gemm(0)?, gemm(1)?, gemm(2)?, gemm(3)?])
}

/// c (n x rows, stride ldc) = a (n x l.cols) l^T + bias, with what `then` makes of the
/// operands and results (a clamped projection's input and product clamped), on `gemm`
/// (`gemm_pipelines`).
#[allow(clippy::too_many_arguments)]
fn encode_linear(
    enc: &Encoder,
    gemm: &[Retained<Pipeline>; 4],
    l: &GpuLinear,
    a: At,
    n: usize,
    c: At,
    ldc: usize,
    then: Then,
) {
    // (offsets in elements, of halves for a half operand)
    let a_size = if then.half_in { 2 } else { 4 };
    let c_size = if then.half_out { 2 } else { 4 };
    enc.setComputePipelineState(&gemm[l.kind as usize]);
    set(enc, a.0, a.1 * a_size, 0);
    set(enc, &l.weight, 0, 1);
    set(enc, c.0, c.1 * c_size, 2);
    set(enc, l.bias.as_deref().unwrap_or(&l.weight), 0, 3);
    let mut p = GemmParams::plain(
        n,
        l.rows,
        l.cols,
        l.cols,
        l.ldw as usize,
        ldc,
        l.kind,
        0,
        l.bias.is_some() as u32,
        1.0,
        [0, 0, 0],
    );
    p.act = then.gelu as u32;
    p.accumulate = then.add as u32;
    p.a_half = then.half_in as u32;
    p.c_half = then.half_out as u32;
    if let Some(cl) = l.clamp {
        p.clamp = 1;
        p.in_lo = cl.in_min;
        p.in_hi = cl.in_max;
        p.out_lo = cl.out_min;
        p.out_hi = cl.out_max;
    }
    bytes(enc, &p, 4);
    groups(enc, l.rows.div_ceil(64), n.div_ceil(64), 1, 128);
}

pub(crate) fn copy(device: &Device, ptr: *const u8, bytes: usize) -> Result<Retained<Buffer>> {
    let Some(p) = NonNull::new(ptr.cast_mut().cast::<c_void>()) else {
        return Err(fail("an empty weight"));
    };
    // SAFETY: `bytes` readable at ptr (a tensor of the model, which outlives this call); Metal copies them.
    unsafe { device.newBufferWithBytes_length_options(p, bytes, MTLResourceOptions::StorageModeShared) }
        .ok_or_else(|| fail(format!("cannot allocate a GPU buffer of {bytes} bytes")))
}

pub(crate) fn set(enc: &Encoder, b: &Buffer, offset: usize, index: usize) {
    // SAFETY: the buffers outlive the command buffer (each encode waits for it); offsets are within them.
    unsafe { enc.setBuffer_offset_atIndex(Some(b), offset, index) };
}

pub(crate) fn bytes<T: Copy>(enc: &Encoder, v: &T, index: usize) {
    // SAFETY: `v` readable for its size; Metal copies the bytes.
    unsafe { enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), size_of::<T>(), index) };
}

pub(crate) fn groups(enc: &Encoder, x: usize, y: usize, z: usize, size: usize) {
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: x,
            height: y,
            depth: z,
        },
        MTLSize {
            width: size,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn threads(enc: &Encoder, count: usize) {
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize {
            width: count,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

/// An operand: a buffer and a float offset into it.
#[derive(Clone, Copy)]
struct At<'a>(&'a Buffer, usize);

impl VisionEncoder {
    /// c (n x rows, stride ldc) = a (n x l.cols) l^T + bias (a clamped projection's input and product clamped).
    fn linear(&self, enc: &Encoder, l: &GpuLinear, a: At, n: usize, c: At, ldc: usize) {
        self.linear_then(enc, l, a, n, c, ldc, Then::default());
    }

    /// `linear`, with what becomes of each product: stored, its GELU stored, or added to c.
    #[allow(clippy::too_many_arguments)]
    fn linear_then(&self, enc: &Encoder, l: &GpuLinear, a: At, n: usize, c: At, ldc: usize, then: Then) {
        encode_linear(enc, &self.k.gemm, l, a, n, c, ldc, then);
    }

    fn layer_norm(&self, enc: &Encoder, x: &Buffer, out: &Buffer, w: &Buffer, b: &Buffer, n: usize) {
        let c = &self.model.config;
        enc.setComputePipelineState(&self.k.layer_norm);
        set(enc, x, 0, 0);
        set(enc, out, 0, 1);
        set(enc, w, 0, 2);
        set(enc, b, 0, 3);
        bytes(
            enc,
            &NormParams {
                dim: c.embedding_dim,
                eps: c.eps,
                half_out: 0,
            },
            4,
        );
        groups(enc, n, 1, 1, 256);
    }

    fn gelu(&self, enc: &Encoder, x: &Buffer, count: usize) {
        enc.setComputePipelineState(&self.k.gelu);
        set(enc, x, 0, 0);
        bytes(enc, &(count as u32), 1);
        threads(enc, count);
    }

    fn add(&self, enc: &Encoder, x: &Buffer, y: &Buffer, count: usize) {
        enc.setComputePipelineState(&self.k.add);
        set(enc, x, 0, 0);
        set(enc, y, 0, 1);
        bytes(enc, &(count as u32), 2);
        threads(enc, count);
    }
}

impl VisionEncoder {
    /// Attention for heads the flash kernel does not take: the scores of a block of
    /// queries for every head (grid z), their softmax, then the weighted sums.
    fn attention_by_products(
        &self,
        e: &Encoder,
        qkv: &Buffer,
        scores: &Buffer,
        attended: &Buffer,
        n: usize,
        q_block: usize,
    ) {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let d = c.head_dim();
        let mut q0 = 0;
        while q0 < n {
            let rows = q_block.min(n - q0);
            // scores[h][i][j] = q_i . k_j / sqrt(d)
            e.setComputePipelineState(&self.k.gemm[0]);
            set(e, qkv, q0 * 3 * embd * 4, 0);
            set(e, qkv, embd * 4, 1);
            set(e, scores, 0, 2);
            set(e, qkv, 0, 3);
            let qk = GemmParams::plain(
                rows,
                n,
                d,
                3 * embd,
                3 * embd,
                n,
                0,
                0,
                0,
                1.0 / (d as f32).sqrt(),
                [d, d, rows * n],
            );
            bytes(e, &qk, 4);
            groups(e, n.div_ceil(64), rows.div_ceil(64), heads, 128);
            e.setComputePipelineState(&self.k.softmax);
            set(e, scores, 0, 0);
            bytes(e, &(n as u32), 1);
            groups(e, heads * rows, 1, 1, 256);
            // attended[i][h d + r] = sum_j p[h][i][j] v_j[h d + r]: v read transposed
            e.setComputePipelineState(&self.k.gemm[0]);
            set(e, scores, 0, 0);
            set(e, qkv, 2 * embd * 4, 1);
            set(e, attended, q0 * embd * 4, 2);
            set(e, qkv, 0, 3);
            let pv = GemmParams::plain(rows, d, n, n, 3 * embd, embd, 0, 1, 0, 1.0, [rows * n, d, d]);
            bytes(e, &pv, 4);
            groups(e, d.div_ceil(64), rows.div_ceil(64), heads, 128);
            q0 += rows;
        }
    }
}

impl ImageEncoder for VisionEncoder {
    fn encode(&mut self, pixels: &Pixels) -> Result<Embeddings> {
        match self.model.config.kind {
            ProjectorKind::Qwen3VlMerger => self.encode_qwen(pixels),
            ProjectorKind::Gemma4V | ProjectorKind::Inkling2V => self.encode_vit(pixels),
            ProjectorKind::Gemma4UV => self.encode_uv(pixels),
            ProjectorKind::MuseGlimmer => self.encode_glimmer(pixels),
        }
    }
}

impl VisionEncoder {
    fn encode_qwen(&mut self, pixels: &Pixels) -> Result<Embeddings> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let p = c.patch_size as usize;
        let merge = c.merge as usize;
        let unit = p * merge;
        if pixels.width == 0
            || pixels.height == 0
            || pixels.width % unit != 0
            || pixels.height % unit != 0
            || pixels.data.len() != 3 * pixels.width * pixels.height
        {
            return Err(fail("vision: the image is not a whole number of merged patches"));
        }
        let (px, py) = (pixels.width / p, pixels.height / p);
        let n = px * py;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let d = c.head_dim();
        let ff = c.feed_forward_dim as usize;
        let pairs = d / 2;

        // On the CPU: the patches in merged order, their positions and rotary angles
        // (as the CPU encoder computes them).
        let (patches, positions, angles) = brisk_engine::vision::gather(&model, pixels);
        let patches_b = copy(&self.device, patches.as_ptr().cast(), patches.len() * 4)?;
        let positions_b = copy(&self.device, positions.as_ptr().cast(), positions.len() * 4)?;
        let angles_b = copy(&self.device, angles.as_ptr().cast(), angles.len() * 4)?;

        let hidden = self.make(n * embd * 4)?;
        let normed = self.make(n * embd * 4)?;
        let qkv = self.make(n * 3 * embd * 4)?;
        let attended = self.make(n * embd * 4)?;
        let projected = self.make(n * embd * 4)?;
        let up = self.make(n * ff * 4)?;
        // Queries per block of the attention, so that every head's scores fit.
        let q_block = (MAX_SCORES / (heads * n)).clamp(64, n.max(64)) / 64 * 64;
        let flash = attention_blocks(d).is_some();
        let scores = self.make(if flash { 16 } else { heads * q_block.min(n) * n * 4 })?;
        let k_half = self.make(if flash { n * embd * 2 } else { 16 })?;
        let v_half = self.make(if flash { n * embd * 2 } else { 16 })?;
        let groups_n = n / (merge * merge);
        let merged = c.merged_dim();
        let out_dim = c.output_dim as usize;
        let mid = self.make(groups_n * merged * 4)?;
        let result = self.make(groups_n * out_dim * 4)?;

        let error = autoreleasepool(|_| {
            let cb = self.queue.commandBuffer().ok_or_else(|| fail("no command buffer"))?;
            let enc = cb.computeCommandEncoder().ok_or_else(|| fail("no compute encoder"))?;
            let e = &*enc;
            self.linear(e, &self.patch, At(&patches_b, 0), n, At(&hidden, 0), embd);
            self.add(e, &hidden, &positions_b, n * embd);
            for l in &self.layers {
                let (ln1_b, ln2_b) = (l.ln1_b.as_deref().unwrap(), l.ln2_b.as_deref().unwrap());
                self.layer_norm(e, &hidden, &normed, &l.ln1_w, ln1_b, n);
                self.linear(e, l.qkv.as_ref().unwrap(), At(&normed, 0), n, At(&qkv, 0), 3 * embd);
                e.setComputePipelineState(&self.k.rope);
                set(e, &qkv, 0, 0);
                set(e, &angles_b, 0, 1);
                bytes(
                    e,
                    &RopeParams {
                        n: n as u32,
                        heads: heads as u32,
                        d: d as u32,
                        mode: 0,
                    },
                    2,
                );
                threads(e, n * 2 * heads * pairs);
                if let Some((qb, kb, mem)) = attention_blocks(d) {
                    let ap = AttnParams {
                        n: n as u32,
                        heads: heads as u32,
                        d: d as u32,
                        ld: (3 * embd) as u32,
                        out_ld: embd as u32,
                        scale: 1.0 / (d as f32).sqrt(),
                        qb: qb as u32,
                        kb: kb as u32,
                    };
                    e.setComputePipelineState(&self.k.kv_half);
                    set(e, &qkv, 0, 0);
                    set(e, &k_half, 0, 1);
                    set(e, &v_half, 0, 2);
                    bytes(e, &ap, 3);
                    threads(e, n * embd);
                    e.setComputePipelineState(&self.k.attention);
                    set(e, &qkv, 0, 0);
                    set(e, &attended, 0, 1);
                    bytes(e, &ap, 2);
                    set(e, &k_half, 0, 3);
                    set(e, &v_half, 0, 4);
                    // SAFETY: a length the kernel's carving needs, within the device's limit (32 KB).
                    unsafe { e.setThreadgroupMemoryLength_atIndex(mem, 0) };
                    groups(e, n.div_ceil(qb), heads, 1, qb * 4);
                } else {
                    self.attention_by_products(e, &qkv, &scores, &attended, n, q_block);
                }
                self.linear(e, &l.out, At(&attended, 0), n, At(&projected, 0), embd);
                self.add(e, &hidden, &projected, n * embd);
                self.layer_norm(e, &hidden, &normed, &l.ln2_w, ln2_b, n);
                self.linear(e, &l.up, At(&normed, 0), n, At(&up, 0), ff);
                self.gelu(e, &up, n * ff);
                self.linear(e, &l.down, At(&up, 0), n, At(&projected, 0), embd);
                self.add(e, &hidden, &projected, n * embd);
            }
            let (post_w, post_b) = (self.post_w.as_deref().unwrap(), self.post_b.as_deref().unwrap());
            self.layer_norm(e, &hidden, &normed, post_w, post_b, n);
            self.linear(
                e,
                self.merger_in.as_ref().unwrap(),
                At(&normed, 0),
                groups_n,
                At(&mid, 0),
                merged,
            );
            self.gelu(e, &mid, groups_n * merged);
            self.linear(e, &self.merger_out, At(&mid, 0), groups_n, At(&result, 0), out_dim);
            enc.endEncoding();
            let commit = std::time::Instant::now();
            cb.commit();
            cb.waitUntilCompleted();
            if std::env::var_os("BRISK_GPU_TIME").is_some() {
                eprintln!(
                    "gpu image encode of {n} patches: gpu {:.4} s, commit-to-done {:.4} s",
                    cb.GPUEndTime() - cb.GPUStartTime(),
                    commit.elapsed().as_secs_f64()
                );
            }
            match cb.error() {
                Some(err) => Err(fail(format!("command buffer failed: {}", describe(&err)))),
                None => Ok(()),
            }
        });
        error?;
        let mut data = vec![0.0f32; groups_n * out_dim];
        // SAFETY: the result buffer holds groups_n rows of out_dim floats, written by the finished command buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(result.contents().as_ptr().cast::<f32>(), data.as_mut_ptr(), data.len())
        };
        Ok(Embeddings {
            data,
            width: px / merge,
            height: py / merge,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }
}

impl VisionEncoder {
    /// LayerNorm of n rows of `dim` with an explicit epsilon (`half`: the output as half, its
    /// offset in halves).
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_dim(
        &self,
        enc: &Encoder,
        x: At,
        out: At,
        w: &Buffer,
        b: &Buffer,
        n: usize,
        dim: usize,
        eps: f32,
        half: bool,
    ) {
        enc.setComputePipelineState(&self.k.layer_norm);
        set(enc, x.0, x.1 * 4, 0);
        set(enc, out.0, out.1 * if half { 2 } else { 4 }, 1);
        set(enc, w, 0, 2);
        set(enc, b, 0, 3);
        bytes(
            enc,
            &NormParams {
                dim: dim as u32,
                eps,
                half_out: half as u32,
            },
            4,
        );
        groups(enc, n, 1, 1, 256);
    }

    /// RMS norm of `rows` rows of `dim` from x into out (may be x): row r at
    /// (r / per) * ld + (r % per) * dim floats past the operand's offset.
    #[allow(clippy::too_many_arguments)]
    fn rms(&self, enc: &Encoder, x: At, out: At, w: Option<&Buffer>, rows: usize, dim: usize, per: usize, ld: usize) {
        enc.setComputePipelineState(&self.k.rms);
        set(enc, x.0, x.1 * 4, 0);
        set(enc, w.unwrap_or(x.0), 0, 1);
        bytes(
            enc,
            &RmsParams {
                dim: dim as u32,
                per: per as u32,
                ld: ld as u32,
                has_w: w.is_some() as u32,
                eps: self.model.config.eps,
            },
            2,
        );
        set(enc, out.0, out.1 * 4, 3);
        // a simdgroup for a head's few values, eight for a row
        groups(enc, rows, 1, 1, if dim <= 128 { 32 } else { 256 });
    }

    fn add_at(&self, enc: &Encoder, x: At, y: &Buffer, count: usize) {
        enc.setComputePipelineState(&self.k.add);
        set(enc, x.0, x.1 * 4, 0);
        set(enc, y, 0, 1);
        bytes(enc, &(count as u32), 2);
        threads(enc, count);
    }

    fn mul_rows(&self, enc: &Encoder, x: &Buffer, w: &Buffer, dim: usize, count: usize) {
        enc.setComputePipelineState(&self.k.mul_rows);
        set(enc, x, 0, 0);
        set(enc, w, 0, 1);
        bytes(enc, &[dim as u32, count as u32], 2);
        threads(enc, count);
    }

    /// One block of Gemma 4 (RMS norms, mode 1 rotation, unscaled scores) or Inkling (LayerNorms, mode 2).
    #[allow(clippy::too_many_arguments)]
    /// With `windows` (Muse Glimmer's window layers), attention runs within each
    /// (first row, count) of consecutive rows instead of over all n.
    fn vit_block(
        &self,
        e: &Encoder,
        l: &GpuLayer,
        b: &BlockBuffers,
        n: usize,
        gemma: bool,
        windows: &[(usize, usize)],
    ) {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let d = c.head_dim();
        let ff = c.feed_forward_dim as usize;
        let norm = |w: &Buffer, bias: Option<&Buffer>| {
            if gemma {
                self.rms(e, At(&b.hidden, 0), At(&b.normed, 0), Some(w), n, embd, 1, embd);
            } else {
                // (as half: only products read it, which round it so)
                self.layer_norm_dim(
                    e,
                    At(&b.hidden, 0),
                    At(&b.normed, 0),
                    w,
                    bias.unwrap(),
                    n,
                    embd,
                    c.eps,
                    true,
                );
            }
        };
        // the normed rows' type, for the products that read them
        let ln_out = Then {
            half_in: !gemma,
            ..Then::default()
        };
        norm(&l.ln1_w, l.ln1_b.as_deref());
        for (i, lin) in [&l.q, &l.k, &l.v].into_iter().enumerate() {
            self.linear_then(
                e,
                lin.as_ref().unwrap(),
                At(&b.normed, 0),
                n,
                At(&b.qkv, i * embd),
                3 * embd,
                ln_out,
            );
        }
        if let Some(qn) = &l.q_norm {
            self.rms(e, At(&b.qkv, 0), At(&b.qkv, 0), Some(qn), n * heads, d, heads, 3 * embd);
        }
        if let Some(kn) = &l.k_norm {
            self.rms(
                e,
                At(&b.qkv, embd),
                At(&b.qkv, embd),
                Some(kn),
                n * heads,
                d,
                heads,
                3 * embd,
            );
        }
        e.setComputePipelineState(&self.k.rope);
        set(e, &b.qkv, 0, 0);
        set(e, &b.angles, 0, 1);
        bytes(
            e,
            &RopeParams {
                n: n as u32,
                heads: heads as u32,
                d: d as u32,
                mode: if gemma { 1 } else { 2 },
            },
            2,
        );
        threads(e, n * 2 * heads * (d / 2));
        if gemma {
            self.rms(
                e,
                At(&b.qkv, 2 * embd),
                At(&b.qkv, 2 * embd),
                None,
                n * heads,
                d,
                heads,
                3 * embd,
            );
        }
        let (qb, kb, mem) = attention_blocks(d).expect("checked when the encoder started");
        let ap = AttnParams {
            n: n as u32,
            heads: heads as u32,
            d: d as u32,
            ld: (3 * embd) as u32,
            out_ld: embd as u32,
            scale: if gemma { 1.0 } else { 1.0 / (d as f32).sqrt() },
            qb: qb as u32,
            kb: kb as u32,
        };
        let all = [(0usize, n)];
        for &(first, count) in if windows.is_empty() { &all[..] } else { windows } {
            // (k and v as halves, [head][key][d]: each window's own region of count rows)
            let wp = AttnParams { n: count as u32, ..ap };
            e.setComputePipelineState(&self.k.kv_half);
            set(e, &b.qkv, first * 3 * embd * 4, 0);
            set(e, &b.k_half, first * embd * 2, 1);
            set(e, &b.v_half, first * embd * 2, 2);
            bytes(e, &wp, 3);
            threads(e, count * embd);
            e.setComputePipelineState(&self.k.attention);
            set(e, &b.qkv, first * 3 * embd * 4, 0);
            set(e, &b.attended, first * embd * 4, 1);
            bytes(e, &wp, 2);
            set(e, &b.k_half, first * embd * 2, 3);
            set(e, &b.v_half, first * embd * 2, 4);
            // SAFETY: a length the kernel's carving needs, within the device's limit (32 KB).
            unsafe { e.setThreadgroupMemoryLength_atIndex(mem, 0) };
            groups(e, count.div_ceil(qb), heads, 1, qb * 4);
        }
        if l.ls1.is_none() && l.attn_post.is_none() {
            // the residual added as the product is stored
            self.linear_then(
                e,
                &l.out,
                At(&b.attended, 0),
                n,
                At(&b.hidden, 0),
                embd,
                Then {
                    add: true,
                    ..Then::default()
                },
            );
        } else {
            self.linear(e, &l.out, At(&b.attended, 0), n, At(&b.projected, 0), embd);
            if let Some(s) = &l.ls1 {
                self.mul_rows(e, &b.projected, s, embd, n * embd);
            }
            if let Some(w) = &l.attn_post {
                self.rms(e, At(&b.projected, 0), At(&b.projected, 0), Some(w), n, embd, 1, embd);
            }
            self.add(e, &b.hidden, &b.projected, n * embd);
        }
        norm(&l.ln2_w, l.ln2_b.as_deref());
        if l.gate.is_none() {
            // GELU (exact erf) as the product is stored
            // (as half: the down projection reads it so)
            self.linear_then(
                e,
                &l.up,
                At(&b.normed, 0),
                n,
                At(&b.up, 0),
                ff,
                Then {
                    gelu: true,
                    half_out: true,
                    ..ln_out
                },
            );
        } else {
            self.linear(e, &l.up, At(&b.normed, 0), n, At(&b.up, 0), ff);
        }
        let direct = l.ffn_post.is_none() && l.ls2.is_none();
        if let Some(g) = &l.gate {
            self.linear(e, g, At(&b.normed, 0), n, At(&b.gate, 0), ff);
            e.setComputePipelineState(&self.k.geglu);
            set(e, &b.gate, 0, 0);
            set(e, &b.up, 0, 1);
            bytes(e, &((n * ff) as u32), 2);
            threads(e, n * ff);
            self.linear(e, &l.down, At(&b.gate, 0), n, At(&b.projected, 0), embd);
        } else if direct {
            self.linear_then(
                e,
                &l.down,
                At(&b.up, 0),
                n,
                At(&b.hidden, 0),
                embd,
                Then {
                    add: true,
                    half_in: true,
                    ..Then::default()
                },
            );
            return;
        } else {
            self.linear_then(
                e,
                &l.down,
                At(&b.up, 0),
                n,
                At(&b.projected, 0),
                embd,
                Then {
                    half_in: true,
                    ..Then::default()
                },
            );
        }
        if let Some(w) = &l.ffn_post {
            self.rms(e, At(&b.projected, 0), At(&b.projected, 0), Some(w), n, embd, 1, embd);
        }
        if let Some(s) = &l.ls2 {
            self.mul_rows(e, &b.projected, s, embd, n * embd);
        }
        self.add(e, &b.hidden, &b.projected, n * embd);
    }

    /// Runs one command buffer of `body` and waits for it.
    fn run(&self, n: usize, body: impl FnOnce(&Encoder)) -> Result<()> {
        autoreleasepool(|_| {
            let cb = self.queue.commandBuffer().ok_or_else(|| fail("no command buffer"))?;
            let enc = cb.computeCommandEncoder().ok_or_else(|| fail("no compute encoder"))?;
            body(&enc);
            enc.endEncoding();
            let commit = std::time::Instant::now();
            cb.commit();
            cb.waitUntilCompleted();
            if std::env::var_os("BRISK_GPU_TIME").is_some() {
                eprintln!(
                    "gpu image encode of {n} patches: gpu {:.4} s, commit-to-done {:.4} s",
                    cb.GPUEndTime() - cb.GPUStartTime(),
                    commit.elapsed().as_secs_f64()
                );
            }
            match cb.error() {
                Some(err) => Err(fail(format!("command buffer failed: {}", describe(&err)))),
                None => Ok(()),
            }
        })
    }

    fn read(buffer: &Buffer, count: usize) -> Vec<f32> {
        let mut data = vec![0.0f32; count];
        // SAFETY: the buffer holds `count` floats, written by a finished command buffer.
        unsafe { std::ptr::copy_nonoverlapping(buffer.contents().as_ptr().cast::<f32>(), data.as_mut_ptr(), count) };
        data
    }

    /// gemma4v and inkling2v: the ViT, then Gemma's pooling and projection or Inkling's merge and MLP.
    fn encode_vit(&mut self, pixels: &Pixels) -> Result<Embeddings> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let gemma = c.kind == ProjectorKind::Gemma4V;
        let g: Gathered = if gemma {
            vit::gather_gemma4v(&model, pixels)?
        } else {
            vit::gather_inkling2v(&model, pixels)?
        };
        let (px, py) = (g.px, g.py);
        let n = px * py;
        // Inkling: row 0 the class token.
        let first = if gemma { 0 } else { 1 };
        let rows = n + first;
        let embd = c.embedding_dim as usize;
        let ff = c.feed_forward_dim as usize;
        let patches_b = copy(&self.device, g.patches.as_ptr().cast(), g.patches.len() * 4)?;
        let adds: Vec<Buf> = g
            .adds
            .iter()
            .map(|a| copy(&self.device, a.as_ptr().cast(), a.len() * 4))
            .collect::<Result<_>>()?;
        let b = BlockBuffers {
            hidden: self.make(rows * embd * 4)?,
            normed: self.make(rows * embd * 4)?,
            qkv: self.make(rows * 3 * embd * 4)?,
            attended: self.make(rows * embd * 4)?,
            projected: self.make(rows * embd * 4)?,
            up: self.make(rows * ff * 4)?,
            gate: self.make(if gemma { rows * ff * 4 } else { 16 })?,
            k_half: self.make(rows * embd * 2)?,
            v_half: self.make(rows * embd * 2)?,
            angles: copy(&self.device, g.angles.as_ptr().cast(), g.angles.len() * 4)?,
        };
        let k = c.merge as usize;
        let out_rows = (px / k) * (py / k);
        let out_dim = c.output_dim as usize;
        let (mid_dim, mid) = if gemma {
            (embd, self.make(out_rows * embd * 4)?)
        } else {
            let merged = c.merged_dim();
            (merged, self.make(out_rows * merged * 4)?)
        };
        let hidden2 = self.make(if gemma {
            16
        } else {
            out_rows * self.merger_in.as_ref().map_or(0, |l| l.rows) * 4
        })?;
        let result = self.make(out_rows * out_dim * 4)?;
        let x0 = self.make(if gemma { 16 } else { rows * embd * 4 })?;
        if !gemma {
            // SAFETY: x0 holds rows x embd floats; the class row first.
            unsafe { std::ptr::copy_nonoverlapping(model.class.as_ptr(), x0.contents().as_ptr().cast::<f32>(), embd) };
        }
        self.run(rows, |e| {
            let x = if gemma { &b.hidden } else { &x0 };
            self.linear(e, &self.patch, At(&patches_b, 0), n, At(x, first * embd), embd);
            for a in &adds {
                self.add_at(e, At(x, first * embd), a, n * embd);
            }
            if let Some((w, bias)) = &self.pre_ln {
                self.layer_norm_dim(e, At(&x0, 0), At(&b.hidden, 0), w, bias, rows, embd, c.eps, false);
            }
            for l in &self.layers {
                self.vit_block(e, l, &b, rows, gemma, &[]);
            }
            if gemma {
                e.setComputePipelineState(&self.k.pool);
                set(e, &b.hidden, 0, 0);
                set(e, &mid, 0, 1);
                bytes(
                    e,
                    &PoolParams {
                        px: px as u32,
                        py: py as u32,
                        k: k as u32,
                        dim: embd as u32,
                        scale: (embd as f32).sqrt(),
                        has_std: self.std.is_some() as u32,
                    },
                    2,
                );
                set(e, self.std.as_ref().map_or(&mid, |s| &s.0), 0, 3);
                set(e, self.std.as_ref().map_or(&mid, |s| &s.1), 0, 4);
                threads(e, out_rows * embd);
                self.rms(e, At(&mid, 0), At(&mid, 0), None, out_rows, embd, 1, embd);
                self.linear(e, &self.merger_out, At(&mid, 0), out_rows, At(&result, 0), out_dim);
            } else {
                e.setComputePipelineState(&self.k.merge);
                set(e, &b.hidden, embd * 4, 0);
                set(e, &mid, 0, 1);
                bytes(
                    e,
                    &PoolParams {
                        px: px as u32,
                        py: py as u32,
                        k: k as u32,
                        dim: embd as u32,
                        scale: 1.0,
                        has_std: 0,
                    },
                    2,
                );
                threads(e, out_rows * mid_dim);
                let m_in = self.merger_in.as_ref().unwrap();
                let gelu = Then {
                    gelu: true,
                    ..Then::default()
                };
                self.linear_then(e, m_in, At(&mid, 0), out_rows, At(&hidden2, 0), m_in.rows, gelu);
                self.linear(e, &self.merger_out, At(&hidden2, 0), out_rows, At(&result, 0), out_dim);
            }
        })?;
        Ok(Embeddings {
            data: Self::read(&result, out_rows * out_dim),
            width: px / k,
            height: py / k,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }

    /// muse-glimmer-1.5: the patches and their positions in the window order, the
    /// ViT (window attention but on the global layers), the final LayerNorm, the
    /// channel merge read back in raster order, and the three-layer MLP.
    fn encode_glimmer(&mut self, pixels: &Pixels) -> Result<Embeddings> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let g = vit::gather_muse_glimmer(&model, pixels)?;
        let (px, py) = (g.px, g.py);
        let n = px * py;
        let embd = c.embedding_dim as usize;
        let ff = c.feed_forward_dim as usize;
        // The patches and the positions in the window order (both per token, so the
        // projection and the sum run in that order too); `rows` maps a raster index
        // to its row in it.
        let patch_dim = g.patches.len() / n;
        let mut patches = vec![0.0f32; n * patch_dim];
        let mut positions = vec![0.0f32; n * embd];
        let mut rows = vec![0u32; n];
        for (i, &t) in g.order.iter().enumerate() {
            let t = t as usize;
            patches[i * patch_dim..(i + 1) * patch_dim].copy_from_slice(&g.patches[t * patch_dim..(t + 1) * patch_dim]);
            positions[i * embd..(i + 1) * embd].copy_from_slice(&g.adds[0][t * embd..(t + 1) * embd]);
            rows[t] = i as u32;
        }
        drop(g.patches);
        let patches_b = copy(&self.device, patches.as_ptr().cast(), patches.len() * 4)?;
        let positions_b = copy(&self.device, positions.as_ptr().cast(), positions.len() * 4)?;
        let rows_b = copy(&self.device, rows.as_ptr().cast(), rows.len() * 4)?;
        drop((patches, positions));
        let b = BlockBuffers {
            hidden: self.make(n * embd * 4)?,
            normed: self.make(n * embd * 4)?,
            qkv: self.make(n * 3 * embd * 4)?,
            attended: self.make(n * embd * 4)?,
            projected: self.make(n * embd * 4)?,
            up: self.make(n * ff * 4)?,
            gate: self.make(16)?,
            k_half: self.make(n * embd * 2)?,
            v_half: self.make(n * embd * 2)?,
            angles: copy(&self.device, g.angles.as_ptr().cast(), g.angles.len() * 4)?,
        };
        let k = c.merge as usize;
        let out_rows = (px / k) * (py / k);
        let out_dim = c.output_dim as usize;
        let merged = self.make(out_rows * c.merged_dim() * 4)?;
        let (m_in, m_mid) = match (&self.merger_in, &self.merger_mid) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err(fail("vision: the Muse Glimmer adapter is incomplete")),
        };
        let h0 = self.make(out_rows * m_in.rows * 4)?;
        let h1 = self.make(out_rows * m_mid.rows * 4)?;
        let result = self.make(out_rows * out_dim * 4)?;
        let x0 = self.make(n * embd * 4)?;
        let (pre_w, pre_b) = self
            .pre_ln
            .as_ref()
            .ok_or_else(|| fail("vision: no pre-block LayerNorm"))?;
        let (post_w, post_b) = match (&self.post_w, &self.post_b) {
            (Some(w), Some(bias)) => (w, bias),
            _ => return Err(fail("vision: no final LayerNorm")),
        };
        let layers = self.layers.len();
        self.run(n, |e| {
            self.linear(e, &self.patch, At(&patches_b, 0), n, At(&x0, 0), embd);
            self.add_at(e, At(&x0, 0), &positions_b, n * embd);
            self.layer_norm_dim(e, At(&x0, 0), At(&b.hidden, 0), pre_w, pre_b, n, embd, c.eps, false);
            for (i, l) in self.layers.iter().enumerate() {
                let windows: &[(usize, usize)] = if vit::glimmer_global(i, layers) {
                    &[]
                } else {
                    &g.windows
                };
                self.vit_block(e, l, &b, n, false, windows);
            }
            self.layer_norm_dim(
                e,
                At(&b.hidden, 0),
                At(&b.normed, 0),
                post_w,
                post_b,
                n,
                embd,
                c.eps,
                false,
            );
            e.setComputePipelineState(&self.k.merge_channels);
            set(e, &b.normed, 0, 0);
            set(e, &merged, 0, 1);
            bytes(
                e,
                &PoolParams {
                    px: px as u32,
                    py: py as u32,
                    k: k as u32,
                    dim: embd as u32,
                    scale: 1.0,
                    has_std: 0,
                },
                2,
            );
            set(e, &rows_b, 0, 3);
            threads(e, out_rows * c.merged_dim());
            self.linear_then(
                e,
                m_in,
                At(&merged, 0),
                out_rows,
                At(&h0, 0),
                m_in.rows,
                Then {
                    gelu: true,
                    ..Then::default()
                },
            );
            self.linear_then(
                e,
                m_mid,
                At(&h0, 0),
                out_rows,
                At(&h1, 0),
                m_mid.rows,
                Then {
                    gelu: true,
                    ..Then::default()
                },
            );
            self.linear(e, &self.merger_out, At(&h1, 0), out_rows, At(&result, 0), out_dim);
        })?;
        Ok(Embeddings {
            data: Self::read(&result, out_rows * out_dim),
            width: px / k,
            height: py / k,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }

    /// gemma4uv: normalised patches projected, positions, norms, the projection.
    fn encode_uv(&mut self, pixels: &Pixels) -> Result<Embeddings> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let g = vit::gather_gemma4uv(&model, pixels)?;
        let n = g.px * g.py;
        let embd = c.embedding_dim as usize;
        let patch_dim = self.patch.cols;
        let out_dim = c.output_dim as usize;
        let Some(norms) = &self.patch_norms else {
            return Err(fail("gemma4uv: no patch norms"));
        };
        const LN_EPS: f32 = 1e-5;
        let patches_b = copy(&self.device, g.patches.as_ptr().cast(), g.patches.len() * 4)?;
        let adds: Vec<Buf> = g
            .adds
            .iter()
            .map(|a| copy(&self.device, a.as_ptr().cast(), a.len() * 4))
            .collect::<Result<_>>()?;
        let pn = self.make(n * patch_dim * 4)?;
        let x = self.make(n * embd * 4)?;
        let y = self.make(n * embd * 4)?;
        let result = self.make(n * out_dim * 4)?;
        self.run(n, |e| {
            self.layer_norm_dim(
                e,
                At(&patches_b, 0),
                At(&pn, 0),
                &norms[0].0,
                &norms[0].1,
                n,
                patch_dim,
                LN_EPS,
                false,
            );
            self.linear(e, &self.patch, At(&pn, 0), n, At(&x, 0), embd);
            self.layer_norm_dim(
                e,
                At(&x, 0),
                At(&y, 0),
                &norms[1].0,
                &norms[1].1,
                n,
                embd,
                LN_EPS,
                false,
            );
            for a in &adds {
                self.add_at(e, At(&y, 0), a, n * embd);
            }
            self.layer_norm_dim(
                e,
                At(&y, 0),
                At(&x, 0),
                &norms[2].0,
                &norms[2].1,
                n,
                embd,
                LN_EPS,
                false,
            );
            self.rms(e, At(&x, 0), At(&x, 0), None, n, embd, 1, embd);
            self.linear(e, &self.merger_out, At(&x, 0), n, At(&result, 0), out_dim);
        })?;
        Ok(Embeddings {
            data: Self::read(&result, n * out_dim),
            width: g.px,
            height: g.py,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }
}

/// A ViT block's buffers (rows of the image's tokens).
struct BlockBuffers {
    hidden: Buf,
    normed: Buf,
    qkv: Buf,
    attended: Buf,
    projected: Buf,
    up: Buf,
    gate: Buf,
    k_half: Buf,
    v_half: Buf,
    angles: Buf,
}

#[cfg(test)]
mod tests {
    //! `vit_gemm` against a double-precision reference, for each weight kind and what
    //! `Then` asks of the operands and results, on partial and whole tiles.

    use brisk_kernels::half::{float_to_half, half_to_float};
    use brisk_kernels::{BlockQ4_1, BlockQ8_0, quant};

    use super::*;

    /// A small deterministic generator (splitmix64).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
        }
    }

    /// The value the kernel holds for `v` in its half tiles.
    fn rounded(v: f32) -> f32 {
        half_to_float(float_to_half(v))
    }

    /// erf as the kernel approximates it (Abramowitz and Stegun 7.1.26).
    fn gelu(v: f64) -> f64 {
        let x = (v * std::f64::consts::FRAC_1_SQRT_2).abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        let erf = (1.0 - poly * (-x * x).exp()).copysign(v);
        0.5 * v * (1.0 + erf)
    }

    /// Weights of `kind` (0 F32, 1 F16, 2 Q8_0, 3 Q4_1): their bytes, the values the kernel
    /// multiplies (rounded to half), and the row stride it takes (elements or blocks).
    fn weights(kind: u32, rows: usize, cols: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f32>, usize) {
        let count = rows * cols;
        match kind {
            0 | 1 => {
                let values: Vec<f32> = (0..count).map(|_| rng.uniform(-0.2, 0.2)).collect();
                let bytes = if kind == 0 {
                    values.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    values.iter().flat_map(|&v| float_to_half(v).to_le_bytes()).collect()
                };
                (bytes, values.into_iter().map(rounded).collect(), cols)
            }
            _ => {
                let block_bytes = if kind == 2 {
                    size_of::<BlockQ8_0>()
                } else {
                    size_of::<BlockQ4_1>()
                };
                let mut bytes = vec![0u8; count / 32 * block_bytes];
                for blk in bytes.chunks_exact_mut(block_bytes) {
                    for b in blk.iter_mut() {
                        *b = rng.next() as u8;
                    }
                    // sane scales: random bytes make inf/NaN halves
                    blk[..2].copy_from_slice(&float_to_half(rng.uniform(0.002, 0.01)).to_le_bytes());
                    if kind == 3 {
                        blk[2..4].copy_from_slice(&float_to_half(rng.uniform(-0.08, 0.0)).to_le_bytes());
                    }
                }
                let mut values = vec![0.0f32; count];
                // SAFETY: `bytes` holds `count` values' blocks of the kind, `values` count floats;
                // the blocks have byte alignment 2 at most and a Vec<u8> is at least 8-aligned.
                unsafe {
                    if kind == 2 {
                        quant::dequantize_q8_0(bytes.as_ptr().cast(), values.as_mut_ptr(), count);
                    } else {
                        quant::dequantize_q4_1(bytes.as_ptr().cast(), values.as_mut_ptr(), count);
                    }
                }
                (bytes, values.into_iter().map(rounded).collect(), cols / 32)
            }
        }
    }

    /// Runs one product of n x cols activations by rows x cols weights of `kind` with
    /// `then`, and checks it; `clamp` clamps the input and the product as Gemma 4's do.
    #[allow(clippy::too_many_arguments)]
    fn check(
        device: &Device,
        queue: &Queue,
        gemm: &[Retained<Pipeline>; 4],
        kind: u32,
        n: usize,
        rows: usize,
        cols: usize,
        then: Then,
        clamp: Option<Clamp>,
    ) {
        let what = format!(
            "kind {kind}, {n} x {rows} x {cols}, gelu {} add {} half in {} half out {} clamp {}",
            then.gelu,
            then.add,
            then.half_in,
            then.half_out,
            clamp.is_some()
        );
        let mut rng = Rng((kind as usize * 1009 + n * 31 + rows * 7 + cols) as u64);
        let a: Vec<f32> = (0..n * cols).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let (w_bytes, w, ldw) = weights(kind, rows, cols, &mut rng);
        let bias: Vec<f32> = (0..rows).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let c0: Vec<f32> = (0..n * rows).map(|_| rng.uniform(-1.0, 1.0)).collect();

        let buffer = |bytes: &[u8]| copy(device, bytes.as_ptr(), bytes.len()).unwrap();
        let a_bytes: Vec<u8> = if then.half_in {
            a.iter().flat_map(|&v| float_to_half(v).to_le_bytes()).collect()
        } else {
            a.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let a_b = buffer(&a_bytes);
        let c_b = if then.half_out {
            buffer(&vec![0u8; n * rows * 2])
        } else {
            buffer(&c0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        };
        let l = GpuLinear {
            weight: buffer(&w_bytes),
            kind,
            ldw: ldw as u32,
            bias: Some(buffer(&bias.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())),
            rows,
            cols,
            clamp,
        };
        autoreleasepool(|_| {
            let cb = queue.commandBuffer().unwrap();
            let enc = cb.computeCommandEncoder().unwrap();
            encode_linear(&enc, gemm, &l, At(&a_b, 0), n, At(&c_b, 0), rows, then);
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            assert!(cb.error().is_none(), "{what}: the command buffer failed");
        });
        let got: Vec<f32> = if then.half_out {
            let mut h = vec![0u16; n * rows];
            // SAFETY: the buffer holds n * rows halves, written by the finished command buffer.
            unsafe { std::ptr::copy_nonoverlapping(c_b.contents().as_ptr().cast::<u16>(), h.as_mut_ptr(), h.len()) };
            h.into_iter().map(half_to_float).collect()
        } else {
            VisionEncoder::read(&c_b, n * rows)
        };

        for i in 0..n {
            for r in 0..rows {
                let mut sum = 0.0f64;
                let mut size = 0.0f64; // the products' magnitude, for the tolerance
                for k in 0..cols {
                    let mut x = a[i * cols + k];
                    if let Some(cl) = clamp {
                        x = x.clamp(cl.in_min, cl.in_max);
                    }
                    let p = rounded(x) as f64 * w[r * cols + k] as f64;
                    sum += p;
                    size += p.abs();
                }
                if let Some(cl) = clamp {
                    sum = sum.clamp(cl.out_min as f64, cl.out_max as f64);
                }
                let mut want = sum + bias[r] as f64;
                if then.gelu {
                    want = gelu(want);
                }
                if then.add {
                    want += c0[i * rows + r] as f64;
                }
                // float sums of half products, and the half output's rounding
                let tolerance = 1e-5 * (size + 1.0) + if then.half_out { want.abs() / 1024.0 } else { 0.0 };
                let err = (got[i * rows + r] as f64 - want).abs();
                assert!(
                    err <= tolerance,
                    "{what}: c[{i}][{r}] = {} against {want} (tolerance {tolerance})",
                    got[i * rows + r]
                );
            }
        }
    }

    #[test]
    fn gemm_matches_the_reference() {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let queue = device.newCommandQueue().unwrap();
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(VISION_SOURCE), Some(&MTLCompileOptions::new()))
            .unwrap();
        let gemm = gemm_pipelines(&device, &library).unwrap();
        let none = Then::default();
        let modes = [
            none,
            Then { gelu: true, ..none },
            Then { add: true, ..none },
            Then { half_in: true, ..none },
            Then {
                gelu: true,
                half_out: true,
                ..none
            },
            Then {
                add: true,
                half_in: true,
                ..none
            },
        ];
        for kind in 0..4 {
            // a partial tile both ways, and whole tiles (the vector loads throughout)
            let mut shapes = vec![(70, 72, 96), (128, 128, 64)];
            if kind < 2 {
                shapes.push((9, 20, 40)); // a row shorter than a tile's k: the element loads
            }
            for &(n, rows, cols) in &shapes {
                for &then in &modes {
                    check(&device, &queue, &gemm, kind, n, rows, cols, then, None);
                }
            }
        }
        let clamp = Clamp {
            in_min: -1.0,
            in_max: 1.5,
            out_min: -0.4,
            out_max: 0.6,
        };
        check(&device, &queue, &gemm, 2, 70, 72, 96, none, Some(clamp));
    }
}
