//! A vision encoder on the GPU (`VisionEncoder`): the same computation as
//! `brisk_engine::vision`'s CPU encoder, in float with the weights as the
//! file has them (F32, F16, or Q8_0 dequantised as the tiles load), the
//! kernels in `src/metal/vision.metal`. The weights are copied into GPU
//! buffers once, when the encoder starts; each image is one command buffer.
//! The patches (and their positions) are gathered on the CPU.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use brisk_engine::Result;
use brisk_engine::model::Floats;
use brisk_engine::vision::{Embeddings, ImageEncoder, Linear, Pixels, VisionModel, Weight};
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

type Buffer = ProtocolObject<dyn MTLBuffer>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;

const VISION_SOURCE: &str = include_str!("../../../src/metal/vision.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmParams {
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
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeParams {
    n: u32,
    heads: u32,
    d: u32,
}

/// A projection's weights on the GPU.
struct GpuLinear {
    weight: Retained<Buffer>,
    /// 0 F32, 1 F16, 2 Q8_0 (as the kernel takes them).
    kind: u32,
    /// Elements (or Q8_0 blocks) per row.
    ldw: u32,
    bias: Option<Retained<Buffer>>,
    rows: usize,
    cols: usize,
}

struct GpuLayer {
    ln1_w: Retained<Buffer>,
    ln1_b: Retained<Buffer>,
    qkv: GpuLinear,
    out: GpuLinear,
    ln2_w: Retained<Buffer>,
    ln2_b: Retained<Buffer>,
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
        let bytes = qb * d * 2 + d * kb * 2 + kb * d * 2 + qb * kb * 4 + qb * kb * 2 + (qb / 8) * 64 * 4 + 2 * qb * 4;
        let bytes = bytes.next_multiple_of(16);
        if bytes <= 32 << 10 {
            return Some((qb, kb, bytes));
        }
    }
    None
}

struct Kernels {
    /// The matrix product for F32, F16 and Q8_0 weights.
    gemm: [Retained<Pipeline>; 3],
    attention: Retained<Pipeline>,
    kv_half: Retained<Pipeline>,
    layer_norm: Retained<Pipeline>,
    gelu: Retained<Pipeline>,
    add: Retained<Pipeline>,
    rope: Retained<Pipeline>,
    softmax: Retained<Pipeline>,
}

/// The GPU encoder of one projector's model.
pub struct VisionEncoder {
    model: Arc<VisionModel>,
    device: Retained<Device>,
    queue: Retained<Queue>,
    k: Kernels,
    patch: GpuLinear,
    layers: Vec<GpuLayer>,
    post_w: Retained<Buffer>,
    post_b: Retained<Buffer>,
    merger_in: GpuLinear,
    merger_out: GpuLinear,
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
        let gemm = |kind: u32| -> Result<Retained<Pipeline>> {
            let constants = MTLFunctionConstantValues::new();
            // SAFETY: `kind` is a live u32, as the constant's type says; Metal copies it.
            unsafe {
                constants.setConstantValue_type_atIndex(NonNull::from(&kind).cast::<c_void>(), MTLDataType::UInt, 0)
            };
            let function = library
                .newFunctionWithName_constantValues_error(&NSString::from_str("vit_gemm"), &constants)
                .map_err(|e| fail(format!("vit_gemm specialisation: {}", describe(&e))))?;
            device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| fail(format!("pipeline for vit_gemm: {}", describe(&e))))
        };
        let k = Kernels {
            gemm: [gemm(0)?, gemm(1)?, gemm(2)?],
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
        };
        let floats = |v: &Floats| copy(&device, v.as_ptr().cast(), v.len() * 4);
        let linear = |l: &Linear| -> Result<GpuLinear> {
            let (weight, kind, ldw) = match l.weight {
                Weight::F32(w) => (copy(&device, w.as_ptr().cast(), l.rows * l.cols * 4)?, 0, l.cols),
                Weight::F16(w) => (copy(&device, w.as_ptr(), l.rows * l.cols * 2)?, 1, l.cols),
                Weight::Quant(m) if m.format == WeightFormat::Q8_0 => {
                    (copy(&device, m.bytes.as_ptr(), m.rows * m.row_bytes())?, 2, l.cols / 32)
                }
                Weight::Quant(m) => {
                    return Err(fail(format!(
                        "the GPU encoder takes F32, F16 and Q8_0 weights, not {:?}",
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
            })
        };
        let mut layers = Vec::with_capacity(model.layers.len());
        for l in &model.layers {
            layers.push(GpuLayer {
                ln1_w: floats(&l.ln1_weight)?,
                ln1_b: floats(&l.ln1_bias)?,
                qkv: linear(&l.qkv)?,
                out: linear(&l.out)?,
                ln2_w: floats(&l.ln2_weight)?,
                ln2_b: floats(&l.ln2_bias)?,
                up: linear(&l.up)?,
                down: linear(&l.down)?,
            });
        }
        Ok(VisionEncoder {
            patch: linear(&model.patch)?,
            post_w: floats(&model.post_ln_weight)?,
            post_b: floats(&model.post_ln_bias)?,
            merger_in: linear(&model.merger_in)?,
            merger_out: linear(&model.merger_out)?,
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

fn copy(device: &Device, ptr: *const u8, bytes: usize) -> Result<Retained<Buffer>> {
    let Some(p) = NonNull::new(ptr.cast_mut().cast::<c_void>()) else {
        return Err(fail("an empty weight"));
    };
    // SAFETY: `bytes` readable at ptr (a tensor of the model, which outlives this call); Metal copies them.
    unsafe { device.newBufferWithBytes_length_options(p, bytes, MTLResourceOptions::StorageModeShared) }
        .ok_or_else(|| fail(format!("cannot allocate a GPU buffer of {bytes} bytes")))
}

fn set(enc: &Encoder, b: &Buffer, offset: usize, index: usize) {
    // SAFETY: the buffers outlive the command buffer (each encode waits for it); offsets are within them.
    unsafe { enc.setBuffer_offset_atIndex(Some(b), offset, index) };
}

fn bytes<T: Copy>(enc: &Encoder, v: &T, index: usize) {
    // SAFETY: `v` readable for its size; Metal copies the bytes.
    unsafe { enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), size_of::<T>(), index) };
}

fn groups(enc: &Encoder, x: usize, y: usize, z: usize, size: usize) {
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

fn threads(enc: &Encoder, count: usize) {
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
    /// c (n x rows, stride ldc) = a (n x l.cols) l^T + bias.
    fn linear(&self, enc: &Encoder, l: &GpuLinear, a: At, n: usize, c: At, ldc: usize) {
        enc.setComputePipelineState(&self.k.gemm[l.kind as usize]);
        set(enc, a.0, a.1 * 4, 0);
        set(enc, &l.weight, 0, 1);
        set(enc, c.0, c.1 * 4, 2);
        set(enc, l.bias.as_deref().unwrap_or(&l.weight), 0, 3);
        let p = GemmParams {
            n: n as u32,
            rows: l.rows as u32,
            k: l.cols as u32,
            lda: l.cols as u32,
            ldw: l.ldw,
            ldc: ldc as u32,
            w_kind: l.kind,
            w_transposed: 0,
            has_bias: l.bias.is_some() as u32,
            accumulate: 0,
            alpha: 1.0,
            batch_a: 0,
            batch_w: 0,
            batch_c: 0,
        };
        bytes(enc, &p, 4);
        groups(enc, l.rows.div_ceil(64), n.div_ceil(64), 1, 128);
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
            let qk = GemmParams {
                n: rows as u32,
                rows: n as u32,
                k: d as u32,
                lda: (3 * embd) as u32,
                ldw: (3 * embd) as u32,
                ldc: n as u32,
                w_kind: 0,
                w_transposed: 0,
                has_bias: 0,
                accumulate: 0,
                alpha: 1.0 / (d as f32).sqrt(),
                batch_a: d as u32,
                batch_w: d as u32,
                batch_c: (rows * n) as u32,
            };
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
            let pv = GemmParams {
                n: rows as u32,
                rows: d as u32,
                k: n as u32,
                lda: n as u32,
                ldw: (3 * embd) as u32,
                ldc: embd as u32,
                w_kind: 0,
                w_transposed: 1,
                has_bias: 0,
                accumulate: 0,
                alpha: 1.0,
                batch_a: (rows * n) as u32,
                batch_w: d as u32,
                batch_c: d as u32,
            };
            bytes(e, &pv, 4);
            groups(e, d.div_ceil(64), rows.div_ceil(64), heads, 128);
            q0 += rows;
        }
    }
}

impl ImageEncoder for VisionEncoder {
    fn encode(&mut self, pixels: &Pixels) -> Result<Embeddings> {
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
                self.layer_norm(e, &hidden, &normed, &l.ln1_w, &l.ln1_b, n);
                self.linear(e, &l.qkv, At(&normed, 0), n, At(&qkv, 0), 3 * embd);
                e.setComputePipelineState(&self.k.rope);
                set(e, &qkv, 0, 0);
                set(e, &angles_b, 0, 1);
                bytes(
                    e,
                    &RopeParams {
                        n: n as u32,
                        heads: heads as u32,
                        d: d as u32,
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
                self.layer_norm(e, &hidden, &normed, &l.ln2_w, &l.ln2_b, n);
                self.linear(e, &l.up, At(&normed, 0), n, At(&up, 0), ff);
                self.gelu(e, &up, n * ff);
                self.linear(e, &l.down, At(&up, 0), n, At(&projected, 0), embd);
                self.add(e, &hidden, &projected, n * embd);
            }
            self.layer_norm(e, &hidden, &normed, &self.post_w, &self.post_b, n);
            self.linear(e, &self.merger_in, At(&normed, 0), groups_n, At(&mid, 0), merged);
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
        })
    }
}
