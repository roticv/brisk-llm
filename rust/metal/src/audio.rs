//! An audio encoder on the GPU (`AudioEncoder`): the same computation as
//! `brisk_engine::audio`'s CPU encoder (Gemma 4's gemma4a conformer and
//! gemma4ua's frame projection), in float with the weights as the file has
//! them (F32, F16, or Q8_0 dequantised as the tiles load). The kernels are
//! vision.metal's (the matrix product, RMS norm, add) and
//! `src/metal/audio.metal`'s, compiled together when the encoder starts; the
//! weights are copied into GPU buffers once; each segment is one command
//! buffer. The features (log-mel or raw frames) come from the CPU.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use brisk_engine::Result;
use brisk_engine::audio::{self, AudioKind, AudioModel, Features, MAX_PAST, SOFTCAP};
use brisk_engine::model::Floats;
use brisk_engine::vision::{Embeddings, Linear, Weight};
use brisk_kernels::WeightFormat;
use objc2::rc::{Retained, autoreleasepool};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLibrary, MTLResourceOptions,
};

use crate::vision::{Buf, Buffer, Encoder, GemmParams, GpuLinear, Queue, RmsParams, VISION_SOURCE};
use crate::vision::{bytes, copy, groups, set, threads};
use crate::{Device, Pipeline, describe, fail};

const AUDIO_SOURCE: &str = include_str!("../../../src/metal/audio.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct ColumnParams {
    frames: u32,
    freq: u32,
    channels: u32,
    out_frames: u32,
    out_freq: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScaleParams {
    n: u32,
    embd: u32,
    d: u32,
    qs: f32,
    ks: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LocalParams {
    n: u32,
    heads: u32,
    d: u32,
    embd: u32,
    softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DwParams {
    n: u32,
    embd: u32,
    taps: u32,
}

struct Kernels {
    gemm: [Retained<Pipeline>; 3],
    rms: Retained<Pipeline>,
    add: Retained<Pipeline>,
    columns: Retained<Pipeline>,
    norm_relu: Retained<Pipeline>,
    silu: Retained<Pipeline>,
    add_scaled: Retained<Pipeline>,
    qk_scale: Retained<Pipeline>,
    attention: Retained<Pipeline>,
    glu: Retained<Pipeline>,
    dwconv: Retained<Pipeline>,
}

struct GpuLayer {
    ffn_norm: Buf,
    ffn_up: GpuLinear,
    ffn_down: GpuLinear,
    ffn_post_norm: Buf,
    attn_pre_norm: Buf,
    q: GpuLinear,
    k: GpuLinear,
    v: GpuLinear,
    per_dim_scale: Buf,
    k_rel: GpuLinear,
    out: GpuLinear,
    attn_post_norm: Buf,
    conv_pre_norm: Buf,
    conv_pw1: GpuLinear,
    conv_dw: Buf,
    conv_post_norm: Buf,
    conv_pw2: GpuLinear,
    ffn_norm_1: Buf,
    ffn_up_1: GpuLinear,
    ffn_down_1: GpuLinear,
    ffn_post_norm_1: Buf,
    ln2: Buf,
}

/// The GPU encoder of one projector's audio model.
pub struct AudioEncoder {
    model: Arc<AudioModel>,
    device: Retained<Device>,
    queue: Retained<Queue>,
    k: Kernels,
    conv: Vec<(GpuLinear, Buf)>,
    input_projection: Option<GpuLinear>,
    layers: Vec<GpuLayer>,
    output_projection: Option<GpuLinear>,
    soft_emb_norm: Option<Buf>,
    projection: GpuLinear,
    /// The relative positions' sinusoid rows (distances 0..=MAX_PAST).
    sinusoid: Option<Buf>,
}

// SAFETY: used from one thread at a time (its owner's); Metal objects do not
// depend on the thread that created them; the model's views are of immutable memory.
unsafe impl Send for AudioEncoder {}

/// An operand: a buffer and a float offset into it.
#[derive(Clone, Copy)]
struct At<'a>(&'a Buffer, usize);

fn gpu_linear(device: &Device, l: &Linear) -> Result<GpuLinear> {
    let (weight, kind, ldw) = match l.weight {
        Weight::F32(w) => (copy(device, w.as_ptr().cast(), l.rows * l.cols * 4)?, 0, l.cols),
        Weight::F16(w) => (copy(device, w.as_ptr(), l.rows * l.cols * 2)?, 1, l.cols),
        Weight::Quant(m) if m.format == WeightFormat::Q8_0 => {
            (copy(device, m.bytes.as_ptr(), m.rows * m.row_bytes())?, 2, l.cols / 32)
        }
        Weight::Quant(m) => {
            return Err(fail(format!(
                "the GPU audio encoder takes F32, F16 and Q8_0 weights, not {:?}",
                m.format
            )));
        }
    };
    let bias = if l.bias.is_empty() {
        None
    } else {
        Some(floats(device, &l.bias)?)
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
}

fn floats(device: &Device, v: &Floats) -> Result<Buf> {
    copy(device, v.as_ptr().cast(), v.len() * 4)
}

fn maybe(device: &Device, v: &Floats) -> Result<Option<Buf>> {
    if v.is_empty() {
        Ok(None)
    } else {
        floats(device, v).map(Some)
    }
}

impl AudioEncoder {
    pub fn new(model: Arc<AudioModel>) -> Result<AudioEncoder> {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Err(fail("no Metal device"));
        };
        let queue = device.newCommandQueue().ok_or_else(|| fail("no command queue"))?;
        let source = format!("{VISION_SOURCE}\n{AUDIO_SOURCE}");
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&MTLCompileOptions::new()))
            .map_err(|e| fail(format!("audio shader compilation failed: {}", describe(&e))))?;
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
            rms: pipeline("vit_rms_norm")?,
            add: pipeline("vit_add")?,
            columns: pipeline("aud_columns")?,
            norm_relu: pipeline("aud_norm_relu")?,
            silu: pipeline("aud_silu")?,
            add_scaled: pipeline("aud_add_scaled")?,
            qk_scale: pipeline("aud_qk_scale")?,
            attention: pipeline("aud_attention")?,
            glu: pipeline("aud_glu")?,
            dwconv: pipeline("aud_dwconv")?,
        };
        let c = &model.config;
        let dev = &*device;
        let lin = |l: &Linear| gpu_linear(dev, l);
        let opt_lin = |l: &Linear| -> Result<Option<GpuLinear>> {
            if l.is_none() {
                Ok(None)
            } else {
                gpu_linear(dev, l).map(Some)
            }
        };
        let mut conv = Vec::new();
        let mut layers = Vec::new();
        let mut sinusoid = None;
        if c.kind == AudioKind::Gemma4A {
            let mut channels = 1usize;
            for i in 0..2 {
                let out = c.conv_channels[i] as usize;
                let kernel = Linear {
                    weight: Weight::F32(model.conv[i]),
                    bias: Floats::EMPTY,
                    rows: out,
                    cols: channels * 9,
                    clamp: None,
                };
                conv.push((lin(&kernel)?, floats(dev, &model.conv_norm[i])?));
                channels = out;
            }
            if c.head_dim() > 32 * 32 {
                return Err(fail("the GPU audio encoder takes heads of at most 1024"));
            }
            for l in &model.layers {
                layers.push(GpuLayer {
                    ffn_norm: floats(dev, &l.ffn_norm)?,
                    ffn_up: lin(&l.ffn_up)?,
                    ffn_down: lin(&l.ffn_down)?,
                    ffn_post_norm: floats(dev, &l.ffn_post_norm)?,
                    attn_pre_norm: floats(dev, &l.attn_pre_norm)?,
                    q: lin(&l.q)?,
                    k: lin(&l.k)?,
                    v: lin(&l.v)?,
                    per_dim_scale: floats(dev, &l.per_dim_scale)?,
                    k_rel: lin(&l.k_rel)?,
                    out: lin(&l.out)?,
                    attn_post_norm: floats(dev, &l.attn_post_norm)?,
                    conv_pre_norm: floats(dev, &l.conv_pre_norm)?,
                    conv_pw1: lin(&l.conv_pw1)?,
                    conv_dw: floats(dev, &l.conv_dw)?,
                    conv_post_norm: floats(dev, &l.conv_post_norm)?,
                    conv_pw2: lin(&l.conv_pw2)?,
                    ffn_norm_1: floats(dev, &l.ffn_norm_1)?,
                    ffn_up_1: lin(&l.ffn_up_1)?,
                    ffn_down_1: lin(&l.ffn_down_1)?,
                    ffn_post_norm_1: floats(dev, &l.ffn_post_norm_1)?,
                    ln2: floats(dev, &l.ln2)?,
                });
            }
            let s = audio::position_sinusoid(c.embedding_dim as usize);
            sinusoid = Some(copy(dev, s.as_ptr().cast(), s.len() * 4)?);
        }
        Ok(AudioEncoder {
            input_projection: opt_lin(&model.input_projection)?,
            output_projection: opt_lin(&model.output_projection)?,
            soft_emb_norm: maybe(dev, &model.soft_emb_norm)?,
            projection: lin(&model.projection)?,
            conv,
            layers,
            sinusoid,
            model,
            device,
            queue,
            k,
        })
    }

    fn make(&self, bytes: usize) -> Result<Buf> {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| fail(format!("cannot allocate a GPU buffer of {bytes} bytes")))
    }

    /// c (n x rows, stride ldc) = a (n x l.cols) l^T + bias, clamped as the projection says.
    fn linear(&self, enc: &Encoder, l: &GpuLinear, a: At, n: usize, c: At, ldc: usize) {
        enc.setComputePipelineState(&self.k.gemm[l.kind as usize]);
        set(enc, a.0, a.1 * 4, 0);
        set(enc, &l.weight, 0, 1);
        set(enc, c.0, c.1 * 4, 2);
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

    /// RMS norm of `rows` rows of `dim` from x into out (may be x), times w where given.
    fn rms(&self, enc: &Encoder, x: &Buffer, out: &Buffer, w: Option<&Buffer>, rows: usize, dim: usize) {
        enc.setComputePipelineState(&self.k.rms);
        set(enc, x, 0, 0);
        set(enc, w.unwrap_or(x), 0, 1);
        bytes(
            enc,
            &RmsParams {
                dim: dim as u32,
                per: 1,
                ld: dim as u32,
                has_w: w.is_some() as u32,
                eps: self.model.config.eps,
            },
            2,
        );
        set(enc, out, 0, 3);
        groups(enc, rows, 1, 1, if dim <= 128 { 32 } else { 256 });
    }

    fn elementwise(&self, enc: &Encoder, kernel: &Pipeline, x: &Buffer, count: usize) {
        enc.setComputePipelineState(kernel);
        set(enc, x, 0, 0);
        bytes(enc, &(count as u32), 1);
        threads(enc, count);
    }

    /// x += alpha y.
    fn add_scaled(&self, enc: &Encoder, x: &Buffer, y: &Buffer, count: usize, alpha: f32) {
        if alpha == 1.0 {
            enc.setComputePipelineState(&self.k.add);
            set(enc, x, 0, 0);
            set(enc, y, 0, 1);
            bytes(enc, &(count as u32), 2);
        } else {
            enc.setComputePipelineState(&self.k.add_scaled);
            set(enc, x, 0, 0);
            set(enc, y, 0, 1);
            bytes(enc, &(count as u32), 2);
            bytes(enc, &alpha, 3);
        }
        threads(enc, count);
    }

    fn run(&self, n: usize, body: impl FnOnce(&Encoder)) -> Result<()> {
        autoreleasepool(|_| {
            let cb = self.queue.commandBuffer().ok_or_else(|| fail("no command buffer"))?;
            let enc = cb.computeCommandEncoder().ok_or_else(|| fail("no compute encoder"))?;
            body(&enc);
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if std::env::var_os("BRISK_GPU_TIME").is_some() {
                eprintln!(
                    "gpu audio encode of {n} rows: gpu {:.4} s",
                    cb.GPUEndTime() - cb.GPUStartTime()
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
}

impl audio::AudioEncoder for AudioEncoder {
    fn encode(&mut self, features: &Features) -> Result<Embeddings> {
        let model = Arc::clone(&self.model);
        let c = &model.config;
        let dim = c.feature_dim as usize;
        if features.frames == 0 || features.data.len() != features.frames * dim {
            return Err(fail("audio: the features are not whole frames"));
        }
        let feats = copy(&self.device, features.data.as_ptr().cast(), features.data.len() * 4)?;
        let n = c.rows_for(features.frames);
        let out_dim = c.output_dim as usize;
        let result = self.make(n * out_dim * 4)?;
        match c.kind {
            AudioKind::Gemma4UA => {
                let x = self.make(n * dim * 4)?;
                self.run(n, |e| {
                    self.rms(e, &feats, &x, None, n, dim);
                    self.linear(e, &self.projection, At(&x, 0), n, At(&result, 0), out_dim);
                })?;
            }
            AudioKind::Gemma4A => self.conformer(features.frames, &feats, &result)?,
        }
        Ok(Embeddings {
            data: Self::read(&result, n * out_dim),
            width: n,
            height: 1,
            dim: out_dim,
            bidirectional: false,
        })
    }
}

impl AudioEncoder {
    fn conformer(&self, frames: usize, feats: &Buffer, result: &Buffer) -> Result<()> {
        let c = &self.model.config;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let d = c.head_dim();
        let ff = c.feed_forward_dim as usize;
        let hidden = c.hidden_dim as usize;
        let out_dim = c.output_dim as usize;
        // The subsampling's shapes and buffers.
        let (f0, c0, c1) = (
            c.feature_dim as usize,
            c.conv_channels[0] as usize,
            c.conv_channels[1] as usize,
        );
        let (t1, f1) = (audio::conv_out(frames), audio::conv_out(f0));
        let (t2, f2) = (audio::conv_out(t1), audio::conv_out(f1));
        let n = t2;
        let cols = self.make((t1 * f1 * 9).max(t2 * f2 * c0 * 9) * 4)?;
        let y1 = self.make(t1 * f1 * c0 * 4)?;
        let y2 = self.make(t2 * f2 * c1 * 4)?;
        let x = self.make(n * embd * 4)?;
        let normed = self.make(n * embd * 4)?;
        let qkv = self.make(n * 3 * embd * 4)?;
        let attended = self.make(n * embd * 4)?;
        let projected = self.make(n * embd * 4)?;
        let wide = self.make(n * ff.max(2 * embd) * 4)?;
        let rel = self.make((MAX_PAST + 1) * embd * 4)?;
        let hid = self.make(n * hidden * 4)?;
        let Some(sinusoid) = &self.sinusoid else {
            return Err(fail("gemma4a: no sinusoid"));
        };
        let Some(input_projection) = &self.input_projection else {
            return Err(fail("gemma4a: no input projection"));
        };
        let Some(output_projection) = &self.output_projection else {
            return Err(fail("gemma4a: no output projection"));
        };
        self.run(n, |e| {
            // Subsampling: columns, the convolution as a product, LayerNorm + ReLU over channels.
            let convs = [
                (feats, frames, f0, 1usize, t1, f1, &y1),
                (&*y1, t1, f1, c0, t2, f2, &y2),
            ];
            for (i, (src, fr, fq, ch, to, fo, dst)) in convs.into_iter().enumerate() {
                e.setComputePipelineState(&self.k.columns);
                set(e, src, 0, 0);
                set(e, &cols, 0, 1);
                bytes(
                    e,
                    &ColumnParams {
                        frames: fr as u32,
                        freq: fq as u32,
                        channels: ch as u32,
                        out_frames: to as u32,
                        out_freq: fo as u32,
                    },
                    2,
                );
                threads(e, to * fo * ch * 9);
                let (kernel, norm) = &self.conv[i];
                self.linear(e, kernel, At(&cols, 0), to * fo, At(dst, 0), kernel.rows);
                e.setComputePipelineState(&self.k.norm_relu);
                set(e, dst, 0, 0);
                set(e, norm, 0, 1);
                bytes(e, &(kernel.rows as u32), 2);
                bytes(e, &c.eps, 3);
                groups(e, to * fo, 1, 1, 32);
            }
            self.linear(e, input_projection, At(&y2, 0), n, At(&x, 0), embd);
            // The relative positions' projections are per layer; computed in each.
            for l in &self.layers {
                self.half_mlp(
                    e,
                    &x,
                    &normed,
                    &wide,
                    &projected,
                    n,
                    [&l.ffn_norm, &l.ffn_post_norm],
                    [&l.ffn_up, &l.ffn_down],
                );
                // Attention.
                self.rms(e, &x, &normed, Some(&l.attn_pre_norm), n, embd);
                for (i, p) in [&l.q, &l.k, &l.v].into_iter().enumerate() {
                    self.linear(e, p, At(&normed, 0), n, At(&qkv, i * embd), 3 * embd);
                }
                self.linear(e, &l.k_rel, At(sinusoid, 0), MAX_PAST + 1, At(&rel, 0), embd);
                e.setComputePipelineState(&self.k.qk_scale);
                set(e, &qkv, 0, 0);
                set(e, &l.per_dim_scale, 0, 1);
                bytes(
                    e,
                    &ScaleParams {
                        n: n as u32,
                        embd: embd as u32,
                        d: d as u32,
                        qs: audio::query_scale(d),
                        ks: audio::key_scale(),
                    },
                    2,
                );
                threads(e, n * 2 * embd);
                e.setComputePipelineState(&self.k.attention);
                set(e, &qkv, 0, 0);
                set(e, &rel, 0, 1);
                set(e, &attended, 0, 2);
                bytes(
                    e,
                    &LocalParams {
                        n: n as u32,
                        heads: heads as u32,
                        d: d as u32,
                        embd: embd as u32,
                        softcap: SOFTCAP,
                    },
                    3,
                );
                groups(e, n * heads, 1, 1, 32);
                self.linear(e, &l.out, At(&attended, 0), n, At(&projected, 0), embd);
                self.rms(e, &projected, &projected, Some(&l.attn_post_norm), n, embd);
                self.add_scaled(e, &x, &projected, n * embd, 1.0);
                // The convolution module.
                self.rms(e, &x, &normed, Some(&l.conv_pre_norm), n, embd);
                self.linear(e, &l.conv_pw1, At(&normed, 0), n, At(&wide, 0), 2 * embd);
                e.setComputePipelineState(&self.k.glu);
                set(e, &wide, 0, 0);
                set(e, &normed, 0, 1);
                bytes(e, &[embd as u32, (n * embd) as u32], 2);
                threads(e, n * embd);
                e.setComputePipelineState(&self.k.dwconv);
                set(e, &normed, 0, 0);
                set(e, &l.conv_dw, 0, 1);
                set(e, &attended, 0, 2);
                bytes(
                    e,
                    &DwParams {
                        n: n as u32,
                        embd: embd as u32,
                        taps: c.conv_kernel,
                    },
                    3,
                );
                threads(e, n * embd);
                self.rms(e, &attended, &attended, Some(&l.conv_post_norm), n, embd);
                self.elementwise(e, &self.k.silu, &attended, n * embd);
                self.linear(e, &l.conv_pw2, At(&attended, 0), n, At(&projected, 0), embd);
                self.add_scaled(e, &x, &projected, n * embd, 1.0);
                self.half_mlp(
                    e,
                    &x,
                    &normed,
                    &wide,
                    &projected,
                    n,
                    [&l.ffn_norm_1, &l.ffn_post_norm_1],
                    [&l.ffn_up_1, &l.ffn_down_1],
                );
                self.rms(e, &x, &x, Some(&l.ln2), n, embd);
            }
            self.linear(e, output_projection, At(&x, 0), n, At(&hid, 0), hidden);
            self.rms(e, &hid, &hid, self.soft_emb_norm.as_deref(), n, hidden);
            self.linear(e, &self.projection, At(&hid, 0), n, At(result, 0), out_dim);
        })
    }

    /// x += 0.5 * post(down(silu(up(norm(x))))).
    #[allow(clippy::too_many_arguments)]
    fn half_mlp(
        &self,
        e: &Encoder,
        x: &Buffer,
        normed: &Buffer,
        wide: &Buffer,
        projected: &Buffer,
        n: usize,
        [norm, post]: [&Buffer; 2],
        [up, down]: [&GpuLinear; 2],
    ) {
        let embd = self.model.config.embedding_dim as usize;
        self.rms(e, x, normed, Some(norm), n, embd);
        self.linear(e, up, At(normed, 0), n, At(wide, 0), up.rows);
        self.elementwise(e, &self.k.silu, wide, n * up.rows);
        self.linear(e, down, At(wide, 0), n, At(projected, 0), embd);
        self.rms(e, projected, projected, Some(post), n, embd);
        self.add_scaled(e, x, projected, n * embd, 0.5);
    }
}
