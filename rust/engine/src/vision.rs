//! Vision encoders: an image, preprocessed into normalised pixels, becomes
//! rows in the language model's embedding space, which the sessions take in
//! place of the image's placeholder tokens (`Engine::eval_image`).
//!
//! `qwen3vl_merger` (the projector files of Qwen3.5 and Qwen4, as llama.cpp's
//! tools/mtmd/models/qwen3vl.cpp builds it), here; Gemma 4's `gemma4v` and
//! `gemma4uv` and Inkling 2's `inkling2v` in `crate::vit`. Qwen: 16 x 16 patches, each the sum of the two temporal patch kernels
//! applied to the image (a still image is two identical frames), plus a
//! learned position embedding resized to the patch grid; pre-norm ViT blocks
//! (LayerNorm, attention over every patch with a 2D rotary position: the
//! first half of each head's pairs at the patch's row, the second at its
//! column, GELU MLP); a final LayerNorm; then each 2 x 2 block of patches
//! (four consecutive rows: the patches are ordered block by block) is
//! concatenated and projected by a two-layer GELU MLP. `brisk::projector`
//! loads and validates the weights; this module trusts the shapes.

use std::cell::RefCell;
use std::sync::Arc;

use brisk_kernels::dispatch;
use brisk_kernels::gemm::{self, Rows};
use brisk_kernels::quant;
use brisk_kernels::{BlockQ8_0, BlockQ8_K};

use crate::model::{Bytes, Floats, Matrix};
use crate::pool::ThreadPool;
use crate::{Result, Shared, fail};

/// The projector families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectorKind {
    /// Qwen3-VL's merger (Qwen3.5, Qwen4): GGUF `clip.projector_type` "qwen3vl_merger".
    Qwen3VlMerger,
    /// Gemma 4 E2B/E4B (and the larger ones): a ViT with RMS norms, clamped
    /// projections and 2D rotary positions, 3 x 3 average pooling, a projection.
    Gemma4V,
    /// Gemma 4 12B: no transformer; 48 x 48 patches normalised, projected, with
    /// learned row and column positions, then projected again.
    Gemma4UV,
    /// Inkling 2: a ViT with a class token, learned positions resized to the
    /// patch grid and 2D rotary positions; 2 x 2 patches merged and projected.
    Inkling2V,
    /// Muse Glimmer 1.5: a ViT with learned positions resized to the patch
    /// grid, 2D rotary positions and attention within 32 x 32-patch windows
    /// (all patches on every fourth layer and the last); 2 x 2 patches merged
    /// and projected by a three-layer MLP.
    MuseGlimmer,
}

impl ProjectorKind {
    /// The GGUF name (`clip.vision.projector_type`).
    pub fn name(self) -> &'static str {
        match self {
            ProjectorKind::Qwen3VlMerger => "qwen3vl_merger",
            ProjectorKind::Gemma4V => "gemma4v",
            ProjectorKind::Gemma4UV => "gemma4uv",
            ProjectorKind::Inkling2V => "inkling2v",
            ProjectorKind::MuseGlimmer => "muse-glimmer-1.5",
        }
    }
}

/// A vision encoder's shape (validated by `brisk::projector`).
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub kind: ProjectorKind,
    /// The ViT's width, heads (head_dim = embedding_dim / heads), MLP width and depth.
    pub embedding_dim: u32,
    pub head_count: u32,
    pub feed_forward_dim: u32,
    pub layer_count: u32,
    pub eps: f32,
    /// Pixels per patch side, and patches per merged token side (Qwen and
    /// Inkling concatenate merge x merge patches, Gemma 4 averages them;
    /// gemma4uv's patches are whole tokens: merge 1).
    pub patch_size: u32,
    pub merge: u32,
    /// The output rows' width (the language model's embedding width).
    pub output_dim: u32,
    /// The learned position embedding's grid side (it has side^2 rows; Gemma 4:
    /// the rows of each of its two tables, columns then rows).
    pub position_side: u32,
    /// The 2D rotary base.
    pub rope_base: f32,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        (self.embedding_dim / self.head_count) as usize
    }

    /// The merger's input width: merge^2 patches side by side.
    pub fn merged_dim(&self) -> usize {
        self.embedding_dim as usize * (self.merge * self.merge) as usize
    }

    /// Whether the language model attends among an image's rows in both
    /// directions (llama.cpp's `mtmd_decode_use_non_causal`): gemma4uv, and
    /// gemma4v but for E2B and E4B (outputs of 1536 and 2560), whose images
    /// stay causal.
    pub fn bidirectional(&self) -> bool {
        match self.kind {
            ProjectorKind::Gemma4UV => true,
            ProjectorKind::Gemma4V => !matches!(self.output_dim, 1536 | 2560),
            _ => false,
        }
    }
}

/// A weight matrix of the encoder: `rows` outputs over `cols` inputs.
#[derive(Clone, Copy, Debug)]
pub enum Weight {
    /// Floats, row-major.
    F32(Floats),
    /// Half-precision floats, row-major, used in place (any 2-byte alignment).
    F16(Bytes),
    /// A quantised matrix multiplied with 8-bit activations by the LLM's kernels.
    Quant(Matrix),
}

#[derive(Clone, Copy, Debug)]
pub struct Linear {
    pub weight: Weight,
    pub bias: Floats,
    pub rows: usize,
    pub cols: usize,
    /// Gemma 4's clippable projections: the input clamped to [in_min, in_max]
    /// and the product to [out_min, out_max].
    pub clamp: Option<Clamp>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clamp {
    pub in_min: f32,
    pub in_max: f32,
    pub out_min: f32,
    pub out_max: f32,
}

impl Linear {
    /// No projection (rows 0): a layer part the kind does not have.
    pub const NONE: Linear = Linear {
        weight: Weight::F32(Floats::EMPTY),
        bias: Floats::EMPTY,
        rows: 0,
        cols: 0,
        clamp: None,
    };

    pub fn is_none(&self) -> bool {
        self.rows == 0
    }
}

#[derive(Clone, Debug)]
pub struct VisionLayer {
    /// The norms' weights and (LayerNorm) biases; Gemma 4's are RMS norms (no bias).
    pub ln1_weight: Floats,
    pub ln1_bias: Floats,
    /// q | k | v rows (3 x embedding_dim): Qwen's fused projection; NONE where
    /// the kind has separate `q`, `k`, `v`.
    pub qkv: Linear,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    /// Gemma 4: per-head RMS norms of q and k (head_dim weights each).
    pub q_norm: Floats,
    pub k_norm: Floats,
    pub out: Linear,
    /// Gemma 4: RMS norms of the attention and MLP outputs.
    pub attn_post_norm: Floats,
    pub ffn_post_norm: Floats,
    /// Inkling: per-channel scales of the attention and MLP outputs.
    pub ls1: Floats,
    pub ls2: Floats,
    pub ln2_weight: Floats,
    pub ln2_bias: Floats,
    /// Gemma 4: the gate of a gated GELU MLP (gelu(gate x) * up x); NONE otherwise.
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl VisionLayer {
    /// A layer with only the given parts set (the rest empty or NONE).
    pub fn empty() -> VisionLayer {
        VisionLayer {
            ln1_weight: Floats::EMPTY,
            ln1_bias: Floats::EMPTY,
            qkv: Linear::NONE,
            q: Linear::NONE,
            k: Linear::NONE,
            v: Linear::NONE,
            q_norm: Floats::EMPTY,
            k_norm: Floats::EMPTY,
            out: Linear::NONE,
            attn_post_norm: Floats::EMPTY,
            ffn_post_norm: Floats::EMPTY,
            ls1: Floats::EMPTY,
            ls2: Floats::EMPTY,
            ln2_weight: Floats::EMPTY,
            ln2_bias: Floats::EMPTY,
            gate: Linear::NONE,
            up: Linear::NONE,
            down: Linear::NONE,
        }
    }
}

/// An encoder's weights. The views point into the projector's mapped file or
/// into `owned`; `keep_alive` holds the mapping.
pub struct VisionModel {
    pub config: VisionConfig,
    /// embedding_dim x (3 x patch^2): (channel, row, column) per input; Qwen:
    /// the two temporal kernels summed.
    pub patch: Linear,
    /// position_side^2 x embedding_dim (Gemma 4: 2 x position_side x
    /// embedding_dim, the column table then the row table).
    pub position: Floats,
    /// Inkling: the class token's row (its embedding plus its position).
    pub class: Floats,
    /// Inkling: the LayerNorm before the blocks.
    pub pre_ln_weight: Floats,
    pub pre_ln_bias: Floats,
    /// gemma4uv: the LayerNorms of the raw patches, of their projection, and
    /// after the positions (weight, bias).
    pub patch_norms: [(Floats, Floats); 3],
    /// gemma4v (optional): the pooled rows become (x - std_bias) * std_scale.
    pub std_bias: Floats,
    pub std_scale: Floats,
    pub layers: Vec<VisionLayer>,
    pub post_ln_weight: Floats,
    pub post_ln_bias: Floats,
    /// The projector: Qwen's and Inkling's two-layer GELU MLP over merged
    /// patches; Gemma 4's single projection is `merger_out` (merger_in NONE);
    /// Muse Glimmer's three layers have `merger_mid` between them (NONE otherwise).
    pub merger_in: Linear,
    pub merger_mid: Linear,
    pub merger_out: Linear,
    pub owned: Vec<Box<[f32]>>,
    pub keep_alive: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

// SAFETY: the views are of immutable memory kept alive by the model itself.
unsafe impl Send for VisionModel {}
// SAFETY: as above.
unsafe impl Sync for VisionModel {}

/// Normalised pixels: three planes (R, G, B) of height x width floats, sizes
/// multiples of patch_size x merge.
pub struct Pixels<'a> {
    pub data: &'a [f32],
    pub width: usize,
    pub height: usize,
}

/// An image's embeddings: `rows()` rows of `dim` floats, merged tokens in
/// raster order over a `width` x `height` grid.
#[derive(Clone, Debug, Default)]
pub struct Embeddings {
    pub data: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub dim: usize,
    /// The language model attends among these rows in both directions
    /// (`VisionConfig::bidirectional`).
    pub bidirectional: bool,
}

impl Embeddings {
    pub fn rows(&self) -> usize {
        self.width * self.height
    }
}

thread_local! {
    static SCRATCH: RefCell<(gemm::Scratch, Vec<f32>)> = RefCell::new((gemm::Scratch::default(), Vec::new()));
}

/// Tokens per batch of a quantised multiply (the activations of one batch
/// stay in cache across the row chunks).
const QUANT_BATCH: usize = 256;
/// Rows and batch rows of a float multiply's task.
const FLOAT_ROWS: usize = 64;
const FLOAT_TOKENS: usize = 128;
/// Queries per attention task.
const QUERY_BLOCK: usize = 64;

/// An encoder bound to its model: the CPU's (`CpuEncoder`) or the GPU's (the
/// Metal backend's), made once and used for every image.
pub trait ImageEncoder {
    fn encode(&mut self, pixels: &Pixels) -> Result<Embeddings>;
}

/// The CPU encoder of a model.
pub struct CpuEncoder {
    pub model: Arc<VisionModel>,
    pub encoder: Encoder,
}

impl ImageEncoder for CpuEncoder {
    fn encode(&mut self, pixels: &Pixels) -> Result<Embeddings> {
        self.encoder.encode(&self.model, pixels)
    }
}

/// The CPU encoder: a thread pool and scratch space.
pub struct Encoder {
    pub(crate) pool: ThreadPool,
}

impl Encoder {
    pub fn new(threads: usize) -> Encoder {
        Encoder {
            pool: ThreadPool::new(threads.max(1)),
        }
    }

    /// out (n x l.rows) = x (n x l.cols) l^T + bias.
    pub(crate) fn linear(&self, l: &Linear, x: &[f32], n: usize, out: &mut [f32]) {
        self.linear_to(l, x, n, out, l.rows);
    }

    /// As `linear`, the output rows `ldc` apart; a clamped projection's input
    /// and product clamped (Gemma 4).
    pub(crate) fn linear_to(&self, l: &Linear, x: &[f32], n: usize, out: &mut [f32], ldc: usize) {
        assert!(x.len() >= n * l.cols && ldc >= l.rows && (n == 0 || out.len() >= (n - 1) * ldc + l.rows));
        let clamped: Vec<f32>;
        let x = match l.clamp {
            Some(c) => {
                clamped = x[..n * l.cols].iter().map(|v| v.max(c.in_min).min(c.in_max)).collect();
                &clamped[..]
            }
            None => x,
        };
        let xs = Shared(x.as_ptr().cast_mut());
        let os = Shared::of(out);
        match l.weight {
            Weight::F32(_) | Weight::F16(_) => {
                let rows = match l.weight {
                    Weight::F32(w) => Rows::F32(w.as_ptr(), l.cols),
                    Weight::F16(w) => Rows::F16(w.as_ptr().cast(), l.cols),
                    Weight::Quant(_) => unreachable!(),
                };
                let row_tasks = l.rows.div_ceil(FLOAT_ROWS);
                let token_tasks = n.div_ceil(FLOAT_TOKENS);
                self.pool.run(row_tasks * token_tasks, &|task| {
                    let r0 = (task % row_tasks) * FLOAT_ROWS;
                    let t0 = (task / row_tasks) * FLOAT_TOKENS;
                    let rows_here = FLOAT_ROWS.min(l.rows - r0);
                    let tokens = FLOAT_TOKENS.min(n - t0);
                    let w = match rows {
                        Rows::F32(p, s) => Rows::F32(p.wrapping_add(r0 * s), s),
                        Rows::F16(p, s) => Rows::F16(p.wrapping_add(r0 * s), s),
                    };
                    SCRATCH.with(|s| {
                        let mut s = s.borrow_mut();
                        // SAFETY: the task's rows [r0, r0 + rows_here) of its tokens' outputs; inputs as asserted.
                        unsafe {
                            gemm::gemm(
                                xs.at(t0 * l.cols),
                                l.cols,
                                tokens,
                                w,
                                rows_here,
                                l.cols,
                                os.at(t0 * ldc + r0),
                                ldc,
                                false,
                                &mut s.0,
                            )
                        };
                    });
                });
            }
            // SAFETY: out holds n rows ldc apart (asserted).
            Weight::Quant(m) => unsafe { self.quantized(&m, x, n, os.0, ldc) },
        }
        if let Some(c) = l.clamp {
            let rows = l.rows;
            // SAFETY: task t clamps its own row.
            self.pool.run(n, &|t| unsafe {
                for v in std::slice::from_raw_parts_mut(os.at(t * ldc), rows) {
                    *v = v.max(c.out_min).min(c.out_max);
                }
            });
        }
        if !l.bias.is_empty() {
            let bias = l.bias.as_slice();
            let rows = l.rows;
            // SAFETY: task t adds the bias to its own row.
            self.pool.run(n, &|t| unsafe {
                let row = std::slice::from_raw_parts_mut(os.at(t * ldc), rows);
                for (v, b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            });
        }
    }

    /// A quantised matrix: the activations quantised to 8 bits as the LLM's
    /// passes do, batches of QUANT_BATCH tokens against chunks of rows.
    ///
    /// # Safety
    /// `out` writable for n rows of m.rows floats, `ldc` apart.
    unsafe fn quantized(&self, m: &Matrix, x: &[f32], n: usize, out: *mut f32, ldc: usize) {
        let kernels = dispatch::kernels_for(m.format).expect("a quantised format has kernels");
        let cols = m.cols;
        let blocks = m.format.activation_blocks(cols);
        let q8k = m.format.takes_q8_k();
        let block_bytes = if q8k {
            size_of::<BlockQ8_K>()
        } else {
            size_of::<BlockQ8_0>()
        };
        let batches = n.div_ceil(QUANT_BATCH);
        // The quantised rows, then per batch its prepared form when the kernels want one.
        let mut quantised = vec![0u8; n * blocks * block_bytes + 64];
        let q = Shared(quantised.as_mut_ptr());
        let xs = Shared(x.as_ptr().cast_mut());
        let bits = m.format.activation_bits();
        // SAFETY: task r quantises activation row r into its own blocks.
        self.pool.run(n, &|r| unsafe {
            let dst = q.at(r * blocks * block_bytes);
            if q8k {
                quant::quantize_q8_k(xs.at(r * cols), dst.cast(), cols, bits);
            } else {
                quant::quantize_q8_0(xs.at(r * cols), dst.cast(), cols);
            }
        });
        let mut prepared: Vec<Vec<u8>> = Vec::new();
        if let (Some(prepare), Some(bytes)) = (kernels.prepare, kernels.prepared_bytes) {
            for b in 0..batches {
                let t0 = b * QUANT_BATCH;
                let count = QUANT_BATCH.min(n - t0);
                // SAFETY: the kernel set's own size function and preparation of `count` quantised rows.
                unsafe {
                    let mut buf = vec![0u8; bytes(count, blocks) + 64];
                    prepare(
                        q.at(t0 * blocks * block_bytes).cast(),
                        count,
                        blocks,
                        buf.as_mut_ptr().cast(),
                    );
                    prepared.push(buf);
                }
            }
        }
        let prepared = &prepared;
        let group = 4;
        let chunk = (m.rows / (self.pool.size() * 4)).clamp(group, 64) / group * group;
        let row_tasks = m.rows.div_ceil(chunk);
        let os = Shared(out);
        self.pool.run(row_tasks * batches, &|task| {
            let begin = (task % row_tasks) * chunk;
            let end = m.rows.min(begin + chunk);
            let b = task / row_tasks;
            let t0 = b * QUANT_BATCH;
            let count = QUANT_BATCH.min(n - t0);
            let acts = if prepared.is_empty() {
                q.at(t0 * blocks * block_bytes).cast_const()
            } else {
                prepared[b].as_ptr()
            };
            // SAFETY: rows [begin, end) of the batch's outputs; the matrix's shape was checked at load.
            unsafe {
                if count == 1 && prepared.is_empty() {
                    (kernels.matvec)(
                        m.row(begin).cast(),
                        end - begin,
                        cols,
                        acts.cast(),
                        os.at(t0 * ldc + begin),
                    );
                } else {
                    (kernels.matmul)(
                        m.row(begin).cast(),
                        end - begin,
                        cols,
                        acts.cast(),
                        count,
                        os.at(t0 * ldc + begin),
                        ldc,
                    );
                }
                if m.scale != 1.0 {
                    for t in 0..count {
                        for r in begin..end {
                            *os.at((t0 + t) * ldc + r) *= m.scale;
                        }
                    }
                }
            }
        });
    }

    /// LayerNorm of n rows of dim: (x - mean) / sqrt(var + eps) * w + b.
    pub(crate) fn layer_norm(
        &self,
        x: &[f32],
        n: usize,
        dim: usize,
        w: &Floats,
        b: &Floats,
        eps: f32,
        out: &mut [f32],
    ) {
        let os = Shared::of(out);
        let (w, b) = (w.as_slice(), b.as_slice());
        // SAFETY: task t writes its own row.
        self.pool.run(n, &|t| unsafe {
            let row = &x[t * dim..(t + 1) * dim];
            let mut sum = 0.0f64;
            for &v in row {
                sum += v as f64;
            }
            let mean = (sum / dim as f64) as f32;
            let mut var = 0.0f64;
            for &v in row {
                let d = v - mean;
                var += (d * d) as f64;
            }
            let scale = 1.0 / ((var / dim as f64) as f32 + eps).sqrt();
            let o = std::slice::from_raw_parts_mut(os.at(t * dim), dim);
            for i in 0..dim {
                o[i] = (row[i] - mean) * scale * w[i] + b[i];
            }
        });
    }

    pub(crate) fn gelu(&self, x: &mut [f32]) {
        let n = x.len();
        let xs = Shared::of(x);
        let chunk = 4096;
        // SAFETY: task i its own chunk.
        self.pool.run(n.div_ceil(chunk), &|i| unsafe {
            let begin = i * chunk;
            let s = std::slice::from_raw_parts_mut(xs.at(begin), chunk.min(n - begin));
            for v in s {
                *v = gelu(*v);
            }
        });
    }

    /// Encodes one image: its embeddings, (width / patch / merge) x (height / patch / merge) rows.
    pub fn encode(&self, model: &VisionModel, pixels: &Pixels) -> Result<Embeddings> {
        match model.config.kind {
            ProjectorKind::Qwen3VlMerger => self.encode_qwen(model, pixels),
            ProjectorKind::Gemma4V => self.encode_gemma4v(model, pixels),
            ProjectorKind::Gemma4UV => self.encode_gemma4uv(model, pixels),
            ProjectorKind::Inkling2V => self.encode_inkling2v(model, pixels),
            ProjectorKind::MuseGlimmer => self.encode_muse_glimmer(model, pixels),
        }
    }

    fn encode_qwen(&self, model: &VisionModel, pixels: &Pixels) -> Result<Embeddings> {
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
            return fail("vision: the image is not a whole number of merged patches");
        }
        let (px, py) = (pixels.width / p, pixels.height / p);
        let n = px * py;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let d = c.head_dim();
        let ff = c.feed_forward_dim as usize;

        let (patches, positions, rope) = gather(model, pixels);
        let pairs = d / 2;
        let mut hidden = vec![0.0f32; n * embd];
        self.linear(&model.patch, &patches, n, &mut hidden);
        drop(patches);
        add_rows(&self.pool, &mut hidden, &positions);
        drop(positions);

        let mut normed = vec![0.0f32; n * embd];
        let mut qkv = vec![0.0f32; n * 3 * embd];
        let mut vt = vec![0.0f32; n * embd];
        let mut attended = vec![0.0f32; n * embd];
        let mut projected = vec![0.0f32; n * embd];
        let mut up = vec![0.0f32; n * ff];
        let scale = 1.0f32 / (d as f32).sqrt();
        for layer in &model.layers {
            self.layer_norm(&hidden, n, embd, &layer.ln1_weight, &layer.ln1_bias, c.eps, &mut normed);
            self.linear(&layer.qkv, &normed, n, &mut qkv);
            {
                let qs = Shared::of(&mut qkv);
                let rope = &rope;
                // SAFETY: task t rotates its own q and k heads.
                self.pool.run(n, &|t| unsafe {
                    let row = std::slice::from_raw_parts_mut(qs.at(t * 3 * embd), 2 * embd);
                    let angles = &rope[t * pairs * 2..(t + 1) * pairs * 2];
                    for h in 0..2 * heads {
                        let v = &mut row[h * d..(h + 1) * d];
                        for i in 0..pairs {
                            let (cos, sin) = (angles[2 * i], angles[2 * i + 1]);
                            let (x0, x1) = (v[i], v[i + pairs]);
                            v[i] = x0 * cos - x1 * sin;
                            v[i + pairs] = x0 * sin + x1 * cos;
                        }
                    }
                });
            }
            self.attention(&qkv, n, embd, heads, scale, &mut vt, &mut attended);
            self.linear(&layer.out, &attended, n, &mut projected);
            add_rows(&self.pool, &mut hidden, &projected);
            self.layer_norm(&hidden, n, embd, &layer.ln2_weight, &layer.ln2_bias, c.eps, &mut normed);
            self.linear(&layer.up, &normed, n, &mut up);
            self.gelu(&mut up[..n * ff]);
            self.linear(&layer.down, &up, n, &mut projected);
            add_rows(&self.pool, &mut hidden, &projected);
        }
        drop((qkv, vt, attended, projected, up));
        self.layer_norm(
            &hidden,
            n,
            embd,
            &model.post_ln_weight,
            &model.post_ln_bias,
            c.eps,
            &mut normed,
        );

        // Merge: each group of merge^2 consecutive rows is one row of merged_dim.
        let groups = n / (merge * merge);
        let merged = c.merged_dim();
        let mut mid = vec![0.0f32; groups * merged];
        self.linear(&model.merger_in, &normed, groups, &mut mid);
        self.gelu(&mut mid);
        let out_dim = c.output_dim as usize;
        let mut data = vec![0.0f32; groups * out_dim];
        self.linear(&model.merger_out, &mid, groups, &mut data);
        Ok(Embeddings {
            data,
            width: px / merge,
            height: py / merge,
            dim: out_dim,
            bidirectional: false,
        })
    }

    /// Attention over every row: qkv rows of [q | k | v] (3 x embd wide), heads
    /// of embd / heads, the scores scaled by `scale`; `vt` (n x embd) is scratch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention(
        &self,
        qkv: &[f32],
        n: usize,
        embd: usize,
        heads: usize,
        scale: f32,
        vt: &mut [f32],
        attended: &mut [f32],
    ) {
        let d = embd / heads;
        {
            // V transposed per head: vt[h][j][t], so the weighted sum is a product with rows of it.
            let vs = Shared::of(vt);

            // SAFETY: task (h, j) writes its own row of vt.
            self.pool.run(heads * d, &|hj| unsafe {
                let dst = std::slice::from_raw_parts_mut(vs.at(hj * n), n);
                for (t, v) in dst.iter_mut().enumerate() {
                    *v = qkv[t * 3 * embd + 2 * embd + hj];
                }
            });
        }
        {
            let blocks = n.div_ceil(QUERY_BLOCK);

            let vt = &*vt;
            let att = Shared::of(attended);
            self.pool.run(heads * blocks, &|task| {
                let h = task / blocks;
                let q0 = (task % blocks) * QUERY_BLOCK;
                let rows = QUERY_BLOCK.min(n - q0);
                SCRATCH.with(|s| {
                    let mut s = s.borrow_mut();
                    let (scratch, scores) = &mut *s;
                    scores.resize(rows * n, 0.0);
                    // SAFETY: reads within qkv and vt; writes the task's own rows of attended.
                    unsafe {
                        gemm::gemm(
                            qkv.as_ptr().add(q0 * 3 * embd + h * d),
                            3 * embd,
                            rows,
                            Rows::F32(qkv.as_ptr().add(embd + h * d), 3 * embd),
                            n,
                            d,
                            scores.as_mut_ptr(),
                            n,
                            false,
                            scratch,
                        );
                        for r in 0..rows {
                            let row = &mut scores[r * n..(r + 1) * n];
                            for v in row.iter_mut() {
                                *v *= scale;
                            }
                            softmax(row);
                        }
                        gemm::gemm(
                            scores.as_ptr(),
                            n,
                            rows,
                            Rows::F32(vt.as_ptr().add(h * d * n), n),
                            d,
                            n,
                            att.at(q0 * embd + h * d),
                            embd,
                            false,
                            scratch,
                        );
                    }
                });
            });
        }
    }
}

/// The encoder's inputs, gathered from the pixels: the patches in merged
/// order (block by block of merge x merge, row-major, and row-major within a
/// block), each 3 x patch^2 values (channel, row, column); each patch's learned
/// position (bilinearly resized, corners aligned, to the patch grid); and its
/// rotary angles, (cos, sin) for each of head_dim / 2 pairs: the first half at
/// the patch's row, the second at its column. `pixels` must be whole merged patches.
pub fn gather(model: &VisionModel, pixels: &Pixels) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let c = &model.config;
    let p = c.patch_size as usize;
    let merge = c.merge as usize;
    let (px, py) = (pixels.width / p, pixels.height / p);
    let n = px * py;
    let embd = c.embedding_dim as usize;
    let mut order = Vec::with_capacity(n);
    for by in 0..py / merge {
        for bx in 0..px / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    order.push((bx * merge + dx, by * merge + dy));
                }
            }
        }
    }
    let patch_dim = 3 * p * p;
    let (w, h) = (pixels.width, pixels.height);
    let mut patches = vec![0.0f32; n * patch_dim];
    for (t, &(x0, y0)) in order.iter().enumerate() {
        let row = &mut patches[t * patch_dim..(t + 1) * patch_dim];
        for ch in 0..3 {
            for ky in 0..p {
                let src = &pixels.data[(ch * h + y0 * p + ky) * w + x0 * p..][..p];
                row[(ch * p + ky) * p..][..p].copy_from_slice(src);
            }
        }
    }

    let side = c.position_side as usize;
    let table = model.position.as_slice();
    let scale_of = |out: usize| {
        if out > 1 && side > 1 {
            (out - 1) as f32 / (side - 1) as f32
        } else {
            out as f32 / side as f32
        }
    };
    let (sx, sy) = (scale_of(px), scale_of(py));
    let exact = px == side && py == side;
    let mut positions = vec![0.0f32; n * embd];
    for (t, &(x, y)) in order.iter().enumerate() {
        let out = &mut positions[t * embd..(t + 1) * embd];
        if exact {
            out.copy_from_slice(&table[(y * side + x) * embd..][..embd]);
            continue;
        }
        // as ggml's bilinear interpolate with aligned corners
        let fy = y as f32 / sy;
        let fx = x as f32 / sx;
        let (y0, x0) = (fy.floor() as isize, fx.floor() as isize);
        let clamp = |v: isize| v.clamp(0, side as isize - 1) as usize;
        let (y0c, y1c, x0c, x1c) = (clamp(y0), clamp(y0 + 1), clamp(x0), clamp(x0 + 1));
        let dy = (fy - y0c as f32).clamp(0.0, 1.0);
        let dx = (fx - x0c as f32).clamp(0.0, 1.0);
        let a = &table[(y0c * side + x0c) * embd..][..embd];
        let b = &table[(y0c * side + x1c) * embd..][..embd];
        let cc = &table[(y1c * side + x0c) * embd..][..embd];
        let dd = &table[(y1c * side + x1c) * embd..][..embd];
        for i in 0..embd {
            out[i] =
                a[i] * (1.0 - dx) * (1.0 - dy) + b[i] * dx * (1.0 - dy) + cc[i] * (1.0 - dx) * dy + dd[i] * dx * dy;
        }
    }

    let pairs = c.head_dim() / 2;
    let quarter = pairs / 2;
    let theta_scale = c.rope_base.powf(-2.0f32 / pairs as f32);
    let mut rope = vec![0.0f32; n * pairs * 2];
    for (t, &(x, y)) in order.iter().enumerate() {
        let mut ty = y as f32;
        let mut tx = x as f32;
        // As ggml's vision M-RoPE: both angles advance every pair, the column's
        // restarting where its section begins.
        for i in 0..pairs {
            if i == quarter {
                tx = x as f32;
            }
            let theta = if i < quarter { ty } else { tx };
            rope[(t * pairs + i) * 2] = theta.cos();
            rope[(t * pairs + i) * 2 + 1] = theta.sin();
            ty *= theta_scale;
            tx *= theta_scale;
        }
    }
    (patches, positions, rope)
}

fn add_rows(pool: &ThreadPool, hidden: &mut [f32], add: &[f32]) {
    let n = hidden.len();
    let hs = Shared::of(hidden);
    let chunk = 4096;
    // SAFETY: task i its own chunk.
    pool.run(n.div_ceil(chunk), &|i| unsafe {
        let begin = i * chunk;
        let len = chunk.min(n - begin);
        let h = std::slice::from_raw_parts_mut(hs.at(begin), len);
        for (v, a) in h.iter_mut().zip(&add[begin..begin + len]) {
            *v += a;
        }
    });
}

/// GELU, tanh approximation (ggml's `ggml_gelu`).
#[inline]
pub fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEF_A: f32 = 0.044715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + COEF_A * x * x)).tanh())
}

fn softmax(row: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f64;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v as f64;
    }
    let inv = (1.0 / sum) as f32;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// A small encoder with seeded random weights, for tests (the CPU encoder against a
/// plain reference here; the GPU encoder against the CPU one in brisk-metal's tests).
/// Float weights; with `half`, the projections as F16 (the values rounded to half).
pub fn test_model(half: bool, seed: u64) -> VisionModel {
    struct Gen {
        state: u64,
        half: bool,
        owned: Vec<Box<[f32]>>,
        halves: Vec<Box<[u16]>>,
    }
    impl Gen {
        fn next(&mut self) -> f32 {
            self.state ^= self.state << 13;
            self.state ^= self.state >> 7;
            self.state ^= self.state << 17;
            ((self.state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        }
        fn floats(&mut self, n: usize, scale: f32, offset: f32) -> Floats {
            let v: Box<[f32]> = (0..n).map(|_| self.next() * scale + offset).collect();
            // SAFETY: the box is kept in the model.
            let view = unsafe { Floats::new(v.as_ptr(), v.len()) };
            self.owned.push(v);
            view
        }
        fn linear(&mut self, rows: usize, cols: usize) -> Linear {
            let w = self.floats(rows * cols, 2.0 / (cols as f32).sqrt(), 0.0);
            let weight = if self.half {
                let h: Box<[u16]> = w
                    .as_slice()
                    .iter()
                    .map(|&v| brisk_kernels::half::float_to_half(v))
                    .collect();
                // SAFETY: the box is kept in the model (keep_alive).
                let view = unsafe { Bytes::new(h.as_ptr().cast(), h.len() * 2) };
                self.halves.push(h);
                Weight::F16(view)
            } else {
                Weight::F32(w)
            };
            let bias = self.floats(rows, 0.2, 0.0);
            Linear {
                weight,
                bias,
                rows,
                cols,
                clamp: None,
            }
        }
    }
    let mut g = Gen {
        state: seed | 1,
        half,
        owned: Vec::new(),
        halves: Vec::new(),
    };
    let config = VisionConfig {
        kind: ProjectorKind::Qwen3VlMerger,
        embedding_dim: 16,
        head_count: 2,
        feed_forward_dim: 24,
        layer_count: 2,
        eps: 1e-6,
        patch_size: 2,
        merge: 2,
        output_dim: 8,
        position_side: 3,
        rope_base: 10000.0,
    };
    let embd = 16;
    let patch = g.linear(embd, 12);
    let position = g.floats(9 * embd, 1.0, 0.0);
    let mut layers = Vec::new();
    for _ in 0..2 {
        layers.push(VisionLayer {
            ln1_weight: g.floats(embd, 0.5, 1.0),
            ln1_bias: g.floats(embd, 0.2, 0.0),
            qkv: g.linear(3 * embd, embd),
            out: g.linear(embd, embd),
            ln2_weight: g.floats(embd, 0.5, 1.0),
            ln2_bias: g.floats(embd, 0.2, 0.0),
            up: g.linear(24, embd),
            down: g.linear(embd, 24),
            ..VisionLayer::empty()
        });
    }
    let post_ln_weight = g.floats(embd, 0.5, 1.0);
    let post_ln_bias = g.floats(embd, 0.2, 0.0);
    let merger_in = g.linear(64, 64);
    let merger_out = g.linear(8, 64);
    VisionModel {
        config,
        patch,
        position,
        class: Floats::EMPTY,
        pre_ln_weight: Floats::EMPTY,
        pre_ln_bias: Floats::EMPTY,
        patch_norms: [(Floats::EMPTY, Floats::EMPTY); 3],
        std_bias: Floats::EMPTY,
        std_scale: Floats::EMPTY,
        layers,
        post_ln_weight,
        post_ln_bias,
        merger_in,
        merger_mid: Linear::NONE,
        merger_out,
        owned: g.owned,
        keep_alive: Some(Arc::new(g.halves)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weight(l: &Linear, r: usize, k: usize) -> f64 {
        match l.weight {
            Weight::F32(w) => w.as_slice()[r * l.cols + k] as f64,
            Weight::F16(w) => {
                // SAFETY: rows x cols halves.
                let h = unsafe { w.as_ptr().cast::<u16>().add(r * l.cols + k).read_unaligned() };
                brisk_kernels::half::half_to_float(h) as f64
            }
            Weight::Quant(_) => unreachable!(),
        }
    }

    fn apply(l: &Linear, x: &[f64]) -> Vec<f64> {
        (0..l.rows)
            .map(|r| (0..l.cols).map(|k| weight(l, r, k) * x[k]).sum::<f64>() + l.bias.as_slice()[r] as f64)
            .collect()
    }

    fn norm(x: &[f64], w: &Floats, b: &Floats) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let s = 1.0 / (var + 1e-6).sqrt();
        x.iter()
            .zip(w.as_slice().iter().zip(b.as_slice()))
            .map(|(v, (w, b))| (v - mean) * s * *w as f64 + *b as f64)
            .collect()
    }

    fn gelu64(x: f64) -> f64 {
        0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * x * (1.0 + 0.044715 * x * x)).tanh())
    }

    /// The encoder written out plainly in double, patch by patch in raster order.
    fn reference(m: &VisionModel, px: &[f32], w: usize, h: usize) -> Vec<f64> {
        let c = &m.config;
        let (p, embd, heads, d) = (2usize, 16usize, 2usize, 8usize);
        let (gx, gy) = (w / p, h / p);
        let side = 3usize;
        let table = m.position.as_slice();
        // raster-order patches with their positions
        let mut hs: Vec<Vec<f64>> = Vec::new();
        for y in 0..gy {
            for x in 0..gx {
                let mut v = Vec::new();
                for ch in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            v.push(px[(ch * h + y * p + ky) * w + x * p + kx] as f64);
                        }
                    }
                }
                let mut e = apply(&m.patch, &v);
                let fx = x as f64 * (side - 1) as f64 / (gx - 1) as f64;
                let fy = y as f64 * (side - 1) as f64 / (gy - 1) as f64;
                let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
                let (x1, y1) = ((x0 + 1).min(side - 1), (y0 + 1).min(side - 1));
                let (dx, dy) = (fx - x0 as f64, fy - y0 as f64);
                for i in 0..embd {
                    let t = |yy: usize, xx: usize| table[(yy * side + xx) * embd + i] as f64;
                    e[i] += t(y0, x0) * (1.0 - dx) * (1.0 - dy)
                        + t(y0, x1) * dx * (1.0 - dy)
                        + t(y1, x0) * (1.0 - dx) * dy
                        + t(y1, x1) * dx * dy;
                }
                hs.push(e);
            }
        }
        let n = hs.len();
        let rot = |v: &mut [f64], y: usize, x: usize| {
            for i in 0..d / 2 {
                let (pos, j) = if i < d / 4 { (y, i) } else { (x, i - d / 4) };
                let theta = pos as f64 * 10000f64.powf(-2.0 * j as f64 / (d / 2) as f64);
                let (s, cth) = theta.sin_cos();
                let (a, b) = (v[i], v[i + d / 2]);
                v[i] = a * cth - b * s;
                v[i + d / 2] = a * s + b * cth;
            }
        };
        for l in &m.layers {
            let qkv: Vec<Vec<f64>> = hs
                .iter()
                .map(|e| apply(&l.qkv, &norm(e, &l.ln1_weight, &l.ln1_bias)))
                .collect();
            let mut att = vec![vec![0.0; embd]; n];
            for hh in 0..heads {
                let mut q = Vec::new();
                let mut k = Vec::new();
                for (t, row) in qkv.iter().enumerate() {
                    let (y, x) = (t / gx, t % gx);
                    let mut qv = row[hh * d..(hh + 1) * d].to_vec();
                    let mut kv = row[embd + hh * d..embd + (hh + 1) * d].to_vec();
                    rot(&mut qv, y, x);
                    rot(&mut kv, y, x);
                    q.push(qv);
                    k.push(kv);
                }
                for i in 0..n {
                    let s: Vec<f64> = (0..n)
                        .map(|j| q[i].iter().zip(&k[j]).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt())
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for j in 0..n {
                        for r in 0..d {
                            att[i][hh * d + r] += e[j] / sum * qkv[j][2 * embd + hh * d + r];
                        }
                    }
                }
            }
            for t in 0..n {
                let o = apply(&l.out, &att[t]);
                for i in 0..embd {
                    hs[t][i] += o[i];
                }
                let u: Vec<f64> = apply(&l.up, &norm(&hs[t], &l.ln2_weight, &l.ln2_bias))
                    .into_iter()
                    .map(gelu64)
                    .collect();
                let dn = apply(&l.down, &u);
                for i in 0..embd {
                    hs[t][i] += dn[i];
                }
            }
        }
        let normed: Vec<Vec<f64>> = hs.iter().map(|e| norm(e, &m.post_ln_weight, &m.post_ln_bias)).collect();
        let mut out = Vec::new();
        for by in 0..gy / 2 {
            for bx in 0..gx / 2 {
                let mut cat = Vec::new();
                for dy in 0..2 {
                    for dx in 0..2 {
                        cat.extend_from_slice(&normed[(by * 2 + dy) * gx + bx * 2 + dx]);
                    }
                }
                let mid: Vec<f64> = apply(&m.merger_in, &cat).into_iter().map(gelu64).collect();
                out.extend(apply(&m.merger_out, &mid));
            }
        }
        let _ = c;
        out
    }

    #[test]
    fn cpu_encoder_matches_a_plain_reference() {
        for half in [false, true] {
            let m = test_model(half, 7);
            let (w, h) = (16, 8); // 8 x 4 patches, 4 x 2 merged; the 3 x 3 positions resized
            let mut state = 99u64;
            let px: Vec<f32> = (0..3 * w * h)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
                })
                .collect();
            let want = reference(&m, &px, w, h);
            let pixels = Pixels {
                data: &px,
                width: w,
                height: h,
            };
            for threads in [1, 3] {
                let got = Encoder::new(threads).encode(&m, &pixels).unwrap();
                assert_eq!((got.width, got.height, got.dim), (4, 2, 8));
                for (i, (&g, &r)) in got.data.iter().zip(&want).enumerate() {
                    assert!(
                        (g as f64 - r).abs() < 2e-4 * (1.0 + r.abs()),
                        "half {half} at {i}: {g} vs {r}"
                    );
                }
            }
            // not whole merged patches
            let bad = Pixels {
                data: &px[..3 * 6 * 8],
                width: 6,
                height: 8,
            };
            assert!(Encoder::new(1).encode(&m, &bad).is_err());
        }
    }
}
