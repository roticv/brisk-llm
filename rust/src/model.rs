//! Loading a model: its configuration (`model_config`, from the file's
//! metadata, validated), then every tensor the configuration implies, each
//! checked against the shape it must have before the engine
//! (`brisk_engine`) sees it. Float32 and quantised tensors are used in place
//! from the mapped files; 16-bit float tensors are widened into memory the
//! model owns; with `repack`, quantised matrices are rearranged at load for
//! the CPU kernels where that helps (the Metal backend wants them as in the
//! file).
//!
//! The files are untrusted: sizes here are computed with overflow checks
//! (this crate's release profile), and every view the model holds lies inside
//! a tensor the parser bounded.

use std::collections::HashMap;
use std::sync::Arc;

use brisk_engine::model::{AlignedBytes, Bytes, Floats, HcMixer, Layer, Matrix, Model};
use brisk_kernels::{
    BLOCK_SIZE, BlockQ4_0, BlockQ4_0x4, BlockQ4_K, BlockQ4_Kx4, BlockQ5_0, BlockQ5_0x4, BlockQ6_K, BlockQ6_Kx4,
    BlockTQ2_0, BlockTQ2_0x4, BlockTQ2_0x16, SUPER_BLOCK_SIZE, WeightFormat, dispatch, half, quant,
};

use crate::gguf::{Gguf, Tensor, tensor_type_name};
use crate::model_config::{self, Architecture, ModelConfig, Options};
use crate::model_files::ModelFiles;

type Result<T> = std::result::Result<T, String>;

fn fail<T>(what: impl AsRef<str>) -> Result<T> {
    Err(format!("model: {}", what.as_ref()))
}

/// The configuration alone, before any weight is loaded (for the memory
/// estimate). BRISK_QSA_BUDGET (testing) sets a smaller sparse-attention
/// budget, so the sparse selection engages within a short text.
pub fn parse_config(file: &Gguf) -> Result<ModelConfig> {
    let qsa_budget = std::env::var_os("BRISK_QSA_BUDGET").map(|v| {
        use std::os::unix::ffi::OsStrExt;
        let mut bytes = v.as_bytes().to_vec();
        bytes.push(0);
        // SAFETY: a NUL-terminated string; strtoul as the C++ parsed it (truncated to 32 bits).
        unsafe { libc::strtoul(bytes.as_ptr().cast(), std::ptr::null_mut(), 10) as u32 }
    });
    model_config::parse_file(file, Options { qsa_budget })
}

/// The quantised format a tensor type loads as, if any.
fn weight_format(kind: u32) -> Option<WeightFormat> {
    Some(match kind {
        2 => WeightFormat::Q4_0,
        3 => WeightFormat::Q4_1,
        6 => WeightFormat::Q5_0,
        8 => WeightFormat::Q8_0,
        12 => WeightFormat::Q4_K,
        13 => WeightFormat::Q5_K,
        14 => WeightFormat::Q6_K,
        35 => WeightFormat::TQ2_0,
        40 => WeightFormat::NVFP4,
        _ => return None,
    })
}

const F32: u32 = 0;
const F16: u32 = 1;
const BF16: u32 = 30;
const IQ4_NL: u32 = 20;

struct Loader<'f> {
    file: &'f Gguf<'f>,
    repack: bool,
    owned_floats: Vec<Box<[f32]>>,
    owned_bytes: Vec<AlignedBytes>,
    /// Widened tensors by name: widened once, however many row ranges are loaded.
    widened: HashMap<String, Floats>,
}

impl<'f> Loader<'f> {
    fn tensor(&self, name: &str) -> Result<&'f Tensor<'f>> {
        match self.file.tensor(name) {
            Some(t) => Ok(t),
            None => fail(format!("missing tensor '{name}'")),
        }
    }

    fn own_floats(&mut self, values: Box<[f32]>) -> Floats {
        // SAFETY: the box is kept in the model and never moves its contents.
        let view = unsafe { Floats::new(values.as_ptr(), values.len()) };
        self.owned_floats.push(values);
        view
    }

    /// A float vector, used in place (F32) or widened (F16, BF16).
    fn load(&mut self, name: &str, expected: usize) -> Result<Floats> {
        let info = self.tensor(name)?;
        if info.n_elements() != expected as u64 {
            return fail(format!("tensor '{name}' has an unexpected size"));
        }
        let bytes = info.data;
        match info.kind {
            F32 => {
                if bytes.as_ptr() as usize % align_of::<f32>() == 0 {
                    // SAFETY: the parser bounded the tensor's bytes (expected floats) inside
                    // the mapping, which the model keeps alive; aligned as checked.
                    return Ok(unsafe { Floats::new(bytes.as_ptr().cast(), expected) });
                }
                let copy: Box<[f32]> = bytes[..expected * 4]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(self.own_floats(copy))
            }
            F16 | BF16 => {
                if let Some(&view) = self.widened.get(name) {
                    return Ok(view);
                }
                let mut out = vec![0.0f32; expected].into_boxed_slice();
                // SAFETY: the tensor holds `expected` 16-bit values; `out` as many floats.
                unsafe {
                    if info.kind == BF16 {
                        half::widen_bf16(bytes.as_ptr(), out.as_mut_ptr(), expected);
                    } else {
                        half::widen_f16(bytes.as_ptr(), out.as_mut_ptr(), expected);
                    }
                }
                let view = self.own_floats(out);
                self.widened.insert(name.to_string(), view);
                Ok(view)
            }
            kind => fail(format!(
                "tensor '{name}' has type {}; only F32, F16 and BF16 are supported for this tensor",
                tensor_type_name(kind)
            )),
        }
    }

    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
        self.matrix_rows(name, 0, rows, rows, cols)
    }

    /// Rows [row0, row0 + rows) of a tensor of total_rows rows (a fused QKV or gate/up tensor).
    fn matrix_rows(&mut self, name: &str, row0: usize, rows: usize, total_rows: usize, cols: usize) -> Result<Matrix> {
        // GGUF lists the innermost dimension first, so a rows x cols matrix is stored as {cols, rows}.
        let info = self.tensor(name)?;
        if info.dims.len() != 2
            || info.dims[0] != cols as u64
            || info.dims[1] != total_rows as u64
            || row0 + rows > total_rows
        {
            return fail(format!("tensor '{name}' has an unexpected shape"));
        }
        let mut m = Matrix {
            rows,
            cols,
            ..Matrix::default()
        };
        let Some(format) = weight_format(info.kind) else {
            if info.kind == BF16 {
                // Used in place, widened as the kernels read it (half the bytes of floats).
                if info.data.len() != total_rows * cols * 2 {
                    return fail(format!("tensor '{name}' has unexpected data"));
                }
                let data = &info.data[row0 * cols * 2..(row0 + rows) * cols * 2];
                // SAFETY: inside the tensor's bytes, in the mapping the model keeps alive.
                m.bf16 = unsafe { Bytes::new(data.as_ptr(), data.len()) };
                return Ok(m);
            }
            let all = self.load(name, total_rows * cols)?;
            m.f32 = all.sub(row0 * cols, rows * cols);
            return Ok(m);
        };
        m.format = format;
        if cols % format.block_elements() != 0 {
            return fail(format!(
                "tensor '{name}' row length is not a multiple of its block size"
            ));
        }
        let row_bytes = m.row_bytes();
        if info.data.len() != total_rows * row_bytes || info.data.as_ptr() as usize % 4 != 0 {
            return fail(format!("tensor '{name}' has unexpected quantised data"));
        }
        let data = &info.data[row0 * row_bytes..(row0 + rows) * row_bytes];
        // SAFETY: inside the tensor's bytes, in the mapping the model keeps alive.
        m.bytes = unsafe { Bytes::new(data.as_ptr(), data.len()) };
        if let Some(scales) = self.weight_scales(name, 1, format)? {
            m.scale = scales[0];
        }
        let grouped = self.repack && dispatch::prefers_q4_0x4();
        let src = data.as_ptr();
        // Interleave rows into the CPU kernels' grouped layouts (or, without
        // i8mm, the lookup-table kernel's 16-row groups for ternary weights).
        let packed = match format {
            WeightFormat::Q4_0 if rows % 4 == 0 && grouped => {
                let blocks = cols / BLOCK_SIZE;
                Some(self.pack(
                    rows / 4 * blocks * size_of::<BlockQ4_0x4>(),
                    WeightFormat::Q4_0x4,
                    |out| unsafe { quant::repack_q4_0x4(src.cast::<BlockQ4_0>(), rows, blocks, out.cast()) },
                ))
            }
            WeightFormat::Q5_0 if rows % 4 == 0 && grouped => {
                let blocks = cols / BLOCK_SIZE;
                Some(self.pack(
                    rows / 4 * blocks * size_of::<BlockQ5_0x4>(),
                    WeightFormat::Q5_0x4,
                    |out| unsafe { quant::repack_q5_0x4(src.cast::<BlockQ5_0>(), rows, blocks, out.cast()) },
                ))
            }
            WeightFormat::TQ2_0 if rows % 16 == 0 && self.repack && !dispatch::prefers_q4_0x4() => {
                let blocks = cols / SUPER_BLOCK_SIZE;
                Some(self.pack(
                    rows / 16 * blocks * size_of::<BlockTQ2_0x16>(),
                    WeightFormat::TQ2_0x16,
                    |out| unsafe { quant::repack_tq2_0x16(src.cast::<BlockTQ2_0>(), rows, blocks, out.cast()) },
                ))
            }
            WeightFormat::TQ2_0 if rows % 4 == 0 && grouped => {
                let blocks = cols / SUPER_BLOCK_SIZE;
                Some(self.pack(
                    rows / 4 * blocks * size_of::<BlockTQ2_0x4>(),
                    WeightFormat::TQ2_0x4,
                    |out| unsafe { quant::repack_tq2_0x4(src.cast::<BlockTQ2_0>(), rows, blocks, out.cast()) },
                ))
            }
            WeightFormat::Q4_K if rows % 4 == 0 && grouped => {
                let blocks = cols / SUPER_BLOCK_SIZE;
                Some(self.pack(
                    rows / 4 * blocks * size_of::<BlockQ4_Kx4>(),
                    WeightFormat::Q4_Kx4,
                    |out| unsafe { quant::repack_q4_kx4(src.cast::<BlockQ4_K>(), rows, blocks, out.cast()) },
                ))
            }
            WeightFormat::Q6_K if rows % 4 == 0 && grouped => {
                let blocks = cols / SUPER_BLOCK_SIZE;
                Some(self.pack(
                    rows / 4 * blocks * size_of::<BlockQ6_Kx4>(),
                    WeightFormat::Q6_Kx4,
                    |out| unsafe { quant::repack_q6_kx4(src.cast::<BlockQ6_K>(), rows, blocks, out.cast()) },
                ))
            }
            _ => None,
        };
        if let Some((format, bytes)) = packed {
            m.format = format;
            m.bytes = bytes;
        }
        Ok(m)
    }

    /// A repacked copy of `len` bytes, written by `fill`, kept in the model.
    fn pack(&mut self, len: usize, format: WeightFormat, fill: impl FnOnce(*mut u8)) -> (WeightFormat, Bytes) {
        let mut packed = AlignedBytes::zeroed(len);
        fill(packed.as_mut_ptr());
        // SAFETY: the buffer is kept in the model; its heap block does not move.
        let view = unsafe { Bytes::new(packed.as_ptr(), len) };
        self.owned_bytes.push(packed);
        (format, view)
    }

    /// Qwen4: a hyper-connection mixer.
    fn mixer(&mut self, c: &ModelConfig, prefix: &str, inject: bool) -> Result<HcMixer> {
        let residual = c.residual_dim() as usize;
        let (rank, count) = (c.hc_rank as usize, c.hc_count as usize);
        let mut m = HcMixer {
            norm: self.load(&format!("{prefix}norm.weight"), residual)?,
            ..HcMixer::default()
        };
        let fused = format!("{prefix}down_inject.weight");
        if inject && self.file.tensor(&fused).is_some() {
            // One tensor: the hc_rank low-rank rows, then the hc_count inject rows.
            let total = rank + count;
            m.down = self.matrix_rows(&fused, 0, rank, total, residual)?;
            m.inject = self.matrix_rows(&fused, rank, count, total, residual)?;
        } else {
            m.down = self.matrix(&format!("{prefix}down.weight"), rank, residual)?;
            if inject {
                m.inject = self.matrix(&format!("{prefix}inject.weight"), count, residual)?;
            }
        }
        m.up = self.matrix(&format!("{prefix}up.weight"), residual, rank)?;
        Ok(m)
    }

    /// A weight's scale tensor (`<name>.scale`: one value, or one per expert),
    /// applied to its products as ggml does; required for NVFP4, as in ggml.
    fn weight_scales(&mut self, name: &str, count: usize, format: WeightFormat) -> Result<Option<Vec<f32>>> {
        let scale_name = format!("{}.scale", name.strip_suffix(".weight").unwrap_or(name));
        let Some(info) = self.file.tensor(&scale_name) else {
            if format == WeightFormat::NVFP4 {
                return fail(format!(
                    "tensor '{name}' of type NVFP4 requires a weight scale, but '{scale_name}' is missing"
                ));
            }
            return Ok(None);
        };
        if info.kind != F32 || info.n_elements() != count as u64 {
            return fail(format!("tensor '{scale_name}' is not float32 with {count} values"));
        }
        let values = self.load(&scale_name, count)?.as_slice().to_vec();
        if values.iter().any(|v| !v.is_finite()) {
            return fail(format!("tensor '{scale_name}' holds a scale that is not finite"));
        }
        Ok(Some(values))
    }

    /// Expert `count` slices of a [count][rows][cols] tensor, used in place:
    /// the experts are most of the file, and a copy would hold them in memory
    /// rather than in the page cache.
    fn experts(&mut self, name: &str, count: usize, rows: usize, cols: usize) -> Result<Vec<Matrix>> {
        let info = self.tensor(name)?;
        if info.dims.len() != 3
            || info.dims[0] != cols as u64
            || info.dims[1] != rows as u64
            || info.dims[2] != count as u64
        {
            return fail(format!("tensor '{name}' has an unexpected shape"));
        }
        let format = match weight_format(info.kind) {
            Some(f) if cols % f.block_elements() == 0 => f,
            _ => {
                return fail(format!(
                    "tensor '{name}' has type {}, not a supported quantised one",
                    tensor_type_name(info.kind)
                ));
            }
        };
        let m = Matrix {
            format,
            rows,
            cols,
            ..Matrix::default()
        };
        let bytes = rows * m.row_bytes();
        if info.data.len() != count * bytes || info.data.as_ptr() as usize % 4 != 0 {
            return fail(format!("tensor '{name}' has unexpected quantised data"));
        }
        let scales = self.weight_scales(name, count, format)?;
        Ok((0..count)
            .map(|e| Matrix {
                // SAFETY: expert e's slice of the tensor, in the mapping the model keeps alive.
                bytes: unsafe { Bytes::new(info.data.as_ptr().add(e * bytes), bytes) },
                scale: scales.as_ref().map_or(1.0, |s| s[e]),
                ..m
            })
            .collect())
    }
}

/// Loads the model in `files`. With `repack`, matrices are rearranged for the
/// CPU kernels (the GPU takes them as in the file).
pub fn load(files: &Arc<ModelFiles>, repack: bool) -> Result<Model> {
    let file = files.gguf();
    let mut config = parse_config(file)?;
    let mut l = Loader {
        file,
        repack,
        owned_floats: Vec::new(),
        owned_bytes: Vec::new(),
        widened: HashMap::new(),
    };
    let mut model = Model {
        config: config.clone(),
        token_embedding: Matrix::default(),
        output_projection: Matrix::default(),
        ple_token_embedding: Matrix::default(),
        ple_model_proj: Matrix::default(),
        ple_proj_norm: Floats::EMPTY,
        output_norm: Floats::EMPTY,
        embedding_norm: Floats::EMPTY,
        output_res_query: Floats::EMPTY,
        output_hc: HcMixer::default(),
        mtp_eh_proj: Matrix::default(),
        mtp_enorm: Floats::EMPTY,
        mtp_hnorm: Floats::EMPTY,
        ngram_table: Bytes::EMPTY,
        ngram_row_bytes: 0,
        layers: Vec::new(),
        dflash_fc: Matrix::default(),
        dflash_enc_norm: Floats::EMPTY,
        selector_hidden: Matrix::default(),
        selector_prev: Bytes::EMPTY,
        selector_next: Bytes::EMPTY,
        repacked: repack,
        owned_floats: Vec::new(),
        owned_bytes: Vec::new(),
        keep_alive: Some(Arc::clone(files) as Arc<dyn std::any::Any + Send + Sync>),
    };
    if config.architecture == Architecture::DFlash {
        return fail("a DFlash drafter is loaded beside the model it drafts for (--draft)");
    }
    if config.architecture == Architecture::Qwen4 {
        load_qwen4(&mut l, &config, &mut model)?;
    } else if config.architecture == Architecture::Inkling2 {
        load_inkling2(&mut l, &config, &mut model)?;
    } else {
        load_general(&mut l, &mut config, &mut model)?;
    }
    model.config = config;
    model.owned_floats = l.owned_floats;
    model.owned_bytes = l.owned_bytes;
    Ok(model)
}

/// A DFlash-2 drafter for `target` (whose token embedding and output projection
/// it uses, and keeps alive): its layers in the file's formats, its BF16
/// matrices widened to floats (the GPU quantises them), the selector's tables in
/// place.
pub fn load_dflash(files: &Arc<ModelFiles>, target: &Arc<Model>) -> Result<Model> {
    let file = files.gguf();
    let c = parse_config(file)?;
    if c.architecture != Architecture::DFlash {
        return fail("not a DFlash drafter");
    }
    let tc = &target.config;
    let d = &c.dflash;
    if c.vocab_size != tc.vocab_size || c.embedding_dim != tc.embedding_dim {
        return fail("the DFlash drafter's vocabulary or width differs from the target's");
    }
    if d.target_layers.iter().any(|&l| l >= tc.layer_count) {
        return fail("the DFlash drafter reads layers the target does not have");
    }
    let mut l = Loader {
        file,
        repack: false,
        owned_floats: Vec::new(),
        owned_bytes: Vec::new(),
        widened: HashMap::new(),
    };
    let embd = c.embedding_dim as usize;
    let query_dim = c.head_count as usize * c.head_dim as usize;
    let kv_dim = c.kv_head_count as usize * c.head_dim as usize;
    let ff = c.feed_forward_dim as usize;
    let rank = d.rank as usize;
    let vocab = c.vocab_size as usize;
    let taps = 2 * d.conv_kernel as usize; // both sides
    let coeffs = taps * embd / d.conv_group as usize;
    let floats = |l: &mut Loader, name: &str, rows: usize, cols: usize| -> Result<Matrix> {
        Ok(Matrix {
            format: WeightFormat::F32,
            f32: l.load(name, rows * cols)?,
            rows,
            cols,
            ..Matrix::default()
        })
    };
    let table = |l: &Loader, name: &str| -> Result<Bytes> {
        let t = l.tensor(name)?;
        if t.kind != BF16 || t.dims.as_slice() != [rank as u64, vocab as u64] || t.data.len() != rank * vocab * 2 {
            return fail(format!("tensor '{name}' is expected as BF16 rows of {rank}"));
        }
        // SAFETY: the tensor's bytes, in the mapping the model keeps alive.
        Ok(unsafe { Bytes::new(t.data.as_ptr(), t.data.len()) })
    };
    let mut model = Model {
        config: c.clone(),
        token_embedding: target.token_embedding,
        output_projection: target.output_projection,
        ple_token_embedding: Matrix::default(),
        ple_model_proj: Matrix::default(),
        ple_proj_norm: Floats::EMPTY,
        output_norm: l.load("output_norm.weight", embd)?,
        embedding_norm: Floats::EMPTY,
        output_res_query: Floats::EMPTY,
        output_hc: HcMixer::default(),
        mtp_eh_proj: Matrix::default(),
        mtp_enorm: Floats::EMPTY,
        mtp_hnorm: Floats::EMPTY,
        ngram_table: Bytes::EMPTY,
        ngram_row_bytes: 0,
        layers: Vec::new(),
        dflash_fc: l.matrix("fc.weight", embd, d.target_layers.len() * embd)?,
        dflash_enc_norm: l.load("enc.output_norm.weight", embd)?,
        selector_hidden: floats(&mut l, "selector_hidden.weight", rank, embd)?,
        selector_prev: table(&l, "selector_predecessor.weight")?,
        selector_next: table(&l, "selector_successor.weight")?,
        repacked: false,
        owned_floats: Vec::new(),
        owned_bytes: Vec::new(),
        keep_alive: None,
    };
    for i in 0..c.layer_count as usize {
        let name = |n: &str| format!("blk.{i}.{n}");
        let layer = Layer {
            attention_norm: l.load(&name("attn_norm.weight"), embd)?,
            query: l.matrix(&name("attn_q.weight"), query_dim, embd)?,
            key: l.matrix(&name("attn_k.weight"), kv_dim, embd)?,
            value: l.matrix(&name("attn_v.weight"), kv_dim, embd)?,
            query_norm: l.load(&name("attn_q_norm.weight"), c.head_dim as usize)?,
            key_norm: l.load(&name("attn_k_norm.weight"), c.head_dim as usize)?,
            attention_output: l.matrix(&name("attn_output.weight"), embd, query_dim)?,
            feed_forward_norm: l.load(&name("ffn_norm.weight"), embd)?,
            gate: l.matrix(&name("ffn_gate.weight"), ff, embd)?,
            up: l.matrix(&name("ffn_up.weight"), ff, embd)?,
            down: l.matrix(&name("ffn_down.weight"), embd, ff)?,
            conv_attn_base: l.load(&name("attn_conv_base"), taps * embd)?,
            conv_attn_proj: floats(&mut l, &name("attn_conv_proj.weight"), coeffs, embd)?,
            conv_ffn_base: l.load(&name("ffn_conv_base"), taps * embd)?,
            conv_ffn_proj: floats(&mut l, &name("ffn_conv_proj.weight"), coeffs, embd)?,
            ..Layer::default()
        };
        for extra in [
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
            "attn_gate.weight",
            "attn_q.bias",
        ] {
            if l.file.tensor(&name(extra)).is_some() {
                return fail(format!("dflash: tensor '{}' is not supported", name(extra)));
            }
        }
        model.layers.push(layer);
    }
    model.owned_floats = l.owned_floats;
    model.owned_bytes = l.owned_bytes;
    // Its own file, and the target whose embedding and output it reads.
    let keep: (Arc<ModelFiles>, Arc<Model>) = (Arc::clone(files), Arc::clone(target));
    model.keep_alive = Some(Arc::new(keep) as Arc<dyn std::any::Any + Send + Sync>);
    Ok(model)
}

fn load_general(l: &mut Loader, config: &mut ModelConfig, model: &mut Model) -> Result<()> {
    let c = config.clone();
    let gemma = c.architecture == Architecture::Gemma3 || c.architecture == Architecture::Gemma4;
    let bitnet = c.architecture == Architecture::BitNet;

    let embd = c.embedding_dim as usize;
    let query_dim = c.head_count as usize * c.head_dim as usize;
    let kv_dim = c.kv_head_count as usize * c.head_dim as usize;
    let ff = c.feed_forward_dim as usize;

    // Llama 3's rope scaling and Gemma 4's proportional RoPE ship as per-frequency factors.
    if l.file.tensor("rope_freqs.weight").is_some() {
        let factors = l.load("rope_freqs.weight", c.head_dim as usize / 2)?;
        config.rope_factors = factors.as_slice().to_vec();
    }
    if c.ple_dim != 0 {
        let ple_all = c.ple_dim as usize * c.layer_count as usize;
        model.ple_token_embedding = l.matrix("per_layer_token_embd.weight", c.vocab_size as usize, ple_all)?;
        model.ple_model_proj = l.matrix("per_layer_model_proj.weight", ple_all, embd)?;
        model.ple_proj_norm = l.load("per_layer_proj_norm.weight", c.ple_dim as usize)?;
    }

    model.token_embedding = l.matrix("token_embd.weight", c.vocab_size as usize, embd)?;
    // Without a separate output matrix the token embedding is reused for it.
    model.output_projection = if l.file.tensor("output.weight").is_some() {
        l.matrix("output.weight", c.vocab_size as usize, embd)?
    } else {
        model.token_embedding
    };
    model.output_norm = l.load(
        if c.architecture == Architecture::LFM2 {
            "token_embd_norm.weight"
        } else {
            "output_norm.weight"
        },
        embd,
    )?;

    let layers = c.layer_count as usize;
    model.layers = (0..layers).map(|_| Layer::default()).collect();
    for (i, layer) in model.layers.iter_mut().enumerate() {
        let block = format!("blk.{i}.");
        let name = |n: &str| format!("{block}{n}");
        let head_dim_l = c.head_dim_of(i) as usize;
        let query_dim_l = c.head_count as usize * head_dim_l;
        let kv_dim_l = c.kv_head_count_of(i) as usize * head_dim_l;
        let ff_l = c.ff_dim_of(i) as usize;
        let own_kv = c.kv_layer_of(i) == i;
        layer.attention_norm = l.load(&name("attn_norm.weight"), embd)?;
        if c.layer_is_recurrent(i) {
            let qkv = c.ssm_qkv_dim() as usize;
            let v_heads = c.ssm_v_heads as usize;
            layer.ssm_qkv = l.matrix(&name("attn_qkv.weight"), qkv, embd)?;
            layer.ssm_gate = l.matrix(&name("attn_gate.weight"), c.ssm_inner as usize, embd)?;
            layer.ssm_alpha = l.matrix(&name("ssm_alpha.weight"), v_heads, embd)?;
            layer.ssm_beta = l.matrix(&name("ssm_beta.weight"), v_heads, embd)?;
            layer.ssm_a = l.load(&name("ssm_a"), v_heads)?;
            layer.ssm_dt_bias = l.load(&name("ssm_dt.bias"), v_heads)?;
            layer.ssm_conv_weight = l.load(&name("ssm_conv1d.weight"), c.ssm_conv as usize * qkv)?;
            layer.ssm_norm = l.load(&name("ssm_norm.weight"), c.ssm_v_dim() as usize)?;
            layer.ssm_out = l.matrix(&name("ssm_out.weight"), embd, c.ssm_inner as usize)?;
            layer.feed_forward_norm = l.load(&name("post_attention_norm.weight"), embd)?;
            layer.gate = l.matrix(&name("ffn_gate.weight"), ff_l, embd)?;
            layer.up = l.matrix(&name("ffn_up.weight"), ff_l, embd)?;
            layer.down = l.matrix(&name("ffn_down.weight"), embd, ff_l)?;
            continue;
        }
        if c.layer_is_conv(i) {
            layer.conv_in = l.matrix(&name("shortconv.in_proj.weight"), 3 * embd, embd)?;
            layer.conv_out = l.matrix(&name("shortconv.out_proj.weight"), embd, embd)?;
            layer.conv_weight = l.load(&name("shortconv.conv.weight"), c.conv_taps as usize * embd)?;
            layer.feed_forward_norm = l.load(&name("ffn_norm.weight"), embd)?;
            layer.gate = l.matrix(&name("ffn_gate.weight"), ff_l, embd)?;
            layer.up = l.matrix(&name("ffn_up.weight"), ff_l, embd)?;
            layer.down = l.matrix(&name("ffn_down.weight"), embd, ff_l)?;
            continue;
        }
        if c.architecture == Architecture::Phi3 {
            // One fused tensor holds Q, K and V rows, another the gate and up rows.
            let qkv = query_dim_l + 2 * kv_dim_l;
            let fused = name("attn_qkv.weight");
            layer.query = l.matrix_rows(&fused, 0, query_dim_l, qkv, embd)?;
            layer.key = l.matrix_rows(&fused, query_dim_l, kv_dim_l, qkv, embd)?;
            layer.value = l.matrix_rows(&fused, query_dim_l + kv_dim_l, kv_dim_l, qkv, embd)?;
            layer.attention_output = l.matrix(&name("attn_output.weight"), embd, query_dim_l)?;
            layer.feed_forward_norm = l.load(&name("ffn_norm.weight"), embd)?;
            let up = name("ffn_up.weight");
            layer.gate = l.matrix_rows(&up, 0, ff_l, 2 * ff_l, embd)?;
            layer.up = l.matrix_rows(&up, ff_l, ff_l, 2 * ff_l, embd)?;
            layer.down = l.matrix(&name("ffn_down.weight"), embd, ff_l)?;
            continue;
        }
        // Qwen3.5: the query projection carries a sigmoid gate after each head's query.
        layer.query = l.matrix(
            &name("attn_q.weight"),
            if c.attention_gate { 2 * query_dim_l } else { query_dim_l },
            embd,
        )?;
        if own_kv {
            layer.key = l.matrix(&name("attn_k.weight"), kv_dim_l, embd)?;
            // Gemma 4 global layers may have no V projection: K serves as V.
            layer.value = if l.file.tensor(&name("attn_v.weight")).is_some() {
                l.matrix(&name("attn_v.weight"), kv_dim_l, embd)?
            } else {
                layer.key
            };
        }
        if bitnet {
            layer.attention_sub_norm = l.load(&name("attn_sub_norm.weight"), embd)?;
            layer.feed_forward_sub_norm = l.load(&name("ffn_sub_norm.weight"), ff)?;
        } else if c.architecture == Architecture::Qwen3
            || c.architecture == Architecture::LFM2
            || gemma
            || c.architecture == Architecture::Qwen35
            || c.architecture == Architecture::Glimmer
        {
            layer.query_norm = l.load(&name("attn_q_norm.weight"), head_dim_l)?;
            if own_kv {
                layer.key_norm = l.load(&name("attn_k_norm.weight"), head_dim_l)?;
            }
        }
        if gemma || c.architecture == Architecture::Glimmer {
            layer.attention_post_norm = l.load(&name("post_attention_norm.weight"), embd)?;
            layer.feed_forward_post_norm = l.load(&name("post_ffw_norm.weight"), embd)?;
        }
        if c.gate_proj {
            layer.attention_gate = l.matrix(&name("attn_gate.weight"), query_dim_l, embd)?;
        }
        if c.ple_dim != 0 {
            layer.ple_gate = l.matrix(&name("inp_gate.weight"), c.ple_dim as usize, embd)?;
            layer.ple_proj = l.matrix(&name("proj.weight"), embd, c.ple_dim as usize)?;
            layer.ple_post_norm = l.load(&name("post_norm.weight"), embd)?;
        }
        if l.file.tensor(&name("layer_output_scale.weight")).is_some() {
            layer.out_scale = l.load(&name("layer_output_scale.weight"), 1)?.as_slice()[0];
        }
        // Projection biases (Qwen2 has them; some Llama-shaped models too). All or none.
        if l.file.tensor(&name("attn_q.bias")).is_some() {
            layer.query_bias = l.load(&name("attn_q.bias"), query_dim)?;
            layer.key_bias = l.load(&name("attn_k.bias"), kv_dim)?;
            layer.value_bias = l.load(&name("attn_v.bias"), kv_dim)?;
        }
        layer.attention_output = l.matrix(&name("attn_output.weight"), embd, query_dim_l)?;
        layer.feed_forward_norm = l.load(
            &name(if c.architecture == Architecture::Qwen35 {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            }),
            embd,
        )?;
        layer.gate = l.matrix(&name("ffn_gate.weight"), ff_l, embd)?;
        layer.up = l.matrix(&name("ffn_up.weight"), ff_l, embd)?;
        layer.down = l.matrix(&name("ffn_down.weight"), embd, ff_l)?;
        if c.gemma_moe() {
            // The routed experts beside the dense MLP (llama.cpp's gemma4.cpp): the router reads
            // norm(x) / sqrt(embd) * router_scale; each expert's down rows carry a weight scale.
            let (experts, eff) = (c.expert_count as usize, c.expert_ff as usize);
            layer.router = l.matrix(&name("ffn_gate_inp.weight"), experts, embd)?;
            layer.router_scale = l.load(&name("ffn_gate_inp.scale"), embd)?;
            layer.moe_pre_norm = l.load(&name("pre_ffw_norm_2.weight"), embd)?;
            layer.mlp_post_norm = l.load(&name("post_ffw_norm_1.weight"), embd)?;
            layer.moe_post_norm = l.load(&name("post_ffw_norm_2.weight"), embd)?;
            if l.file.tensor(&name("ffn_gate_up_exps.weight")).is_none() {
                return fail(format!(
                    "{block}: gemma4 experts without ffn_gate_up_exps are not supported"
                ));
            }
            layer.gate_up_exps = l.experts(&name("ffn_gate_up_exps.weight"), experts, 2 * eff, embd)?;
            layer.down_exps = l.experts(&name("ffn_down_exps.weight"), experts, embd, eff)?;
        }
    }
    Ok(())
}

fn load_qwen4(l: &mut Loader, c: &ModelConfig, model: &mut Model) -> Result<()> {
    let embd = c.embedding_dim as usize;
    let query_dim = c.head_count as usize * c.head_dim as usize;
    let kv_dim = c.kv_head_count as usize * c.head_dim as usize;
    let residual = c.residual_dim() as usize;

    model.token_embedding = l.matrix("token_embd.weight", c.vocab_size as usize, embd)?;
    model.output_projection = if l.file.tensor("output.weight").is_some() {
        l.matrix("output.weight", c.vocab_size as usize, embd)?
    } else {
        model.token_embedding
    };
    if c.mtp {
        // the head's own output mixer, and its input projection
        let head = format!("blk.{}.nextn.", c.mtp_block);
        model.output_hc = l.mixer(c, &format!("{head}hc_head_"), false)?;
        model.mtp_eh_proj = l.matrix(&format!("{head}eh_proj.weight"), embd, 2 * embd)?;
        model.mtp_enorm = l.load(&format!("{head}enorm.weight"), embd)?;
        model.mtp_hnorm = l.load(&format!("{head}hnorm.weight"), residual)?;
    } else {
        model.output_hc = l.mixer(c, "output_hc_", false)?;
    }

    if c.has_ngram() {
        let Some(table) = l.file.tensor("per_layer_token_embd.weight") else {
            return fail("missing tensor 'per_layer_token_embd.weight'");
        };
        if table.kind != IQ4_NL || table.dims.len() != 2 || table.dims[0] != c.ngram_dim as u64 {
            return fail(format!(
                "qwen4: per_layer_token_embd.weight is expected as IQ4_NL rows of {}",
                c.ngram_dim
            ));
        }
        model.ngram_row_bytes = c.ngram_dim as usize / 32 * 18;
        // SAFETY: the tensor's bytes, bounded by the parser, in the mapping the model keeps alive.
        model.ngram_table = unsafe { Bytes::new(table.data.as_ptr(), table.data.len()) };
        for h in 0..c.ngram_heads as usize {
            if c.ngram_offsets[h].wrapping_add(c.ngram_vocab[h]) > table.dims[1] {
                return fail("qwen4: an n-gram head's rows lie outside the table");
            }
        }
    }

    let layers = c.layer_count as usize;
    model.layers = (0..layers).map(|_| Layer::default()).collect();
    for (i, layer) in model.layers.iter_mut().enumerate() {
        let block = format!("blk.{}.", if c.mtp { c.mtp_block as usize + i } else { i });
        let name = |n: &str| format!("{block}{n}");
        layer.hc_attn = l.mixer(c, &name("hc_attn_"), true)?;
        layer.hc_ffn = l.mixer(c, &name("hc_ffn_"), true)?;
        if c.layer_is_recurrent(i) {
            let qkv = c.ssm_qkv_dim() as usize;
            let inner = c.ssm_inner as usize;
            let v_heads = c.ssm_v_heads as usize;
            if l.file.tensor(&name("attn_qkv_gate.weight")).is_some() {
                // q|k|v rows, then the output gate's
                let fused = name("attn_qkv_gate.weight");
                layer.ssm_qkv = l.matrix_rows(&fused, 0, qkv, qkv + inner, embd)?;
                layer.ssm_gate = l.matrix_rows(&fused, qkv, inner, qkv + inner, embd)?;
            } else {
                layer.ssm_qkv = l.matrix(&name("attn_qkv.weight"), qkv, embd)?;
                layer.ssm_gate = l.matrix(&name("attn_gate.weight"), inner, embd)?;
            }
            if l.file.tensor(&name("ssm_beta_alpha.weight")).is_some() {
                // beta rows, then alpha
                let fused = name("ssm_beta_alpha.weight");
                layer.ssm_beta = l.matrix_rows(&fused, 0, v_heads, 2 * v_heads, embd)?;
                layer.ssm_alpha = l.matrix_rows(&fused, v_heads, v_heads, 2 * v_heads, embd)?;
            } else {
                layer.ssm_beta = l.matrix(&name("ssm_beta.weight"), v_heads, embd)?;
                layer.ssm_alpha = l.matrix(&name("ssm_alpha.weight"), v_heads, embd)?;
            }
            layer.ssm_a = l.load(&name("ssm_a"), v_heads)?;
            layer.ssm_dt_bias = l.load(&name("ssm_dt.bias"), v_heads)?;
            layer.ssm_conv_weight = l.load(&name("ssm_conv1d.weight"), c.ssm_conv as usize * qkv)?;
            layer.ssm_norm = l.load(&name("ssm_norm.weight"), c.ssm_v_dim() as usize)?;
            layer.ssm_out = l.matrix(&name("ssm_out.weight"), embd, inner)?;
        } else {
            // each head's query, then its gate
            layer.query = l.matrix(&name("attn_q.weight"), 2 * query_dim, embd)?;
            layer.key = l.matrix(&name("attn_k.weight"), kv_dim, embd)?;
            layer.value = l.matrix(&name("attn_v.weight"), kv_dim, embd)?;
            layer.query_norm = l.load(&name("attn_q_norm.weight"), c.head_dim as usize)?;
            layer.key_norm = l.load(&name("attn_k_norm.weight"), c.head_dim as usize)?;
            layer.attention_output = l.matrix(&name("attn_output.weight"), embd, query_dim)?;
            let indexer_dim = c.indexer_dim as usize;
            layer.index_q = l.matrix(
                &name("indexer.q_proj.weight"),
                c.indexer_heads as usize * indexer_dim,
                embd,
            )?;
            layer.index_k = l.matrix(&name("indexer.k_proj.weight"), indexer_dim, embd)?;
            layer.index_q_norm = l.load(&name("indexer.q_norm.weight"), indexer_dim)?;
            layer.index_k_norm = l.load(&name("indexer.k_norm.weight"), indexer_dim)?;
        }
        if c.has_ngram() && i == c.ngram_layer as usize {
            layer.ngram_key = l.matrix(&name("ple_key.weight"), residual, embd)?;
            layer.ngram_value = l.matrix(&name("ple_value.weight"), embd, embd)?;
            layer.ngram_norm_key = l.load(&name("ple_norm_key.weight"), residual)?;
            layer.ngram_norm_query = l.load(&name("ple_norm_query.weight"), residual)?;
            layer.ngram_norm_conv = l.load(&name("ple_norm_conv.weight"), residual)?;
            layer.ngram_conv = l.load(&name("ple_conv1d.weight"), c.ngram_conv as usize * residual)?;
        }
        let (experts, expert_ff, shared_ff) = (c.expert_count as usize, c.expert_ff as usize, c.shared_ff as usize);
        layer.router = l.matrix(&name("ffn_gate_inp.weight"), experts, embd)?;
        layer.gate_exps = l.experts(&name("ffn_gate_exps.weight"), experts, expert_ff, embd)?;
        layer.up_exps = l.experts(&name("ffn_up_exps.weight"), experts, expert_ff, embd)?;
        layer.down_exps = l.experts(&name("ffn_down_exps.weight"), experts, embd, expert_ff)?;
        layer.gate = l.matrix(&name("ffn_gate_shexp.weight"), shared_ff, embd)?;
        layer.up = l.matrix(&name("ffn_up_shexp.weight"), shared_ff, embd)?;
        layer.down = l.matrix(&name("ffn_down_shexp.weight"), embd, shared_ff)?;
        layer.shared_gate = l.load(&name("ffn_gate_inp_shexp.weight"), embd)?;
    }
    Ok(())
}

fn load_inkling2(l: &mut Loader, c: &ModelConfig, model: &mut Model) -> Result<()> {
    let k = &c.inkling;
    let embd = c.embedding_dim as usize;
    let heads = c.head_count as usize;
    let query_dim = heads * c.head_dim as usize;
    let kv_heads = c.kv_head_count as usize;
    let kv_dim = kv_heads * c.head_dim as usize;
    let (rel, taps) = (k.rel_length as usize, k.conv_taps as usize);
    let (vocab, padded) = (c.vocab_size as usize, k.vocab_padded as usize);

    // The real vocabulary's rows of the padded embedding and output matrices.
    model.token_embedding = l.matrix_rows("token_embd.weight", 0, vocab, padded, embd)?;
    model.output_projection = l.matrix_rows("output.weight", 0, vocab, padded, embd)?;
    model.embedding_norm = l.load("token_embd_norm.weight", embd)?;
    model.output_norm = l.load("output_norm.weight", embd)?;
    model.output_res_query = l.load("output_res_query.weight", embd)?;

    let layers = c.layer_count as usize;
    model.layers = (0..layers).map(|_| Layer::default()).collect();
    for (i, layer) in model.layers.iter_mut().enumerate() {
        let block = format!("blk.{i}.");
        let name = |n: &str| format!("{block}{n}");
        let slides = c.layer_slides(i);
        let extent = if slides { c.sliding_window } else { k.rel_extent } as usize;
        let ink = &mut layer.inkling;
        if slides {
            layer.attention_norm = l.load(&name("attn_norm.weight"), embd)?;
        } else {
            ink.q_input_norm = l.load(&name("attn_q_inp_norm.weight"), embd)?;
            ink.k_input_norm = l.load(&name("attn_k_inp_norm.weight"), embd)?;
            ink.v_input_norm = l.load(&name("attn_v_inp_norm.weight"), embd)?;
            ink.k_conv_proj = l.matrix(&name("attn_k_conv_proj.weight"), taps * kv_heads, embd)?;
            ink.v_conv_proj = l.matrix(&name("attn_v_conv_proj.weight"), taps * kv_heads, embd)?;
        }
        layer.query = l.matrix(&name("attn_q.weight"), query_dim, embd)?;
        layer.key = l.matrix(&name("attn_k.weight"), kv_dim, embd)?;
        layer.value = l.matrix(&name("attn_v.weight"), kv_dim, embd)?;
        layer.attention_output = l.matrix(&name("attn_output.weight"), embd, query_dim)?;
        ink.gate = l.matrix(&name("attn_gate.weight"), query_dim, embd)?;
        ink.q_clip = l.load(&name("attn_q_clip.weight"), query_dim)?;
        ink.rel = l.matrix(&name("attn_rel.weight"), rel * heads, embd)?;
        ink.rel_clip = l.load(&name("attn_rel_clip.weight"), rel * heads)?;
        ink.rel_bias = l.load(&name("attn_rel_bias.weight"), rel * extent)?;
        ink.sink = l.matrix(&name("attn_sink_proj.weight"), heads, embd)?;
        ink.k_conv = l.load(&name("attn_k_conv.weight"), taps * kv_dim)?;
        ink.v_conv = l.load(&name("attn_v_conv.weight"), taps * kv_dim)?;
        ink.attn_post_conv = l.load(&name("attn_post_conv.weight"), taps * embd)?;
        ink.ffn_post_conv = l.load(&name("ffn_post_conv.weight"), taps * embd)?;
        if i > 0 {
            ink.attn_res_query = l.load(&name("attn_res_query.weight"), embd * if slides { 1 } else { 3 })?;
        }
        ink.ffn_res_query = l.load(&name("ffn_res_query.weight"), embd)?;

        let (experts, ff) = (c.expert_count as usize, c.expert_ff as usize);
        layer.feed_forward_norm = l.load(&name("ffn_norm.weight"), embd)?;
        layer.router = l.matrix(&name("ffn_gate_inp.weight"), experts, embd)?;
        if l.file.tensor(&name("exp_probs_b.bias")).is_some() {
            ink.expert_bias = l.load(&name("exp_probs_b.bias"), experts)?;
        }
        ink.gate_up_exps = l.experts(&name("ffn_gate_up_exps.weight"), experts, 2 * ff, embd)?;
        layer.down_exps = l.experts(&name("ffn_down_exps.weight"), experts, embd, ff)?;

        if (k.loop_start as usize..k.loop_end as usize).contains(&i) {
            let rank = k.gate_rank as usize;
            ink.msg_query = l.load(&name("loop_msg_query.weight"), 4 * embd)?;
            for (j, input) in ["q", "k", "v", "ffn"].iter().enumerate() {
                ink.ctrl_down[j] = l.matrix(&name(&format!("loop_{input}_ctrl_down.weight")), rank, 2 * embd)?;
                ink.ctrl_gain[j] = l.matrix(&name(&format!("loop_{input}_ctrl_gain.weight")), embd, rank)?;
                ink.ctrl_forget[j] = l.matrix(&name(&format!("loop_{input}_ctrl_forget.weight")), embd, rank)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brisk_engine::engine::Engine;
    use brisk_engine::session::Session;

    /// A real model, when ../models has it: the CPU session's logits do not
    /// depend on the thread count (each row's dot product is computed whole by
    /// one task), and the session refuses what it cannot take.
    #[test]
    fn real_model_sessions_agree() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../models/Qwen3-0.6B-Q4_0.gguf");
        if !std::path::Path::new(path).exists() {
            return;
        }
        let files = Arc::new(ModelFiles::open(path).unwrap());
        let model = Arc::new(load(&files, false).unwrap()); // no repacking: quicker in a debug build
        let tokens = [9707, 11, 1879];
        let mut one = Session::new(Arc::clone(&model), 1, 64).unwrap();
        let mut four = Session::new(Arc::clone(&model), 4, 64).unwrap();
        let a = one.eval(&tokens).unwrap().to_vec();
        let b = four.eval(&tokens).unwrap().to_vec();
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(a.iter().all(|v| v.is_finite()));
        one.rollback(3).unwrap();
        assert_eq!(one.position(), 3);
        assert_eq!(one.eval(&[-1]).unwrap_err().0, "model: token id out of range");
        assert_eq!(one.eval(&[]).unwrap_err().0, "model: no tokens to evaluate");
        assert_eq!(
            one.eval_all(&[1; 65]).unwrap_err().0,
            "model: eval_all takes 1 to 64 tokens"
        );
        assert_eq!(one.rollback(100).unwrap_err().0, "model: cannot roll forward");
        assert_eq!(one.eval(&[1; 62]).unwrap_err().0, "model: context length exceeded");
    }
}
