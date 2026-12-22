//! A matmul outside a session, for the tests (`matmul`) and the benchmarks
//! (`*_seconds`): a device, the pipelines, and the encoding of one multiply,
//! as the session encodes it.

use std::ffi::c_void;
use std::ptr::NonNull;

use brisk_engine::Result;
use brisk_kernels::WeightFormat;
use brisk_kernels::half::float_to_half;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLibrary, MTLResourceOptions,
    MTLSize,
};

use crate::params::{GELU_MUL, GemvParams, MatmulParams, STORE};
use crate::{
    Device, Library, Pipeline, SHADER_SOURCE, SPLIT_BELOW, describe, fail, kquant_groups, kquant_token_block,
    set_constant, tile_pipeline,
};

type Buffer = ProtocolObject<dyn MTLBuffer>;
type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;

/// Row streams per simdgroup of the ternary gemv (as in the kernel).
const TERNARY_ROWS: usize = 8;

fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

fn set(enc: &Encoder, b: &Buffer, index: usize) {
    // SAFETY: the buffers outlive the command buffer (each entry point waits for it).
    unsafe { enc.setBuffer_offset_atIndex(Some(b), 0, index) };
}

fn bytes<T: Copy>(enc: &Encoder, v: &T, index: usize) {
    // SAFETY: `v` is readable for its size; Metal copies the bytes.
    unsafe { enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), size_of::<T>(), index) };
}

/// A shared buffer of `length` bytes (zeroed by Metal).
fn buffer(device: &Device, length: usize) -> Result<Retained<Buffer>> {
    device
        .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| fail(format!("cannot allocate a GPU buffer of {length} bytes")))
}

/// A shared buffer holding a copy of `data`.
fn buffer_of<T>(device: &Device, data: &[T]) -> Result<Retained<Buffer>> {
    let length = size_of_val(data);
    // SAFETY: `data` is readable for `length` bytes; Metal copies them.
    unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new_unchecked(data.as_ptr() as *mut c_void),
            length,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or_else(|| fail(format!("cannot allocate a GPU buffer of {length} bytes")))
}

fn fill(b: &Buffer, value: u8) {
    // SAFETY: the buffer's own contents.
    unsafe { std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), value, b.length()) };
}

/// Everything the standalone entry points share: a device, the pipelines, and
/// the encoding of one multiply.
struct StandaloneMatmul {
    device: Retained<Device>,
    queue: Retained<Queue>,
    library: Retained<Library>,
    gemv: Retained<Pipeline>,
    mm: Retained<Pipeline>,
    short_rows: Option<Retained<Pipeline>>,
    /// matmul_k for one token of Q4_K, when Q4_K is selected.
    gemv_q4k1: Option<Retained<Pipeline>>,
    /// The K-quant format id, when selected.
    format: u32,
    /// Gate and up are the same matrix: out = gelu(w x) * (w x).
    paired: bool,
}

impl StandaloneMatmul {
    fn new() -> Result<StandaloneMatmul> {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Err(fail("no Metal device"));
        };
        let queue = device.newCommandQueue().ok_or_else(|| fail("no command queue"))?;
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(SHADER_SOURCE), Some(&MTLCompileOptions::new()))
            .map_err(|e| fail(format!("shader compilation failed: {}", describe(&e))))?;
        let gemv = Self::pipeline(&device, &library, "matmul_q4_0", "pipeline for matmul_q4_0")?;
        let mm = tile_pipeline(&device, &library, 0, false)?;
        Ok(StandaloneMatmul {
            device,
            queue,
            library,
            gemv,
            mm,
            short_rows: None,
            gemv_q4k1: None,
            format: 0,
            paired: false,
        })
    }

    fn pipeline(device: &Device, library: &Library, name: &str, what: &str) -> Result<Retained<Pipeline>> {
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| fail(what))?;
        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|_| fail(what))
    }

    /// The format id for a format other than Q4_0 (ternary not covered here).
    fn format_id(f: WeightFormat) -> u32 {
        crate::kquant_format_id(f)
    }

    /// Pipelines for a format other than Q4_0.
    fn select(&mut self, f: WeightFormat) -> Result<()> {
        if f == WeightFormat::Q4_0 {
            return Ok(());
        }
        let id = Self::format_id(f);
        if id == 0 {
            return Err(fail("the standalone matmul takes Q4_0, Q4_1, Q5_0, Q8_0, Q4_K or Q6_K"));
        }
        self.select_id(id)
    }

    /// Pipelines for a kernel format id (`kquant_format_id`'s, or 10: Q4G).
    fn select_id(&mut self, id: u32) -> Result<()> {
        self.gemv = crate::kquant_gemv_pipeline(&self.device, &self.library, 0)?;
        if id == 2 || id == 10 {
            self.gemv_q4k1 = Some(crate::kquant_gemv_pipeline(&self.device, &self.library, id)?);
        }
        self.format = id;
        self.mm = tile_pipeline(&self.device, &self.library, id, false)?;
        self.short_rows = Some(Self::pipeline(
            &self.device,
            &self.library,
            "matmul_short",
            "short-row gemv pipeline",
        )?);
        Ok(())
    }

    fn encode(
        &self,
        enc: &Encoder,
        w: &Buffer,
        input: &Buffer,
        half_in: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        n: usize,
        tiled: bool,
    ) {
        if tiled {
            enc.setComputePipelineState(&self.mm);
            set(enc, w, 0);
            set(enc, half_in, 1);
            set(enc, out, 2);
            let p = MatmulParams {
                rows: rows as u32,
                cols: cols as u32,
                n: n as u32,
                mode: STORE,
                write_half: 0,
                expert_bytes: 0,
                split: 0,
                gather: 0,
            };
            bytes(enc, &p, 3);
            set(enc, out, 4);
            set(enc, half_in, 5);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: rows / 64,
                    height: n.div_ceil(64),
                    depth: 1,
                },
                size(128),
            );
        } else if self.format != 0 && !self.paired && (cols == 256 || cols == 512) {
            // Rows of 8 or 16 sub-blocks: the session takes matmul_short for them.
            let tb = kquant_token_block(n);
            let p = GemvParams {
                rows: [rows as u32, 0, 0],
                cols: cols as u32,
                n: n as u32,
                mode: STORE,
                paired: 0,
                formats: [self.format; 3],
                interleave: 0,
                expert_bytes: 0,
                token_block: tb,
                split: 0,
            };
            enc.setComputePipelineState(self.short_rows.as_deref().expect("selected"));
            set(enc, w, 0);
            set(enc, input, 3);
            set(enc, out, 4);
            bytes(enc, &p, 7);
            set(enc, out, 8);
            set(enc, out, 9);
            let per = 32 / (cols / 32);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                size((rows.div_ceil(per) * (n / tb as usize)).div_ceil(4)),
                size(128),
            );
        } else {
            // one token of Q4_K: the form the session takes for it
            match (&self.gemv_q4k1, n) {
                (Some(one), 1) => enc.setComputePipelineState(one),
                _ => enc.setComputePipelineState(&self.gemv),
            }
            for i in 0..3 {
                set(enc, w, i);
                set(enc, out, 4 + i);
            }
            set(enc, input, 3);
            // paired: gate and up are the same matrix, out = gelu(w x) * (w x).
            let tb = if self.format == 0 { 1 } else { kquant_token_block(n) }; // the K-quant kernel's token blocks
            let items = (if self.paired { rows } else { rows.div_ceil(2) }) * (n / tb as usize);
            let p = GemvParams {
                rows: [rows as u32, 0, 0],
                cols: cols as u32,
                n: n as u32,
                mode: if self.paired { GELU_MUL } else { STORE },
                paired: self.paired as u32,
                formats: [self.format; 3],
                interleave: 0,
                expert_bytes: 0,
                token_block: tb,
                split: (self.format != 0 && items < SPLIT_BELOW) as u32,
            };
            bytes(enc, &p, 7);
            set(enc, input, 8);
            let groups = if self.format == 0 && self.paired {
                (rows.div_ceil(2) * n).div_ceil(2)
            } else if self.format == 0 {
                // Q4_0: groups of 4 rows, 2 simdgroups per threadgroup
                (rows.div_ceil(4) * n).div_ceil(2)
            } else {
                // K-quants: an item per row pair (paired: per row of both matrices) and token block
                kquant_groups(items)
            };
            let threads = if self.format == 0 { 64 } else { 128 };
            enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads));
        }
    }

    /// Runs `encode_all` in one command buffer; returns its GPU seconds.
    fn run(&self, encode_all: impl FnOnce(&Encoder)) -> Result<f64> {
        let cb = self.queue.commandBuffer().ok_or_else(|| fail("no command buffer"))?;
        let enc = cb.computeCommandEncoder().ok_or_else(|| fail("no compute encoder"))?;
        encode_all(&enc);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Ok(cb.GPUEndTime() - cb.GPUStartTime())
    }
}

/// Bytes of a rows x cols matrix of `format`.
fn matrix_bytes(format: WeightFormat, rows: usize, cols: usize) -> usize {
    rows * cols / format.block_elements() * format.block_bytes()
}

/// For tests: multiplies a quantised matrix (rows x cols, GGUF blocks of
/// `format`: Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K or Q6_K) by n rows of
/// activations on the GPU, returning out[t][row]. `tiled` selects the 64x64
/// simdgroup-matrix kernel; otherwise the gemv kernel is used. With `paired`
/// (gemv only), the matrix stands in for both gate and up and the result is
/// gelu(w x) * (w x), exercising the paired epilogue.
pub fn matmul(
    format: WeightFormat,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    tiled: bool,
    paired: bool,
) -> Result<Vec<f32>> {
    matmul_id(None, format, weights, rows, cols, x, n, tiled, paired)
}

/// `matmul` of a Q4_K matrix repacked as Q4G (`q4g_repack`'s bytes), on the Q4G kernels.
pub fn matmul_q4g(
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    tiled: bool,
    paired: bool,
) -> Result<Vec<f32>> {
    matmul_id(Some(10), WeightFormat::Q4_K, weights, rows, cols, x, n, tiled, paired)
}

fn matmul_id(
    id: Option<u32>,
    format: WeightFormat,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    tiled: bool,
    paired: bool,
) -> Result<Vec<f32>> {
    autoreleasepool(|_| {
        let mut m = StandaloneMatmul::new()?;
        match id {
            Some(id) => m.select_id(id)?,
            None => m.select(format)?,
        }
        m.paired = paired;
        let w = buffer_of(&m.device, weights)?;
        let input = buffer_of(&m.device, x)?;
        let half_in = buffer(&m.device, x.len() * 2)?;
        let halves = half_in.contents().as_ptr().cast::<u16>();
        for (i, &v) in x.iter().enumerate() {
            // SAFETY: half_in holds x.len() halves.
            unsafe { *halves.add(i) = float_to_half(v) };
        }
        let out = buffer(&m.device, rows * n * 4)?;
        m.run(|enc| m.encode(enc, &w, &input, &half_in, &out, rows, cols, n, tiled))?;
        let mut result = vec![0.0f32; rows * n];
        // SAFETY: out holds rows * n floats.
        unsafe {
            std::ptr::copy_nonoverlapping(out.contents().as_ptr().cast::<f32>(), result.as_mut_ptr(), result.len())
        };
        Ok(result)
    })
}

/// For benchmarks: GPU seconds per multiply of a rows x cols Q4_0 matrix by n
/// activation rows, over `iterations` back-to-back dispatches of one command buffer.
pub fn matmul_q4_0_seconds(rows: usize, cols: usize, n: usize, tiled: bool, iterations: usize) -> Result<f64> {
    matmul_seconds(WeightFormat::Q4_0, rows, cols, n, tiled, iterations)
}

/// The same for any format the standalone matmul takes (Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q6_K).
pub fn matmul_seconds(
    format: WeightFormat,
    rows: usize,
    cols: usize,
    n: usize,
    tiled: bool,
    iterations: usize,
) -> Result<f64> {
    autoreleasepool(|_| {
        let mut m = StandaloneMatmul::new()?;
        m.select(format)?;
        let w = buffer(&m.device, matrix_bytes(format, rows, cols))?;
        let input = buffer(&m.device, n * cols * 4)?;
        let half_in = buffer(&m.device, n * cols * 2)?;
        let out = buffer(&m.device, rows * n * 4)?;
        fill(&w, 0x37);
        fill(&input, 0);
        let secs = m.run(|enc| {
            for _ in 0..iterations {
                m.encode(enc, &w, &input, &half_in, &out, rows, cols, n, tiled);
            }
        })?;
        Ok(secs / iterations as f64)
    })
}

/// For benchmarks: GPU seconds per grouped (mixture-of-experts) tile multiply of
/// `n` tokens, each routed to `used` distinct experts of `experts` (uniform
/// random, from `seed`), by rows x cols matrices of `format` (as the session's
/// expert matmuls on a batch: tiles of at most EXPERT_TILE rows of one expert).
#[allow(clippy::too_many_arguments)]
pub fn grouped_seconds(
    format: WeightFormat,
    experts: usize,
    used: usize,
    rows: usize,
    cols: usize,
    n: usize,
    iterations: usize,
    seed: u64,
) -> Result<f64> {
    autoreleasepool(|_| {
        let m = StandaloneMatmul::new()?;
        let id = crate::kquant_format_id(format);
        let grouped = tile_pipeline(&m.device, &m.library, id, true)?;
        // The routing: per token `used` distinct experts.
        let mut state = seed | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut count = vec![0usize; experts];
        for _ in 0..n {
            let mut chosen: Vec<usize> = Vec::with_capacity(used);
            while chosen.len() < used {
                let e = (next() % experts as u64) as usize;
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            for e in chosen {
                count[e] += 1;
            }
        }
        let mut tiles: Vec<[u32; 4]> = Vec::new();
        let mut first = 0usize;
        for (e, &c) in count.iter().enumerate() {
            let mut s = 0;
            while s < c {
                let k = (c - s).min(crate::EXPERT_TILE as usize);
                tiles.push([e as u32, (first + s) as u32, k as u32, 0]);
                s += k;
            }
            first += c;
        }
        let n_assign = n * used;
        let stride = matrix_bytes(format, rows, cols);
        let w = buffer(&m.device, experts * stride)?;
        fill(&w, 0x37);
        let half_in = buffer(&m.device, n_assign * cols * 2)?;
        fill(&half_in, 0);
        let out = buffer(&m.device, n_assign * rows * 4)?;
        let tile_buf = buffer_of(&m.device, &tiles)?;
        let tile_count = buffer_of(&m.device, &[tiles.len() as u32])?;
        let p = MatmulParams {
            rows: rows as u32,
            cols: cols as u32,
            n: n_assign as u32,
            mode: STORE,
            write_half: 0,
            expert_bytes: stride as u32,
            split: 0,
            gather: 0,
        };
        let secs = m.run(|enc| {
            for _ in 0..iterations {
                enc.setComputePipelineState(&grouped);
                set(enc, &w, 0);
                set(enc, &half_in, 1);
                set(enc, &out, 2);
                bytes(enc, &p, 3);
                set(enc, &out, 4);
                set(enc, &half_in, 5);
                set(enc, &tile_buf, 6);
                set(enc, &tile_count, 7);
                set(enc, &tile_buf, 8);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: rows / 64,
                        height: tiles.len(),
                        depth: 1,
                    },
                    size(128),
                );
            }
        })?;
        Ok(secs / iterations as f64)
    })
}

/// The gemv's GPU seconds per multiply with its weights cold: `iterations` multiplies, each by
/// another copy of the matrix (copies over 1 GB), as a token's many distinct matrices are read.
pub fn gemv_cold_seconds(format: WeightFormat, rows: usize, cols: usize, n: usize, iterations: usize) -> Result<f64> {
    gemv_cold(None, format, rows, cols, n, iterations)
}

/// `gemv_cold_seconds` of a Q4G matrix (the bytes arbitrary).
pub fn gemv_q4g_cold_seconds(rows: usize, cols: usize, n: usize, iterations: usize) -> Result<f64> {
    gemv_cold(Some(10), WeightFormat::Q4_K, rows, cols, n, iterations)
}

fn gemv_cold(
    id: Option<u32>,
    format: WeightFormat,
    rows: usize,
    cols: usize,
    n: usize,
    iterations: usize,
) -> Result<f64> {
    autoreleasepool(|_| {
        let mut m = StandaloneMatmul::new()?;
        match id {
            Some(id) => m.select_id(id)?,
            None => m.select(format)?,
        }
        let bytes = if id == Some(10) {
            crate::q4g::row_bytes(cols) * rows
        } else {
            matrix_bytes(format, rows, cols)
        };
        // Distinct copies over 1 GB, so every multiply reads its weights from memory, not the cache.
        let copies = 2.max((1usize << 30) / bytes);
        let mut ws = Vec::with_capacity(copies);
        for _ in 0..copies {
            let w = buffer(&m.device, bytes)?;
            fill(&w, 0x37);
            ws.push(w);
        }
        let input = buffer(&m.device, n * cols * 4)?;
        let half_in = buffer(&m.device, n * cols * 2)?;
        let out = buffer(&m.device, rows * n * 4)?;
        fill(&input, 0);
        let secs = m.run(|enc| {
            for i in 0..iterations {
                m.encode(enc, &ws[i % copies], &input, &half_in, &out, rows, cols, n, false);
            }
        })?;
        Ok(secs / iterations as f64)
    })
}

/// For benchmarks: GPU seconds per gemv of a rows x cols TQ2_0 matrix by one
/// activation row, over `iterations` back-to-back dispatches. `variant` 0 is
/// the production kernel; others are experiments compiled from the same source.
pub fn gemv_tq2_0_seconds(rows: usize, cols: usize, iterations: usize, variant: u32) -> Result<f64> {
    autoreleasepool(|_| {
        let m = StandaloneMatmul::new()?;
        let constants = MTLFunctionConstantValues::new();
        set_constant(&constants, &variant, MTLDataType::UInt, 1);
        let function = m
            .library
            .newFunctionWithName_constantValues_error(&NSString::from_str("matmul_tq2_0"), &constants)
            .map_err(|e| fail(format!("ternary gemv specialisation: {}", describe(&e))))?;
        let pso = m
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|_| fail("ternary gemv pipeline"))?;
        let w = buffer(&m.device, rows * cols / 256 * 66)?;
        let input = buffer(&m.device, cols * 4)?;
        let out = buffer(&m.device, rows * 4)?;
        fill(&w, 0x5A);
        fill(&input, 0);
        let p = GemvParams {
            rows: [rows as u32, 0, 0],
            cols: cols as u32,
            n: 1,
            mode: STORE,
            paired: 0,
            formats: [0; 3],
            interleave: 0,
            expert_bytes: 0,
            token_block: 0,
            split: 0,
        };
        let groups = rows.div_ceil(TERNARY_ROWS);
        let secs = m.run(|enc| {
            enc.setComputePipelineState(&pso);
            for i in 0..3 {
                set(enc, &w, i);
                set(enc, &out, 4 + i);
            }
            set(enc, &input, 3);
            set(enc, &input, 8);
            bytes(enc, &p, 7);
            for _ in 0..iterations {
                enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups.div_ceil(2)), size(64));
            }
        })?;
        Ok(secs / iterations as f64)
    })
}

/// For tests and benchmarks: an 8-token tile kernel (`kernel`: matmul_mm8, or a
/// variant with its arguments) on n tokens (at most 8) of `x` (n x cols floats,
/// passed as halves) by a rows x cols matrix of `format`, dispatched as
/// rows / `rows_per_group` threadgroups of `threads` threads: out[t][row], and
/// the GPU seconds per multiply over `iterations` of them.
#[allow(clippy::too_many_arguments)]
pub fn mm8(
    kernel: &str,
    format: WeightFormat,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
    rows_per_group: usize,
    threads: usize,
    iterations: usize,
) -> Result<(Vec<f32>, f64)> {
    autoreleasepool(|_| {
        let m = StandaloneMatmul::new()?;
        let pipeline = StandaloneMatmul::pipeline(&m.device, &m.library, kernel, "the 8-token tile kernel")?;
        let w = if weights.is_empty() {
            let w = buffer(&m.device, matrix_bytes(format, rows, cols))?;
            fill(&w, 0x37);
            w
        } else {
            buffer_of(&m.device, weights)?
        };
        // (8 rows always: the tile may read every token row, as the session's buffers allow)
        let halves: Vec<u16> = (0..8 * cols)
            .map(|i| {
                float_to_half(if i < n * cols {
                    x.get(i).copied().unwrap_or(0.0)
                } else {
                    0.0
                })
            })
            .collect();
        let input = buffer_of(&m.device, &halves)?;
        let out = buffer(&m.device, rows * n * 4)?;
        let p = crate::params::Mm8Params {
            rows: rows as u32,
            cols: cols as u32,
            n: n as u32,
            mode: STORE,
            format: crate::kquant_format_id(format),
            write_half: 0,
        };
        let secs = m.run(|enc| {
            for _ in 0..iterations.max(1) {
                enc.setComputePipelineState(&pipeline);
                set(enc, &w, 0);
                set(enc, &input, 1);
                set(enc, &out, 2);
                bytes(enc, &p, 3);
                set(enc, &out, 4);
                set(enc, &input, 5);
                enc.dispatchThreadgroups_threadsPerThreadgroup(size(rows / rows_per_group), size(threads));
            }
        })?;
        // SAFETY: the buffer holds rows * n floats, written by the GPU (done: run waits).
        let result = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<f32>(), rows * n) }.to_vec();
        Ok((result, secs / iterations.max(1) as f64))
    })
}

/// For tests: a drafted round's or a prompt's attention on `attention_round` (blocks of
/// 128 query rows) and `attention_combine`.
/// `q` is [token][head][head_dim]; `k` and `v` are [kv head][row][head_dim] of `rows`
/// rows (position p at row p % rows: a sliding layer's ring when `window` is set). The
/// round's tokens are at positions `position0` .., their keys and values already in place;
/// `span_end` (0: causal) lets every query see the positions before it; `chunk` (a
/// multiple of 32, at least 128) is the positions per split. Returns [token][head][head_dim].
pub fn attention_round(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    position0: usize,
    rows: usize,
    window: usize,
    span_end: usize,
    chunk: usize,
) -> Result<Vec<f32>> {
    use crate::params::AttentionParams;
    autoreleasepool(|_| {
        let m = StandaloneMatmul::new()?;
        let name = if head_dim == 64 {
            "attention_round_64"
        } else {
            "attention_round_128"
        };
        let round = StandaloneMatmul::pipeline(&m.device, &m.library, name, "attention_round")?;
        let combine = StandaloneMatmul::pipeline(&m.device, &m.library, "attention_combine", "attention_combine")?;
        let halves = |x: &[f32]| x.iter().map(|&f| float_to_half(f)).collect::<Vec<u16>>();
        let qb = buffer_of(&m.device, q)?;
        let kb = buffer_of(&m.device, &halves(k))?;
        let vb = buffer_of(&m.device, &halves(v))?;
        let visible = (position0 + n).max(span_end);
        let base = if window != 0 && position0 + 1 > window {
            (position0 + 1 - window) / 8 * 8
        } else {
            0
        };
        let splits = (visible - base).div_ceil(chunk);
        let partial = buffer(&m.device, n * heads * splits * (head_dim + 2) * 4)?;
        let out = buffer(&m.device, n * heads * head_dim * 4)?;
        let p = AttentionParams {
            n: n as u32,
            position0: position0 as u32,
            head_count: heads as u32,
            kv_head_count: kv_heads as u32,
            head_dim: head_dim as u32,
            max_context: rows as u32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            write_half: 0,
            splits: splits as u32,
            chunk: chunk as u32,
            block_tokens: (128 / (heads / kv_heads)).clamp(1, n) as u32,
            window: window as u32,
            head_blocks: 0,
            heads: 0,
            qsa_blocks: 0,
            qsa_block: 0,
            mask_stride: 0,
            span_end: span_end as u32,
            listed: 0,
            base: base as u32,
            score_stride: 0,
        };
        let tokens = p.block_tokens as usize;
        let sgs = (tokens * heads / kv_heads).div_ceil(8);
        m.run(|enc| {
            enc.setComputePipelineState(&round);
            set(enc, &qb, 0);
            set(enc, &kb, 1);
            set(enc, &vb, 2);
            set(enc, &partial, 3);
            bytes(enc, &p, 4);
            set(enc, &out, 5);
            set(enc, &out, 6);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                size(n.div_ceil(tokens) * kv_heads * splits),
                size(32 * sgs),
            );
            if splits == 1 {
                return; // the result written directly
            }
            enc.setComputePipelineState(&combine);
            set(enc, &partial, 0);
            set(enc, &out, 1);
            bytes(enc, &p, 2);
            set(enc, &out, 3);
            enc.dispatchThreadgroups_threadsPerThreadgroup(size((n * heads).div_ceil(4)), size(128));
        })?;
        let mut result = vec![0.0f32; n * heads * head_dim];
        // SAFETY: out holds n * heads * head_dim floats.
        unsafe {
            std::ptr::copy_nonoverlapping(out.contents().as_ptr().cast::<f32>(), result.as_mut_ptr(), result.len())
        };
        Ok(result)
    })
}
