//! The vision encoders of Gemma 4 and Inkling 2 on the CPU, as llama.cpp's
//! tools/mtmd/models/{gemma4v,gemma4uv,inkling2v}.cpp build them (the shared
//! parts in tools/mtmd/mtmd-graph.cpp's build_vit):
//!
//! - **gemma4v** (Gemma 4 E2B, E4B): 16 x 16 patches of the pixels scaled to
//!   [-1, 1], projected without a bias; a learned column embedding and a row
//!   embedding added (two tables, looked up by the patch's column and row);
//!   blocks of RMS norm, q/k/v projections (each clamped: its input and its
//!   product, Gemma4ClippableLinear), per-head RMS norms of q and k, 2D
//!   rotary positions (the first half of each head rotated NeoX-style at the
//!   patch's column, the second at its row, base 100), V RMS-normalised,
//!   attention unscaled over every patch, the output RMS-normalised before
//!   the residual; an RMS-normed gated GELU MLP, normalised again. Then each
//!   3 x 3 block of patches averaged, times sqrt(width), optionally
//!   standardised, RMS-normalised (no weight) and projected to the model.
//! - **gemma4uv** (Gemma 4 12B): no transformer. 48 x 48 patches, each
//!   LayerNorm-ed raw, projected (with a bias) and LayerNorm-ed, the column
//!   and row embeddings added and LayerNorm-ed again (eps 1e-5, PyTorch's
//!   default), then RMS-normalised and projected: one row per patch.
//! - **inkling2v**: 20 x 20 patches projected, plus the learned 32 x 32
//!   positions resized bilinearly (half-pixel centres) to the patch grid; a
//!   class token first; a LayerNorm; pre-norm blocks with biased q/k/v, 2D
//!   rotary positions (adjacent pairs: the first half at the column + 1, the
//!   second at the row + 1; the class token at 0), per-channel scales of the
//!   attention and MLP outputs, an exact-erf GELU MLP. The class token is
//!   dropped, each 2 x 2 block of patches concatenated (rows of the block,
//!   then columns) and projected by a two-layer exact-erf GELU MLP.
//!
//! - **muse-glimmer-1.5**: 14 x 14 patches projected by the two temporal
//!   kernels summed (a still image is two identical frames), plus the learned
//!   32 x 32 positions resized as Inkling's; the patches regrouped into 32 x 32
//!   windows (window by window, each in raster order); a LayerNorm; pre-norm
//!   blocks with biased q/k/v, 2D rotary positions as Inkling's (column + 1,
//!   row + 1), attention within each window except on every fourth layer and
//!   the last (all patches), an exact-erf GELU MLP; a final LayerNorm. The
//!   patches back in raster order, each 2 x 2 block concatenated channel by
//!   channel (the four patches' values of a channel together) and projected by
//!   a three-layer MLP, exact-erf GELU after the first two.
//!
//! `gather_*` lay out each kind's inputs (patches, the rows added to them, the
//! rotary angles), shared with the GPU encoder.

use crate::model::Floats;
use crate::vision::{Embeddings, Encoder, Pixels, VisionLayer, VisionModel, gelu};
use crate::{Result, Shared, fail};

/// How a head's pairs are rotated: pair j of the head_dim / 2 (the first
/// quarter of the pairs at the column, the second at the row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeMode {
    /// Gemma 4: each half of the head rotated NeoX-style, pairs (i, i + d/4).
    NeoxHalves,
    /// Inkling: each half rotated in adjacent pairs (2i, 2i + 1).
    NormalHalves,
}

impl RopeMode {
    /// The two dimensions pair j of a head of d rotates.
    #[inline]
    pub fn pair(self, j: usize, d: usize) -> (usize, usize) {
        let q = d / 4;
        let (base, i) = if j < q { (0, j) } else { (d / 2, j - q) };
        match self {
            RopeMode::NeoxHalves => (base + i, base + i + q),
            RopeMode::NormalHalves => (base + 2 * i, base + 2 * i + 1),
        }
    }
}

/// The rotary angles of tokens at columns `xs` and rows `ys`: per token
/// head_dim / 2 (cos, sin) pairs, the first quarter of the pairs at the
/// column, the rest at the row, each section's angles as ggml's rope cache
/// builds them for n_dims = d / 2 (theta = pos, times base^(-2 / n_dims) per pair).
pub fn angles_2d(xs: &[u32], ys: &[u32], d: usize, base: f32) -> Vec<f32> {
    let pairs = d / 2;
    let quarter = pairs / 2;
    let theta_scale = base.powf(-2.0f32 / pairs as f32);
    let mut out = vec![0.0f32; xs.len() * pairs * 2];
    for (t, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        for (section, pos) in [(0, x), (1, y)] {
            let mut theta = pos as f32;
            for i in 0..quarter {
                let j = section * quarter + i;
                out[(t * pairs + j) * 2] = theta.cos();
                out[(t * pairs + j) * 2 + 1] = theta.sin();
                theta *= theta_scale;
            }
        }
    }
    out
}

/// Rotates one head of d in place by a token's angles (d / 2 pairs).
#[inline]
pub fn rotate(v: &mut [f32], angles: &[f32], mode: RopeMode) {
    let d = v.len();
    for j in 0..d / 2 {
        let (a, b) = mode.pair(j, d);
        let (cos, sin) = (angles[2 * j], angles[2 * j + 1]);
        let (x0, x1) = (v[a], v[b]);
        v[a] = x0 * cos - x1 * sin;
        v[b] = x0 * sin + x1 * cos;
    }
}

/// GELU with the exact erf (ggml's `ggml_gelu_erf`).
#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    const SQRT_2_INV: f32 = std::f32::consts::FRAC_1_SQRT_2;
    // SAFETY: a pure libm function.
    0.5f32 * x * (1.0f32 + unsafe { libc_erff(x * SQRT_2_INV) })
}

unsafe extern "C" {
    #[link_name = "erff"]
    fn libc_erff(x: f32) -> f32;
}

/// An encoder's inputs: patches in token order (rows of 3 x patch^2: channel,
/// row, column), rows to add to the projected patches in order, and the
/// rotary angles of every token the blocks see.
pub struct Gathered {
    pub patches: Vec<f32>,
    pub adds: Vec<Vec<f32>>,
    pub angles: Vec<f32>,
    /// The patch grid.
    pub px: usize,
    pub py: usize,
    /// Muse Glimmer: the patches' order in the blocks (raster index of each
    /// token) and the windows' (first token, count) in it; empty otherwise.
    pub order: Vec<u32>,
    pub windows: Vec<(usize, usize)>,
}

/// The patches of `pixels` in raster order, each value mapped by `f`.
fn raster_patches(pixels: &Pixels, p: usize, f: impl Fn(f32) -> f32) -> Vec<f32> {
    let (px, py) = (pixels.width / p, pixels.height / p);
    let (w, h) = (pixels.width, pixels.height);
    let patch_dim = 3 * p * p;
    let mut patches = vec![0.0f32; px * py * patch_dim];
    for y0 in 0..py {
        for x0 in 0..px {
            let row = &mut patches[(y0 * px + x0) * patch_dim..][..patch_dim];
            for ch in 0..3 {
                for ky in 0..p {
                    let src = &pixels.data[(ch * h + y0 * p + ky) * w + x0 * p..][..p];
                    for (o, &v) in row[(ch * p + ky) * p..][..p].iter_mut().zip(src) {
                        *o = f(v);
                    }
                }
            }
        }
    }
    patches
}

/// Gemma 4's column and row embeddings of a px x py grid (raster order).
fn table_positions(model: &VisionModel, px: usize, py: usize) -> Result<Vec<Vec<f32>>> {
    let c = &model.config;
    let embd = c.embedding_dim as usize;
    let side = c.position_side as usize;
    if px > side || py > side {
        return fail("vision: the image has more patches a side than the position table");
    }
    let table = model.position.as_slice();
    let mut ex = vec![0.0f32; px * py * embd];
    let mut ey = vec![0.0f32; px * py * embd];
    for y in 0..py {
        for x in 0..px {
            let t = y * px + x;
            ex[t * embd..(t + 1) * embd].copy_from_slice(&table[x * embd..(x + 1) * embd]);
            ey[t * embd..(t + 1) * embd].copy_from_slice(&table[(side + y) * embd..(side + y + 1) * embd]);
        }
    }
    Ok(vec![ex, ey])
}

fn check_pixels(model: &VisionModel, pixels: &Pixels) -> Result<()> {
    let c = &model.config;
    let unit = (c.patch_size * c.merge) as usize;
    if pixels.width == 0
        || pixels.height == 0
        || pixels.width % unit != 0
        || pixels.height % unit != 0
        || pixels.data.len() != 3 * pixels.width * pixels.height
    {
        return fail("vision: the image is not a whole number of merged patches");
    }
    Ok(())
}

/// gemma4v: patches of 2 x - 1, the column and row embeddings, angles at (column, row).
pub fn gather_gemma4v(model: &VisionModel, pixels: &Pixels) -> Result<Gathered> {
    check_pixels(model, pixels)?;
    let c = &model.config;
    let p = c.patch_size as usize;
    let (px, py) = (pixels.width / p, pixels.height / p);
    let patches = raster_patches(pixels, p, |v| v * 2.0 + -1.0);
    let adds = table_positions(model, px, py)?;
    let xs: Vec<u32> = (0..px * py).map(|t| (t % px) as u32).collect();
    let ys: Vec<u32> = (0..px * py).map(|t| (t / px) as u32).collect();
    let angles = angles_2d(&xs, &ys, c.head_dim(), c.rope_base);
    Ok(Gathered {
        patches,
        adds,
        angles,
        px,
        py,
        order: Vec::new(),
        windows: Vec::new(),
    })
}

/// gemma4uv: raw patches and the column and row embeddings.
pub fn gather_gemma4uv(model: &VisionModel, pixels: &Pixels) -> Result<Gathered> {
    check_pixels(model, pixels)?;
    let p = model.config.patch_size as usize;
    let (px, py) = (pixels.width / p, pixels.height / p);
    Ok(Gathered {
        patches: raster_patches(pixels, p, |v| v),
        adds: table_positions(model, px, py)?,
        angles: Vec::new(),
        px,
        py,
        order: Vec::new(),
        windows: Vec::new(),
    })
}

/// inkling2v: raw patches, the learned positions resized to the grid (ggml's
/// bilinear interpolation, half-pixel centres), and the angles of the class
/// token (at 0, 0) then the patches (at column + 1, row + 1).
pub fn gather_inkling2v(model: &VisionModel, pixels: &Pixels) -> Result<Gathered> {
    check_pixels(model, pixels)?;
    let c = &model.config;
    let p = c.patch_size as usize;
    let (px, py) = (pixels.width / p, pixels.height / p);
    let positions = resized_positions(model, px, py);
    let mut xs = vec![0u32];
    let mut ys = vec![0u32];
    for t in 0..px * py {
        xs.push((t % px) as u32 + 1);
        ys.push((t / px) as u32 + 1);
    }
    Ok(Gathered {
        patches: raster_patches(pixels, p, |v| v),
        adds: vec![positions],
        angles: angles_2d(&xs, &ys, c.head_dim(), c.rope_base),
        px,
        py,
        order: Vec::new(),
        windows: Vec::new(),
    })
}

/// The learned side x side positions resized to a px x py grid (raster order):
/// ggml's bilinear interpolation with half-pixel centres.
fn resized_positions(model: &VisionModel, px: usize, py: usize) -> Vec<f32> {
    let c = &model.config;
    let embd = c.embedding_dim as usize;
    let side = c.position_side as usize;
    let table = model.position.as_slice();
    let mut positions = vec![0.0f32; px * py * embd];
    if px == side && py == side {
        positions.copy_from_slice(&table[..side * side * embd]);
    } else {
        let sf0 = px as f32 / side as f32;
        let sf1 = py as f32 / side as f32;
        let clamp = |v: i64| v.clamp(0, side as i64 - 1) as usize;
        for i1 in 0..py {
            let y = (i1 as f32 + 0.5f32) / sf1 - 0.5f32;
            let y0f = y.floor() as i64;
            let (y0, y1) = (clamp(y0f), clamp(y0f + 1));
            let dy = (y - y0 as f32).clamp(0.0, 1.0);
            for i0 in 0..px {
                let x = (i0 as f32 + 0.5f32) / sf0 - 0.5f32;
                let x0f = x.floor() as i64;
                let (x0, x1) = (clamp(x0f), clamp(x0f + 1));
                let dx = (x - x0 as f32).clamp(0.0, 1.0);
                let out = &mut positions[(i1 * px + i0) * embd..][..embd];
                let a = &table[(y0 * side + x0) * embd..][..embd];
                let b = &table[(y0 * side + x1) * embd..][..embd];
                let cc = &table[(y1 * side + x0) * embd..][..embd];
                let dd = &table[(y1 * side + x1) * embd..][..embd];
                for e in 0..embd {
                    out[e] = a[e] * (1.0 - dx) * (1.0 - dy)
                        + b[e] * dx * (1.0 - dy)
                        + cc[e] * (1.0 - dx) * dy
                        + dd[e] * dx * dy;
                }
            }
        }
    }
    positions
}

/// muse-glimmer-1.5: raw patches and the resized positions (raster order), the
/// window order of the blocks (side x side windows, row by row; each window's
/// patches in raster order) and the angles of the tokens in that order (column
/// + 1, row + 1).
pub fn gather_muse_glimmer(model: &VisionModel, pixels: &Pixels) -> Result<Gathered> {
    check_pixels(model, pixels)?;
    let c = &model.config;
    let p = c.patch_size as usize;
    let (px, py) = (pixels.width / p, pixels.height / p);
    let win = c.position_side as usize;
    let mut order = Vec::with_capacity(px * py);
    let mut windows = Vec::new();
    for wy in 0..py.div_ceil(win) {
        for wx in 0..px.div_ceil(win) {
            let first = order.len();
            for y in wy * win..((wy + 1) * win).min(py) {
                for x in wx * win..((wx + 1) * win).min(px) {
                    order.push((y * px + x) as u32);
                }
            }
            windows.push((first, order.len() - first));
        }
    }
    let xs: Vec<u32> = order.iter().map(|&t| t % px as u32 + 1).collect();
    let ys: Vec<u32> = order.iter().map(|&t| t / px as u32 + 1).collect();
    Ok(Gathered {
        patches: raster_patches(pixels, p, |v| v),
        adds: vec![resized_positions(model, px, py)],
        angles: angles_2d(&xs, &ys, c.head_dim(), c.rope_base),
        px,
        py,
        order,
        windows,
    })
}

/// Whether Muse Glimmer's layer `l` of `layers` attends over all patches
/// (every fourth layer and the last) rather than within windows.
pub fn glimmer_global(l: usize, layers: usize) -> bool {
    l + 1 == layers || (l + 1) % 4 == 0
}

/// Gemma 4's 3 x 3 (merge x merge) average pooling of a px x py grid of rows
/// (raster order) into (px / k) x (py / k) rows, as ggml's pool_2d sums them.
pub fn average_pool(x: &[f32], px: usize, py: usize, k: usize, embd: usize) -> Vec<f32> {
    let (ox, oy) = (px / k, py / k);
    let mut out = vec![0.0f32; ox * oy * embd];
    let ka = (k * k) as f32;
    for by in 0..oy {
        for bx in 0..ox {
            let o = &mut out[(by * ox + bx) * embd..][..embd];
            for (e, v) in o.iter_mut().enumerate() {
                let mut res = 0.0f32;
                for ky in 0..k {
                    for kx in 0..k {
                        res += x[((by * k + ky) * px + bx * k + kx) * embd + e];
                    }
                }
                *v = res / ka;
            }
        }
    }
    out
}

/// Inkling's merge: each 2 x 2 block of patches (raster order) concatenated,
/// the block's rows in order and each row's columns in order.
pub fn merge_blocks(x: &[f32], px: usize, py: usize, k: usize, embd: usize) -> Vec<f32> {
    let (ox, oy) = (px / k, py / k);
    let mut out = vec![0.0f32; ox * oy * k * k * embd];
    for by in 0..oy {
        for bx in 0..ox {
            for dy in 0..k {
                for dx in 0..k {
                    let src = ((by * k + dy) * px + bx * k + dx) * embd;
                    let dst = ((by * ox + bx) * k * k + dy * k + dx) * embd;
                    out[dst..dst + embd].copy_from_slice(&x[src..src + embd]);
                }
            }
        }
    }
    out
}

/// Muse Glimmer's merge: each 2 x 2 block of patches (raster order) into one
/// row of embd x 4, channel c's four values together (the block's rows in
/// order, each row's columns in order): out[4 c + 2 dy + dx].
pub fn merge_channels(x: &[f32], px: usize, py: usize, k: usize, embd: usize) -> Vec<f32> {
    let (ox, oy) = (px / k, py / k);
    let kk = k * k;
    let mut out = vec![0.0f32; ox * oy * kk * embd];
    for by in 0..oy {
        for bx in 0..ox {
            let dst = &mut out[(by * ox + bx) * kk * embd..][..kk * embd];
            for dy in 0..k {
                for dx in 0..k {
                    let s = dy * k + dx;
                    let src = &x[((by * k + dy) * px + bx * k + dx) * embd..][..embd];
                    for (c, &v) in src.iter().enumerate() {
                        dst[c * kk + s] = v;
                    }
                }
            }
        }
    }
    out
}

/// RMS norm of one row in place, as ggml's: the mean square summed in double,
/// x / sqrt(mean + eps), then times the weight (if any).
#[inline]
pub fn rms_norm_row(v: &mut [f32], w: &[f32], eps: f32) {
    let mut sum = 0.0f64;
    for &x in v.iter() {
        sum += (x * x) as f64;
    }
    let mean = (sum / v.len() as f64) as f32;
    let scale = 1.0f32 / (mean + eps).sqrt();
    if w.is_empty() {
        for x in v.iter_mut() {
            *x *= scale;
        }
    } else {
        for (x, &wi) in v.iter_mut().zip(w) {
            *x = *x * scale * wi;
        }
    }
}

impl Encoder {
    /// RMS norm of n rows of dim in place (weight empty: none).
    pub(crate) fn rms_rows(&self, x: &mut [f32], n: usize, dim: usize, w: &Floats, eps: f32) {
        let xs = Shared::of(x);
        let w = w.as_slice();
        // SAFETY: task t its own row.
        self.pool.run(n, &|t| unsafe {
            rms_norm_row(std::slice::from_raw_parts_mut(xs.at(t * dim), dim), w, eps);
        });
    }

    pub(crate) fn add_into(&self, x: &mut [f32], y: &[f32]) {
        let n = x.len();
        let xs = Shared::of(x);
        let chunk = 4096;
        // SAFETY: task i its own chunk.
        self.pool.run(n.div_ceil(chunk), &|i| unsafe {
            let begin = i * chunk;
            let len = chunk.min(n - begin);
            let h = std::slice::from_raw_parts_mut(xs.at(begin), len);
            for (v, a) in h.iter_mut().zip(&y[begin..begin + len]) {
                *v += a;
            }
        });
    }

    /// x[t][i] *= scale[i] for n rows of dim.
    pub(crate) fn scale_rows(&self, x: &mut [f32], n: usize, dim: usize, scale: &Floats) {
        let xs = Shared::of(x);
        let s = scale.as_slice();
        // SAFETY: task t its own row.
        self.pool.run(n, &|t| unsafe {
            for (v, &k) in std::slice::from_raw_parts_mut(xs.at(t * dim), dim).iter_mut().zip(s) {
                *v *= k;
            }
        });
    }

    fn gelu_erf_all(&self, x: &mut [f32]) {
        let n = x.len();
        let xs = Shared::of(x);
        let chunk = 4096;
        // SAFETY: task i its own chunk.
        self.pool.run(n.div_ceil(chunk), &|i| unsafe {
            let begin = i * chunk;
            for v in std::slice::from_raw_parts_mut(xs.at(begin), chunk.min(n - begin)) {
                *v = gelu_erf(*v);
            }
        });
    }

    /// One ViT block of Gemma 4 (RMS norms) or Inkling (LayerNorms) over n rows.
    #[allow(clippy::too_many_arguments)]
    fn vit_block(
        &self,
        model: &VisionModel,
        layer: &VisionLayer,
        hidden: &mut [f32],
        n: usize,
        angles: &[f32],
        mode: RopeMode,
        windows: &[(usize, usize)],
        s: &mut BlockScratch,
    ) {
        let c = &model.config;
        let embd = c.embedding_dim as usize;
        let heads = c.head_count as usize;
        let d = c.head_dim();
        let ff = c.feed_forward_dim as usize;
        let eps = c.eps;
        let gemma = matches!(mode, RopeMode::NeoxHalves);
        let norm = |e: &Encoder, x: &[f32], w: &Floats, b: &Floats, out: &mut [f32]| {
            if gemma {
                out[..n * embd].copy_from_slice(&x[..n * embd]);
                e.rms_rows(out, n, embd, w, eps);
            } else {
                e.layer_norm(x, n, embd, w, b, eps, out);
            }
        };
        norm(self, hidden, &layer.ln1_weight, &layer.ln1_bias, &mut s.normed);
        for (i, l) in [&layer.q, &layer.k, &layer.v].into_iter().enumerate() {
            self.linear_to(l, &s.normed, n, &mut s.qkv[i * embd..], 3 * embd);
        }
        {
            let qs = Shared::of(&mut s.qkv);
            let (qn, kn) = (layer.q_norm.as_slice(), layer.k_norm.as_slice());
            let pairs = d / 2;
            // SAFETY: task t its own row of qkv.
            self.pool.run(n, &|t| unsafe {
                let row = std::slice::from_raw_parts_mut(qs.at(t * 3 * embd), 3 * embd);
                let a = &angles[t * pairs * 2..(t + 1) * pairs * 2];
                for h in 0..heads {
                    let q = &mut row[h * d..(h + 1) * d];
                    if !qn.is_empty() {
                        rms_norm_row(q, qn, eps);
                    }
                    rotate(q, a, mode);
                }
                for h in 0..heads {
                    let k = &mut row[embd + h * d..embd + (h + 1) * d];
                    if !kn.is_empty() {
                        rms_norm_row(k, kn, eps);
                    }
                    rotate(k, a, mode);
                }
                if gemma {
                    for h in 0..heads {
                        rms_norm_row(&mut row[2 * embd + h * d..2 * embd + (h + 1) * d], &[], eps);
                    }
                }
            });
        }
        let scale = if gemma { 1.0 } else { 1.0 / (d as f32).sqrt() };
        if windows.is_empty() {
            self.attention(&s.qkv, n, embd, heads, scale, &mut s.vt, &mut s.attended);
        } else {
            // each window's tokens are consecutive rows: attention within each
            for &(first, count) in windows {
                self.attention(
                    &s.qkv[first * 3 * embd..(first + count) * 3 * embd],
                    count,
                    embd,
                    heads,
                    scale,
                    &mut s.vt,
                    &mut s.attended[first * embd..(first + count) * embd],
                );
            }
        }
        self.linear(&layer.out, &s.attended, n, &mut s.projected);
        if !layer.ls1.is_empty() {
            self.scale_rows(&mut s.projected, n, embd, &layer.ls1);
        }
        if !layer.attn_post_norm.is_empty() {
            self.rms_rows(&mut s.projected, n, embd, &layer.attn_post_norm, eps);
        }
        self.add_into(&mut hidden[..n * embd], &s.projected[..n * embd]);
        norm(self, hidden, &layer.ln2_weight, &layer.ln2_bias, &mut s.normed);
        self.linear(&layer.up, &s.normed, n, &mut s.up);
        if !layer.gate.is_none() {
            self.linear(&layer.gate, &s.normed, n, &mut s.gate);
            let gs = Shared::of(&mut s.gate);
            let up = &s.up;
            let count = n * ff;
            let chunk = 4096;
            // SAFETY: task i its own chunk of gate.
            self.pool.run(count.div_ceil(chunk), &|i| unsafe {
                let begin = i * chunk;
                let len = chunk.min(count - begin);
                let g = std::slice::from_raw_parts_mut(gs.at(begin), len);
                for (v, &u) in g.iter_mut().zip(&up[begin..begin + len]) {
                    *v = gelu(*v) * u;
                }
            });
            self.linear(&layer.down, &s.gate, n, &mut s.projected);
        } else {
            self.gelu_erf_all(&mut s.up[..n * ff]);
            self.linear(&layer.down, &s.up, n, &mut s.projected);
        }
        if !layer.ffn_post_norm.is_empty() {
            self.rms_rows(&mut s.projected, n, embd, &layer.ffn_post_norm, eps);
        }
        if !layer.ls2.is_empty() {
            self.scale_rows(&mut s.projected, n, embd, &layer.ls2);
        }
        self.add_into(&mut hidden[..n * embd], &s.projected[..n * embd]);
    }

    pub(crate) fn encode_gemma4v(&self, model: &VisionModel, pixels: &Pixels) -> Result<Embeddings> {
        let c = &model.config;
        let g = gather_gemma4v(model, pixels)?;
        let (px, py) = (g.px, g.py);
        let n = px * py;
        let embd = c.embedding_dim as usize;
        let mut hidden = vec![0.0f32; n * embd];
        self.linear(&model.patch, &g.patches, n, &mut hidden);
        drop(g.patches);
        for add in &g.adds {
            self.add_into(&mut hidden, add);
        }
        let mut s = BlockScratch::new(n, embd, c.feed_forward_dim as usize, true);
        for layer in &model.layers {
            self.vit_block(
                model,
                layer,
                &mut hidden,
                n,
                &g.angles,
                RopeMode::NeoxHalves,
                &[],
                &mut s,
            );
        }
        drop(s);
        let k = c.merge as usize;
        let mut pooled = average_pool(&hidden, px, py, k, embd);
        let rows = (px / k) * (py / k);
        let scale = (embd as f32).sqrt();
        for v in pooled.iter_mut() {
            *v *= scale;
        }
        if !model.std_bias.is_empty() {
            let (b, sc) = (model.std_bias.as_slice(), model.std_scale.as_slice());
            for row in pooled.chunks_exact_mut(embd) {
                for i in 0..embd {
                    row[i] = (row[i] - b[i]) * sc[i];
                }
            }
        }
        self.rms_rows(&mut pooled, rows, embd, &Floats::EMPTY, c.eps);
        let out_dim = c.output_dim as usize;
        let mut data = vec![0.0f32; rows * out_dim];
        self.linear(&model.merger_out, &pooled, rows, &mut data);
        Ok(Embeddings {
            data,
            width: px / k,
            height: py / k,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }

    pub(crate) fn encode_gemma4uv(&self, model: &VisionModel, pixels: &Pixels) -> Result<Embeddings> {
        let c = &model.config;
        let g = gather_gemma4uv(model, pixels)?;
        let n = g.px * g.py;
        let embd = c.embedding_dim as usize;
        let patch_dim = model.patch.cols;
        // PyTorch's LayerNorm default
        const LN_EPS: f32 = 1e-5;
        let mut normed = vec![0.0f32; n * patch_dim];
        let [(w1, b1), (w2, b2), (w3, b3)] = &model.patch_norms;
        self.layer_norm(&g.patches, n, patch_dim, w1, b1, LN_EPS, &mut normed);
        drop(g.patches);
        let mut x = vec![0.0f32; n * embd];
        self.linear(&model.patch, &normed, n, &mut x);
        drop(normed);
        let mut y = vec![0.0f32; n * embd];
        self.layer_norm(&x, n, embd, w2, b2, LN_EPS, &mut y);
        for add in &g.adds {
            self.add_into(&mut y, add);
        }
        self.layer_norm(&y, n, embd, w3, b3, LN_EPS, &mut x);
        self.rms_rows(&mut x, n, embd, &Floats::EMPTY, c.eps);
        let out_dim = c.output_dim as usize;
        let mut data = vec![0.0f32; n * out_dim];
        self.linear(&model.merger_out, &x, n, &mut data);
        Ok(Embeddings {
            data,
            width: g.px,
            height: g.py,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }

    pub(crate) fn encode_inkling2v(&self, model: &VisionModel, pixels: &Pixels) -> Result<Embeddings> {
        let c = &model.config;
        let g = gather_inkling2v(model, pixels)?;
        let (px, py) = (g.px, g.py);
        let n = px * py;
        let embd = c.embedding_dim as usize;
        // Row 0 the class token, then the patches.
        let mut x = vec![0.0f32; (n + 1) * embd];
        x[..embd].copy_from_slice(model.class.as_slice());
        self.linear(&model.patch, &g.patches, n, &mut x[embd..]);
        drop(g.patches);
        for add in &g.adds {
            self.add_into(&mut x[embd..], add);
        }
        let mut hidden = vec![0.0f32; (n + 1) * embd];
        self.layer_norm(
            &x,
            n + 1,
            embd,
            &model.pre_ln_weight,
            &model.pre_ln_bias,
            c.eps,
            &mut hidden,
        );
        drop(x);
        let mut s = BlockScratch::new(n + 1, embd, c.feed_forward_dim as usize, false);
        for layer in &model.layers {
            self.vit_block(
                model,
                layer,
                &mut hidden,
                n + 1,
                &g.angles,
                RopeMode::NormalHalves,
                &[],
                &mut s,
            );
        }
        drop(s);
        let k = c.merge as usize;
        let merged = merge_blocks(&hidden[embd..], px, py, k, embd);
        drop(hidden);
        let rows = (px / k) * (py / k);
        let mut mid = vec![0.0f32; rows * model.merger_in.rows];
        self.linear(&model.merger_in, &merged, rows, &mut mid);
        self.gelu_erf_all(&mut mid);
        let out_dim = c.output_dim as usize;
        let mut data = vec![0.0f32; rows * out_dim];
        self.linear(&model.merger_out, &mid, rows, &mut data);
        Ok(Embeddings {
            data,
            width: px / k,
            height: py / k,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }
}

impl Encoder {
    pub(crate) fn encode_muse_glimmer(&self, model: &VisionModel, pixels: &Pixels) -> Result<Embeddings> {
        let c = &model.config;
        let g = gather_muse_glimmer(model, pixels)?;
        let (px, py) = (g.px, g.py);
        let n = px * py;
        let embd = c.embedding_dim as usize;
        let mut x = vec![0.0f32; n * embd];
        self.linear(&model.patch, &g.patches, n, &mut x);
        drop(g.patches);
        for add in &g.adds {
            self.add_into(&mut x, add);
        }
        // into the window order, then the LayerNorm (row by row: the two commute)
        let mut ordered = vec![0.0f32; n * embd];
        for (i, &t) in g.order.iter().enumerate() {
            let t = t as usize;
            ordered[i * embd..(i + 1) * embd].copy_from_slice(&x[t * embd..(t + 1) * embd]);
        }
        let mut hidden = x;
        self.layer_norm(
            &ordered,
            n,
            embd,
            &model.pre_ln_weight,
            &model.pre_ln_bias,
            c.eps,
            &mut hidden,
        );
        drop(ordered);
        let mut s = BlockScratch::new(n, embd, c.feed_forward_dim as usize, false);
        let layers = model.layers.len();
        for (l, layer) in model.layers.iter().enumerate() {
            let windows: &[(usize, usize)] = if glimmer_global(l, layers) { &[] } else { &g.windows };
            self.vit_block(
                model,
                layer,
                &mut hidden,
                n,
                &g.angles,
                RopeMode::NormalHalves,
                windows,
                &mut s,
            );
        }
        drop(s);
        // the final LayerNorm, back into raster order
        let mut normed = vec![0.0f32; n * embd];
        self.layer_norm(
            &hidden,
            n,
            embd,
            &model.post_ln_weight,
            &model.post_ln_bias,
            c.eps,
            &mut normed,
        );
        for (i, &t) in g.order.iter().enumerate() {
            let t = t as usize;
            hidden[t * embd..(t + 1) * embd].copy_from_slice(&normed[i * embd..(i + 1) * embd]);
        }
        drop(normed);
        let k = c.merge as usize;
        let merged = merge_channels(&hidden, px, py, k, embd);
        drop(hidden);
        let rows = (px / k) * (py / k);
        let mut a = vec![0.0f32; rows * model.merger_in.rows];
        self.linear(&model.merger_in, &merged, rows, &mut a);
        drop(merged);
        self.gelu_erf_all(&mut a);
        let mut b = vec![0.0f32; rows * model.merger_mid.rows];
        self.linear(&model.merger_mid, &a, rows, &mut b);
        self.gelu_erf_all(&mut b);
        let out_dim = c.output_dim as usize;
        let mut data = vec![0.0f32; rows * out_dim];
        self.linear(&model.merger_out, &b, rows, &mut data);
        Ok(Embeddings {
            data,
            width: px / k,
            height: py / k,
            dim: out_dim,
            bidirectional: c.bidirectional(),
        })
    }
}

/// A block's scratch rows.
struct BlockScratch {
    normed: Vec<f32>,
    qkv: Vec<f32>,
    vt: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    up: Vec<f32>,
    gate: Vec<f32>,
}

impl BlockScratch {
    fn new(n: usize, embd: usize, ff: usize, gated: bool) -> BlockScratch {
        BlockScratch {
            normed: vec![0.0; n * embd],
            qkv: vec![0.0; n * 3 * embd],
            vt: vec![0.0; n * embd],
            attended: vec![0.0; n * embd],
            projected: vec![0.0; n * embd],
            up: vec![0.0; n * ff],
            gate: if gated { vec![0.0; n * ff] } else { Vec::new() },
        }
    }
}

/// A small encoder of `kind` (Gemma 4's or Inkling's) with seeded random
/// weights, for tests: the CPU encoder against a plain reference here, the GPU
/// encoder against the CPU one in brisk-metal's tests. With `half` the
/// projections are F16 (values rounded to half); Gemma 4's projections are
/// clamped tightly enough that the clamps act.
pub fn test_model(kind: crate::vision::ProjectorKind, half: bool, seed: u64) -> VisionModel {
    use crate::model::Bytes;
    use crate::vision::{Clamp, Linear, ProjectorKind, VisionConfig, Weight};
    use std::sync::Arc;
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
        fn linear(&mut self, rows: usize, cols: usize, bias: bool, clamp: Option<Clamp>) -> Linear {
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
            Linear {
                weight,
                bias: if bias {
                    self.floats(rows, 0.2, 0.0)
                } else {
                    Floats::EMPTY
                },
                rows,
                cols,
                clamp,
            }
        }
    }
    let mut g = Gen {
        state: seed | 1,
        half,
        owned: Vec::new(),
        halves: Vec::new(),
    };
    let embd = 16usize;
    let ff = 24usize;
    let (patch, merge, side, layers, base, eps) = match kind {
        ProjectorKind::Gemma4V => (2u32, 3u32, 40u32, 2u32, 100.0f32, 1e-6f32),
        ProjectorKind::Gemma4UV => (6, 1, 10, 0, 100.0, 1e-6),
        // Muse Glimmer: 3 x 3-patch windows; five layers, so window layers, a fourth
        // (global) and a last (global) one
        ProjectorKind::MuseGlimmer => (2, 2, 3, 5, 10000.0, 1e-5),
        _ => (2, 2, 3, 2, 10000.0, 1e-5),
    };
    let config = VisionConfig {
        kind,
        embedding_dim: embd as u32,
        head_count: if layers == 0 { 1 } else { 2 },
        feed_forward_dim: if layers == 0 { 0 } else { ff as u32 },
        layer_count: layers,
        eps,
        patch_size: patch,
        merge,
        output_dim: 8,
        position_side: side,
        rope_base: base,
    };
    let p = patch as usize;
    let gemma = kind == ProjectorKind::Gemma4V;
    let clamp = |i: f32, o: f32| {
        if gemma {
            Some(Clamp {
                in_min: -i,
                in_max: i * 0.9,
                out_min: -o,
                out_max: o * 1.1,
            })
        } else {
            None
        }
    };
    let mut m = VisionModel {
        patch: g.linear(embd, 3 * p * p, kind == ProjectorKind::Gemma4UV, None),
        position: Floats::EMPTY,
        class: Floats::EMPTY,
        pre_ln_weight: Floats::EMPTY,
        pre_ln_bias: Floats::EMPTY,
        patch_norms: [(Floats::EMPTY, Floats::EMPTY); 3],
        std_bias: Floats::EMPTY,
        std_scale: Floats::EMPTY,
        layers: Vec::new(),
        post_ln_weight: Floats::EMPTY,
        post_ln_bias: Floats::EMPTY,
        merger_in: Linear::NONE,
        merger_mid: Linear::NONE,
        merger_out: Linear::NONE,
        owned: Vec::new(),
        keep_alive: None,
        config,
    };
    let side = side as usize;
    m.position = match kind {
        ProjectorKind::Inkling2V | ProjectorKind::MuseGlimmer => g.floats(side * side * embd, 1.0, 0.0),
        _ => g.floats(2 * side * embd, 1.0, 0.0),
    };
    if kind == ProjectorKind::Gemma4UV {
        let pd = 3 * p * p;
        m.patch_norms = [
            (g.floats(pd, 0.5, 1.0), g.floats(pd, 0.2, 0.0)),
            (g.floats(embd, 0.5, 1.0), g.floats(embd, 0.2, 0.0)),
            (g.floats(embd, 0.5, 1.0), g.floats(embd, 0.2, 0.0)),
        ];
    }
    if kind == ProjectorKind::Inkling2V {
        m.class = g.floats(embd, 1.0, 0.0);
    }
    if matches!(kind, ProjectorKind::Inkling2V | ProjectorKind::MuseGlimmer) {
        m.pre_ln_weight = g.floats(embd, 0.5, 1.0);
        m.pre_ln_bias = g.floats(embd, 0.2, 0.0);
    }
    if kind == ProjectorKind::MuseGlimmer {
        m.post_ln_weight = g.floats(embd, 0.5, 1.0);
        m.post_ln_bias = g.floats(embd, 0.2, 0.0);
    }
    if gemma {
        m.std_bias = g.floats(embd, 0.2, 0.0);
        m.std_scale = g.floats(embd, 0.5, 1.0);
    }
    for _ in 0..layers {
        let d = embd / 2;
        let mut l = VisionLayer::empty();
        l.ln1_weight = g.floats(embd, 0.5, 1.0);
        l.ln2_weight = g.floats(embd, 0.5, 1.0);
        let bias = !gemma;
        l.q = g.linear(embd, embd, bias, clamp(1.2, 1.0));
        l.k = g.linear(embd, embd, bias, clamp(1.2, 1.0));
        l.v = g.linear(embd, embd, bias, clamp(1.2, 1.0));
        l.out = g.linear(embd, embd, bias, clamp(0.5, 0.6));
        l.up = g.linear(ff, embd, bias, clamp(1.5, 0.8));
        l.down = g.linear(embd, ff, bias, clamp(0.7, 0.9));
        if gemma {
            l.gate = g.linear(ff, embd, false, clamp(1.5, 0.8));
            l.q_norm = g.floats(d, 0.5, 1.0);
            l.k_norm = g.floats(d, 0.5, 1.0);
            l.attn_post_norm = g.floats(embd, 0.5, 1.0);
            l.ffn_post_norm = g.floats(embd, 0.5, 1.0);
        } else {
            l.ln1_bias = g.floats(embd, 0.2, 0.0);
            l.ln2_bias = g.floats(embd, 0.2, 0.0);
            if kind == ProjectorKind::Inkling2V {
                l.ls1 = g.floats(embd, 0.5, 1.0);
                l.ls2 = g.floats(embd, 0.5, 1.0);
            }
        }
        m.layers.push(l);
    }
    if kind == ProjectorKind::Inkling2V {
        m.merger_in = g.linear(32, embd * 4, false, None);
        m.merger_out = g.linear(8, 32, false, None);
    } else if kind == ProjectorKind::MuseGlimmer {
        m.merger_in = g.linear(32, embd * 4, false, None);
        m.merger_mid = g.linear(24, 32, false, None);
        m.merger_out = g.linear(8, 24, false, None);
    } else {
        m.merger_out = g.linear(8, embd, false, None);
    }
    m.owned = std::mem::take(&mut g.owned);
    m.keep_alive = Some(Arc::new(g.halves));
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::{Linear, ProjectorKind, Weight};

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
        let x: Vec<f64> = match l.clamp {
            Some(c) => x.iter().map(|v| v.clamp(c.in_min as f64, c.in_max as f64)).collect(),
            None => x.to_vec(),
        };
        (0..l.rows)
            .map(|r| {
                let mut v = (0..l.cols).map(|k| weight(l, r, k) * x[k]).sum::<f64>();
                if let Some(c) = l.clamp {
                    v = v.clamp(c.out_min as f64, c.out_max as f64);
                }
                v + l.bias.as_slice().get(r).map_or(0.0, |&b| b as f64)
            })
            .collect()
    }

    fn layer_norm(x: &[f64], w: &Floats, b: &Floats, eps: f64) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let s = 1.0 / (var + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, v)| (v - mean) * s * w.as_slice()[i] as f64 + b.as_slice()[i] as f64)
            .collect()
    }

    fn rms(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let s = 1.0 / (ms + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, v)| v * s * w.get(i).map_or(1.0, |&w| w as f64))
            .collect()
    }

    fn gelu_tanh(x: f64) -> f64 {
        0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * x * (1.0 + 0.044715 * x * x)).tanh())
    }

    fn gelu_erf64(x: f64) -> f64 {
        // erf by its series (|x| is small here)
        let z = x / std::f64::consts::SQRT_2;
        let mut term = z;
        let mut sum = z;
        for k in 1..60 {
            term *= -z * z / k as f64;
            sum += term / (2 * k + 1) as f64;
        }
        0.5 * x * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * sum)
    }

    /// Rotates head v by positions (x, y): pairs per `mode`, angle pos * base^(-2i / (d/2)).
    fn rope(v: &mut [f64], x: f64, y: f64, base: f64, mode: RopeMode) {
        let d = v.len();
        for j in 0..d / 2 {
            let (pos, i) = if j < d / 4 { (x, j) } else { (y, j - d / 4) };
            let theta = pos * base.powf(-2.0 * i as f64 / (d / 2) as f64);
            let (a, b) = mode.pair(j, d);
            let (s, c) = theta.sin_cos();
            let (x0, x1) = (v[a], v[b]);
            v[a] = x0 * c - x1 * s;
            v[b] = x0 * s + x1 * c;
        }
    }

    fn patch_vec(px: &[f32], w: usize, h: usize, p: usize, x: usize, y: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
        let mut v = Vec::new();
        for ch in 0..3 {
            for ky in 0..p {
                for kx in 0..p {
                    v.push(f(px[(ch * h + y * p + ky) * w + x * p + kx] as f64));
                }
            }
        }
        v
    }

    /// The ViT blocks, plainly: tokens at (x, y) for the rotation. With `window`
    /// (Muse Glimmer's side), a token attends only to those of its own window
    /// (positions (x - 1, y - 1) divided by it) except on the global layers.
    fn blocks(m: &VisionModel, hs: &mut [Vec<f64>], pos: &[(f64, f64)], gemma: bool, window: Option<usize>) {
        let c = &m.config;
        let (embd, heads) = (c.embedding_dim as usize, c.head_count as usize);
        let d = embd / heads;
        let eps = c.eps as f64;
        let mode = if gemma {
            RopeMode::NeoxHalves
        } else {
            RopeMode::NormalHalves
        };
        let n = hs.len();
        let cell = |t: usize, win: usize| {
            let (x, y) = pos[t];
            ((x as usize - 1) / win, (y as usize - 1) / win)
        };
        for (li, l) in m.layers.iter().enumerate() {
            let windowed = window.filter(|_| !glimmer_global(li, m.layers.len()));
            let norm = |x: &[f64], w: &Floats, b: &Floats| {
                if gemma {
                    rms(x, w.as_slice(), eps)
                } else {
                    layer_norm(x, w, b, eps)
                }
            };
            let normed: Vec<Vec<f64>> = hs.iter().map(|h| norm(h, &l.ln1_weight, &l.ln1_bias)).collect();
            let mut q: Vec<Vec<f64>> = normed.iter().map(|x| apply(&l.q, x)).collect();
            let mut k: Vec<Vec<f64>> = normed.iter().map(|x| apply(&l.k, x)).collect();
            let mut v: Vec<Vec<f64>> = normed.iter().map(|x| apply(&l.v, x)).collect();
            for t in 0..n {
                for hh in 0..heads {
                    let r = hh * d..(hh + 1) * d;
                    if gemma {
                        let qn = rms(&q[t][r.clone()], l.q_norm.as_slice(), eps);
                        q[t][r.clone()].copy_from_slice(&qn);
                        let kn = rms(&k[t][r.clone()], l.k_norm.as_slice(), eps);
                        k[t][r.clone()].copy_from_slice(&kn);
                        let vn = rms(&v[t][r.clone()], &[], eps);
                        v[t][r.clone()].copy_from_slice(&vn);
                    }
                    rope(&mut q[t][r.clone()], pos[t].0, pos[t].1, c.rope_base as f64, mode);
                    rope(&mut k[t][r.clone()], pos[t].0, pos[t].1, c.rope_base as f64, mode);
                }
            }
            let scale = if gemma { 1.0 } else { 1.0 / (d as f64).sqrt() };
            let mut att = vec![vec![0.0; embd]; n];
            for hh in 0..heads {
                for i in 0..n {
                    let s: Vec<f64> = (0..n)
                        .map(|j| match windowed {
                            Some(win) if cell(i, win) != cell(j, win) => f64::NEG_INFINITY,
                            _ => (0..d).map(|r| q[i][hh * d + r] * k[j][hh * d + r]).sum::<f64>() * scale,
                        })
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for j in 0..n {
                        for r in 0..d {
                            att[i][hh * d + r] += e[j] / sum * v[j][hh * d + r];
                        }
                    }
                }
            }
            for t in 0..n {
                let mut o = apply(&l.out, &att[t]);
                for (i, s) in l.ls1.as_slice().iter().enumerate() {
                    o[i] *= *s as f64;
                }
                if !l.attn_post_norm.is_empty() {
                    o = rms(&o, l.attn_post_norm.as_slice(), eps);
                }
                for i in 0..embd {
                    hs[t][i] += o[i];
                }
                let x = norm(&hs[t], &l.ln2_weight, &l.ln2_bias);
                let up = apply(&l.up, &x);
                let act: Vec<f64> = if l.gate.is_none() {
                    up.iter().map(|&u| gelu_erf64(u)).collect()
                } else {
                    apply(&l.gate, &x)
                        .iter()
                        .zip(&up)
                        .map(|(&g, &u)| gelu_tanh(g) * u)
                        .collect()
                };
                let mut dn = apply(&l.down, &act);
                if !l.ffn_post_norm.is_empty() {
                    dn = rms(&dn, l.ffn_post_norm.as_slice(), eps);
                }
                for (i, s) in l.ls2.as_slice().iter().enumerate() {
                    dn[i] *= *s as f64;
                }
                for i in 0..embd {
                    hs[t][i] += dn[i];
                }
            }
        }
    }

    fn reference(m: &VisionModel, px: &[f32], w: usize, h: usize) -> Vec<f64> {
        let c = &m.config;
        let (embd, p, k) = (c.embedding_dim as usize, c.patch_size as usize, c.merge as usize);
        let (gx, gy) = (w / p, h / p);
        let side = c.position_side as usize;
        let table = m.position.as_slice();
        let eps = c.eps as f64;
        let mut out = Vec::new();
        match c.kind {
            ProjectorKind::Gemma4V => {
                let mut hs = Vec::new();
                let mut pos = Vec::new();
                for y in 0..gy {
                    for x in 0..gx {
                        let mut e = apply(&m.patch, &patch_vec(px, w, h, p, x, y, |v| 2.0 * v - 1.0));
                        for i in 0..embd {
                            e[i] += table[x * embd + i] as f64 + table[(side + y) * embd + i] as f64;
                        }
                        hs.push(e);
                        pos.push((x as f64, y as f64));
                    }
                }
                blocks(m, &mut hs, &pos, true, None);
                for by in 0..gy / k {
                    for bx in 0..gx / k {
                        let mut v = vec![0.0; embd];
                        for dy in 0..k {
                            for dx in 0..k {
                                for i in 0..embd {
                                    v[i] += hs[(by * k + dy) * gx + bx * k + dx][i];
                                }
                            }
                        }
                        let sc = (embd as f64).sqrt() / (k * k) as f64;
                        let v: Vec<f64> = (0..embd)
                            .map(|i| (v[i] * sc - m.std_bias.as_slice()[i] as f64) * m.std_scale.as_slice()[i] as f64)
                            .collect();
                        out.extend(apply(&m.merger_out, &rms(&v, &[], eps)));
                    }
                }
            }
            ProjectorKind::Gemma4UV => {
                let n = &m.patch_norms;
                for y in 0..gy {
                    for x in 0..gx {
                        let v = layer_norm(&patch_vec(px, w, h, p, x, y, |v| v), &n[0].0, &n[0].1, 1e-5);
                        let mut e = layer_norm(&apply(&m.patch, &v), &n[1].0, &n[1].1, 1e-5);
                        for i in 0..embd {
                            e[i] += table[x * embd + i] as f64 + table[(side + y) * embd + i] as f64;
                        }
                        let e = layer_norm(&e, &n[2].0, &n[2].1, 1e-5);
                        out.extend(apply(&m.merger_out, &rms(&e, &[], eps)));
                    }
                }
            }
            ProjectorKind::MuseGlimmer => {
                let mut hs = Vec::new();
                let mut pos = Vec::new();
                for y in 0..gy {
                    for x in 0..gx {
                        let mut e = apply(&m.patch, &patch_vec(px, w, h, p, x, y, |v| v));
                        let fy = ((y as f64 + 0.5) * side as f64 / gy as f64 - 0.5).max(0.0);
                        let fx = ((x as f64 + 0.5) * side as f64 / gx as f64 - 0.5).max(0.0);
                        let (y0, x0) = (fy.floor() as usize, fx.floor() as usize);
                        let (y1, x1) = ((y0 + 1).min(side - 1), (x0 + 1).min(side - 1));
                        let (dy, dx) = (fy - y0 as f64, fx - x0 as f64);
                        for i in 0..embd {
                            let t = |yy: usize, xx: usize| table[(yy * side + xx) * embd + i] as f64;
                            e[i] += t(y0, x0) * (1.0 - dx) * (1.0 - dy)
                                + t(y0, x1) * dx * (1.0 - dy)
                                + t(y1, x0) * (1.0 - dx) * dy
                                + t(y1, x1) * dx * dy;
                        }
                        hs.push(layer_norm(&e, &m.pre_ln_weight, &m.pre_ln_bias, eps));
                        pos.push((x as f64 + 1.0, y as f64 + 1.0));
                    }
                }
                blocks(m, &mut hs, &pos, false, Some(side));
                let hs: Vec<Vec<f64>> = hs
                    .iter()
                    .map(|e| layer_norm(e, &m.post_ln_weight, &m.post_ln_bias, eps))
                    .collect();
                for by in 0..gy / k {
                    for bx in 0..gx / k {
                        // channel by channel: the block's k^2 values of each channel together
                        let mut cat = vec![0.0; embd * k * k];
                        for dy in 0..k {
                            for dx in 0..k {
                                let t = (by * k + dy) * gx + bx * k + dx;
                                for (ch, &v) in hs[t].iter().enumerate() {
                                    cat[ch * k * k + dy * k + dx] = v;
                                }
                            }
                        }
                        let a: Vec<f64> = apply(&m.merger_in, &cat).into_iter().map(gelu_erf64).collect();
                        let b: Vec<f64> = apply(&m.merger_mid, &a).into_iter().map(gelu_erf64).collect();
                        out.extend(apply(&m.merger_out, &b));
                    }
                }
            }
            _ => {
                let mut hs = vec![m.class.as_slice().iter().map(|&v| v as f64).collect::<Vec<f64>>()];
                let mut pos = vec![(0.0, 0.0)];
                for y in 0..gy {
                    for x in 0..gx {
                        let mut e = apply(&m.patch, &patch_vec(px, w, h, p, x, y, |v| v));
                        // bilinear, half-pixel centres
                        let fy = ((y as f64 + 0.5) * side as f64 / gy as f64 - 0.5).max(0.0);
                        let fx = ((x as f64 + 0.5) * side as f64 / gx as f64 - 0.5).max(0.0);
                        let (y0, x0) = (fy.floor() as usize, fx.floor() as usize);
                        let (y1, x1) = ((y0 + 1).min(side - 1), (x0 + 1).min(side - 1));
                        let (dy, dx) = (fy - y0 as f64, fx - x0 as f64);
                        for i in 0..embd {
                            let t = |yy: usize, xx: usize| table[(yy * side + xx) * embd + i] as f64;
                            e[i] += t(y0, x0) * (1.0 - dx) * (1.0 - dy)
                                + t(y0, x1) * dx * (1.0 - dy)
                                + t(y1, x0) * (1.0 - dx) * dy
                                + t(y1, x1) * dx * dy;
                        }
                        hs.push(e);
                        pos.push((x as f64 + 1.0, y as f64 + 1.0));
                    }
                }
                let mut hs: Vec<Vec<f64>> = hs
                    .iter()
                    .map(|e| layer_norm(e, &m.pre_ln_weight, &m.pre_ln_bias, eps))
                    .collect();
                blocks(m, &mut hs, &pos, false, None);
                for by in 0..gy / k {
                    for bx in 0..gx / k {
                        let mut cat = Vec::new();
                        for dy in 0..k {
                            for dx in 0..k {
                                cat.extend_from_slice(&hs[1 + (by * k + dy) * gx + bx * k + dx]);
                            }
                        }
                        let mid: Vec<f64> = apply(&m.merger_in, &cat).into_iter().map(gelu_erf64).collect();
                        out.extend(apply(&m.merger_out, &mid));
                    }
                }
            }
        }
        out
    }

    fn pixels(w: usize, h: usize, seed: u64, range: (f32, f32)) -> Vec<f32> {
        let mut state = seed;
        (0..3 * w * h)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                range.0 + ((state >> 40) as f32 / (1u64 << 24) as f32) * (range.1 - range.0)
            })
            .collect()
    }

    #[test]
    fn cpu_encoders_match_plain_references() {
        // (kind, image, tokens): gemma4v 6 x 6 patches pooled to 2 x 2; gemma4uv 3 x 2 patches;
        // inkling 4 x 6 patches (the 3 x 3 positions resized), merged to 2 x 3.
        for (kind, w, h, tw, th) in [
            (ProjectorKind::Gemma4V, 12, 12, 2, 2),
            (ProjectorKind::Gemma4UV, 18, 12, 3, 2),
            (ProjectorKind::Inkling2V, 8, 12, 2, 3),
            // 8 x 6 patches in 3 x 3 windows (the last column and row partial), merged to 4 x 3
            (ProjectorKind::MuseGlimmer, 16, 12, 4, 3),
        ] {
            for half in [false, true] {
                let m = test_model(kind, half, 7);
                let range = if matches!(kind, ProjectorKind::Inkling2V | ProjectorKind::MuseGlimmer) {
                    (-1.0, 1.0)
                } else {
                    (0.0, 1.0)
                };
                let px = pixels(w, h, 99, range);
                let want = reference(&m, &px, w, h);
                let p = Pixels {
                    data: &px,
                    width: w,
                    height: h,
                };
                for threads in [1, 3] {
                    let got = Encoder::new(threads).encode(&m, &p).unwrap();
                    assert_eq!((got.width, got.height, got.dim), (tw, th, 8), "{kind:?}");
                    // (a gemma4v whose output is not E2B's or E4B's width is bidirectional)
                    assert_eq!(
                        got.bidirectional,
                        !matches!(kind, ProjectorKind::Inkling2V | ProjectorKind::MuseGlimmer)
                    );
                    for (i, (&g, &r)) in got.data.iter().zip(&want).enumerate() {
                        assert!(
                            (g as f64 - r).abs() < 3e-4 * (1.0 + r.abs()),
                            "{kind:?} half {half} at {i}: {g} vs {r}"
                        );
                    }
                }
                // not whole merged patches
                let unit = (m.config.patch_size * m.config.merge) as usize;
                let bad = Pixels {
                    data: &px[..3 * (w - 1) * h],
                    width: w - 1,
                    height: h,
                };
                assert!(Encoder::new(1).encode(&m, &bad).is_err(), "{kind:?} {unit}");
            }
        }
    }

    #[test]
    fn rotation_pairs_and_angles() {
        // Gemma 4: NeoX within each half; Inkling: adjacent pairs within each half
        assert_eq!(
            (0..4).map(|j| RopeMode::NeoxHalves.pair(j, 8)).collect::<Vec<_>>(),
            [(0, 2), (1, 3), (4, 6), (5, 7)]
        );
        assert_eq!(
            (0..4).map(|j| RopeMode::NormalHalves.pair(j, 8)).collect::<Vec<_>>(),
            [(0, 1), (2, 3), (4, 5), (6, 7)]
        );
        let a = angles_2d(&[3], &[5], 8, 100.0);
        // pair 1 at the column: 3 * 100^(-2/4); pair 3 at the row: 5 * 100^(-2/4)
        assert!(
            (a[2] - (3.0f32 * 0.1).cos()).abs() < 1e-6 && (a[7] - (5.0f32 * 0.1).sin()).abs() < 1e-6,
            "{a:?}"
        );
        assert_eq!(&a[0..2], &[3.0f32.cos(), 3.0f32.sin()]);
        // the pooling sums in order then divides; the merge's order
        let x: Vec<f32> = (0..36).map(|v| v as f32).collect(); // 6 x 6 grid of 1-wide rows
        assert_eq!(average_pool(&x, 6, 6, 3, 1), vec![7.0, 10.0, 25.0, 28.0]);
        let x: Vec<f32> = (0..8).map(|v| v as f32).collect(); // 4 x 2 grid
        assert_eq!(
            merge_blocks(&x, 4, 2, 2, 1),
            vec![0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]
        );
        assert!((gelu_erf(1.0) - 0.841_344_7).abs() < 1e-6);
    }
}
