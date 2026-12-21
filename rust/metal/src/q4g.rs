//! Q4G: a Q4_K matrix whose every super-block has one scale and one minimum
//! (Muse Glimmer's quantisation-aware weights, all 418 of its Q4_K tensors),
//! repacked at load with its weights exact. A row holds each super-block's 128
//! nibble bytes as Q4_K holds them, then a float bias per super-block
//! (-dmin * min), then a half scale (d * scale), padded to 16 bytes: 134 bytes
//! per 256 weights against Q4_K's 144, so a token reads 7% fewer. The kernels
//! read it as format 10 (`q4g_row_bytes` and its neighbours in kernels.metal).

use std::sync::atomic::{AtomicBool, Ordering};

use brisk_kernels::half::{float_to_half, half_to_float};

const BLOCK: usize = 144;

/// Bytes per row of `cols` columns (kernels.metal's q4g_row_bytes).
pub(crate) fn row_bytes(cols: usize) -> usize {
    (cols / 2 + cols / 256 * 6).div_ceil(16) * 16
}

/// A Q4_K super-block's sub-block scale and minimum, when all eight are equal.
fn uniform(blk: &[u8]) -> Option<(u32, u32)> {
    let sc = &blk[4..16];
    let get = |j: usize| -> (u8, u8) {
        if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            (
                (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
            )
        }
    };
    let first = get(0);
    (1..8)
        .all(|j| get(j) == first)
        .then_some((first.0 as u32, first.1 as u32))
}

/// One row: false if a super-block has more than one scale or minimum, or its
/// scale times d is not a half.
fn repack_row(src: &[u8], cols: usize, dst: &mut [u8]) -> bool {
    let supers = cols / 256;
    let (codes, tail) = dst.split_at_mut(cols / 2);
    let (biases, rest) = tail.split_at_mut(supers * 4);
    let scales = &mut rest[..supers * 2];
    for s in 0..supers {
        let blk = &src[s * BLOCK..][..BLOCK];
        let Some((sc, mn)) = uniform(blk) else {
            return false;
        };
        let d = half_to_float(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = half_to_float(u16::from_le_bytes([blk[2], blk[3]]));
        let scale = d * sc as f32; // exact: an 11-bit by 6-bit product
        let h = float_to_half(scale);
        if half_to_float(h) != scale {
            return false;
        }
        let bias = -(dmin * mn as f32); // exact likewise
        codes[s * 128..][..128].copy_from_slice(&blk[16..]);
        biases[s * 4..][..4].copy_from_slice(&bias.to_le_bytes());
        scales[s * 2..][..2].copy_from_slice(&h.to_le_bytes());
    }
    true
}

/// Repacks `rows` Q4_K rows of `cols` columns (`cols` a multiple of 256) into
/// `dst` (`row_bytes(cols) * rows` bytes, zeroed); false, `dst` partly
/// written, when the matrix does not qualify. Rows are split over the cores.
pub(crate) fn repack(src: &[u8], rows: usize, cols: usize, dst: &mut [u8]) -> bool {
    let (sb, db) = (cols / 256 * BLOCK, row_bytes(cols));
    assert!(src.len() >= rows * sb && dst.len() >= rows * db);
    // The first row alone first: most Q4_K files fail there at once.
    if rows == 0 || !repack_row(&src[..sb], cols, &mut dst[..db]) {
        return rows == 0;
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = (rows - 1).div_ceil(threads).max(1);
    let ok = AtomicBool::new(true);
    std::thread::scope(|scope| {
        for (i, chunk) in dst[db..rows * db].chunks_mut(per * db).enumerate() {
            let (ok, first) = (&ok, 1 + i * per);
            scope.spawn(move || {
                for (j, out) in chunk.chunks_mut(db).enumerate() {
                    if !ok.load(Ordering::Relaxed) {
                        return;
                    }
                    let r = first + j;
                    if !repack_row(&src[r * sb..][..sb], cols, out) {
                        ok.store(false, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    ok.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repacks_uniform_blocks_and_refuses_others() {
        let cols = 512;
        let mut src = vec![0u8; 2 * 2 * BLOCK];
        for (i, blk) in src.chunks_mut(BLOCK).enumerate() {
            blk[0..2].copy_from_slice(&float_to_half(0.01 * (i + 1) as f32).to_le_bytes());
            blk[2..4].copy_from_slice(&float_to_half(0.003).to_le_bytes());
            let (sc, mn) = (1u8, 37u8);
            // sub-blocks 0-3 in the low 6 bits of bytes 0-7, 4-7 in the nibbles of bytes 8-11
            // and the top bits of bytes 0-7
            for j in 0..4 {
                blk[4 + j] = sc | ((sc >> 4) << 6);
                blk[8 + j] = mn | ((mn >> 4) << 6);
                blk[12 + j] = (sc & 0xF) | ((mn & 0xF) << 4);
            }
            for (k, b) in blk[16..].iter_mut().enumerate() {
                *b = (k * 7 + i) as u8;
            }
        }
        for blk in src.chunks(BLOCK) {
            assert_eq!(uniform(blk), Some((1, 37)));
        }
        let mut dst = vec![0u8; 2 * row_bytes(cols)];
        assert!(repack(&src, 2, cols, &mut dst));
        let row = &dst[row_bytes(cols)..];
        assert_eq!(&row[128..256], &src[3 * BLOCK + 16..4 * BLOCK]);
        let bias = f32::from_le_bytes(row[cols / 2 + 4..][..4].try_into().unwrap());
        assert_eq!(bias, -(half_to_float(float_to_half(0.003)) * 37.0));
        let scale = u16::from_le_bytes(row[cols / 2 + 8 + 2..][..2].try_into().unwrap());
        assert_eq!(scale, float_to_half(0.04));
        // a second scale in one super-block
        src[3 * BLOCK + 5] ^= 2;
        assert!(!repack(&src, 2, cols, &mut dst));
    }
}
