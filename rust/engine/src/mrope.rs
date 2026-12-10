//! Rotary positions once an image is in the sequence: Qwen3.5's and Qwen4's
//! interleaved multi-section RoPE (llama.cpp's IMROPE), placed as llama.cpp's
//! libmtmd places an image's tokens.
//!
//! Each rotary pair takes one of four positions by its section: time, row,
//! column or an extra one (`angles`). A text token has all of them at its
//! position, which is plain NeoX RoPE; so until a sequence holds an image
//! the sessions build their rotary tables as they always did, and these
//! positions are not consulted. An image of w x h merged patches starting at
//! cache slot s gets time p0 (the position a text token at s would have), row
//! p0 + y, column p0 + x and extra 0 for its token (y, x); the next text
//! token is at p0 + max(w, h), not s + w h, so positions fall behind slots
//! after an image. The cache keeps one slot per token, in sequence order,
//! which is also the attention's causal order (llama.cpp masks by time, then
//! by (row, column) within an image: the same order).

/// A token's rotary position: time, row, column, extra.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pos {
    pub t: i32,
    pub y: i32,
    pub x: i32,
    pub e: i32,
}

impl Pos {
    /// A text token's (llama.cpp expands a token's position to [p, p, p, 0]).
    pub fn text(p: i32) -> Pos {
        Pos { t: p, y: p, x: p, e: 0 }
    }
}

/// The positions of a session's cache slots, from the first image on.
#[derive(Debug, Clone)]
pub struct Positions {
    /// The first slot holding an image token; usize::MAX for none (`new`).
    first: usize,
    /// Per slot from `first`: its position and the position of a text token after it.
    slots: Vec<(Pos, i32)>,
}

impl Default for Positions {
    fn default() -> Positions {
        Positions::new()
    }
}

impl Positions {
    pub fn new() -> Positions {
        Positions {
            first: usize::MAX,
            slots: Vec::new(),
        }
    }

    /// Whether any slot before `end` holds an image (or follows one).
    pub fn active_before(&self, end: usize) -> bool {
        self.first < end
    }

    pub fn first(&self) -> usize {
        self.first
    }

    /// The position after slot `slot` (where a text token at slot + 1 goes).
    fn next_after(&self, slot: usize) -> i32 {
        if slot < self.first {
            slot as i32 + 1
        } else {
            self.slots[slot - self.first].1
        }
    }

    /// The time position a token at `slot` starts from.
    fn start_at(&self, slot: usize) -> i32 {
        if slot == 0 { 0 } else { self.next_after(slot - 1) }
    }

    /// Slot `slot`'s position.
    pub fn at(&self, slot: usize) -> Pos {
        if slot < self.first {
            Pos::text(slot as i32)
        } else {
            self.slots[slot - self.first].0
        }
    }

    fn set(&mut self, slot: usize, pos: Pos, next: i32) {
        let i = slot - self.first;
        if i == self.slots.len() {
            self.slots.push((pos, next));
        } else {
            self.slots[i] = (pos, next);
        }
    }

    /// Records n text tokens at slots [slot, slot + n) (only needed once an image came first).
    pub fn place_text(&mut self, slot: usize, n: usize) {
        if !self.active_before(slot + n) {
            return;
        }
        self.slots.truncate(slot.saturating_sub(self.first));
        for s in slot..slot + n {
            if s < self.first {
                continue;
            }
            let p = self.start_at(s);
            self.set(s, Pos::text(p), p + 1);
        }
    }

    /// Records an image of width x height tokens (raster order) at slots from `slot`.
    pub fn place_image(&mut self, slot: usize, width: usize, height: usize) {
        if self.first > slot {
            // the slots before keep their implicit text positions
            self.first = slot;
            self.slots.clear();
        }
        self.slots.truncate(slot - self.first);
        let p0 = self.start_at(slot);
        let next = p0 + width.max(height) as i32;
        for i in 0..width * height {
            let pos = Pos {
                t: p0,
                y: p0 + (i / width) as i32,
                x: p0 + (i % width) as i32,
                e: 0,
            };
            self.set(slot + i, pos, next);
        }
    }

    /// Forgets the slots from `position` on.
    pub fn rollback(&mut self, position: usize) {
        if position <= self.first {
            self.first = usize::MAX;
            self.slots.clear();
        } else {
            self.slots.truncate(position - self.first);
        }
    }
}

/// The rotary table of one token: dim / 2 (cos, sin) pairs, each times
/// `attn_factor`. Pair i's angle is its section's position times scale,
/// times base^(-2i / dim), built by repeated multiplication as llama.cpp's
/// rope cache is (and as the sessions' plain tables are: a text token gives
/// the same floats). Sections: pair i is in sector i % (s0 + s1 + s2 + s3);
/// sector % 3 == 1 below 3 s1 takes the row, == 2 below 3 s2 the column, == 0
/// below 3 s0 the time, any other the extra position.
pub fn angles(pos: Pos, sections: [u32; 4], dim: usize, base: f32, scale: f32, attn_factor: f32, out: &mut [f32]) {
    let theta_scale = base.powf(-2.0f32 / dim as f32);
    let mut tt = pos.t as f32 * scale;
    let mut ty = pos.y as f32 * scale;
    let mut tx = pos.x as f32 * scale;
    let mut te = pos.e as f32 * scale;
    let [s0, s1, s2, s3] = sections.map(|s| s as usize);
    let sect_dims = (s0 + s1 + s2 + s3).max(1);
    for i in 0..dim / 2 {
        let sector = i % sect_dims;
        let theta = if sector % 3 == 1 && sector < 3 * s1 {
            ty
        } else if sector % 3 == 2 && sector < 3 * s2 {
            tx
        } else if sector % 3 == 0 && sector < 3 * s0 {
            tt
        } else {
            te
        };
        let (sin, cos) = crate::sin_cos(theta);
        out[2 * i] = cos * attn_factor;
        out[2 * i + 1] = sin * attn_factor;
        tt *= theta_scale;
        ty *= theta_scale;
        tx *= theta_scale;
        te *= theta_scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_place_as_mtmd_does() {
        let mut p = Positions::new();
        p.place_text(0, 3);
        assert!(!p.active_before(3));
        p.place_image(3, 4, 2); // 8 tokens, the next text at 3 + 4
        assert!(p.active_before(4));
        assert_eq!(p.at(2), Pos::text(2));
        assert_eq!(p.at(3), Pos { t: 3, y: 3, x: 3, e: 0 });
        assert_eq!(p.at(4), Pos { t: 3, y: 3, x: 4, e: 0 });
        assert_eq!(p.at(10), Pos { t: 3, y: 4, x: 6, e: 0 });
        p.place_text(11, 2);
        assert_eq!(p.at(11), Pos::text(7));
        assert_eq!(p.at(12), Pos::text(8));
        // a second image after the text
        p.place_image(13, 2, 3);
        assert_eq!(p.at(13), Pos { t: 9, y: 9, x: 9, e: 0 });
        assert_eq!(
            p.at(18),
            Pos {
                t: 9,
                y: 11,
                x: 10,
                e: 0
            }
        );
        p.place_text(19, 1);
        assert_eq!(p.at(19), Pos::text(12));
        // rolling back into the text after the first image keeps its positions
        p.rollback(12);
        p.place_text(12, 1);
        assert_eq!(p.at(12), Pos::text(8));
        // and back before it forgets the image
        p.rollback(3);
        assert!(!p.active_before(100));
        p.place_text(3, 1);
        assert_eq!(p.at(3), Pos::text(3));
    }

    #[test]
    fn text_angles_are_plain_rope() {
        let sections = [11, 11, 10, 0];
        let mut a = vec![0.0f32; 64];
        let mut b = vec![0.0f32; 64];
        for p in [0, 1, 17, 1000] {
            // (a base the compiler cannot fold: its powf may differ from the C library's by an ulp)
            let base = std::hint::black_box(1e7f32);
            angles(Pos::text(p), sections, 64, base, 1.0, 1.0, &mut a);
            let theta_scale = base.powf(-2.0f32 / std::hint::black_box(64) as f32);
            let mut theta = p as f32;
            for i in 0..32 {
                let (s, c) = crate::sin_cos(theta);
                b[2 * i] = c;
                b[2 * i + 1] = s;
                theta *= theta_scale;
            }
            assert_eq!(a, b);
        }
        // an image token's pairs take the row and column by the interleaved sections
        angles(
            Pos { t: 5, y: 7, x: 9, e: 0 },
            sections,
            64,
            std::hint::black_box(1.0),
            1.0,
            1.0,
            &mut a,
        );
        // (base 1: every pair's angle is its position)
        let cos = |p: f32| crate::sin_cos(std::hint::black_box(p)).1;
        assert_eq!(a[0], cos(5.0));
        assert_eq!(a[2], cos(7.0));
        assert_eq!(a[4], cos(9.0));
        assert_eq!(a[6], cos(5.0));
        assert_eq!(a[2 * 31], cos(7.0)); // sector 31: % 3 == 1, below 33
    }
}
