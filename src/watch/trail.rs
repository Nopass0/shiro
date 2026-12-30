//! Visual memory exercise. The solver sees only RGB and layout bounds.
//! No recognized word, seed, selected tile index or answer enters the matcher.
use super::exemplar::{features, score, BoxPx, Exact, Example, View};

pub const W: usize = 820;
pub const H: usize = 588;
pub const COL: usize = 15;
pub const ROW: usize = 6;
pub const COUNT: usize = COL * ROW;
pub const BOARD: BoxPx = [20, 164, 800, 512];
pub const REFERENCE: BoxPx = [34, 87, 84, 137];
pub const STEPS: usize = 12;
pub const STROKE: [u8; 3] = [18, 65, 81];
pub const PAPER: [u8; 3] = [238, 245, 244];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Find,
    Missing,
    Twins,
    Stale,
}

#[derive(Clone, Copy)]
pub struct Puzzle {
    pub seed: u32,
    pub kind: Kind,
}

fn mix(mut x: u32) -> u32 {
    x = x.wrapping_mul(747796405).wrapping_add(2891336453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277803737);
    (x >> 22) ^ x
}

pub fn area(index: usize) -> BoxPx {
    let x = 21 + index % COL * 52;
    let y = 168 + index / COL * 58;
    [x, y, x + 50, y + 50]
}
pub fn selected(x: usize, y: usize) -> Option<usize> {
    (0..COUNT).find(|i| {
        let [l, t, r, b] = area(*i);
        (l..r).contains(&x) && (t..b).contains(&y)
    })
}

impl Puzzle {
    pub fn page(&self) -> usize {
        5 + mix(self.seed ^ 81) as usize % 7
    }
    pub fn goal(&self) -> usize {
        mix(self.seed ^ 755) as usize % COUNT
    }
    fn key(&self) -> u32 {
        mix(self.seed ^ 442292)
    }
    pub fn seat(&self, shift: bool) -> usize {
        (self.goal() + if shift { 17 } else { 0 }) % COUNT
    }
    fn tile(&self, page: usize, i: usize, shift: bool) -> Option<u32> {
        if self.kind != Kind::Missing && self.page() == page {
            let seat = self.seat(shift);
            if i == seat || (self.kind == Kind::Twins && i == (self.goal() + 31) % COUNT) {
                return None;
            }
        }
        // Similar outlines, different interiors. All tiles are drawn with
        // the same algorithm. One in four also shares the outer contours.
        let word = mix(self
            .seed
            .wrapping_add(((page * COUNT + i + 1) as u32).wrapping_mul(709)));
        Some(if word & 3 == 0 {
            (word & !0xF0) | (self.key() & 0xF0)
        } else {
            word
        })
    }

    pub fn draw(&self, rgb: &mut [u8], page: usize, shift: bool) {
        fill(rgb, REFERENCE, PAPER);
        glyph(rgb, REFERENCE, self.key());
        fill(rgb, BOARD, [207, 224, 224]);
        for i in 0..COUNT {
            let b = area(i);
            fill(rgb, b, PAPER);
            let other = self.tile(page, i, shift);
            glyph(rgb, b, other.unwrap_or_else(|| self.key()));
            // Degenerate glyphs can be identical even for different bit strings.
            // Only in that case, perturb the interior of the distractor.
            if other.is_some() && same_tile(rgb, REFERENCE, b) {
                let [x, y, ..] = b;
                let k = ((y + 9) * W + x + 9) * 3;
                let c = if rgb[k] == PAPER[0] { STROKE } else { PAPER };
                fill(rgb, [x + 9, y + 9, x + 12, y + 12], c);
            }
        }
    }
}

fn same_tile(rgb: &[u8], [x, y, ..]: BoxPx, [a, b, ..]: BoxPx) -> bool {
    (8..42).all(|j| {
        let l = (W * (y + j) + x + 8) * 3;
        let r = (W * (b + j) + a + 8) * 3;
        rgb[l..l + 34 * 3] == rgb[r..r + 34 * 3]
    })
}

pub fn unchanged(old: &[u8], new: &[u8]) -> bool {
    if old.len() != W * H * 3 || new.len() != old.len() {
        return false;
    }
    [BOARD, REFERENCE].into_iter().all(|[l, t, r, b]| {
        (t..b).all(|y| {
            let row = (y * W + l) * 3..(y * W + r) * 3;
            old[row.clone()] == new[row]
        })
    })
}

fn fill(rgb: &mut [u8], [l, t, r, b]: BoxPx, col: [u8; 3]) {
    for y in t..b {
        for p in rgb[(y * W + l) * 3..(y * W + r) * 3].chunks_exact_mut(3) {
            p.copy_from_slice(&col);
        }
    }
}

fn glyph(rgb: &mut [u8], bbox: BoxPx, word: u32) {
    // Lines branch from a connected central axis. Keep anti-aliased text
    // and all clickable decoration outside the demonstrated 50 by 50 crop.
    let (left, top) = (bbox[0] + 8, bbox[1] + 8);
    let mut line = |x: usize, y: usize, w: usize, h: usize| {
        fill(rgb, [left + x, top + y, left + x + w, top + y + h], STROKE);
    };
    let h = if word & 32 != 0 { 12 } else { 18 };
    let axis = if word & 16 != 0 { 12 } else { 18 };
    line(axis, 0, 4, 34);
    line(0, h, 34, 4);
    for i in 0..4 {
        let horiz = (word >> (i * 5 + 8)) & 1 == 1;
        let bottom = i & 2 != 0;
        let right = i & 1 != 0;
        let a = if right { axis + 4 } else { 0 };
        let b = if bottom { h + 4 } else { 0 };
        let w = if right { 34 - a } else { axis };
        let rows = if bottom { 34 - b } else { h };
        let outer = (word >> (i * 5 + 9)) & 1 == 1;
        let cross = (word >> (i * 5 + 10)) & 1 == 1;
        let fill_corner = (word >> (i * 5 + 11)) & 1 == 1;
        let weight = if (word >> (i * 5 + 12)) & 1 == 1 {
            6
        } else {
            4
        };
        let x = if right == outer { a + w - weight } else { a };
        let y = if bottom == outer {
            b + rows - weight
        } else {
            b
        };
        if horiz || cross {
            line(a, y, w, weight);
        }
        if !horiz || cross {
            line(x, b, weight, rows);
        }
        if fill_corner {
            line(a + (w - 4) / 2, b + (rows - 4) / 2, 4, 4);
        }
    }
    if word & 64 != 0 {
        line(0, h - 4, 5, 10);
    }
    if word & 128 != 0 {
        line(axis - 4, 29, 10, 5);
    }
}

pub fn demonstrate(rgb: &[u8]) -> Option<Example> {
    Example::learn(&View::new(rgb, W, H)?, REFERENCE)
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Step {
    Next,
    Choose(BoxPx),
    Stop,
}
pub fn step(example: &Example, rgb: &[u8]) -> Step {
    let Some(v) = View::new(rgb, W, H) else {
        return Step::Stop;
    };
    // The exercise promises that one whole card, including its one-colour
    // frame, is identical. Compare every cell by the learned shape function
    // and independently confirm the match over the full board, byte by byte.
    let mut best = (f32::NEG_INFINITY, [0; 4]);
    let mut second = f32::NEG_INFINITY;
    for i in 0..COUNT {
        let b = area(i);
        let Some(candidate) = super::exemplar::Mark::describe(&v, b) else {
            return Step::Stop;
        };
        let value = score(&features(&example.mark, &candidate));
        if value > best.0 {
            second = best.0;
            best = (value, b);
        } else {
            second = second.max(value);
        }
    }
    if best.0 < -0.00002 {
        return Step::Next;
    }
    match example.exact(&v, BOARD) {
        Exact::No => Step::Next,
        Exact::One(b) if b == best.1 && best.0 > second + 0.00001 => Step::Choose(b),
        _ => Step::Stop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decision_follows_the_pixels_and_rejects_copies() {
        let mut rgb = vec![255; W * H * 3];
        let mut p = Puzzle {
            seed: 891,
            kind: Kind::Find,
        };
        p.draw(&mut rgb, 0, false);
        let ex = demonstrate(&rgb).unwrap();
        assert_eq!(step(&ex, &rgb), Step::Next);
        assert_eq!(step(&ex, &rgb[0..900]), Step::Stop);
        for shifted in [false, true] {
            let mut second = rgb.clone();
            p.draw(&mut second, p.page(), shifted);
            assert!(!unchanged(&rgb, &second));
            let cell = area(p.seat(shifted));
            assert_eq!(step(&ex, &second), Step::Choose(cell));
            assert_eq!(selected(cell[0] + 25, cell[1] + 25), Some(p.seat(shifted)));
            rgb = second;
        }
        p.kind = Kind::Twins;
        p.draw(&mut rgb, p.page(), false);
        assert_eq!(step(&ex, &rgb), Step::Stop);
        p.kind = Kind::Missing;
        p.draw(&mut rgb, p.page(), false);
        assert_eq!(step(&ex, &rgb), Step::Next);
    }
    #[test]
    fn only_the_board_and_sample_change_the_verdict() {
        let rgb = vec![0; W * H * 3];
        let mut other = rgb.clone();
        other[2] = 2;
        assert!(unchanged(&rgb, &other));
        other[(REFERENCE[1] * W + REFERENCE[0]) * 3] = 3;
        assert!(!unchanged(&rgb, &other));
        assert!(!unchanged(&[], &[]));
    }
}
