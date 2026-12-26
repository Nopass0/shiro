//! RGB region proposal and sampling. Independent of the simulation state.
use super::render::{F, H, W};

pub(super) const SIDE: usize = 12;
pub(super) const CROP: usize = SIDE * SIDE * 3;
pub(super) const GEOM: usize = 8;
pub(super) const INPUT: usize = CROP + GEOM;

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Region {
    pub left: usize,
    pub top: usize,
    pub right: usize,
    pub bottom: usize,
    count: usize,
}
impl Region {
    pub fn width(self) -> usize {
        self.right - self.left
    }
    pub fn height(self) -> usize {
        self.bottom - self.top
    }
    pub fn center(self) -> (f32, f32) {
        (
            (self.left + self.right) as f32 * 0.5,
            (self.top + self.bottom) as f32 * 0.5,
        )
    }
    fn join(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
            count: self.count + other.count,
        }
    }
    fn adjacent(self, other: Self) -> bool {
        let h = self.height().max(other.height());
        let distance = self
            .left
            .saturating_sub(other.right)
            .max(other.left.saturating_sub(self.right));
        let overlap = (self.right.min(other.right)).saturating_sub(self.left.max(other.left));
        overlap <= 2
            && distance <= h / 6 + 1
            && self.top.abs_diff(other.top) <= h / 4 + 1
            && self.bottom.abs_diff(other.bottom) <= h / 4 + 1
    }

    pub fn features(self, rgb: &[u8]) -> [f32; INPUT] {
        let mut result = [0.; INPUT];
        let (x, y) = self.center();
        let w = self.width() as f32;
        let h = self.height() as f32;
        let step = w.max(h) * 2.12 / SIDE as f32;
        for j in 0..SIDE {
            let yy =
                (y + (j as f32 + 0.5 - SIDE as f32 * 0.5) * step).clamp(0., H as f32 - 1.) as usize;
            for i in 0..SIDE {
                let xx = (x + (i as f32 + 0.5 - SIDE as f32 * 0.5) * step).clamp(0., W as f32 - 1.)
                    as usize;
                let src = (yy * W + xx) * 3;
                let dst = (j * SIDE + i) * 3;
                for c in 0..3 {
                    result[dst + c] = rgb[src + c] as f32 * (2. / 255.) - 1.;
                }
            }
        }
        result[CROP..].copy_from_slice(&[
            (x - W as f32 * 0.5) / F,
            (H as f32 * 0.5 - y) / F,
            w * 3. / F,
            h * 3. / F,
            ((w - h) / (h + w)) * 2.,
            self.count as f32 / (w * h),
            f32::from(self.left == 0 || self.right == W),
            f32::from(self.top == 0 || self.bottom == H),
        ]);
        result
    }
}

pub(super) struct Sensor {
    mask: Vec<u8>,
    stack: Vec<usize>,
    regions: Vec<Region>,
}
impl Default for Sensor {
    fn default() -> Self {
        Self {
            mask: vec![0; W * H],
            stack: Vec::with_capacity(4096),
            regions: Vec::with_capacity(24),
        }
    }
}
impl Sensor {
    pub fn scan(&mut self, rgb: &[u8]) -> &[Region] {
        self.regions.clear();
        if rgb.len() != W * H * 3 {
            return &self.regions;
        }
        let mut possible = 0usize;
        for (dst, pixel) in self.mask.iter_mut().zip(rgb.chunks_exact(3)) {
            let [r, g, b] = [pixel[0], pixel[1], pixel[2]];
            *dst = u8::from(
                r >= 196 && g >= 106 && b <= 121 && r > g.saturating_add(12) && g > b + 28,
            );
            possible += usize::from(*dst);
        }
        if !(5..=W * H / 2).contains(&possible) {
            return &self.regions;
        }
        for pos in 0..W * H {
            if self.mask[pos] == 0 {
                continue;
            }
            self.mask[pos] = 0;
            self.stack.push(pos);
            let mut a = Region {
                left: W,
                top: H,
                ..Default::default()
            };
            while let Some(id) = self.stack.pop() {
                let x = id % W;
                let y = id / W;
                a.count += 1;
                a.left = a.left.min(x);
                a.right = a.right.max(x + 1);
                a.top = a.top.min(y);
                a.bottom = a.bottom.max(y + 1);
                for yy in y.saturating_sub(1)..=(y + 1).min(H - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(W - 1) {
                        let k = yy * W + xx;
                        if self.mask[k] != 0 {
                            self.stack.push(k);
                            self.mask[k] = 0;
                        }
                    }
                }
            }
            if a.count < 5 || a.height() < 3 || a.width() < 2 {
                continue;
            }
            // At oblique angles a dark corner post separates two panes.
            if let Some(b) = self.regions.iter_mut().find(|other| a.adjacent(**other)) {
                *b = a.join(*b);
            } else {
                self.regions.push(a);
            }
            if self.regions.len() > 80 {
                self.regions.clear();
                break;
            }
        }
        self.regions
            .retain(|a| a.height() <= H - 4 && a.width() < W / 2 && a.width() * 4 >= a.height());
        &self.regions
    }
}

// Twelve horizontal bands capture the gradients of sky, water and islands.
// These aggregates work even when every lantern is out of the field of view.
pub(super) const BANDS: usize = 12;
pub(super) const PROFILE: usize = BANDS * 6;
pub(super) fn horizon_features(rgb: &[u8]) -> [f32; PROFILE] {
    debug_assert_eq!(rgb.len(), W * H * 3);
    let mut data = [0.; PROFILE];
    for (n, output) in data.chunks_exact_mut(6).enumerate() {
        let mut mean = [0.; 3];
        let mut squares = [0.; 3];
        let mut count = 0.;
        for y in (n * H / BANDS + 3..(n + 1) * H / BANDS).step_by(6) {
            for x in (4..W).step_by(8) {
                let index = 3 * (y * W + x);
                for j in 0..3 {
                    let v = rgb[index + j] as f32 * (1. / 127.5) - 1.;
                    mean[j] += v;
                    squares[j] += v * v;
                }
                count += 1.;
            }
        }
        for j in 0..3 {
            let average = mean[j] / count;
            output[j] = average;
            output[j + 3] = (squares[j] / count - average * average).max(0.).sqrt();
        }
    }
    data
}
