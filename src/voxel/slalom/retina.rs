//! Observation path. It has no reference to the simulation or its geometry.
//! The colour token swaps the order of the first two regions.
use super::super::{
    motion::{Decision, Motion},
    render::{H, W},
};
pub const WIDTH: usize = 128;
pub const HEIGHT: usize = 72;
const SIZE: usize = WIDTH * HEIGHT * 3;
pub const EYES: usize = 56;
pub const OBS: usize = EYES + 112 + 6;

#[derive(Default, Clone, Copy, Debug)]
struct Region {
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
    count: usize,
    mx: usize,
    my: usize,
    xx: usize,
    yy: usize,
    xy: usize,
    base: usize,
    head: usize,
    ms: usize,
    mt: usize,
}
impl Region {
    fn push(&mut self, x: usize, y: usize) {
        if self.count == 0 {
            self.left = x;
            self.right = x;
            self.top = y;
            self.bottom = y;
        }
        self.left = self.left.min(x);
        self.right = self.right.max(x);
        self.top = self.top.min(y);
        self.bottom = self.bottom.max(y);
        self.count += 1;
        self.mx += x;
        self.my += y;
        self.xx += x * x;
        self.yy += y * y;
        self.xy += x * y;
        if y > 47 {
            self.base += 1;
            self.ms += x;
        }
        if y < 17 {
            self.head += 1;
            self.mt += x;
        }
    }
    fn summary(self) -> [f32; 16] {
        if self.count == 0 {
            return [0.; 16];
        }
        let n = self.count as f32;
        let x = self.mx as f32 / n;
        let y = self.my as f32 / n;
        let sx = (self.xx as f32 / n - x * x).max(0.).sqrt();
        let sy = (self.yy as f32 / n - y * y).max(0.).sqrt();
        let span = (self.right - self.left + 1) as f32;
        let ht = (self.bottom - self.top + 1) as f32;
        [
            1.,
            (self.left as f32 - 63.5) / 64.,
            (self.right as f32 - 63.5) / 64.,
            (self.top as f32 - 35.5) / 36.,
            (self.bottom as f32 - 35.5) / 36.,
            (x - 63.5) / 64.,
            (y - 35.5) / 36.,
            sx / 36.,
            sy / 24.,
            (self.xy as f32 / n - x * y) / 600.,
            (n / 200.).sqrt().min(3.),
            (n / (span * ht)).min(1.),
            (self.base as f32 / n).sqrt(),
            (self.head as f32 / n).sqrt(),
            if self.base > 0 {
                (self.ms as f32 / self.base as f32 - 63.5) / 64.
            } else {
                0.
            },
            if self.head > 0 {
                (self.mt as f32 / self.head as f32 - 63.5) / 64.
            } else {
                0.
            },
        ]
    }
}

#[derive(Clone)]
pub struct Retina {
    rgb: Box<[u8]>,
    core: Motion,
    last: Decision,
    pub base: Decision,
    pub vector: [f32; OBS],
}

impl Default for Retina {
    fn default() -> Self {
        Self {
            rgb: vec![0; SIZE].into_boxed_slice(),
            core: Motion::for_slalom(),
            last: Decision::default(),
            base: Decision::default(),
            vector: [0.; OBS],
        }
    }
}
impl Retina {
    pub fn reset(&mut self) {
        self.core.reset();
        self.last = Decision::default();
        self.base = Decision::default();
        self.vector.fill(0.);
        self.rgb.fill(0);
    }
    pub fn acted(&mut self, d: Decision) {
        self.last = d;
    }

    /// Reuse the last 14 transfer channels only for the queue-aware adapter.
    /// No lookahead, event flags or absolute target coordinates.
    pub fn pending(&mut self, pending: &[Decision]) {
        let tail = &mut self.vector[OBS - 14..];
        tail.fill(0.);
        for (d, v) in pending.iter().zip(tail.chunks_exact_mut(7)) {
            let bit = |i: u8| ((d.mask >> i) & 1) as f32;
            v.copy_from_slice(&[
                1.,
                bit(0),
                bit(5),
                bit(3) - bit(2),
                bit(4),
                d.yaw / 12.,
                d.pitch / 6.,
            ]);
        }
    }
    pub fn view(&mut self, frame: &[u8], token: usize) {
        assert_eq!(W, 3 * WIDTH);
        assert_eq!(H, 3 * HEIGHT);
        assert_eq!(frame.len(), W * H * 3);
        let mut colours = [Region::default(); 3];
        let mut red = [0u8; WIDTH * HEIGHT];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let p = (y * W + x) * 9;
                let i = y * WIDTH + x;
                for c in 0..3 {
                    let mut sum = 4;
                    for j in 0..3 {
                        let k = p + j * W * 3 + c;
                        sum += frame[k] as u16 + frame[k + 3] as u16 + frame[k + 6] as u16;
                    }
                    self.rgb[i * 3 + c] = (sum / 9) as u8;
                }
                let r = self.rgb[i * 3] as i32;
                let g = self.rgb[i * 3 + 1] as i32;
                let b = self.rgb[i * 3 + 2] as i32;
                if g > 136 && g - r > 72 && g - b > 12 && b - r > 28 {
                    colours[0].push(x, y);
                } else if r > 174 && r - g > 44 && g - b > 54 && g > 94 {
                    colours[1].push(x, y);
                } else if r > 168 && r - g > 92 && r - b > 48 && b - g > 11 {
                    colours[2].push(x, y);
                    red[i] = 1;
                }
            }
        }
        let a = colours[token];
        let b = colours[1 - token];
        let mut bar = Region::default();
        if a.count > 0 && colours[2].count > 0 {
            for y in 0..HEIGHT {
                for x in a.left..=a.right {
                    if red[y * WIDTH + x] > 0 {
                        bar.push(x, y);
                    }
                }
            }
        }
        let v = &mut self.vector;
        v[..16].copy_from_slice(&a.summary());
        v[16..32].copy_from_slice(&b.summary());
        v[32..48].copy_from_slice(&bar.summary());
        let f = |bit: u8| {
            if self.last.mask & (1 << bit) != 0 {
                1.
            } else {
                0.
            }
        };
        v[48..56].copy_from_slice(&[
            f(0),
            f(5),
            f(3) - f(2),
            f(4),
            self.last.yaw / 13.,
            self.last.pitch / 6.,
            if a.count > 0 && b.count > 0 {
                (a.left as f32 + a.right as f32 - b.left as f32 - b.right as f32) / 128.
            } else {
                0.
            },
            (colours[2].count as f32 / 200.).sqrt().min(3.),
        ]);
        self.base = self.core.tick(&self.rgb);
        v[EYES..EYES + 112].copy_from_slice(self.core.hidden());
        v[EYES + 112..EYES + 116].copy_from_slice(&self.core.features()[240..]);
        v[EYES + 116] = self.base.yaw / 14.;
        v[EYES + 117] = self.base.pitch / 9.;
    }
}
