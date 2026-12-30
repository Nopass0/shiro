//! Frozen 4,588-parameter visual policy and optional duplicate-aware pace correction.
//! Only RGB and the tick counter cross this interface. No access to game state.
use crate::world::{FRAME, FWD, HEIGHT as H, JUMP, LEFT, RIGHT, RUN, WIDTH as W};
const N: usize = 68;
const H1: usize = 48;
const H2: usize = 24;
const Y: usize = 4;
const COUNT: usize = (N + 1) * H1 + (H1 + 1) * H2 + (H2 + 1) * Y;
const MODEL: &[u8; 4 + COUNT * 4] = include_bytes!("../../../models/motion/course.bin");

#[derive(Default, Debug, Copy, Clone, PartialEq)]
pub struct Action {
    pub keys: u8,
    pub pitch: f32,
    pub yaw: f32,
}

#[derive(Default)]
struct Memory {
    delay: u16,
    steps: u16,
    side: f32,
    last_yaw: f32,
    last_pitch: f32,
    yaw: f32,
    pitch: f32,
    left: f32,
    right: f32,
    height: f32,
}
impl Memory {
    fn see(&self, rgb: &[u8]) -> [f32; N] {
        let mut feat = [0f32; N];
        let mut bars = [0usize; W];
        let mut top = [H; W];
        let mut bottom = [0usize; W];
        let (mut count, mut n, mut low) = (0, 0, 0);
        let (mut min, mut max, mut y0, mut y1, mut red0, mut red1) = (W, 0, H, 0, W, 0);
        let (mut avg, mut red) = (0usize, 0usize);
        for (i, row) in rgb.chunks_exact(W * 3).enumerate() {
            for (j, c) in row.chunks_exact(3).enumerate() {
                let (r, g, b) = (c[0], c[1], c[2]);
                if g > 145 && b > 138 && r < 55 && g.abs_diff(b) < 24 {
                    bars[j] += 1;
                    top[j] = top[j].min(i);
                    bottom[j] = i;
                    feat[16 + (i >> 4)] += 1.;
                    avg += j;
                    count += 1;
                    min = min.min(j);
                    max = max.max(j);
                }
                if (r > 165 && g < 117 && b < 103 && r > 2 * g)
                    || (r > 231 && g > 194 && b > 96 && b < 147)
                {
                    feat[21 + (i >> 3)] += 1.;
                    feat[30 + (j >> 4)] += 1.;
                    red0 = red0.min(j);
                    red1 = red1.max(j);
                    y0 = y0.min(i);
                    y1 = y1.max(i);
                    red += j;
                    n += 1;
                }
            }
        }
        let mut peak = 0;
        for (i, &v) in bars.iter().enumerate() {
            peak = peak.max(v);
            feat[i >> 3] = feat[i >> 3].max(v as f32 / 72.);
        }
        if count > 0 {
            let (mut l, mut r) = (W, 0);
            for (i, &v) in bars.iter().enumerate() {
                if 2 * v >= peak {
                    l = l.min(i);
                    r = i;
                    low += 1;
                }
            }
            feat[39] = (avg as f64 / count as f64 / 64. - 1.) as f32;
            feat[40] = min as f32 / 64. - 1.;
            feat[41] = max as f32 / 64. - 1.;
            feat[42] = l as f32 / 64. - 1.;
            feat[43] = r as f32 / 64. - 1.;
            feat[44] = top[l] as f32 / 72.;
            feat[45] = bottom[l] as f32 / 72.;
            feat[46] = top[r] as f32 / 72.;
            feat[47] = bottom[r] as f32 / 72.;
            feat[66] = 1.;
        }
        for (i, x) in feat.iter_mut().enumerate().take(38).skip(16) {
            *x = (*x / if i < 21 { 125. } else { 180. }).min(1.7);
        }
        feat[38] = peak as f32 / 72.;
        feat[48] = (low as f32 / 18.).min(2.);
        feat[49] = (n as f32 / 512.).min(2.);
        if n > 0 {
            feat[50] = y0 as f32 / 72.;
            feat[51] = y1 as f32 / 72.;
            feat[52] = red0 as f32 / 64. - 1.;
            feat[53] = red1 as f32 / 64. - 1.;
            feat[54] = (red as f64 / n as f64 / 64. - 1.) as f32;
            feat[67] = 1.;
        }
        feat[55] = feat[42] - self.left;
        feat[56] = feat[43] - self.right;
        feat[57] = feat[38] - self.height;
        feat[58] = self.last_yaw / 5.;
        feat[59] = self.last_pitch / 3.;
        feat[60] = (self.yaw / 30.).clamp(-2., 2.);
        feat[61] = (self.pitch / 10.).clamp(-2., 2.);
        feat[62] = self.side;
        feat[63] = if self.steps == 0 { 0. } else { 1. };
        feat[64] = self.delay.min(12) as f32 / 12.;
        feat[65] = if self.steps == 0 { 1. } else { 0. };
        feat
    }
    fn remember(&mut self, a: Action, x: &[f32; N]) {
        self.steps += 1;
        self.delay = if a.keys & JUMP != 0 {
            0
        } else {
            (self.delay + 1).min(32)
        };
        self.side = if a.keys & LEFT != 0 {
            -1.
        } else if a.keys & RIGHT != 0 {
            1.
        } else {
            0.
        };
        self.yaw += a.yaw;
        self.pitch += a.pitch;
        self.last_yaw = a.yaw;
        self.last_pitch = a.pitch;
        self.left = x[42];
        self.right = x[43];
        self.height = x[38];
    }
}

pub struct Brain {
    weights: Vec<f32>,
    memory: Memory,
    previous: Vec<u8>,
    age: u8,
    history: u8,
    last: u16,
    start: u16,
    asked: u16,
}
impl Brain {
    pub fn new() -> Self {
        assert_eq!(&MODEL[..4], b"CGR1");
        let weights = MODEL[4..]
            .chunks_exact(4)
            .map(|q| f32::from_be_bytes(q.try_into().unwrap()))
            .collect();
        Self {
            weights,
            memory: Memory {
                delay: 32,
                ..Memory::default()
            },
            previous: vec![0; FRAME],
            age: 0,
            history: 0,
            last: 0,
            start: 0,
            asked: 0,
        }
    }
    pub fn reset(&mut self) {
        self.previous.fill(0);
        self.memory = Memory {
            delay: 32,
            ..Memory::default()
        };
        self.age = 0;
        self.history = 0;
        self.last = 0;
        self.start = 0;
        self.asked = 0;
    }
    fn layer<const M: usize>(&self, x: &[f32], at: &mut usize, linear: bool) -> [f32; M] {
        let offset = *at;
        let bias = offset + M * x.len();
        let mut y = [0.; M];
        for (i, z) in y.iter_mut().enumerate() {
            let begin = offset + i * x.len();
            let mut v = self.weights[bias + i];
            for (w, u) in self.weights[begin..begin + x.len()].iter().zip(x) {
                v += w * u;
            }
            *z = if linear { v } else { v.max(0.) };
        }
        *at = bias + M;
        y
    }
    fn forward(&self, x: &[f32; N]) -> [f32; Y] {
        let mut n = 0;
        let a = self.layer::<H1>(x, &mut n, false);
        let b = self.layer::<H2>(&a, &mut n, false);
        let y = self.layer::<Y>(&b, &mut n, true);
        debug_assert_eq!(n, self.weights.len());
        y
    }

    /// None cancels the trial. Repeated or skipped frames cannot extend any input.
    pub fn tick(&mut self, rgb: &[u8], tick: u16, pace: bool) -> Option<Action> {
        if rgb.len() != FRAME || rgb.chunks_exact(3).all(|p| p == &rgb[0..3]) {
            return None;
        }
        let first = self.memory.steps == 0;
        let gap = if first {
            self.start = tick;
            1
        } else {
            tick.checked_sub(self.last)?
        };
        if gap > 4 || gap == 0 {
            return None;
        }
        if !first && self.previous == rgb {
            self.age += 1;
            return (self.age < 4 && gap < 4).then(Action::default);
        }
        self.last = tick;
        self.age = 0;
        self.previous.copy_from_slice(rgb);
        let x = self.memory.see(rgb);
        if first && (x[66] == 0. || x[67] == 0.) {
            return None;
        }
        let y = self.forward(&x);
        let mut side = 0.45;
        let mut leap = y[3] > -0.55;
        if pace {
            let t = tick - self.start + 1;
            self.history = (self.history << gap) | 1;
            let count = self.history.count_ones();
            let width = t.min(8) as u32;
            if width >= 3 && count * 8 < 7 * width {
                let slow = width >= 6 && count * 3 <= width;
                side = if slow { 1.2 } else { 0.85 };
                if t >= 9 && t - self.asked >= 12 && (slow || x[38] < 0.68) {
                    leap = true;
                }
            }
            if leap && t >= 9 && t - self.asked >= 12 {
                self.asked = t;
            }
        }
        let mut keys = FWD | RUN;
        if y[2] < -0.45 && y[2] <= -side {
            keys |= LEFT;
        }
        if y[2] > 0.45 && y[2] >= side {
            keys |= RIGHT;
        }
        if leap {
            keys |= JUMP;
        }
        let action = Action {
            keys,
            pitch: (y[1] * 3.).clamp(-3., 3.),
            yaw: (y[0] * 5.).clamp(-5., 5.),
        };
        self.memory.remember(action, &x);
        Some(action)
    }
}
