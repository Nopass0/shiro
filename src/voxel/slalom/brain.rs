//! Tiny goal-conditioned recurrent head. All weights are immutable at play.
//! Inputs consist only of pixels, goal token and our own previous action.
use super::super::motion::Decision;
use super::retina::{Retina, EYES, OBS};

const D: usize = 48;
const H: usize = 32;
const Y: usize = 9;
const PARAMETERS: usize = (OBS + 1) * D + (D + H + 2) * H * 3 + (H + D + 1) * Y;
pub const BYTES: usize = 24 + 4 * PARAMETERS;

fn dense(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(b.len(), out.len());
    debug_assert_eq!(out.len() * x.len(), w.len());
    for ((d, &offset), row) in out.iter_mut().zip(b).zip(w.chunks_exact(x.len())) {
        let mut acc = offset;
        for (a, b) in x.iter().zip(row) {
            acc += a * b;
        }
        *d = acc;
    }
}
fn logistic(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}

#[derive(Clone)]
pub struct Head {
    mode: u8,
    w: Box<[f32]>,
}
impl Head {
    pub fn read(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != BYTES || &bytes[..4] != b"SLN1" {
            return None;
        }
        let mut chunks = bytes[4..].chunks_exact(4);
        for k in [OBS, D, H, Y] {
            if u32::from_le_bytes(chunks.next()?.try_into().ok()?) != k as u32 {
                return None;
            }
        }
        let mode = u32::from_le_bytes(chunks.next()?.try_into().ok()?);
        if mode > 4 {
            return None;
        }
        let w: Box<[f32]> = chunks
            .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
            .collect();
        if w.iter().any(|v| !v.is_finite() || v.abs() > 128.) {
            return None;
        }
        Some(Self {
            mode: mode as u8,
            w,
        })
    }

    pub fn infer(&self, sensor: &Retina, h: &mut [f32; H]) -> [f32; Y] {
        let mut input = sensor.vector;
        if self.mode == 1 {
            input[EYES..].fill(0.);
        }
        if self.mode == 2 {
            input[..EYES].fill(0.);
        }
        let mut at = 0;
        let mut take = |len| {
            let start = at;
            at += len;
            &self.w[start..at]
        };
        let mut joined = [0.; D + H];
        let (a, m) = joined.split_at_mut(D);
        dense(&input, take(OBS * D), take(D), a);
        for v in &mut *a {
            *v = v.tanh();
        }
        let mut left = [0.; 3 * H];
        let mut right = [0.; 3 * H];
        let wi = take(3 * H * D);
        let wh = take(3 * H * H);
        dense(a, wi, take(3 * H), &mut left);
        dense(h, wh, take(3 * H), &mut right);
        for i in 0..H {
            let r = logistic(left[i] + right[i]);
            let z = logistic(left[i + H] + right[i + H]);
            let n = (left[i + 2 * H] + r * right[i + 2 * H]).tanh();
            h[i] = n + (h[i] - n) * z;
            m[i] = h[i];
        }
        let mut z = [0.; Y];
        dense(&joined, take((D + H) * Y), take(Y), &mut z);
        z
    }

    pub fn command(z: [f32; Y], threshold: f32) -> Decision {
        let mut mask = 0;
        if z[0] >= 0. {
            mask |= 1;
            if z[1] >= 0. {
                mask |= 32;
            }
        }
        if z[2] > 0.52 {
            mask |= 8;
        }
        if z[2] < -0.52 {
            mask |= 4;
        }
        if logistic(z[3]) >= threshold {
            mask |= 16;
        }
        Decision {
            mask,
            yaw: (z[4] * 8.).clamp(-14., 14.),
            pitch: (z[5] * 4.).clamp(-9., 9.),
        }
    }
}

#[derive(Clone)]
pub struct Driver {
    pub memory: [f32; H],
    pub out: [f32; Y],
    pub sensor: Retina,
    pub threshold: f32,
    pub tick: u32,
}

impl Default for Driver {
    fn default() -> Self {
        Self {
            memory: [0.; H],
            out: [0.; Y],
            sensor: Retina::default(),
            tick: 0,
            threshold: 0.58,
        }
    }
}

impl Driver {
    pub fn reset(&mut self) {
        self.memory.fill(0.);
        self.out.fill(0.);
        self.tick = 0;
        self.sensor.reset();
    }
    pub fn command(&mut self, net: Option<&Head>, frame: &[u8], goal: usize) -> Decision {
        self.planned(net, frame, goal, &[])
    }
    pub fn planned(
        &mut self,
        net: Option<&Head>,
        frame: &[u8],
        goal: usize,
        pending: &[Decision],
    ) -> Decision {
        self.sensor.view(frame, goal);
        if net.is_some_and(|n| n.mode == 3) {
            self.sensor.pending(pending);
        }
        self.tick += 1;
        let a = if let Some(net) = net {
            self.out = net.infer(&self.sensor, &mut self.memory);
            Head::command(self.out, self.threshold)
        } else {
            self.sensor.base
        };
        self.sensor.acted(a);
        a
    }
}
