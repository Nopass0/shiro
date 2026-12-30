//! Verify the visual consequence of a jump. Only receives fresh RGB, the
//! policy's own requested motion and a simulated tick. No actuator feedback.
use crate::brain::{Action, Memory};
use crate::world::{BACK, FRAME, JUMP, LEFT, RIGHT, RUN, WIDTH};

pub const DIM: usize = 135;
const HIDDEN: usize = 24;
const OUT: usize = 4;
const SIZE: usize = 2 * DIM + (DIM + 1) * HIDDEN + (HIDDEN + 1) * OUT;
const MODEL: &[u8; 4 + SIZE * 4] = include_bytes!("../../../models/motion/recovery.bin");

/// Twelve small blocks vote for apparent translation. Suppress textureless
/// patches by comparing each winner against no translation at the same spot.
fn patch(a: &[u8], b: &[u8], left: i32, top: i32) -> [f32; 3] {
    let (mut best, mut zero, mut shift) = (u32::MAX, 0, (0, 0));
    for dy in (-16..=16).step_by(2) {
        for dx in (-10..=10).step_by(2) {
            let mut cost = 0;
            for y in 0..3 {
                for x in 0..4 {
                    let (i, j) = (left + x * 4, top + y * 4);
                    let p = 3 * (WIDTH as i32 * j + i) as usize;
                    let q = 3 * (WIDTH as i32 * (j + dy) + (i + dx)) as usize;
                    cost += a[p].abs_diff(b[q]) as u32 + a[p + 1].abs_diff(b[q + 1]) as u32;
                }
            }
            if dx == 0 && dy == 0 {
                zero = cost;
            }
            if cost < best {
                best = cost;
                shift = (dx, dy);
            }
        }
    }
    let weight = (zero - best) as f32 / (zero as f32 + 120.);
    [
        weight,
        weight * shift.0 as f32 / 10.,
        weight * shift.1 as f32 / 16.,
    ]
}

pub fn features(a: &[u8], b: &[u8], request: Action, gap: u16) -> [f32; DIM] {
    let eye = Memory::default();
    let (first, next) = (eye.see(a), eye.see(b));
    let mut data = [0.; DIM];
    let mut offset = 0;
    let mut append = |values: &[f32]| {
        data[offset..offset + values.len()].copy_from_slice(values);
        offset += values.len();
    };
    for k in 16..55 {
        append(&[first[k], next[k] - first[k]]);
    }
    for k in [
        38, 39, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 66, 67,
    ] {
        append(&[next[k]]);
    }
    let side = if request.keys & LEFT != 0 {
        -1.
    } else if request.keys & RIGHT != 0 {
        1.
    } else {
        0.
    };
    append(&[
        request.pitch / 3.,
        request.yaw / 6.,
        gap as f32 * 0.25,
        side,
    ]);
    for row in 0..3 {
        for col in 0..4 {
            append(&patch(a, b, 15 + col * 28, 18 + row * 14));
        }
    }
    debug_assert_eq!(offset, DIM);
    data
}

fn dense(weights: &[f32], input: &[f32], out: &mut [f32]) {
    let (matrix, bias) = weights.split_at(out.len() * input.len());
    for ((y, row), b) in out
        .iter_mut()
        .zip(matrix.chunks_exact(input.len()))
        .zip(bias)
    {
        *y = row.iter().zip(input).fold(*b, |sum, (&w, &v)| sum + w * v);
    }
}

#[derive(Default, Copy, Clone, Debug, PartialEq, Eq)]
pub struct Stats {
    pub probes: u16,
    pub alarm: u16,
    pub retry: u16,
    pub backing: u16,
    pub changed: u16,
    pub updates: u16,
}

/// The first retry can be denied by the ordinary guard. Inspect one more
/// *new* frame before creating any delayed retry. At most one episode per run.
#[derive(Default, Copy, Clone)]
enum Phase {
    #[default]
    Watch,
    Confirm,
    Reposition,
    Done,
}

pub struct Monitor {
    weights: Vec<f32>,
    image: Vec<u8>,
    request: Action,
    watched: u16,
    last_probe: u16,
    last_seen: u16,
    history: u8,
    launch: u16,
    phase: Phase,
    pub stats: Stats,
}

impl Monitor {
    pub fn new() -> Self {
        assert_eq!(&MODEL[..4], b"RCV1");
        Self {
            weights: MODEL[4..]
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect(),
            image: vec![0; FRAME],
            request: Action::default(),
            watched: 0,
            last_probe: 0,
            last_seen: 0,
            history: 0,
            launch: 0,
            phase: Phase::Watch,
            stats: Stats::default(),
        }
    }

    pub fn predict(&self, mut x: [f32; DIM]) -> [f32; OUT] {
        let w = &self.weights;
        for (k, v) in x.iter_mut().enumerate() {
            *v = ((*v - w[k]) * w[DIM + k]).clamp(-5., 5.);
        }
        let mut h = [0.; HIDDEN];
        dense(&w[2 * DIM..], &x, &mut h);
        let mut y = [0.; OUT];
        dense(
            &w[2 * DIM + (DIM + 1) * HIDDEN..],
            &h.map(f32::tanh),
            &mut y,
        );
        y.map(|logit| 1. / (1. + (-logit).exp()))
    }

    pub fn cancel(&mut self) {
        self.phase = Phase::Done;
        self.watched = 0;
        self.image.fill(0);
    }

    fn watch(&mut self, a: Action, rgb: &[u8], t: u16) {
        self.watched = t;
        self.image.copy_from_slice(rgb);
        self.request = a;
    }

    /// The host checks for a missing / repeated frame and disarms before calling.
    /// The first eight ticks and streams with <3 updates per 8 ticks cannot arm.
    pub fn observe(&mut self, request: Action, rgb: &[u8], t: u16) -> Action {
        if matches!(self.phase, Phase::Done) {
            return request;
        }
        let elapsed = t.saturating_sub(self.last_seen);
        if !(1..=4).contains(&elapsed) || rgb.len() != FRAME {
            self.cancel();
            return request;
        }
        self.history = (self.history << elapsed) | 1;
        self.last_seen = t;
        let mut result = request;
        let attempted = std::mem::take(&mut self.watched);
        if attempted > 0 {
            let x = features(&self.image, rgb, self.request, t - attempted);
            // Do not infer a missing launch if even the posts and the bar
            // were absent from the original picture (e.g. already past them).
            let marked = x[44] > 0. && x[66] > 0.;
            let score = self.predict(x);
            self.stats.probes += 1;
            match self.phase {
                Phase::Watch if marked && score[0] > 0.995 && score[1] > 0.5 => {
                    self.stats.alarm = t;
                    self.launch = attempted;
                    self.phase = Phase::Confirm;
                    result.keys |= JUMP;
                    self.watch(result, rgb, t);
                }
                Phase::Confirm => {
                    self.phase = if score[0] >= 0.5 {
                        Phase::Reposition
                    } else {
                        Phase::Done
                    };
                }
                _ => {}
            }
        }
        match self.phase {
            Phase::Watch
                if t >= 9
                    && self.history.count_ones() >= 3
                    && (self.last_probe == 0 || t - self.last_probe >= 12)
                    && request.keys & JUMP != 0 =>
            {
                self.last_probe = t;
                self.watch(request, rgb, t);
            }
            Phase::Reposition => match t - self.launch {
                1..=7 => {
                    result.keys = BACK | RUN;
                    self.stats.backing += 1;
                }
                9..=12 => {
                    result.keys |= JUMP;
                    self.stats.retry = t;
                    self.phase = Phase::Done;
                }
                8 => {}
                _ => self.cancel(),
            },
            _ => {}
        }
        self.stats.changed += u16::from(result != request);
        self.stats.updates += 1;
        result
    }
}
