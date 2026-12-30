//! A bounded, session-local linear estimator of which retry is worth trying.
//! Its only observations are RGB features, issued controls and one bit at
//! the end of each uninterrupted attempt. No layout or world state.
use crate::brain::{Action, Memory};
use crate::world::{FRAME, JUMP, LEFT, RIGHT};

pub const ARMS: usize = 8;
pub const FEATURES: usize = 13 * 8;
pub const PARAMS: usize = (FEATURES + 1 + ARMS) * ARMS;
pub const STEPS: usize = 3;
pub const FIRST: u16 = 9;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Plan {
    #[default]
    Normal,
    Retry(usize),
}

// How many early jump requests to drop, earliest tick for dropping A / D.
// 200 is past the episode limit. No plan can add an input.
const OPTIONS: [(u16, u16); ARMS] = [
    (3, 73),
    (2, 200),
    (5, 200),
    (0, 0),
    (4, 0),
    (1, 0),
    (3, 200),
    (4, 200),
];

impl Plan {
    pub fn timing(self) -> Option<(u16, u16)> {
        match self {
            Self::Retry(which) => OPTIONS.get(which).copied(),
            Self::Normal => None,
        }
    }
}

#[derive(Clone)]
pub struct Trace {
    pub values: [f32; FEATURES],
    total_yaw: f32,
    count: usize,
    last_tick: u16,
    regular: bool,
}
impl Default for Trace {
    fn default() -> Self {
        Self {
            values: [0.; FEATURES],
            total_yaw: 0.,
            count: 0,
            last_tick: 0,
            regular: true,
        }
    }
}
impl Trace {
    pub fn add(&mut self, rgb: &[u8], tick: u16, proposed: Action, issued: Action) {
        if rgb.len() != FRAME
            || self.count >= 40
            || tick != 1 + 4 * self.count as u16
            || !proposed.yaw.is_finite()
            || !proposed.pitch.is_finite()
        {
            self.regular = false;
            return;
        }
        let x = Memory::default().see(rgb);
        self.total_yaw += proposed.yaw / 11.;
        let side = LEFT | RIGHT;
        for (k, v) in [
            x[38],
            x[43] - x[42],
            x[49],
            x[51],
            x[67],
            x[50],
            x[40],
            x[39].abs(),
            self.total_yaw.abs(),
            (proposed.yaw / 11.).abs(),
            f32::from(u8::from(issued.keys & side != 0)),
            f32::from(u8::from(proposed.keys & JUMP != 0)),
            f32::from(u8::from(proposed.keys & side != 0)),
        ]
        .iter()
        .enumerate()
        {
            self.values[k * 8 + self.count / 5] += v / 5.;
        }
        self.count += 1;
        self.last_tick = tick;
    }
    pub fn complete(&self) -> bool {
        self.regular
            && self.last_tick == 157
            && self.count == 40
            && self.values.iter().all(|v| v.is_finite())
    }
}

// Immutable weights and initial cross-policy covariance. No state is written
// back to the embedded model.
pub struct Prior {
    weights: [[f32; FEATURES + 1]; ARMS],
    covariance: [[f32; ARMS]; ARMS],
}

impl Prior {
    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() != 4 + 4 * PARAMS || &raw[..4] != b"PRL1" {
            return None;
        }
        let mut weights = [[0.; FEATURES + 1]; ARMS];
        let mut covariance = [[0.; ARMS]; ARMS];
        for (dest, source) in weights
            .iter_mut()
            .flatten()
            .chain(covariance.iter_mut().flatten())
            .zip(raw[4..].chunks_exact(4))
        {
            let number = f32::from_le_bytes(source.try_into().ok()?);
            if !number.is_finite() || number.abs() > 32. {
                return None;
            }
            *dest = number;
        }
        let mut factor = [[0f32; ARMS]; ARMS];
        for i in 0..ARMS {
            for j in 0..=i {
                let mut value = covariance[i][j];
                if (value - covariance[j][i]).abs() > 1e-5 {
                    return None;
                }
                for k in 0..j {
                    value -= factor[i][k] * factor[j][k];
                }
                if i == j {
                    if value < 1e-7 {
                        return None;
                    }
                    factor[i][i] = value.sqrt();
                } else {
                    factor[i][j] = value / factor[j][j];
                }
            }
        }
        Some(Self {
            weights,
            covariance,
        })
    }

    pub fn start(&self, trace: &Trace) -> Option<Lesson> {
        if !trace.complete() {
            return None;
        }
        let score = std::array::from_fn(|i| {
            self.weights[i]
                .iter()
                .zip(&trace.values)
                .fold(self.weights[i][FEATURES], |s, (w, x)| s + w * x)
        });
        Some(Lesson {
            score,
            covariance: self.covariance,
            used: 0,
            winner: None,
        })
    }
}

#[derive(Clone)]
pub struct Lesson {
    score: [f32; ARMS],
    covariance: [[f32; ARMS]; ARMS],
    used: u8,
    winner: Option<Plan>,
}

impl Lesson {
    pub fn winner(&self) -> Option<Plan> {
        self.winner
    }
    pub fn attempts(&self) -> usize {
        self.used.count_ones() as usize
    }
    pub fn next(&self) -> Option<Plan> {
        if self.winner.is_some() || self.attempts() >= STEPS {
            return None;
        }
        let mut best = None;
        for i in 0..ARMS {
            if self.used & (1 << i) == 0 && best.is_none_or(|j| self.score[i] > self.score[j]) {
                best = Some(i)
            }
        }
        best.map(Plan::Retry)
    }
    pub fn frozen_order(&self) -> [usize; ARMS] {
        let mut out = std::array::from_fn(|k| k);
        out.sort_by(|&i, &j| self.score[j].total_cmp(&self.score[i]));
        out
    }
    // Rank-one correction conditioned on the terminal outcome. An interrupted
    // episode has no outcome and must be discarded by the calling state machine.
    pub fn observe(&mut self, plan: Plan, finished: bool) -> bool {
        let Plan::Retry(k) = plan else { return false };
        if self.next() != Some(plan) {
            return false;
        }
        self.used |= 1 << k;
        let row = self.covariance[k];
        let gain_denom = 0.02 + row[k];
        let delta = f32::from(u8::from(finished)) - self.score[k];
        for i in 0..ARMS {
            let gain = row[i] / gain_denom;
            self.score[i] += gain * delta;
            for j in 0..ARMS {
                self.covariance[i][j] -= gain * row[j];
            }
        }
        if finished {
            self.winner = Some(plan)
        }
        true
    }
}
