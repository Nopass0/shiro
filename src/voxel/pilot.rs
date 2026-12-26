//! All in-game decisions are made from RGB, elapsed time, previous controls
//! and delayed success/failure feedback. This module cannot query the world.
use super::render::{H, W};
use super::scene::{wrap, Input, Outcome};
use super::vision::{horizon_features, Region, Sensor, CROP, GEOM, INPUT, PROFILE};

const PARAMETERS: usize = 11_574;
const LEVEL_PARAMS: usize = 1_961;
static WEIGHTS: [f32; PARAMETERS] = unpack(include_bytes!("../../models/voxel.bin"));
static HORIZON: [f32; LEVEL_PARAMS] = unpack(include_bytes!("../../models/voxel_horizon.bin"));

pub(super) const fn unpack<const N: usize>(bytes: &[u8]) -> [f32; N] {
    assert!(bytes.len() == 4 * N);
    let mut out = [0.; N];
    let mut i = 0;
    while i < N {
        let j = i * 4;
        out[i] = f32::from_le_bytes([bytes[j], bytes[j + 1], bytes[j + 2], bytes[j + 3]]);
        i += 1;
    }
    out
}

#[inline]
pub(super) fn dense<const IN: usize, const OUT: usize>(
    weights: &[f32],
    x: &[f32; IN],
    index: &mut usize,
    relu: bool,
) -> [f32; OUT] {
    let mut result = [0.; OUT];
    result.copy_from_slice(&weights[*index..*index + OUT]);
    *index += OUT;
    for (row, &v) in weights[*index..*index + OUT * IN].chunks_exact(OUT).zip(x) {
        for (cell, &w) in result.iter_mut().zip(row) {
            *cell += w * v;
        }
    }
    *index += OUT * IN;
    if relu {
        for v in &mut result {
            *v = v.max(0.);
        }
    }
    result
}

pub(super) fn inclination(bands: &[f32; PROFILE]) -> f32 {
    let mut index = 0;
    let scene = dense::<PROFILE, 24>(&HORIZON, bands, &mut index, true);
    let features = dense::<24, 8>(&HORIZON, &scene, &mut index, true);
    let [pitch] = dense::<8, 1>(&HORIZON, &features, &mut index, false);
    debug_assert_eq!(index, LEVEL_PARAMS);
    pitch.clamp(-0.77, 0.77)
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x.clamp(-40., 40.)).exp())
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Prediction {
    pub region: Region,
    pub probability: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub ahead: f32,
    pub range: f32,
    pub activate: f32,
    review: [f32; 9],
}

pub(super) fn predict(features: &[f32; INPUT], region: Region, adjust: &[f32; 9]) -> Prediction {
    let mut index = 0;
    let crop: &[f32; CROP] = features[..CROP].try_into().unwrap();
    let geo: &[f32; GEOM] = features[CROP..].try_into().unwrap();
    let hidden = dense::<CROP, 24>(&WEIGHTS, crop, &mut index, true);
    let shape = dense::<24, 8>(&WEIGHTS, &hidden, &mut index, true);
    let [logit] = dense::<8, 1>(&WEIGHTS, &shape, &mut index, false);
    let nav = dense::<GEOM, 24>(&WEIGHTS, geo, &mut index, true);
    let vector = dense::<24, 16>(&WEIGHTS, &nav, &mut index, true);
    let [yaw, pitch, ahead, distance] = dense::<16, 4>(&WEIGHTS, &vector, &mut index, false);
    let mut center = *geo;
    center[0] = center[0].abs();
    center[1] = center[1].abs();
    let h = dense::<GEOM, 16>(&WEIGHTS, &center, &mut index, true);
    let selection = dense::<16, 8>(&WEIGHTS, &h, &mut index, true);
    let [raw] = dense::<8, 1>(&WEIGHTS, &selection, &mut index, false);
    debug_assert_eq!(index, PARAMETERS);
    let mut review = [1.; 9];
    review[..8].copy_from_slice(&selection);
    let norm = review.iter().map(|v| v * v).sum::<f32>().sqrt();
    for x in &mut review {
        *x /= norm;
    }
    let update = review.iter().zip(adjust).map(|(v, w)| v * w).sum::<f32>();
    Prediction {
        region,
        probability: sigmoid(logit),
        yaw,
        pitch,
        ahead: ahead.clamp(0., 1.),
        range: 4.2 * distance.clamp(-2., 2.5).exp(),
        activate: sigmoid(raw + update),
        review,
    }
}

pub(super) struct Pilot {
    sensor: Sensor,
    pub prediction: Option<Prediction>,
    pub examples: u32,
    pub changes: u32,
    adjustments: [f32; 9],
    pending: Option<Prediction>,
    direction: f32,
    turn_memory: f32,
    integrated: f32,
    acquired: u32,
    scanning: f32,
    pub inclination: Option<f32>,
    lock: u32,
    waiting: f32,
    recovery: f32,
}

impl Default for Pilot {
    fn default() -> Self {
        Self {
            sensor: Sensor::default(),
            prediction: None,
            examples: 0,
            changes: 0,
            adjustments: [0.; 9],
            pending: None,
            direction: 1.,
            turn_memory: 0.,
            integrated: 0.,
            acquired: 0,
            scanning: 0.,
            inclination: None,
            lock: 0,
            waiting: 0.,
            recovery: 0.,
        }
    }
}

impl Pilot {
    pub fn begin_route(&mut self) {
        self.clear_tracking();
        self.acquired = 0;
        self.turn_memory = 0.;
        self.direction = 1.;
    }
    pub fn clear_tracking(&mut self) {
        self.lock = 0;
        self.waiting = 0.;
        self.scanning = 0.;
        self.recovery = 0.;
        self.prediction = None;
        self.pending = None;
        self.integrated = 0.;
        self.inclination = None;
    }
    fn observe(&mut self, rgb: &[u8]) -> Option<Prediction> {
        let mut best = None;
        let mut top = 0.85;
        for &region in self.sensor.scan(rgb) {
            let pred = predict(&region.features(rgb), region, &self.adjustments);
            if pred.probability > top {
                best = Some(pred);
                top = pred.probability;
            }
        }
        best
    }
    pub fn decide(&mut self, rgb: &[u8], dt: f32) -> Input {
        self.pending = None;
        self.waiting = (self.waiting - dt).max(0.);
        self.recovery = (self.recovery - dt).max(0.);
        if rgb.len() != W * H * 3 || rgb.iter().step_by(449).all(|&v| v == rgb[0]) {
            self.lock = 0;
            self.prediction = None;
            self.inclination = None;
            return Input::default();
        }
        self.prediction = self.observe(rgb);
        self.inclination = None;
        let mut action = Input::default();
        if self.recovery > 0. {
            action.ahead = -0.58;
            action.slide = -0.54 * self.direction;
        } else if let Some(p) = self.prediction {
            self.scanning = 0.;
            action.turn = (p.yaw * 5.1).clamp(-2.65, 2.65);
            action.tilt = (p.pitch * 5.1).clamp(-1.76, 1.76);
            action.ahead = p.ahead;
            // Consecutive observations guard against isolated flashes near
            // the edge of the view. A forecast is never itself a success.
            let ok = p.probability >= 0.93
                && p.activate > 0.68
                && p.yaw.hypot(p.pitch) < 0.080
                && p.range < 4.18;
            self.lock = if ok { self.lock.saturating_add(1) } else { 0 };
            if self.lock >= 2 && self.waiting <= 0. {
                action.select = true;
                self.pending = Some(p);
                self.waiting = 0.65;
                self.lock = 0;
            }
        } else {
            self.lock = 0;
            self.scanning += dt;
            // Search the horizon. A complete turn without a lantern triggers
            // a lateral move to recover from an occlusion.
            action.turn = self.direction * 2.06;
            let slope = if self.scanning < 3.1 {
                0.
            } else {
                (self.scanning * 1.53).sin() * 0.38
            };
            // A player handing over control may be looking straight up or
            // down. Infer the absolute pitch from this view alone.
            let pitch = inclination(&horizon_features(rgb));
            self.inclination = Some(pitch);
            action.tilt = ((slope - pitch) * 3.6).clamp(-1.5, 1.5);
            if self.scanning > 3.15 {
                action.slide = 0.51 * self.direction;
                if self.scanning > 7.2 {
                    self.scanning = 0.;
                }
            }
        }
        self.integrated = wrap(self.integrated + action.turn * dt);
        action
    }

    pub fn feedback(&mut self, outcome: Outcome, learn: bool) -> bool {
        let won = matches!(outcome, Outcome::Success | Outcome::Finished);
        let mut changed = false;
        if won || outcome == Outcome::Miss {
            if let Some(p) = self.pending.take().filter(|_| learn) {
                // One bounded online gradient step in the activation head.
                // Feedback concerns a completed attempt, never the next frame.
                let error = f32::from(won) - p.activate;
                let rate = 0.31 / (1. + self.examples as f32 * 0.04);
                for (w, x) in self.adjustments.iter_mut().zip(p.review) {
                    *w = (*w + rate * error * x).clamp(-0.65, 0.45);
                }
                self.examples += 1;
            }
            if won {
                if learn && self.acquired > 0 {
                    self.turn_memory = self.turn_memory * 0.32 + self.integrated.sin();
                    if self.turn_memory.abs() > 0.18 {
                        let next = self.turn_memory.signum();
                        changed = next != self.direction;
                        self.direction = next;
                    }
                }
                self.acquired += 1;
                self.integrated = 0.;
                self.prediction = None;
            }
            self.lock = 0;
        }
        if outcome == Outcome::Stuck {
            self.recovery = 0.63;
            self.lock = 0;
            changed = true;
        }
        if changed {
            self.changes += 1;
        }
        changed
    }
}
