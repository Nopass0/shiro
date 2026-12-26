//! RGB-only steering, plus memory of interactions already acknowledged by the
//! game. No simulation positions, headings, inventory, goals or collision map.
use super::super::{
    pilot::{dense, unpack},
    render::{H, W},
    scene::Input,
    vision::{horizon_features, Region, Sensor, CROP, GEOM, INPUT, PROFILE},
};
use super::{Kind, Response};
use std::f32::consts::TAU;

const ID_END: usize = 14_708;
const ACTION_END: usize = 16_585;
static MODEL: [f32; 18_650] = unpack(include_bytes!("../../../data/voxel_bridge.bin"));

#[derive(Clone, Copy, Debug)]
pub(super) struct Target {
    pub region: Region,
    pub kind: Kind,
    pub probability: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub range: f32,
    pub advance: f32,
    pub ready: f32,
    review: [f32; 13],
}

fn horizon(rgb: &[u8]) -> f32 {
    let mut i = ACTION_END;
    let h = dense::<PROFILE, 24>(&MODEL, &horizon_features(rgb), &mut i, true);
    let z = dense::<24, 12>(&MODEL, &h, &mut i, true);
    let [pitch] = dense::<12, 1>(&MODEL, &z, &mut i, false);
    debug_assert_eq!(i, MODEL.len());
    pitch.clamp(-1.05, 0.85)
}

fn identify(x: &[f32; INPUT]) -> Option<(Kind, f32)> {
    let mut i = 0;
    let h = dense::<INPUT, 32>(&MODEL, x, &mut i, true);
    let z = dense::<32, 16>(&MODEL, &h, &mut i, true);
    let score = dense::<16, 4>(&MODEL, &z, &mut i, false);
    debug_assert_eq!(i, ID_END);
    let (id, &max) = score.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    let kind = match id {
        1 => Kind::Bundle,
        2 => Kind::Joint,
        3 => Kind::Beacon,
        _ => return None,
    };
    let p = 1. / score.iter().map(|v| (v - max).exp()).sum::<f32>();
    (p >= 0.82).then_some((kind, p))
}

fn estimate(x: &[f32; INPUT], region: Region, kind: Kind, p: f32, adjust: &[f32; 13]) -> Target {
    let mut geo = [0.; GEOM + 3];
    geo[..GEOM].copy_from_slice(&x[CROP..]);
    geo[GEOM + kind as usize - 1] = 1.;
    let mut i = ID_END;
    let h = dense::<11, 32>(&MODEL, &geo, &mut i, true);
    let z = dense::<32, 24>(&MODEL, &h, &mut i, true);
    let [yaw, pitch, log_dist, speed] = dense::<24, 4>(&MODEL, &z, &mut i, false);
    geo[0] = geo[0].abs();
    geo[1] = geo[1].abs();
    let h = dense::<11, 24>(&MODEL, &geo, &mut i, true);
    let z = dense::<24, 12>(&MODEL, &h, &mut i, true);
    let [raw] = dense::<12, 1>(&MODEL, &z, &mut i, false);
    debug_assert_eq!(i, ACTION_END);
    let mut review = [1.; 13];
    review[..12].copy_from_slice(&z);
    let norm = review.iter().map(|v| v * v).sum::<f32>().sqrt();
    for x in &mut review {
        *x /= norm;
    }
    let bias = review.iter().zip(adjust).map(|(x, w)| x * w).sum::<f32>();
    Target {
        region,
        kind,
        probability: p,
        yaw,
        pitch,
        range: 2.4 * log_dist.clamp(-2., 2.55).exp(),
        advance: speed.clamp(0., 1.),
        ready: 1. / (1. + (-(raw + bias)).clamp(-40., 40.).exp()),
        review,
    }
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum Rules {
    Color,
    Geometry,
}

#[cfg(test)]
fn hand_coded(x: &[f32; INPUT], region: Region, rules: Rules) -> Option<Target> {
    // Same RGB proposals and interaction logic. The stronger second baseline
    // checks both straps, region fill, shape and lamp glow. Scale and angle
    // use rounded class medians on centred candidates of the training split.
    let mut straps = [0usize; 2];
    let (mut jade, mut purple, mut glass) = (0, 0, 0);
    for (i, c) in x[..CROP].chunks_exact(3).enumerate() {
        let teal = usize::from(c[0] < 0. && c[1] > 0.52 && c[2] > 0.28);
        jade += teal;
        purple += usize::from(c[0] > 0.63 && c[1] < 0. && c[2] > 0.25);
        glass += usize::from(c[0] > 0.80 && c[1] > 0.65 && (0.07..0.49).contains(&c[2]));
        if (2..10).contains(&(i % 12)) {
            straps[i / 72] += teal;
        }
    }
    let geo = &x[CROP..];
    let (w, h) = (geo[2], geo[3]);
    let (kind, range, offset) = match rules {
        Rules::Color => {
            let (kind, scale) = if jade >= 6 && jade > purple {
                (Kind::Bundle, 0.55)
            } else if purple >= 5 {
                (Kind::Joint, 0.58)
            } else if h > w * 1.07 && region.height() > 9 {
                (Kind::Beacon, 1.23)
            } else {
                return None;
            };
            (kind, scale * 3. / w.max(h), 0.)
        }
        Rules::Geometry => {
            if geo[6] + geo[7] > 0. || region.height() < 8 {
                return None;
            }
            let aspect = h / w;
            if purple >= 16 && (0.41..1.23).contains(&aspect) {
                (Kind::Joint, 0.59 * 3. / w, 0.02)
            } else if straps[0].min(straps[1]) >= 3
                && geo[5] >= 0.69
                && (0.5..1.14).contains(&aspect)
            {
                (Kind::Bundle, 0.56 * 3. / w.min(h), 0.02)
            } else if glass >= 2 && geo[5] > 0.56 && (0.77..1.47).contains(&aspect) {
                (Kind::Beacon, 1.30 * 3. / h, -0.03)
            } else {
                return None;
            }
        }
    };
    let yaw = geo[0].atan();
    let near = if kind == Kind::Beacon { 2.4 } else { 1.5 };
    Some(Target {
        region,
        kind,
        probability: 1.,
        yaw,
        pitch: geo[1].atan() + offset,
        range,
        advance: ((range - near + 0.17) / 1.28).clamp(0., 1.) * (1. - 1.5 * yaw.abs()).max(0.),
        ready: f32::from(range < near + 0.25),
        review: [0.; 13],
    })
}

fn classify(
    x: &[f32; INPUT],
    region: Region,
    goal: Kind,
    adjust: &[[f32; 13]; 3],
    #[cfg(test)] rules: Option<Rules>,
) -> Option<Target> {
    #[cfg(test)]
    if let Some(rules) = rules {
        return hand_coded(x, region, rules);
    }
    let (kind, p) = identify(x)?;
    if kind != goal && !(goal == Kind::Beacon && kind == Kind::Joint) {
        return None;
    }
    Some(estimate(x, region, kind, p, &adjust[kind as usize - 1]))
}

pub(super) struct Builder {
    sensor: Sensor,
    pub goal: Kind,
    pub target: Option<Target>,
    pub examples: u32,
    adjust: [[f32; 13]; 3],
    pending: Option<Target>,
    bag: u32,
    sweep: f32,
    cooldown: f32,
    lock: u8,
    falling: bool,
    #[cfg(test)]
    pub rules: Option<Rules>,
}

impl Default for Builder {
    fn default() -> Self {
        Self {
            sensor: Sensor::default(),
            goal: Kind::Bundle,
            target: None,
            examples: 0,
            adjust: [[0.; 13]; 3],
            pending: None,
            bag: 0,
            sweep: 0.,
            cooldown: 0.,
            lock: 0,
            falling: false,
            #[cfg(test)]
            rules: None,
        }
    }
}

impl Builder {
    pub fn forget(&mut self) {
        self.adjust = [[0.; 13]; 3];
        self.examples = 0;
        self.pending = None;
    }
    pub fn restart(&mut self, keep: bool) {
        let mut next = Self::default();
        if keep {
            next.adjust = self.adjust;
            next.examples = self.examples;
        }
        *self = next;
    }
    pub fn clear(&mut self) {
        self.target = None;
        self.pending = None;
        self.sweep = 0.;
        self.lock = 0;
    }
    fn observe(&mut self, rgb: &[u8]) -> Option<Target> {
        let mut best = None;
        let mut rank = f32::MAX;
        let mut spare_joint = false;
        for &region in self.sensor.scan(rgb) {
            let x = region.features(rgb);
            let Some(target) = classify(
                &x,
                region,
                self.goal,
                &self.adjust,
                #[cfg(test)]
                self.rules,
            ) else {
                continue;
            };
            if target.kind != self.goal {
                // Manual play can use one board at a time. Seeing another
                // joint after spending the last board calls for a new sweep.
                if target.kind == Kind::Joint && target.probability > 0.96 && region.height() > 6 {
                    spare_joint = true;
                }
                continue;
            }
            let score = target.range + 3. * target.yaw.abs() + 3. * (1. - target.probability);
            if score < rank {
                best = Some(target);
                rank = score;
            }
        }
        if self.goal == Kind::Beacon && spare_joint {
            self.goal = Kind::Bundle;
            self.sweep = 0.;
            self.lock = 0;
            return None;
        }
        best
    }
    pub fn decide(&mut self, rgb: &[u8], dt: f32) -> Input {
        self.pending = None;
        self.cooldown = (self.cooldown - dt).max(0.);
        let mut action = Input::default();
        if self.falling || rgb.len() != W * H * 3 || rgb.iter().step_by(449).all(|&v| v == rgb[0]) {
            self.target = None;
            self.lock = 0;
            return action;
        }
        self.target = self.observe(rgb);
        if let Some(t) = self.target {
            self.sweep = 0.;
            action.turn = (6.7 * t.yaw).clamp(-2.9, 2.9);
            action.tilt = (6.1 * t.pitch).clamp(-2.2, 2.2);
            action.ahead = t.advance;
            let aligned = t.probability >= 0.92 && t.yaw.hypot(t.pitch) < 0.076;
            let close = if t.kind == Kind::Beacon { 2.83 } else { 1.95 };
            let use_now = aligned && t.ready >= 0.68 && t.range < close;
            self.lock = if use_now {
                self.lock.saturating_add(1)
            } else {
                0
            };
            if self.lock >= 2 && self.cooldown == 0. {
                self.pending = Some(t);
                self.lock = 0;
                self.cooldown = 0.35;
                action.select = true;
            }
        } else {
            self.lock = 0;
            let pitch = horizon(rgb);
            let aim = match self.goal {
                Kind::Bundle => -0.12,
                Kind::Joint => -0.25,
                Kind::Beacon => 0.02,
            };
            action.tilt = ((aim - pitch) * 4.).clamp(-1.8, 1.8);
            action.turn = 2.36;
            self.sweep += action.turn * dt;
            if self.sweep > TAU + 0.41 {
                self.sweep = 0.;
                if self.goal == Kind::Bundle && self.bag > 0 {
                    self.goal = Kind::Joint;
                }
            }
        }
        action
    }
    pub fn feedback(&mut self, event: Response, learn: bool) {
        if event == Response::None {
            return;
        }
        if let Some(t) = self
            .pending
            .take()
            .filter(|_| learn && !matches!(event, Response::Fall | Response::Returned))
        {
            let good = matches!(
                (t.kind, event),
                (Kind::Bundle, Response::Collected)
                    | (Kind::Joint, Response::Extended)
                    | (Kind::Beacon, Response::Lit)
            );
            let step = (f32::from(good) - t.ready) * 0.55 / (1. + 0.012 * self.examples as f32);
            for (w, x) in self.adjust[t.kind as usize - 1].iter_mut().zip(t.review) {
                *w = (*w + step * x).clamp(-0.8, 0.55);
            }
            self.examples = self.examples.saturating_add(1);
        }
        self.clear();
        match event {
            Response::Collected => {
                self.bag += 1;
                self.goal = Kind::Bundle;
            }
            Response::Extended => {
                self.bag = self.bag.saturating_sub(1);
                self.goal = if self.bag == 0 {
                    Kind::Beacon
                } else {
                    Kind::Joint
                };
            }
            Response::Fall => self.falling = true,
            Response::Returned => {
                self.falling = false;
                self.cooldown = 0.45;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod validation {
    use super::*;
    use std::{
        io::{BufReader, Read},
        path::PathBuf,
    };

    /// Check the exported model in Rust against Python's held-out metrics.
    #[test]
    #[ignore = "Needs the temporary bridge_views data and Python training report"]
    fn bridge_replay() {
        let path = PathBuf::from(std::env::var_os("BRIDGE_EXAMPLES").unwrap());
        let report = std::env::var_os("BRIDGE_TRAIN_REPORT")
            .unwrap_or_else(|| "bench/voxel_bridge_train.json".into());
        let summary: serde_json::Value =
            serde_json::from_slice(&std::fs::read(report).unwrap()).unwrap();
        let test_start = (summary["worlds"].as_u64().unwrap() * 9 / 10) as f32;
        let mut counts = [[0usize; 4]; 4];
        let mut selected = 0;
        let mut navigated = 0;
        let mut yaw = 0.;
        let mut pitch = 0.;
        let mut source = BufReader::new(std::fs::File::open(path.join("objects.f32")).unwrap());
        for _ in 0..summary["candidates"].as_u64().unwrap() {
            let mut raw = [0u8; (INPUT + 8) * 4];
            source.read_exact(&mut raw).unwrap();
            let value = |i: usize| f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
            if value(INPUT + 7) < test_start {
                continue;
            }
            let x = std::array::from_fn(value);
            let label = value(INPUT) as usize;
            let class = identify(&x);
            counts[label][class.map_or(0, |(k, _)| k as usize)] += 1;
            let Some((kind, p)) = class else {
                continue;
            };
            let t = estimate(&x, Region::default(), kind, p, &[0.; 13]);
            selected += usize::from(t.ready >= 0.68);
            if kind as usize == label {
                yaw += (t.yaw - value(INPUT + 1)).abs().to_degrees() as f64;
                pitch += (t.pitch - value(INPUT + 2)).abs().to_degrees() as f64;
                navigated += 1;
            }
        }
        let test = &summary["test"];
        assert_eq!(
            serde_json::json!(counts),
            test["confusion_actual_predicted"]
        );
        assert_eq!(navigated, test["navigation_valid_count"].as_u64().unwrap());
        let mean_yaw = yaw / navigated as f64;
        let mean_pitch = pitch / navigated as f64;
        assert!((mean_yaw - test["yaw_mae_deg"].as_f64().unwrap()).abs() < 1e-4);
        assert!((mean_pitch - test["pitch_mae_deg"].as_f64().unwrap()).abs() < 1e-4);
        eprintln!(
            "native {counts:?}, selected={selected}, yaw={mean_yaw:.5}, pitch={mean_pitch:.5}"
        );
    }
}
