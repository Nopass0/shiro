//! Horizontal camera motion from a pair of RGB frames. Only calibrated image
//! dimensions and the actions actually sent to the actuator are available.
use super::motion::Decision;
use super::render::{F, H, W};

const N: usize = 400;
const STEP: f32 = 0.2;

#[derive(Clone)]
struct Histogram {
    offset: [u16; W],
    saved: [f32; N],
    seen: bool,
}

impl Default for Histogram {
    fn default() -> Self {
        let mut offset = [0; W];
        for (x, i) in offset.iter_mut().enumerate() {
            let angle = ((x as f32 - W as f32 * 0.5) / F).atan().to_degrees();
            *i = (N as f32 * 0.5 + angle / STEP).round() as u16;
            assert!(*i >= 2 && *i as usize <= N - 3);
        }
        Self {
            offset,
            saved: [0.; N],
            seen: false,
        }
    }
}

impl Histogram {
    fn edges(&self, image: &[u8]) -> [f32; N] {
        assert_eq!(image.len(), 3 * W * H);
        let mut vertical = [0u16; W];
        for row in image.chunks_exact(3 * W).take(140).step_by(4) {
            for x in 1..W {
                let i = 3 * x;
                let dl =
                    row[i].abs_diff(row[i - 3]) as u16 + row[i + 1].abs_diff(row[i - 2]) as u16;
                vertical[x] += dl.min(64);
            }
        }
        let mut bins = [0.; N];
        for x in 1..W {
            let center = self.offset[x] as usize;
            let v = vertical[x].min(480) as f32;
            bins[center - 1] += v * 0.5;
            bins[center] += v;
            bins[center + 1] += v * 0.5;
        }
        bins
    }

    fn estimate(&mut self, image: &[u8], turn: f32) -> Option<(f32, f32)> {
        let now = self.edges(image);
        let mut best = None;
        if self.seen && now != self.saved && (2.0..=39.).contains(&turn.abs()) {
            let start = (turn.abs() * 0.24 / STEP).ceil() as usize;
            let end = ((turn.abs() * 2.7 / STEP).round() as usize).min(220);
            let mut score = -1.;
            for d in start..=end {
                let (first, second) = if turn > 0. {
                    (&self.saved, &now)
                } else {
                    (&now, &self.saved)
                };
                let mut aa = 120_000.;
                let mut bb = 120_000.;
                let mut ab = 0.;
                for i in (0..N - d).step_by(2) {
                    let a = first[i + d];
                    let b = second[i];
                    aa += a * a;
                    bb += b * b;
                    ab += a * b;
                }
                let sim = ab / (aa * bb).sqrt() * (1. - d as f32 * 0.0007);
                if sim > score {
                    score = sim;
                    best = Some((d as f32 * STEP / turn.abs(), sim));
                }
            }
        }
        self.seen = true;
        self.saved = now;
        best
    }
}

#[derive(Clone)]
pub struct Sensor {
    image: Histogram,
    scale: f32,
    movement: f32,
    samples: [f32; 5],
    confidence: [f32; 5],
}

impl Sensor {
    pub fn new() -> Self {
        Self {
            scale: 1.,
            image: Histogram::default(),
            movement: 0.,
            samples: [0.; 5],
            confidence: [0.; 5],
        }
    }
    pub fn scale(&self) -> f32 {
        self.scale
    }
    /// Compare adjacent real frames against the integrated physical output.
    /// A missed observation leaves the profile and FIFO unchanged.
    pub fn observe(&mut self, image: &[u8]) -> Option<(f32, f32, f32)> {
        let turn = std::mem::take(&mut self.movement);
        let (gain, score) = self.image.estimate(image, turn)?;
        if score > 0.51 && (0.32..=2.6).contains(&gain) {
            self.samples.rotate_right(1);
            self.confidence.rotate_right(1);
            self.samples[0] = gain;
            self.confidence[0] = (score - 0.4) * turn.abs().min(10.);
            let mut best = None;
            for &center in &self.samples {
                let mut count = 0;
                let mut mass = 0.;
                let mut sum = 0.;
                for i in 0..5 {
                    let sample = self.samples[i];
                    if sample > 0. && (center - sample).abs() < 0.18 * center + 0.04 {
                        let weight = self.confidence[i] * [1., 0.92, 0.76, 0.59, 0.39][i];
                        count += 1;
                        sum += weight * sample;
                        mass += weight;
                    }
                }
                if count >= 2 && mass > 1.0 && best.is_none_or(|(w, _)| mass > w) {
                    best = Some((mass, sum / mass));
                }
            }
            if let Some((mass, estimate)) = best {
                let adjust = if mass > 2.5 { 0.9 } else { 0.5 };
                self.scale += adjust * (estimate.clamp(0.43, 2.5) - self.scale);
            }
        }
        Some((gain, score, turn))
    }
    /// Apply after the fixed-lag queue, never to a still-pending turn.
    pub fn apply(&mut self, mut a: Decision) -> Decision {
        let multiplier = if self.scale > 1.31 {
            1.06 / self.scale
        } else if self.scale < 0.74 {
            0.95 / self.scale
        } else {
            1.
        };
        a.yaw = (a.yaw * multiplier).clamp(-14., 14.);
        a.pitch = (a.pitch * multiplier).clamp(-9., 9.);
        self.movement += a.yaw;
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // An independent angular ruler. Draw narrow segments spaced irregularly.
    fn markers(heading: f32) -> Vec<u8> {
        let mut image = vec![0; W * H * 3];
        for a in [-30.0f32, -16., -8., -5., 2., 16., 18., 26., 33., 41.] {
            let x = W as f32 * 0.5 + F * (a - heading).to_radians().tan();
            if x < 2. || x >= W as f32 - 3. {
                continue;
            }
            for y in 14..110 {
                let i = (y * W + x.round() as usize) * 3;
                image[i..i + 6].fill(255);
            }
        }
        image
    }

    fn request(yaw: f32) -> Decision {
        Decision {
            mask: 49,
            yaw,
            pitch: -2.,
        }
    }

    #[test]
    fn both_turn_directions_and_no_observation_without_excitation() {
        for sign in [-1., 1.] {
            let mut sensor = Sensor::new();
            assert!(sensor.observe(&markers(0.)).is_none());
            assert!(sensor.observe(&markers(0.)).is_none());
            let mut angle = 0.;
            for _ in 0..3 {
                let a = sensor.apply(request(sign * 4.));
                angle += 2. * a.yaw;
                let (value, score, turn) = sensor.observe(&markers(angle)).unwrap();
                assert!((turn - a.yaw).abs() < 1e-5 && score > 0.51);
                assert!((value - 2.).abs() < 0.12, "gain={value}");
            }
            let cmd = sensor.apply(request(14.));
            assert_eq!(cmd.mask, 49);
            assert!((6.5..8.5).contains(&cmd.yaw));
            assert!((-1.25..-0.9).contains(&cmd.pitch));
        }
    }

    #[test]
    fn stale_and_uniform_frames_do_not_teach_or_exceed_limits() {
        let mut sensor = Sensor::new();
        let dark = vec![0; 3 * H * W];
        for frame in [dark, markers(0.)] {
            for _ in 0..10 {
                sensor.observe(&frame);
                let input = request(5.);
                assert_eq!(sensor.apply(input), input);
            }
        }
        assert_eq!(sensor.scale(), 1.);
        sensor.scale = 0.43;
        let input = Decision {
            mask: 53,
            yaw: -12.,
            pitch: 7.,
        };
        let bounded = sensor.apply(input);
        assert_eq!(
            bounded,
            Decision {
                mask: 53,
                yaw: -14.,
                pitch: 9.
            }
        );
        assert!(std::mem::size_of::<Sensor>() < 2500);
    }

    #[test]
    fn accumulation_between_observations_uses_final_motor_commands() {
        let mut sensor = Sensor::new();
        sensor.observe(&markers(0.));
        for a in [1., 2., 3., -1.] {
            sensor.apply(request(a));
        }
        let (value, _, turn) = sensor.observe(&markers(10.)).unwrap();
        assert!((turn - 5.).abs() < 1e-5 && (value - 2.).abs() < 0.12);
        // A single sample never changes the actuator command.
        assert_eq!(sensor.scale(), 1.);
        assert_eq!(sensor.apply(request(1.)), request(1.));
    }
}
