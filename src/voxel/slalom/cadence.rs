//! A controller tick may occur without a camera tick. Only an actual new
//! observation advances RGB motion state. Keep the most recent image summary
//! and integrate the actions already *applied*, not the ones in the FIFO.
use super::super::motion::Decision;
use super::retina::{Retina, OBS};

#[derive(Clone, Default)]
pub struct Cadence {
    age: u32,
    yaw: f32,
    pitch: f32,
    forward: f32,
    lateral: f32,
    jump: bool,
    last: Decision,
}

impl Cadence {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn applied(&mut self, input: Decision) {
        self.last = input;
        self.age = self.age.saturating_add(1);
        self.yaw += input.yaw;
        self.pitch += input.pitch;
        let (s, c) = self.yaw.to_radians().sin_cos();
        let key = |b: u8| ((input.mask >> b) & 1) as f32;
        let f = (key(0) - key(1)) * (0.67 + 0.33 * key(5));
        let x = (key(3) - key(2)) * 0.67;
        self.forward += f * c - x * s;
        self.lateral += f * s + x * c;
        self.jump |= key(4) != 0.;
    }

    pub fn input(
        &mut self,
        eye: &mut Retina,
        pixels: Option<&[u8]>,
        goal: usize,
        pending: &[Decision],
    ) {
        if let Some(frame) = pixels {
            eye.view(frame, goal);
            self.reset();
        } else {
            assert!((1..=3).contains(&self.age), "stale camera stream");
            let key = |b: u8| ((self.last.mask >> b) & 1) as f32;
            eye.vector[48..54].copy_from_slice(&[
                key(0),
                key(5),
                key(3) - key(2),
                key(4),
                self.last.yaw / 13.,
                self.last.pitch / 6.,
            ]);
        }
        eye.pending(pending);
        eye.vector[OBS - 22..OBS - 14].copy_from_slice(&[
            (self.age == 0) as u8 as f32,
            self.age as f32 / 2.,
            self.yaw / 18.,
            self.pitch / 9.,
            self.forward / 2.,
            self.lateral / 2.,
            self.jump as u8 as f32,
            (self.age == 1) as u8 as f32,
        ]);
    }
}

impl Cadence {
    /// Same binary readout for training and deployment. No simulator state here.
    pub fn decide(
        &mut self,
        pilot: &mut super::brain::Driver,
        head: &super::brain::Head,
        rgb: Option<&[u8]>,
        goal: usize,
        queue: &mut super::lag::Pending,
        delay: usize,
    ) -> Decision {
        if rgb.is_none() && !(1..=3).contains(&self.age) {
            *queue = super::lag::Pending::default();
            pilot.reset();
            self.reset();
            return Decision::default();
        }
        self.input(&mut pilot.sensor, rgb, goal, queue.planned(delay));
        pilot.tick += 1;
        pilot.out = head.infer(&pilot.sensor, &mut pilot.memory);
        let request = super::brain::Head::command(pilot.out, pilot.threshold);
        let action = queue.push(request, delay);
        pilot.sensor.acted(action);
        self.applied(action);
        action
    }
}

/// A visual clock for the model's own depth estimate (channel 7, trained
/// toward inverse range). No absolute position, ground truth or goal changes.
#[derive(Clone, Default)]
pub struct VisualClock {
    age: u32,
}

impl VisualClock {
    pub fn reset(&mut self) {
        self.age = 0;
    }

    pub fn next(&mut self, inverse: f32, policy: u32) -> bool {
        let period = match policy {
            1..=4 => policy,
            5 => {
                if inverse > 0.24 {
                    1
                } else {
                    3
                }
            }
            6 => {
                if inverse > 0.33 {
                    1
                } else {
                    4
                }
            }
            7 => {
                if inverse > 0.29 {
                    1
                } else {
                    3
                }
            }
            8 => {
                if inverse > 0.26 {
                    1
                } else {
                    4
                }
            }
            9 => {
                if inverse > 0.32 {
                    1
                } else {
                    2
                }
            }
            10 => {
                if inverse > 0.30 {
                    2
                } else {
                    4
                }
            }
            _ => 1,
        };
        let requested = self.age == 0 || self.age >= period;
        self.age = if requested { 1 } else { self.age + 1 };
        requested
    }
}
