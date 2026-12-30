//! Time from the frozen pilot's jump request to the next plane, inferred
//! from its RGB features and acknowledged commands. No simulator reference.
use crate::{motion::Decision, slalom::brain::Driver};

pub const N: usize = 24;
const H: usize = 10;
const P: usize = (N + 1) * H + (H + 1);
pub struct Timer([f32; P]);

impl Timer {
    pub fn read(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), 4 + P * 4);
        assert_eq!(&bytes[..4], b"SJS1");
        let mut params = [0.; P];
        for (w, raw) in params.iter_mut().zip(bytes[4..].chunks_exact(4)) {
            *w = f32::from_le_bytes(raw.try_into().unwrap());
            assert!(w.is_finite() && w.abs() < 32.);
        }
        Self(params)
    }
    pub fn predict(&self, x: &[f32; N]) -> f32 {
        let w = &self.0;
        let mut value = w[P - 1];
        for i in 0..H {
            let mut z = w[N * H + i];
            for (f, p) in x.iter().zip(w[i * N..].iter()) {
                z += f * p;
            }
            value += z.tanh() * w[(N + 1) * H + i];
        }
        9. + 3. * value
    }
}

#[derive(Default)]
pub struct Memory {
    prev: [f32; 4],
    turn: f32,
    pub blocked: u8,
    view: [f32; 4],
}

impl Memory {
    pub fn record(&mut self, raw: Decision, received: Decision) {
        self.turn = 0.75 * self.turn + 0.25 * received.yaw.abs();
        self.blocked = if raw.mask & 32 != 0 && received.mask & 32 == 0 {
            self.blocked.saturating_add(1)
        } else {
            0
        };
    }
    pub fn encode(
        &mut self,
        pilot: &Driver,
        action: Decision,
        delay: usize,
        fresh: bool,
        estimate: f32,
    ) -> [f32; N] {
        let eye = &pilot.sensor.vector;
        let z = &pilot.out;
        let span = (eye[2] - eye[1]).abs();
        let width = (eye[34] - eye[33]).abs();
        let near = [z[7], span, width, eye[38]];
        let raw = [
            z[7] * 3. - 1.,
            z[6].abs() * 2.,
            z[8] * 0.1,
            z[2].abs(),
            z[4].abs(),
            z[3] * 0.25,
            eye[0],
            span - 1.,
            eye[5].abs() * 2.,
            eye[7],
            eye[32],
            width - 1.,
            eye[37].abs() * 2.,
            eye[38],
            eye[43],
            4. * (near[0] - self.prev[0]),
            2. * (near[1] - self.prev[1]),
            2. * (near[2] - self.prev[2]),
            3. * (near[3] - self.prev[3]),
            self.turn / 5.,
            action.yaw.abs() / 9.,
            delay as f32 - 1.,
            self.blocked.min(10) as f32 / 5. - 1.,
            estimate - 1.,
        ];
        if fresh {
            self.prev = self.view;
            self.view = near;
        }
        raw.map(|v| v.clamp(-2., 2.))
    }
}

/// Actuator feedback only. It never reads gate data, the true sensitivity,
/// velocity or the schedule of the simulated loss of sprint.
#[derive(Default)]
pub struct Feet {
    pub mem: Memory,
    wait: u8,
    lock: u8,
}
impl Feet {
    pub fn tick(&mut self, mut key: u8, delay: impl FnOnce() -> u8) -> u8 {
        self.lock = self.lock.saturating_sub(1);
        if self.wait > 0 {
            self.wait -= 1;
            if self.wait == 0 {
                key |= 16;
            } else {
                key &= !16;
            }
        } else if key & 16 != 0 && self.mem.blocked >= 3 {
            if self.lock == 0 {
                self.wait = delay();
                assert!(self.wait <= 8);
                self.lock = 8;
            }
            if self.wait > 0 || self.lock != 8 {
                key &= !16;
            }
        }
        key
    }
}
impl Timer {
    /// The apex occurs 6.6/23 seconds after launch at 20 ticks per second.
    pub fn wait(&self, feature: &[f32; N]) -> u8 {
        (self.predict(feature) - 6.6 / (23.0 * 0.05))
            .round()
            .clamp(0., 8.) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_prior_feedback_can_enable_adjustment() {
        let mut feet = Feet::default();
        for _ in 0..3 {
            assert_eq!(feet.tick(49, || panic!("insufficient evidence")), 49);
            feet.mem.record(
                Decision {
                    mask: 49,
                    ..Decision::default()
                },
                Decision {
                    mask: 17,
                    ..Decision::default()
                },
            );
        }
        assert_eq!(feet.tick(49, || 4), 33);
        for _ in 0..3 {
            assert_eq!(feet.tick(49, || panic!("already scheduled")), 33);
        }
        assert_eq!(feet.tick(41, || panic!("already scheduled")), 57);
        assert_eq!(feet.tick(49, || panic!("still locked")), 33);
    }

    #[test]
    fn no_denial_leaves_all_actions_untouched() {
        let mut feet = Feet::default();
        for mask in 0..=63 {
            let key = Decision {
                mask,
                ..Decision::default()
            };
            assert_eq!(feet.tick(mask, || panic!("unchanged")), mask);
            feet.mem.record(key, key);
        }
    }
    #[test]
    fn bounded_delay_and_zero_case() {
        let mut timer = Timer([0.; P]);
        let x = [0.; N];
        assert_eq!(timer.wait(&x), 3);
        timer.0[P - 1] = 10.;
        assert_eq!(timer.wait(&x), 8);
        timer.0[P - 1] = -10.;
        assert_eq!(timer.wait(&x), 0);
        let mut feet = Feet::default();
        feet.mem.blocked = 3;
        assert_eq!(feet.tick(49, || 0), 49);
        assert_eq!(feet.tick(49, || panic!("still locked")), 33);
    }
}
