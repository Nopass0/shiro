//! Optional practice-only layer. A completed demonstration supplies one number.
//! No device hooks. All keys, rotation and position belong to this exercise.
use crate::driver;
#[cfg(test)]
pub use crate::driver::Track;
pub use crate::driver::{Drive, Motor, Read};
use crate::scene::{Action, FWD, N, RUN};
use crate::sight::Sight;

pub const LENGTH: usize = 160;
pub const MIN_FORWARD: u32 = 20;

#[derive(Debug, Clone, Copy, Default)]
pub struct Lesson {
    pub ticks: u32,
    pub forward: u32,
    pub run: u32,
}
impl Lesson {
    pub fn observe(&mut self, keys: u8) {
        assert!(keys < 128 && self.ticks < LENGTH as u32);
        self.ticks += 1;
        if keys & FWD != 0 {
            self.forward += 1;
            self.run += u32::from(keys & RUN != 0);
        }
    }
    pub fn ready(&self) -> Option<f32> {
        (self.ticks == LENGTH as u32 && self.forward >= MIN_FORWARD)
            .then(|| self.run as f32 / self.forward as f32)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Pace {
    pub fraction: Option<f32>,
    pub tally: Lesson,
    pub proposed: u32,
    pub starts: u32,
    pub modified: u32,
    pub active: bool,
    pub burst: f32,
}
impl Pace {
    pub fn begin(&mut self, fraction: Option<f32>, burst: f32) {
        assert!(fraction.is_none_or(|p| (0.0..=1.0).contains(&p)));
        assert!((0.0..=8.0).contains(&burst));
        *self = Self {
            fraction,
            burst,
            ..Self::default()
        };
    }
    pub fn adjust(&mut self, mut action: Action, gap: u32) -> Action {
        assert!(action.bounded());
        if gap > 1 {
            self.active = false;
        }
        self.tally.ticks += 1;
        if action.keys & FWD != 0 {
            self.tally.forward += 1;
        }
        let offered = action.keys & RUN != 0;
        self.proposed += u32::from(offered);
        if let Some(p) = self.fraction {
            // The controller may veto an existing sprint. It can never add
            // forward motion, a sprint or any other action. No hold on gaps.
            let debt = p * self.tally.forward as f32 - self.tally.run as f32;
            let start = 0.5 + self.burst.min((self.tally.forward as f32) * p * (1. - p));
            let limit = if self.active { 0.5 - self.burst } else { start };
            if offered && (p == 0. || debt < limit) {
                action.keys &= !RUN;
                self.modified += 1;
            }
        }
        let now = action.keys & RUN != 0;
        self.starts += u32::from(now && !self.active);
        self.active = now;
        self.tally.run += u32::from(now);
        action
    }
}

#[derive(Clone)]
pub struct Pilot {
    inner: driver::Pilot,
    pub pace: Pace,
}
impl std::ops::Deref for Pilot {
    type Target = driver::Pilot;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
impl Pilot {
    pub fn new() -> Self {
        Self {
            inner: driver::Pilot::new(),
            pace: Pace::default(),
        }
    }
    pub fn choose(
        &mut self,
        time: u32,
        command: u8,
        rgb: &[u8; N],
        sight: &Sight,
        drive: Drive,
        motor: Option<&Motor>,
    ) -> Read {
        let mut e = self.inner.choose(time, command, rgb, sight, drive, motor);
        e.action = self.pace.adjust(e.action, e.gap);
        e
    }
    pub fn apply(&mut self, action: Action) {
        self.inner.apply(action)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{JUMP, LEFT, TAG};
    #[test]
    fn only_a_complete_lesson_can_contribute() {
        for walked in [0, 1, 19, 20, 21, 40, 159, 160] {
            let mut demo = Lesson::default();
            for t in 0..LENGTH {
                assert_eq!(demo.ready(), None);
                let forward = if t < walked { FWD } else { 0 };
                demo.observe(forward | if t % 2 == 0 { RUN } else { 0 });
            }
            assert_eq!(demo.ready().is_some(), walked >= 20);
            if let Some(p) = demo.ready() {
                assert_eq!(p, walked.div_ceil(2) as f32 / walked as f32);
            }
        }
    }
    #[test]
    fn no_new_key_or_camera_edit() {
        for p in [None, Some(0.), Some(0.2), Some(0.5), Some(0.8), Some(1.)] {
            let mut pace = Pace::default();
            pace.begin(p, 1.);
            let mut seen = 0;
            for keys in 0..128 {
                let a = Action {
                    keys,
                    yaw: -3.,
                    pitch: 1.,
                };
                if !a.bounded() {
                    continue;
                }
                let b = pace.adjust(a, if keys % 3 == 2 { 2 } else { 1 });
                assert!(
                    b == a || (b.keys == a.keys & !RUN && b.yaw == a.yaw && b.pitch == a.pitch)
                );
                if p == None || p == Some(1.) {
                    assert_eq!(b, a);
                }
                if p == Some(0.) {
                    assert_eq!(b.keys & RUN, 0);
                }
                assert!(b.bounded());
                seen += 1;
            }
            assert_eq!(pace.tally.ticks, seen);
        }
    }
    #[test]
    fn a_sufficient_motor_budget_tracks_the_requested_share() {
        let mut pace = Pace::default();
        let a = Action {
            keys: FWD | RUN | JUMP | TAG | LEFT,
            yaw: 3.,
            pitch: 1.,
        };
        for k in 0..=100 {
            let p = k as f32 / 100.;
            pace.begin(Some(p), 1.);
            for i in 1..=300 {
                let b = pace.adjust(a, 1);
                assert_eq!(a.keys & !RUN, b.keys & !RUN);
                let error = (pace.tally.run as f32 - p * i as f32).abs();
                assert!(error < 1.501, "{i} {p} {error}");
            }
            pace.begin(None, 0.);
            assert_eq!(pace.tally.ticks, 0);
            assert_eq!(pace.modified, 0);
        }
    }
}
