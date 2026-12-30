//! Bounded series of three-goal maps. The new instruction reaches only the
//! current simulator on its next scheduled RGB observation. Never ask the
//! controller about ground-truth entities, timing or map layout.
use crate::{
    driver::Track,
    policy::{Drive, Motor},
    scene::{Action, K, N},
    sight::Sight,
    trial::{Arena, Rate, State, NEED},
};

pub const ROUNDS: u32 = 6;
pub const GOALS: u32 = ROUNDS * NEED;
#[derive(Copy, Clone, Debug)]
pub struct Config {
    pub seed: u32,
    pub rate: Rate,
    pub varied: bool,
    pub walk: bool,
}

impl Config {
    fn open(self, n: u32) -> Arena {
        let mut a = Arena::new(self.seed.wrapping_add(n), self.varied, self.rate);
        if self.walk && self.rate != Rate::Slow {
            let cap = if self.rate == Rate::Full { 1. } else { 0.5 };
            a.pilot.pace.begin(Some(0.5), cap);
        }
        a.w.frame(&mut a.frame, None);
        a
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Status {
    pub round: u32,
    pub tick: u32,
    /// Newly acquired frame number, may lag tick when the sensor is slow.
    pub frame: u32,
    pub goal: u8,
    pub state: State,
    pub action: Action,
    pub track: Option<Track>,
    pub fresh: bool,
    pub hits: u32,
    pub jumps: u32,
    pub mistakes: u32,
    pub mixed: u32,
    pub changes: u32,
    pub last_hit: Option<(u32, u8)>,
    pub revision: u64,
    pub applied: Option<(u32, u8)>,
    pub decision_us: f64,
}

pub struct Series {
    config: Config,
    arena: Arena,
    view: Status,
    pending: Option<(u64, u8)>,
}
impl Series {
    pub fn new(config: Config) -> Self {
        let arena = config.open(0);
        let view = Status {
            round: 1,
            goal: arena.next,
            ..Default::default()
        };
        Self {
            config,
            arena,
            view,
            pending: None,
        }
    }

    pub fn pixels(&self) -> &[u8; N] {
        &self.arena.frame
    }

    pub fn status(&self) -> Status {
        self.view
    }

    /// Last request wins until the next opportunity to act. Superseded,
    /// duplicate, invalid and post-finish revisions cannot change the goal.
    pub fn request(&mut self, revision: u64, goal: u8) -> bool {
        if goal as usize >= K
            || self.view.state != State::Active
            || revision <= self.pending.map_or(self.view.revision, |v| v.0)
        {
            return false;
        }
        self.pending = Some((revision, goal));
        true
    }

    pub fn tick(&mut self, sight: &Sight, net: &Motor) -> Status {
        let v = &mut self.view;
        if v.state != State::Active {
            return *v;
        }
        if self.arena.state == State::Done {
            self.arena = self.config.open(v.round);
            v.round += 1;
            v.track = None;
        }
        let a = &mut self.arena;
        v.tick += 1;
        if a.rate.fresh(a.w.seed, a.w.step + 1) {
            if let Some((revision, goal)) = self.pending.take() {
                v.revision = revision;
                v.applied = Some((v.tick, goal));
                v.changes += u32::from(a.next != goal);
                a.issue(goal);
                v.track = None;
            }
        }
        let e = a.step(sight, Drive::Steady, Some(net));
        v.fresh = e.fresh;
        v.goal = a.next;
        v.action = e.read.action;
        if e.fresh {
            v.frame = v.tick;
            v.decision_us = e.us;
            v.track = e.read.track.filter(|t| t.id == a.next && !e.hit);
        }
        if e.hit {
            v.last_hit = Some((v.tick, e.goal));
            v.hits += 1;
        }
        v.jumps += u32::from(v.action.keys & crate::scene::JUMP != 0);
        v.mixed += u32::from(v.action.mixed());
        v.mistakes += u32::from(e.wrong);
        if a.state != State::Done || v.round == ROUNDS {
            v.state = a.state;
        }
        *v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn practice(rate: Rate) -> Series {
        Series::new(Config {
            seed: 1_046_201,
            rate,
            varied: false,
            walk: false,
        })
    }

    #[test]
    fn slow_camera_supersedes_pending_target_and_never_repeats_input() {
        let (eyes, motor) = crate::weights();
        let mut game = practice(Rate::Slow);
        let goal = game.tick(&eyes, &motor).goal;
        assert!(!game.request(1, K as u8));
        assert!(game.request(1, (goal + 1) % 6));
        assert!(game.request(2, (goal + 2) % 6));
        assert!(!game.request(2, (goal + 3) % 6));
        for _ in 2..=4 {
            let s = game.tick(&eyes, &motor);
            assert_eq!(s.goal, goal);
            assert!(!s.fresh);
            assert_eq!(s.action, Action::default());
        }
        let s = game.tick(&eyes, &motor);
        assert_eq!(
            (s.goal, s.revision, s.applied),
            ((goal + 2) % 6, 2, Some((5, (goal + 2) % 6)))
        );
        assert!(s.track.is_none_or(|t| t.id == s.goal));
        assert!(!game.request(1, goal));
    }

    #[test]
    fn exercise_finishes_or_times_out_once_and_does_not_restart() {
        let (eyes, motor) = crate::weights();
        for rate in crate::trial::RATES {
            let mut game = practice(rate);
            for _ in 1..=ROUNDS * crate::trial::END {
                let s = game.tick(&eyes, &motor);
                assert!(s.action.bounded());
                assert!(s.fresh || s.action == Action::default());
                assert!(s.frame <= s.tick && s.hits <= GOALS);
                if s.state != State::Active {
                    break;
                }
            }
            let s = game.status();
            assert!(matches!(s.state, State::Done | State::Expired), "{s:?}");
            if rate == Rate::Full {
                assert_eq!(s.hits, GOALS);
                // Nearby targets can both be reached during one jump.
                assert!(s.mixed > 0 && s.jumps >= ROUNDS, "{s:?}");
            }
            assert!(!game.request(3, 4));
            assert_eq!(s.tick, game.tick(&eyes, &motor).tick);
        }
    }

    #[test]
    fn freeze_aborts_without_a_restart_in_another_round() {
        let (eyes, motor) = crate::weights();
        let mut game = practice(Rate::Full);
        game.tick(&eyes, &motor);
        game.arena.freeze();
        for _ in 0..6 {
            assert_eq!(game.tick(&eyes, &motor).action, Action::default());
        }
        let s = game.status();
        assert_eq!((s.round, s.tick, s.state), (1, 5, State::Interrupted));
        assert!(!game.request(2, 0));
    }
}
