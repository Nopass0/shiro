//! Input clocks and the independent scorer for simultaneous motion and tagging.
//! The programme chooses a goal at the beginning and after verified contacts.
//! A replacement request can interrupt the current approach at any time.
use crate::policy::{Drive, Motor, Pilot, Read};
use crate::scene::*;
use crate::sight::Sight;
use std::time::Instant;
pub const END: u32 = 300;
pub const NEED: u32 = 3;
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rate {
    Full,
    Half,
    Slow,
    Mixed,
    Drop,
}
impl Rate {
    pub fn fresh(self, seed: u32, t: u32) -> bool {
        if t <= 1 {
            return true;
        }
        match self {
            Self::Full => true,
            Self::Half => t % 2 == 1,
            Self::Slow => t % 4 == 1,
            Self::Mixed | Self::Drop => {
                [0, 1, 3, 7, 9, 10, 13, 15, 16, 18, 22, 23].contains(&((t - 1 + seed % 24) % 24))
            }
        }
    }
}
pub const RATES: [Rate; 5] = [Rate::Full, Rate::Half, Rate::Mixed, Rate::Drop, Rate::Slow];
pub fn route(seed: u32) -> [u8; K] {
    let mut order = std::array::from_fn(|i| i as u8);
    let mut rng = Random(seed as u64 ^ 0xab89_1180_8124_3617);
    for i in (1..K).rev() {
        order.swap(i, rng.next() as usize % (i + 1));
    }
    // Include a pair that share the hue. Another has exactly the same glyph.
    let first = order[0];
    let pair = first ^ 1;
    let s = order.iter().position(|&id| id == pair).unwrap();
    order.swap(1, s);
    let s = order
        .iter()
        .skip(2)
        .position(|&id| id % 2 == pair % 2)
        .unwrap();
    order.swap(2, s + 2);
    order
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Score {
    pub found: u32,
    pub first: u32,
    pub good_tags: u32,
    pub tags: u32,
    pub wrong: u32,
    pub moved: u32,
    pub springs: u32,
    pub simultaneous: u32,
    pub lateral: u32,
    pub yaw_sum: f32,
    pub chosen: u32,
    pub false_choice: u32,
    pub unobserved: u32,
    pub guided: u32,
    pub stale: u32,
    pub old: u32,
    pub longest: u32,
    pub missing: u32,
    pub switch: u32,
    pub reacquire: u32,
    pub rejected: u32,
    pub blocked: u32,
}
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum State {
    #[default]
    Active,
    Done,
    Expired,
    Interrupted,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Event {
    pub moment: u32,
    pub goal: u8,
    pub read: Read,
    pub fresh: bool,
    pub callback: bool,
    pub visible: bool,
    pub contact: bool,
    pub hit: bool,
    pub wrong: bool,
    pub truth: u8,
    pub us: f64,
}
impl Event {
    pub fn score(&mut self, w: &World, spots: &[Spot; K], hide: bool) {
        let q = w.relative(w.orb(self.goal, 0.));
        self.visible = !hide
            && spots[self.goal as usize].depth > 0.26
            && q.yaw.abs() < 35.
            && q.pitch.abs() < 18.;
        let pressed = self.read.action.keys & TAG != 0;
        self.contact = !hide && w.up >= 0.44 && q.inside();
        self.hit = self.contact && pressed;
        self.truth = 255;
        if let Some(track) = self.read.track {
            let mut best = 0.58;
            for (i, p) in spots.iter().enumerate() {
                if (hide && i as u8 == self.goal) || p.depth <= 0.26 {
                    continue;
                }
                let dx = (track.x - p.x).abs() / p.radius;
                let dy = (track.y - p.y).abs() / p.radius;
                let ds = (track.r - p.radius).abs() / p.radius;
                let d = dx.max(dy).max(ds);
                if d < best {
                    best = d;
                    self.truth = p.id;
                }
            }
        }
        self.wrong = pressed
            && (self.truth != self.goal
                || (!self.contact
                    && w.up >= 0.44
                    && w.objects()
                        .iter()
                        .any(|&o| o.id != self.goal && w.relative(o).inside())));
        if self.wrong {
            self.hit = false;
        }
    }
}
pub struct Arena {
    pub w: World,
    pub pilot: Pilot,
    pub rate: Rate,
    pub state: State,
    pub score: Score,
    pub next: u8,
    pub index: usize,
    pub queue: [u8; K],
    pub frame: Box<[u8; N]>,
    pub last: Event,
    pub hide: bool,
    pub frozen: bool,
    pub silent: bool,
    pub freeze_at: u32,
    pub stamp: u32,
    pub delay: u32,
    pub since: u32,
    pub lock: bool,
}
impl Arena {
    pub fn new(seed: u32, hard: bool, rate: Rate) -> Self {
        let queue = route(seed);
        Self {
            w: World::new(seed, hard),
            pilot: Pilot::new(),
            rate,
            state: State::Active,
            score: Score::default(),
            next: queue[0],
            index: 0,
            queue,
            frame: Box::new([0; N]),
            last: Event::default(),
            hide: false,
            frozen: false,
            silent: false,
            freeze_at: 0,
            stamp: 0,
            delay: 0,
            since: 1,
            lock: false,
        }
    }
    pub fn issue(&mut self, id: u8) {
        if self.state != State::Active || id as usize >= K || self.next == id {
            return;
        }
        self.next = id;
        self.since = self.w.step + 1;
        self.score.switch += 1;
        self.lock = false;
    }
    pub fn freeze(&mut self) {
        self.frozen = true;
        self.freeze_at = self.w.step;
    }
    pub fn step(&mut self, sight: &Sight, drive: Drive, motor: Option<&Motor>) -> Event {
        if self.state != State::Active {
            return Event::default();
        }
        let t = self.w.step + 1;
        let slot = self.rate.fresh(self.w.seed, t);
        let mut fresh = slot && !self.frozen;
        // Test fixtures can present a black camera even when the timestamp
        // increases. Identical repeated RGB callbacks are not observations.
        let mut points = [Spot::default(); K];
        if fresh {
            let prior = if self.stamp > 0 {
                Some(*self.frame)
            } else {
                None
            };
            if self.silent {
                self.frame.fill(0);
            } else {
                points = self
                    .w
                    .frame(&mut self.frame, self.hide.then_some(self.next));
            }
            fresh = prior.is_none_or(|last| last != *self.frame) && !flat(&self.frame);
        }
        let mut e = Event {
            moment: t,
            goal: self.next,
            fresh,
            callback: slot || self.rate != Rate::Drop,
            ..Event::default()
        };
        if fresh {
            self.stamp = t;
            let clock = Instant::now();
            e.read = self
                .pilot
                .choose(t, e.goal, &self.frame, sight, drive, motor);
            self.pilot.apply(e.read.action);
            e.us = clock.elapsed().as_secs_f64() * 1.0e6;
            e.score(&self.w, &points, self.hide);
            self.score.found += 1;
            if e.read.used_memory {
                self.score.guided += 1;
            }
            if let Some(m) = e.read.track {
                self.score.chosen += 1;
                self.score.old += u32::from(m.id != e.goal);
                if e.truth != e.goal {
                    self.score.false_choice += 1;
                } else if !self.lock {
                    self.lock = true;
                    self.score.reacquire += t - self.since;
                    if self.score.first == 0 {
                        self.score.first = t;
                    }
                }
            } else if e.visible {
                self.score.unobserved += 1;
            }
        } else {
            self.score.missing += 1;
            self.score.rejected += u32::from(e.callback);
            self.score.blocked += u32::from(!e.callback);
            self.score.stale += u32::from(e.read.action != Action::default());
            if t.saturating_sub(self.stamp) >= 4 {
                self.state = State::Interrupted;
            }
        }
        let a = e.read.action;
        self.score.springs += u32::from(a.keys & JUMP != 0);
        self.score.simultaneous += u32::from(a.mixed());
        self.score.moved += u32::from(a.keys & (FWD | BACK | LEFT | RIGHT) != 0);
        self.score.lateral += u32::from(a.keys & (LEFT | RIGHT) != 0);
        self.score.yaw_sum += a.yaw.abs();
        self.score.tags += u32::from(a.keys & TAG != 0);
        self.score.wrong += u32::from(e.wrong);
        self.w.advance(a);
        self.delay = t - self.since + 1;
        if e.hit {
            self.score.good_tags += 1;
            self.score.longest = self.score.longest.max(self.delay);
            if self.score.good_tags == NEED {
                self.state = State::Done;
            } else {
                self.index += 1;
                while self.queue[self.index] == self.next {
                    self.index += 1;
                }
                self.issue(self.queue[self.index]);
            }
        }
        if t == END && self.state == State::Active {
            self.state = State::Expired;
        }
        self.last = e;
        e
    }
}

fn flat(frame: &[u8; N]) -> bool {
    let first = frame[0] as i32;
    frame
        .iter()
        .step_by(3 * 37)
        .all(|c| (*c as i32 - first).abs() < 14)
}
