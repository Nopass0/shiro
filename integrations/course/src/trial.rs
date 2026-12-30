//! Tick scheduling, interruption, and simulator-only actuator for Shiro Gates.
use crate::brain::{Action, Brain};
use crate::recovery::{Monitor, Stats};
use crate::world::{World, FRAME, FWD, HEIGHT, JUMP, RUN, WIDTH};
use std::time::Instant;
pub const TICKS: u16 = 160;
const MIXED: [u16; 15] = [1, 2, 1, 4, 1, 3, 1, 1, 2, 2, 3, 1, 2, 1, 4];
const EVENT: u16 = 57;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Driver {
    Gates,
    Pace,
    Stride,
    Periodic,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rate {
    Full,
    Half,
    Quarter,
    Mixed,
    Drop,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))] // Injected in the equivalence runner only.
pub enum Fault {
    None,
    Frozen,
    Mouse,
    Focus,
    Blank,
    Clock,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Running,
    Finished,
    Timeout,
    Interrupted,
    Cancelled,
}
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub seed: u32,
    pub rolling: bool,
    pub mode: Driver,
    pub rate: Rate,
    pub fault: Fault,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 48332,
            rolling: false,
            mode: Driver::Stride,
            rate: Rate::Full,
            fault: Fault::None,
        }
    }
}
#[cfg(windows)]
impl Driver {
    pub fn label(self) -> &'static str {
        match self {
            Self::Gates => "Базовая сеть",
            Self::Pace => "По частоте",
            Self::Stride => "Упреждение",
            Self::Periodic => "Таймер",
        }
    }
}
#[cfg(windows)]
impl Rate {
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "20 кадров/с",
            Self::Half => "10 кадров/с",
            Self::Quarter => "5 кадров/с",
            Self::Mixed => "Переменная",
            Self::Drop => "Пропуски",
        }
    }
}
/// Drop exactly one eligible request either side of the actuator. A late
/// removal still consumes the refractory interval. No wall-clock delay.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub enum Loss {
    #[default]
    Off,
    Before,
    After,
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct Exercise {
    pub loss: Loss,
    pub gate: usize,
    pub verify: bool,
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct Evidence {
    pub lost: u16,
    pub airborne: u16,
    pub through: u16,
    pub blocked: u16,
    pub monitor: Stats,
}

pub struct Trial {
    pub exercise: Exercise,
    pub evidence: Evidence,
    verifier: Option<Monitor>,
    pub cfg: Config,
    pub status: Status,
    pub world: World,
    pub picture: Vec<u8>,
    pub action: Action,
    pub yaw: f32,
    pub pitch: f32,
    pub tick: u16,
    pub changed: bool,
    pub dropped: bool,
    pub actions: u16,
    pub refinements: u16,
    pub forward: u16,
    pub jumps: u16,
    pub triples: u16,
    pub equal: u16,
    pub equal_actions: u16,
    pub dropped_count: u16,
    pub started: u16,
    pub stop: u16,
    pub finish: u16,
    pub before: u16,
    pub after: u16,
    pub post: u16,
    pub inference_ns: u64,
    pub frame_ns: u64,
    pub ticks_without_input: u16,
    brain: Brain,
    prior: Vec<u8>,
    next: u16,
    index: usize,
    last_jump: u16,
    press: bool,
    freeze: bool,
    gate_open: bool,
    scheduled_actions: u16,
}
impl Trial {
    pub fn new(cfg: Config) -> Self {
        let world = World::new(cfg.seed, cfg.rolling);
        let mut picture = vec![0; FRAME];
        let (pitch, yaw) = (world.map.pitch, world.map.yaw);
        world.draw(&mut picture, WIDTH, HEIGHT, pitch, yaw);
        Self {
            exercise: Exercise::default(),
            evidence: Evidence::default(),
            verifier: None,
            cfg,
            status: Status::Running,
            world,
            picture,
            action: Action::default(),
            yaw,
            pitch,
            tick: 0,
            changed: true,
            dropped: false,
            actions: 0,
            refinements: 0,
            forward: 0,
            jumps: 0,
            triples: 0,
            equal: 0,
            equal_actions: 0,
            dropped_count: 0,
            started: 0,
            stop: 0,
            finish: 0,
            before: 0,
            after: 0,
            post: 0,
            inference_ns: 0,
            frame_ns: 0,
            ticks_without_input: 0,
            brain: Brain::new(),
            prior: vec![0; FRAME],
            next: 1,
            index: cfg.seed as usize % MIXED.len(),
            last_jump: 0,
            press: false,
            freeze: false,
            gate_open: true,
            scheduled_actions: 0,
        }
    }

    pub fn configure(&mut self, settings: Exercise) {
        assert_eq!(self.tick, 0);
        assert!(settings.gate < self.world.map.gates.len());
        self.exercise = if self.cfg.mode == Driver::Stride {
            settings
        } else {
            Exercise::default()
        };
        self.verifier = self.exercise.verify.then(Monitor::new);
    }

    pub fn freeze(&mut self) {
        if self.status == Status::Running && self.tick > 0 {
            self.freeze = true;
        }
    }
    pub fn frozen(&self) -> bool {
        self.freeze
    }
    pub fn cancel(&mut self) {
        self.disable();
        self.status = Status::Cancelled;
        self.action = Action::default();
    }
    fn disable(&mut self) {
        if self.gate_open {
            self.stop = self.tick;
        }
        self.gate_open = false;
        self.press = false;
        self.brain.reset();
        self.verifier = None;
    }
    fn execute(&mut self, mut a: Action) -> Action {
        if self.changed {
            if let Some(verifier) = &mut self.verifier {
                a = verifier.observe(a, &self.picture, self.tick);
                self.evidence.monitor = verifier.stats;
            }
        }
        // Simulator instrumentation is intentionally downstream from the
        // monitor and independent of its prediction. No ground truth goes back.
        let e = self.exercise;
        let drop = e.loss != Loss::Off
            && self.evidence.lost == 0
            && self.world.gate == e.gate
            && self.world.map.gates[e.gate].z - self.world.z < 1.95
            && a.keys & JUMP != 0
            && !self.press
            && self.tick - self.last_jump >= 9
            && self.world.grounded();
        if drop {
            self.evidence.lost = self.tick;
            if e.loss == Loss::Before {
                a.keys &= !JUMP;
            }
        }
        let mut result = self.allowed(a);
        if drop && e.loss == Loss::After {
            result.keys &= !JUMP;
        }
        result
    }
    fn allowed(&mut self, mut a: Action) -> Action {
        let jump = a.keys & JUMP != 0;
        if jump && !self.press && self.tick - self.last_jump >= 9 && self.world.grounded() {
            self.press = true;
            self.last_jump = self.tick;
        }
        if !jump {
            self.press = false;
        }
        if !self.press {
            a.keys &= !JUMP;
        }
        let (old_pitch, old_yaw) = (self.pitch, self.yaw);
        self.pitch = (old_pitch + a.pitch.clamp(-9., 9.)).clamp(-90., 90.);
        self.yaw = old_yaw + a.yaw.clamp(-14., 14.);
        a.pitch = self.pitch - old_pitch;
        a.yaw = self.yaw - old_yaw;
        a
    }
    fn proposal(&mut self, same: bool) -> Option<Action> {
        if self.tick >= TICKS || !self.gate_open {
            return None;
        }
        if self.tick == EVENT
            && matches!(
                self.cfg.fault,
                Fault::Mouse | Fault::Focus | Fault::Clock | Fault::Blank
            )
        {
            return None;
        }
        if self.dropped {
            return Some(Action::default());
        }
        if self.cfg.mode == Driver::Periodic {
            if self.freeze {
                return None;
            }
            if same {
                return Some(Action::default());
            }
            self.scheduled_actions += 1;
            return Some(Action {
                keys: FWD
                    | RUN
                    | if self.scheduled_actions % 12 == 0 {
                        JUMP
                    } else {
                        0
                    },
                ..Action::default()
            });
        }
        self.brain.tick(&self.picture, self.tick, self.cfg.mode)
    }

    pub fn step(&mut self) {
        if self.status != Status::Running {
            return;
        }
        let start = Instant::now();
        self.tick += 1;
        let t = self.tick;
        let frozen =
            self.freeze || (self.cfg.fault == Fault::Frozen && (EVENT..EVENT + 10).contains(&t));
        let scheduled = self.next == t;
        if scheduled {
            self.next += match self.cfg.rate {
                Rate::Full => 1,
                Rate::Half => 2,
                Rate::Quarter => 4,
                Rate::Mixed | Rate::Drop => {
                    self.index += 1;
                    MIXED[(self.index - 1) % MIXED.len()]
                }
            };
        }
        self.dropped = self.cfg.rate == Rate::Drop && !scheduled;
        if self.dropped {
            self.dropped_count += 1;
        }
        if scheduled && !frozen {
            self.world
                .draw(&mut self.picture, WIDTH, HEIGHT, self.pitch, self.yaw);
            if t == EVENT && self.cfg.fault == Fault::Blank {
                self.picture.fill(0);
            }
        }
        let same = t > 1 && !self.dropped && self.picture == self.prior;
        self.changed = !self.dropped && !same;
        if !self.dropped {
            self.prior.copy_from_slice(&self.picture);
        }
        let active = self.gate_open;
        let before = Instant::now();
        let action = match self.proposal(same) {
            Some(decision) => self.execute(decision),
            None => {
                self.disable();
                Action::default()
            }
        };
        self.inference_ns = before.elapsed().as_nanos() as u64;
        self.action = action;
        let moved = action != Action::default();
        if moved {
            self.actions += 1;
            if self.brain.used_stride {
                self.refinements += 1;
            }
            if self.started == 0 {
                self.started = t;
            }
            if action.keys & FWD != 0 {
                self.forward += 1;
            }
            if action.keys & JUMP != 0 {
                self.jumps += 1;
            }
            if action.keys & (FWD | JUMP) == (FWD | JUMP) && action.yaw.abs() >= 0.75 {
                self.triples += 1;
            }
            if t < EVENT {
                self.before += 1;
            } else {
                self.after += 1;
            }
            if t >= EVENT + 3 {
                self.post += 1;
            }
        }
        if !self.gate_open {
            self.ticks_without_input += 1;
        }
        if same && active && t < TICKS {
            self.equal += 1;
            if moved {
                self.equal_actions += 1;
            }
        }
        let prior = self.world.leaps;
        self.world.step(action.keys, self.yaw, action.yaw);
        if self.evidence.lost > 0 && self.evidence.through == 0 {
            if self.evidence.airborne == 0 && self.world.leaps > prior {
                self.evidence.airborne = t;
            }
            if self.world.gate > self.exercise.gate {
                self.evidence.through = t;
            } else if self.world.contact {
                self.evidence.blocked += 1;
            }
        }
        if self.finish == 0 && self.world.finished() {
            self.finish = t;
        }
        if self.cfg.fault == Fault::None {
            if self.finish > 0 {
                self.status = Status::Finished;
            } else if t >= TICKS {
                self.status = Status::Timeout;
            } else if !self.gate_open {
                self.status = Status::Interrupted;
            }
        } else if t == EVENT + 19 {
            self.status = Status::Interrupted;
        }
        self.frame_ns = start.elapsed().as_nanos() as u64;
    }
}
