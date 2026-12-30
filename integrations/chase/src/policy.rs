//! Controller boundary. No World/Spot, collision, map, focus, object order, pose,
//! reward or target coordinates. Receives just RGB, command and image timestamp.
use crate::scene::{wrap, Action, BACK, FWD, H, JUMP, K, LEFT, N, RIGHT, RUN, TAG, W};
use crate::sight::{self, Box2, Eyes, Net, Sight};
pub const FEATURES: usize = 24;
pub const HIDDEN: usize = 36;
pub const MOTOR: usize = 9;
pub const LIMIT: f32 = 0.95;
pub const BITS: [u8; 7] = [FWD, BACK, LEFT, RIGHT, JUMP, RUN, TAG];
pub type Motor = Net<FEATURES, HIDDEN, MOTOR>;
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Drive {
    Colour,
    Reflex,
    Chase,
    Short,
}
#[derive(Debug, Clone, Copy, Default)]
pub struct Track {
    pub id: u8,
    pub confidence: f32,
    pub x: f32,
    pub y: f32,
    pub r: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub turn: f32,
    pub lift: f32,
    pub change: f32,
    pub coherent: u8,
}
impl Track {
    fn from(id: u8, confidence: f32, b: &Box2) -> Self {
        let x = b.x();
        let y = b.y();
        let yaw = ((x - W as f32 * 0.5) / 96.).atan().to_degrees();
        let pitch = ((H as f32 * 0.5 - y) / 96. * yaw.to_radians().cos())
            .atan()
            .to_degrees();
        let distance = 59.52 / b.radius() / yaw.to_radians().cos() / pitch.to_radians().cos();
        Self {
            id,
            confidence,
            x,
            y,
            r: b.radius(),
            yaw,
            pitch,
            distance,
            ..Self::default()
        }
    }
}
#[derive(Debug, Clone, Copy, Default)]
struct Memory {
    t: u32,
    yaw: f32,
    pitch: f32,
    distance: f32,
    turn: f32,
    consecutive: u8,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Read {
    pub track: Option<Track>,
    pub action: Action,
    pub known: u8,
    pub gap: u32,
    pub airborne: u32,
    pub x: [f32; FEATURES],
    pub used_memory: bool,
}
pub struct Pilot {
    eyes: Eyes,
    mem: [Option<Memory>; K],
    course: f32,
    tilt: f32,
    time: u32,
    jump: Option<u32>,
    command: u8,
    sign: f32,
    missing_since: u32,
    last_seen: Option<Track>,
    last_gap: u32,
    last_action: Action,
}
impl Pilot {
    pub fn new() -> Self {
        Self {
            eyes: Eyes::new(),
            mem: [None; K],
            course: 0.,
            tilt: 0.,
            time: 0,
            jump: None,
            command: u8::MAX,
            sign: 1.,
            missing_since: 0,
            last_seen: None,
            last_gap: 1,
            last_action: Action::default(),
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
        assert!(time > self.time && (command as usize) < K);
        let gap = if self.time > 0 { time - self.time } else { 1 };
        let airborne = self.jump.map_or(32, |j| (time - j).min(32));
        let mut out = Read {
            gap,
            airborne,
            ..Read::default()
        };
        let switched = command != self.command;
        if switched {
            self.missing_since = time;
            self.command = command;
            self.last_seen = None;
            self.sign = 1.;
        }
        let mut observed = [None; K];
        let mut repeats = 0u8;
        for bb in self.eyes.proposals(rgb) {
            let logits = sight.forward(&sight::patch(rgb, bb));
            let scores = sight::distribution(logits);
            for i in 0..K {
                if scores[i] < LIMIT {
                    continue;
                }
                if observed[i].is_some() {
                    repeats |= 1 << i;
                }
                observed[i] = Some(Track::from(i as u8, scores[i], bb));
            }
        }
        for (i, row) in observed.iter_mut().enumerate() {
            if repeats & (1 << i) != 0 {
                *row = None;
                continue;
            }
            let Some(v) = row else { continue };
            out.known |= 1 << i;
            let yaw = wrap(self.course + v.yaw);
            let pitch = self.tilt + v.pitch;
            if let Some(m) = self.mem[i].filter(|m| time - m.t <= 5) {
                let dt = (time - m.t) as f32;
                let turn = (wrap(yaw - m.yaw) / dt).clamp(-10., 10.);
                v.turn = if m.consecutive == 0 {
                    turn
                } else {
                    turn * 0.74 + m.turn * 0.26
                };
                v.lift = ((pitch - m.pitch) / dt).clamp(-10., 10.);
                v.change = ((v.distance - m.distance) / dt).clamp(-1., 1.);
                v.coherent = m.consecutive.saturating_add(1).min(10);
            }
            self.mem[i] = Some(Memory {
                t: time,
                yaw,
                pitch,
                distance: v.distance,
                turn: v.turn,
                consecutive: v.coherent,
            });
        }
        self.time = time;
        let id = command as usize;
        let track = if drive == Drive::Colour {
            observed
                .iter()
                .flatten()
                .filter(|v| v.id / 2 == command / 2)
                .max_by(|a, b| a.r.total_cmp(&b.r))
                .copied()
        } else {
            observed[id]
        };
        if let Some(v) = track {
            self.last_seen = Some(v);
            self.missing_since = time;
            self.sign = if v.yaw + v.turn * 3. < 0. { -1. } else { 1. };
            out.track = Some(v);
            out.x = features(v, gap, self.last_gap, airborne, self.last_action);
            out.action = if let Some(net) = motor.filter(|_| drive != Drive::Reflex) {
                intent(net.forward(&out.x), v, airborne)
            } else {
                reflex(v, gap, airborne)
            };
        } else {
            let missed = time - self.missing_since;
            let recent = self.mem[id].filter(|m| time - m.t <= 57);
            if switched && drive != Drive::Short {
                if let Some(m) = recent {
                    let delta = wrap(
                        m.yaw - self.course + m.turn.clamp(-3., 3.) * (time - m.t).min(9) as f32,
                    );
                    self.sign = if delta < 0. { -1. } else { 1. };
                    out.used_memory = true;
                }
            }
            let mut look = self.sign * 20.;
            let mut keys = 0;
            let mut vertical = (4. - self.tilt).clamp(-6., 6.);
            if let Some(last) = self.last_seen.filter(|_| missed <= 10) {
                if last.distance < 2.4 || last.pitch.abs() > 15. {
                    keys = BACK;
                    look = (last.turn * gap as f32).clamp(-6., 6.);
                    vertical = (last.pitch * 0.6).clamp(-6., 6.);
                } else if last.yaw.abs() < 20. && missed <= 5 {
                    look = (last.turn * gap as f32).clamp(-6., 6.);
                    keys = if last.turn > 0. { RIGHT } else { LEFT };
                }
            }
            // Never tag or commit a jump without a current match.
            out.action = Action {
                keys,
                yaw: look,
                pitch: vertical,
            };
        }
        self.last_gap = gap;
        out
    }
    pub fn apply(&mut self, a: Action) {
        assert!(a.bounded());
        self.course = wrap(self.course + a.yaw);
        self.tilt = (self.tilt + a.pitch).clamp(-37., 37.);
        if a.keys & JUMP != 0 {
            self.jump = Some(self.time);
        }
        self.last_action = a;
    }
}
fn features(v: Track, gap: u32, previous: u32, jump: u32, last: Action) -> [f32; FEATURES] {
    let flag = |bit: u8| u8::from(last.keys & bit != 0) as f32;
    [
        v.yaw,
        v.pitch,
        v.yaw.abs(),
        v.pitch.abs(),
        v.distance,
        v.r,
        v.turn,
        v.lift,
        v.change,
        v.turn.abs(),
        v.coherent.min(3) as f32,
        gap as f32,
        previous as f32,
        jump.min(12) as f32,
        f32::from(jump < 11),
        f32::from((2..=8).contains(&jump)),
        last.yaw,
        last.pitch,
        flag(FWD),
        flag(BACK),
        flag(RIGHT) - flag(LEFT),
        flag(RUN),
        v.turn * gap as f32,
        (v.distance + v.change * gap as f32).clamp(0., 12.),
    ]
}
fn reflex(v: Track, gap: u32, jump: u32) -> Action {
    let yaw = (v.yaw + v.turn * 0.55 * gap as f32).clamp(-21., 21.);
    let pitch = (v.pitch + v.lift * 0.52 * gap as f32).clamp(-9., 9.);
    let mut keys = if v.distance > 3.35 && v.yaw.abs() < 25. {
        FWD | RUN
    } else if v.distance > 2.55 {
        FWD
    } else if v.distance < 1.8 {
        BACK
    } else {
        0
    };
    if v.turn.abs() > 1.2 && v.distance < 3.75 {
        keys |= if v.turn > 0. { RIGHT } else { LEFT };
    }
    if jump >= 11 && v.distance < 3.55 && v.distance > 1.32 && v.yaw.abs() < 17. {
        keys |= JUMP;
    }
    if (2..=8).contains(&jump) && v.distance < 2.75 && v.yaw.abs() < 7. && v.pitch.abs() < 8. {
        keys |= TAG;
    }
    Action { keys, yaw, pitch }
}
fn intent(y: [f32; MOTOR], v: Track, jump: u32) -> Action {
    let mut keys = 0;
    if y[2] > 0. && y[2] >= y[3] {
        keys |= FWD;
        if y[7] > 0. {
            keys |= RUN;
        }
    } else if y[3] > 0. {
        keys |= BACK;
    }
    if y[4] > 0. && y[4] >= y[5] {
        keys |= LEFT;
    } else if y[5] > 0. {
        keys |= RIGHT;
    }
    if y[6] > 0. && jump >= 11 {
        keys |= JUMP;
    }
    if y[8] > 0. && (2..=8).contains(&jump) && v.coherent > 0 {
        keys |= TAG;
    }
    Action {
        keys,
        yaw: y[0].clamp(-1., 1.) * 21.,
        pitch: y[1].clamp(-1., 1.) * 9.,
    }
}
