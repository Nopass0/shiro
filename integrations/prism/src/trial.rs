//! Keep the shutter, model, input permit and local dynamics separate.
use crate::{
    body::Body,
    brain::Action,
    control::Eye,
    render::{corridor, draw},
    world::{World, FRAME, JUMP},
};
#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub enum Driver {
    Pace,
    Stride,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Pace,
    Press,
    Learn,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rate {
    Full,
    Half,
    Quarter,
    Mixed,
    Fault,
}
pub const TICKS: u16 = 160;
const RHYTHM: [u16; 15] = [1, 2, 1, 4, 1, 3, 1, 1, 2, 2, 3, 1, 2, 1, 4];

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub seed: u32,
    pub rolling: bool,
    pub rate: Rate,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 1536962,
            rolling: true,
            rate: Rate::Quarter,
        }
    }
}

impl Config {
    pub fn example(stage: usize) -> Self {
        match stage {
            1 => Self {
                seed: 1_536_941,
                ..Self::default()
            },
            2 => Self {
                rate: Rate::Fault,
                rolling: false,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

pub struct Trial {
    pub cfg: Config,
    pub mode: Mode,
    pub world: World,
    pub tick: u16,
    pub stop: u16,
    pub finish: u16,
    pub gates: usize,
    pub camera: Vec<u8>,
    pub submitted: bool,
    pub changed: bool,
    pub action: Action,
    pub pitch: f32,
    pub yaw: f32,
    pub body: Body,
    pub walking: bool,
    pub controller: Eye,
    last_jump: u16,
    pressed: bool,
    next: u16,
    index: usize,
    previous: Vec<u8>,
    pub stopped: bool,
}
impl Trial {
    pub fn new(cfg: Config, mode: Mode) -> Self {
        let world = corridor(cfg.seed, cfg.rolling);
        let body = Body::new(&world, cfg.rolling);
        let mut camera = vec![0; FRAME];
        let (pitch, yaw) = (world.map.pitch, world.map.yaw);
        draw(&world, &mut camera, pitch, yaw);
        Self {
            cfg,
            mode,
            world,
            body,
            camera,
            previous: vec![0; FRAME],
            tick: 0,
            finish: 0,
            stop: 0,
            gates: 0,
            pitch,
            yaw,
            submitted: false,
            changed: false,
            action: Action::default(),
            walking: true,
            controller: Eye::new(),
            last_jump: 0,
            pressed: false,
            next: 1,
            index: cfg.seed as usize,
            stopped: false,
        }
    }
    pub fn cancel(&mut self) {
        self.action = Action::default();
        self.walking = false;
        self.pressed = false;
        self.stopped = true;
        if self.stop == 0 {
            self.stop = self.tick;
        }
    }
    pub fn step(&mut self, freeze: bool) {
        if self.stopped {
            return;
        }
        self.tick += 1;
        let t = self.tick;
        self.submitted = false;
        if t == self.next {
            self.next += match self.cfg.rate {
                Rate::Full | Rate::Fault => 1,
                Rate::Half => 2,
                Rate::Quarter => 4,
                Rate::Mixed => {
                    let d = RHYTHM[self.index % RHYTHM.len()];
                    self.index += 1;
                    d
                }
            };
            if !freeze && !(self.cfg.rate == Rate::Fault && (57..67).contains(&t)) {
                draw(&self.world, &mut self.camera, self.pitch, self.yaw);
                self.submitted = true;
            }
        }
        self.changed = self.camera != self.previous;
        self.previous.copy_from_slice(&self.camera);
        let result = if self.walking && t < TICKS {
            self.controller.see(&self.camera, t, self.mode)
        } else {
            None
        };
        let mut action = if let Some(a) = result {
            a
        } else {
            if self.walking {
                self.stop = t;
                self.walking = false;
            }
            Action::default()
        };
        if action.keys & JUMP == 0 {
            self.pressed = false;
        } else if !self.pressed && self.body.support && t - self.last_jump >= 9 {
            self.pressed = true;
            self.last_jump = t;
        }
        if !self.pressed {
            action.keys &= !JUMP;
        }
        let (old_yaw, old_pitch) = (self.yaw, self.pitch);
        self.yaw += action.yaw.clamp(-14., 14.);
        self.pitch = (self.pitch + action.pitch.clamp(-9., 9.)).clamp(-90., 90.);
        action.yaw = self.yaw - old_yaw;
        action.pitch = self.pitch - old_pitch;
        assert!(self.changed && self.walking || action == Action::default());
        self.action = action;
        self.body
            .step(&mut self.world, action.keys, self.yaw, action.yaw);
        if self.gates < 3 && self.world.z >= self.world.map.gates[self.gates].z + 1.30 {
            self.gates += 1;
        }
        if self.gates == 3 && self.world.z >= self.world.map.finish && self.finish == 0 {
            self.finish = t;
        }
        self.stopped = if self.cfg.rate == Rate::Fault {
            t == 76
        } else {
            self.finish != 0 || !self.walking
        };
    }
}
