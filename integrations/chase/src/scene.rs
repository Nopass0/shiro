//! Local, first-person simulator. Only the supervisor and the renderer know
//! positions. Camera commands and virtual keys never leave the exercise.
pub const W: usize = 192;
pub const H: usize = 108;
pub const N: usize = W * H * 3;
pub const K: usize = 6;
pub const R: f32 = 0.62;
pub const EYE: f32 = 1.56;
pub const PALETTE: [u32; 3] = [0x19edd9, 0xffb51c, 0xfc556c];
pub const FWD: u8 = 1;
pub const BACK: u8 = 2;
pub const LEFT: u8 = 4;
pub const RIGHT: u8 = 8;
pub const JUMP: u8 = 16;
pub const RUN: u8 = 32;
pub const TAG: u8 = 64;

#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub struct Action {
    pub keys: u8,
    pub yaw: f32,
    pub pitch: f32,
}
impl Action {
    pub fn mixed(self) -> bool {
        self.keys & (FWD | JUMP) == (FWD | JUMP) && self.yaw.abs() >= 0.6
    }
    pub fn bounded(self) -> bool {
        self.yaw.is_finite()
            && self.yaw.abs() <= 21.
            && self.pitch.is_finite()
            && self.pitch.abs() <= 9.
            && self.keys & (LEFT | RIGHT) != (LEFT | RIGHT)
            && self.keys & (FWD | BACK) != (FWD | BACK)
            && (self.keys & RUN == 0 || self.keys & FWD != 0)
            && self.keys & 128 == 0
    }
}
pub fn wrap(degrees: f32) -> f32 {
    (degrees + 180.).rem_euclid(360.) - 180.
}

pub struct Random(pub u64);
impl Random {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (x ^ (x >> 31)) as u32
    }
    pub fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * (self.next() >> 8) as f32 / 16_777_216.
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Orb {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub id: u8,
    pub paint: u32,
}
#[derive(Debug, Clone, Copy, Default)]
pub struct Spot {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub depth: f32,
    pub id: u8,
    pub paint: u32,
}
#[derive(Default, Debug, Clone, Copy)]
pub struct Relative {
    pub yaw: f32,
    pub pitch: f32,
    pub metres: f32,
}
impl Relative {
    pub fn inside(self) -> bool {
        self.metres <= 3. && self.metres >= 1. && self.yaw.abs() <= 10. && self.pitch.abs() <= 10.
    }
}

#[derive(Clone)]
pub struct World {
    pub seed: u32,
    pub hard: bool,
    pub step: u32,
    pub x: f32,
    pub z: f32,
    pub up: f32,
    pub yaw: f32,
    pub pitch: f32,
    vx: f32,
    vz: f32,
    vy: f32,
    start: [f32; K],
    scale: [f32; K],
    phase: [f32; K],
    colours: [u32; K],
    omega: f32,
    traction: f32,
    pub focus: f32,
    pub style: usize,
    pub gain: f32,
    pub ramp: bool,
}
impl World {
    pub fn new(seed: u32, hard: bool) -> Self {
        let mut r = Random(seed as u64);
        let mut lanes: [usize; K] = std::array::from_fn(|i| i);
        for i in (1..K).rev() {
            lanes.swap(i, r.next() as usize % (i + 1));
        }
        let offset = r.between(-180., 180.);
        let sign = if r.next() & 1 == 0 { 1. } else { -1. };
        let omega = sign * r.between(0.49, 0.90) * if hard { 1.44 } else { 1. };
        let focus = if hard {
            if r.next() & 1 == 0 {
                r.between(72., 80.)
            } else {
                r.between(116., 125.)
            }
        } else {
            r.between(83., 112.)
        };
        let mut colours = [0; K];
        for (id, c) in colours.iter_mut().enumerate() {
            let base = PALETTE[id / 2];
            let jitter = if hard { 35. } else { 14. };
            let light = if hard {
                r.between(0.76, 1.)
            } else {
                r.between(0.9, 1.05)
            };
            for bit in [16, 8, 0] {
                let n = (((base >> bit) & 255) as f32 * light + r.between(-jitter, jitter))
                    .clamp(0., 255.) as u32;
                *c |= n << bit;
            }
        }
        Self {
            seed,
            hard,
            step: 0,
            x: r.between(-1.4, 1.4),
            z: r.between(-1.4, 1.4),
            up: 0.,
            yaw: r.between(-180., 180.),
            pitch: r.between(-6., 16.),
            vx: 0.,
            vz: 0.,
            vy: 0.,
            start: std::array::from_fn(|i| offset + lanes[i] as f32 * 60. + r.between(-10., 10.)),
            scale: std::array::from_fn(|_| r.between(3.9, 5.75)),
            phase: std::array::from_fn(|_| r.between(0., 6.28)),
            colours,
            omega,
            traction: r.between(0.88, 1.1),
            focus,
            style: r.next() as usize % 3,
            gain: 1.,
            ramp: false,
        }
    }
    /// Optical pose and control gain are hidden from the policy.
    pub fn vary(&mut self, shift: bool, gain: f32, ramp: bool) {
        self.gain = gain;
        self.ramp = ramp;
        if shift {
            let mut rng = Random(self.seed as u64 ^ 0x19b70ac1);
            self.pitch = if rng.next() & 1 == 0 {
                rng.between(-19., -11.)
            } else {
                rng.between(19., 28.)
            };
            self.x = rng.between(-5.5, 5.5);
            self.z = rng.between(-5.5, 5.5);
            self.yaw = wrap(self.yaw + 127.);
        }
    }
    pub fn orb(&self, id: u8, future: f32) -> Orb {
        let k = id as usize;
        let t = self.step as f32 + future;
        let v = self.phase[k] + t * 0.039;
        let (s, c) = (self.start[k] + t * self.omega + 9. * v.sin())
            .to_radians()
            .sin_cos();
        let radius = self.scale[k] + (v * 0.81).cos() * if self.hard { 1.11 } else { 0.88 };
        Orb {
            x: s * radius,
            z: c * radius,
            y: 2.31 + (v * 1.46).sin() * 0.23,
            id,
            paint: self.colours[k],
        }
    }
    pub fn objects(&self) -> [Orb; K] {
        std::array::from_fn(|i| self.orb(i as u8, 0.))
    }
    pub fn relative(&self, orb: Orb) -> Relative {
        let dx = orb.x - self.x;
        let dz = orb.z - self.z;
        let metres = (dx * dx + dz * dz).sqrt();
        Relative {
            yaw: wrap(dx.atan2(dz).to_degrees() - self.yaw),
            pitch: (orb.y - EYE - self.up).atan2(metres).to_degrees() - self.pitch,
            metres,
        }
    }
    pub fn advance(&mut self, a: Action) {
        debug_assert!(a.bounded());
        self.yaw = wrap(self.yaw + a.yaw * self.gain);
        self.pitch = (self.pitch + a.pitch * self.gain).clamp(-19., 29.);
        let active = |bit: u8| u8::from(a.keys & bit != 0) as f32;
        let forward = active(FWD) - active(BACK);
        let side = active(RIGHT) - active(LEFT);
        let pace = if active(RUN) > 0. { 0.34 } else { 0.21 };
        let pace = pace * self.traction / (forward * forward + side * side).max(1.).sqrt();
        let (s, c) = self.yaw.to_radians().sin_cos();
        let accel = if self.up <= 0. { 0.48 } else { 0.37 };
        self.vx += accel * (pace * (forward * s + side * c) - self.vx);
        self.vz += accel * (pace * (forward * c - side * s) - self.vz);
        if self.up <= 0. && active(JUMP) > 0. {
            self.vy = 0.305;
        }
        self.up = (self.up + self.vy).max(0.);
        self.vy = if self.up == 0. { 0. } else { self.vy - 0.063 };
        self.x = (self.x + self.vx).clamp(-8.45, 8.45);
        self.z = (self.z + self.vz).clamp(-8.45, 8.45);
        self.step += 1;
        if self.ramp && self.step % 42 == 0 {
            self.gain = 2. - self.gain;
        }
    }
}
