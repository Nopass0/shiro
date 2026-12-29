//! Six pairs of luminous gates on a causeway. Physics advances at 20 Hz.
//! The track owns its state. The pilot only sees the rendered surface.
use super::super::{
    motion::Decision,
    render::{Frame, View},
    scene::{Brick, Camera, Rng, V},
};

pub const GATES: usize = 6;
pub const DT: f32 = 0.05;
pub const LIMIT: u32 = 460;
pub const DECK: f32 = 3.0;
pub const EYE: f32 = DECK + 1.46;
pub const RUN: f32 = 6.35;
pub const WALK: f32 = 4.25;
pub const MINT: [u8; 3] = [27, 248, 200];
pub const SUN: [u8; 3] = [255, 165, 23];
const HURDLE: [u8; 3] = [251, 51, 104];
const TRIM: [u8; 3] = [222, 230, 242];

#[derive(Debug, Clone, Copy)]
pub struct Gate {
    pub x: [f32; 2],
    pub z: f32,
    pub hurdle: [f32; 2],
    pub half: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum State {
    Running,
    Complete,
    WrongGate,
    Edge,
    Timeout,
}

#[derive(Clone)]
pub struct Track {
    pub seed: u32,
    pub route: Vec<Gate>,
    pub goal: usize,
    pub cam: Camera,
    pub done: usize,
    pub ticks: u32,
    pub state: State,
    pub speed: V,
    pub jumps: u32,
    pub faults: u32,
    pub bars: u32,
    pub extra: u32,
    pub impact: u32,
    pub knocks: u32,
    pub scale: f32,
    pub last_landing: u32,
    pub time_at_gate: [u32; GATES],
    scenery: Vec<Brick>,
    paint: [[u8; 3]; 2],
    pub(crate) next_bump: u32,
    pub late: bool,
    pub gusts: u32,
    last_gust: usize,
}

impl Track {
    /// Identical seeds always create identical pixels for either colour token.
    pub fn new(seed: u32, goal: usize, hard: bool) -> Self {
        let mut r = Rng(seed ^ 0x3ac0_7f19);
        let mut z = r.range(8.8, 10.6);
        let mut route = Vec::with_capacity(GATES);
        let mut bar_mask = [0u32; 2];
        for item in &mut bar_mask {
            while item.count_ones() != 3 {
                *item = r.pick(1 << GATES);
            }
        }
        for i in 0..GATES {
            let spread = if hard { 1.85 } else { 1.15 };
            let center = r.range(-spread, spread);
            let gap = r.range(1.67, 2.17);
            let mut x = [center - gap, center + gap];
            if r.pick(2) != 0 {
                x.swap(0, 1);
            }
            let mut hurdle = [0.; 2];
            for j in 0..2 {
                if (bar_mask[j] >> i) & 1 == 1 {
                    hurdle[j] = r.range(0.47, 0.68);
                }
            }
            let half = if hard {
                r.range(0.97, 1.2)
            } else {
                r.range(1.16, 1.37)
            };
            route.push(Gate { x, z, hurdle, half });
            z += if hard {
                r.range(8.25, 11.8)
            } else {
                r.range(9.8, 12.5)
            };
        }
        let turn = if hard { 0.38 } else { 0.24 };
        let cam = Camera {
            eye: V::new(r.range(-0.95, 0.95), EYE, 0.),
            yaw: r.range(-turn, turn),
            pitch: r.range(-0.22, 0.10),
        };
        let paint = [MINT, SUN]
            .map(|col| col.map(|v| (v as i16 + r.pick(23) as i16 - 11).clamp(0, 255) as u8));
        let scale = if hard {
            r.range(0.76, 1.23)
        } else {
            r.range(0.9, 1.1)
        };
        let next_bump = if hard { 55 + r.pick(31) } else { u32::MAX };
        let mut scenery = Vec::new();
        let mut add = |x, y, z, dx, dy, dz, color, lit| {
            scenery.push(Brick::new(
                V::new(x, DECK + y, z),
                V::new(dx, dy, dz),
                color,
                lit,
            ));
        };
        // Raised titanium causeway, inset direction marks and distant breakwaters.
        for i in -2..(z / 2.) as i32 + 4 {
            let center = 2. * i as f32;
            let k = r.pick(13) as u8;
            add(
                0.,
                -0.18,
                center,
                12.4,
                0.36,
                1.992,
                [53 + k, 69 + k, 99 + k],
                false,
            );
            add(0., -0.27, center, 12.44, 0.29, 2.02, [38, 48, 81], false);
            for dir in [-1., 1.] {
                add(
                    dir * 5.98,
                    0.018,
                    center,
                    0.09,
                    0.036,
                    1.96,
                    [147, 182, 218],
                    true,
                );
                add(
                    dir * 5.66,
                    0.019,
                    center,
                    0.028,
                    0.038,
                    1.97,
                    [115, 151, 185],
                    false,
                );
                add(
                    dir * 2.85,
                    0.01,
                    center,
                    0.025,
                    0.02,
                    1.97,
                    [85, 101, 130],
                    false,
                );
                if i % 2 == 0 {
                    add(
                        dir * 6.14,
                        0.21,
                        center,
                        0.17,
                        0.5,
                        0.31,
                        [77, 87, 128],
                        false,
                    );
                    add(
                        dir * 6.14,
                        0.51,
                        center,
                        0.15,
                        0.1,
                        0.24,
                        [177, 192, 255],
                        true,
                    );
                }
            }
            add(
                0.,
                0.014,
                center,
                0.055,
                0.028,
                0.48,
                [121, 157, 188],
                false,
            );
        }
        for _ in 0..154 {
            let zz = r.range(-10., z + 25.);
            let dir = if r.pick(2) == 0 { -1. } else { 1. };
            let x = dir * r.range(10., 39.);
            let h = r.range(1.45, 12.);
            let size = r.range(0.48, 2.55);
            let c = r.pick(30) as u8;
            add(
                x,
                -DECK + h * 0.5,
                zz,
                size,
                h,
                size,
                [68 + c, 83 + c, 128 + c],
                false,
            );
            add(
                x,
                h - DECK + 0.06,
                zz,
                size + 0.15,
                0.12,
                size + 0.15,
                [143 + c, 136 + c, 194 + c],
                false,
            );
            if r.pick(3) == 0 {
                add(
                    x,
                    h - DECK + 0.47,
                    zz,
                    0.09,
                    0.88,
                    0.09,
                    [149, 142, 191],
                    false,
                );
                add(
                    x,
                    h - DECK + 0.95,
                    zz,
                    0.16,
                    0.16,
                    0.16,
                    [243, 215, 255],
                    true,
                );
            }
        }
        Self {
            seed,
            route,
            goal: goal.min(1),
            cam,
            done: 0,
            ticks: 0,
            state: State::Running,
            speed: V::default(),
            jumps: 0,
            faults: 0,
            bars: 0,
            extra: 0,
            impact: 0,
            knocks: 0,
            scale,
            last_landing: 0,
            time_at_gate: [0; GATES],
            scenery,
            paint,
            next_bump,
            late: false,
            gusts: 0,
            last_gust: GATES,
        }
    }

    pub fn grounded(&self) -> bool {
        self.cam.eye.y <= EYE + 1e-4
    }

    pub fn step(&mut self, a: Decision) {
        if self.state != State::Running {
            return;
        }
        self.ticks += 1;
        let gate = self.route[self.done];
        if self.ticks >= self.next_bump && gate.z - self.cam.eye.z > 4.3 {
            self.knocks += 1;
            let sign = if (self.seed ^ self.knocks) & 1 == 0 {
                1.
            } else {
                -1.
            };
            self.cam.yaw += sign * 0.24;
            self.speed.x -= sign * 2.5;
            self.next_bump += 79;
        }
        // A sudden gust moves the camera immediately before take-off.
        // A compliant pilot can first observe the change in the next frame.
        let distance = gate.z - self.cam.eye.z;
        if self.late && self.last_gust != self.done && distance > 0. && distance < 2.70 {
            self.last_gust = self.done;
            self.gusts += 1;
            let mut r = Rng(self.seed.wrapping_mul(77).wrapping_add(self.done as u32));
            let sign = if r.pick(2) == 0 { 1. } else { -1. };
            self.cam.yaw += sign * r.range(0.15, 0.38);
            self.speed.x += sign * r.range(0.2, 1.15);
        }
        let bit = |n: u8| if a.mask & (1 << n) != 0 { 1.0f32 } else { 0.0 };
        let grounded = self.grounded();
        self.cam.yaw += a.yaw.clamp(-14., 14.).to_radians() * self.scale;
        self.cam.pitch =
            (self.cam.pitch - a.pitch.clamp(-9., 9.).to_radians() * self.scale).clamp(-1.25, 1.25);
        let (sy, cy) = self.cam.yaw.sin_cos();
        let (f, s) = (bit(0) - bit(1), bit(3) - bit(2));
        let speed = if bit(6) > 0. {
            1.8
        } else if bit(5) > 0. && f > 0. {
            RUN
        } else {
            WALK
        };
        let coeff = speed / f.hypot(s).max(1.);
        let accel = if grounded { 0.44 } else { 0.16 };
        self.speed.x += ((f * sy + s * cy) * coeff - self.speed.x) * accel;
        self.speed.z += ((f * cy - s * sy) * coeff - self.speed.z) * accel;
        if grounded
            && bit(4) > 0.
            && (self.last_landing == 0 || self.ticks >= self.last_landing + 2)
        {
            self.jumps += 1;
            if gate.hurdle[self.goal] == 0. {
                self.extra += 1;
            }
            self.speed.y = 6.6;
        }
        // Continuous ballistic clearance at the plane, not just at the tick end.
        let old = self.cam.eye;
        let gravity = 23.;
        let trajectory = |t: f32| old.y - EYE + self.speed.y * t - 0.5 * gravity * t * t;
        let mut pos = old + self.speed * DT;
        pos.y = EYE + trajectory(DT).max(0.);
        if old.z < gate.z && pos.z >= gate.z {
            let dt = (gate.z - old.z) / self.speed.z;
            let x = old.x + self.speed.x * dt;
            let height = trajectory(dt).max(0.);
            if (x - gate.x[self.goal]).abs() > gate.half - 0.16 {
                self.state = State::WrongGate;
            } else if height + 1e-4 < gate.hurdle[self.goal] {
                self.faults += 1;
                self.impact = self.ticks;
                pos.z = gate.z - 0.27;
                self.speed.z = -1.2;
            } else {
                if gate.hurdle[self.goal] > 0. {
                    self.bars += 1;
                }
                self.time_at_gate[self.done] = self.ticks;
                self.done += 1;
                if self.done == GATES {
                    self.state = State::Complete;
                }
            }
        }
        self.cam.eye = pos;
        if pos.y <= EYE + 1e-4 && !grounded {
            self.last_landing = self.ticks;
        }
        self.speed.y = if self.grounded() {
            0.
        } else {
            self.speed.y - gravity * DT
        };
        if self.state == State::Running {
            if pos.x.abs() > 6.1 || pos.z < -2.5 {
                self.state = State::Edge;
            } else if self.ticks >= LIMIT {
                self.state = State::Timeout;
            }
        }
    }

    pub fn paint(&self, frame: &mut Frame) {
        let time = self.ticks as f32 * DT;
        let view = View::new(self.cam);
        frame.background(self.cam, time, self.seed);
        for &b in &self.scenery {
            if b.center.z >= self.cam.eye.z - 8. && b.center.z < self.cam.eye.z + 54. {
                frame.brick(view, b);
            }
        }
        for (idx, g) in self.route.iter().enumerate().skip(self.done).take(4) {
            let active = idx == self.done;
            for (j, x) in g.x.into_iter().enumerate() {
                let c = if active {
                    self.paint[j]
                } else {
                    [134, 151, 187]
                };
                let mut part = |u, v, w, dx, dy, dz, color, lit| {
                    frame.brick(
                        view,
                        Brick::new(
                            V::new(x + u, DECK + v, g.z + w),
                            V::new(dx, dy, dz),
                            color,
                            lit,
                        ),
                    );
                };
                for sign in [-1., 1.] {
                    let offset = sign * g.half;
                    part(offset, 1.72, 0., 0.16, 3.44, 0.29, [38, 43, 70], false);
                    part(offset, 1.66, -0.159, 0.127, 3.18, 0.047, c, true);
                    part(offset, 0.13, 0., 0.32, 0.26, 0.37, [64, 89, 119], false);
                    part(offset, 3.5, 0., 0.25, 0.22, 0.36, c, true);
                    part(offset, 2.52, -0.187, 0.127, 0.05, 0.015, TRIM, true);
                    part(offset, 2.68, -0.187, 0.127, 0.05, 0.015, TRIM, true);
                    part(0.78 * offset, 0.013, -0.48, 0.044, 0.026, 0.7, c, true);
                }
                part(0., 3.36, 0., g.half * 2., 0.14, 0.28, [68, 78, 113], false);
                part(0., 3.36, -0.16, g.half * 2., 0.072, 0.05, c, true);
                part(0., 3.6, 0., 0.76, 0.32, 0.25, c, true);
                // A pair of chevrons distinguishes the two lanes without text.
                for k in 0..=j {
                    part(
                        0.16 * (k as f32 * 2. - j as f32),
                        3.6,
                        -0.14,
                        0.074,
                        0.18,
                        0.032,
                        [45, 53, 89],
                        false,
                    );
                }
                part(0., 0.009, 0., g.half * 2., 0.018, 0.1, c, true);
                let h = g.hurdle[j];
                if h > 0. {
                    let red = if active { HURDLE } else { [149, 130, 155] };
                    part(0., h - 0.11, 0., g.half * 2., 0.22, 0.14, red, true);
                    part(
                        0.,
                        h - 0.31,
                        0.,
                        g.half * 2.,
                        0.18,
                        0.08,
                        [58, 56, 89],
                        false,
                    );
                    for i in -2..=2 {
                        part(
                            i as f32 * 0.34,
                            h - 0.11,
                            -0.081,
                            0.064,
                            0.15,
                            0.024,
                            [255, 223, 211],
                            true,
                        );
                    }
                }
            }
        }
        for (&x, c) in self.route[self.done.min(GATES - 1)]
            .x
            .iter()
            .zip(self.paint)
        {
            if let Some(p) = view.project(V::new(
                x,
                DECK + 3.6,
                self.route[self.done.min(GATES - 1)].z - 0.16,
            )) {
                frame.glow(p, (33. * p.z).clamp(3., 22.), c.map(|v| v / 5));
            }
        }
    }
}
