//! Narrow solid-body movement model, calibrated against prismarine-physics
//! 1.11.1. MIT, Copyright (c) 2020 PrismarineJS, see ../Prismarine-Physics-MIT.txt.
//! Only our dry corridor, whole-height blocks and the two learned motor policies.
use crate::world::{World, FWD, JUMP, LEFT, RIGHT, RUN};
const FLOOR: f64 = 64.;
const BREADTH: f64 = 0.3;
const HEIGHT: f64 = 1.8;

#[derive(Clone, Copy, Debug)]
struct Hull {
    lo: [f64; 3],
    hi: [f64; 3],
}
impl Hull {
    fn sweep(&mut self, axis: usize, step: f64, barriers: &[Hull]) -> f64 {
        let mut permitted = step;
        for other in barriers {
            let spans = |k: usize| self.hi[k] > other.lo[k] && self.lo[k] < other.hi[k];
            if !spans((axis + 1) % 3) || !spans((axis + 2) % 3) {
                continue;
            }
            let ahead = other.lo[axis] - self.hi[axis];
            let behind = other.hi[axis] - self.lo[axis];
            if step > 0. && ahead >= 0. {
                permitted = permitted.min(ahead);
            }
            if step < 0. && behind <= 0. {
                permitted = permitted.max(behind);
            }
        }
        self.lo[axis] += permitted;
        self.hi[axis] += permitted;
        permitted
    }
}

pub struct Body {
    pos: [f64; 3],
    speed: [f64; 3],
    solid: Vec<Hull>,
    pub support: bool,
    jump_wait: u8,
}
impl Body {
    pub fn new(w: &World, rolling: bool) -> Self {
        let mut solid = Vec::with_capacity(15);
        // A continuous floor, wall strips and four boxes for each doorway.
        solid.push(Hull {
            lo: [-10., 61., -100.],
            hi: [10., 64., 100.],
        });
        for (left, right) in [(-7., -4.), (5., 8.)] {
            solid.push(Hull {
                lo: [left, 64., -100.],
                hi: [right, 69., 100.],
            });
        }
        for g in w.map.gates {
            let (low, high) = (g.x - 1., g.x + 2.);
            for (a, b, y, h) in [
                (-4., 5., 64., 65.),
                (-4., 5., 68., 69.),
                (-4., low, 65., 68.),
                (high, 5., 65., 68.),
            ] {
                solid.push(Hull {
                    lo: [a, y, -g.z - 1.],
                    hi: [b, h, -g.z],
                });
            }
        }
        Self {
            pos: [w.x + 0.5, FLOOR, 0.],
            speed: [0., -0.0784, if rolling { -0.18 } else { 0. }],
            support: true,
            jump_wait: 0,
            solid,
        }
    }
    pub fn step(&mut self, w: &mut World, keys: u8, yaw: f32, turn: f32) {
        for v in &mut self.speed {
            if v.abs() < 0.003 {
                *v = 0.;
            }
        }
        let theta = std::f64::consts::PI + f64::from(yaw) * (std::f64::consts::PI / 180.);
        let (s, c) = theta.sin_cos();
        let running = keys & RUN != 0;
        let [mut vx, mut vy, mut vz] = self.speed;
        if keys & JUMP == 0 {
            self.jump_wait = 0;
        } else {
            self.jump_wait = self.jump_wait.saturating_sub(1);
            if self.support && self.jump_wait == 0 {
                vy = f64::from(0.42_f32);
                if running {
                    vx -= 0.20 * s;
                    vz += 0.20 * c;
                }
                self.jump_wait = 10;
            }
        }
        // Contact under one corner still permits jumping, but the reference
        // accelerates like a grounded body only above a solid centre column.
        let traction =
            self.support && (w.y < 1. || w.map.gates.iter().any(|g| w.z > g.z && w.z <= g.z + 1.));
        let inertia: f64 = if traction { 0.6 * 0.91 } else { 0.91 };
        let power = if traction {
            let speed = if running { 0.13 } else { 0.1 };
            speed * (0.1627714 / (inertia * inertia * inertia))
        } else if running {
            0.026
        } else {
            0.020
        };
        let strafe: f64 = if keys & RIGHT != 0 {
            0.98
        } else if keys & LEFT != 0 {
            -0.98
        } else {
            0.
        };
        let forward: f64 = if keys & FWD != 0 { 0.98 } else { 0. };
        let step = power / (strafe * strafe + forward * forward).sqrt().max(1.);
        let (sx, sz) = (strafe * step, forward * step);
        vx -= sx * c + sz * s;
        vz += sz * c - sx * s;

        let [x, y, z] = self.pos;
        let mut q = Hull {
            lo: [x - BREADTH, y, z - BREADTH],
            hi: [x + BREADTH, y + HEIGHT, z + BREADTH],
        };
        let dy = q.sweep(1, vy, &self.solid);
        let dx = q.sweep(0, vx, &self.solid);
        let dz = q.sweep(2, vz, &self.solid);
        // A 0.6-block auto-step cannot climb a whole block from the floor.
        self.pos = [q.lo[0] + BREADTH, q.lo[1], q.lo[2] + BREADTH];
        w.x = self.pos[0] - 0.5;
        w.y = self.pos[1] - FLOOR;
        w.z = -self.pos[2];
        let grounded = dy != vy && vy < 0.;
        let collision = dx != vx || dz != vz;
        if self.support && !grounded && keys & JUMP != 0 && vy > 0. {
            w.leaps += 1;
            if keys & FWD != 0 && turn.abs() >= 0.75 {
                w.joint += 1;
            }
        }
        if collision {
            w.blocked += 1;
            w.hits += u16::from(!w.contact);
        }
        w.contact = collision;
        self.support = grounded;
        self.speed = [
            if dx == vx { vx * inertia } else { 0. },
            ((if dy == vy { vy } else { 0. }) - 0.08) * f64::from(0.98_f32),
            if dz == vz { vz * inertia } else { 0. },
        ];
        debug_assert!(w.x.abs() <= 4.201 && w.y >= -1e-7 && w.y <= 2.30);
    }
}
