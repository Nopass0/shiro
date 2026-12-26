//! Local flight dynamics and original procedurally built lantern islands.
//! Coordinates are in metres, angles in radians. Y is up, Z is forward.

use std::f32::consts::TAU;

pub(super) const LAMPS: usize = 7;
pub(super) const ALT: f32 = 5.2;
pub(super) const START: u32 = 57_815;
pub(super) const DT: f32 = 1. / 30.;
pub(super) const SELECT_DISTANCE: f32 = 4.6;
pub(super) const AIM: f32 = 0.093;
pub(super) type Rgb = [u8; 3];

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(super) struct V {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}
impl V {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }
    pub fn xz(self) -> f32 {
        (self.x * self.x + self.z * self.z).sqrt()
    }
    pub fn distance(self) -> f32 {
        self.dot(self).sqrt()
    }
}
impl std::ops::Add for V {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self::new(self.x + b.x, self.y + b.y, self.z + b.z)
    }
}
impl std::ops::Sub for V {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self::new(self.x - b.x, self.y - b.y, self.z - b.z)
    }
}
impl std::ops::Mul<f32> for V {
    type Output = Self;
    fn mul(self, v: f32) -> Self {
        Self::new(self.x * v, self.y * v, self.z * v)
    }
}

pub(super) struct Rng(pub u32);
impl Rng {
    pub fn bits(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        let mut v = self.0;
        v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
        v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
        v ^ (v >> 16)
    }
    pub fn pick(&mut self, n: u32) -> u32 {
        self.bits() % n
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.bits() >> 8) as f32 / 16777216.)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Camera {
    pub eye: V,
    pub yaw: f32,
    pub pitch: f32,
}
impl Camera {
    pub fn axes(self) -> [V; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [
            V::new(cy, 0., -sy),
            V::new(-sy * sp, cp, -cy * sp),
            V::new(sy * cp, sp, cy * cp),
        ]
    }
    #[cfg(test)]
    pub fn face(self, point: V) -> (f32, f32) {
        let v = point - self.eye;
        (
            wrap(v.x.atan2(v.z) - self.yaw),
            v.y.atan2(v.xz()) - self.pitch,
        )
    }
}

pub(super) fn wrap(a: f32) -> f32 {
    (a + TAU * 0.5).rem_euclid(TAU) - TAU * 0.5
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Input {
    pub turn: f32,
    pub tilt: f32,
    pub ahead: f32,
    pub slide: f32,
    pub select: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    None,
    Success,
    Finished,
    Miss,
    Stuck,
}

#[derive(Clone, Copy)]
pub(super) struct Brick {
    pub center: V,
    pub half: V,
    pub tone: Rgb,
    pub lit: bool,
}
impl Brick {
    pub fn new(center: V, size: V, tone: Rgb, lit: bool) -> Self {
        Self {
            center,
            half: size * 0.5,
            tone,
            lit,
        }
    }
}

pub(super) struct Island {
    pub center: V,
    pub radius: f32,
    pub blocks: Vec<Brick>,
}

fn tone(rgb: Rgb, delta: i16) -> Rgb {
    rgb.map(|x| (x as i16 + delta).clamp(0, 255) as u8)
}

const SHALE: Rgb = [70, 77, 113];
const PILLAR: Rgb = [73, 103, 124];
const STONE: Rgb = [169, 161, 160];
const MOSS: Rgb = [98, 183, 155];
const BRASS: Rgb = [163, 101, 62];
const HOT: Rgb = [255, 168, 46];

impl Island {
    pub(super) fn new(center: V, radius: f32) -> Self {
        Self {
            center,
            radius,
            blocks: Vec::with_capacity(140),
        }
    }
    fn add(&mut self, at: V, size: V, rgb: Rgb, lit: bool) {
        self.blocks
            .push(Brick::new(self.center + at, size, rgb, lit));
    }
    fn slab(&mut self, at: V, size: V, rgb: Rgb) {
        self.add(at, size, rgb, false)
    }
    fn lantern(center: V, height: f32, rng: &mut Rng) -> Self {
        let mut island = Self::new(center, 8.5);
        let grass = if rng.pick(2) == 0 {
            MOSS
        } else {
            [117, 171, 158]
        };
        for x in -4i32..=4 {
            for z in -4i32..=4 {
                let d = x * x + z * z;
                if d > 14 + rng.pick(5) as i32 {
                    continue;
                }
                let xx = x as f32;
                let zz = z as f32;
                let y = if d < 5 {
                    1.68
                } else if d <= 10 {
                    1.24
                } else {
                    0.62 + 0.18 * rng.pick(3) as f32
                };
                island.slab(
                    V::new(xx, y * 0.5 - 0.06, zz),
                    V::new(1., y + 0.12, 1.),
                    tone(SHALE, rng.pick(24) as i16 - 9),
                );
                let top = if d < 5 {
                    tone(STONE, rng.pick(13) as i16)
                } else {
                    tone(grass, rng.pick(28) as i16 - 12)
                };
                island.slab(V::new(xx, y + 0.07, zz), V::new(1., 0.16, 1.), top);
                if d >= 9 {
                    match rng.pick(12) {
                        0 | 1 => {
                            let y0 = y + 0.15;
                            for j in 0..3 {
                                let h = rng.range(0.18, 0.67);
                                let offset = V::new(
                                    xx - 0.25 + 0.23 * j as f32,
                                    y0 + h * 0.5,
                                    zz + rng.range(-0.24, 0.24),
                                );
                                island.slab(offset, V::new(0.12, h, 0.12), [88, 148, 114]);
                                if j % 2 == 0 {
                                    island.add(
                                        offset + V::new(0., h * 0.5, 0.),
                                        V::new(0.19, 0.15, 0.19),
                                        [245, 176, 126],
                                        true,
                                    );
                                }
                            }
                        }
                        2 => island.slab(
                            V::new(xx, y + 0.32, zz),
                            V::new(0.83, 0.42, 0.72),
                            [113, 135, 157],
                        ),
                        3 => island.slab(
                            V::new(xx, y + 0.24, zz),
                            V::new(0.81, 0.32, 0.61),
                            [117, 187, 104],
                        ),
                        _ => {}
                    }
                }
            }
        }
        for k in 0..3 {
            let w = 2.68 - 0.51 * k as f32;
            island.slab(
                V::new(0., 1.95 + 0.26 * k as f32, 0.),
                V::new(w, 0.27, w),
                if k == 1 { PILLAR } else { STONE },
            );
        }
        let top = height - 1.04;
        island.slab(
            V::new(0., (top + 2.6) * 0.5, 0.),
            V::new(0.91, (top - 2.59).max(0.1), 0.91),
            PILLAR,
        );
        island.slab(V::new(0., top, 0.), V::new(1.46, 0.22, 1.46), [38, 57, 91]);
        island.slab(V::new(0., top + 0.12, 0.), V::new(1.21, 0.08, 1.21), BRASS);
        for side in [-1., 1.] {
            for dir in [-1., 1.] {
                island.slab(
                    V::new(side * 1.09, 2.18, dir * 1.09),
                    V::new(0.28, 0.95, 0.28),
                    PILLAR,
                );
                island.add(
                    V::new(side * 1.09, 2.68, dir * 1.09),
                    V::new(0.29, 0.14, 0.29),
                    [119, 235, 220],
                    true,
                );
            }
        }
        let sign = if rng.pick(2) == 0 { -1. } else { 1. };
        island.tree(V::new(2.5 * sign, 1.1, 1.71), 0.82, rng);
        island.tree(V::new(2.82 * sign, 1., 0.31), 0.51, rng);
        // Orange glass on the shore is a genuine distractor in the RGB image.
        for d in 0..3 {
            let a = V::new(-2.8 * sign + 0.21 * d as f32, 1.55, -1.1 + d as f32 * 0.48);
            let h = rng.range(0.5, 1.33);
            island.slab(a, V::new(0.48, h, 0.48), [121, 89, 109]);
            island.add(
                a + V::new(0., 0.52 * h, 0.),
                V::new(0.38, 0.41, 0.38),
                HOT,
                true,
            );
        }
        island
    }

    pub(super) fn tree(&mut self, base: V, scale: f32, rng: &mut Rng) {
        let colour = match rng.pick(4) {
            0 => [190, 96, 167],
            1 => [115, 107, 173],
            2 => [60, 158, 156],
            _ => [207, 117, 147],
        };
        self.slab(
            base + V::new(0., 1., 0.) * scale,
            V::new(0.34, 2.1, 0.34) * scale,
            [94, 69, 105],
        );
        for (i, v) in [
            V::new(-0.57, 1.77, 0.23),
            V::new(0.56, 1.93, -0.12),
            V::new(0.06, 2.41, 0.12),
        ]
        .into_iter()
        .enumerate()
        {
            self.slab(
                base + v * scale,
                V::new(1.48, 0.66, 1.45) * scale,
                tone(colour, i as i16 * 9),
            );
            self.slab(
                base + (v + V::new(0., 0.44, 0.)) * scale,
                V::new(0.91, 0.34, 0.97) * scale,
                tone(colour, 25),
            );
        }
    }
    pub(super) fn outpost(center: V, rng: &mut Rng) -> Self {
        let mut island = Self::new(center, 15.);
        let tower = rng.pick(3) == 0;
        for u in -3i32..=3 {
            for v in -3i32..=3 {
                let d = u * u + v * v;
                if d > 7 + rng.pick(5) as i32 {
                    continue;
                }
                let top = if tower {
                    2.1
                } else {
                    (15 - d) as f32 * 0.42 + rng.range(0., 1.9)
                };
                let site = V::new(u as f32 * 1.72, top * 0.5, v as f32 * 1.72);
                island.slab(
                    site,
                    V::new(1.72, top, 1.72),
                    tone(SHALE, rng.pick(38) as i16 - 9),
                );
                island.slab(
                    site + V::new(0., top * 0.5, 0.),
                    V::new(1.72, 0.34, 1.72),
                    tone(MOSS, rng.pick(31) as i16 - 27),
                );
                if rng.pick(8) == 0 && d >= 5 {
                    island.tree(site + V::new(0., top * 0.5, 0.), rng.range(0.8, 1.9), rng);
                }
            }
        }
        if tower {
            let h = rng.range(5., 10.);
            for s in [-1., 1.] {
                island.slab(
                    V::new(2. * s, 2.2 + h / 2., 0.),
                    V::new(0.74, h, 1.11),
                    STONE,
                );
                island.slab(
                    V::new(2. * s, 2. + h, 0.),
                    V::new(1.2, 0.5, 1.35),
                    [107, 97, 132],
                );
            }
            island.slab(V::new(0., 2.64 + h, 0.), V::new(6.88, 0.8, 1.14), STONE);
            island.slab(
                V::new(0., 3.07 + h, 0.),
                V::new(7.49, 0.38, 1.53),
                [63, 71, 109],
            );
            island.add(
                V::new(0., 1.36 + h, 0.),
                V::new(0.56, 1.28, 0.56),
                HOT,
                true,
            );
        } else {
            island.tree(V::new(0., 6.7, 0.), 2.3, rng);
        }
        island
    }
}

pub(super) struct World {
    pub islands: Vec<Island>,
    pub lights: [V; LAMPS],
    pub seed: u32,
}
impl World {
    pub fn new(seed: u32) -> Self {
        let mut rng = Rng(seed);
        let mut islands = Vec::with_capacity(24);
        let mut lights = [V::default(); LAMPS];
        let phase = rng.range(-0.22, 0.22);
        let sign = if rng.pick(2) == 0 { 1. } else { -1. };
        for (i, light) in lights.iter_mut().enumerate() {
            let heading = phase + sign * TAU * i as f32 / LAMPS as f32 + rng.range(-0.12, 0.12);
            let radius = rng.range(15.8, 19.8);
            let pos = V::new(heading.sin() * radius, 0., heading.cos() * radius);
            let y = rng.range(4.03, 6.7);
            *light = pos + V::new(0., y, 0.);
            islands.push(Island::lantern(pos, y, &mut rng));
        }
        for i in 0..15 {
            let a = TAU * i as f32 / 15. + rng.range(-0.12, 0.12);
            let rad = rng.range(35., 49.);
            islands.push(Island::outpost(
                V::new(a.sin() * rad, 0., a.cos() * rad),
                &mut rng,
            ));
        }
        Self {
            islands,
            lights,
            seed,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Run {
    pub camera: Camera,
    pub time: f32,
    pub speed: V,
    pub points: usize,
    pub attempts: u32,
    pub errors: u32,
    pub cooldown: f32,
    pub blocked: f32,
}

impl Run {
    pub fn new(world: &World) -> Self {
        let eye = V::new(0., ALT, -2.);
        let v = world.lights[0] - eye;
        Self {
            camera: Camera {
                eye,
                yaw: v.x.atan2(v.z) - 0.18,
                pitch: -0.096,
            },
            time: 0.,
            speed: V::default(),
            points: 0,
            attempts: 0,
            errors: 0,
            cooldown: 0.,
            blocked: 0.,
        }
    }
    pub fn lamp(&self, world: &World, index: usize) -> V {
        let t = self.time * 2.2 + index as f32 * 2.74;
        world.lights[index] + V::new(0., t.sin() * 0.07, 0.)
    }
    pub fn finished(&self) -> bool {
        self.points >= LAMPS
    }
    pub fn can_select(&self, world: &World) -> bool {
        if self.finished() {
            return false;
        }
        let point = self.lamp(world, self.points);
        let delta = point - self.camera.eye;
        let front = self.camera.axes()[2];
        let distance = delta.distance();
        distance <= SELECT_DISTANCE && front.dot(delta) >= distance * AIM.cos()
    }

    pub fn advance(&mut self, world: &World, input: Input, dt: f32) -> Outcome {
        if self.finished() {
            return Outcome::None;
        }
        let dt = dt.clamp(0., 0.07);
        let won = input.select && self.cooldown <= dt && self.can_select(world);
        self.time += dt;
        self.cooldown = (self.cooldown - dt).max(0.);
        let mut outcome = Outcome::None;
        // Assess activation on the frame used to choose it, before moving.
        if input.select && self.cooldown == 0. {
            self.attempts += 1;
            self.cooldown = 0.54;
            if won {
                self.points += 1;
                self.errors = 0;
                self.speed = self.speed * 0.16;
                return if self.finished() {
                    Outcome::Finished
                } else {
                    Outcome::Success
                };
            }
            self.errors += 1;
            outcome = Outcome::Miss;
        }
        self.camera.yaw = wrap(self.camera.yaw + input.turn.clamp(-3.4, 3.4) * dt);
        self.camera.pitch =
            (self.camera.pitch + input.tilt.clamp(-2.7, 2.7) * dt).clamp(-0.77, 0.77);
        let (sin, cos) = self.camera.yaw.sin_cos();
        let step = V::new(
            input.ahead * sin + input.slide * cos,
            0.,
            input.ahead * cos - input.slide * sin,
        );
        let velocity = step * (6.5 / step.xz().max(1.));
        self.speed = self.speed + (velocity - self.speed) * (1. - (-10. * dt).exp());
        let mut pos = self.camera.eye + self.speed * dt;
        let mut bump = false;
        // Keep the skiff inside the archipelago and clear of all lantern towers.
        if pos.xz() > 27. {
            let d = 27. / pos.xz();
            pos.x *= d;
            pos.z *= d;
            bump = true;
        }
        for p in world.lights {
            let offset = pos - p;
            let r = offset.xz();
            if r < 1.82 {
                pos.x = p.x + offset.x * 1.82 / r.max(0.001);
                pos.z = p.z + offset.z * 1.82 / r.max(0.001);
                bump = true;
            }
        }
        if bump {
            self.blocked += dt;
            self.speed = self.speed * 0.17;
            if self.blocked > 0.42 {
                self.blocked = 0.;
                if outcome == Outcome::None {
                    outcome = Outcome::Stuck;
                }
            }
        } else {
            self.blocked = 0.;
        }
        pos.y = ALT + (self.time * 1.43).sin() * 0.047;
        self.camera.eye = pos;
        outcome
    }
}
