//! Physics and synchronous RGB renderer. No desktop capture or input injection.
//! Units, optical projection and colours match the sealed Java course.
pub const WIDTH: usize = 128;
pub const HEIGHT: usize = 72;
pub const FRAME: usize = WIDTH * HEIGHT * 3;
pub const FWD: u8 = 1;
pub const BACK: u8 = 2;
pub const LEFT: u8 = 4;
pub const RIGHT: u8 = 8;
pub const JUMP: u8 = 16;
pub const RUN: u8 = 32;
pub const SNEAK: u8 = 64;
pub const RADIUS: f64 = 0.24;
pub const HALF: f64 = 4.50;
const BAR: f64 = 0.78;
const EYES: f64 = 1.62;
const GROUND: [u32; 4] = [0x82a761, 0x87967a, 0x92827b, 0x7c9066];
const WALL: [u32; 4] = [0xcc8057, 0xa17b70, 0x925a55, 0xb48264];
const STONE: [u32; 4] = [0x7e5362, 0x59657d, 0x896752, 0x65566e];

/// SplitMix64 with the 32-bit output function used by Java's SplittableRandom.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        self.0
    }
    fn bits(&mut self) -> u32 {
        let a = self.next();
        let b = (a ^ (a >> 33)).wrapping_mul(0x62a9d9ed799705f5);
        ((b ^ (b >> 28)).wrapping_mul(0xcb24d0a5c88c35b3) >> 32) as u32
    }
    fn unit(&mut self) -> f64 {
        let a = self.next();
        let b = (a ^ (a >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let c = (b ^ (b >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((c ^ (c >> 31)) >> 11) as f64 / 9007199254740992.0
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        self.unit() * (hi - lo) + lo
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct Gate {
    pub x: f64,
    pub z: f64,
    pub half: f64,
}
#[derive(Clone, Debug)]
pub struct Layout {
    pub seed: u32,
    pub gates: [Gate; 3],
    pub style: usize,
    pub start: f64,
    pub finish: f64,
    pub traction: f64,
    pub focus: f64,
    pub pitch: f32,
    pub yaw: f32,
}
impl Layout {
    pub fn new(seed: u32) -> Self {
        let mut rng = Rng(seed as u64);
        let variant = seed >= 90000;
        let style = (rng.bits() & 3) as usize;
        let focus = if variant { rng.range(0.88, 1.18) } else { 1. };
        let start = rng.range(-0.65, 0.65);
        let pitch = rng.range(7.5, 13.5) as f32;
        let yaw = rng.range(-4.5, 4.5) as f32;
        let traction = rng.range(0.93, 1.07);
        let mut side = if rng.bits() >> 31 != 0 { 1.0 } else { -1.0 };
        let mut z = 0.;
        let mut gates = [Gate::default(); 3];
        for (i, gate) in gates.iter_mut().enumerate() {
            if i > 0 && rng.unit() < 0.82 {
                side = -side
            }
            let (dist, x, half) = if variant {
                (
                    rng.range(5.5, 7.35),
                    rng.range(0.40, 2.55),
                    rng.range(1.06, 1.48),
                )
            } else {
                (
                    rng.range(5.75, 7.1),
                    rng.range(0.76, 2.42),
                    rng.range(1.22, 1.70),
                )
            };
            z += dist;
            *gate = Gate {
                x: x * side,
                z,
                half,
            };
        }
        Self {
            seed,
            gates,
            style,
            start,
            finish: z + 1.15,
            traction,
            focus,
            pitch,
            yaw,
        }
    }
}
#[derive(Clone, Debug)]
pub struct World {
    pub map: Layout,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    pub gate: usize,
    pub hits: u16,
    pub blocked: u16,
    pub leaps: u16,
    pub joint: u16,
    pub contact: bool,
}

fn frac(a: f64) -> f64 {
    a - a.floor()
}
fn rgb(c: u32, k: f64) -> u32 {
    let f = |n: u32| -> u32 { ((n as f64 * k) as u32).min(255) };
    f(c >> 16) << 16 | f((c >> 8) & 255) << 8 | f(c & 255)
}
fn tile(c: u32, x: f64, y: f64, light: f64) -> u32 {
    let k = ((x.floor() as i32).wrapping_mul(876569) ^ (y.floor() as i32).wrapping_mul(1931347))
        .wrapping_mul(1574903) as u32;
    let shade = if frac(x) < 0.047 || frac(y) < 0.052 {
        0.75
    } else {
        0.88 + (k >> 24) as f64 * 0.001
    };
    rgb(c, light * shade)
}

impl World {
    pub fn new(seed: u32, rolling: bool) -> Self {
        let map = Layout::new(seed);
        Self {
            x: map.start,
            map,
            y: 0.,
            z: 0.,
            vx: 0.,
            vy: 0.,
            vz: if rolling { 0.18 } else { 0. },
            gate: 0,
            hits: 0,
            blocked: 0,
            leaps: 0,
            joint: 0,
            contact: false,
        }
    }
    pub fn grounded(&self) -> bool {
        self.y == 0.
    }
    pub fn finished(&self) -> bool {
        self.gate == 3 && self.z >= self.map.finish
    }
    pub fn step(&mut self, keys: u8, yaw: f32, turn: f32) {
        let down = |b| (keys & b != 0) as u8 as f64;
        let forward = down(FWD) - down(BACK);
        let right = down(RIGHT) - down(LEFT);
        let a = (yaw as f64).to_radians();
        let (si, co) = a.sin_cos();
        let speed = if keys & RUN != 0 {
            0.285
        } else if keys & SNEAK != 0 {
            0.105
        } else {
            0.220
        } * self.map.traction;
        let len = (forward * forward + right * right).sqrt().max(1.);
        let drag = if self.grounded() { 0.41 } else { 0.76 };
        self.vx = drag * self.vx + (1. - drag) * speed * (si * forward + co * right) / len;
        self.vz = drag * self.vz + (1. - drag) * speed * (co * forward - si * right) / len;
        if self.grounded() && keys & JUMP != 0 {
            self.leaps += 1;
            if keys & FWD != 0 && turn.abs() >= 0.75 {
                self.joint += 1;
            }
            self.vy = 0.414;
        }
        self.y = (self.y + self.vy).max(0.);
        self.vy = if self.grounded() { 0. } else { self.vy - 0.078 };
        self.x += self.vx;
        if self.x.abs() > HALF - RADIUS {
            self.x = self.x.clamp(-HALF + RADIUS, HALF - RADIUS);
            self.vx = 0.;
        }
        let mut next = self.z + self.vz;
        let back = if self.gate == 0 {
            0.
        } else {
            self.map.gates[self.gate - 1].z - RADIUS
        };
        if next < back {
            next = back;
            self.vz = 0.;
        }
        let mut stuck = false;
        if let Some(g) = self.map.gates.get(self.gate) {
            if next + RADIUS >= g.z {
                let alpha = (g.z - RADIUS - self.z) / (next - self.z).max(0.000001);
                let cross = self.x - (1. - alpha) * self.vx;
                if (cross - g.x).abs() + RADIUS <= g.half && self.y >= BAR {
                    self.gate += 1;
                } else {
                    if !self.contact {
                        self.hits += 1
                    }
                    self.blocked += 1;
                    stuck = true;
                    next = g.z - RADIUS - 0.0001;
                    self.vz = 0.;
                }
            }
        }
        self.z = next;
        self.contact = stuck;
    }
    pub fn draw(&self, pixels: &mut [u8], width: usize, height: usize, pitch: f32, yaw: f32) {
        assert_eq!(pixels.len(), width * height * 3);
        let (sy, cy) = (yaw as f64).to_radians().sin_cos();
        let (sp, cp) = (pitch as f64).to_radians().sin_cos();
        let eye = self.y + EYES;
        let style = self.map.style;
        let extent = width as f64 * 0.5 * self.map.focus;
        for (py, row) in pixels.chunks_exact_mut(width * 3).enumerate() {
            let dy = (height as f64 * 0.5 - py as f64 - 0.5) / extent;
            let (up, f) = (dy * cp - sp, cp + dy * sp);
            let floor = if up < 0. { -eye / up } else { 1000. };
            for (px, pixel) in row.chunks_exact_mut(3).enumerate() {
                let right = (px as f64 + 0.5 - width as f64 * 0.5) / extent;
                let (dx, dz) = (right * cy + f * sy, f * cy - right * sy);
                let side = if dx > 0. { 1. } else { -1. };
                let wall = (HALF - side * self.x) / dx.abs().max(0.000001);
                let near = wall.min(floor);
                let mut c = if wall < floor && wall < 32. && eye + wall * up < 5. {
                    let (ry, rz) = (eye + wall * up, self.z + wall * dz);
                    if frac((rz + 0.6) / 4.5) < 0.07 {
                        rgb(0x75575b, if ry > 1.8 && ry < 2.3 { 2.1 } else { 0.89 })
                    } else {
                        let base = if !(0.68..=4.55).contains(&ry) {
                            STONE[style]
                        } else {
                            WALL[style]
                        };
                        tile(
                            base,
                            rz * 1.07 + ((ry * 2.) as i32 % 2) as f64 * 0.5,
                            ry * 2.,
                            if dx > 0. { 1.08 } else { 0.86 },
                        )
                    }
                } else if floor < wall && floor < 32. {
                    let (rx, rz) = (self.x + floor * dx, self.z + floor * dz);
                    if rz > self.map.finish - 0.20 && rz < self.map.finish + 0.20 {
                        if (rx * 4.).floor() as i32 & 1 == 0 {
                            0xffffef
                        } else {
                            0x26344a
                        }
                    } else {
                        let base = if rx.abs() > HALF - 0.55 {
                            0xdac491
                        } else {
                            GROUND[style]
                        };
                        tile(
                            base,
                            rx * 1.5 + 0.5 * ((1.5 * rz).floor() as i32 & 1) as f64,
                            rz * 1.5,
                            if frac((rz + 0.42 * rx) / 3.9) < 0.19 {
                                0.82
                            } else {
                                1.05
                            },
                        )
                    }
                } else {
                    rgb(0x87bcd5, (1.15 - 0.34 * up).max(0.72))
                };
                if dz > 0.001 {
                    for g in &self.map.gates[self.gate..] {
                        let dist = (g.z - self.z) / dz;
                        if dist > near || dist > 29. {
                            break;
                        }
                        let h = eye + dist * up;
                        if h > 4.6 {
                            continue;
                        }
                        let r = self.x + dist * dx - g.x;
                        let inset = g.half - r.abs();
                        if inset >= 0. && (BAR..4.15).contains(&h) {
                            continue;
                        }
                        c = if inset < 0. || h >= 4.15 {
                            if inset > -0.22 && h < 4.36 {
                                rgb(0x17d7ce, if frac(h * 0.91) < 0.20 { 0.74 } else { 1.10 })
                            } else {
                                tile(
                                    STONE[style],
                                    r + 0.5 * ((h * 2.) as i32 % 2) as f64,
                                    h * 2.,
                                    1.,
                                )
                            }
                        } else if r.abs() < 0.37 && (h + r.abs() * 0.77 - 0.48).abs() < 0.12 {
                            0xffefb2
                        } else if h > BAR - 0.13 {
                            0xffd677
                        } else {
                            tile(0xe14c43, r * 2., h * 3., 1.)
                        };
                        break;
                    }
                }
                pixel.copy_from_slice(&c.to_be_bytes()[1..]);
            }
        }
    }
}
