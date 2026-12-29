//! CPU perspective renderer. The pilot only receives the final RGB slice.
use super::scene::{Brick, Camera, Island, Rgb, Rng, Run, World, LAMPS, V};
use std::f32::consts::TAU;

pub(super) const W: usize = 384;
pub(super) const H: usize = 216;
pub(super) const F: f32 = 238.;
const NEAR: f32 = 0.18;
const PW: usize = 1536;
const PH: usize = 240;
const FOG: Rgb = [179, 150, 174];

fn mix(a: Rgb, b: Rgb, k: f32) -> Rgb {
    let blend = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * k.clamp(0., 1.)) as u8;
    [blend(a[0], b[0]), blend(a[1], b[1]), blend(a[2], b[2])]
}

fn atmosphere() -> Vec<Rgb> {
    let mut panorama = vec![[0; 3]; PW * PH];
    let sun = V::new(-0.478, 0.216, 0.);
    let ridge = |u: f32| (u * 9.).sin() * 0.024 + (u * 16.).cos() * 0.017 + (u * 29.).sin() * 0.011;
    for x in 0..PW {
        let a = ((x as f32 + PW as f32 * 0.5) % PW as f32 - PW as f32 * 0.5) * TAU / PW as f32;
        let mountain = (0.082 + ridge(a)).max(0.01);
        let near = 0.034 + ridge(a * 2. + 1.7) * 0.6;
        for y in 0..PH {
            let k = y as f32 / PH as f32;
            let mut col = if k <= 0.22 {
                mix([255, 193, 152], [169, 140, 183], k / 0.22)
            } else if k < 0.62 {
                mix([169, 140, 183], [67, 89, 155], (k - 0.22) / 0.4)
            } else {
                mix([67, 89, 155], [24, 39, 87], (k - 0.62) / 0.38)
            };
            let delta = V::new(a, k, 0.) - sun;
            let d = delta.dot(delta);
            col = mix(col, [255, 202, 145], 0.58 * (-d * 8.8).exp());
            col = mix(col, [255, 213, 143], 0.7 * (-d * 133.).exp());
            if d < 0.0044 {
                col = [255, 247, 198];
            }
            if k < mountain {
                col = mix([189, 145, 170], [209, 155, 165], (mountain - k) * 5.);
            }
            if k < near {
                col = [138, 129, 162];
            }
            panorama[y * PW + x] = col;
        }
    }
    let mut rng = Rng(418_238);
    for _ in 0..430 {
        let x = rng.pick(PW as u32) as usize;
        let y = (65 + rng.pick(PH as u32 - 66)) as usize;
        panorama[y * PW + x] = mix(panorama[y * PW + x], [246, 238, 224], rng.range(0.2, 0.82));
    }
    for _ in 0..64 {
        let cx = rng.pick(PW as u32) as usize;
        let cy = 23 + rng.pick(90) as usize;
        let width = (9 + rng.pick(50)) as usize;
        for _ in 0..7 {
            let x0 = cx + rng.pick(width as u32) as usize;
            let y0 = cy + rng.pick(6) as usize;
            let w = 7 + rng.pick(21) as usize;
            let h = 1 + rng.pick(4) as usize;
            for y in y0..y0 + h {
                for x in x0..x0 + w {
                    let cell = &mut panorama[y * PW + x % PW];
                    let color = if y == y0 + h - 1 {
                        [201, 157, 190]
                    } else {
                        [255, 196, 177]
                    };
                    *cell = mix(*cell, color, if cy < 62 { 0.32 } else { 0.17 });
                }
            }
        }
    }
    panorama
}

#[derive(Clone, Copy)]
pub(super) struct View {
    eye: V,
    right: V,
    up: V,
    forward: V,
}
impl View {
    pub fn new(cam: Camera) -> Self {
        let [right, up, forward] = cam.axes();
        Self {
            eye: cam.eye,
            right,
            up,
            forward,
        }
    }
    fn rotate(self, p: V) -> V {
        V::new(p.dot(self.right), p.dot(self.up), p.dot(self.forward))
    }
    fn camera(self, p: V) -> V {
        self.rotate(p - self.eye)
    }
    pub fn project(self, point: V) -> Option<V> {
        let v = self.camera(point);
        if v.z < NEAR {
            None
        } else {
            Some(project(v))
        }
    }
}

fn project(v: V) -> V {
    let inv = 1. / v.z;
    V::new(
        W as f32 * 0.5 + v.x * F * inv,
        H as f32 * 0.5 - v.y * F * inv,
        inv,
    )
}

#[derive(Clone)]
pub(super) struct Frame {
    pub rgb: Vec<u8>,
    z: Vec<f32>,
    sky: std::sync::Arc<[Rgb]>,
}

impl Frame {
    pub fn new() -> Self {
        Self {
            rgb: vec![0; W * H * 3],
            z: vec![0.; W * H],
            sky: atmosphere().into(),
        }
    }

    pub(super) fn background(&mut self, cam: Camera, time: f32, seed: u32) {
        let (sp, cp) = cam.pitch.sin_cos();
        let phase = (seed % 41) as f32 * 0.011 - 0.22;
        let heading = (cam.yaw + phase).rem_euclid(TAU);
        let unit = PW as f32 / TAU;
        let mut x_offsets = [0.; W];
        for (x, p) in x_offsets.iter_mut().enumerate() {
            *p = (x as f32 + 0.5 - W as f32 * 0.5) / F;
        }
        for y in 0..H {
            let dy = (H as f32 * 0.5 - y as f32 - 0.5) / F;
            let vertical = sp + dy * cp;
            let planar = (cp - dy * sp).max(0.056);
            let base = 1. + dy * dy;
            let offset = (heading * unit) as i32;
            let row = &mut self.rgb[3 * y * W..3 * (y + 1) * W];
            let mut az = [0.; W];
            // Interpolate the angular coordinates between samples. Pixel colour
            // still changes at the native resolution of the software viewport.
            for k in (0..W).step_by(8) {
                let start = x_offsets[k].atan2(planar) * unit;
                let end = (x_offsets[k] + 8. / F).atan2(planar) * unit;
                for i in 0..8 {
                    az[k + i] = start + (end - start) * (i as f32 / 8.);
                }
            }
            if vertical >= 0. {
                for (x, pix) in row.chunks_exact_mut(3).enumerate() {
                    let direction = (offset + az[x] as i32).rem_euclid(PW as i32) as usize;
                    let rise = (PH as f32 * vertical / (base + x_offsets[x] * x_offsets[x]).sqrt())
                        as usize;
                    pix.copy_from_slice(&self.sky[rise.min(PH - 1) * PW + direction]);
                }
            } else {
                let near = (-vertical * 1.6).min(1.);
                let water = mix([71, 114, 155], [24, 123, 144], near);
                let reflection = 0.48 - near * 0.28;
                let drift = ((y as f32 * 0.74 + time * 1.4).sin() * 3.6) as i32;
                let wave = (y as i32 * 1491).wrapping_mul(173);
                for (x, pix) in row.chunks_exact_mut(3).enumerate() {
                    let direction = offset + az[x] as i32 + drift;
                    let noise = wave.wrapping_add((direction >> 3) * 4315) as u32;
                    let hash = (noise ^ (noise >> 4)).wrapping_mul(0x45d9f3b);
                    let phase = (((hash >> 28) & 15) as i32) - 7;
                    let col = (direction + phase).rem_euclid(PW as i32) as usize;
                    let rise = ((-vertical * PH as f32 * 0.78) as i32 + phase)
                        .clamp(0, PH as i32 - 1) as usize;
                    let sky = self.sky[rise * PW + col];
                    let mut tone = mix(water, sky, reflection);
                    if sky[1] > 230 {
                        tone = mix(tone, [255, 209, 146], 0.67);
                    }
                    if hash & 63 == 0 {
                        tone = mix(tone, [173, 225, 215], 0.42);
                    }
                    let d = (phase / 2) as i16;
                    pix.copy_from_slice(&tone.map(|c| (c as i16 + d).clamp(0, 255) as u8));
                }
            }
        }
        self.z.fill(0.);
    }

    fn triangle(&mut self, mut a: V, mut b: V, mut c: V, tone: Rgb) {
        if a.y > b.y {
            std::mem::swap(&mut a, &mut b);
        }
        if b.y > c.y {
            std::mem::swap(&mut b, &mut c);
        }
        if a.y > b.y {
            std::mem::swap(&mut a, &mut b);
        }
        if c.y - a.y < 0.001
            || a.y >= H as f32
            || c.y <= 0.
            || a.x.max(b.x).max(c.x) < 0.
            || a.x.min(b.x).min(c.x) >= W as f32
        {
            return;
        }
        let top = (a.y - 0.5).ceil().max(0.) as usize;
        let bottom = (c.y - 0.5).ceil().min(H as f32) as usize;
        let base = (c - a) * (1. / (c.y - a.y));
        let upper = (b - a) * (1. / (b.y - a.y).max(0.00001));
        let lower = (c - b) * (1. / (c.y - b.y).max(0.00001));
        for y in top..bottom {
            let h = y as f32 + 0.5;
            let mut l = a + base * (h - a.y);
            let mut r = if h < b.y {
                a + upper * (h - a.y)
            } else {
                b + lower * (h - b.y)
            };
            if l.x > r.x {
                std::mem::swap(&mut l, &mut r);
            }
            let x0 = (l.x - 0.5).ceil().max(0.) as usize;
            let x1 = (r.x - 0.5).ceil().min(W as f32) as usize;
            if x0 >= x1 {
                continue;
            }
            let dz = (r.z - l.z) / (r.x - l.x);
            let mut z = l.z + dz * (x0 as f32 + 0.5 - l.x);
            let from = y * W + x0;
            let to = y * W + x1;
            for (old, pixel) in self.z[from..to]
                .iter_mut()
                .zip(self.rgb[from * 3..to * 3].chunks_exact_mut(3))
            {
                if z > *old {
                    *old = z;
                    pixel.copy_from_slice(&tone);
                }
                z += dz;
            }
        }
    }

    fn face(&mut self, vertices: [V; 4], tone: Rgb) {
        let mut points = [V::default(); 6];
        let mut n = 0;
        let mut last = vertices[3];
        for v in vertices {
            if (last.z >= NEAR) != (v.z >= NEAR) {
                let q = last + (v - last) * ((NEAR - last.z) / (v.z - last.z));
                points[n] = project(V::new(q.x, q.y, NEAR));
                n += 1;
            }
            if v.z >= NEAR {
                points[n] = project(v);
                n += 1;
            }
            last = v;
        }
        for i in 2..n {
            self.triangle(points[0], points[i - 1], points[i], tone);
        }
    }

    pub(super) fn brick(&mut self, view: View, brick: Brick) {
        let center = view.camera(brick.center);
        let h = brick.half;
        let r = h.x + h.y + h.z;
        if center.z + r < NEAR
            || center.x.abs() > center.z * (W as f32 * 0.5 / F) + r * 1.31
            || center.y.abs() > center.z * (H as f32 * 0.5 / F) + r * 1.16
        {
            return;
        }
        let to_camera = view.eye - brick.center;
        let u = view.rotate(V::new(h.x, 0., 0.));
        let v = view.rotate(V::new(0., h.y, 0.));
        let w = view.rotate(V::new(0., 0., h.z));
        let fog = ((center.z - 10.) / 46.).clamp(0., 1.) * if brick.lit { 0.16 } else { 0.72 };
        let mut paint = |axis: V, dir: f32, h: f32, e: V, f: V, base: f32| {
            if dir.abs() <= h {
                return;
            }
            let k = if brick.lit {
                0.97 + 0.08 * (base - 0.74)
            } else {
                base
            };
            let shade = brick.tone.map(|channel| (channel as f32 * k) as u8);
            let mid = center + axis * dir.signum();
            self.face(
                [mid + e + f, mid + e - f, mid - e - f, mid - e + f],
                mix(shade, FOG, fog),
            );
        };
        paint(
            u,
            to_camera.x,
            h.x,
            v,
            w,
            if to_camera.x > 0. { 0.57 } else { 0.94 },
        );
        paint(
            w,
            to_camera.z,
            h.z,
            u,
            v,
            if to_camera.z > 0. { 1.01 } else { 0.75 },
        );
        paint(
            v,
            to_camera.y,
            h.y,
            u,
            w,
            if to_camera.y > 0. { 1.12 } else { 0.52 },
        );
    }

    pub(super) fn glow(&mut self, point: V, radius: f32, energy: Rgb) {
        let r = radius.clamp(2., 125.);
        let l = (point.x - r).floor().max(0.) as usize;
        let t = (point.y - r).floor().max(0.) as usize;
        let right = (point.x + r).ceil().min(W as f32) as usize;
        let bottom = (point.y + r).ceil().min(H as f32) as usize;
        for y in t..bottom {
            for x in l..right {
                let pos = y * W + x;
                if self.z[pos] > point.z * 1.5 {
                    continue;
                }
                let u = x as f32 + 0.5 - point.x;
                let v = y as f32 + 0.5 - point.y;
                let d = (u * u + v * v) / (r * r);
                if d > 1. {
                    continue;
                }
                let k = (1. - d) * (1. - d);
                for (i, e) in energy.iter().enumerate() {
                    let value = &mut self.rgb[pos * 3 + i];
                    *value = value.saturating_add((k * (*e as f32)) as u8);
                }
            }
        }
    }

    fn lamp(&mut self, view: View, point: V, index: usize, run: &Run) {
        self.lantern(
            view,
            point,
            index == run.points,
            index < run.points,
            run.time,
        );
    }

    pub(super) fn lantern(&mut self, view: View, point: V, current: bool, solved: bool, time: f32) {
        let glass = if current {
            [255, 151, 33]
        } else if solved {
            [65, 237, 212]
        } else {
            [120, 135, 189]
        };
        let frame = [46, 54, 94];
        let metal = if current {
            [223, 153, 72]
        } else {
            [120, 139, 171]
        };
        let mut part = |y: f32, w: f32, h: f32, col: Rgb, lit: bool| {
            self.brick(
                view,
                Brick::new(point + V::new(0., y, 0.), V::new(w, h, w), col, lit),
            );
        };
        part(0., 0.94, 1.1, glass, true);
        part(-0.61, 1.13, 0.15, frame, false);
        part(-0.78, 0.74, 0.19, metal, false);
        part(0.61, 1.16, 0.16, frame, false);
        part(0.76, 0.91, 0.16, metal, false);
        part(0.93, 0.52, 0.21, frame, false);
        part(1.18, 0.19, 0.35, glass, true);
        let pulse = if current {
            (time * 4.).sin() * 0.5 + 0.5
        } else {
            0.
        };
        for a in [-1., 1.] {
            for b in [-1., 1.] {
                self.brick(
                    view,
                    Brick::new(
                        point + V::new(0.45 * a, 0., 0.45 * b),
                        V::new(0.072, 1.13, 0.072),
                        frame,
                        false,
                    ),
                );
            }
            if current || solved {
                let color = if current {
                    [255, 237, 147]
                } else {
                    [175, 255, 229]
                };
                self.brick(
                    view,
                    Brick::new(
                        point + V::new(0.48 * a, 0., 0.),
                        V::new(0.041, 0.52, 0.25),
                        color,
                        true,
                    ),
                );
                self.brick(
                    view,
                    Brick::new(
                        point + V::new(0., 0., 0.48 * a),
                        V::new(0.25, 0.52, 0.041),
                        color,
                        true,
                    ),
                );
            }
        }
        if current || solved {
            for i in 0..12 {
                let angle = 0.6 * time + TAU * i as f32 / 12.;
                let r = 0.92 + 0.05 * (1.7 * time).sin();
                let at = point + V::new(angle.cos() * r, -0.88, angle.sin() * r);
                self.brick(view, Brick::new(at, V::new(0.16, 0.045, 0.16), glass, true));
            }
            if let Some(p) = view.project(point) {
                let energy = if current { [90, 46, 9] } else { [6, 49, 33] };
                self.glow(p, (1.9 + 0.26 * pulse) * p.z * F, energy);
            }
        }
    }

    pub(super) fn reflections(&mut self, cam: Camera, time: f32) {
        // Reflect each visible surface point in world Y and reproject with
        // perspective. Only uncovered water receives the reflection.
        let (sp, cp) = cam.pitch.sin_cos();
        let mut ripple = [0.; H];
        for (i, v) in ripple.iter_mut().enumerate() {
            *v = (i as f32 * 1.73 + time * 1.9).sin() * 1.8
                + (i as f32 * 3.19 - time * 2.9).sin() * 1.4;
        }
        for y in 0..H {
            let dy = (H as f32 * 0.5 - y as f32 - 0.5) / F;
            let up = sp + cp * dy;
            for x in 0..W {
                let src = y * W + x;
                let inv = self.z[src];
                if inv <= 0. {
                    continue;
                }
                let k = -2. * (cam.eye.y * inv + up);
                if k >= 0. {
                    continue;
                }
                let q = 1. / (1. + k * sp);
                let sy = (H as f32 * 0.5 - (dy + k * cp) * F * q) as usize;
                if sy >= H || sy <= y {
                    continue;
                }
                let sx =
                    (W as f32 * 0.5 + (x as f32 + 0.5 - W as f32 * 0.5) * q + ripple[sy]) as i32;
                if sx < 0 || sx >= W as i32 {
                    continue;
                }
                let dst = sy * W + sx as usize;
                if self.z[dst] > 0. {
                    continue;
                }
                let alpha = (0.49 - ((sy - y) as f32 * 0.0027)).max(0.075);
                for c in 0..3 {
                    let light = self.rgb[3 * src + c] as f32 * 0.84;
                    let water = self.rgb[3 * dst + c] as f32;
                    self.rgb[3 * dst + c] = (water + alpha * (light - water)) as u8;
                }
            }
        }
    }

    pub(super) fn islands(&mut self, view: View, islands: &[Island]) {
        for chunk in islands {
            let d = view.camera(chunk.center);
            let size = chunk.radius;
            if d.z + size < NEAR || d.x.abs() > d.z * 0.82 + size * 1.37 {
                continue;
            }
            for &brick in &chunk.blocks {
                self.brick(view, brick);
            }
        }
    }

    pub fn render(&mut self, world: &World, run: &Run) {
        let view = View::new(run.camera);
        self.background(run.camera, run.time, world.seed);
        self.islands(view, &world.islands);
        for i in 0..LAMPS {
            self.lamp(view, run.lamp(world, i), i, run);
        }
        self.reflections(run.camera, run.time);
    }
}
