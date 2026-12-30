//! Procedural perspective projection. Sprite discs are camera-facing; the floor,
//! shadows, walls, sky and orbiting world positions are functions of 3D rays.
use crate::scene::*;
const TONES: [[u32; 6]; 3] = [
    [0x384567, 0xf5ceaf, 0x50556d, 0x69677a, 0x887772, 0xa88d8d],
    [0x1d384b, 0x91ccc6, 0x263549, 0x384663, 0x546b77, 0x809b9f],
    [0x3f365d, 0xedadae, 0x43394e, 0x625069, 0x8f7177, 0xb1868a],
];
fn mix(p: u32, q: u32, t: f32) -> u32 {
    let t = (t.clamp(0., 1.) * 256.) as u32;
    ((((p & 0xff00ff) * (256 - t) + (q & 0xff00ff) * t) >> 8) & 0xff00ff)
        | ((((p & 0x00ff00) * (256 - t) + (q & 0x00ff00) * t) >> 8) & 0x00ff00)
}
fn put(dst: &mut [u8], x: usize, y: usize, c: u32) {
    let i = 3 * (y * W + x);
    dst[i] = (c >> 16) as u8;
    dst[i + 1] = (c >> 8) as u8;
    dst[i + 2] = c as u8;
}
fn get(dst: &[u8], x: usize, y: usize) -> u32 {
    let i = 3 * (y * W + x);
    u32::from_be_bytes([0, dst[i], dst[i + 1], dst[i + 2]])
}
fn jitter(x: i32, z: i32) -> u32 {
    let j = (x as u32).wrapping_mul(0x69b9659b) ^ (z as u32).wrapping_mul(0x271ffba5);
    (j ^ j >> 16).wrapping_mul(0x6f9d89ad) >> 24
}
fn ground(tone: &[u32; 6], x: f32, z: f32) -> u32 {
    let dx = x.floor();
    let dz = z.floor();
    let rx = x - dx;
    let rz = z - dz;
    let d = (x * x + z * z - 24.).abs();
    let grain = jitter(dx as i32, dz as i32);
    if d < 0.57 || (x.abs() < 0.034 || z.abs() < 0.034) && (x.abs() + z.abs()) < 2.45 {
        return 0xeddfc8;
    }
    if rx.min(rz) < 0.035 {
        return tone[2];
    }
    if rx.min(rz) < 0.058 {
        return tone[4];
    }
    if d < 2.3 && ((x.abs() + z.abs()) * 8.) as u32 % 3 == 0 {
        return tone[5];
    }
    mix(tone[3], tone[4], (grain as f32) * 0.002)
}
fn surround(tone: &[u32; 6], l: f32, h: f32, side: i32) -> u32 {
    let cell = l.floor();
    let f = l - cell;
    let seed = jitter(cell as i32, side);
    if h < 0.94 {
        if h > 0.83 {
            return 0xf7e3bc;
        }
        if h < 0.13 || (h - 0.43).abs() < 0.046 || f < 0.07 {
            return tone[2];
        }
        return mix(tone[3], tone[4], seed as f32 * 0.0036);
    }
    if f < 0.09 && cell as i32 % 3 == 0 && h < 2.8 {
        return tone[3];
    }
    if f < 0.23 && cell as i32 % 3 == 0 && (h - 2.7).abs() < 0.13 {
        return 0xfff1d2;
    }
    let shade = jitter((l * 1.45).floor() as i32, side + 113);
    let far = 2.4 + seed as f32 * 0.012;
    let near = 1.01 + shade as f32 * 0.011;
    if h < near {
        if (l * 7.).fract().abs() > 0.57 && (h * 5.).fract() > 0.55 && seed % 3 != 0 {
            return tone[5];
        }
        return tone[3];
    }
    if h < far {
        return mix(tone[4], tone[5], seed as f32 * 0.0039);
    }
    let light = (1. - (h - 2.) * 0.10).clamp(0., 1.);
    mix(tone[0], tone[1], light * light)
}

impl World {
    fn project(&self, orb: Orb) -> Spot {
        let (s, c) = self.yaw.to_radians().sin_cos();
        let (ps, pc) = self.pitch.to_radians().sin_cos();
        let dx = orb.x - self.x;
        let dz = orb.z - self.z;
        let dy = orb.y - EYE - self.up;
        let ahead = dx * s + dz * c;
        let depth = pc * ahead + ps * dy;
        let mul = self.focus / depth.max(0.04);
        Spot {
            x: W as f32 * 0.5 + (dx * c - dz * s) * mul,
            y: H as f32 * 0.5 - (pc * dy - ps * ahead) * mul,
            radius: R * mul,
            depth,
            id: orb.id,
            paint: orb.paint,
        }
    }
    pub fn frame(&self, rgb: &mut [u8; N], hide: Option<u8>) -> [Spot; K] {
        let tone = &TONES[self.style];
        let (s, c) = self.yaw.to_radians().sin_cos();
        let (ps, pc) = self.pitch.to_radians().sin_cos();
        let height = EYE + self.up;
        for y in 0..H {
            let ny = (H as f32 * 0.5 - y as f32 - 0.5) / self.focus;
            let v = ps + pc * ny;
            let f = pc - ps * ny;
            let floor = if v < -1.0e-5 { -height / v } else { 1.0e6 };
            let k = 0.5 - W as f32 * 0.5;
            let mut dx = f * s + k / self.focus * c;
            let mut dz = f * c - k / self.focus * s;
            let step_x = c / self.focus;
            let step_z = -s / self.focus;
            for x in 0..W {
                let wx = (9.5f32.copysign(dx) - self.x) / dx;
                let wz = (9.5f32.copysign(dz) - self.z) / dz;
                let col = if floor < wx.min(wz) {
                    ground(tone, self.x + floor * dx, self.z + floor * dz)
                } else if wx < wz {
                    surround(
                        tone,
                        self.z + wx * dz,
                        height + wx * v,
                        if dx < 0. { 42 } else { 13 },
                    )
                } else {
                    surround(
                        tone,
                        self.x + wz * dx,
                        height + wz * v,
                        if dz < 0. { 73 } else { 17 },
                    )
                };
                put(rgb, x, y, col);
                dx += step_x;
                dz += step_z;
            }
        }
        let objects = self.objects();
        for orb in objects {
            if hide == Some(orb.id) {
                continue;
            }
            let shadow = self.project(Orb { y: 0., ..orb });
            if shadow.depth > 0.3 {
                brush(
                    rgb,
                    shadow.x,
                    shadow.y,
                    shadow.radius * 1.33,
                    shadow.radius * (height / shadow.depth).clamp(0.14, 0.8),
                    |u, v, bg| mix(bg, 0x131926, (1. - u * u - v * v) * 0.72),
                );
            }
        }
        let spots = objects.map(|o| self.project(o));
        let mut sorted = spots;
        sorted.sort_unstable_by(|a, b| b.depth.total_cmp(&a.depth));
        for spot in sorted {
            if spot.depth <= 0.26 || hide == Some(spot.id) {
                continue;
            }
            disc(rgb, spot);
        }
        spots
    }
}
fn brush(rgb: &mut [u8; N], x: f32, y: f32, rx: f32, ry: f32, ink: impl Fn(f32, f32, u32) -> u32) {
    let minx = (x - rx).max(0.) as usize;
    let maxx = ((x + rx).ceil() as usize).min(W);
    for j in (y - ry).max(0.) as usize..((y + ry).ceil() as usize).min(H) {
        let v = (j as f32 + 0.5 - y) / ry;
        for i in minx..maxx {
            let u = (i as f32 + 0.5 - x) / rx;
            let bg = get(rgb, i, j);
            put(rgb, i, j, ink(u, v, bg));
        }
    }
}
pub fn disc(rgb: &mut [u8; N], p: Spot) {
    let line = 0x192136;
    let r = p.radius;
    if !(0.8..500.).contains(&r) {
        return;
    }
    let cx = p.x;
    let cy = p.y;
    // Tail lamps and housing rotate under the face, outside the classified patch.
    for side in [-1., 1.] {
        brush(
            rgb,
            cx + side * r * 0.83,
            cy + 0.3 * r,
            r * 0.57,
            r * 0.14,
            |u, v, bg| {
                if u * u + v * v > 1. {
                    bg
                } else if v > 0. || u.abs() < 0.58 {
                    line
                } else {
                    0xf2ebd5
                }
            },
        );
        brush(
            rgb,
            cx + side * r * 1.18,
            cy + 0.64 * r,
            r * 0.108,
            r * 0.23,
            |u, v, bg| {
                if v > 0.82 - u.abs() * 1.5 {
                    bg
                } else {
                    mix(0xfffcdf, bg, (v + 1.) * 0.46)
                }
            },
        );
    }
    brush(rgb, cx, cy, r * 1.103, r * 1.103, |u, v, bg| {
        let d = u * u + v * v;
        if d > 1. {
            return bg;
        }
        if d > 0.817 {
            return if d < 0.865 && v < 0.1 { 0xe7e0d4 } else { line };
        }
        let edge = if p.id % 2 == 0 {
            (d.sqrt() - 0.388).abs() - 0.121
        } else {
            u.abs().min(v.abs()).max(u.abs().max(v.abs()) - 0.377) - 0.132
        };
        let tint = mix(
            p.paint,
            line,
            (u * 0.073 + v * 0.126 + d * 0.155 - 0.051).max(0.),
        );
        let tint = mix(
            tint,
            0xffffeb,
            ((-v - 0.51) * 0.56 - u * 0.23).clamp(0., 0.35),
        );
        mix(tint, line, 0.5 - edge * r * 1.4)
    });
}
