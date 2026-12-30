//! Perspective with the same 128x72 view as the independent JVM benchmark.
use crate::world::{World, FRAME, HALF, HEIGHT, WIDTH};
const SLAB: [u32; 4] = [0x7e5362, 0x59657d, 0x896752, 0x65566e];

pub fn corridor(seed: u32, rolling: bool) -> World {
    let mut world = World::new(seed, rolling);
    for gate in &mut world.map.gates {
        gate.x = gate.x.round().clamp(-2., 2.);
        gate.z = gate.z.round();
        gate.half = 1.5;
    }
    world.map.finish = world.map.gates[2].z + 1.65;
    // Reuse the frozen renderer for the background, suppressing all its
    // zero-thickness gates. The live crossing count belongs to Trial.
    world.gate = 3;
    world
}
fn tone(rgb: u32, f: f64) -> u32 {
    let shade = |v: u32| ((f64::from(v & 255) * f) as u32).min(255);
    shade(rgb >> 16) << 16 | shade(rgb >> 8) << 8 | shade(rgb)
}
fn tile(rgb: u32, u: f64, v: f64, f: f64) -> u32 {
    let grain = ((u.floor() as i32).wrapping_mul(876569) ^ (v.floor() as i32).wrapping_mul(1931347))
        .wrapping_mul(1574903) as u32;
    let k = if u - u.floor() < 0.047 || v - v.floor() < 0.052 {
        0.75
    } else {
        0.88 + (grain >> 24) as f64 * 0.001
    };
    tone(rgb, k * f)
}
fn brick(w: &World, near: f64, eye: f64, dx: f64, up: f64, dz: f64) -> Option<u32> {
    for n in 0..3 {
        let g = w.map.gates[if dz < 0. { 2 - n } else { n }];
        let front = g.z - w.z;
        let back = front + 1.;
        let (a, b) = if dz.abs() < 1e-10 {
            if front > 0. || back < 0. {
                continue;
            }
            (0., f64::INFINITY)
        } else if dz >= 0. {
            ((front / dz).max(0.), back / dz)
        } else {
            ((back / dz).max(0.), front / dz)
        };
        if b <= a {
            continue;
        }
        if a >= near || a >= 29. {
            break;
        }
        let h = eye + a * up;
        let x = w.x + a * dx - g.x;
        if h >= 5. {
            continue;
        }
        let base = SLAB[w.map.style];
        if (1.0..=4.).contains(&h) && x.abs() <= 1.5 {
            let across = if dx == 0. {
                1e9
            } else {
                ((if dx < 0. { -1.5 } else { 1.5 }) - x) / dx
            };
            let vertical = if up == 0. {
                1e9
            } else {
                ((if up < 0. { 1. } else { 4. }) - h) / up
            };
            let exit = across.min(vertical);
            if a + exit >= near.min(b) {
                continue;
            }
            let side = (a + exit) * dz - front;
            return Some(if exit == vertical && up < 0. {
                tile(0xee904d, x + exit * dx, side, 1.06)
            } else {
                tile(base, h + exit * up, side, 0.8)
            });
        }
        return Some(if x.abs() > 1.5 || h > 4. {
            if x.abs() < 1.72 && h < 4.36 {
                tone(0x17d7ce, if (h * 0.91).fract() < 0.20 { 0.74 } else { 1.1 })
            } else {
                tile(base, x + 0.5 * ((h * 2.) as i32 % 2) as f64, h * 2., 1.)
            }
        } else if h > 0.87 {
            0xffd677
        } else if x.abs() < 0.37 && (h + x.abs() * 0.77 - 0.48).abs() < 0.12 {
            0xffefb2
        } else {
            tile(0xe14c43, x * 2., h * 3., 1.)
        });
    }
    None
}

pub fn draw(w: &World, rgb: &mut [u8], pitch: f32, yaw: f32) {
    debug_assert_eq!(rgb.len(), FRAME);
    w.draw(rgb, WIDTH, HEIGHT, pitch, yaw);
    let (sp, cp) = f64::from(pitch).to_radians().sin_cos();
    let (sy, cy) = f64::from(yaw).to_radians().sin_cos();
    let extent = 0.5 * WIDTH as f64 * w.map.focus;
    let eye = w.y + 1.62;
    for (py, line) in rgb.chunks_exact_mut(WIDTH * 3).enumerate() {
        let dy = (HEIGHT as f64 * 0.5 - py as f64 - 0.5) / extent;
        let (up, along) = (dy * cp - sp, cp + dy * sp);
        let floor = if up < 0. { -eye / up } else { 1000. };
        for (px, p) in line.chunks_exact_mut(3).enumerate() {
            let right = (px as f64 + 0.5 - WIDTH as f64 * 0.5) / extent;
            let (dx, dz) = (right * cy + along * sy, along * cy - right * sy);
            let side = if dx > 0. { 1. } else { -1. };
            let near = floor.min((HALF - side * w.x) / dx.abs().max(0.000001));
            if let Some(rgb) = brick(w, near, eye, dx, up, dz) {
                p.copy_from_slice(&rgb.to_be_bytes()[1..]);
            }
        }
    }
}
