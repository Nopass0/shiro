//! A single controlled yaw gives an RGB-only estimate of focal length,
//! elevation and command gain. The observer does not know the requested scene,
//! the camera transform or the simulator's target projections.
use crate::scene::{H, N, W};
const SUPPORT: u32 = 38;
#[derive(Clone, Copy, Debug)]
pub struct Optics {
    pub focal: f32,
    pub gain: f32,
    pub elevation: f32,
    pub error: f32,
    pub samples: u32,
}
impl Default for Optics {
    fn default() -> Self {
        Self {
            focal: 96.,
            gain: 1.,
            elevation: 5.,
            error: 1.0e6,
            samples: 0,
        }
    }
}
impl Optics {
    pub fn valid(self) -> bool {
        self.samples >= SUPPORT && self.error < 22.0
    }
}
#[derive(Clone, Copy)]
struct Probe {
    x: f32,
    y: f32,
    colour: i32,
}
fn brightness(rgb: &[u8; N], i: usize) -> i32 {
    let [r, g, b] = [
        rgb[3 * i] as i32,
        rgb[3 * i + 1] as i32,
        rgb[3 * i + 2] as i32,
    ];
    if 2 * r.min(g).min(b) < r.max(g).max(b) {
        return -1;
    }
    (r + 2 * g + b) >> 2
}
fn probes(rgb: &[u8; N]) -> Vec<Probe> {
    let mut p = Vec::with_capacity(260);
    for y in (3..H - 3).step_by(7) {
        for x in (6..W - 4).step_by(10) {
            let i = y * W + x;
            let colour = brightness(rgb, i);
            if colour < 0 {
                continue;
            }
            p.push(Probe {
                x: x as f32 + 0.5 - W as f32 * 0.5,
                y: H as f32 * 0.5 - y as f32 - 0.5,
                colour,
            });
        }
    }
    p
}
fn search(
    samples: &[Probe],
    rgb: &[i16],
    turn: f32,
    focus: &[f32],
    elev: &[f32],
    gains: &[f32],
) -> Optics {
    let mut pick = Optics::default();
    for &gain in gains {
        let (a, b) = (gain * turn).to_radians().sin_cos();
        for &pitch in elev {
            let (s, c) = pitch.to_radians().sin_cos();
            // K R_y(-delta) K^-1, expressed in the tilted camera's coordinates.
            let matrix = [
                [b, a * s, -a * c],
                [-a * s, c * c + s * s * b, s * c * (1. - b)],
                [a * c, s * c * (1. - b), s * s + c * c * b],
            ];
            for &f in focus {
                let mut err = 0;
                let mut seen = 0;
                for p in samples {
                    let row = |q: [f32; 3]| q[0] * p.x + q[1] * p.y + q[2] * f;
                    let inv = f / row(matrix[2]);
                    let x = row(matrix[0]) * inv + W as f32 * 0.5;
                    let y = H as f32 * 0.5 - row(matrix[1]) * inv;
                    if x < 0. || y < 0. || x >= W as f32 || y >= H as f32 || inv < 0. {
                        continue;
                    }
                    let col = rgb[x as usize + W * (y as usize)] as i32;
                    if col < 0 {
                        continue;
                    }
                    seen += 1;
                    err += (col - p.colour).abs().min(42);
                }
                if seen < SUPPORT {
                    continue;
                }
                let score = err as f32 / seen as f32;
                if score < pick.error {
                    pick = Optics {
                        focal: f,
                        gain,
                        elevation: pitch,
                        error: score,
                        samples: seen,
                    };
                }
            }
        }
    }
    pick
}
fn grid<const N: usize>(base: f32, step: f32, lo: f32, hi: f32) -> [f32; N] {
    std::array::from_fn(|i| (base + (i as i32 - N as i32 / 2) as f32 * step).clamp(lo, hi))
}
pub fn fit(before: &[u8; N], after: &[u8; N], yaw: f32) -> Optics {
    if yaw.abs() < 9. || before == after {
        return Optics::default();
    }
    let sample = probes(before);
    if sample.len() < SUPPORT as usize {
        return Optics::default();
    }
    // Reject a featureless wall before comparing any camera hypotheses.
    let bright = sample.iter().map(|p| p.colour).max().unwrap();
    let dark = sample.iter().map(|p| p.colour).min().unwrap();
    if bright - dark < 28 {
        return Optics::default();
    }
    let mono: Vec<i16> = (0..W * H).map(|i| brightness(after, i) as i16).collect();
    let after = &mono[..];
    let mut best = search(
        &sample,
        after,
        yaw,
        &[70., 79., 88., 97., 106., 115., 124.],
        &[-18., -10., -2., 6., 14., 22., 30.],
        &grid::<13>(1.06, 0.09, 0.52, 1.65),
    );
    for (x, y, k) in [(3., 2.5, 0.031), (1., 0.76, 0.011)] {
        let next = search(
            &sample,
            after,
            yaw,
            &grid::<7>(best.focal, x, 67., 130.),
            &grid::<7>(best.elevation, y, -22., 32.),
            &grid::<7>(best.gain, k, 0.48, 1.75),
        );
        if next.error < best.error {
            best = next;
        }
    }
    best
}

// Once a reliable focal value exists, recalculating a plane sweep is wasteful.
// Search only over sensitivity. Huber-like truncation limits the influence of
// translating foreground objects and parallax near the edge of the stadium.
pub fn update(
    before: &[u8; N],
    after: &[u8; N],
    opt: Optics,
    yaw: f32,
    pitch: f32,
    tilt: f32,
) -> f32 {
    if yaw.abs() < 6. || !opt.valid() || before == after {
        return opt.gain;
    }
    let sample = probes(before);
    if sample.len() < SUPPORT as usize {
        return opt.gain;
    }
    let f = opt.focal;
    let (s, c) = tilt.to_radians().sin_cos();
    let mut best = (opt.gain, 1.0e6);
    let mut current = 1.0e6;
    for gain in [
        opt.gain, 0.55, 0.63, 0.72, 0.79, 0.86, 0.93, 1., 1.07, 1.15, 1.23, 1.31, 1.39, 1.47, 1.55,
        1.63,
    ] {
        let (u, v) = (gain * yaw).to_radians().sin_cos();
        let (s1, c1) = (tilt + gain * pitch)
            .clamp(-19., 29.)
            .to_radians()
            .sin_cos();
        let mut cost = 0;
        let mut n = 0;
        for p in &sample {
            let a = c * f - s * p.y;
            let h = s * f + c * p.y;
            let z = u * p.x + v * a;
            let inv = f / (c1 * z + s1 * h);
            let x = (v * p.x - u * a) * inv + W as f32 * 0.5;
            let y = H as f32 * 0.5 - (c1 * h - s1 * z) * inv;
            if x < 0. || y < 0. || x >= W as f32 || y >= H as f32 || inv < 0. {
                continue;
            }
            let lum = brightness(after, x as usize + W * (y as usize));
            if lum >= 0 {
                n += 1;
                cost += (lum - p.colour).abs().min(32);
            }
        }
        if n < SUPPORT {
            continue;
        }
        let score = cost as f32 / n as f32;
        if gain == opt.gain {
            current = score;
        }
        if score < best.1 {
            best = (gain, score);
        }
    }
    if best.1 + 0.8 < current * 0.92 && best.1 < 10. {
        0.12 * opt.gain + 0.88 * best.0
    } else {
        opt.gain
    }
}
