//! Additional shape descriptors. No source color, command, answer or position.
use super::exemplar::{features, BoxPx, Mark, FEATURES, GRID, SIDE};
const RADII: usize = SIDE * 2 - 1;
const VIEWS: usize = 4;
pub const MORE: usize = 16;
pub const WIDE: usize = FEATURES + MORE;
pub const GAPS: &[usize] = &[0, 2, 4, 7, 10];
pub struct Spread {
    bins: [[f32; RADII]; VIEWS],
    blur: [f32; GRID],
    power: f32,
}
fn dims(b: BoxPx) -> (usize, usize) {
    (b[2] - b[0], b[3] - b[1])
}
impl Spread {
    pub fn from(m: &Mark) -> Self {
        let mut bins = [[0.; RADII]; VIEWS];
        let mut blur = [0.; GRID];
        let mut vertical = [0.; GRID];
        let inv = 1. / (m.mass * GRID as f32).max(0.0001);
        for (i, &v) in m.shape.iter().enumerate() {
            let (x, y) = (i % SIDE, i / SIDE);
            // Project a unit of contrast mass onto four axes.
            for (j, at) in [x, y, x + y, x + SIDE - 1 - y].into_iter().enumerate() {
                bins[j][at] += v * inv;
            }
            vertical[i] = v * 2.;
            if y > 0 {
                vertical[i] += m.shape[i - SIDE];
            }
            if y + 1 < SIDE {
                vertical[i] += m.shape[i + SIDE];
            }
        }
        for (i, v) in blur.iter_mut().enumerate() {
            *v = vertical[i] * 2.;
            if i % SIDE != 0 {
                *v += vertical[i - 1];
            }
            if i % SIDE + 1 < SIDE {
                *v += vertical[i + 1];
            }
        }
        let power = blur.iter().map(|x| x * x).sum::<f32>().sqrt().max(0.00001);
        Self { bins, blur, power }
    }
}
pub fn extended(a: &Mark, ma: &Spread, b: &Mark) -> [f32; WIDE] {
    let mut all = [0_f32; WIDE];
    all[..FEATURES].copy_from_slice(&features(a, b));
    let z = &mut all[FEATURES..];
    let mb = Spread::from(b);
    for j in 0..VIEWS {
        let mut delta = 0.;
        let mut transport = 0.;
        let mut overlap = 0.;
        for i in 0..RADII {
            delta += ma.bins[j][i] - mb.bins[j][i];
            transport += delta.abs();
            overlap += ma.bins[j][i].min(mb.bins[j][i]);
        }
        z[j] = transport;
        z[j + VIEWS] = overlap;
    }
    let mut dot = 0.;
    let mut absolute = 0.;
    for i in 0..GRID {
        dot += ma.blur[i] * mb.blur[i];
        absolute += (ma.blur[i] / ma.power - mb.blur[i] / mb.power).abs();
    }
    z[8] = dot / (ma.power * mb.power);
    z[9] = absolute / SIDE as f32;
    let mut aligned = 0_f32;
    let mut plain = 0_f32;
    for dy in -1..=1isize {
        for dx in -1..=1isize {
            let mut norm = 0.;
            let mut contrast = 0.;
            let start = if dx < 0 { 1 } else { 0 };
            let end = if dx > 0 { SIDE - 1 } else { SIDE };
            let top = if dy < 0 { 1 } else { 0 };
            let bot = if dy > 0 { SIDE - 1 } else { SIDE };
            let shift = dy * SIDE as isize + dx;
            for y in top..bot {
                for x in start..end {
                    let i = y * SIDE + x;
                    let k = (i as isize + shift) as usize;
                    norm += ma.blur[i] * mb.blur[k];
                    contrast += a.shape[i] * b.shape[k];
                }
            }
            aligned = aligned.max(norm);
            plain = plain.max(contrast);
        }
    }
    z[10] = aligned / (ma.power * mb.power);
    let p = a.shape.iter().map(|v| v * v).sum::<f32>();
    let q = b.shape.iter().map(|v| v * v).sum::<f32>();
    z[11] = plain / (p * q).sqrt().max(0.00001);
    let (aw, ah) = dims(a.bounds);
    let (bw, bh) = dims(b.bounds);
    z[12] = aw.min(ah).min(bw).min(bh) as f32;
    z[13] = aw.max(ah).max(bw).max(bh) as f32;
    z[14] = a.mass.min(b.mass) / a.mass.max(b.mass);
    z[15] = a.mass.sqrt() + b.mass.sqrt();
    all
}
