//! RGB and the current tick are the only online inputs. The body is owned by Trial.
use crate::brain::{Action, Memory};
use crate::trial::Mode;
use crate::world::{FRAME, FWD, JUMP, LEFT, RIGHT, RUN};

const GRIDS: &[u8; 4 + 4 * (69 * 48 + 49 * 24 + 25 * 4)] =
    include_bytes!("../../../models/motion/course.bin");
const SPARSE: &[u8; 4 + 4 * (169 * 48 + 49 * 24 + 25 * 2)] =
    include_bytes!("../../../models/motion/prism.bin");
fn read(b: &[u8], magic: [u8; 4]) -> Vec<f32> {
    assert_eq!(b[..4], magic);
    b[4..]
        .chunks_exact(4)
        .map(|n| f32::from_be_bytes(n.try_into().unwrap()))
        .collect()
}
fn layer<const N: usize>(w: &mut &[f32], x: &[f32], linear: bool) -> [f32; N] {
    let (a, tail) = w.split_at(x.len() * N);
    let (b, rest) = tail.split_at(N);
    *w = rest;
    std::array::from_fn(|i| {
        let y = x
            .iter()
            .zip(&a[i * x.len()..][..x.len()])
            .fold(b[i], |s, (v, k)| s + v * k);
        if linear {
            y
        } else {
            y.max(0.)
        }
    })
}
fn pass<const N: usize>(mut w: &[f32], x: &[f32]) -> [f32; N] {
    let a = layer::<48>(&mut w, x, false);
    let b = layer::<24>(&mut w, &a, false);
    let y = layer(&mut w, &b, true);
    debug_assert!(w.is_empty());
    y
}
pub struct Eye {
    grids: Vec<f32>,
    sparse: Vec<f32>,
    history: [f32; 168],
    optic: Vec<u8>,
    pose: [f32; 2],
    last: u16,
    asked: u16,
    delay: u16,
    mask: u8,
    pub corrections: u16,
}
impl Eye {
    pub fn new() -> Self {
        Self {
            grids: read(GRIDS, *b"CGR1"),
            sparse: read(SPARSE, *b"SPM1"),
            history: [0.; 168],
            optic: vec![0; FRAME],
            pose: [0.; 2],
            last: 0,
            asked: 0,
            delay: 32,
            mask: 0,
            corrections: 0,
        }
    }
    pub fn see(&mut self, rgb: &[u8], tick: u16, mode: Mode) -> Option<Action> {
        if rgb.len() != FRAME || rgb.chunks_exact(3).all(|p| p == &rgb[..3]) {
            return None;
        }
        let gap = tick.checked_sub(self.last)?;
        let first = self.last == 0;
        if gap == 0 || gap > 4 {
            return None;
        }
        if !first && rgb == self.optic {
            return (gap < 4).then(Action::default);
        }
        self.optic.copy_from_slice(rgb);
        self.mask = (self.mask << gap) | 1;
        self.last = tick;
        let mut x = Memory::default().see(rgb);
        if first && (x[66] == 0. || x[67] == 0.) {
            return None;
        }
        // The projection above is the pinned Gates extractor. Rebuild its ten
        // stateful features from the final, post-adapter proposal on each step.
        let h = &mut self.history;
        x[55] = x[42] - h[42];
        x[56] = x[43] - h[43];
        x[57] = x[38] - h[38];
        x[58] = h[93] * 2.;
        x[59] = (h[69] * 3.).clamp(-3., 3.) / 3.;
        x[60] = (self.pose[0] / 30.).clamp(-2., 2.);
        x[61] = (self.pose[1] / 10.).clamp(-2., 2.);
        x[62] = h[92];
        x[63] = if first { 0. } else { 1. };
        x[64] = self.delay.min(12) as f32 / 12.;
        x[65] = 1. - x[63];
        let base = pass::<4>(&self.grids, &x);
        h[..68].copy_from_slice(&x);
        h[68..72].copy_from_slice(&base);
        let stride = self.mask.count_ones();
        let width = tick.min(8) as u32;
        let scarce = width >= 3 && stride * 8 < width * 7;
        let slow = width >= 6 && stride * 3 <= width;
        let low = if !scarce {
            0.
        } else if slow {
            1.2
        } else {
            0.85
        };
        let mut side = if base[2].abs() > 0.45 && base[2].abs() >= low {
            base[2].signum()
        } else {
            0.
        };
        let pitch = (base[1] * 3.).clamp(-3., 3.);
        let original = (base[0] * 5.).clamp(-5., 5.);
        let mut yaw = original;
        let mut jump = base[3] > -0.55;
        if tick >= 9 && tick - self.asked >= 12 {
            if scarce && (slow || x[38] < 0.68) {
                jump = true;
            }
            if jump {
                self.asked = tick;
            }
        }
        if gap >= 4 && stride <= 2 && mode != Mode::Pace {
            jump |= tick >= 9;
            if mode == Mode::Learn {
                let q = pass::<2>(&self.sparse, h);
                yaw = (q[0] * 10.).clamp(-11., 11.);
                side = if q[1].abs() > 0.48 { q[1].signum() } else { 0. };
                self.corrections += 1;
            }
        }
        self.pose[0] += original;
        self.pose[0] += yaw - original;
        self.pose[1] += pitch;
        h.copy_within(72..144, 96);
        h[72..89].copy_from_slice(&x[38..55]);
        h[89..96].copy_from_slice(&[
            base[0],
            base[2],
            base[3],
            side,
            yaw / 10.,
            u8::from(jump) as f32,
            gap as f32 / 4.,
        ]);
        self.delay = if jump { 0 } else { (self.delay + 1).min(32) };
        let keys = FWD
            | RUN
            | if side < 0. {
                LEFT
            } else if side > 0. {
                RIGHT
            } else {
                0
            }
            | if jump { JUMP } else { 0 };
        Some(Action { keys, pitch, yaw })
    }
}
