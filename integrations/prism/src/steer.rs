//! Causal RGB features for the sparse-action experiment. No player pose,
//! map identifier, support state, seed or future camera schedule.
use crate::brain::{Action, Memory};
use crate::world::{JUMP, LEFT, RIGHT};

pub const N: usize = 76 + 3 * 24;
pub fn branch(mut a: Action, i: usize) -> Action {
    a.yaw = (a.yaw * [1., 1.4, 0.6, 0.][i / 2]).clamp(-11., 11.);
    if i % 2 == 0 {
        a.keys &= !(LEFT | RIGHT);
    }
    a
}
fn dir(a: Action) -> f32 {
    if a.keys & RIGHT != 0 {
        1.
    } else if a.keys & LEFT != 0 {
        -1.
    } else {
        0.
    }
}
#[derive(Default)]
pub struct View {
    prev: u16,
    mask: u8,
    total: f32,
    tilt: f32,
    hist: [[f32; 24]; 3],
}
impl View {
    pub fn inputs(&mut self, rgb: &[u8], tick: u16, a: Action) -> Option<[f32; N]> {
        let gap = tick.checked_sub(self.prev)?;
        if gap == 0 || gap > 4 || a.keys == 0 || rgb.len() != crate::world::FRAME {
            return None;
        }
        self.prev = tick;
        self.mask = (self.mask << gap) | 1;
        let mut x = [0f32; N];
        let f = Memory::default().see(rgb);
        let last = &self.hist[0];
        x[..68].copy_from_slice(&f);
        x[55] = f[42] - last[4];
        x[56] = f[43] - last[5];
        x[57] = f[38] - last[0];
        x[58] = last[20];
        x[59] = last[21];
        x[60] = (self.total / 30.).clamp(-2., 2.);
        x[61] = (self.tilt / 10.).clamp(-2., 2.);
        x[62] = last[22];
        x[63] = last[23];
        x[64] = (tick % 12) as f32 / 12.;
        x[65] = tick as f32 / 160.;
        x[68..76].copy_from_slice(&[
            a.yaw / 11.,
            a.yaw.abs() / 11.,
            a.pitch / 3.,
            dir(a),
            u8::from(a.keys & JUMP != 0) as f32,
            gap as f32 / 4.,
            self.mask.count_ones() as f32 / 8.,
            (a.yaw / 11.) * dir(a),
        ]);
        for (i, v) in self.hist.iter().enumerate() {
            x[76 + 24 * i..100 + 24 * i].copy_from_slice(v);
        }
        self.hist.copy_within(0..2, 1);
        self.hist[0][..17].copy_from_slice(&f[38..55]);
        self.hist[0][17..20].copy_from_slice(&[a.yaw / 11., a.pitch / 3., dir(a)]);
        (gap == 4 && self.mask.count_ones() <= 2).then_some(x)
    }
    pub fn keep(&mut self, a: Action) {
        self.total += a.yaw;
        self.tilt += a.pitch;
        self.hist[0][20..24].copy_from_slice(&[
            a.yaw / 11.,
            a.pitch / 3.,
            dir(a),
            u8::from(a.keys & JUMP != 0) as f32,
        ]);
    }
}

const COUNT: usize = (N + 1) * 48 + 49 * 24 + 25 * 8;
pub struct Steering {
    sparse: bool,
    pub proposals: u16,
    pub vetoes: u16,
    weights: Vec<f32>,
    view: View,
}
impl Steering {
    pub fn new(buf: &[u8]) -> Option<Self> {
        if buf.len() != 4 + 4 * COUNT || &buf[..4] != b"PRC1" {
            return None;
        }
        let weights: Vec<_> = buf[4..]
            .chunks_exact(4)
            .map(|v| f32::from_be_bytes(v.try_into().unwrap()))
            .collect();
        if !weights.iter().all(|v| v.is_finite() && v.abs() < 128.) {
            return None;
        }
        Some(Self {
            sparse: false,
            proposals: 0,
            vetoes: 0,
            weights,
            view: View::default(),
        })
    }
    fn predict(&self, input: &[f32; N]) -> [f32; 8] {
        fn layer<const H: usize>(x: &[f32], w: &mut &[f32], linear: bool) -> [f32; H] {
            let (m, rest) = w.split_at(H * x.len());
            let (b, rest) = rest.split_at(H);
            *w = rest;
            std::array::from_fn(|i| {
                let y = x
                    .iter()
                    .zip(&m[i * x.len()..])
                    .fold(b[i], |s, (x, k)| s + x * k);
                if linear {
                    y
                } else {
                    y.max(0.)
                }
            })
        }
        let mut p = &self.weights[..];
        let h = layer::<48>(input, &mut p, false);
        let z = layer::<24>(&h, &mut p, false);
        let y = layer(&z, &mut p, true);
        assert!(p.is_empty());
        y
    }
    // Invoke after the base model, before jump contact checks. The base policy
    // tracks its own proposals; View separately tracks the applied corrections.
    pub fn refine(&mut self, rgb: &[u8], tick: u16, a: Action, policy: Policy) -> Action {
        if policy == Policy::Original || a.keys == 0 {
            return a;
        }
        let mut next = a;
        let x = self.view.inputs(rgb, tick, a);
        let paired = std::mem::replace(&mut self.sparse, x.is_some());
        if let Some(x) = x.filter(|_| paired) {
            let side = a.keys & (LEFT | RIGHT) != 0;
            self.proposals += u16::from(side);
            match policy {
                Policy::Original => unreachable!(),
                Policy::Straight => next.keys &= !(LEFT | RIGHT),
                Policy::Coast if side => {
                    let p = self.predict(&x);
                    if p[1] - p[0] <= -0.08 {
                        next.keys &= !(LEFT | RIGHT);
                    }
                }
                Policy::Coast => {}
                #[cfg(prism_bench)]
                Policy::Joint => {
                    let p = self.predict(&x);
                    let mut winner = 0;
                    for i in 1..8 {
                        if p[i] > p[winner] {
                            winner = i;
                        }
                    }
                    next = branch(a, winner);
                }
            }
            self.vetoes += u16::from(next.keys != a.keys);
        }
        self.view.keep(next);
        next
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    #[default]
    Original,
    Straight,
    Coast,
    #[cfg(prism_bench)]
    Joint,
}
