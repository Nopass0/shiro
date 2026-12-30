//! A chroma mask yields hypotheses, not labels. The learner sees only resampled
//! RGB contrast, chromaticity, coverage and aspect ratio inside a hypothesis.
use crate::scene::{H, N, W};
pub const DIM: usize = 72;
pub const WIDTH: usize = 32;
pub const OUT: usize = 7;
pub const BG: usize = 6;
#[derive(Clone, Debug, Default)]
pub struct Box2 {
    pub left: usize,
    pub right: usize,
    pub top: usize,
    pub bottom: usize,
    pub pixels: usize,
}
impl Box2 {
    pub fn width(&self) -> usize {
        self.right - self.left + 1
    }
    pub fn height(&self) -> usize {
        self.bottom - self.top + 1
    }
    pub fn x(&self) -> f32 {
        (self.left + self.right + 1) as f32 * 0.5
    }
    pub fn y(&self) -> f32 {
        (self.top + self.bottom + 1) as f32 * 0.5
    }
    pub fn radius(&self) -> f32 {
        (self.width() + self.height()) as f32 * 0.25
    }
    pub fn edge(&self) -> bool {
        self.left == 0 || self.right + 1 == W || self.top == 0 || self.bottom + 1 == H
    }
}
#[derive(Clone)]
pub struct Eyes {
    mask: Vec<u8>,
    stack: Vec<usize>,
    boxes: Vec<Box2>,
}
impl Eyes {
    pub fn new() -> Self {
        Self {
            mask: vec![0; W * H],
            stack: Vec::with_capacity(2400),
            boxes: Vec::with_capacity(32),
        }
    }
    pub fn proposals(&mut self, rgb: &[u8; N]) -> &[Box2] {
        self.boxes.clear();
        for (pixel, m) in rgb.chunks_exact(3).zip(self.mask.iter_mut()) {
            let white = pixel[0].max(pixel[1]).max(pixel[2]) as u16;
            let black = pixel[0].min(pixel[1]).min(pixel[2]) as u16;
            *m = u8::from(white > 81 && white - black > 52 && 2 * black < white)
        }
        for start in 0..W * H {
            if self.mask[start] == 0 {
                continue;
            }
            self.stack.push(start);
            self.mask[start] = 0;
            let mut bbox = Box2 {
                left: W,
                top: H,
                ..Box2::default()
            };
            while let Some(i) = self.stack.pop() {
                let x = i % W;
                let y = i / W;
                bbox.left = bbox.left.min(x);
                bbox.top = bbox.top.min(y);
                bbox.right = bbox.right.max(x);
                bbox.bottom = bbox.bottom.max(y);
                bbox.pixels += 1;
                let mut push = |p: usize| {
                    if self.mask[p] != 0 {
                        self.mask[p] = 0;
                        self.stack.push(p)
                    }
                };
                if x > 0 {
                    push(i - 1)
                }
                if x + 1 < W {
                    push(i + 1)
                }
                if y > 0 {
                    push(i - W)
                }
                if y + 1 < H {
                    push(i + W)
                }
            }
            if bbox.pixels >= 25 && bbox.width() >= 6 && bbox.height() >= 6 {
                self.boxes.push(bbox);
            }
        }
        &self.boxes
    }
}
pub fn patch(rgb: &[u8; N], bb: &Box2) -> [f32; DIM] {
    let mut features = [0.; DIM];
    let mut count = [0.; 64];
    let mut hue = [0u32; 3];
    let mut amount = 0.;
    let w = bb.width();
    let h = bb.height();
    for y in bb.top..=bb.bottom {
        let row = (2 * (y - bb.top) + 1) * 4 / h;
        for x in bb.left..=bb.right {
            let col = (2 * (x - bb.left) + 1) * 4 / w;
            let k = row * 8 + col;
            let i = (y * W + x) * 3;
            let p = &rgb[i..i + 3];
            let a = p[0].max(p[1]).max(p[2]);
            let b = p[0].min(p[1]).min(p[2]);
            features[k] += ((a - b) as f32 * 0.008).min(1.);
            count[k] += 1.;
            if a > 81 && a - b > 52 && 2 * (b as i32) < (a as i32) {
                for j in 0..3 {
                    hue[j] += p[j] as u32;
                }
                amount += a as f32;
            }
        }
    }
    for (v, c) in features.iter_mut().zip(count) {
        *v = if c == 0. { 0.5 } else { *v / c };
    }
    for j in 0..3 {
        features[64 + j] = hue[j] as f32 / amount.max(1.);
    }
    features[67] = bb.pixels as f32 / (w * h) as f32;
    features[68] = w as f32 / (w + h) as f32;
    features[69] = f32::from(bb.edge());
    features[70] = (w.min(h) as f32 / 32.).min(1.);
    features[71] = amount / (bb.pixels as f32 * 255.);
    features
}

#[derive(Clone)]
pub struct Net<const F: usize, const M: usize, const L: usize> {
    pub mean: [f32; F],
    pub scale: [f32; F],
    w: [[f32; F]; M],
    b: [f32; M],
    v: [[f32; M]; L],
    d: [f32; L],
}
impl<const F: usize, const M: usize, const L: usize> Net<F, M, L> {
    pub fn decode(raw: &[u8], magic: &[u8; 4]) -> Self {
        assert!(raw.starts_with(magic));
        assert_eq!(raw.len(), 4 + 4 * (2 * F + F * M + M + M * L + L));
        let mut list = raw[4..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let mut next = || {
            let elem = list.next().unwrap();
            assert!(elem.is_finite());
            elem
        };
        let mut array = |_| next();
        let model = Self {
            mean: std::array::from_fn(&mut array),
            scale: std::array::from_fn(&mut array),
            w: std::array::from_fn(|_| std::array::from_fn(&mut array)),
            b: std::array::from_fn(&mut array),
            v: std::array::from_fn(|_| std::array::from_fn(&mut array)),
            d: std::array::from_fn(&mut array),
        };
        assert!(model.scale.iter().all(|s| *s > 0.));
        model
    }
    pub fn forward(&self, raw: &[f32; F]) -> [f32; L] {
        let mut x = [0.; F];
        for i in 0..F {
            x[i] = ((raw[i] - self.mean[i]) * self.scale[i]).clamp(-5., 5.);
        }
        let mut h = self.b;
        for (b, w) in h.iter_mut().zip(&self.w) {
            for (sum, f) in w.iter().zip(x.iter()) {
                *b += *sum * *f;
            }
            *b = b.tanh();
        }
        let mut out = self.d;
        for (b, w) in out.iter_mut().zip(&self.v) {
            for (sum, f) in w.iter().zip(h.iter()) {
                *b += *sum * *f;
            }
        }
        out
    }
}
pub type Sight = Net<DIM, WIDTH, OUT>;
pub fn distribution(logits: [f32; OUT]) -> [f32; OUT] {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut scores = logits.map(|v| (v - top).exp());
    let sum = scores.iter().sum::<f32>();
    for s in &mut scores {
        *s /= sum;
    }
    scores
}
