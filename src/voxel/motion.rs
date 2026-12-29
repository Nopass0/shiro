//! Frozen Shiro Motion policy. One independent history per RGB stream.
//! No rendering, system input, game state or runtime model I/O.
use std::sync::OnceLock;

const W: usize = 64;
const H: usize = 36;
const N: usize = W * H;
const FRAME: usize = 3 * N / 2;
const RGB: usize = 128 * 72 * 3;
const D: usize = 244;
const EMBED: usize = 96;
const STATE: usize = 112;
const GATES: usize = 3 * STATE;
const KEYS: usize = 9;
const PLAN: usize = 11;
const MOTOR: usize = KEYS + 2 * CENTER.len();
const INPUT: usize = EMBED + STATE + PLAN;
const CENTER: [f32; 15] = [
    -18., -9.6, -4.8, -2.4, -1.2, -0.6, -0.15, 0., 0.15, 0.6, 1.2, 2.4, 4.8, 9.6, 18.,
];
const PARAMETERS: usize = 103_903;
const BYTES: &[u8; 20 + 4 * (PARAMETERS + 9)] =
    include_bytes!("../../integrations/motion/resources/shiro/motion.bin");

/// Bits 0..6 are forward, back, left, right, jump, sprint and sneak.
/// Camera deltas are in degrees for a single 20 Hz tick.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Decision {
    pub mask: u8,
    pub pitch: f32,
    pub yaw: f32,
}

// Store each input column contiguously. Updating independent outputs in
// parallel lets LLVM vectorize without changing the Java accumulation order.
struct Linear<const I: usize, const O: usize> {
    columns: Box<[[f32; O]]>,
    bias: [f32; O],
}
impl<const I: usize, const O: usize> Linear<I, O> {
    fn read(w: &[f32], bias: &[f32]) -> Self {
        let mut columns = vec![[0.; O]; I].into_boxed_slice();
        for (j, row) in w.chunks_exact(I).enumerate() {
            for (column, &v) in columns.iter_mut().zip(row) {
                column[j] = v;
            }
        }
        Self {
            columns,
            bias: bias.try_into().unwrap(),
        }
    }

    #[inline]
    fn eval(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), I);
        debug_assert_eq!(y.len(), O);
        y.copy_from_slice(&self.bias);
        for (column, &v) in self.columns.iter().zip(x) {
            for (acc, w) in y.iter_mut().zip(column) {
                *acc += *w * v;
            }
        }
    }
}

struct Model {
    cut: [f32; 7],
    pitch_gain: f32,
    yaw_gain: f32,
    embed: Linear<D, EMBED>,
    input: Linear<EMBED, GATES>,
    recurrent: Linear<STATE, GATES>,
    plan: Linear<STATE, PLAN>,
    motor: Linear<INPUT, MOTOR>,
}

impl Model {
    fn parse(bytes: &[u8]) -> Option<Self> {
        // Only the frozen joint model is compatible. A different shape must
        // be explicitly ported, even if the parameter count happens to match.
        if bytes.len() != BYTES.len() || !bytes.starts_with(b"SMT1") {
            return None;
        }
        let mut data = bytes[4..]
            .chunks_exact(4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        for expected in [D, STATE, EMBED, 1] {
            if data.next()? as usize != expected {
                return None;
            }
        }
        let values: Vec<f32> = data.map(f32::from_bits).collect();
        if values.iter().any(|v| !v.is_finite() || v.abs() > 100.)
            || values[..7].iter().any(|v| !(0.05..=0.95).contains(v))
            || values[7..9].iter().any(|v| !(0.1..=2.).contains(v))
        {
            return None;
        }
        let mut rest = &values[9..];
        let mut take = |len| {
            let (head, tail) = rest.split_at(len);
            rest = tail;
            head
        };
        let embed = Linear::read(take(D * EMBED), take(EMBED));
        let iw = take(GATES * EMBED);
        let hw = take(GATES * STATE);
        let input = Linear::read(iw, take(GATES));
        let recurrent = Linear::read(hw, take(GATES));
        let plan = Linear::read(take(STATE * PLAN), take(PLAN));
        let motor = Linear::read(take(INPUT * MOTOR), take(MOTOR));
        rest.is_empty().then(|| Self {
            cut: values[..7].try_into().unwrap(),
            pitch_gain: values[7],
            yaw_gain: values[8],
            embed,
            input,
            recurrent,
            plan,
            motor,
        })
    }

    fn predict(
        &self,
        features: &[f32; D],
        state: &mut [f32; STATE],
        raw: &mut [f32; MOTOR + PLAN],
    ) {
        let mut x = [0.; INPUT];
        let mut a = [0.; GATES];
        let mut b = [0.; GATES];
        let (embedding, memory) = x.split_at_mut(EMBED);
        self.embed.eval(features, embedding);
        for v in embedding.iter_mut() {
            *v = v.max(0.);
        }
        self.input.eval(embedding, &mut a);
        self.recurrent.eval(state, &mut b);
        for (i, old) in state.iter_mut().enumerate() {
            let r = sigmoid(a[i] + b[i]);
            let z = sigmoid(a[i + STATE] + b[i + STATE]);
            let n = tanh(a[i + 2 * STATE] + r * b[i + 2 * STATE]);
            *old = n + z * (*old - n);
        }
        let (motor, plan) = raw.split_at_mut(MOTOR);
        self.plan.eval(state, plan);
        memory[..STATE].copy_from_slice(state);
        for (out, &v) in memory[STATE..].iter_mut().zip(plan.iter()) {
            *out = tanh(v);
        }
        self.motor.eval(&x, motor);
    }

    fn decision(&self, raw: &[f32; MOTOR + PLAN]) -> Decision {
        let mut mask: u8 = 0;
        for (i, &cut) in self.cut.iter().enumerate() {
            if sigmoid(raw[i]) >= cut {
                mask |= 1 << i;
            }
        }
        // Resolve opposed directions from the logits. The first wins ties.
        for i in [0, 2] {
            if (mask >> i) & 3 == 3 {
                let loser = if raw[i] >= raw[i + 1] { i + 1 } else { i };
                mask &= !(1 << loser);
            }
        }
        if mask & 1 == 0 || mask & 64 != 0 {
            mask &= !32;
        }
        Decision {
            mask,
            pitch: angle(&raw[KEYS..KEYS + CENTER.len()], 9., self.pitch_gain),
            yaw: angle(&raw[KEYS + CENTER.len()..MOTOR], 14., self.yaw_gain),
        }
    }
}

// Java Math.exp/tanh take doubles and are narrowed before the next f32 op.
fn sigmoid(x: f32) -> f32 {
    1. / (1. + f64::from(-x).exp() as f32)
}
fn tanh(x: f32) -> f32 {
    f64::from(x).tanh() as f32
}
fn angle(bins: &[f32], bound: f32, gain: f32) -> f32 {
    let max = bins.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut total, mut acc) = (0., 0.);
    for (&v, center) in bins.iter().zip(CENTER) {
        let p = f64::from(v - max).exp() as f32;
        acc += p * center;
        total += p;
    }
    (gain * acc / total).clamp(-bound, bound)
}

/// A causal RGB controller. The immutable parameters are shared between
/// streams. Each instance owns its previous observation and GRU state.
#[derive(Clone)]
pub struct Motion {
    model: &'static Model,
    previous: [u8; FRAME],
    valid: bool,
    state: [f32; STATE],
    input: [f32; D],
    raw: [f32; MOTOR + PLAN],
}

impl Default for Motion {
    fn default() -> Self {
        Self::new()
    }
}

impl Motion {
    pub fn new() -> Self {
        static MODEL: OnceLock<Model> = OnceLock::new();
        Self::load(&MODEL, BYTES)
    }

    fn load(cache: &'static OnceLock<Model>, weights: &[u8]) -> Self {
        Self {
            model: cache.get_or_init(|| Model::parse(weights).expect("invalid bundled Shiro Motion")),
            previous: [0; FRAME],
            valid: false,
            state: [0.; STATE],
            input: [0.; D],
            raw: [0.; MOTOR + PLAN],
        }
    }

    // Both slalom readouts were trained on the v1 hidden coordinates.
    // A new imitation model has the same shape but a different latent basis.
    pub fn for_slalom() -> Self {
        static SLALOM: OnceLock<Model> = OnceLock::new();
        Self::load(&SLALOM, include_bytes!("../../models/motion-slalom.bin"))
    }

    /// Reset on interrupted capture, manual takeover, or a new stream.
    pub fn reset(&mut self) {
        self.previous.fill(0);
        self.valid = false;
        self.state.fill(0.);
        self.input.fill(0.);
        self.raw.fill(0.);
    }

    pub fn hidden(&self) -> &[f32] {
        &self.state
    }

    /// 39 motor logits followed by the 11 raw (pre-tanh) plan forecasts.
    pub fn output(&self) -> &[f32] {
        &self.raw
    }

    pub fn features(&self) -> &[f32] {
        &self.input
    }

    /// Accept one packed, top-down 128×72 RGB frame. The first valid frame
    /// updates the model but emits no controls. Invalid input clears history.
    pub fn tick(&mut self, rgb: &[u8]) -> Decision {
        let Ok(rgb) = <&[u8; RGB]>::try_from(rgb) else {
            self.reset();
            return Decision::default();
        };
        let current = convert(rgb);
        let reference = if self.valid { &self.previous } else { &current };
        describe(&current, reference, &mut self.input);
        self.previous = current;
        self.model
            .predict(&self.input, &mut self.state, &mut self.raw);
        if std::mem::replace(&mut self.valid, true) {
            self.model.decision(&self.raw)
        } else {
            Decision::default()
        }
    }
}

// Packed top-down RGB to planar BT.601 video range. Sum first, then round
// exactly once per luma sample (2 × 2) and chroma sample (4 × 4).
fn convert(rgb: &[u8; RGB]) -> [u8; FRAME] {
    const STRIDE: usize = W * 2 * 3;
    let mut out = [0; FRAME];
    for y in (0..H).step_by(2) {
        for x in (0..W).step_by(2) {
            let (mut sr, mut sg, mut sb) = (0, 0, 0);
            for k in 0..4 {
                let xx = x + (k & 1);
                let yy = y + (k >> 1);
                let p = 2 * yy * STRIDE + 6 * xx;
                let channel = |i| {
                    let q: usize = p + i;
                    i32::from(rgb[q])
                        + i32::from(rgb[q + 3])
                        + i32::from(rgb[q + STRIDE])
                        + i32::from(rgb[q + STRIDE + 3])
                };
                let (r, g, b) = (channel(0), channel(1), channel(2));
                out[yy * W + xx] = (16 + ((66 * r + 129 * g + 25 * b + 512) >> 10)) as u8;
                sr += r;
                sg += g;
                sb += b;
            }
            let uv = N + (y / 2) * (W / 2) + x / 2;
            out[uv] = (128 + ((-38 * sr - 74 * sg + 112 * sb + 2048) >> 12)) as u8;
            out[uv + N / 4] = (128 + ((112 * sr - 94 * sg - 18 * sb + 2048) >> 12)) as u8;
        }
    }
    out
}

const BLOCK: usize = W * 5 + 8;

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "sse2"))))]
#[inline]
fn scalar_sad(a: &[u8; BLOCK], b: &[u8; BLOCK]) -> i32 {
    let mut sum = 0;
    for j in 0..6 {
        for k in 0..8 {
            let i = j * W + k;
            sum += i32::from(a[i].abs_diff(b[i]));
        }
    }
    sum
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
use self::scalar_sad as sad;

// Each row fits the low 64 bits of one SSE2 register. No raw memory access,
// no feature dispatch on each call and no requirement for AVX.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn sad(a: &[u8; BLOCK], b: &[u8; BLOCK]) -> i32 {
    use std::arch::x86_64::{
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_cvtsi64_si128, _mm_sad_epu8, _mm_setzero_si128,
    };
    // SAFETY: cfg guarantees SSE2. Inputs are loaded with checked slices and
    // zero-extended. The low 32-bit sum is at most 6 × 8 × 255 = 12240.
    unsafe {
        let mut sum = _mm_setzero_si128();
        for i in 0..6 {
            let load = |data: &[u8; BLOCK]| {
                let bytes = data[i * W..i * W + 8].try_into().unwrap();
                _mm_cvtsi64_si128(i64::from_le_bytes(bytes))
            };
            sum = _mm_add_epi32(sum, _mm_sad_epu8(load(a), load(b)));
        }
        _mm_cvtsi128_si32(sum)
    }
}

fn offset(a: i32, b: i32, c: i32) -> f32 {
    ((a - c) as f32 * 0.5 / (a + c - 2 * b).max(1) as f32).clamp(-0.5, 0.5)
}

fn describe(a: &[u8; FRAME], b: &[u8; FRAME], out: &mut [f32; D]) {
    let (mut mx, mut my, mut total, mut act) = (0., 0., 0., 0.);
    let mut grid = [0; 81];
    for (tile, values) in out.chunks_exact_mut(10).enumerate() {
        let x = 4 + 9 * (tile % 6);
        let y = 4 + 7 * (tile / 6);
        let start = y * W + x;
        let (mut lum, mut u, mut v, mut ex, mut ey) = (0, 0, 0, 0, 0);
        for j in 0..6 {
            for i in 0..8 {
                let k = start + j * W + i;
                let c = a[k];
                lum += i32::from(c);
                ex += i32::from(c.abs_diff(a[k - 1]));
                ey += i32::from(c.abs_diff(a[k - W]));
            }
        }
        for j in 0..3 {
            for i in 0..4 {
                let k = N + (y / 2 + j) * (W / 2) + x / 2 + i;
                u += i32::from(a[k]);
                v += i32::from(a[k + N / 4]);
            }
        }
        values[0] = (lum - 48 * 116) as f32 / 3072.;
        values[1] = (u - 128 * 12) as f32 / 360.;
        values[2] = (v - 128 * 12) as f32 / 360.;
        values[3] = (ex - 480) as f32 / 768.;
        values[4] = (ey - 480) as f32 / 768.;

        // Compare a fixed 8×6 patch with 81 possible previous positions.
        // A strict comparison retains the first minimizer on ties.
        let reference = (&a[start..start + BLOCK]).try_into().unwrap();
        // An exact match at zero wins because every displacement carries
        // a positive penalty. All five motion features then equal zero.
        let same = (&b[start..start + BLOCK]).try_into().unwrap();
        let zero = sad(reference, same);
        if zero == 0 {
            values[5..].fill(0.);
            continue;
        }
        let mut best = i32::MAX;
        let mut index = 0;
        for j in 0..9 {
            for i in 0..9 {
                let pos = (y - 4 + j) * W + x - 4 + i;
                let d = sad(reference, (&b[pos..pos + BLOCK]).try_into().unwrap());
                grid[j * 9 + i] = d;
                let dx = i as i32 - 4;
                let dy = j as i32 - 4;
                let cost = d + 3 * (dx * dx + dy * dy);
                if cost < best {
                    best = cost;
                    index = j * 9 + i;
                }
            }
        }
        let curr = grid[index];
        let mut dx = (index % 9) as f32 - 4.;
        let mut dy = (index / 9) as f32 - 4.;
        if dx.abs() < 4. {
            dx += offset(grid[index - 1], curr, grid[index + 1]);
        }
        if dy.abs() < 4. {
            dy += offset(grid[index - 9], curr, grid[index + 9]);
        }
        if zero < 24 {
            dx = 0.;
            dy = 0.;
        }
        let confidence = ((zero - curr) as f32 / (zero + 65) as f32).max(0.);
        values[5] = 0.5 * dx;
        values[6] = 0.5 * dy;
        values[7] = confidence;
        values[8] = (zero as f32 / 784.).min(3.);
        values[9] = (curr as f32 / 784.).min(3.);
        mx += dx * confidence;
        my += dy * confidence;
        total += confidence;
        act += zero as f32;
    }
    out[240] = mx / (total + 0.5);
    out[241] = my / (total + 0.5);
    out[242] = total / 12.;
    out[243] = (act / 18_000.).min(4.);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise<const S: usize>(mut seed: u32) -> [u8; S] {
        let mut bytes = [0; S];
        for x in &mut bytes {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *x = seed as u8;
        }
        bytes
    }

    #[test]
    fn model_only_accepts_matching_finite_weights() {
        assert_eq!(BYTES.len(), 415_668);
        assert!(Model::parse(BYTES).is_some());
        assert!(Model::parse(&BYTES[1..]).is_none());
        let mut copy = BYTES.to_vec();
        for (pos, value) in [
            (0, 0_u32),
            (4, 117),
            (8, 100),
            (12, 71),
            (16, 0),
            (20, 0.99_f32.to_bits()),
            (48, (-0.1_f32).to_bits()),
            (52, 2.3_f32.to_bits()),
            (56, f32::NAN.to_bits()),
            (BYTES.len() - 4, 101_f32.to_bits()),
        ] {
            copy[pos..pos + 4].copy_from_slice(&value.to_be_bytes());
            assert!(Model::parse(&copy).is_none());
            copy[pos..pos + 4].copy_from_slice(&BYTES[pos..pos + 4]);
        }
    }

    #[test]
    fn bt601_consistent_on_solid_colours_and_subsampling() {
        let mut rgb = [0; RGB];
        for (channels, y, u, v) in [
            ([0, 0, 0], 16, 128, 128),
            ([255, 255, 255], 235, 128, 128),
            ([255, 0, 0], 82, 90, 240),
            ([0, 255, 0], 144, 54, 34),
            ([0, 0, 255], 41, 240, 110),
        ] {
            for pixel in rgb.chunks_exact_mut(3) {
                pixel.copy_from_slice(&channels);
            }
            let frame = convert(&rgb);
            assert!(frame[..N].iter().all(|&i| i == y));
            assert!(frame[N..N + N / 4].iter().all(|&i| i == u));
            assert!(frame[N + N / 4..].iter().all(|&i| i == v));
        }
        rgb.fill(0);
        rgb[0] = 255;
        rgb[RGB - 1] = 255;
        let frame = convert(&rgb);
        assert_eq!(frame[0], 32);
        assert_eq!(frame[1], 16);
        assert_eq!(frame[N - 1], 22);
        assert_eq!(frame[N], 126);
        assert_eq!(frame[N + 1], 128);
        assert_eq!(frame[N + N / 4], 135);
        assert_eq!(frame[FRAME - 1], 127);
    }

    #[test]
    fn sad_is_exact_on_every_offset() {
        assert_eq!(sad(&[0; BLOCK], &[255; BLOCK]), 255 * 48);
        let a = noise::<BLOCK>(7);
        let b = noise::<FRAME>(31);
        for j in 0..H - 5 {
            for i in 0..W - 7 {
                let pos = j * W + i;
                let block = (&b[pos..pos + BLOCK]).try_into().unwrap();
                assert_eq!(sad(&a, block), scalar_sad(&a, block));
            }
        }
    }

    #[test]
    fn flow_uses_only_luma_and_correct_previous_displacement() {
        let f = noise::<FRAME>(0x584621d3);
        let mut x = [1.; D];
        let mut altered = f;
        altered[N..].fill(169);
        describe(&f, &altered, &mut x);
        for tile in x.chunks_exact(10) {
            assert_eq!(&tile[5..], &[0.; 5]);
        }
        assert_eq!(x[240..], [0.; 4]);
        for row in altered[..N].chunks_exact_mut(W) {
            row.rotate_left(2);
        }
        describe(&altered, &f, &mut x);
        assert!((x[240] - 2.).abs() < 0.1);
        assert!(x[241].abs() < 0.1);
        for tile in x.chunks_exact(10) {
            assert_eq!(tile[9], 0.);
            assert!(tile[7] > 0.9);
        }
    }

    #[test]
    fn controls_are_compatible_and_bounded() {
        let net = Motion::new();
        let mut raw = [0.; MOTOR + PLAN];
        raw[KEYS] = 90.;
        raw[MOTOR - 1] = 90.;
        for pattern in 0..128_u8 {
            for (i, value) in raw[..7].iter_mut().enumerate() {
                *value = if pattern & (1 << i) != 0 { 45. } else { -45. };
            }
            let d = net.model.decision(&raw);
            assert_eq!(d.mask & !pattern, 0);
            assert_ne!(d.mask & 3, 3);
            assert_ne!(d.mask & 12, 12);
            if d.mask & 32 != 0 {
                assert_eq!(d.mask & 65, 1);
            }
            assert_eq!(d.mask & 0x50, pattern & 0x50);
            assert_eq!((d.pitch, d.yaw), (-9., 14.));
            if pattern == 127 {
                assert_eq!(d.mask, 1 + 4 + 16 + 64);
            }
        }
        raw[1] = 60.;
        raw[3] = 60.;
        assert_eq!(net.model.decision(&raw).mask, 2 + 8 + 16 + 64);
    }

    #[test]
    fn invalid_input_or_interruption_forgets_previous_stream() {
        let mut a = Motion::new();
        let mut b = Motion::default();
        let x = noise::<RGB>(615);
        let y = noise::<RGB>(971);
        assert!(std::ptr::eq(a.model, b.model));
        assert!(std::mem::size_of::<Motion>() <= 6 * 1024);
        assert_eq!(a.tick(&x), Decision::default());
        assert!(a.hidden().iter().any(|&v| v != 0.));
        assert!(b.hidden().iter().all(|&v| v == 0.));
        let expected = a.tick(&y);
        let state = a.hidden().to_vec();
        let outputs = a.output().to_vec();
        assert_eq!(b.tick(&x), Decision::default());
        assert_eq!(b.tick(&y), expected);
        assert_eq!(b.hidden(), state);
        assert_eq!(b.output(), outputs);
        for reset in [0, 1, 2] {
            if reset == 0 {
                a.reset();
            } else {
                let size = if reset == 1 { RGB - 1 } else { RGB + 1 };
                assert_eq!(a.tick(&vec![3; size]), Decision::default());
            }
            assert!(a
                .hidden()
                .iter()
                .chain(a.output())
                .chain(a.features())
                .all(|&v| v == 0.));
            assert!(a.previous.iter().all(|&p| p == 0));
            assert_eq!(a.tick(&x), Decision::default());
            assert_eq!(a.tick(&y), expected);
            assert_eq!(a.hidden(), state);
            assert_eq!(a.output(), outputs);
        }
    }
}
