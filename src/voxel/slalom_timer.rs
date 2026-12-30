//! Observation history available to a jump timer without sprint feedback.
//! Only the fixed pilot's scores, regions inferred from RGB and past requests.
use super::{Decision, Driver};

const DIM: usize = 12;
const HISTORY: usize = 13;
pub const N: usize = DIM * 5 + 9;
const H: usize = 20;
const P: usize = (N + 1) * H + (H + 1) * 2;

#[derive(Clone)]
pub struct Clock([f32; P]);
impl Clock {
    pub fn read(data: &[u8]) -> Self {
        assert_eq!(data.len(), 4 + P * 4);
        assert_eq!(&data[..4], b"SVT1");
        let mut w = [0.; P];
        for (param, v) in w.iter_mut().zip(data[4..].chunks_exact(4)) {
            *param = f32::from_le_bytes(v.try_into().unwrap());
            assert!(param.is_finite() && param.abs() < 32.);
        }
        Self(w)
    }
    pub fn predict(&self, feature: &[f32; N]) -> (f32, f32) {
        let a = &self.0;
        let mut y = [a[P - 2], a[P - 1]];
        for i in 0..H {
            let mut z = a[N * H + i];
            for (u, v) in a[i * N..].iter().zip(feature) {
                z += u * v;
            }
            let h = z.tanh();
            for j in 0..2 {
                y[j] += h * a[(N + 1 + j) * H + i];
            }
        }
        (9. + 3. * y[0], 1. / (1. + (-y[1]).exp()))
    }
}

#[derive(Clone, Default)]
pub struct Visual {
    hist: [[f32; DIM]; HISTORY],
    input: [u8; HISTORY],
    turn: [f32; HISTORY],
    fresh: [bool; HISTORY],
    lock: u8,
    due: u8,
}

impl Visual {
    pub fn observe(&mut self, d: &Driver, a: Decision, fresh: bool) {
        self.hist.rotate_right(1);
        self.input.rotate_right(1);
        self.turn.rotate_right(1);
        self.fresh.rotate_right(1);
        let rgb = &d.sensor.vector;
        let c = &d.out;
        self.hist[0] = [
            c[7] * 3. - 1.,
            c[6].abs() * 2.,
            c[3] * 0.16,
            rgb[0],
            (rgb[2] - rgb[1]).abs() - 1.,
            rgb[5].abs() * 2.,
            rgb[7],
            rgb[32],
            (rgb[34] - rgb[33]).abs() - 1.,
            rgb[37].abs() * 2.,
            rgb[38],
            rgb[43],
        ];
        self.input[0] = a.mask;
        self.turn[0] = a.yaw.abs();
        self.fresh[0] = fresh;
    }
    pub fn encode(&self, delay: usize, gain: f32) -> [f32; N] {
        // Bucket by elapsed control ticks. No interpolation over missed images.
        let mut x = [0.; N];
        x[..DIM].copy_from_slice(&self.hist[0]);
        for (group, lag) in [2usize, 4, 7, 11].into_iter().enumerate() {
            for j in 0..DIM {
                let mult = if j == 2 || j == 7 || j == 3 { 1. } else { 1.8 };
                x[(group + 1) * DIM + j] = (self.hist[0][j] - self.hist[lag][j]) * mult;
            }
        }
        let ix = 5 * DIM;
        for (&mask, (&yaw, &fresh)) in self.input.iter().zip(self.turn.iter().zip(&self.fresh)) {
            x[ix] += ((mask & 32 != 0) as u8 as f32) / 10.;
            x[ix + 1] += ((mask & 12 != 0) as u8 as f32) / 5.;
            x[ix + 2] += ((mask & 16 != 0) as u8 as f32) / 3.;
            x[ix + 3] += yaw / 40.;
            x[ix + 4] += fresh as u8 as f32 / 9.;
        }
        x[ix + 5] = self.turn[0] / 9.;
        x[ix + 6] = delay as f32 - 1.;
        x[ix + 7] = gain - 1.;
        x[ix + 8] = self.fresh[0] as u8 as f32;
        x.map(|v| v.clamp(-2., 2.))
    }
    /// Schedule an existing jump from 13 ticks of observations. No actuator
    /// acknowledgements, positions, route identifiers or future events.
    pub fn command(
        &mut self,
        model: &Clock,
        action: Decision,
        delay: usize,
        gain: f32,
        threshold: f32,
    ) -> (u8, Option<(f32, f32, u8)>) {
        let cues = (action.mask & 16 != 0).then(|| self.encode(delay, gain));
        let mut result = None;
        let mask = self.tick(action.mask, || {
            let (time, risk) = model.predict(cues.as_ref().unwrap());
            let planned = Clock::plan((time, risk), threshold);
            result = Some((time, risk, planned));
            planned
        });
        (mask, result)
    }
    /// Only the first pulse on each jump is considered for postponement.
    /// A frozen model can *never* issue a jump absent a recent jump request.
    pub fn tick(&mut self, mask: u8, f: impl FnOnce() -> u8) -> u8 {
        self.lock = self.lock.saturating_sub(1);
        if self.due > 0 {
            self.due -= 1;
            if self.due == 0 {
                return mask | 16;
            }
            return mask & !16;
        }
        if mask & 16 != 0 && self.lock == 0 {
            self.lock = 12;
            self.due = f();
            assert!(self.due <= 8);
            if self.due > 0 {
                return mask & !16;
            }
        }
        mask
    }
}

impl Clock {
    pub fn plan(prediction: (f32, f32), threshold: f32) -> u8 {
        let (arrival, risk) = prediction;
        if risk < threshold {
            return 0;
        }
        (arrival - 6.6 / (23. * 0.05)).round().clamp(0., 8.) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cannot_create_unsolicited_key() {
        let mut eye = Visual::default();
        for k in 0..64 {
            let held = k & !16;
            assert_eq!(eye.tick(held, || panic!("new request")), held);
        }
        assert_eq!(eye.tick(49, || 5), 33);
        for _ in 1..5 {
            assert_eq!(eye.tick(57, || panic!("already scheduled")), 41);
        }
        assert_eq!(eye.tick(37, || panic!("already scheduled")), 53);
        for _ in 0..24 {
            assert_eq!(eye.tick(33, || panic!("repeated")), 33);
        }
    }
    #[test]
    fn risk_below_limit_keeps_the_original_timing() {
        assert_eq!(Clock::plan((14., 0.45), 0.5), 0);
        assert_eq!(Clock::plan((9.7, 0.75), 0.5), 4);
        assert_eq!(Clock::plan((24., 0.87), 0.5), 8);
        assert_eq!(Clock::plan((-3., 0.75), 0.5), 0);
    }
}
