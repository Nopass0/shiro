use super::RATE;

// Rational, area-weighted downsampling. Retain the fractional part between callbacks.
pub(super) struct Resample {
    from: u32,
    fill: u32,
    acc: f32,
}
impl Resample {
    pub(super) fn new(from: u32) -> Self {
        assert!(from != 0);
        Self {
            from,
            fill: 0,
            acc: 0.,
        }
    }
    pub(super) fn push(&mut self, x: f32, mut emit: impl FnMut(i16)) {
        let mut count = RATE as u32;
        while count != 0 {
            let take = count.min(self.from - self.fill);
            self.acc += x * take as f32;
            count -= take;
            self.fill += take;
            if self.fill == self.from {
                emit((self.acc / self.from as f32).round() as i16);
                self.acc = 0.;
                self.fill = 0;
            }
        }
    }
}
