//! A bounded backup for a late speech worker. Runs on the packet transport
//! thread, never on a WASAPI callback. Only a reversible gain hint can escape.
use super::onset::{Tracker, INPUT};

pub const HIDDEN: usize = 48;
const COUNT: usize = (INPUT + 2) * HIDDEN + 2;
const fn decode(bytes: &[u8; COUNT * 4]) -> [f32; COUNT] {
    let mut out = [0.; COUNT];
    let mut i = 0;
    while i < COUNT {
        let k = i * 4;
        out[i] = f32::from_le_bytes([bytes[k], bytes[k + 1], bytes[k + 2], bytes[k + 3]]);
        i += 1;
    }
    out
}
static W: [f32; COUNT] = decode(include_bytes!("../../models/onset.bin"));
const LINEAR: usize = INPUT * HIDDEN;
pub const CUT: f32 = decode(include_bytes!("../../models/onset.bin"))[COUNT - 1];

pub fn score(x: &[f32; INPUT]) -> f32 {
    let mut h = [0.; HIDDEN];
    h.copy_from_slice(&W[LINEAR..LINEAR + HIDDEN]);
    for (i, &v) in x.iter().enumerate() {
        for j in 0..HIDDEN {
            h[j] += W[i * HIDDEN + j] * v;
        }
    }
    let mut out = W[COUNT - 2];
    for j in 0..HIDDEN {
        out += h[j].tanh() * W[LINEAR + HIDDEN + j];
    }
    out
}

#[derive(Default)]
pub struct Backoff {
    generation: u64,
    ready: u64,
    latest: u64,
    tracker: Tracker,
}

impl Backoff {
    pub fn push(
        &mut self,
        g: u64,
        seq: u64,
        completed: u64,
        mic: &[i16; 512],
        reference: &[i16; 512],
        playing: bool,
    ) -> bool {
        if self.generation != g || seq != self.latest.saturating_add(1) {
            self.tracker = Tracker::default();
            self.ready = 0;
            self.generation = g;
        }
        self.latest = seq;
        if g == 0 || seq == 0 || !playing {
            if self.ready != 0 {
                self.ready = 0;
                self.tracker = Tracker::default();
            }
            return false;
        }
        let x = self.tracker.push(mic, reference);
        if self.ready == 0 {
            self.ready = seq.saturating_add(2);
        }
        // Two earlier unacknowledged packets mean that the oldest one was
        // captured at least 64 ms ago. A frame has 512 samples at 16 kHz.
        if seq < self.ready || seq.saturating_sub(completed) < 3 || !(score(x) >= CUT) {
            return false;
        }
        self.ready = seq.saturating_add(17);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trained_rows_have_same_order_as_the_export() {
        let x = std::array::from_fn(|i| (i % 11) as f32 * 0.05);
        assert!((score(&[0.; INPUT]) + 7.808658).abs() < 0.00005);
        assert!((score(&x) + 5.6475825).abs() < 0.00005);
        assert!((CUT - 4.775).abs() < 0.0001);
        assert!(W.iter().all(|v| v.is_finite()));
    }
    #[test]
    fn no_new_hints_for_prompt_acknowledgements_or_reference_only() {
        let mut q = Backoff::default();
        let mut state = 42u32;
        for i in 1..220 {
            let y = std::array::from_fn(|j| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = (j as f32 * (i as f32 * 0.01 + 0.11)).sin();
                ((state >> 28) as f32 + x * 14000.) as i16
            });
            assert!(!q.push(1, i, i - 1, &y, &[0; 512], true));
            assert!(!q.push(1, i, 0, &y, &y, false));
        }
        for i in 1..48 {
            assert!(!q.push(2, i, 0, &[0; 512], &[0; 512], true));
        }
        assert_eq!(q.generation, 2);
    }
}
