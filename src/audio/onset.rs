//! Causal features at microphone rate. No allocation, no lookup outside
//! the current packet or history. A predicted dip can never execute a command.
pub const WIDTH: usize = 26;
pub const DEPTH: usize = 5;
pub const INPUT: usize = WIDTH * DEPTH;
const BLOCK: usize = 512;
const HISTORY: usize = 4096 + BLOCK;

pub struct Tracker {
    reference: [f32; HISTORY],
    filtered: [f32; HISTORY / 4],
    measured: [f32; INPUT],
    noise: f32,
    previous: f32,
    lag: usize,
}

impl Default for Tracker {
    fn default() -> Self {
        Self {
            reference: [0.; HISTORY],
            filtered: [0.; HISTORY / 4],
            measured: [0.; INPUT],
            noise: 45.,
            previous: 0.,
            lag: 0,
        }
    }
}

// Keep eight independent chains to make this reduction vectorizable
// without fast-math. The error in an estimated echo must not change VAD.
#[inline]
fn dot(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    debug_assert_eq!(x.len() % 8, 0);
    let mut sums = [0.; 8];
    for (a, b) in x.chunks_exact(8).zip(y.chunks_exact(8)) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum()
}

fn projection(x: &[f32], y: &[f32]) -> (f32, f32) {
    let xy = dot(x, y);
    let denominator = dot(y, y) + x.len() as f32 * 47. * 47.;
    let scale = xy / denominator;
    (xy * scale, scale)
}

fn folded(samples: &[f32], target: &mut [f32]) {
    for (x, y) in samples.chunks_exact(4).zip(target) {
        *y = (x[0] + x[1] + x[2] + x[3]) * 0.25;
    }
}

fn pitch(x: &[f32]) -> f32 {
    let mut best: f32 = 0.;
    // Candidate periods from 55 to 400 Hz, on the four-times decimated block.
    for i in 10..=72 {
        let n = (x.len() - i) / 8 * 8;
        let a = &x[i..i + n];
        let b = &x[..n];
        let cross = dot(a, b);
        let norm = dot(a, a) + dot(b, b) + 2. * n as f32 * 40. * 40.;
        best = best.max(2. * cross / norm);
    }
    best
}

impl Tracker {
    pub fn push(&mut self, mic: &[i16; BLOCK], rendered: &[i16; BLOCK]) -> &[f32; INPUT] {
        self.reference.copy_within(BLOCK.., 0);
        self.filtered.copy_within(BLOCK / 4.., 0);
        let start = HISTORY - BLOCK;
        let mut x = [0.; BLOCK];
        for i in 0..BLOCK {
            self.reference[start + i] = rendered[i] as f32;
            x[i] = mic[i] as f32;
        }
        folded(&self.reference[start..], &mut self.filtered[start / 4..]);
        let e = dot(&x, &x) + 1.;
        let raw_rms = (e / BLOCK as f32 + 1.).sqrt();
        let mut band = [0.; BLOCK / 4];
        folded(&x, &mut band);
        let band_energy = dot(&band, &band);
        let r = &self.reference[start..];
        let mut ref_level = (dot(r, r) / BLOCK as f32 + 1.).sqrt();
        let mut best = 0.;
        let mut peak = 0;
        let mut scale = 0.;
        let mut prior = 0.;
        if e > BLOCK as f32 * 45. * 45. {
            let history = &self.filtered;
            // Coarse delay has four-sample resolution; evaluate candidate
            // gains with a running denominator rather than one dot per lag.
            let mut power = dot(&history[..band.len()], &history[..band.len()]) as f64;
            let mut coarse = 0;
            let mut merit = 0.;
            for j in 0..=start / 4 {
                let b = dot(&band, &history[j..j + band.len()]);
                let cost = b * b / (power.max(0.) as f32 + band.len() as f32 * 100. * 100.);
                if cost > merit {
                    coarse = j * 4;
                    merit = cost;
                }
                if j < start / 4 {
                    let v = history[j + band.len()] as f64;
                    let w = history[j] as f64;
                    power += v * v - w * w;
                }
            }
            for (center, delta) in [(start - self.lag, 2), (coarse, 5)] {
                for j in center.saturating_sub(delta)..=start.min(center + delta) {
                    let (value, gain) = projection(&x, &self.reference[j..j + BLOCK]);
                    if center == start - self.lag && value > prior {
                        prior = value;
                    }
                    if value > best {
                        best = value;
                        scale = gain;
                        peak = j;
                    }
                }
            }
            if best / e > 0.42 {
                self.lag = start - peak;
            }
        }
        let y = &self.reference[peak..peak + BLOCK];
        if best > 0. {
            ref_level = ref_level.max((dot(y, y) / BLOCK as f32 + 1.).sqrt());
        }
        for i in 0..BLOCK {
            x[i] -= scale.clamp(-1.25, 1.25) * y[i];
        }
        let den = dot(&x, &x) + BLOCK as f32;
        let rms = (den / BLOCK as f32).sqrt();
        folded(&x, &mut band);
        let mut crest = 0f32;
        let mut zc = 0;
        let mut high = 0.;
        let mut deriv = 0.;
        for i in 1..BLOCK {
            crest = crest.max(x[i].abs());
            zc += i32::from(x[i] * x[i - 1] < 0.);
            high += (x[i] - x[i - 1]).powi(2);
            if i > 1 {
                deriv += (x[i] - 2. * x[i - 1] + x[i - 2]).powi(2);
            }
        }
        let corr = |delay: usize| {
            let n = (BLOCK - delay) / 8 * 8;
            dot(&x[..n], &x[delay..delay + n]) / den
        };
        let level = rms.ln();
        self.measured.copy_within(WIDTH.., 0);
        self.measured[INPUT - WIDTH..].copy_from_slice(&[
            raw_rms.ln(),
            level,
            ref_level.ln(),
            level - ref_level.ln(),
            level - self.noise.ln(),
            level - self.previous,
            (best / e).sqrt(),
            (prior / e).sqrt(),
            scale.abs().min(2.),
            (band_energy / e).min(0.26) * 4.,
            4. * dot(&band, &band) / den,
            pitch(&band),
            crest / rms,
            zc as f32 / BLOCK as f32,
            high / den,
            deriv / den,
            corr(2),
            corr(6),
            corr(12),
            corr(20),
            corr(32),
            corr(48),
            corr(96),
            dot(&x[..128], &x[..128]) / den,
            dot(&x[..256], &x[..256]) / den,
            dot(&x[384..], &x[384..]) / den,
        ]);
        self.noise += (rms - self.noise) * if rms < self.noise { 0.18 } else { 0.022 };
        self.previous = level;
        &self.measured
    }
}
