//! Evidence for a short answer in the first retrieved passage. Only the
//! passage, query and scores of current alternatives are available at inference.
use super::rank::{tokenize, Match, Question, DIM};
pub const D: usize = DIM + 24;
pub type Vector = [f32; D];

pub fn features(
    q: &Question,
    item: &Match,
    rivals: impl Iterator<Item = f32>,
    excerpt: &str,
    sentence: f32,
    candidate: f32,
) -> Vector {
    let mut f = [0f32; D];
    f[..DIM].copy_from_slice(&item.features);
    let z = item.score;
    let mut gap = 16f32;
    let mut other = 0f32;
    let mut near = 0;
    let mut k = 0;
    for v in rivals {
        let d = (z - v).max(0.);
        gap = gap.min(d);
        other += (-d).exp();
        near += (d < 1.5) as u32;
        k += 1;
    }
    let mut words = Vec::new();
    tokenize(excerpt, &mut words);
    let local = q.score(&words).map(|r| r.features).unwrap_or_default();
    let prob = 1. / (1. + other);
    let log_conf = |v: f32| (-(1. - v).clamp(1e-6, 1.).ln() / 10.).min(1.);
    let doc = &item.features;
    f[DIM..].copy_from_slice(&[
        z.clamp(-20., 20.) * 0.1,
        gap * 0.25,
        prob,
        log_conf(prob),
        1. / (near + 1) as f32,
        (k as f32 + 1.).ln() * 0.25,
        (k == 0) as u8 as f32,
        sentence,
        log_conf(sentence),
        candidate,
        log_conf(candidate),
        sentence * candidate * prob,
        doc[1] * prob,
        doc[1] * doc[28],
        local[1],
        local[2],
        local[3],
        local[4],
        local[7],
        local[9],
        local[10],
        local[11],
        local[15],
        local[28],
    ]);
    f
}

pub const H: usize = 8;
pub const N: usize = D * H + 2 * H + 1;
pub const CUT: f32 = 0.74;

pub fn probability(f: &Vector) -> f32 {
    const MODEL: &[u8; N * 4] = include_bytes!("../../models/reader-judge.bin");
    static CACHE: std::sync::OnceLock<[f32; N]> = std::sync::OnceLock::new();
    let w = CACHE.get_or_init(|| {
        std::array::from_fn(|i| f32::from_le_bytes(MODEL[i * 4..4 * i + 4].try_into().unwrap()))
    });
    let mut y = w[N - 1];
    for i in 0..H {
        let mut z = w[D * H + i];
        for (x, p) in f.iter().zip(&w[i * D..i * D + D]) {
            z += x * p;
        }
        y += w[D * H + H + i] * z.tanh();
    }
    1. / (1. + (-y).exp())
}
