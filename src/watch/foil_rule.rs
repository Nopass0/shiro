//! Re-rank a bounded shortlist. This is a display-only suggestion.
use super::{
    exemplar::{
        decide, features, landmarks_with, same_region, score, BoxPx, Decision, Exact, Example,
        View, WEIGHTS,
    },
    foil::{extended, Spread, GAPS, WIDE},
};
use std::cmp::Ordering;

const USED: usize = WIDE - 5;
const BYTES: &[u8] = include_bytes!("../../models/foil.bin");
const HIDDEN: usize = (BYTES.len() / 4 - 1) / (USED + 2);
const PARAMETERS: usize = HIDDEN * (USED + 2) + 1;
const _: () = assert!(HIDDEN > 0 && HIDDEN <= 32 && BYTES.len() == PARAMETERS * 4);
const fn coefficients() -> [f32; PARAMETERS] {
    let mut z = [0.; PARAMETERS];
    let mut i = 0;
    while i < PARAMETERS {
        let k = i * 4;
        z[i] = f32::from_le_bytes([BYTES[k], BYTES[k + 1], BYTES[k + 2], BYTES[k + 3]]);
        i += 1;
    }
    z
}
const COEF: [f32; PARAMETERS] = coefficients();
const K: usize = 12;
const WIDER: bool = true;
const FLOOR: f32 = 0.;
const RIVAL: f32 = -4.;

pub fn logit(features: &[f32; WIDE]) -> f32 {
    let mut h = [0.; HIDDEN];
    for (row, &x) in features[..17].iter().chain(&features[22..]).enumerate() {
        for (j, t) in h.iter_mut().enumerate() {
            *t += x * COEF[row * HIDDEN + j];
        }
    }
    let mut z = 0.;
    for (i, t) in h.iter().enumerate() {
        z += (t + COEF[USED * HIDDEN + i]).max(0.) * COEF[(USED + 1) * HIDDEN + i];
    }
    z + COEF[PARAMETERS - 1]
}

// Only the winner and up to 12 non-overlapping alternatives relative to it
// require the additional spatial transform. Never sort a whole frame.
pub fn rerank<F: Fn(usize) -> f32>(exact: Exact, items: &[(BoxPx, f32)], network: F) -> Decision {
    let prior = decide(exact, items);
    if matches!(prior, Decision::Limit)
        || items.is_empty()
        || matches!(exact, Exact::Multiple | Exact::Incomplete)
    {
        return prior;
    }
    let mut best = 0;
    for i in 1..items.len() {
        if items[i].1 > items[best].1 {
            best = i;
        }
    }
    let (winner, top) = items[best];
    let zone = match exact {
        Exact::One(r) if WIDER && top >= WEIGHTS[33] && same_region(winner, r) => r,
        Exact::One(r) if matches!(prior, Decision::Precise(_)) => r,
        Exact::No if matches!(prior, Decision::Similar(_)) => winner,
        _ => return prior,
    };
    let mut rivals = [0usize; K];
    let mut count = 0;
    for (i, &(b, z)) in items.iter().enumerate() {
        if same_region(zone, b) {
            continue;
        }
        let pos = rivals[..count].partition_point(|j| items[*j].1 >= z);
        if pos < K {
            let end = count.min(K - 1);
            rivals.copy_within(pos..end, pos + 1);
            rivals[pos] = i;
            count = (count + 1).min(K);
        }
    }
    let proposal = if WIDER && matches!(exact, Exact::One(_)) {
        let strongest = items
            .iter()
            .filter(|(b, _)| !same_region(winner, *b))
            .map(|(_, z)| *z)
            .fold(f32::NEG_INFINITY, f32::max);
        if top - strongest < 0.12 {
            return Decision::Ambiguous;
        }
        Decision::Precise(zone)
    } else {
        prior
    };
    if matches!(proposal, Decision::Similar(_))
        && !matches!(
            network(best).partial_cmp(&FLOOR),
            Some(Ordering::Greater | Ordering::Equal)
        )
    {
        return Decision::Unknown;
    }
    for &idx in &rivals[..count] {
        if network(idx).partial_cmp(&RIVAL) != Some(Ordering::Less) {
            return Decision::Ambiguous;
        }
    }
    proposal
}

pub fn search(ex: &Example, v: &View, client: BoxPx) -> Decision {
    let exact = ex.exact(v, client);
    match exact {
        Exact::Multiple => return Decision::Ambiguous,
        Exact::Incomplete => return Decision::Limit,
        _ => (),
    }
    let Some(options) = landmarks_with(v, client, &ex.mark, GAPS) else {
        return Decision::Limit;
    };
    let values: Vec<_> = options
        .iter()
        .map(|it| (it.bounds, score(&features(&ex.mark, it))))
        .collect();
    let src = Spread::from(&ex.mark);
    rerank(exact, &values, |j| {
        logit(&extended(&ex.mark, &src, &options[j]))
    })
}
