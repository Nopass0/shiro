//! Offline adapter for the same bounded search used by the client.
#![allow(dead_code)]
#[path = "../src/watch/exemplar.rs"]
mod exemplar;
use exemplar::*;
#[cfg(foil)]
#[path = "../src/watch/foil.rs"]
mod foil;
#[cfg(foil)]
const BUFFER: usize = foil::WIDE;
#[cfg(not(foil))]
const BUFFER: usize = FEATURES;
type External = [u32; 4];
unsafe fn input<'a>(a: *const u8, w: u32, h: u32) -> Option<View<'a>> {
    let (w, h) = (w as usize, h as usize);
    if w > 3840 || h > 3840 || a.is_null() {
        return None;
    }
    View::new(std::slice::from_raw_parts(a, w * h * 3), w, h)
}
const MAX: usize = 8192;
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sample(
    a: *const u8,
    w: u32,
    h: u32,
    b: *const u8,
    bw: u32,
    bh: u32,
    exact: *mut External,
    areas: *mut External,
    samples: *mut [f32; BUFFER],
    cost: *mut f64,
) -> i32 {
    let Some(p) = input(a, w, h) else {
        return -1;
    };
    let Some(v) = input(b, bw, bh) else {
        return -1;
    };
    let Some(ex) = Example::learn(&p, [0, 0, w as usize, h as usize]) else {
        return -2;
    };
    let client = [0, 0, bw as usize, bh as usize];
    let now = std::time::Instant::now();
    *exact = match ex.exact(&v, client) {
        Exact::No => [0; 4],
        Exact::One(r) => r.map(|n| n as u32),
        Exact::Multiple => [u32::MAX; 4],
        Exact::Incomplete => [u32::MAX - 1; 4],
    };
    *cost = now.elapsed().as_secs_f64() * 1e3;
    let then = std::time::Instant::now();
    #[cfg(foil)]
    let candidates = landmarks_with(&v, client, &ex.mark, foil::GAPS);
    #[cfg(not(foil))]
    let candidates = landmarks(&v, client, &ex.mark);
    let Some(options) = candidates else {
        return -3;
    };
    if options.len() > MAX {
        return -4;
    }
    #[cfg(foil)]
    let source = foil::Spread::from(&ex.mark);
    for (i, o) in options.iter().enumerate() {
        *areas.add(i) = o.bounds.map(|p| p as u32);
        #[cfg(not(foil))]
        {
            *samples.add(i) = features(&ex.mark, o);
        }
        #[cfg(foil)]
        {
            *samples.add(i) = foil::extended(&ex.mark, &source, o);
        }
    }
    *cost.add(1) = then.elapsed().as_secs_f64() * 1e3;
    options.len() as i32
}

// Re-score the extracted features and compare the exact deployable Rust rule
// against a separate vectorized Python implementation for every group.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn replay(
    n: usize,
    exact: *const External,
    areas: *const External,
    samples: *const [f32; FEATURES],
    logits: *mut f32,
    result: *mut External,
) -> i32 {
    if n > MAX {
        return -4;
    }
    let edge = match (*exact)[2] {
        0 => Exact::No,
        u32::MAX => Exact::Multiple,
        other if other > 99999 => Exact::Incomplete,
        _ => Exact::One((*exact).map(|z| z as usize)),
    };
    let mut choices = Vec::with_capacity(n);
    for i in 0..n {
        let z = score(&*samples.add(i));
        *logits.add(i) = z;
        choices.push(((*areas.add(i)).map(|p| p as usize), z));
    }
    *result = [0; 4];
    match decide(edge, &choices) {
        Decision::Precise(b) => {
            *result = b.map(|p| p as u32);
            1
        }
        Decision::Similar(b) => {
            *result = b.map(|p| p as u32);
            2
        }
        Decision::Ambiguous => 3,
        Decision::Unknown => 0,
        Decision::Limit => 4,
    }
}
