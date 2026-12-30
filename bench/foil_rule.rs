//! Bounded C API for independently timing the deployed function on raw RGB.
#![allow(dead_code)]
#[path = "../src/watch/exemplar.rs"]
mod exemplar;
#[path = "../src/watch/foil.rs"]
mod foil;
#[path = "../src/watch/foil_rule.rs"]
mod foil_rule;
use exemplar::{Decision, Example, View};

unsafe fn view<'a>(a: *const u8, w: usize, h: usize) -> Option<View<'a>> {
    if a.is_null() || w == 0 || h == 0 || w > 3840 || h > 3840 {
        return None;
    }
    View::new(std::slice::from_raw_parts(a, w * h * 3), w, h)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compare(
    a: *const u8,
    w: usize,
    h: usize,
    b: *const u8,
    bw: usize,
    bh: usize,
    cost: *mut f64,
    out: *mut [u32; 5],
    reverse: bool,
) -> i32 {
    if cost.is_null() || out.is_null() {
        return -1;
    }
    let (Some(src), Some(frame)) = (view(a, w, h), view(b, bw, bh)) else {
        return -2;
    };
    let Some(e) = Example::learn(&src, [0, 0, w, h]) else {
        return 0;
    };
    let full = [0, 0, bw, bh];
    for j in 0..2 {
        let run = if reverse { 1 - j } else { j };
        let start = std::time::Instant::now();
        let action = if run == 0 {
            e.search(&frame, full)
        } else {
            foil_rule::search(&e, &frame, full)
        };
        *cost.add(run) = start.elapsed().as_secs_f64() * 1e3;
        let (id, area) = match action {
            Decision::Precise(r) => (1, r),
            Decision::Similar(r) => (2, r),
            Decision::Ambiguous => (3, [0; 4]),
            Decision::Unknown => (0, [0; 4]),
            Decision::Limit => (4, [0; 4]),
        };
        *out.add(run) = [
            id,
            area[0] as u32,
            area[1] as u32,
            area[2] as u32,
            area[3] as u32,
        ];
    }
    1
}
