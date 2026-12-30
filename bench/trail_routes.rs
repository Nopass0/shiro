//! CPU-only controlled geometry. No GDI, clicks or sleeping in this timer.
#![allow(dead_code)]
#[path = "../src/watch/exemplar.rs"]
mod exemplar;
#[path = "../src/watch/trail.rs"]
mod trail;
use std::time::Instant;
use trail::*;
fn main() {
    let mut rgb = vec![255; W * H * 3];
    let mut timing = vec![];
    let mut pages = 0;
    let mut wrong = 0;
    let mut refuse = 0;
    for (i, kind) in [Kind::Find, Kind::Missing, Kind::Twins, Kind::Stale]
        .into_iter()
        .enumerate()
    {
        let mut success = 0;
        let mut moved = 0;
        let mut bad = Vec::new();
        for seed in 78000 + 300 * i as u32..78300 + 300 * i as u32 {
            let p = Puzzle { seed, kind };
            p.draw(&mut rgb, 0, false);
            let Some(ex) = demonstrate(&rgb) else {
                refuse += 1;
                continue;
            };
            let mut shifted = false;
            let mut page = 0;
            let ok = loop {
                p.draw(&mut rgb, page, shifted);
                pages += 1;
                let now = Instant::now();
                let action = step(&ex, &rgb);
                timing.push(now.elapsed().as_micros());
                match action {
                    Step::Next if page + 1 < STEPS => page += 1,
                    Step::Next => break kind == Kind::Missing,
                    Step::Stop => break kind == Kind::Twins && page == p.page(),
                    Step::Choose([l, t, r, b]) => {
                        let mut verify = rgb.clone();
                        if !shifted && kind == Kind::Stale {
                            shifted = true;
                            p.draw(&mut verify, page, true);
                        }
                        if !unchanged(&rgb, &verify) {
                            moved += 1;
                            continue;
                        }
                        let correct = matches!(kind, Kind::Find | Kind::Stale)
                            && page == p.page()
                            && selected((l + r) / 2, (t + b) / 2) == Some(p.seat(shifted));
                        wrong += (!correct) as usize;
                        break correct;
                    }
                }
            };
            if ok {
                success += 1
            } else {
                bad.push(seed)
            }
        }
        println!("{kind:?} {success}/300, {moved} changed frames, failures {bad:?}");
    }
    timing.sort_unstable();
    println!(
        "{pages} steps, {wrong} wrong, {refuse} unavailable, median {} us, p95 {} us",
        timing[timing.len() / 2],
        timing[timing.len() * 95 / 100]
    );
}
