//! Offline development run. The Windows job uses the native rendered pixels.
#![allow(dead_code)]
#[path = "../src/watch/exemplar.rs"]
mod exemplar;
#[path = "../src/watch/trail.rs"]
mod trail;
use trail::*;
fn main() {
    let mut rgb = vec![0u8; W * H * 3];
    let mut good = Vec::new();
    let mut missed = 0;
    let mut errors = 0;
    let mut learn = 0;
    let mut samples = Vec::new();
    let mut wrong = Vec::new();
    for seed in 100..300 {
        let p = Puzzle {
            seed,
            kind: Kind::Find,
        };
        p.draw(&mut rgb, p.page(), false);
        if let Some(ex) = demonstrate(&rgb) {
            let now = std::time::Instant::now();
            match step(&ex, &rgb) {
                Step::Choose([l, t, r, b])
                    if selected((l + r) / 2, (t + b) / 2) == Some(p.goal()) =>
                {
                    good.push(seed)
                }
                Step::Choose(_) => errors += 1,
                _ => {
                    missed += 1;
                    wrong.push(seed);
                }
            };
            samples.push(now.elapsed().as_micros());
        } else {
            learn += 1;
        }
    }
    samples.sort();
    println!(
        "Correct {} missed {missed} wrong {errors} unusable {learn} median {} us p95 {} us",
        good.len(),
        samples[samples.len() / 2],
        samples[samples.len() * 95 / 100]
    );
    println!(
        "First seeds {:?} ; fails {:?} ",
        &good[..good.len().min(10)],
        &wrong[..wrong.len().min(15)]
    );
}
