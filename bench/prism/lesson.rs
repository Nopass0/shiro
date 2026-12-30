//! Collect compact examples only from the published training interval.
//! Selector sees compressed observation traces and terminal bits only.
#![allow(dead_code)]
#[path = "../../integrations/prism/src/body.rs"]
mod body;
#[path = "../../integrations/course/src/brain.rs"]
mod brain;
#[path = "../../integrations/prism/src/tutor.rs"]
mod control;
#[path = "../../integrations/prism/src/lesson.rs"]
mod lesson;
#[path = "../../integrations/prism/src/render.rs"]
mod render;
#[path = "../../integrations/prism/src/steer.rs"]
mod steer;
#[path = "../../integrations/prism/src/trial.rs"]
mod trial;
#[path = "../../integrations/course/src/world.rs"]
mod world;
use lesson::{Plan, ARMS};
use std::io::{self, Write};
use steer::Policy;
use trial::{Config, Mode, Rate, Trial};
fn attempt(seed: u32, rolling: bool, plan: Plan) -> Trial {
    let mut t = Trial::new(
        Config {
            seed,
            rolling,
            rate: Rate::Quarter,
        },
        Mode::Learn,
    );
    t.controller.policy = Policy::Coast;
    t.controller.plan = plan;
    while !t.stopped {
        t.step(false)
    }
    t
}
fn terminal(t: &Trial) -> bool {
    t.finish != 0 || (t.tick == trial::TICKS && t.stop == trial::TICKS)
}
fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let dev = match std::env::args().nth(1).as_deref() {
        Some("train") => false,
        Some("dev") => true,
        _ => panic!("expected train or dev"),
    };
    let mut failures = 0;
    let mut incomplete = 0;
    let mut total = 0;
    for seed in if dev {
        941_281..941_361
    } else {
        4_561_811..4_564_011
    } {
        for rolling in [false, true] {
            if !dev && rolling != (seed % 2 == 0) {
                continue;
            }
            total += 1;
            let t = attempt(seed, rolling, Plan::Normal);
            if t.finish != 0 {
                continue;
            }
            if !terminal(&t) || !t.controller.history.complete() {
                incomplete += 1;
                continue;
            }
            let mut results = Vec::with_capacity(ARMS);
            for i in 0..ARMS {
                let r = attempt(seed, rolling, Plan::Retry(i));
                if !terminal(&r) {
                    eprintln!(
                        "Ignoring incomplete seed {seed} retry {i}, stopped at {}",
                        r.tick
                    );
                    break;
                }
                results.push(f32::from(u8::from(r.finish != 0)));
            }
            if results.len() != ARMS {
                incomplete += 1;
                continue;
            }
            failures += 1;
            for v in t.controller.history.values.into_iter().chain(results) {
                out.write_all(&v.to_le_bytes())?;
            }
            out.flush()?;
        }
    }
    eprintln!(
        "{failures} complete lessons from {total} starts, {incomplete} interrupted rows ignored"
    );
    Ok(())
}
