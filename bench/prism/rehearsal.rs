//! Offline generation of control alternatives. No input file or external process.
//! The simulator can inspect map coordinates here, only in the learning split.
#![allow(dead_code)]
#[path = "../../integrations/prism/src/body.rs"]
mod body;
#[path = "../../integrations/course/src/brain.rs"]
mod brain;
#[path = "../../integrations/prism/src/control.rs"]
mod control;
#[path = "../../integrations/prism/src/render.rs"]
mod render;
#[path = "../../integrations/prism/src/steer.rs"]
mod steer;
#[path = "../../integrations/prism/src/trial.rs"]
mod trial;
#[path = "../../integrations/course/src/world.rs"]
mod world;

use body::Body;
use brain::Action;
use std::io::{self, BufWriter, Write};
use trial::{Config, Mode, Rate, Trial, TICKS};
use world::{World, FWD, JUMP, LEFT, RIGHT, RUN};

#[derive(Default, Clone, Copy)]
struct Contact {
    last: u16,
    held: bool,
}
impl Contact {
    fn apply(&mut self, body: &Body, t: u16, action: &mut Action) {
        if action.keys & JUMP == 0 {
            self.held = false;
        } else if !self.held && body.support && t - self.last >= 9 {
            self.held = true;
            self.last = t;
        }
        if !self.held {
            action.keys &= !JUMP;
        }
    }
}

// The original Body deliberately has no public setter or Clone. Restore a
// branch by replaying the exact completed controls from the start.
struct Teacher {
    start: World,
    rolling: bool,
    moves: Vec<(u8, f32, f32)>,
}
impl Teacher {
    fn run(&self, live: &Trial, mut contact: Contact, first: Action) -> f32 {
        assert!((2_181_000..2_182_000).contains(&live.cfg.seed));
        let mut w = self.start.clone();
        let mut body = Body::new(&w, self.rolling);
        for &(keys, yaw, turn) in &self.moves {
            body.step(&mut w, keys, yaw, turn);
        }
        assert_eq!((live.world.x, live.world.y, live.world.z), (w.x, w.y, w.z));
        let wall = live.world.map.gates.iter().find(|g| g.z + 0.35 > w.z);
        let mut facing = live.yaw;
        let (mut max_harm, mut total_harm) = (0f64, 0.);
        for dt in 0..20.min(TICKS + 1 - live.tick) {
            let mut a = Action::default();
            if dt == 0 {
                a = first;
            } else if dt % 4 == 0 && live.tick + dt < TICKS {
                a.keys = FWD | RUN | JUMP;
                let gate = w.map.gates.iter().find(|g| g.z + 0.45 > w.z);
                let ideal = gate.map_or(0., |g| {
                    (g.x - w.x)
                        .atan2((g.z + 0.35 - w.z).max(1.6))
                        .to_degrees()
                        .clamp(-31., 31.)
                });
                a.yaw = (ideal as f32 - facing).clamp(-10., 10.);
            }
            contact.apply(&body, live.tick + dt, &mut a);
            let old = facing;
            facing += a.yaw;
            body.step(&mut w, a.keys, facing, facing - old);
            if let Some(g) = wall {
                let dist = (g.z + 0.55 - w.z).abs();
                let margin = (1.12 + dist * 0.17).min(2.1);
                let harm =
                    ((g.x - w.x).abs() - margin).max(0.) * (2.0 - f64::min(1.75, dist * 0.4));
                total_harm += harm;
                max_harm = f64::max(max_harm, harm);
            }
        }
        (w.z - live.world.z
            - f64::from(w.blocked - live.world.blocked) * 0.055
            - max_harm
            - total_harm * 0.08) as f32
    }
    fn label(&self, live: &Trial, contact: Contact, a: Action) -> [f32; 8] {
        let mut scores = [0.; 8];
        for i in 0..8 {
            scores[i] = if i % 2 == 1 && a.keys & (LEFT | RIGHT) == 0 {
                scores[i - 1]
            } else {
                self.run(live, contact, steer::branch(a, i))
            };
        }
        scores
    }
}

fn teach<W: Write>(cfg: Config, sink: &mut W) -> io::Result<()> {
    let mut m = Trial::new(cfg, Mode::Learn);
    let mut teacher = Teacher {
        start: m.world.clone(),
        rolling: cfg.rolling,
        moves: Vec::new(),
    };
    let mut memory = steer::View::default();
    let mut contact = Contact::default();
    let mut rng = u64::from(cfg.seed) * 17942653 + 7;
    while m.tick < TICKS {
        m.tick += 1;
        let t = m.tick;
        if t % 4 == 1 {
            render::draw(&m.world, &mut m.camera, m.pitch, m.yaw);
        }
        let Some(mut a) = m.controller.see(&m.camera, t, Mode::Learn) else {
            break;
        };
        if a.keys != 0 {
            if let Some(x) = memory.inputs(&m.camera, t, a) {
                let scores = teacher.label(&m, contact, a);
                for value in x.iter().chain(&scores) {
                    sink.write_all(&value.to_le_bytes())?;
                }
                let mut best = 0;
                for i in 1..8 {
                    if scores[i] > scores[best] {
                        best = i;
                    }
                }
                // On-policy, baseline and exploratory states, deterministic RNG.
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let which = match (rng >> 32) % 10 {
                    0 => ((rng >> 48) % 8) as usize,
                    1 | 2 => 1,
                    3 => 0,
                    _ => best,
                };
                a = steer::branch(a, which);
            }
            memory.keep(a);
        }
        contact.apply(&m.body, t, &mut a);
        let yaw = m.yaw;
        m.yaw += a.yaw.clamp(-14., 14.);
        m.pitch = (m.pitch + a.pitch.clamp(-9., 9.)).clamp(-90., 90.);
        m.body.step(&mut m.world, a.keys, m.yaw, m.yaw - yaw);
        teacher.moves.push((a.keys, m.yaw, m.yaw - yaw));
        if m.world.z >= m.world.map.finish {
            break;
        }
    }
    Ok(())
}
fn main() -> io::Result<()> {
    let n: u32 = std::env::args().nth(1).unwrap().parse().unwrap();
    assert!((1..=1000).contains(&n));
    let mut sink = BufWriter::new(io::stdout().lock());
    for seed in 2_181_000..2_181_000 + n {
        teach(
            Config {
                seed,
                rate: Rate::Quarter,
                rolling: seed % 2 == 0,
            },
            &mut sink,
        )?;
    }
    sink.flush()
}
