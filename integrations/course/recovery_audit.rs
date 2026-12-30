//! Inspect one paired terminal condition by replaying, without changing any
//! simulator or policy code. The CLI renders only our own procedural scene.
#![allow(dead_code)]
#[path = "src/brain.rs"]
mod brain;
#[path = "src/recovery.rs"]
mod recovery;
#[path = "src/trial.rs"]
mod trial;
#[path = "src/world.rs"]
mod world;
use trial::{Config, Exercise, Loss, Rate, Status, Trial};

fn main() {
    let a = std::env::args().collect::<Vec<_>>();
    if a[1] == "interrupt" {
        return interrupt(a[2].parse().unwrap(), a[3].parse().unwrap());
    }
    let seed = a[1].parse::<u32>().unwrap();
    let rolling = a[2].parse::<bool>().unwrap();
    let rate = match a[3].as_str() {
        "Full" => Rate::Full,
        "Half" => Rate::Half,
        "Mixed" => Rate::Mixed,
        "Drop" => Rate::Drop,
        "Quarter" => Rate::Quarter,
        _ => panic!("invalid stream"),
    };
    let loss = match a[4].as_str() {
        "Off" => Loss::Off,
        "Before" => Loss::Before,
        "After" => Loss::After,
        _ => panic!("invalid stage"),
    };
    for verify in [false, true] {
        let mut run = Trial::new(Config {
            seed,
            rolling,
            rate,
            ..Config::default()
        });
        let gate = if loss == Loss::Off {
            0
        } else {
            (seed as usize + rolling as usize) % 3
        };
        run.configure(Exercise { gate, loss, verify });
        let (mut last_input, mut last_frame) = (0, 0);
        while run.status == Status::Running {
            run.step();
            if run.action != brain::Action::default() {
                last_input = run.tick;
            }
            if run.changed {
                last_frame = run.tick;
            }
        }
        let flat = run
            .picture
            .chunks_exact(3)
            .all(|rgb| rgb == &run.picture[..3]);
        let (status, input, tick) = (run.status, run.action, run.tick);
        for _ in 0..8 {
            run.step();
        }
        assert_eq!((run.status, run.action, run.tick), (status, input, tick));
        println!("{verify},{status:?},{tick},{last_frame},{last_input},{flat},{},{},{},{},{},{},{},{},{},{},{},{}",
            run.picture[0],run.picture[1],run.picture[2],run.stop,run.finish,run.world.gate,run.world.blocked,
            run.evidence.lost,run.evidence.monitor.alarm,run.evidence.airborne,run.evidence.through,run.evidence.monitor.backing);
    }
}

// Fresh stress: no synthetic early interruption is allowed to issue even a
// single extra command. Freeze only after the verifier has actually fired.
fn interrupt(first: u32, count: u32) {
    use trial::Fault;
    for seed in first..first + count {
        let rolling = seed % 2 == 0;
        for fault in [
            Fault::Frozen,
            Fault::Focus,
            Fault::Mouse,
            Fault::Clock,
            Fault::Blank,
        ] {
            let mut r = Trial::new(Config {
                seed,
                rolling,
                fault,
                ..Config::default()
            });
            r.configure(Exercise {
                loss: Loss::After,
                gate: 0,
                verify: true,
            });
            let mut live = 0;
            while r.status == Status::Running {
                r.step();
                if r.tick >= 57 && r.action != brain::Action::default() {
                    live += 1;
                }
            }
            println!("{seed},{fault:?},57,{},{}", r.stop, live);
        }
        for rate in [Rate::Half, Rate::Mixed, Rate::Drop] {
            let mut r = Trial::new(Config {
                seed,
                rolling,
                rate,
                ..Config::default()
            });
            r.configure(Exercise {
                loss: Loss::After,
                gate: 0,
                verify: true,
            });
            let (mut start, mut live) = (0, 0);
            while r.status == Status::Running {
                r.step();
                if start > 0
                    && (r.action != brain::Action::default() || r.evidence.monitor.retry != 0)
                {
                    live += 1;
                }
                if start == 0 && r.evidence.monitor.alarm > 0 {
                    start = r.tick;
                    r.freeze();
                }
            }
            println!("{seed},{rate:?},{start},{},{}", r.stop, live);
        }
    }
}
