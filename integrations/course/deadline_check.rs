//! Compare the original per-frame guard with the deadline in the window loop.
//! Simulation only. A frozen input, intentionally, can never refresh the timer.
#![allow(dead_code)]
#[path = "src/brain.rs"]
mod brain;
#[path = "src/deadline.rs"]
mod deadline;
#[path = "src/recovery.rs"]
mod recovery;
#[path = "src/trial.rs"]
mod trial;
#[path = "src/world.rs"]
mod world;

use deadline::Deadline;
use trial::{Config, Exercise, Loss, Rate, Status, Trial};

fn main() {
    let a = std::env::args().collect::<Vec<_>>();
    let first = a[1].parse::<u32>().unwrap();
    let count = a[2].parse::<u32>().unwrap();
    assert!((1..=96).contains(&count));
    println!("seed,rate,experiment,trigger,old_stop,new_stop,bad_input,healthy_mismatch");
    for seed in first..first + count {
        for rate in [
            Rate::Full,
            Rate::Half,
            Rate::Mixed,
            Rate::Drop,
            Rate::Quarter,
        ] {
            for event in ["alarm", "rolling", "healthy"] {
                if event == "alarm" && matches!(rate, Rate::Full | Rate::Quarter) {
                    continue;
                }
                let mut old = Trial::new(Config {
                    seed,
                    rolling: seed % 2 == 0,
                    rate,
                    ..Config::default()
                });
                let mut new = Trial::new(old.cfg);
                for r in [&mut old, &mut new] {
                    r.configure(Exercise {
                        loss: if event == "alarm" {
                            Loss::After
                        } else {
                            Loss::Off
                        },
                        gate: 0,
                        verify: true,
                    });
                }
                let mut deadline = Deadline::default();
                let (mut when, mut last, mut stale, mut divergence) = (0, 0, 0, 0);
                while old.status == Status::Running || new.status == Status::Running {
                    old.step();
                    deadline.advance(&mut new);
                    if when > 0 {
                        if new.action != brain::Action::default()
                            || new.evidence.monitor.retry != 0
                            || old.action != brain::Action::default()
                        {
                            stale += 1;
                        }
                    } else {
                        if new.changed {
                            last = new.tick;
                        }
                        if old.action != new.action
                            || old.status != new.status
                            || old.picture != new.picture
                        {
                            divergence += 1;
                        }
                        if (event == "alarm" && old.evidence.monitor.alarm > 0)
                            || (event == "rolling" && old.tick == 33 + (seed % 17) as u16)
                        {
                            when = last;
                            old.freeze();
                            new.freeze();
                        }
                    }
                }
                println!(
                    "{seed},{rate:?},{event},{when},{},{},{stale},{divergence}",
                    old.stop, new.stop
                );
            }
        }
    }
}
