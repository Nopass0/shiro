//! Compare locally generated trajectories against the sealed Java rows.
//! This standalone binary is only used for development. The UI has no file IPC.
#![allow(dead_code)]
#[path = "src/brain.rs"]
mod brain;
#[path = "src/recovery.rs"]
mod recovery;
#[path = "src/trial.rs"]
mod trial;
#[path = "src/world.rs"]
mod world;
use std::io::{self, Write};
use trial::{Config, Driver, Fault, Rate, Status, Trial};

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let start = args[1].parse::<u32>().unwrap();
    let n = args[2].parse::<u32>().unwrap();
    assert!(n <= 96);
    let variants = if args.get(3).map(String::as_str) == Some("stride") {
        [("pace", Driver::Pace), ("stride", Driver::Stride)]
    } else {
        [("gates", Driver::Gates), ("pace", Driver::Pace)]
    };
    let mut stream = io::BufWriter::new(io::stdout().lock());
    writeln!(stream,"seed,start,stream,policy,ticks,finish,gates,contacts,blocked,leaps,turning_leaps,triples,actions,equal,equal_actions,dropped,before,after,stop,disarmed,progress,forward,jump,first,post_frozen")?;
    for seed in start..start + n {
        for (name, rate, fault) in [
            ("20", Rate::Full, Fault::None),
            ("10", Rate::Half, Fault::None),
            ("5", Rate::Quarter, Fault::None),
            ("drop", Rate::Drop, Fault::None),
            ("mixed", Rate::Mixed, Fault::None),
            ("frozen", Rate::Full, Fault::Frozen),
            ("mouse", Rate::Full, Fault::Mouse),
            ("focus", Rate::Full, Fault::Focus),
            ("blank", Rate::Full, Fault::Blank),
            ("clock", Rate::Full, Fault::Clock),
        ] {
            for rolling in [false, true] {
                if !rolling && fault != Fault::None {
                    continue;
                }
                for (policy, mode) in variants {
                    let mut r = Trial::new(Config {
                        seed,
                        mode,
                        rate,
                        rolling,
                        fault,
                    });
                    while r.status == Status::Running {
                        r.step();
                    }
                    let w = &r.world;
                    let v = [
                        r.tick,
                        r.finish,
                        w.gate as u16,
                        w.hits,
                        w.blocked,
                        w.leaps,
                        w.joint,
                        r.triples,
                        r.actions,
                        r.equal,
                        r.equal_actions,
                        r.dropped_count,
                        r.before,
                        r.after,
                        r.stop,
                        r.ticks_without_input,
                    ];
                    write!(stream, "{seed},{},{name},{policy},", u8::from(rolling))?;
                    for i in v {
                        write!(stream, "{i},")?;
                    }
                    writeln!(
                        stream,
                        "{},{},{},{},{}",
                        (w.z / w.map.finish).min(1.),
                        r.forward,
                        r.jumps,
                        r.started,
                        r.post
                    )?;
                }
            }
        }
    }
    stream.flush()
}
