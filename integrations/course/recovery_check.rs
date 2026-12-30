//! Research-only CLI. Sample matched interventions for training and run the
//! simulator closed loop on disjoint scenes. No file or OS input APIs.
#![allow(dead_code)]
#[path = "src/brain.rs"]
mod brain;
#[path = "src/recovery.rs"]
mod recovery;
#[path = "src/trial.rs"]
mod trial;
#[path = "src/world.rs"]
mod world;
use std::io::{self, Read, Write};
use trial::{Config, Exercise, Loss, Rate, Status, Trial};
use world::{BACK, FRAME, HEIGHT, JUMP, RADIUS, WIDTH};

fn collect(out: &mut impl Write) -> io::Result<()> {
    let mut image = vec![0u8; FRAME];
    for seed in 21551..21691 {
        for rate in [Rate::Half, Rate::Full, Rate::Mixed, Rate::Quarter] {
            let mut run = Trial::new(Config {
                seed,
                rate,
                rolling: seed % 2 == 1,
                ..Config::default()
            });
            while run.status == Status::Running {
                let prev = run.world.clone();
                run.step();
                if !run.changed || run.action.keys & JUMP == 0 || !prev.grounded() || prev.gate >= 3
                {
                    continue;
                }
                let keys = run.action.keys;
                let dist = prev.map.gates[prev.gate].z - prev.z - RADIUS;
                // Counterfactual twins share pre-frame, camera and other keys.
                for missed in [false, true] {
                    let mut sim = prev.clone();
                    sim.step(
                        if missed { keys & !JUMP } else { keys },
                        run.yaw,
                        run.action.yaw,
                    );
                    for gap in 1..=4 {
                        sim.draw(&mut image, WIDTH, HEIGHT, run.pitch, run.yaw);
                        let x = recovery::features(&run.picture, &image, run.action, gap);
                        let meta = [
                            seed as f32,
                            rate as u8 as f32,
                            run.tick as f32,
                            missed as u8 as f32,
                            dist as f32,
                            sim.y as f32,
                            gap as f32,
                        ];
                        for v in meta.iter().chain(x.iter()) {
                            out.write_all(&v.to_le_bytes())?;
                        }
                        sim.step(0, run.yaw, 0.);
                    }
                }
            }
        }
    }
    Ok(())
}

fn parity(out: &mut impl Write) -> io::Result<()> {
    let monitor = recovery::Monitor::new();
    let mut data = Vec::new();
    std::io::Read::read_to_end(
        &mut io::stdin().take((recovery::DIM * 4 * 60_000) as u64),
        &mut data,
    )?;
    assert_eq!(data.len() % (recovery::DIM * 4), 0);
    for bytes in data.chunks_exact(recovery::DIM * 4) {
        let mut x = [0f32; recovery::DIM];
        for (d, b) in x.iter_mut().zip(bytes.chunks_exact(4)) {
            *d = f32::from_le_bytes(b.try_into().unwrap());
        }
        for p in monitor.predict(x) {
            out.write_all(&p.to_le_bytes())?;
        }
    }
    Ok(())
}

fn digest(h: u64, a: brain::Action) -> u64 {
    [a.keys as u32, a.pitch.to_bits(), a.yaw.to_bits()]
        .into_iter()
        .fold(h, |s, v| (s ^ v as u64).wrapping_mul(1099511628211))
}

fn simulate(out: &mut impl Write, first: u32, count: u32, every: bool) -> io::Result<()> {
    writeln!(out,"seed,rolling,rate,loss,gate,verify,lost,airborne,through,contact_ticks,finish,gates,hits,blocked,leaps,ticks,actions,triples,equal,omitted,stale,stopped,probes,alarm,backing,retry,changed,signature,reaction_ms,observed_ms")?;
    for seed in first..first + count {
        for rolling in [false, true] {
            for rate in [
                Rate::Full,
                Rate::Half,
                Rate::Mixed,
                Rate::Drop,
                Rate::Quarter,
            ] {
                for loss in [Loss::Off, Loss::Before, Loss::After] {
                    let start = if every || loss == Loss::Off {
                        0
                    } else {
                        (seed as usize + rolling as usize) % 3
                    };
                    let end = if every && loss != Loss::Off {
                        3
                    } else {
                        start + 1
                    };
                    for gate in start..end {
                        // Counterbalance the hot and cold order of paired runs.
                        let order = (seed as usize + gate + rolling as usize) % 2 == 0;
                        for verify in [order, !order] {
                            let mut r = Trial::new(Config {
                                seed,
                                rate,
                                rolling,
                                ..Config::default()
                            });
                            r.configure(Exercise { gate, loss, verify });
                            let mut signature = 14695981039346656037;
                            let (mut stale, mut back) = (0, 0);
                            let (mut fresh, mut probe) = (Vec::new(), Vec::new());
                            while r.status == Status::Running {
                                let n = r.evidence.monitor.probes;
                                r.step();
                                if !r.changed && r.action != brain::Action::default() {
                                    stale += 1;
                                }
                                if r.changed && r.stop == 0 {
                                    fresh.push(r.inference_ns);
                                }
                                if n != r.evidence.monitor.probes {
                                    probe.push(r.inference_ns);
                                }
                                if r.action.keys & BACK != 0 {
                                    back += 1;
                                }
                                signature = digest(signature, r.action);
                            }
                            let ev = r.evidence;
                            let m = ev.monitor;
                            assert_eq!(back, m.backing);
                            let ms = |v: &Vec<u64>| {
                                v.iter()
                                    .map(|ns| format!("{:.6}", *ns as f64 / 1e6))
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            };
                            writeln!(out,"{seed},{rolling},{rate:?},{loss:?},{gate},{verify},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{stale},{},{},{},{},{},{},{signature:016x},{},{}",
                                ev.lost,ev.airborne,ev.through,ev.blocked,r.finish,r.world.gate,r.world.hits,r.world.blocked,r.world.leaps,r.tick,r.actions,r.triples,r.equal,r.dropped_count,
                                r.stop,m.probes,m.alarm,m.backing,m.retry,m.changed,ms(&fresh),ms(&probe))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let args = std::env::args().collect::<Vec<_>>();
    match args[1].as_str() {
        "collect" => collect(&mut out)?,
        "parity" => parity(&mut out)?,
        "all" | "sample" => {
            let first: u32 = args[2].parse().unwrap();
            let count: u32 = args[3].parse().unwrap();
            assert!((1..=128).contains(&count) && (1..=99999).contains(&first));
            simulate(&mut out, first, count, args[1] == "all")?;
        }
        _ => panic!("collect, parity, sample or all"),
    }
    out.flush()
}
