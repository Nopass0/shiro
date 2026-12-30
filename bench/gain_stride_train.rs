//! Training-only dynamics and labels. Ground truth never enters Memory.
#![allow(dead_code)]
#[path = "gain_stride_brain.rs"]
mod brain;
#[path = "../src/voxel/optical.rs"]
mod gain_sensor;
#[path = "../src/voxel/motion.rs"]
mod motion;
#[path = "../src/voxel/render.rs"]
mod render;
#[path = "../src/voxel/scene.rs"]
mod scene;
#[path = "../src/voxel/slalom.rs"]
mod slalom;
use scene::Rng;
use slalom::{
    brain::{Driver, Head},
    cadence::{Cadence, VisualClock},
    lag::Pending,
    track::{State, Track, DT},
};
use std::{
    fs::File,
    io::{BufWriter, Write},
};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 4, "FIRST COUNT CSV");
    let first = args[1].parse::<u32>().unwrap();
    let n = args[2].parse::<u32>().unwrap();
    assert!((1..=8192).contains(&n));
    let mut out = BufWriter::new(File::create_new(&args[3]).unwrap());
    let mut frame = render::Frame::new();
    let mut pilot = Driver::default();
    let head = Head::read(include_bytes!("../models/slalom_cadence.bin")).unwrap();
    let mut count = 0;
    for i in 0..n {
        let seed = first + i;
        let mut random = Rng(seed ^ 0x34b0_fe82);
        let mut t = Track::new(seed, random.pick(2) as usize, true);
        t.late = true;
        // Densify positive training opportunities only. Held-out routes use
        // their exact original six gate pairs and natural obstacle rate.
        for gate in &mut t.route {
            for bar in &mut gate.hurdle {
                if *bar == 0. && random.pick(4) != 0 {
                    *bar = random.range(0.47, 0.68);
                }
            }
        }
        let start = 3 + random.pick(23);
        let end = 128 + random.pick(144);
        let shift = 23 + random.pick(129);
        let gain = [1., 0.5, 2.][random.pick(3) as usize];
        let delay = [0, 2, 2, 0, 1][random.pick(5) as usize];
        let mut mem = brain::Memory::default();
        let mut cadence = Cadence::default();
        let mut clock = VisualClock::default();
        let mut queue = Pending::default();
        let mut sensor = gain_sensor::Sensor::new();
        let mut mark = None;
        let mut wait = 0;
        pilot.reset();
        while t.state == State::Running && t.ticks < end && t.faults == 0 {
            if t.ticks == shift {
                t.scale *= gain;
            }
            let before = t.done;
            let fresh = clock.next(pilot.out[7], 6);
            if fresh {
                t.paint(&mut frame);
                let _ = sensor.observe(&frame.rgb);
            }
            let raw = cadence.decide(
                &mut pilot,
                &head,
                fresh.then_some(&frame.rgb),
                t.goal,
                &mut queue,
                delay,
            );
            let mut out_key = sensor.apply(raw);
            let x = mem.encode(&pilot, out_key, delay, fresh, sensor.scale());
            if t.ticks >= start {
                out_key.mask &= !32;
            }
            if let Some((tick, _)) = mark {
                if t.ticks < tick + wait {
                    out_key.mask &= !16;
                }
                if t.ticks == tick + wait {
                    out_key.mask |= 16;
                }
            } else if raw.mask & 16 != 0 && mem.blocked >= 3 && t.grounded() {
                // Interventions change when the avatar takes off. Estimate
                // the time to the plane from the resulting actual trajectory.
                wait = 2 + random.pick(5);
                mark = Some((t.ticks, x));
                out_key.mask &= !16;
            }
            mem.record(raw, out_key);
            let z = t.cam.eye.z;
            t.step(out_key);
            if t.done > before || t.state == State::WrongGate || t.faults > 0 {
                if let Some((tick, x)) = mark.take() {
                    let part = if t.faults > 0 {
                        1.
                    } else {
                        ((t.route[before].z - z) / (t.speed.z * DT)).clamp(0., 1.)
                    };
                    let target = (t.ticks - tick - 1) as f32 + part;
                    write!(out, "{seed},{before},{tick},{target}").unwrap();
                    for v in x {
                        write!(out, ",{v}").unwrap();
                    }
                    writeln!(out).unwrap();
                    count += 1;
                }
                t.goal = random.pick(2) as usize;
            }
        }
        if i % 32 == 31 || i + 1 == n {
            out.flush().unwrap();
            eprintln!("{} of {n} routes, {count} jumps", i + 1);
        }
    }
}
