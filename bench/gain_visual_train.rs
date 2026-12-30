//! Training-only dynamics and labels. Only RGB summaries and past commands enter Visual.
#![allow(dead_code)]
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
#[path = "../src/voxel/slalom_timer.rs"]
mod vision;
use motion::Decision;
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
        let mut random = Rng(seed ^ 0x519a_37c4);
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
        let start = 1 + random.pick(56);
        let end = start + 56 + random.pick(86);
        let speed = random.pick(8);
        let rate = match speed {
            0..=1 => 0,
            2 => 1,
            3 => 2,
            _ => 3,
        };
        let mut phase = random.pick(3);
        let duration = 140 + random.pick(90);
        let shift = 23 + random.pick(129);
        let gain = [1., 0.5, 2.][random.pick(3) as usize];
        let delay = [0, 2, 2, 0, 1][random.pick(5) as usize];
        let mut eye = vision::Visual::default();
        let mut cadence = Cadence::default();
        let mut clock = VisualClock::default();
        let mut queue = Pending::default();
        let mut sensor = gain_sensor::Sensor::new();
        let mut mark = None;
        pilot.reset();
        while t.state == State::Running && t.ticks < duration && t.faults == 0 {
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
            eye.observe(&pilot, out_key, fresh);
            let x = eye.encode(delay, sensor.scale());
            if t.ticks >= start && t.ticks < end && phase < rate {
                out_key.mask &= !32;
            }
            phase = (phase + 1) % 3;
            // The training label is the observed time to crossing. Randomize
            // launch times during playback to sample multiple interventions.
            out_key.mask = eye.tick(out_key.mask, || {
                let jitter = random.pick(4);
                let wait = if random.pick(5) == 0 {
                    random.pick(8)
                } else if t.ticks < start || t.ticks >= end {
                    jitter
                } else {
                    (jitter + 3 * rate / 2).min(7)
                };
                if mark.is_none() {
                    mark = Some((t.ticks, x));
                }
                wait as u8
            });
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
