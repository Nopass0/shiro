//! Offline controller with two clocks. All rendered surfaces are our own.
#![allow(dead_code)]
#[path = "../src/voxel/motion.rs"]
mod motion;
#[path = "../src/voxel/render.rs"]
mod render;
#[path = "../src/voxel/scene.rs"]
mod scene;
#[path = "../src/voxel/slalom.rs"]
mod slalom;
#[path = "../src/voxel/slalom/teacher.rs"]
mod teacher;

use motion::Decision;
use render::Frame;
use scene::Rng;
use slalom::cadence::{Cadence, VisualClock};
use slalom::{
    brain::{Driver, Head},
    lag::Pending,
    retina::OBS,
    track::{State, Track},
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

struct Schedule {
    interval: u32,
    random: Rng,
    next: u32,
}

impl Schedule {
    fn new(seed: u32, interval: u32) -> Self {
        Self {
            interval,
            random: Rng(seed ^ 0x3389_1f47),
            next: 0,
        }
    }

    fn frame(&mut self, tick: u32) -> bool {
        if tick < self.next {
            return false;
        }
        self.next = tick
            + if self.interval == 0 {
                1 + self.random.pick(4)
            } else {
                self.interval
            };
        true
    }
}

fn collect(first: u32, count: u32, path: &str, source: Option<&str>) {
    let student = source.map(|p| Head::read(&std::fs::read(p).unwrap()).unwrap());
    let mut output = BufWriter::new(File::create_new(path).unwrap());
    output.write_all(b"SLM1").unwrap();
    for a in [OBS as u32, 9, count] {
        output.write_all(&a.to_le_bytes()).unwrap();
    }
    let mut frame = Frame::new();
    let mut driver = Driver::default();
    let mut clock = Cadence::default();
    let (mut gates, mut faults, mut steps, mut renders) = (0, 0, 0, 0);
    for n in 0..count {
        let seed = first + n / 2;
        let init = n as usize % 2;
        let mut rng = Rng(seed ^ 0xd888_0706);
        let mut t = Track::new(seed, init, rng.pick(8) != 0);
        t.late = true;
        let level = [0., 0.3, 0.7, 1.1][rng.pick(4) as usize];
        let delay = [0, 0, 0, 1, 2, 2][rng.pick(6) as usize];
        let period = [0, 0, 1, 2, 2, 3, 3, 3][rng.pick(8) as usize];
        let (delay, period) = if student.is_some() {
            (
                [2, 2, 2, 2, 0, 0, 1][rng.pick(7) as usize],
                [0, 2, 3, 3, 3, 3, 4, 5, 6][rng.pick(9) as usize],
            )
        } else {
            (delay, period)
        };
        let mut adaptive = VisualClock::default();
        let mut camera = Schedule::new(seed, period);
        let mut plan = rng.pick(64);
        if student.is_some() {
            plan = match rng.pick(4) {
                0 => 0,
                1 | 2 => 0b101010,
                _ => plan,
            };
        }
        driver.reset();
        clock.reset();
        let mut records = Vec::new();
        let mut line = Pending::default();
        let mut seen = 0;
        while t.state == State::Running {
            if t.done != seen {
                seen = t.done;
                t.goal = init ^ (plan as usize >> t.done & 1);
            }
            let fresh = if period > 4 {
                adaptive.next(driver.out[7], period)
            } else {
                camera.frame(t.ticks)
            };
            if fresh {
                t.paint(&mut frame);
                renders += 1;
            }
            let active = &mut driver.sensor;
            clock.input(
                active,
                fresh.then_some(&frame.rgb),
                t.goal,
                line.planned(delay),
            );
            let label = teacher::queued(&t, line.planned(delay));
            let mut a = teacher::decision(label);
            for x in active.vector.into_iter().chain(label) {
                records.extend(x.to_le_bytes());
            }
            if let Some(net) = &student {
                // Relabel states reached by the current policy. Do not supply
                // privileged geometry or future pixels to the GRU.
                driver.out = net.infer(active, &mut driver.memory);
                if rng.pick(10) != 0 {
                    a = Head::command(driver.out, driver.threshold);
                }
                if rng.pick(10) < 2 {
                    teacher::disturb(&mut a, &mut rng, level * 0.5);
                }
            } else {
                teacher::disturb(&mut a, &mut rng, level);
            }
            let applied = line.push(a, delay);
            t.step(applied);
            active.acted(applied);
            clock.applied(applied);
        }
        for a in [seed, init as u32, t.ticks] {
            output.write_all(&a.to_le_bytes()).unwrap();
        }
        output.write_all(&records).unwrap();
        gates += t.done;
        faults += t.faults;
        steps += t.ticks;
        if n % 32 == 31 || n + 1 == count {
            eprintln!(
                "{} trials {gates} gates {faults} faults {steps} actions {renders} new frames",
                n + 1
            );
        }
    }
    output.flush().unwrap();
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let u = |i: usize| args[i].parse::<u32>().unwrap();
    match args[1].as_str() {
        "train" => collect(u(2), u(3), &args[4], None),
        "correct" => collect(u(2),u(3),&args[4],Some(&args[5])),
        "eval" => evaluate(&args),
        _ => panic!(
            "train FIRST COUNT OUTPUT | correct FIRST COUNT OUTPUT MODEL | eval MODEL FIRST COUNT BASE MODE PERIOD LAG GOAL [dump]"
        ),
    }
}

/// The route token changes when a gate has been scored. The score is not an observation.
fn evaluate(args: &[String]) {
    let file = &args[2];
    let first: u32 = args[3].parse().unwrap();
    let count: u32 = args[4].parse().unwrap();
    let base = &args[5];
    let kind = args[6].as_str();
    let period: u32 = args[7].parse().unwrap();
    let delay: usize = args[8].parse().unwrap();
    let switch: bool = match args[9].as_str() {
        "switch" => true,
        "keep" => false,
        _ => panic!(),
    };
    assert!((0..=10).contains(&period) && delay <= 2);
    assert!(matches!(
        kind,
        "repeat" | "hold" | "predict" | "nodrive" | "zero"
    ));
    let mut frame = Frame::new();
    let mut pilot = Driver::default();
    let net = Head::read(&std::fs::read(file).unwrap()).expect("adapter weights");
    let mut clock = Cadence::default();
    let mut log = BufWriter::new(File::create_new(format!("{base}.csv")).unwrap());
    let mut dump = if args.get(10).is_some_and(|s| s == "dump") {
        Some(BufWriter::new(
            File::create_new(format!("{base}.float")).unwrap(),
        ))
    } else {
        None
    };
    writeln!(log,"seed,start,goal,tick,fresh,seen,mask,yaw,pitch,render_ns,decide_ns,frame_ns,done,jumps,bars,faults,gusts,state").unwrap();
    let mut completed = 0;
    let mut actions = 0;
    for i in 0..count {
        let seed = first + i / 2;
        let init = i as usize % 2;
        let mut t = Track::new(seed, init, true);
        t.late = true;
        let mut camera = Schedule::new(seed, period);
        let mut queue = Pending::default();
        pilot.reset();
        clock.reset();
        let mut active = 0;
        let mut adaptive = VisualClock::default();
        let mut planned = Decision::default();
        while t.state == State::Running {
            if switch {
                t.goal = init ^ (t.done & 1);
            }
            let start = Instant::now();
            let fresh = if period == 0 {
                camera.frame(t.ticks)
            } else {
                adaptive.next(pilot.out[7], period)
            };
            if fresh {
                t.paint(&mut frame);
                active = t.goal;
            }
            let spend = start.elapsed();
            let st = Instant::now();
            let input = if kind == "predict" {
                clock.decide(
                    &mut pilot,
                    &net,
                    fresh.then_some(&frame.rgb),
                    t.goal,
                    &mut queue,
                    delay,
                )
            } else if kind == "zero" {
                // Ablation. Remove the eight additional channels, freeze RGB between frames.
                clock.input(
                    &mut pilot.sensor,
                    fresh.then_some(&frame.rgb),
                    t.goal,
                    queue.planned(delay),
                );
                pilot.sensor.vector[OBS - 22..OBS - 14].fill(0.);
                pilot.out = net.infer(&pilot.sensor, &mut pilot.memory);
                let action = queue.push(Head::command(pilot.out, pilot.threshold), delay);
                pilot.sensor.acted(action);
                clock.applied(action);
                action
            } else {
                if kind == "repeat" || fresh {
                    planned = pilot.planned(Some(&net), &frame.rgb, active, queue.planned(delay));
                }
                let a = queue.push(
                    if kind == "nodrive" {
                        Decision::default()
                    } else {
                        planned
                    },
                    delay,
                );
                pilot.sensor.acted(a);
                a
            };
            let cost = st.elapsed();
            t.step(input);
            let elapsed = start.elapsed();
            writeln!(
                log,
                "{seed},{init},{},{},{},{active},{},{:.5},{:.5},{},{},{},{},{},{},{},{},{:?}",
                t.goal,
                t.ticks - 1,
                fresh as u8,
                input.mask,
                input.yaw,
                input.pitch,
                spend.as_nanos(),
                cost.as_nanos(),
                elapsed.as_nanos(),
                t.done,
                t.jumps,
                t.bars,
                t.faults,
                t.gusts,
                t.state
            )
            .unwrap();
            if let Some(w) = dump.as_mut() {
                for v in pilot.sensor.vector.into_iter().chain(pilot.out) {
                    w.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        }
        if t.state == State::Complete {
            completed += 1;
        }
        actions += t.ticks;
        if i % 32 == 31 || i == count - 1 {
            eprintln!("{base} {completed}/{} complete {actions} ticks", i + 1);
        }
    }
}
