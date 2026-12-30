//! A blind slalom. The actuator transforms sprint *after* the RGB-only pilot.
//! Use actual key feedback only in the separately named reference arm.
#![allow(dead_code)]
#[path = "../src/voxel/motion.rs"]
mod motion;
#[path = "../src/voxel/optical.rs"]
mod optical;
#[path = "../src/voxel/render.rs"]
mod render;
#[path = "../src/voxel/scene.rs"]
mod scene;
#[path = "../src/voxel/slalom.rs"]
mod slalom;
#[path = "../src/voxel/slalom_timer.rs"]
mod vision;
use motion::Decision;
use slalom::{
    brain::{Driver, Head},
    cadence::{Cadence, VisualClock},
    lag::Pending,
    track::{State, Track},
};
use std::{
    fs::File,
    io::{BufWriter, Write},
};
use vision::{Clock, Visual};

const MODEL: &[u8] = include_bytes!("../models/slalom_cadence.bin");

#[derive(Clone, Copy, Debug)]
enum Method {
    Raw,
    Fixed,
    Fixed3,
    Time,
    Visual,
    Echo,
}
#[derive(Clone, Copy)]
struct Trial {
    seed: u32,
    initial: usize,
    lag: usize,
    loss: u32,
    method: Method,
}
struct Pilot {
    head: Head,
    driver: Driver,
    view: render::Frame,
    timer: Clock,
    cutoff: f32,
}
fn instruction(tick: u32, jitter: u32) -> usize {
    match tick {
        v if v == 13 + jitter % 12 => 1,
        v if v == 59 + jitter % 24 => 2,
        v if v == 92 + jitter % 26 => 3,
        v if v == 124 + jitter % 37 => 1,
        _ => 0,
    }
}
impl Pilot {
    fn run(&mut self, trial: Trial, log: &mut impl Write, mut playback: Option<&mut dyn Write>) {
        let Trial {
            seed,
            initial,
            lag,
            loss,
            method,
        } = trial;
        let mut t = Track::new(seed, initial, true);
        t.late = true;
        let mut rng = scene::Rng(seed ^ 0x3a4b_0f71);
        let start = 30 + rng.pick(48);
        let end = start + 51 + rng.pick(56);
        let phase = rng.pick(3);
        let jitter = rng.bits();
        let shift = 42 + rng.pick(59);
        let gain = [1., 0.5, 2.][(seed as usize + initial + lag / 2) % 3];
        let mut visual = Visual::default();
        let mut cadence = Cadence::default();
        let mut seen = VisualClock::default();
        let mut fifo = Pending::default();
        let mut sensor = optical::Sensor::new();
        let mut alternating = false;
        let mut turn = false;
        let mut denials = 0;
        self.driver.reset();
        while t.state == State::Running {
            let goal = t.goal;
            let tick = t.ticks;
            let before = t.done;
            let order = instruction(tick, jitter);
            if order != 0 {
                alternating = order == 1;
                turn = order == 3;
            }
            let fresh = seen.next(self.driver.out[7], 6);
            if fresh {
                t.paint(&mut self.view);
                let _ = sensor.observe(&self.view.rgb);
            }
            let choice = cadence.decide(
                &mut self.driver,
                &self.head,
                fresh.then_some(&self.view.rgb),
                goal,
                &mut fifo,
                lag,
            );
            let mut action = sensor.apply(choice);
            visual.observe(&self.driver, action, fresh);
            let mut wait = -1;
            let mut pred = (-1., -1.);
            if matches!(method, Method::Time | Method::Visual) {
                let cutoff = if matches!(method, Method::Visual) {
                    self.cutoff
                } else {
                    0.
                };
                let (mask, request) =
                    visual.command(&self.timer, action, lag, sensor.scale(), cutoff);
                action.mask = mask;
                if let Some((eta, risk, hold)) = request {
                    pred = (eta, risk);
                    wait = hold as i32;
                }
            } else {
                action.mask = visual.tick(action.mask, || {
                    let pause = match method {
                        Method::Raw => 0,
                        Method::Fixed => 2,
                        Method::Fixed3 => 3,
                        Method::Echo if denials >= 3 => 6,
                        Method::Echo => 0,
                        _ => unreachable!(),
                    };
                    wait = pause as i32;
                    pause
                });
            }
            // Everything below is environment response or grading. No speed
            // multiplier or received mask reaches the visual policy.
            if tick >= start && tick < end && (tick + phase) % 3 < loss {
                action.mask &= !32;
            }
            denials = if choice.mask & 32 != 0 && action.mask & 32 == 0 {
                denials + 1
            } else {
                0
            };
            if tick == shift {
                t.scale *= gain;
            }
            t.step(action);
            if before != t.done && t.state == State::Running && (alternating || turn) {
                t.goal ^= 1;
                turn = false;
            }
            let (eta, risk) = pred;
            writeln!(log,"{seed},{initial},{lag},{loss},{method:?},{start},{end},{phase},{shift},{gain},{tick},{order},{goal},{},{},{},{},{},{wait},{eta},{risk},{},{},{},{},{},{:?}",
               fresh as u8,choice.mask,action.mask,action.yaw,t.goal,t.done,t.jumps,t.bars,t.faults,t.gusts,t.state).unwrap();
            // Emit exactly the RGB surface that the controller could access,
            // repeating the previous pixels when inference was skipped.
            if let Some(ref mut stream) = playback {
                stream.write_all(&self.view.rgb).unwrap();
            }
        }
    }
}
fn compare(timer: &Clock, input: &str, dump: &str) {
    let d = std::fs::read_to_string(input).unwrap();
    let y = std::fs::read_to_string(dump).unwrap();
    assert_eq!(d.lines().count(), y.lines().count());
    let mut peak = [0f32; 2];
    for (row, scores) in d.lines().zip(y.lines()) {
        let x: [f32; vision::N] = row
            .split(',')
            .skip(4)
            .map(|a| a.parse::<f32>().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let (eta, risk) = timer.predict(&x);
        let truth: Vec<f32> = scores
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        for (i, value) in [eta, risk].into_iter().enumerate() {
            let err = (truth[i] - value).abs();
            assert!(err <= 0.0001);
            peak[i] = peak[i].max(err);
        }
    }
    println!("{} comparisons, peak {:?}", d.lines().count(), peak);
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    assert!(a.len() >= 5);
    let timer = Clock::read(&std::fs::read(&a[1]).unwrap());
    if a[2] == "check" {
        compare(&timer, &a[3], &a[4]);
        return;
    }
    assert!(
        a.len() == 6 || a.len() == 10,
        "MODEL CUTOFF_PCT FIRST N CSV [INITIAL LAG LOSS METHOD]"
    );
    let cutoff = a[2].parse::<f32>().unwrap() / 100.;
    let first = a[3].parse::<u32>().unwrap();
    let n = a[4].parse::<u32>().unwrap();
    assert!((0.0..=1.).contains(&cutoff) && (1..=128).contains(&n));
    let mut out = BufWriter::new(File::create_new(&a[5]).unwrap());
    writeln!(out,"seed,initial,lag,loss,method,start,end,phase,shift,gain,tick,order,goal,fresh,raw,mask,yaw,next,wait,eta,risk,done,jumps,bars,faults,gusts,state").unwrap();
    let mut pilot = Pilot {
        head: Head::read(MODEL).unwrap(),
        driver: Driver::default(),
        view: render::Frame::new(),
        timer,
        cutoff,
    };
    let methods = [
        Method::Raw,
        Method::Fixed,
        Method::Fixed3,
        Method::Time,
        Method::Visual,
        Method::Echo,
    ];
    if a.len() == 10 {
        assert_eq!(n, 1);
        let initial = a[6].parse::<usize>().unwrap();
        let lag = a[7].parse::<usize>().unwrap();
        let loss = a[8].parse::<u32>().unwrap();
        assert!(initial <= 1 && matches!(lag, 0 | 2) && loss <= 3);
        let method = methods
            .into_iter()
            .find(|m| format!("{m:?}") == a[9])
            .unwrap();
        pilot.run(
            Trial {
                seed: first,
                initial,
                lag,
                loss,
                method,
            },
            &mut out,
            Some(&mut std::io::stdout().lock()),
        );
        return;
    }
    for i in 0..n {
        for initial in [0, 1] {
            for lag in [0, 2] {
                for loss in [0, 1, 2, 3] {
                    for method in methods {
                        pilot.run(
                            Trial {
                                seed: first + i,
                                initial,
                                lag,
                                loss,
                                method,
                            },
                            &mut out,
                            None,
                        );
                    }
                }
            }
        }
        out.flush().unwrap();
        eprintln!("{}/{n}", i + 1);
    }
}
