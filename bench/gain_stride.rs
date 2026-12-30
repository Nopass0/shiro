//! Speed perturbation with user goal tokens in the RGB slalom.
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
use gain_sensor::Sensor;
use motion::Decision;
use render::Frame;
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
const MODEL: &[u8] = include_bytes!("../models/slalom_cadence.bin");

/// A speed penalty is applied to the already issued command, never to
/// future requests in the delay queue. Goal changes arrive separately.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Normal,
    Slow,
    Echo,
    Delay,
    Fixed(u8),
    Learned,
}
struct Pilot {
    driver: Driver,
    head: Head,
    frame: Frame,
    timer: brain::Timer,
}
impl Pilot {
    fn new(timer: brain::Timer) -> Self {
        Self {
            driver: Driver::default(),
            head: Head::read(MODEL).unwrap(),
            frame: Frame::new(),
            timer,
        }
    }
    fn run(
        &mut self,
        seed: u32,
        initial: usize,
        delay: usize,
        mode: Mode,
        gain: f32,
        log: &mut impl Write,
    ) {
        let mut course = Track::new(seed, initial, true);
        course.late = true;
        let mut pending = Pending::default();
        let mut clock = VisualClock::default();
        let mut cadence = Cadence::default();
        self.driver.reset();
        let mut sensor = Sensor::new();
        let first = 52 + scene::Rng(seed.wrapping_mul(97513) ^ 0xb513776c).pick(25);
        let slow = 42 + scene::Rng(seed ^ 0x9cbadc43).pick(42);
        let normal = slow + 49 + scene::Rng(seed ^ 0x0a0b3aac).pick(27);
        let mut feet = brain::Feet::default();
        let mut alternate = false;
        let mut next = None;
        while course.state == State::Running {
            let before = course.done;
            let tick = course.ticks;
            let prior = course.goal;
            let kind = match tick {
                19 | 143 => {
                    alternate = true;
                    next = None;
                    1
                }
                81 => {
                    alternate = false;
                    next = None;
                    2
                }
                106 => {
                    alternate = false;
                    next = Some(course.goal ^ 1);
                    3
                }
                _ => 0,
            };
            let fresh = clock.next(self.driver.out[7], 6);
            if fresh {
                course.paint(&mut self.frame);
                let _ = sensor.observe(&self.frame.rgb);
            }
            let raw = cadence.decide(
                &mut self.driver,
                &self.head,
                fresh.then_some(&self.frame.rgb),
                course.goal,
                &mut pending,
                delay,
            );
            let mut applied = sensor.apply(raw);
            let slow_now = mode != Mode::Normal && tick >= slow && tick < normal;
            let cues = feet
                .mem
                .encode(&self.driver, applied, delay, fresh, sensor.scale());
            match mode {
                Mode::Delay => applied.mask = feet.tick(applied.mask, || 3),
                Mode::Fixed(n) => applied.mask = feet.tick(applied.mask, || n),
                Mode::Learned => applied.mask = feet.tick(applied.mask, || self.timer.wait(&cues)),
                _ => {}
            }
            if slow_now {
                applied.mask &= !32;
            }
            feet.mem.record(raw, applied);
            // In this optional mode, report the received state of the sprint
            // key to the next control tick. No speed or gate data is read.
            if mode == Mode::Echo && raw.mask != applied.mask {
                // Send only external key feedback to the muscle memory. One
                // keyboard correction is applied to current, never queued input.
                self.driver.sensor.acted(Decision {
                    mask: applied.mask,
                    ..raw
                });
            }
            if tick == first {
                course.scale *= gain;
            }
            course.step(applied);
            if course.done != before && course.state == State::Running {
                if let Some(goal) = next.take() {
                    course.goal = goal;
                } else if alternate {
                    course.goal ^= 1;
                }
            }
            writeln!(log,"{seed},{initial},{delay},{mode:?},{gain},{tick},{kind},{first},{slow},{normal},{},{},{},{},{},{},{},{},{},{},{},{},{:?}",
            fresh as u8,prior,course.done,raw.mask,applied.mask,applied.yaw,
            course.jumps,course.bars,course.faults,course.gusts,course.knocks,course.goal,course.state).unwrap();
        }
    }
}

fn audit(timer: &brain::Timer, rows: &str, pred: &str) {
    let raw = std::fs::read_to_string(rows).unwrap();
    let actual = std::fs::read_to_string(pred).unwrap();
    assert_eq!(raw.lines().count(), actual.lines().count());
    let mut peak = 0f32;
    for (x, y) in raw.lines().zip(actual.lines()) {
        let v: [f32; brain::N] = x
            .split(',')
            .skip(4)
            .map(|a| a.parse::<f32>().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let e = (timer.predict(&v) - y.parse::<f32>().unwrap()).abs();
        assert!(e < 0.0001);
        peak = peak.max(e);
    }
    println!("{} predictions, max error {peak}", raw.lines().count());
}

fn main() {
    let a: Vec<_> = std::env::args().collect();
    let timer = brain::Timer::read(&std::fs::read(&a[1]).unwrap());
    if a[2] == "check" {
        audit(&timer, &a[3], &a[4]);
        return;
    }
    assert!(a.len() == 6, "stride MODEL FIRST COUNT OUT MODES");
    let first = a[2].parse::<u32>().unwrap();
    let n = a[3].parse::<u32>().unwrap();
    assert!((1..=128).contains(&n) && first.checked_add(n).is_some());
    let modes: Vec<_> = a[5]
        .split(',')
        .map(|s| match s {
            "base" => Mode::Normal,
            "slow" => Mode::Slow,
            "echo" => Mode::Echo,
            "delay" => Mode::Delay,
            "learned" => Mode::Learned,
            _ => {
                let k = s.parse::<u8>().unwrap();
                assert!((1..=8).contains(&k));
                Mode::Fixed(k)
            }
        })
        .collect();
    let mut log = BufWriter::new(File::create_new(&a[4]).unwrap());
    writeln!(log,"seed,init,delay,mode,gain,tick,order,shift,slow,normal,fresh,goal,done,raw,mask,yaw,jumps,bars,faults,gusts,knocks,next,state").unwrap();
    let mut pilot = Pilot::new(timer);
    for i in 0..n {
        for init in [0, 1] {
            for delay in [2, 0] {
                for gain in [1., 0.5, 2.] {
                    for &mode in &modes {
                        pilot.run(first + i, init, delay, mode, gain, &mut log);
                    }
                }
            }
        }
        if i % 4 == 3 || i + 1 == n {
            log.flush().unwrap();
            eprintln!("{}/{n}", i + 1);
        }
    }
}
