//! Single-threaded closed-loop sensitivity changes on our own 3D tracks.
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
use gain_sensor::Sensor;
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
    time::Instant,
};
const MODEL: &[u8] = include_bytes!("../models/slalom_cadence.bin");

// Read-only evaluator. It owns the simulator and telemetry, the controller has
// access exclusively to fresh RGB captures, its own commands and a goal bit.
#[derive(Clone, Copy, Debug)]
struct Trial {
    seed: u32,
    init: usize,
    delay: usize,
    multiplier: f32,
    adaptive: bool,
}

struct Session {
    frame: Frame,
    driver: Driver,
    head: Head,
}

const FIELDS: &str = concat!(
    "seed,init,delay,relative,adaptive,tick,fresh,gain,score,turn,scale,estimate,shift,",
    "render_ns,sensor_ns,pilot_ns,total_ns,raw_yaw,yaw,pitch,mask,goal,done,jumps,",
    "bars,faults,gusts,knocks,aim_error,actual_yaw,residual,state"
);

impl Session {
    fn new() -> Self {
        Self {
            frame: Frame::new(),
            driver: Driver::default(),
            head: Head::read(MODEL).unwrap(),
        }
    }

    fn trial(&mut self, scenario: Trial, log: &mut impl Write, mut movie: Option<&mut dyn Write>) {
        let Trial {
            seed,
            init,
            delay,
            multiplier,
            adaptive,
        } = scenario;
        let mut scene = Track::new(seed, init, true);
        scene.late = true;
        let mut cadence = Cadence::default();
        let mut clock = VisualClock::default();
        let mut queue = Pending::default();
        self.driver.reset();
        let mut sensor = Sensor::new();
        let base = scene.scale;
        // Switch without a cue between 2.60s and 3.80s of simulation.
        let shift = 52 + scene::Rng(seed.wrapping_mul(97513) ^ 0xb513776c).pick(25);
        while scene.state == State::Running {
            let tick = scene.ticks;
            scene.goal = init ^ (scene.done & 1);
            if tick == shift {
                scene.scale = base * multiplier;
            }
            // The two quantities below are exclusively for grading.
            let prev = scene.cam.yaw;
            let gate = scene.route[scene.done];
            let aim = (gate.x[scene.goal] - scene.cam.eye.x).atan2(gate.z - scene.cam.eye.z);
            let aim_error = scene::wrap(aim - prev).to_degrees();
            let start = Instant::now();
            let fresh = clock.next(self.driver.out[7], 6);
            if fresh {
                scene.paint(&mut self.frame);
            }
            let render = start.elapsed().as_nanos();
            let st = Instant::now();
            let (gain, score, turn) = if fresh && adaptive {
                sensor.observe(&self.frame.rgb)
            } else {
                None
            }
            .unwrap_or((0., 0., 0.));
            let optical = st.elapsed().as_nanos();
            let st = Instant::now();
            // The fixed pilot reasons in the original nominal action space.
            // Scaling takes place after the queue, directly at the actuator.
            let raw = cadence.decide(
                &mut self.driver,
                &self.head,
                fresh.then_some(&self.frame.rgb),
                scene.goal,
                &mut queue,
                delay,
            );
            let input = if adaptive { sensor.apply(raw) } else { raw };
            let pilot = st.elapsed().as_nanos();
            scene.step(input);
            let elapsed = start.elapsed().as_nanos();
            // Do not feed true sensitivity, yaw, gusts or scores back to the sensor.
            let actual_yaw = (scene.cam.yaw - prev).to_degrees();
            let residual = scene.scale * input.yaw - raw.yaw;
            writeln!(
                log,
                concat!(
                    "{},{},{},{},{},{},{},{:.5},{:.5},{:.5},{:.6},{:.6},{},",
                    "{},{},{},{},{:.5},{:.5},{:.5},{},{},{},{},{},{},{},{},",
                    "{:.5},{:.5},{:.5},{:?}"
                ),
                seed,
                init,
                delay,
                multiplier,
                adaptive as u8,
                tick,
                fresh as u8,
                gain,
                score,
                turn,
                scene.scale,
                sensor.scale(),
                shift,
                render,
                optical,
                pilot,
                elapsed,
                raw.yaw,
                input.yaw,
                input.pitch,
                input.mask,
                scene.goal,
                scene.done,
                scene.jumps,
                scene.bars,
                scene.faults,
                scene.gusts,
                scene.knocks,
                aim_error,
                actual_yaw,
                residual,
                scene.state
            )
            .unwrap();
            // Only in dedicated replay mode. Emit the last available pixels,
            // including repetitions. Never render an unseen intermediate frame.
            if let Some(ref mut w) = movie {
                w.write_all(&self.frame.rgb).unwrap();
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() == 4 || args.len() == 8,
        "gain FIRST COUNT CSV [INIT DELAY MULTIPLIER ADAPTIVE]"
    );
    let seed = args[1].parse::<u32>().unwrap();
    let count = args[2].parse::<u32>().unwrap();
    assert!((1..=512).contains(&count) && seed.checked_add(count).is_some());
    let mut log = BufWriter::new(File::create_new(&args[3]).unwrap());
    let mut session = Session::new();
    writeln!(log, "{FIELDS}").unwrap();
    eprintln!("sensor_bytes={}", std::mem::size_of::<Sensor>());
    if args.len() == 8 {
        let init = args[4].parse().unwrap();
        let delay = args[5].parse().unwrap();
        let multiplier = args[6].parse().unwrap();
        assert!(count == 1 && init < 2 && [0, 2].contains(&delay));
        assert!([0.5, 1., 2.].contains(&multiplier) && ["0", "1"].contains(&args[7].as_str()));
        let scenario = Trial {
            seed,
            init,
            delay,
            multiplier,
            adaptive: args[7] == "1",
        };
        session.trial(scenario, &mut log, Some(&mut std::io::stdout().lock()));
    } else {
        for i in 0..count {
            for init in 0..2 {
                for delay in [2, 0] {
                    for multiplier in [0.5, 2., 1.] {
                        for second in [false, true] {
                            let adaptive = second ^ ((i as usize + init) % 2 == 1);
                            let scenario = Trial {
                                seed: seed + i,
                                init,
                                delay,
                                multiplier,
                                adaptive,
                            };
                            session.trial(scenario, &mut log, None);
                        }
                    }
                }
            }
            if i % 8 == 7 || i + 1 == count {
                eprintln!("{}/{}", i + 1, count);
                log.flush().unwrap();
            }
        }
    }
    log.flush().unwrap();
}
