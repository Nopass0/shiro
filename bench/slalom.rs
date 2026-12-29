//! Headless training and evaluation harness for the Rust simulator.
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
use slalom::{
    retina::{Retina, OBS},
    track::{State, Track, GATES},
};
#[path = "slalom_eval.rs"]
mod measure;
use render::Frame;
use scene::Rng;
use std::fs::File;
use std::io::{BufWriter, Write};

fn collect(first: u32, count: u32, path: &str, late: bool, lag: bool) {
    let mut output = BufWriter::new(File::create(path).unwrap());
    output.write_all(b"SLM1").unwrap();
    for a in [OBS as u32, 9, count] {
        output.write_all(&a.to_le_bytes()).unwrap();
    }
    let mut frame = Frame::new();
    let mut sensor = Retina::default();
    let (mut gates, mut faults, mut steps) = (0, 0, 0);
    for n in 0..count {
        let mut rng = Rng((first + n) ^ 0x753bd2f1);
        let mut t = Track::new(first + n / 2, (n % 2) as usize, n % 6 >= 2);
        t.late = late;
        let level = match n % 10 {
            0 | 1 => 0.,
            2 | 3 => 0.25,
            4 | 5 | 6 => 0.6,
            _ => 1.2,
        };
        sensor.reset();
        let mut records = Vec::new();
        // Matching pairs see the same time delay. More weight on the 100 ms task.
        let delay = if lag {
            [2, 1, 2, 0, 2, 1, 2, 0][(n / 2 % 8) as usize]
        } else {
            0
        };
        let mut line = slalom::lag::Pending::default();
        while t.state == State::Running {
            t.paint(&mut frame);
            sensor.view(&frame.rgb, t.goal);
            if lag {
                sensor.pending(line.planned(delay));
            }
            let label = if delay == 0 {
                teacher::target(&t)
            } else {
                teacher::queued(&t, line.planned(delay))
            };
            let mut a = teacher::decision(label);
            for x in sensor.vector.into_iter().chain(label) {
                records.extend(x.to_le_bytes());
            }
            teacher::disturb(&mut a, &mut rng, level);
            let a = line.push(a, delay);
            t.step(a);
            sensor.acted(a);
        }
        for a in [first + n / 2, n % 2, t.ticks] {
            output.write_all(&a.to_le_bytes()).unwrap();
        }
        output.write_all(&records).unwrap();
        gates += t.done;
        faults += t.faults;
        steps += t.ticks;
        if n % 32 == 31 || n + 1 == count {
            eprintln!(
                "traces {} gates {gates} faults {faults} frames {steps}",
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
        "teach" | "gust" | "lag" => {
            collect(u(2), u(3), &args[4], args[1] != "teach", args[1] == "lag")
        }
        "eval" => measure::eval(&args),
        _ => panic!("use teach FIRST COUNT OUTPUT"),
    }
}
