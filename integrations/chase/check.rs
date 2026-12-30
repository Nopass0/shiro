//! Rust data collection, deployment parity and closed-loop measurements.
#![allow(dead_code)]
mod coach;
#[path = "src/draw.rs"]
mod draw;
#[path = "src/policy.rs"]
mod policy;
mod runner;
#[path = "src/scene.rs"]
mod scene;
#[path = "src/sight.rs"]
mod sight;
#[path = "src/trial.rs"]
mod trial;
use scene::*;
use sight::{Box2, Eyes};
use std::io::{self, Write};
fn annotation(b: &Box2, spots: &[Spot; K]) -> usize {
    let mut label = sight::BG;
    for &p in spots {
        if p.depth <= 0.26 || p.radius < 3.0 {
            continue;
        }
        let radius = b.radius();
        if (b.x() - p.x).abs() > p.radius * 0.22
            || (b.y() - p.y).abs() > p.radius * 0.22
            || (radius - p.radius).abs() > p.radius * 0.22
            || b.width().abs_diff(b.height()) as f32 > radius * 0.47
        {
            continue;
        }
        if label != sight::BG {
            return sight::BG;
        }
        label = p.id as usize;
    }
    label
}
fn emit(buffer: &mut impl Write, values: &[f32]) {
    for v in values {
        buffer.write_all(&v.to_le_bytes()).unwrap();
    }
}
fn glyphs(first: u32, count: u32, n: u32, hard: bool) {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut rgb = [0; N];
    let mut eyes = Eyes::new();
    for seed in first..first + count {
        let mut rng = Random(seed as u64 + 99771);
        let mut w = World::new(seed, hard);
        for i in 0..n {
            w.step = rng.next() % 500;
            w.x = rng.between(-5.8, 5.8);
            w.z = rng.between(-5.8, 5.8);
            w.up = rng.between(0., 0.88);
            let id = (rng.next() % K as u32) as u8;
            let t = w.relative(w.orb(id, 0.));
            w.yaw = wrap(w.yaw + t.yaw + rng.between(-43., 43.));
            w.pitch = (w.pitch + t.pitch + rng.between(-25., 25.)).clamp(-16., 28.);
            let spots = w.frame(&mut rgb, None);
            for b in eyes.proposals(&rgb) {
                let label = annotation(b, &spots);
                emit(&mut out, &[seed as f32, i as f32, label as f32]);
                emit(&mut out, &sight::patch(&rgb, b));
            }
        }
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let num = |i: usize| a[i].parse::<u32>().unwrap();
    let sight = || {
        sight::Sight::decode(
            include_bytes!("../../models/motion/chase_sight.bin"),
            b"CSE1",
        )
    };
    let motor = |i: usize| {
        a.get(i)
            .filter(|p| p.as_str() != "-")
            .map(|p| policy::Motor::decode(&std::fs::read(p).unwrap(), b"CSM1"))
    };
    match a[1].as_str() {
        "eval" | "log" => runner::suite(&a, &sight(), &motor(2).unwrap()),
        "motion" => coach::collect(&sight(), num(2), num(3), num(4), motor(5).as_ref()),
        "driveparity" => {
            let net = motor(2).unwrap();
            let mut out = io::BufWriter::new(io::stdout().lock());
            for row in std::fs::read(&a[3])
                .unwrap()
                .chunks_exact(4 * policy::FEATURES)
            {
                let x = std::array::from_fn(|i| {
                    f32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap())
                });
                emit(&mut out, &net.forward(&x));
            }
        }

        "glyphs" => glyphs(num(2), num(3), num(4), num(5) != 0),
        "parity" => {
            let net = sight::Sight::decode(&std::fs::read(&a[2]).unwrap(), b"CSE1");
            let mut out = io::BufWriter::new(io::stdout().lock());
            for row in std::fs::read(&a[3]).unwrap().chunks_exact(4 * sight::DIM) {
                let x = std::array::from_fn(|i| {
                    f32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap())
                });
                emit(&mut out, &net.forward(&x));
            }
        }
        _ => panic!("unknown sub-command"),
    }
}
