//! Rust data collection, deployment parity and closed-loop measurements.
#![allow(dead_code)]
#[path = "src/calibrate.rs"]
mod calibrate;
mod coach;
#[path = "src/draw.rs"]
mod draw;
mod optical_test;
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
// Independent patches for the difficult ends of two adjacent hue distributions.
// No held maps or images enter these samples.
fn chroma(first: u32, count: u32, n: u32) {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut rgb = [0u8; N];
    let mut eyes = Eyes::new();
    for seed in first..first + count {
        let mut r = Random(seed as u64 + 763154);
        for i in 0..n {
            let id = (r.next() % K as u32) as u8;
            let quadrant = r.next() % 8;
            let shade = r.between(0.76, 1.);
            let mut colour = 0u32;
            let factor = match id / 2 {
                1 => -1.,
                2 => 1.,
                _ => 0.,
            };
            for bit in [16, 8, 0] {
                let c = ((PALETTE[(id / 2) as usize] >> bit) & 255) as f32;
                let off = if bit == 16 || factor == 0. {
                    r.between(-35., 35.)
                } else {
                    factor * if bit == 8 { 1. } else { -1. } * r.between(16., 35.)
                };
                let v = (c * shade + off).clamp(0., 255.) as u32;
                colour |= v << bit;
            }
            if quadrant == 0 {
                colour = if i % 2 == 0 { 0x66f03d } else { 0xae59f7 };
            }
            let style = r.next() % 3;
            let grey = [89, 141, 176][style as usize];
            for row in rgb.chunks_exact_mut(3) {
                row.copy_from_slice(&[grey, grey, grey + 7]);
            }
            let spot = Spot {
                x: r.between(58., 134.),
                y: r.between(46., 62.),
                radius: r.between(4., 47.),
                depth: 5.,
                id,
                paint: colour,
            };
            if quadrant == 1 {
                // Bright blank or striped distractors.
                let d = spot.radius.ceil() as usize;
                let (cx, cy) = (spot.x as usize, spot.y as usize);
                for j in cy.saturating_sub(d)..(cy + d).min(H) {
                    for k in cx.saturating_sub(d)..(cx + d).min(W) {
                        if (k.abs_diff(cx).pow(2) + j.abs_diff(cy).pow(2)) >= d * d {
                            continue;
                        }
                        if seed & 1 == 1
                            && j.abs_diff(cy) < (d / 5).max(1)
                            && k.abs_diff(cx) < d * 5 / 8
                        {
                            continue;
                        }
                        let b = (j * W + k) * 3;
                        rgb[b..b + 3].copy_from_slice(&colour.to_be_bytes()[1..]);
                    }
                }
            } else {
                draw::disc(&mut rgb, spot);
            }
            let mut boxes = [Spot::default(); K];
            boxes[id as usize] = spot;
            for b in eyes.proposals(&rgb) {
                let label = if quadrant <= 1 {
                    sight::BG
                } else {
                    annotation(b, &boxes)
                };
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
        "chroma" => chroma(num(2), num(3), num(4)),
        "optic" => optical_test::evaluate(num(2), num(3)),
        "eval" | "log" => {
            let vision = a.get(10).map_or_else(sight, |p| {
                sight::Sight::decode(&std::fs::read(p).unwrap(), b"CSE1")
            });
            runner::suite(&a, &vision, &motor(2).unwrap())
        }
        "support" => coach::collect(
            &sight::Sight::decode(&std::fs::read(&a[6]).unwrap(), b"CSE1"),
            num(2),
            num(3),
            num(4),
            Some(&motor(5).unwrap()),
        ),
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
