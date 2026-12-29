//! Offline parity and wall clock latency driver. Input is packed RGB, not
//! the game's live framebuffer. The binary output matches MotionCheck.java.
#![allow(non_snake_case)]

#[path = "../src/voxel/motion.rs"]
mod motion;

use motion::{Decision, Motion};
use std::fs::File;
use std::hint::black_box;
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::time::Instant;

const RGB: usize = 128 * 72 * 3;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let raw = File::open(args.next().ok_or("RGB file")?)?;
    let dest = args.next().ok_or("output file")?;
    let warm: usize = args
        .next()
        .ok_or("warmup")?
        .to_str()
        .ok_or("warmup")?
        .parse()?;
    // Optional diagnostics are collected in a separate run from timings.
    let trace = args.next();
    let size = usize::try_from(raw.metadata()?.len())?;
    let frames = size / RGB;
    if !(1..=8000).contains(&frames) || size % RGB != 0 || warm > 40_000 || args.next().is_some() {
        return Err("expected 1..8000 full RGB frames and 0..40000 warmup".into());
    }
    let mut source = BufReader::with_capacity(131_072, raw);
    let mut out = BufWriter::new(File::create(dest)?);
    let mut extra = trace.map(File::create).transpose()?.map(BufWriter::new);
    let mut rgb = [0; RGB];
    let mut times = Vec::with_capacity(frames);
    let load = Instant::now();
    let mut net = Motion::new();
    let load_ns = load.elapsed().as_nanos();
    assert_eq!(
        (net.hidden().len(), net.features().len(), net.output().len()),
        (112, 244, 50)
    );
    for i in 0..warm {
        if i % frames == 0 {
            source.rewind()?;
            net.reset();
        }
        source.read_exact(&mut rgb)?;
        black_box(net.tick(black_box(&rgb)));
    }
    net.reset();
    source.rewind()?;
    for i in 0..frames {
        source.read_exact(&mut rgb)?;
        let start = Instant::now();
        let d = black_box(net.tick(black_box(&rgb)));
        times.push(start.elapsed().as_nanos());
        if i == 0 {
            assert_eq!(d, Decision::default());
        }
        for v in net
            .output()
            .iter()
            .copied()
            .chain([f32::from(d.mask), d.pitch, d.yaw])
        {
            out.write_all(&v.to_be_bytes())?;
        }
        if let Some(writer) = &mut extra {
            for value in net.features().iter().chain(net.hidden()) {
                writer.write_all(&value.to_be_bytes())?;
            }
        }
    }
    out.flush()?;
    if let Some(writer) = &mut extra {
        writer.flush()?;
    }
    println!("context {}", std::mem::size_of::<Motion>());
    println!("load {load_ns}");
    println!("first {}", times[0]);
    times.sort_unstable();
    let q = |permille: usize| times[(frames - 1) * permille / 1000];
    println!(
        "rgb {warm} {frames} {} {} {} {} {} {}",
        q(500),
        q(950),
        q(990),
        q(999),
        q(1000),
        times.iter().filter(|&&ns| ns >= 50_000_000).count()
    );
    Ok(())
}
