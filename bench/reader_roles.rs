#![allow(dead_code)]
#[path = "../src/reader/focus.rs"]
mod focus;
#[path = "../src/reader/rank.rs"]
mod rank;
#[path = "../src/reader/roles.rs"]
mod roles;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let file = File::open(args.next().unwrap())?;
    let mut out = BufWriter::new(File::create(args.next().unwrap())?);
    let choose = args.next().as_deref() == Some("--choose");
    let bytes = include_bytes!("../models/reader-focus.bin");
    let weights: [f32; focus::PARAMS] =
        std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()));
    for (j, l) in BufReader::new(file).lines().enumerate() {
        let pair = l?;
        let (q, s) = pair.split_once('\t').unwrap();
        if choose {
            if let Some((span, _)) = focus::choose(q, s) {
                writeln!(out, "{}\t{}", span.start, span.end)?;
            } else {
                writeln!(out, "0\t0")?;
            }
            continue;
        }
        let query = roles::Summary::read(q, true);
        let rows = focus::features(q, s);
        for (span, x) in &rows {
            let base = focus::infer(x, &weights);
            let features = roles::features(&query, &s[span.clone()], x, base, rows.len());
            for f in [j as f32, span.start as f32, span.end as f32, base]
                .into_iter()
                .chain(features)
            {
                out.write_all(&f.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
