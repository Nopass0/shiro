#![allow(dead_code)]
#[path = "../src/reader/focus.rs"]
mod focus;
#[path = "../src/reader/rank.rs"]
mod rank;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};
fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let file = File::open(args.next().unwrap())?;
    let mut out = BufWriter::new(File::create(args.next().unwrap())?);
    for (j, l) in BufReader::new(file).lines().enumerate() {
        let text = l?;
        let (q, line) = text.split_once('\t').unwrap();
        for (span, v) in focus::features(q, line) {
            for f in [j as f32, span.start as f32, span.end as f32]
                .into_iter()
                .chain(v)
            {
                out.write_all(&f.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
