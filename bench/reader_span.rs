//! Both training and evaluation use the frozen sentence selector.
//! One original line and question per record.
#![allow(dead_code)]
#[path = "../src/reader/focus.rs"]
mod focus;
#[path = "../src/reader/rank.rs"]
mod rank;
#[path = "../src/reader/span.rs"]
mod span;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let rows = BufReader::new(File::open(args.next().unwrap())?);
    let mut out = BufWriter::new(File::create(args.next().unwrap())?);
    let inspect = args.next().as_deref() == Some("inspect");
    let mut total = 0;
    let mut count = 0;
    let mut n = 0;
    for (i, line) in rows.lines().enumerate() {
        let l = line?;
        let mut parts = l.split('\t');
        let q = parts.next().unwrap();
        let txt = parts.next().unwrap();
        assert!(parts.next().is_none());
        let Some((a, p)) = focus::choose(q, txt) else {
            continue;
        };
        let (row, base) = (&txt[a.clone()], a.start);
        if inspect {
            let t = std::time::Instant::now();
            let result = span::proposal(q, row).map(|(r, _)| r);
            let us = t.elapsed().as_secs_f64() * 1e6;
            let (first, last) = result
                .map(|r| (r.start + base, r.end + base))
                .unwrap_or_default();
            writeln!(
                out,
                "{i}\t{}\t{}\t{p}\t{first}\t{last}\t{us:.3}",
                a.start, a.end
            )?;
            continue;
        }
        let mut data = span::candidates(q, row);
        count += 1;
        n += (!data.is_empty()) as usize;
        total += data.len();
        for (s, x) in data.drain(..) {
            for v in [i as f32, (base + s.start) as f32, (base + s.end) as f32]
                .into_iter()
                .chain(x)
            {
                out.write_all(&v.to_le_bytes())?;
            }
        }
    }
    if !inspect {
        eprintln!("Yielded {total} spans in {n}/{count} rows");
    }
    out.flush()
}
