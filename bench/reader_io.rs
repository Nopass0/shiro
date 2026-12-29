//! Use the same bounded index and learned reranker as the desktop.
#![allow(dead_code)]
#[path = "../src/reader/focus.rs"]
mod focus;
#[path = "../src/reader/index.rs"]
mod index;
#[path = "../src/reader/judge.rs"]
mod judge;
#[path = "../src/reader/rank.rs"]
mod rank;
#[path = "../src/reader/span.rs"]
mod span;
use index::*;
use std::{
    fs::File,
    io::{self, BufRead, BufReader},
    path::PathBuf,
};

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(args.next().expect("path"));
    let mut file = File::open(&path)?;
    let mut input = BufReader::new(File::open(args.next().expect("questions"))?).lines();
    let max = args.next().map_or(usize::MAX, |v| v.parse().unwrap());
    let mode = args.next().unwrap_or_default();
    let check = mode.contains("verify");
    let mut idx = Index::build(&mut file, &|| false, &|_, _| {}).unwrap();
    if mode.contains("disk") {
        idx.release_cache();
    }
    println!(
        "index\t{}\t{}\t{}\t{}\t{:.5}\t{}",
        idx.size,
        idx.lines,
        idx.pages(),
        idx.bytes(),
        idx.build_ms,
        idx.cached()
    );
    let mut n = 0;
    let mut spans = std::env::args_os().nth(5).map(|p| File::create(p).unwrap());
    let mut facts = std::env::args_os().nth(6).map(|p| File::create(p).unwrap());
    use std::io::Write;
    while let Some(entry) = input.next().transpose()? {
        if n >= max {
            break;
        }
        let (target, q) = entry.split_once('\t').unwrap();
        let out = idx.search(&mut file, q, &|| false).unwrap();
        if let Some(f) = &mut spans {
            for (i, a) in out.quotes.iter().enumerate() {
                let s = &a.text[a.focus.0..a.focus.1];
                writeln!(
                    f,
                    "{n}\t{i}\t{}\t{}\t{}\t{}\t{}",
                    a.line - 1,
                    a.offset,
                    a.sentence,
                    a.strong,
                    s.replace('\t', " ")
                )?;
            }
        }
        if let Some(f) = &mut facts {
            for (i, p) in out.quotes.iter().enumerate() {
                if let Some((a, b)) = p.value {
                    writeln!(
                        f,
                        "{n}\t{i}\t{}\t{}\t{}\t{}",
                        p.line - 1,
                        p.offset + (a - p.focus.0) as u64,
                        p.strong,
                        p.text[a..b].replace('\t', " ")
                    )?;
                }
            }
        }
        let mut scan = 0.;
        if check {
            let control = idx.query(&mut file, q, &|| false, false).unwrap();
            assert_eq!(out.count, control.count);
            assert!(out
                .quotes
                .iter()
                .map(|a| (&a.text, a.offset, a.line, a.value))
                .eq(control
                    .quotes
                    .iter()
                    .map(|a| (&a.text, a.offset, a.line, a.value))));
            scan = control.ms;
        }
        let rows = out
            .quotes
            .iter()
            .map(|p| (p.line - 1).to_string())
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{n}\t{target}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{}",
            out.read, out.pages, out.count, out.ms, scan, rows
        );
        n += 1;
    }
    Ok(())
}
