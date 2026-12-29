//! Numerical features only. Joined and tagged by the Python training harness.
#![allow(dead_code)]
#[path = "../src/reader/rank.rs"]
mod rank;
use rank::*;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
};

fn main() -> std::io::Result<()> {
    let folder = PathBuf::from(std::env::args_os().nth(1).expect("folder"));
    let mut freq = Freq::default();
    let mut inverted = HashMap::<u64, Vec<usize>>::new();
    let mut rows = Vec::new();
    for item in BufReader::new(File::open(folder.join("lines.txt"))?).lines() {
        let mut w = vec![];
        tokenize(&item?, &mut w);
        let i = rows.len();
        freq.count(&w);
        for x in &w {
            let docs = inverted.entry(x.stem).or_default();
            if docs.last() != Some(&i) {
                docs.push(i);
            }
        }
        rows.push(w);
    }
    freq.freeze();
    let mut tagged = vec![usize::MAX; rows.len()];
    let mut out = BufWriter::new(File::create(folder.join("candidates.f32"))?);
    let mut n = 0;
    let mut absent = 0;
    let mut count = 0;
    for (k, q) in BufReader::new(File::open(folder.join("queries.tsv"))?)
        .lines()
        .enumerate()
    {
        let row = q?;
        let (target, query) = row.split_once('\t').unwrap();
        let gold = target.parse::<usize>().unwrap();
        let mut options = vec![];
        if let Ok(question) = Question::new(query, &freq) {
            for key in &question.keys {
                if let Some(ids) = inverted.get(&key.stem) {
                    for &i in ids {
                        if tagged[i] == k {
                            continue;
                        }
                        tagged[i] = k;
                        if let Some(h) = question.score(&rows[i]) {
                            options.push((i, h));
                        }
                    }
                }
            }
        }
        options.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then(a.0.cmp(&b.0)));
        absent += (!options.iter().take(TOP).any(|a| a.0 == gold)) as u32;
        for (i, h) in options.iter().take(TOP) {
            for v in [
                k as f32,
                *i as f32,
                (*i == gold) as u8 as f32,
                h.score,
                h.at as f32,
                h.end as f32,
            ]
            .into_iter()
            .chain(h.features)
            {
                out.write_all(&v.to_le_bytes())?;
            }
            count += 1;
        }
        n += 1;
    }
    println!(
        "{} docs, {} queries, {} rows, {} missed top{}",
        rows.len(),
        n,
        count,
        absent,
        TOP
    );
    out.flush()
}
