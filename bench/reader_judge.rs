//! Complete retrieval plus counterfactual retrieval leaving out the correct
//! document. Keep IDF fixed to simulate a missing index entry during fit.
//! The separate runtime benchmark constructs genuinely disjoint documents.
#![allow(dead_code)]
#[path = "../src/reader/focus.rs"]
mod focus;
#[path = "../src/reader/judge.rs"]
mod judge;
#[path = "../src/reader/rank.rs"]
mod rank;
#[path = "../src/reader/span.rs"]
mod span;
use rank::*;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
};
fn main() -> std::io::Result<()> {
    let dir = PathBuf::from(std::env::args_os().nth(1).expect("directory"));
    let inputs = BufReader::new(File::open(dir.join("lines.txt"))?)
        .lines()
        .collect::<Result<Vec<_>, _>>()?;
    let mut freq = Freq::default();
    let mut lookup = HashMap::<u64, Vec<usize>>::new();
    let mut words = vec![];
    for (i, text) in inputs.iter().enumerate() {
        let mut w = vec![];
        tokenize(text, &mut w);
        freq.count(&w);
        for x in &w {
            let docs = lookup.entry(x.stem).or_default();
            if docs.last() != Some(&i) {
                docs.push(i);
            }
        }
        words.push(w);
    }
    freq.freeze();
    let mut marks = vec![usize::MAX; words.len()];
    let mut out = BufWriter::new(File::create(dir.join("proposals.f32"))?);
    let net = include_bytes!("../models/reader.bin");
    let model: [f32; WEIGHTS] =
        std::array::from_fn(|i| f32::from_le_bytes(net[i * 4..4 * i + 4].try_into().unwrap()));
    for (k, line) in BufReader::new(File::open(dir.join("queries.tsv"))?)
        .lines()
        .enumerate()
    {
        let line = line?;
        let (goal, query) = line.split_once('\t').unwrap();
        let goal = goal.parse::<usize>().unwrap();
        let Ok(q) = Question::new(query, &freq) else {
            continue;
        };
        let mut candidates = vec![];
        for key in &q.keys {
            if let Some(docs) = lookup.get(&key.stem) {
                for &i in docs {
                    if marks[i] == k {
                        continue;
                    }
                    marks[i] = k;
                    if let Some(item) = q.score(&words[i]) {
                        candidates.push((i, item));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| b.1.score.total_cmp(&a.1.score).then(a.0.cmp(&b.0)));
        candidates.truncate(TOP + 1);
        for (_, h) in &mut candidates {
            h.score = neural(h, &model);
        }
        for missing in [false, true] {
            let mut items = candidates
                .iter()
                .filter(|(i, _)| !missing || *i != goal)
                .take(TOP)
                .collect::<Vec<_>>();
            items.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
            let Some(&(i, item)) = items.first().copied() else {
                continue;
            };
            let text = &inputs[i];
            let Some((s, p)) = focus::choose(query, text) else {
                continue;
            };
            let excerpt = &text[s.clone()];
            let Some((a, b)) = span::proposal(query, excerpt) else {
                continue;
            };
            let x = judge::features(
                &q,
                &item,
                items.iter().skip(1).map(|r| r.1.score),
                excerpt,
                p,
                b,
            );
            let fields = [
                k as f32,
                i as f32,
                missing as u8 as f32,
                (s.start + a.start) as f32,
                (s.start + a.end) as f32,
            ];
            for v in fields.into_iter().chain(x) {
                out.write_all(&v.to_le_bytes())?;
            }
        }
    }
    out.flush()
}
