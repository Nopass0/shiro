//! Драйвер сравнения использует тот же модуль, что и клиент. Числовых строк нет.
#[path = "../src/deskwork/sheet/compare/memory.rs"]
mod memory;

use memory::{Columns, Mapping, Memory, Profiles, Transfer};
use std::io::{stdin, BufRead};
use std::time::Instant;

struct Source {
    headers: Vec<String>,
    units: Vec<Option<String>>,
}
impl Source {
    fn read(line: &str) -> Self {
        let mut headers = vec![];
        let mut units = vec![];
        for item in line.split('\t') {
            let (title, unit) = item.split_once('\x1f').unwrap();
            headers.push(title.to_owned());
            units.push((unit != "?").then(|| unit.to_owned()));
        }
        Self { headers, units }
    }
    fn columns(&self) -> Columns<'_> {
        Columns {
            headers: &self.headers,
            units: &self.units,
        }
    }
}

fn record(map: Option<Mapping>) -> String {
    map.map(|[[a, b], [c, d]]| format!("{a},{b},{c},{d}"))
        .unwrap_or_else(|| "-".to_string())
}

fn read_choice(line: &str) -> Mapping {
    let [a, b, c, d] = <[usize; 4]>::try_from(
        line.split('\t')
            .map(|s| s.parse().unwrap())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    [[a, b], [c, d]]
}

fn two_profiles(mut input: impl Iterator<Item = String>) {
    while let Some(keys) = input.next() {
        let first = read_choice(&keys);
        let old: [Source; 2] = std::array::from_fn(|_| Source::read(&input.next().unwrap()));
        let second = read_choice(&input.next().unwrap());
        let new: [Source; 2] = std::array::from_fn(|_| Source::read(&input.next().unwrap()));
        let query: [Source; 2] = std::array::from_fn(|_| Source::read(&input.next().unwrap()));
        let x = old.each_ref().map(Source::columns);
        let y = new.each_ref().map(Source::columns);
        let z = query.each_ref().map(Source::columns);
        let old = Memory::train(x, first).unwrap();
        let new = Memory::train(y, second).unwrap();
        let baseline = old.predict(z);
        let replaced = new.predict(z);
        let mut profiles = Profiles::one(old);
        let initial = profiles.inspect(y);
        let start = Instant::now();
        let added = profiles.add(y, second);
        let fit = start.elapsed().as_nanos();
        let start = Instant::now();
        let answer = profiles.inspect(z);
        let predict = start.elapsed().as_nanos();
        let why = |v: Transfer| match v {
            Transfer::Ready(_) => 0,
            Transfer::Uncertain(mask) | Transfer::SameTaskOnly(_, mask) => mask,
            Transfer::Conflict => 16,
            Transfer::Empty => 17,
        };
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            added,
            profiles.count(),
            record(baseline),
            record(replaced),
            record(answer.mapping()),
            why(initial),
            why(answer),
            fit,
            predict,
            record(answer.after_confirmation())
        );
    }
}
fn main() {
    let mut input = stdin().lock().lines().map(Result::unwrap);
    if std::env::args().nth(1).as_deref() == Some("--profiles") {
        two_profiles(input);
        return;
    }
    while let Some(keys) = input.next() {
        let selected = read_choice(&keys);
        let example: [Source; 2] = std::array::from_fn(|_| Source::read(&input.next().unwrap()));
        let target: [Source; 2] = std::array::from_fn(|_| Source::read(&input.next().unwrap()));
        let x = example.each_ref().map(Source::columns);
        let y = target.each_ref().map(Source::columns);
        let start = Instant::now();
        let model = Memory::train(x, selected);
        let fit = start.elapsed().as_nanos();
        let start = Instant::now();
        let suggested = model.as_ref().and_then(|m| m.predict(y));
        let infer = start.elapsed().as_nanos();
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}",
            model.is_some(),
            record(suggested),
            fit,
            infer,
            record(memory::cosine_only(x, selected, y)),
            record(memory::stems_only(x, selected, y))
        );
    }
}
