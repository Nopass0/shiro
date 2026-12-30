//! Драйвер сравнения использует тот же модуль, что и клиент. Числовых строк нет.
#[path = "../src/deskwork/sheet/compare/memory.rs"]
mod memory;

use memory::{Columns, Mapping, Memory};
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

fn main() {
    let mut input = stdin().lock().lines().map(Result::unwrap);
    while let Some(keys) = input.next() {
        let [a, b, c, d] = <[usize; 4]>::try_from(
            keys.split('\t')
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let selected = [[a, b], [c, d]];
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
