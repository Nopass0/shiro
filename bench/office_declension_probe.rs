//! Пары и грамматические признаки без журналирования содержимого.
#[path = "../src/deskwork/sheet/compare/declension.rs"]
mod declension;
use std::io::{stdin, stdout, BufRead, BufWriter, Write};

fn main() {
    let mut out = BufWriter::new(stdout().lock());
    for row in stdin().lock().lines().map(Result::unwrap) {
        let (a, b) = row.split_once('\t').unwrap();
        let (x, y) = declension::pair(a, b).unwrap_or_default();
        writeln!(out, "{x}\t{y}").unwrap();
    }
}
