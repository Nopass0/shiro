//! Позиции по двум словам без записи содержания.
#[path = "../src/deskwork/sheet/compare/declension.rs"]
mod declension;
#[path = "../src/deskwork/sheet/compare/word_order.rs"]
mod word_order;
use std::io::{stdin, stdout, BufRead, BufWriter, Write};
use word_order::{raw, role, Method, MODEL};
fn main() {
    let mut out = BufWriter::new(stdout().lock());
    for row in stdin().lock().lines().map(Result::unwrap) {
        let (x, y) = row.split_once('\t').unwrap();
        writeln!(out, "{}\t{}", raw(x, y, MODEL), role(x, y, Method::Joint)).unwrap();
    }
}
