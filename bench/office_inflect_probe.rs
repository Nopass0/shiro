//! Проверить ядро ранжирования на парах из учебного словаря без интерфейса.
#[path = "../src/deskwork/sheet/compare/inflect.rs"]
mod inflect;
use std::io::{stdin, BufRead};

fn main() {
    for row in stdin().lock().lines().map(Result::unwrap) {
        let (x, y) = row.split_once('\t').unwrap();
        if let Some(score) = inflect::score(x, y) {
            println!("{score:.8}");
        } else {
            println!("-");
        }
    }
}
