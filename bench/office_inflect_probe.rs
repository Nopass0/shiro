//! Проверить ядро ранжирования на парах из учебного словаря без интерфейса.
#[path = "../src/deskwork/sheet/compare/inflect.rs"]
mod inflect;
use std::io::{stdin, BufRead};

fn main() {
    let accepted = std::env::args().nth(1).as_deref() == Some("--decision");
    for row in stdin().lock().lines().map(Result::unwrap) {
        let (x, y) = row.split_once('\t').unwrap();
        if accepted {
            println!("{}", u8::from(inflect::agrees(x, y)));
        } else if let Some(score) = inflect::score(x, y) {
            println!("{score:.8}");
        } else {
            println!("-");
        }
    }
}
