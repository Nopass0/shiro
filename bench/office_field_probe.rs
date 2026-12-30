//! Читаем те же слова и полностью повторяем рабочий расчёт без egui.
#[path = "../src/deskwork/sheet/compare/roles.rs"]
mod roles;
use std::io::{stdin, BufRead};
fn main() {
    for line in stdin().lock().lines().map(Result::unwrap) {
        let (role, title) = line.split_once('\t').unwrap();
        let class =
            roles::predict(&title.split_whitespace().collect::<Vec<_>>(), role == "v").unwrap();
        println!("{}\t{:.8}", class.id, class.score);
    }
}
