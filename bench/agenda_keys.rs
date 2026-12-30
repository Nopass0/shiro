//! Feed the exact desktop resolver a single test file per task.
#[allow(dead_code)]
#[path = "../src/reader/spoken.rs"]
mod spoken;
use spoken::{quote, split, Names, Outcome};
use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split('\t');
        let q = fields.next().unwrap();
        let Some((prefix, heard)) = split(q) else {
            println!("NONE");
            continue;
        };
        if spoken::target(&quote(prefix, heard)).is_none() {
            println!("NONE");
            continue;
        }
        let mut list = Names::default();
        for field in fields {
            list.add(field)
        }
        match list.offered(heard) {
            Outcome::Single(name) => println!("AUTO\t{}", quote(prefix, &name)),
            Outcome::Ask(options) => println!(
                "ASK\t{}",
                options
                    .iter()
                    .map(|s| quote(prefix, s))
                    .collect::<Vec<_>>()
                    .join("\t")
            ),
            Outcome::Missing => println!("MISS"),
            Outcome::Many => println!("MANY"),
        }
    }
}
