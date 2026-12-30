//! Самостоятельная сверка результата приложения с оценкой обучающего кода.
use std::io::{self, BufRead};
const AGAIN: &str = "ask";
const AMBIGUOUS: &str = "list";
#[path = "../src/deskwork/sheet/folder/voice/parse.rs"]
mod parse;
#[path = "../src/deskwork/sheet/folder/voice/rank.rs"]
mod rank;
#[path = "../src/deskwork/sheet/folder/voice/repair.rs"]
mod repair;

fn main() -> io::Result<()> {
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.len() > 4096 || line.contains(['\0', '/', '\\']) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut parts = line.split('\t');
        let text = parts.next().ok_or(io::ErrorKind::InvalidInput)?;
        let names = parts.collect::<Vec<_>>();
        if !(1..=64).contains(&names.len()) || names.iter().any(|q| q.is_empty()) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        match parse::suggestion(text, names.iter().copied()) {
            Ok((index, query)) => println!("{}\t{query}", names[index]),
            Err(AMBIGUOUS) => println!("-"),
            Err(_) => {
                if let Some(c) = rank::propose(text, &names) {
                    assert!(c.distance > 0 && !c.heard.is_empty() && !c.suggested.is_empty());
                    println!("{}\t{}", names[c.index], c.query)
                } else {
                    println!("-")
                }
            }
        }
    }
    Ok(())
}
