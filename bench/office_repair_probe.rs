//! Реальный строгий разбор и признаки для обучения. Только stdin и stdout.
use std::io::{self, BufRead};
const AGAIN: &str = "ask";
const AMBIGUOUS: &str = "list";
#[path = "../src/deskwork/sheet/folder/voice/parse.rs"]
mod parse;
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
            Ok((index, request)) => println!("ok\t{}\t{request}", names[index]),
            Err(AMBIGUOUS) => println!("list"),
            Err(_) => {
                print!("ask");
                for c in repair::candidates(text, &names) {
                    print!(
                        "\t{}\t{}\t{}\t{}\t{}",
                        names[c.index], c.query, c.heard, c.suggested, c.distance
                    );
                    for v in c.input {
                        print!("\t{v}")
                    }
                }
                println!()
            }
        }
    }
    Ok(())
}
