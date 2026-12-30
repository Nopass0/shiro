//! Офлайн-проверка реального разбора на искусственных списках.
//! Вход и выход построчно через stdin/stdout. Окно и документы не открывает.
use std::io::{self, BufRead};

const AGAIN: &str = "syntax";
const AMBIGUOUS: &str = "list";

#[path = "../src/deskwork/sheet/folder/voice/parse.rs"]
mod parse;

fn main() -> io::Result<()> {
    for row in io::stdin().lock().lines() {
        let row = row?;
        if row.len() > 4096 || row.contains(['/', '\\', '\0']) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut columns = row.split('\t');
        let phrase = columns.next().ok_or(io::ErrorKind::InvalidData)?;
        let names = columns.collect::<Vec<_>>();
        if !(1..=64).contains(&names.len()) || names.iter().any(|s| s.is_empty()) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let parse = |short| parse::classify(phrase, names.iter().copied(), short);
        let old = parse(false);
        let updated = parse(true);
        let current = parse::suggestion(phrase, names.iter().copied());
        if let Ok((_, query)) = &current {
            assert!(parse::optional_preview(query).is_ok());
        }
        assert!(current == old || current == updated);
        for proposal in [old, updated, current] {
            match proposal {
                Ok((k, command)) => println!("{}\t{command}", names[k]),
                Err(kind) => println!("{kind}"),
            }
        }
    }
    Ok(())
}
