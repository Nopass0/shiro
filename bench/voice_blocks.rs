//! Use the desktop's actual area-averaging resampler at the input of our replay.
use std::io::{self, Read, Write};

const RATE: usize = 16000;
#[path = "../src/audio/resample.rs"]
mod resample;

fn main() -> io::Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    let mut x = vec![0u8; 2 * 44100 * 5];
    loop {
        let first = stdin.read(&mut x[..2])?;
        if first == 0 {
            break;
        }
        stdin.read_exact(&mut x[first..])?;
        let mut output = Vec::with_capacity(2 * RATE * 5);
        let mut down = resample::Resample::new(44100);
        for pair in x.chunks_exact(2) {
            let sample = i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.;
            down.push(sample * 32767., |v| output.extend(v.to_le_bytes()));
        }
        assert_eq!(output.len(), 2 * RATE * 5);
        stdout.write_all(&output)?;
        stdout.flush()?;
    }
    Ok(())
}
