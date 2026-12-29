//! Standalone probe of the client encoder on one raw RGB frame via stdio.
#[path = "../src/watch/runs.rs"]
mod runs;

use std::io::{self, Read, Write};
use std::time::Instant;

fn main() -> io::Result<()> {
    let mut frame = Vec::new();
    let limit = 3 * 2_073_600;
    io::stdin().take(limit + 1).read_to_end(&mut frame)?;
    assert!(!frame.is_empty() && frame.len() as u64 <= limit && frame.len() % 3 == 0);
    let encoded = runs::encode(&frame);
    let mut ns = [0u64; 9];
    for elapsed in &mut ns {
        let start = Instant::now();
        let trial = runs::encode(std::hint::black_box(&frame));
        *elapsed = start.elapsed().as_nanos() as u64;
        assert_eq!(trial, encoded);
    }
    ns.sort_unstable();
    let mut out = io::stdout().lock();
    out.write_all(&ns[4].to_le_bytes())?;
    out.write_all(encoded.as_deref().unwrap_or_default())
}
