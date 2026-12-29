//! Bounded, lossless transport for read-only GUI hints. Each four-byte
//! record is an unsigned length (1..=255) followed by the original RGB.
pub(crate) fn encode(rgb: &[u8]) -> Option<Vec<u8>> {
    if rgb.len() % 3 != 0 {
        return None;
    }
    // Sampling may reject an image early, never accept it. Require at least
    // a 3x reduction after the exact scan, even on adversarial patterns.
    let budget = rgb.len() / 12;
    let sample = rgb.windows(6).step_by(3 * 257);
    let limit = sample.len() / 4;
    if sample.filter(|p| p[..3] != p[3..]).nth(limit).is_some() {
        return None;
    }
    let mut out = Vec::with_capacity(budget * 4);
    let mut pixels = rgb.chunks_exact(3);
    let mut color = pixels.next()?;
    let mut count = 1u8;
    let mut flush = |count, color: &[u8]| {
        if out.len() >= budget * 4 {
            return None;
        }
        out.push(count);
        out.extend_from_slice(color);
        Some(())
    };
    for next in pixels {
        if color == next && count < u8::MAX {
            count += 1;
        } else {
            flush(count, color)?;
            color = next;
            count = 1;
        }
    }
    flush(count, color)?;
    Some(out)
}
