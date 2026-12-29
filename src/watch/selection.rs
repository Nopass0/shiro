//! Verify evidence for a post-click selected row, never locate a target.
//! A selected list often changes both foreground and background, including
//! the way anti-aliased text is composited. A changed area alone is weak
//! evidence: a different record can be painted at the same coordinates.
use super::frame::{Bounds, Frame, Hit};

fn difference(a: [u8; 3], b: [u8; 3]) -> u8 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

// For a grayscale original, two equal intensities of the glyph have to
// transform the same way. Accept the font renderer's nonlinear blending,
// but never discard a stroke, create a stroke, or ignore a changed digit.
fn cell(before: &Frame, after: &Frame, bounds: Bounds, paper: [u8; 3], highlight: [u8; 3]) -> bool {
    let Some([l, t, r, b]) = before.region(bounds) else {
        return false;
    };
    if (r - l) * (b - t) > 100_000 {
        return false;
    }
    // A selected row may have a dotted focus border at either outer
    // edge. Only trim a complete alternating XOR line on blank paper
    // separated from the first stroke by an unchanged blank column.
    let focus = |x: u32, inside: u32| {
        let pair = [after.rgb.get_pixel(x, t).0, after.rgb.get_pixel(x, t + 1).0];
        b - t >= 8
            && pair.contains(&highlight)
            && pair.contains(&highlight.map(|v| !v))
            && (t..b).all(|y| {
                before.rgb.get_pixel(x, y).0 == paper
                    && before.rgb.get_pixel(inside, y).0 == paper
                    && after.rgb.get_pixel(inside, y).0 == highlight
                    && after.rgb.get_pixel(x, y).0 == pair[((y - t) % 2) as usize]
            })
    };
    let l = l + u32::from(focus(l, l + 1));
    let r = r - u32::from(focus(r - 1, r - 2));
    let mut map = [None; 256];
    let mut dark = 0;
    let mut background = 0;
    for y in t..b {
        let old = |x| before.rgb.get_pixel(x, y).0;
        let new = |x| after.rgb.get_pixel(x, y).0;
        // A bounding box expands each edge by two pixels. Its margin may
        // include a thin horizontal separator or focus line. Skip only a
        // uniformly blank line or a regular 1-pixel dotted focus pattern.
        if (y - t < 2 || b - y <= 2)
            && difference(old(l), paper) <= 18
            && (l..r).all(|x| old(x) == old(l) && new(x) == new(l + (x - l) % 2))
            && (new(l) == old(l) && new(l + 1) == old(l)
                || [new(l), new(l + 1)].contains(&highlight)
                    && [new(l), new(l + 1)].contains(&highlight.map(|v| !v)))
        {
            continue;
        }
        for x in l..r {
            let a = old(x);
            let b = new(x);
            if a[0] != a[1] || a[1] != a[2] {
                return false;
            }
            if a == paper {
                if b != highlight {
                    return false;
                }
                background += 1;
                continue;
            }
            let ink = difference(a, paper);
            let stroke = difference(b, highlight);
            if ink >= 24 && stroke < 10 || ink < 8 && stroke > 112 {
                return false;
            }
            if ink >= 96 && stroke >= 48 {
                dark += 1;
            }
            let color = map[a[0] as usize].get_or_insert(b);
            if difference(*color, b) > 6 {
                return false;
            }
        }
    }
    // More ink on a light background cannot mean less contrast after the
    // recolouring. This also rejects swaps of one-off antialias shades.
    let mut strongest = 0;
    for color in map.into_iter().rev().flatten() {
        let contrast = difference(color, highlight);
        if contrast.saturating_add(6) < strongest {
            return false;
        }
        strongest = strongest.max(contrast);
    }
    let pixels = (r - l) * (b - t);
    background * 4 >= pixels && dark >= 12 && dark * 2 < pixels
}

pub(crate) fn visible(
    before: &Frame,
    first: &Frame,
    second: &Frame,
    hit: &Hit,
    paper: [u8; 3],
    highlight: [u8; 3],
) -> bool {
    let Some([date, amount]) = hit.compared else {
        return false;
    };
    if before.client != first.client
        || before.rgb.dimensions() != first.rgb.dimensions()
        || first.paint_pending
        || second.paint_pending
        || paper != [255; 3]
        || difference(paper, highlight) < 60
        || !first.unchanged_client(second)
    {
        return false;
    }
    // Allow a small display/theme conversion relative to GetSysColor,
    // but enforce a single exact observed fill for all three fields.
    let Some([l, t, r, b]) = before.region(hit.bounds) else {
        return false;
    };
    let y = (t + b) / 2;
    let Some(fill) = (l..r)
        .filter(|&x| before.rgb.get_pixel(x, y).0 == paper)
        .map(|x| first.rgb.get_pixel(x, y).0)
        .find(|&c| difference(c, highlight) <= 12)
    else {
        return false;
    };
    [hit.bounds, date, amount]
        .into_iter()
        .all(|bounds| cell(before, first, bounds, paper, fill))
}
