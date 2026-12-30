//! Local one-shot visual search. The caller may keep the crop in RAM for
//! one foreground-window session. No OCR, file or input API is used here.
use std::cmp::{max, min};

pub type BoxPx = [usize; 4]; // half-open, in the unscaled RGB image
pub const SIDE: usize = 12;
pub const GRID: usize = SIDE * SIDE;
const LIMIT: usize = 8192;
const MAX_PIXELS: usize = 2_073_600;
const MAX_SIDE: usize = 3840;
const MAX_CROP: usize = 144;
const MIN_CROP: usize = 12;

#[derive(Clone, Copy)]
pub struct View<'a> {
    rgb: &'a [u8],
    w: usize,
    h: usize,
}

impl<'a> View<'a> {
    pub fn new(rgb: &'a [u8], w: usize, h: usize) -> Option<Self> {
        if min(w, h) < MIN_CROP
            || max(w, h) > MAX_SIDE
            || w * h > MAX_PIXELS
            || rgb.len() != w * h * 3
        {
            return None;
        }
        Some(Self { rgb, w, h })
    }
    #[inline(always)]
    fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }
    fn contains(&self, [l, t, r, b]: BoxPx) -> bool {
        l < r && t < b && r <= self.w && b <= self.h
    }
}

fn width(b: BoxPx) -> usize {
    b[2] - b[0]
}
fn height(b: BoxPx) -> usize {
    b[3] - b[1]
}

#[inline(always)]
fn distance(a: [u8; 3], b: [u8; 3]) -> u8 {
    max(
        a[0].abs_diff(b[0]),
        max(a[1].abs_diff(b[1]), a[2].abs_diff(b[2])),
    )
}

fn background(v: &View, b: BoxPx) -> [u8; 3] {
    let mut pixels = [[0_u8; 16]; 3];
    let [l, t, r, bt] = b;
    let mut p = 0;
    for i in 0..4 {
        let x = l + (width(b) - 1) * i / 3;
        let y = t + (height(b) - 1) * i / 3;
        for (xx, yy) in [(x, t), (x, bt - 1), (l, y), (r - 1, y)] {
            for (channel, value) in pixels.iter_mut().zip(v.pixel(xx, yy)) {
                channel[p] = value;
            }
            p += 1;
        }
    }
    pixels.map(|mut row| *row.select_nth_unstable(8).1)
}

#[derive(Clone)]
pub struct Mark {
    pub bounds: BoxPx,
    pub shape: [f32; GRID],
    pub bg: [u8; 3],
    pub ink: [u8; 3],
    pub mass: f32,
    pub edge: f32,
}

impl Mark {
    // Integrate each pixel over a 12 by 12 lattice. A one-pixel stem that
    // straddles two cells contributes a proportionate amount to each.
    pub(super) fn describe(v: &View, b: BoxPx) -> Option<Self> {
        if !v.contains(b) || min(width(b), height(b)) < 4 || max(width(b), height(b)) > MAX_CROP + 8
        {
            return None;
        }
        let bg = background(v, b);
        let mut contrast = 0;
        let mut ink = bg;
        let mut bounds = [b[2], b[3], b[0], b[1]];
        for y in b[1]..b[3] {
            for x in b[0]..b[2] {
                let p = v.pixel(x, y);
                let d = distance(p, bg);
                if d > contrast {
                    contrast = d;
                    ink = p;
                }
            }
        }
        if contrast < 36 {
            return None;
        }
        let cut = max(19, contrast / 4);
        let mut border = 0;
        let mut total = 0;
        for y in b[1]..b[3] {
            for x in b[0]..b[2] {
                if distance(v.pixel(x, y), bg) >= cut {
                    bounds[0] = min(x, bounds[0]);
                    bounds[1] = min(y, bounds[1]);
                    bounds[2] = max(x + 1, bounds[2]);
                    bounds[3] = max(y + 1, bounds[3]);
                    total += 1;
                    if x == b[0] || x + 1 == b[2] || y == b[1] || y + 1 == b[3] {
                        border += 1;
                    }
                }
            }
        }
        if total < 14 || min(width(bounds), height(bounds)) < 5 {
            return None;
        }
        let w = width(bounds);
        let h = height(bounds);
        if max(w, h) > 5 * min(w, h) {
            return None;
        }
        let mut shape = [0_f32; GRID];
        for y in 0..h {
            let top = y * SIDE;
            let bot = top + SIDE;
            for x in 0..w {
                let val = distance(v.pixel(bounds[0] + x, bounds[1] + y), bg);
                if val < 10 {
                    continue;
                }
                let left = x * SIDE;
                let right = left + SIDE;
                for j in top / h..=(bot - 1) / h {
                    let vertical = min(bot, (j + 1) * h) - max(top, j * h);
                    for i in left / w..=(right - 1) / w {
                        let horizontal = min(right, (i + 1) * w) - max(left, i * w);
                        shape[j * SIDE + i] += (vertical * horizontal * val as usize) as f32;
                    }
                }
            }
        }
        let norm = 1. / (contrast as usize * w * h) as f32;
        for z in &mut shape {
            *z *= norm;
        }
        let mass = shape.iter().sum::<f32>() / GRID as f32;
        if !(0.033..=0.925).contains(&mass) {
            return None;
        }
        let edge = border as f32 / (2 * (width(b) + height(b)) - 4) as f32;
        Some(Mark {
            bounds,
            shape,
            bg,
            ink,
            mass,
            edge,
        })
    }
}

#[derive(Clone)]
pub struct Example {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    first: usize,
    second: usize,
    pub mark: Mark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exact {
    No,
    One(BoxPx),
    Multiple,
    Incomplete,
}

impl Example {
    pub fn learn(v: &View, b: BoxPx) -> Option<Self> {
        if !v.contains(b)
            || min(width(b), height(b)) < MIN_CROP
            || max(width(b), height(b)) > MAX_CROP
        {
            return None;
        }
        let mark = Mark::describe(v, b)?;
        if mark.edge > 0.32 {
            return None;
        }
        let w = width(b);
        let h = height(b);
        let mut pixels = Vec::with_capacity(3 * w * h);
        for row in b[1]..b[3] {
            pixels.extend_from_slice(&v.rgb[(row * v.w + b[0]) * 3..(row * v.w + b[2]) * 3]);
        }
        let first = pixels
            .chunks_exact(3)
            .enumerate()
            .max_by_key(|(_, val)| distance([val[0], val[1], val[2]], mark.bg))?
            .0;
        // Adjacent strong opposition rejects flat backgrounds with one or two probes.
        let second = pixels
            .chunks_exact(3)
            .enumerate()
            .min_by_key(|(i, val)| {
                let dist = (*i % w).abs_diff(first % w) + (*i / w).abs_diff(first / w);
                distance([val[0], val[1], val[2]], mark.bg) as usize * 8 + dist
            })?
            .0;
        Some(Self {
            pixels,
            width: w,
            height: h,
            first,
            second,
            mark,
        })
    }

    pub fn exact(&self, v: &View, client: BoxPx) -> Exact {
        if !v.contains(client) {
            return Exact::Incomplete;
        }
        if self.width > width(client) || self.height > height(client) {
            return Exact::No;
        }
        let mut seen = None;
        let mut budget = 12_000_000usize;
        let row_len = 3 * self.width;
        let a = (self.first / self.width * v.w + self.first % self.width) * 3;
        let b = (self.second / self.width * v.w + self.second % self.width) * 3;
        let p = &self.pixels[self.first * 3..][..3];
        let q = &self.pixels[self.second * 3..][..3];
        for y in client[1]..=client[3] - self.height {
            'candidate: for x in client[0]..=client[2] - self.width {
                let i = 3 * (y * v.w + x);
                if &v.rgb[i + a..i + a + 3] != p || &v.rgb[i + b..i + b + 3] != q {
                    continue;
                }
                for r in 0..self.height {
                    let begin = i + 3 * v.w * r;
                    if budget < row_len {
                        return Exact::Incomplete;
                    }
                    budget -= row_len;
                    if v.rgb[begin..begin + row_len] != self.pixels[r * row_len..][..row_len] {
                        continue 'candidate;
                    }
                }
                let region = [x, y, x + self.width, y + self.height];
                if seen.is_some() {
                    return Exact::Multiple;
                }
                seen = Some(region);
            }
        }
        seen.map_or(Exact::No, Exact::One)
    }
}

#[derive(Clone, Copy)]
struct Run {
    l: usize,
    r: usize,
    label: usize,
}
fn root(labels: &mut [usize], mut i: usize) -> usize {
    while labels[i] != i {
        labels[i] = labels[labels[i]];
        i = labels[i];
    }
    i
}
fn union(b: &mut BoxPx, other: BoxPx) {
    b[0] = min(b[0], other[0]);
    b[1] = min(b[1], other[1]);
    b[2] = max(b[2], other[2]);
    b[3] = max(b[3], other[3]);
}

// Store horizontal runs of edge pixels once, re-use them at several linkage radii.
fn edges(v: &View, b: BoxPx) -> Option<Vec<Vec<Run>>> {
    let mut rows = Vec::with_capacity(height(b));
    let mut count = 0usize;
    for y in b[1]..b[3] {
        let mut row = Vec::new();
        let mut start = None;
        let scan = &v.rgb[(y * v.w + b[0]) * 3..(y * v.w + b[2]) * 3];
        let prior = if y == b[1] {
            scan
        } else {
            &v.rgb[((y - 1) * v.w + b[0]) * 3..((y - 1) * v.w + b[2]) * 3]
        };
        let mut last = [scan[0], scan[1], scan[2]];
        for (x, (p, top)) in scan.chunks_exact(3).zip(prior.chunks_exact(3)).enumerate() {
            let value = [p[0], p[1], p[2]];
            if max(
                distance(last, value),
                distance(value, [top[0], top[1], top[2]]),
            ) >= 25
            {
                start.get_or_insert(x + b[0]);
            } else if let Some(l) = start.take() {
                row.push(Run {
                    l,
                    r: b[0] + x,
                    label: 0,
                });
            }
            last = value;
        }
        if let Some(l) = start {
            row.push(Run {
                l,
                r: b[2],
                label: 0,
            });
        }
        count += row.len();
        if count > 132_000 {
            return None;
        }
        rows.push(row);
    }
    Some(rows)
}

fn components(rows: &[Vec<Run>], top: usize, gap: usize, out: &mut Vec<BoxPx>) -> Option<()> {
    if gap > 10 {
        return None;
    }
    let mut boxes = Vec::<BoxPx>::new();
    let mut labels = Vec::new();
    let mut prev = vec![Vec::<Run>::new(); gap + 1];
    let mut current = Vec::<Run>::new();
    for (j, row) in rows.iter().enumerate() {
        current.clear();
        for r in row {
            match current.last_mut() {
                Some(earlier) if earlier.r + gap >= r.l => earlier.r = r.r,
                _ => current.push(*r),
            }
        }
        let mut indices = [0usize; 11];
        for r in &mut current {
            let y = j + top;
            let mut label = None;
            for (k, pr) in prev.iter().enumerate() {
                let at = &mut indices[k];
                while *at < pr.len() && pr[*at].r + gap < r.l {
                    *at += 1;
                }
                for s in pr[*at..].iter().take_while(|s| s.l <= r.r + gap) {
                    let next = root(&mut labels, s.label);
                    if let Some(old) = label {
                        if next != old {
                            let other = boxes[next];
                            union(&mut boxes[old], other);
                            labels[next] = old;
                        }
                    } else {
                        label = Some(next);
                    }
                }
            }
            let now = [r.l, y, r.r, y + 1];
            match label {
                Some(i) => {
                    union(&mut boxes[i], now);
                    r.label = i;
                }
                None => {
                    let i = boxes.len();
                    if i > 48_000 {
                        return None;
                    }
                    r.label = i;
                    labels.push(i);
                    boxes.push(now);
                }
            }
        }
        let index = j % prev.len();
        std::mem::swap(&mut prev[index], &mut current);
    }
    for (i, &b) in boxes.iter().enumerate() {
        if labels[i] == i
            && min(width(b), height(b)) >= 5
            && max(width(b), height(b)) <= MAX_CROP + 4
        {
            out.push(b);
        }
    }
    Some(())
}

fn ratio(x: usize, y: usize) -> f32 {
    min(x, y) as f32 / max(x, y) as f32
}
pub fn landmarks(v: &View, client: BoxPx, ex: &Mark) -> Option<Vec<Mark>> {
    landmarks_with(v, client, ex, &[0, 2, 4])
}

pub fn landmarks_with(v: &View, client: BoxPx, ex: &Mark, gaps: &[usize]) -> Option<Vec<Mark>> {
    if !v.contains(client) {
        return None;
    }
    let rows = edges(v, client)?;
    let mut boxes = Vec::new();
    for &gap in gaps {
        components(&rows, client[1], gap, &mut boxes)?;
    }
    boxes.sort_unstable();
    boxes.dedup();
    let mut marks = Vec::new();
    let mut budget = 3_500_000usize;
    for b in boxes {
        if ratio(width(b), width(ex.bounds)) < 0.40 || ratio(height(b), height(ex.bounds)) < 0.40 {
            continue;
        }
        let area = [
            max(client[0], b[0].saturating_sub(2)),
            max(client[1], b[1].saturating_sub(2)),
            min(client[2], b[2] + 2),
            min(client[3], b[3] + 2),
        ];
        budget = budget.checked_sub(width(area) * height(area))?;
        if let Some(mark) = Mark::describe(v, area) {
            if mark.edge < 0.32 {
                marks.push(mark);
                if marks.len() > LIMIT {
                    return None;
                }
            }
        }
    }
    marks.sort_unstable_by_key(|m| m.bounds);
    marks.dedup_by_key(|m| m.bounds);
    Some(marks)
}

pub const FEATURES: usize = 36;

fn moments<const N: usize>(a: &Mark, b: &Mark) -> [f32; 3] {
    let mut x = [0f32; N];
    let mut y = [0f32; N];
    let size = match N {
        36 => 6,
        16 => 4,
        9 => 3,
        _ => unreachable!(),
    };
    for k in 0..GRID {
        let j = (k / SIDE * size / SIDE) * size + (k % SIDE * size / SIDE);
        x[j] += a.shape[k];
        y[j] += b.shape[k];
    }
    let mean_x = a.mass * (GRID / N) as f32;
    let mean_y = b.mass * (GRID / N) as f32;
    let mut diff = 0.;
    let mut xx = 0.;
    let mut yy = 0.;
    let mut xy = 0.;
    let mut mass = 0.;
    for i in 0..N {
        let (u, v) = (x[i] - mean_x, y[i] - mean_y);
        xx += u * u;
        yy += v * v;
        xy += u * v;
        diff += (x[i] - y[i]).abs();
        mass += (x[i] / a.mass - y[i] / b.mass).abs();
    }
    [
        xy / (xx * yy).max(0.00001).sqrt(),
        diff / GRID as f32,
        mass / GRID as f32,
    ]
}

fn excess(x: &[f32; GRID], y: &[f32; GRID]) -> f32 {
    let mut z = 0.;
    for i in 0..GRID {
        if x[i] <= y[i] {
            continue;
        }
        let mut neighbor = y[i];
        if i >= SIDE {
            neighbor = neighbor.max(y[i - SIDE]);
        }
        if i + SIDE < GRID {
            neighbor = neighbor.max(y[i + SIDE]);
        }
        if i % SIDE != 0 {
            neighbor = neighbor.max(y[i - 1]);
        }
        if i % SIDE != SIDE - 1 {
            neighbor = neighbor.max(y[i + 1]);
        }
        z += (x[i] - neighbor).max(0.);
    }
    z / GRID as f32
}

pub fn features(a: &Mark, b: &Mark) -> [f32; FEATURES] {
    let (aw, ah) = (width(a.bounds), height(a.bounds));
    let (bw, bh) = (width(b.bounds), height(b.bounds));
    let mut dot = 0.;
    let mut aa = 0.;
    let mut bb = 0.;
    let mut err = 0.;
    let mut sq = 0.;
    let mut overlap = 0.;
    let mut binary = 0.;
    let mut major = 0.;
    let mut by_x = [0f32; SIDE];
    let mut by_y = [0f32; SIDE];
    let mut central = 0.;
    let mut central_err = 0.;
    for (k, (&x, &y)) in a.shape.iter().zip(&b.shape).enumerate() {
        dot += x * y;
        aa += x * x;
        bb += y * y;
        let change = (x - y).abs();
        err += change;
        sq += change * change;
        overlap += x.min(y);
        binary += ((x >= 0.45) != (y >= 0.45)) as u8 as f32;
        major += (change > 0.55) as u8 as f32;
        by_x[k % SIDE] += x - y;
        by_y[k / SIDE] += x - y;
        if (3..9).contains(&(k / SIDE)) && (3..9).contains(&(k % SIDE)) {
            central += x - y;
            central_err += change;
        }
    }
    let n = GRID as f32;
    let avar = (aa - n * a.mass * a.mass).max(0.0001);
    let bvar = (bb - n * b.mass * b.mass).max(0.0001);
    let a_dark =
        a.bg.iter().map(|&x| x as u16).sum::<u16>() > a.ink.iter().map(|&x| x as u16).sum::<u16>();
    let b_dark =
        b.bg.iter().map(|&x| x as u16).sum::<u16>() > b.ink.iter().map(|&x| x as u16).sum::<u16>();
    let p = moments::<36>(a, b);
    let q = moments::<16>(a, b);
    let r = moments::<9>(a, b);
    let u = excess(&a.shape, &b.shape);
    let v = excess(&b.shape, &a.shape);
    [
        dot / (aa * bb).max(1e-8).sqrt(),
        (dot - n * a.mass * b.mass) / (avar * bvar).sqrt(),
        overlap / (n * a.mass.max(b.mass)),
        err / n,
        sq / n,
        binary / n,
        major / n,
        (a.mass - b.mass).abs(),
        a.mass,
        b.mass,
        by_x.iter().map(|e| e.abs()).sum::<f32>() / n,
        by_y.iter().map(|e| e.abs()).sum::<f32>() / n,
        central.abs() / 36.,
        central_err / 36.,
        ratio(aw * bh, ah * bw),
        ratio(aw, bw),
        ratio(ah, bh),
        distance(a.bg, b.bg) as f32 / 255.,
        distance(a.ink, b.ink) as f32 / 255.,
        (a_dark != b_dark) as u8 as f32,
        a.edge,
        b.edge,
        p[0],
        p[1],
        p[2],
        q[0],
        q[1],
        q[2],
        r[0],
        r[1],
        r[2],
        u,
        v,
        u / v.max(0.003).sqrt(),
        v / u.max(0.003).sqrt(),
        (u + v).sqrt(),
    ]
}

pub(super) fn same_region(a: BoxPx, b: BoxPx) -> bool {
    let common = (min(a[2], b[2]).saturating_sub(max(a[0], b[0])))
        * (min(a[3], b[3]).saturating_sub(max(a[1], b[1])));
    2 * common >= min(width(a) * height(a), width(b) * height(b))
}

pub const TERMS: usize = 32;
const fn decode(bytes: &[u8; 148]) -> [f32; 37] {
    let mut result = [0.; 37];
    let mut i = 0;
    while i < 37 {
        let start = i * 4;
        result[i] = f32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ]);
        i += 1;
    }
    result
}
pub(super) const WEIGHTS: [f32; 37] = decode(include_bytes!("../../models/exemplar.bin"));

pub fn score(x: &[f32; FEATURES]) -> f32 {
    let inverse = |i: usize| (1. - x[i]).max(0.);
    let terms = [
        inverse(0),
        inverse(1),
        inverse(2),
        x[3],
        x[4],
        x[5],
        x[6],
        x[7],
        x[10],
        x[11],
        x[12],
        x[13],
        inverse(14),
        inverse(15),
        inverse(16),
        inverse(22),
        x[23],
        x[24],
        inverse(25),
        x[26],
        x[27],
        inverse(28),
        x[29],
        x[30],
        x[31] + x[32],
        x[31].min(x[32]),
        x[35],
        (x[24] * x[27]).sqrt(),
        (x[24] * x[30]).sqrt(),
        (x[27] * x[30]).sqrt(),
        x[24].min(x[27]),
        inverse(22).min(inverse(25)),
    ];
    -terms
        .iter()
        .zip(&WEIGHTS[..TERMS])
        .map(|(x, c)| x * c)
        .sum::<f32>()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    // Even this state only requests the user's review. It grants no input.
    Precise(BoxPx),
    Similar(BoxPx),
    Unknown,
    Ambiguous,
    Limit,
}

pub fn decide(direct: Exact, items: &[(BoxPx, f32)]) -> Decision {
    let precise = match direct {
        Exact::One(b) => Some(b),
        Exact::No => None,
        Exact::Multiple => return Decision::Ambiguous,
        Exact::Incomplete => return Decision::Limit,
    };
    let mut top = f32::NEG_INFINITY;
    let mut best = [0; 4];
    for &(b, z) in items {
        if !z.is_finite() {
            return Decision::Limit;
        }
        if z > top {
            top = z;
            best = b;
        }
    }
    if !top.is_finite() {
        return Decision::Unknown;
    }
    let mut rival = f32::NEG_INFINITY;
    let mut alternative = f32::NEG_INFINITY;
    for &(b, z) in items {
        if !same_region(best, b) {
            rival = rival.max(z);
        }
        if precise.is_some_and(|target| !same_region(target, b)) {
            alternative = alternative.max(z);
        }
    }
    let gap = top - rival;
    if let Some(target) = precise {
        if alternative >= WEIGHTS[32] || gap < WEIGHTS[34] || !same_region(best, target) {
            return Decision::Ambiguous;
        }
        if top >= WEIGHTS[33] {
            return Decision::Precise(target);
        }
    } else if top >= WEIGHTS[35] {
        return if gap >= WEIGHTS[36] {
            Decision::Similar(best)
        } else {
            Decision::Ambiguous
        };
    }
    Decision::Unknown
}

impl Example {
    pub fn search(&self, v: &View, client: BoxPx) -> Decision {
        let direct = self.exact(v, client);
        match direct {
            Exact::Multiple => return Decision::Ambiguous,
            Exact::Incomplete => return Decision::Limit,
            _ => {}
        }
        let Some(options) = landmarks(v, client, &self.mark) else {
            return Decision::Limit;
        };
        let scored = options
            .iter()
            .map(|m| (m.bounds, score(&features(&self.mark, m))))
            .collect::<Vec<_>>();
        decide(direct, &scored)
    }
}
