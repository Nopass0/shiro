//! Question-conditioned sentence selection. A highlight must always be an
//! actual contiguous source span. Its score never authorizes an action.
#[path = "roles.rs"]
mod roles;
use super::rank::{tokenize, Freq, Question, Word, DIM};
use std::ops::Range;
pub const FEATURES: usize = DIM + 32;
pub const WIDTH: usize = 24;
pub const PARAMS: usize = FEATURES * WIDTH + 2 * WIDTH + 1;
pub type Vector = [f32; FEATURES];

pub fn split(text: &str) -> Vec<Range<usize>> {
    let mut rows = Vec::new();
    let mut start = 0;
    let mut prev = ' ';
    let mut it = text.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let next = it.peek().map(|&(_, c)| c);
        let end = i + c.len_utf8();
        let stop = match c {
            '\n' | ';' | '!' | '?' | '…' => true,
            '.' if next.is_none_or(|x| x.is_whitespace()) => {
                let term = text[start..i]
                    .rsplit(|v: char| !v.is_alphanumeric())
                    .next()
                    .unwrap_or("");
                let abbr = (prev.is_uppercase() && term.chars().count() == 1)
                    || matches!(
                        term,
                        "г" | "гг"
                            | "т"
                            | "н"
                            | "см"
                            | "им"
                            | "др"
                            | "п"
                            | "тыс"
                            | "млн"
                            | "вв"
                            | "ул"
                            | "ок"
                            | "пр"
                            | "тел"
                    );
                !abbr
            }
            _ => false,
        };
        prev = c;
        if stop || next.is_none() {
            let seg = &text[start..end];
            let a = end - seg.trim_start().len();
            let b = start + seg.trim_end().len();
            if a < b && text[a..b].chars().any(|c| c.is_alphanumeric()) {
                rows.push(a..b);
            }
            start = end;
        }
    }
    rows
}

struct Query {
    tokens: Question,
    date: bool,
    person: bool,
    amount: bool,
    location: bool,
    name: bool,
}

impl Query {
    fn new(query: &str, freq: &Freq) -> Option<Self> {
        let q = query.to_lowercase();
        let has = |set: &[&str]| set.iter().any(|t| q.contains(t));
        Some(Self {
            tokens: Question::new(query, freq).ok()?,
            date: has(&[
                "когда",
                "время",
                "век",
                "год",
                "дат",
                "числа",
                "день",
                "час",
                "минут",
                "срок",
                "период",
            ]),
            person: has(&[
                "кто",
                "кем",
                "кого",
                "кому",
                "чь",
                "имя",
                "фамили",
                "имен",
                "автор",
                "скольких людей",
            ]),
            amount: has(&[
                "сколько",
                "количеств",
                "номер",
                "размер",
                "число",
                "сумм",
                "какова",
                "стоит",
                "цен",
                "процент",
            ]),
            location: has(&[
                "где",
                "куда",
                "откуда",
                "город",
                "месте",
                "стран",
                "располож",
                "территор",
                "улице",
                "адрес",
            ]),
            name: has(&["как", "назван", "како", "называ", "произведен", "имен"]),
        })
    }
}

fn shape(question: &Query, row: &str, words: &[Word], index: usize, n: usize) -> Vector {
    let mut x = [0.; FEATURES];
    if let Some(hit) = question.tokens.score(words) {
        x[..DIM].copy_from_slice(&hit.features);
    }
    let mut proper = 0;
    let mut num = 0;
    let mut year = 0;
    let mut loc = false;
    let mut longnum = false;
    for (j, w) in words.iter().enumerate() {
        if w.digit {
            num += 1;
            year += (w.width == 4) as usize;
            longnum |= w.width > 2;
        }
        if w.named && j != 0 {
            proper += 1;
        }
        if w.named && j > 0 {
            let p = words[j - 1];
            let s = &row[p.pos as usize..p.pos as usize + p.width as usize];
            loc |= matches!(
                s,
                "в" | "В" | "на" | "На" | "за" | "из" | "к" | "под" | "от" | "около" | "возле"
            );
        }
    }
    let quote = row.contains(['«', '"', '“']);
    let at = (index as f32) / (n as f32 - 1.).max(1.);
    let active = |b: bool| if b { 1. } else { 0. };
    x[DIM..DIM + 24].copy_from_slice(&[
        at,
        active(index == 0),
        active(index + 1 == n),
        (n as f32).ln() / 3.,
        (words.len() as f32 + 1.).ln() / 4.,
        (proper as f32 + 1.).ln() / 3.,
        (num as f32 + 1.).ln() / 3.,
        active(num > 0),
        active(year > 0),
        active(loc),
        active(quote),
        active(longnum),
        active(question.date && year > 0),
        active(question.date && num > 0),
        active(question.person && proper > 0),
        active(question.amount && num > 0),
        active(question.location && loc),
        active(question.name && quote),
        active(question.person && proper > 1),
        active(question.amount && longnum),
        active(question.location && proper > 0),
        active(row.contains(['–', '—', '-'])),
        active(row.ends_with('?')),
        active(row.contains(['%', '₽', '$'])),
    ]);
    x
}

pub fn features(query: &str, text: &str) -> Vec<(Range<usize>, Vector)> {
    let pieces = split(text);
    if pieces.is_empty() || pieces.len() > 512 {
        return vec![];
    }
    let mut words = vec![];
    let mut rows = vec![];
    // A neutral prior for local selection. Each query term receives the same
    // initial weight, so no per-line IDF allocations or global data are needed.
    let Some(q) = Query::new(query, &Freq::empty()) else {
        return vec![];
    };
    for (j, span) in pieces.iter().enumerate() {
        let row = &text[span.clone()];
        tokenize(row, &mut words);
        rows.push((span.clone(), shape(&q, row, &words, j, pieces.len())));
    }
    // Neighbour evidence is useful when a name is supplied by the previous
    // sentence. The entire quoted line is already visible in this operation.
    for j in 0..rows.len() {
        if j > 0 {
            let v = rows[j - 1].1;
            rows[j].1[DIM + 24..DIM + 28].copy_from_slice(&[v[1], v[2], v[15], v[DIM + 7]]);
        }
        if j + 1 < rows.len() {
            let v = rows[j + 1].1;
            rows[j].1[DIM + 28..DIM + 32].copy_from_slice(&[v[1], v[2], v[15], v[DIM + 7]]);
        }
    }
    rows
}

pub fn infer(x: &Vector, w: &[f32; PARAMS]) -> f32 {
    let bias = WIDTH * FEATURES;
    let mut y = w[PARAMS - 1];
    for i in 0..WIDTH {
        let mut v = w[bias + i];
        for (j, f) in x.iter().enumerate() {
            v += f * w[i * FEATURES + j];
        }
        y += w[bias + WIDTH + i] * v.tanh();
    }
    y
}

const TRAINED: &[u8; 4 * PARAMS] = include_bytes!("../../models/reader-focus.bin");

/// Select a span in a previously selected line, never a generated phrase.
pub fn choose(query: &str, text: &str) -> Option<(Range<usize>, f32)> {
    static WEIGHTS: std::sync::OnceLock<[f32; PARAMS]> = std::sync::OnceLock::new();
    let w = WEIGHTS.get_or_init(|| {
        std::array::from_fn(|i| f32::from_le_bytes(TRAINED[i * 4..i * 4 + 4].try_into().unwrap()))
    });
    let rows = features(query, text);
    if rows.is_empty() {
        return None;
    }
    if rows.len() == 1 {
        return Some((rows[0].0.clone(), 1.));
    }
    let q = roles::Summary::read(query, true);
    let logits: Vec<_> = rows
        .iter()
        .map(|(span, x)| {
            let z = infer(x, w);
            z + roles::adjust(&roles::features(&q, &text[span.clone()], x, z, rows.len()))
        })
        .collect();
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    let norm = logits
        .iter()
        .map(|&z| (z - logits[best]).exp())
        .sum::<f32>();
    Some((rows[best].0.clone(), 1. / norm))
}
