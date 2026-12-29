//! The desktop and training harness share token boundaries, candidate features
//! and inference. No token table (and no passage text) is stored in the index.
use std::collections::HashSet;
pub const DIM: usize = 32;
pub const PREFIX: usize = 6;
pub const MAX_TERMS: usize = 24;
pub const H: usize = 32;
pub const WEIGHTS: usize = DIM * H + 2 * H + 1;
pub const TOP: usize = 48;
const BAD: u8 = u8::MAX;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Word {
    pub full: u64,
    pub root: u64,
    pub stem: u64,
    pub pos: u32,
    pub width: u32,
    pub digit: bool,
    pub named: bool,
    pub stop: bool,
}

fn hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(1099511628211);
    }
    h ^= h >> 31;
    h = h.wrapping_mul(0x9e3779b97f4a7c15);
    h ^ (h >> 32)
}

fn stopword(word: &str) -> bool {
    matches!(
        word,
        "а" | "этом"
            | "эти"
            | "этот"
            | "этой"
            | "это"
            | "где"
            | "ли"
            | "либо"
            | "что"
            | "чего"
            | "чем"
            | "чему"
            | "чья"
            | "чей"
            | "чьё"
            | "чьи"
            | "чью"
            | "кто"
            | "как"
            | "какой"
            | "каково"
            | "какие"
            | "какими"
            | "каком"
            | "какого"
            | "какая"
            | "каким"
            | "какую"
            | "каких"
            | "какому"
            | "каков"
            | "какое"
            | "который"
            | "является"
            | "найти"
            | "покажи"
            | "найди"
            | "широ"
            | "скажи"
            | "мне"
            | "пожалуйста"
            | "подскажи"
            | "сколько"
            | "когда"
            | "был"
            | "были"
            | "была"
            | "было"
            | "будет"
            | "есть"
            | "стала"
            | "стал"
            | "стало"
            | "стали"
            | "на"
            | "в"
            | "во"
            | "под"
            | "над"
            | "с"
            | "со"
            | "для"
            | "от"
            | "до"
            | "к"
            | "у"
            | "без"
            | "по"
            | "почему"
            | "за"
            | "при"
            | "через"
            | "про"
            | "из"
            | "и"
            | "о"
            | "об"
            | "которой"
            | "the"
            | "is"
            | "was"
            | "are"
            | "were"
            | "of"
            | "or"
            | "it"
            | "to"
            | "a"
            | "an"
            | "at"
            | "what"
            | "for"
            | "in"
            | "when"
            | "where"
            | "how"
            | "who"
            | "by"
            | "and"
            | "find"
            | "show"
            | "about"
    )
}

// A deliberately conservative envelope for Russian noun and adjective forms.
// The ranker still gets the full-token match and neither path folds digits.
fn stem(token: &str) -> &str {
    if token.len() < 8 || !token.starts_with(|c| ('а'..='я').contains(&c)) {
        return token;
    }
    for suf in [
        "иями", "ого", "его", "ому", "ему", "ами", "ями", "ыми", "ими", "ией", "иям", "иях", "ия",
        "ие", "ий", "ию", "ии", "ая", "яя", "ое", "ее", "ую", "юю", "ых", "ой", "ей", "ые", "их",
        "ый", "ом", "ем", "ым", "им", "ам", "ям", "ах", "ях", "ов", "ев", "ть", "ся", "а", "я",
        "о", "е", "у", "ю", "и", "ы", "ь", "й",
    ] {
        if let Some(base) = token.strip_suffix(suf) {
            if base.len() >= 6 {
                return base;
            }
        }
    }
    token
}

pub fn tokenize(input: &str, out: &mut Vec<Word>) {
    out.clear();
    let mut s = String::with_capacity(48);
    let mut start = 0;
    let mut named = false;
    let mut digit = false;
    for (pos, c) in input
        .char_indices()
        .chain(std::iter::once((input.len(), ' ')))
    {
        if c == '\u{0301}' || c == '\u{0300}' || c == '\u{00ad}' {
            continue;
        }
        if c.is_alphanumeric() {
            if s.is_empty() {
                start = pos;
                named = c.is_uppercase();
                digit = false;
            }
            digit |= c.is_ascii_digit();
            match c {
                'А'..='Я' => s.push(char::from_u32(c as u32 + 32).unwrap()),
                'Ё' | 'ё' => s.push('е'),
                'а'..='я' | 'a'..='z' | '0'..='9' => s.push(c),
                _ => s.extend(c.to_lowercase()),
            }
        } else if !s.is_empty() {
            let full = hash(s.as_bytes());
            let base = if digit { s.as_str() } else { stem(&s) };
            let root = if base.len() == s.len() {
                full
            } else {
                hash(base.as_bytes())
            };
            let prefix = if digit || PREFIX == 0 {
                base
            } else {
                base.char_indices()
                    .nth(PREFIX)
                    .map_or(base, |(i, _)| &base[..i])
            };
            out.push(Word {
                full,
                root,
                stem: if prefix.len() == base.len() {
                    root
                } else {
                    hash(prefix.as_bytes())
                },
                digit,
                named,
                stop: stopword(&s),
                pos: start as u32,
                width: (pos - start) as u32,
            });
            s.clear();
        }
    }
}

// 2 × 65,536 counters with no row-length-dependent allocations.
// Collisions depress IDF. They can never hide a row or create a match.
pub struct Freq {
    pub rows: u32,
    table: Vec<u32>,
    seen: Vec<u32>,
}
impl Default for Freq {
    fn default() -> Self {
        Self {
            rows: 0,
            table: vec![0; 131072],
            seen: vec![0; 131072],
        }
    }
}
pub fn halves(key: u64) -> [usize; 2] {
    [key as u16 as usize, 65536 + (key >> 32) as u16 as usize]
}
impl Freq {
    pub fn empty() -> Self {
        Self {
            rows: 0,
            table: vec![],
            seen: vec![],
        }
    }
    pub fn count(&mut self, words: &[Word]) {
        if words.is_empty() {
            return;
        }
        self.rows += 1;
        for w in words {
            for i in halves(w.stem) {
                if self.seen[i] != self.rows {
                    self.seen[i] = self.rows;
                    self.table[i] += 1;
                }
            }
        }
    }
    pub fn freeze(&mut self) {
        self.seen = Vec::new();
    }
    pub fn idf(&self, key: u64) -> f32 {
        if self.table.is_empty() {
            return 1.;
        }
        let [a, b] = halves(key);
        let df = self.table[a].min(self.table[b]);
        ((self.rows as f32 + 1.) / (df as f32 + 0.5)).ln().max(0.12)
    }
    pub fn bytes(&self) -> usize {
        4 * (self.seen.capacity() + self.table.capacity())
    }
}

pub struct Question {
    pub keys: Vec<Word>,
    pub exact: Vec<u64>,
    lookup: [u8; 256],
    next: [u8; MAX_TERMS],
    idf: [f32; MAX_TERMS],
    total: f32,
    pub numbers: u32,
    entities: u32,
    rare: u32,
    date: bool,
    amount: bool,
}

#[derive(Clone, Copy)]
pub struct Match {
    pub features: [f32; DIM],
    pub score: f32,
    pub at: usize,
    pub end: usize,
}

impl Question {
    pub fn new(input: &str, freq: &Freq) -> Result<Self, String> {
        let s = input.trim();
        let quoted = s.starts_with(['"', '«', '“']) && s.ends_with(['"', '»', '”']);
        let mut tokens = Vec::new();
        if s.len() > 4096 {
            return Err("Сократи вопрос до одной фразы.".into());
        }
        tokenize(s, &mut tokens);
        if tokens.is_empty() {
            return Err("Введи хотя бы одно слово или число.".into());
        }
        let exact = if quoted {
            tokens.iter().map(|w| w.full).collect()
        } else {
            Vec::new()
        };
        let all = quoted || tokens.iter().all(|w| w.stop);
        let mut seen = HashSet::new();
        let keys: Vec<Word> = tokens
            .iter()
            .copied()
            .filter(|w| (all || !w.stop) && seen.insert(w.stem))
            .collect();
        if keys.len() > MAX_TERMS || exact.len() > MAX_TERMS {
            return Err(format!(
                "В строке поиска можно задать до {MAX_TERMS} значимых слов."
            ));
        }
        let mut lookup = [BAD; 256];
        let mut next = [BAD; MAX_TERMS];
        let mut idf = [0.; MAX_TERMS];
        let (mut total, mut numbers, mut entities, mut rare) = (0., 0, 0, 0);
        let mut best = -1.;
        for (i, w) in keys.iter().enumerate() {
            idf[i] = freq.idf(w.stem);
            total += idf[i];
            if w.digit {
                numbers |= 1 << i;
            }
            if w.named {
                entities |= 1 << i;
            }
            if idf[i] > best {
                best = idf[i];
                rare = 1 << i;
            }
            let slot = w.stem as u8 as usize;
            next[i] = lookup[slot];
            lookup[slot] = i as u8;
        }
        let lower = s.to_lowercase();
        let date = [
            "когда",
            "год",
            "век",
            "дат",
            "месяц",
            "день",
            "when",
            "year",
        ]
        .iter()
        .any(|v| lower.contains(v));
        let amount = [
            "сколько",
            "число",
            "размер",
            "количество",
            "сумм",
            "many",
            "much",
        ]
        .iter()
        .any(|v| lower.contains(v));
        Ok(Self {
            keys,
            exact,
            lookup,
            next,
            idf,
            total,
            numbers,
            entities,
            rare,
            date,
            amount,
        })
    }

    #[inline]
    fn slot(&self, key: u64) -> Option<usize> {
        let mut t = self.lookup[key as u8 as usize];
        while t != BAD {
            let i = t as usize;
            if self.keys[i].stem == key {
                return Some(i);
            }
            t = self.next[i];
        }
        None
    }

    pub fn score(&self, words: &[Word]) -> Option<Match> {
        if words.is_empty() {
            return None;
        }
        let phrase = if self.exact.is_empty() {
            None
        } else {
            let start = words
                .windows(self.exact.len())
                .position(|x| x.iter().zip(&self.exact).all(|(w, b)| w.full == *b))?;
            Some((start, start + self.exact.len() - 1))
        };
        let (mut mask, mut exact, mut adjacent, mut close, mut ordered, mut capital) =
            (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
        let mut freqs = [0u16; MAX_TERMS];
        let mut roots = 0u32;
        let (mut prev, mut prev_slot, mut first, mut last, mut anchor) =
            (None, 0, usize::MAX, 0, 0);
        let (mut series, mut longest, mut digits, mut nearness) = (0usize, 0usize, 0u32, 0f32);
        let mut recent = [0usize; MAX_TERMS];
        let mut strongest = -1.;
        let mut year = false;
        for (j, w) in words.iter().enumerate() {
            if w.digit {
                digits += 1;
                year |= w.width == 4;
                // Numeric placeholders are interchangeable for a number-free question.
                if self.numbers == 0 {
                    continue;
                }
            }
            let Some(i) = self.slot(w.stem) else {
                continue;
            };
            let flag = 1u32 << i;
            let eq = self.keys[i].full == w.full;
            if self.keys[i].root == w.root {
                roots |= flag;
            }
            if eq {
                exact |= flag;
            }
            if w.named {
                capital |= flag;
            }
            mask |= flag;
            freqs[i] = freqs[i].saturating_add(1);
            first = first.min(j);
            last = j;
            if let Some(p) = prev {
                if prev_slot != i && j - p <= 6 {
                    close |= flag;
                }
                if prev_slot + 1 == i {
                    ordered |= flag;
                    if j == p + 1 {
                        adjacent |= flag;
                        series += 1;
                    } else {
                        series = 0;
                    }
                } else {
                    series = 0;
                }
            }
            prev = Some(j);
            prev_slot = i;
            longest = longest.max(series);
            // Sum of distinct recent evidence with a short causal decay.
            recent[i] = j + 1;
            let mut local = 0.;
            for k in 0..self.keys.len() {
                if recent[k] != 0 {
                    local += self.idf[k] / (1. + (j + 1 - recent[k]) as f32 * 0.07);
                }
            }
            nearness = nearness.max(local);
            let cue = local + self.idf[i] * (if eq { 0.4 } else { 0. }) + 0.3 * (series as f32);
            if cue > strongest {
                strongest = cue;
                anchor = j;
            }
        }
        if mask == 0 || mask & self.numbers != self.numbers {
            return None;
        }
        let mut bm = 0.;
        let mut stem_w = 0.;
        let mut exact_w = 0.;
        let mut root_w = 0.;
        let length = words.len() as f32;
        let mut repeated = 0;
        for (i, &tf) in freqs.iter().enumerate().take(self.keys.len()) {
            if tf == 0 {
                continue;
            }
            repeated += (tf > 1) as u32;
            let tf = tf as f32;
            let v = self.idf[i];
            stem_w += v;
            if roots & (1 << i) != 0 {
                root_w += v;
            }
            if exact & (1 << i) != 0 {
                exact_w += v;
            }
            bm += v * 2.2 * tf / (tf + 1.2 * (0.6 + 0.4 * length / 80.));
        }
        let n = self.keys.len() as f32;
        let div = (n - 1.).max(1.);
        let hits = mask.count_ones() as f32;
        let ratio = |a: u32, b: u32| (a & b).count_ones() as f32 / b.count_ones().max(1) as f32;
        let connected = adjacent.count_ones() as f32 / div;
        let features = [
            bm / self.total,
            stem_w / self.total,
            exact_w / self.total,
            hits / n,
            exact.count_ones() as f32 / n,
            (hits == n) as u8 as f32,
            (mask & self.rare != 0) as u8 as f32,
            ratio(mask, self.entities),
            ratio(capital, self.entities),
            ratio(exact, self.entities),
            ratio(exact, self.numbers),
            connected,
            close.count_ones() as f32 / n,
            ordered.count_ones() as f32 / div,
            longest as f32 / div,
            nearness / self.total,
            hits / (1 + last - first) as f32,
            repeated as f32 / n,
            (length.ln() - 4.) / 3.,
            first as f32 / length,
            ((1 + digits) as f32).ln() / 4.,
            (self.date && year) as u8 as f32,
            (self.amount && digits > 0) as u8 as f32,
            self.date as u8 as f32,
            self.amount as u8 as f32,
            hits.min(8.) / 8.,
            n.min(12.) / 12.,
            self.total / (8. * n),
            root_w / self.total,
            roots.count_ones() as f32 / n,
            ratio(roots, self.entities),
            (roots & self.rare != 0) as u8 as f32,
        ];
        let score = (bm + 0.25 * stem_w + 0.4 * root_w + 0.25 * exact_w + 0.4 * nearness)
            / self.total
            + 0.15 * connected;
        let (a, b) = phrase.unwrap_or((anchor, anchor));
        Some(Match {
            features,
            score,
            at: words[a].pos as usize,
            end: words[b].pos as usize + words[b].width as usize,
        })
    }
}

pub fn neural(x: &Match, weights: &[f32; WEIGHTS]) -> f32 {
    let mut score = weights[WEIGHTS - 1];
    for i in 0..H {
        let mut v = weights[H * DIM + i];
        for j in 0..DIM {
            v += weights[DIM * i + j] * x.features[j];
        }
        score += v.tanh() * weights[(DIM + 1) * H + i];
    }
    score
}
