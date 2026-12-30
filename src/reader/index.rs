//! Bounded local passage lookup. Pages end only at physical line boundaries.
//! All results point back into the original file by byte offset and line number.
#[path = "cache.rs"]
mod cache;
#[path = "pattern.rs"]
mod pattern;
#[path = "spoken.rs"]
pub(super) mod spoken;
use super::rank::{neural, tokenize, Freq, Match, Question, Word, MAX_TERMS, TOP, WEIGHTS};
use cache::Cache;
use pattern::{Location, Patterns};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    sync::OnceLock,
    time::Instant,
};

pub const CAP: u64 = 512 * 1024 * 1024;
const LINE: usize = 64 * 1024;
const PAGE: usize = 4096;
const SIGN: usize = 64;
const PAIRS: usize = 32;
const MODEL: &[u8; WEIGHTS * 4] = include_bytes!("../../models/reader.bin");
const BAD: &str = "Не удалось прочитать файл. Проверь доступ и открой его заново.";
const UTF: &str = "Нужен обычный текст UTF-8 без двоичных данных и скрытой смены направления.";
const INCOMPLETE: &str = "Файл изменился. Открой его заново.";
const CANCEL: &str = "Поиск остановлен.";
pub const N: usize = 5;

#[derive(Debug)]
pub struct Passage {
    pub line: u32,
    pub offset: u64,
    pub text: String,
    pub focus: (usize, usize),
    pub value: Option<(usize, usize)>,
    pub sentence: bool,
    pub strong: bool,
    pub left: bool,
    pub right: bool,
}

#[derive(Default, Debug)]
pub struct Results {
    pub quotes: Vec<Passage>,
    pub count: u32,
    pub read: u64,
    pub ms: f64,
    pub pages: u32,
    pub candidates: u32,
    pub quoted: bool,
}

fn weights() -> &'static [f32; WEIGHTS] {
    static DATA: OnceLock<[f32; WEIGHTS]> = OnceLock::new();
    DATA.get_or_init(|| {
        std::array::from_fn(|i| f32::from_le_bytes(MODEL[4 * i..4 * i + 4].try_into().unwrap()))
    })
}

#[derive(Clone, Copy)]
struct Page {
    start: u32,
    line: u32,
    bits: [u64; SIGN],
    pairs: [u64; PAIRS],
}
fn pair_key(a: u64, b: u64) -> u64 {
    let v = a.rotate_left(17) ^ b.wrapping_mul(0x9e3779b97f4a7c15);
    let v = (v ^ (v >> 29)).wrapping_mul(0x94d049bb133111eb);
    v ^ (v >> 31)
}
fn probes(key: u64) -> [(usize, u64); 4] {
    std::array::from_fn(|i| {
        let p = (key >> (i * 16)) as usize;
        ((p >> 6) & (SIGN - 1), 1u64 << (p & 63))
    })
}
impl Page {
    fn add(&mut self, key: u64) {
        for (i, b) in probes(key) {
            self.bits[i] |= b;
        }
    }
    fn pair(&mut self, a: u64, b: u64) {
        for (i, b) in probes(pair_key(a, b)) {
            self.pairs[i & (PAIRS - 1)] |= b;
        }
    }
    fn has_pair(&self, p: &[(usize, u64); 4]) -> bool {
        p.iter().all(|&(i, b)| self.pairs[i & (PAIRS - 1)] & b != 0)
    }
    fn has(&self, probe: &[(usize, u64); 4]) -> bool {
        probe.iter().all(|&(i, b)| self.bits[i] & b != 0)
    }
}

struct Filter {
    probes: [[(usize, u64); 4]; MAX_TERMS],
    n: usize,
    must: u32,
    pairs: Vec<[(usize, u64); 4]>,
}

impl Filter {
    fn new(q: &Question) -> Self {
        let n = q.keys.len();
        let mut a = [[(0, 0); 4]; MAX_TERMS];
        for (list, key) in a.iter_mut().zip(q.keys.iter()) {
            *list = probes(key.stem);
        }
        let must = if q.exact.is_empty() {
            q.numbers
        } else {
            (1u32 << n) - 1
        };
        let pairs = q
            .exact
            .windows(2)
            .map(|x| probes(pair_key(x[0], x[1])))
            .collect();
        Self {
            probes: a,
            n,
            must,
            pairs,
        }
    }
    fn accepts(&self, page: &Page) -> bool {
        if self.pairs.iter().any(|p| !page.has_pair(p)) {
            return false;
        }
        if self.must == 0 {
            return self.probes[..self.n].iter().any(|p| page.has(p));
        }
        let mut mask = self.must;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            if !page.has(&self.probes[i]) {
                return false;
            }
            mask &= mask - 1;
        }
        true
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    hit: Match,
    line: u32,
    offset: u64,
    bytes: usize,
}

pub struct Index {
    freq: Freq,
    pub(super) names: Option<spoken::Names>,
    cache: Option<Cache>,
    patterns: Option<Patterns>,
    modified: std::time::SystemTime,
    pages: Vec<Page>,
    pub size: u64,
    pub lines: u32,
    pub build_ms: f64,
}

fn at(file: &mut File, offset: u64, dest: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(dest))
        .map_err(|_| BAD.into())
}

fn safe(data: &[u8]) -> Result<&str, String> {
    let line = std::str::from_utf8(data).map_err(|_| UTF)?;
    if line.chars().any(|c| {
        matches!(c,'\0'|'\u{061c}'|'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}')
            || c.is_control() && !matches!(c, '\r' | '\n' | '\t')
    }) {
        return Err(UTF.into());
    }
    Ok(line)
}

fn cancelled(stop: &dyn Fn() -> bool) -> Result<(), String> {
    if stop() {
        Err(CANCEL.into())
    } else {
        Ok(())
    }
}

// No partial tokens or context are silently removed from indexed lines.
impl Index {
    pub fn build(
        file: &mut File,
        stop: &dyn Fn() -> bool,
        progress: &dyn Fn(u64, u64),
    ) -> Result<Self, String> {
        let now = Instant::now();
        let meta = file.metadata().map_err(|_| BAD)?;
        let modified = meta.modified().map_err(|_| BAD)?;
        let size = meta.len();
        if size > CAP {
            return Err("Файл больше 512 МиБ.".into());
        }
        if size == 0 {
            return Err("В файле нет текста.".into());
        }
        cancelled(stop)?;
        file.rewind().map_err(|_| BAD)?;
        let mut input = BufReader::with_capacity(128 * 1024, file);
        let mut freq = Freq::default();
        let mut names = spoken::Names::default();
        let mut cache = Cache::new(size);
        let mut patterns = Some(Patterns::new());
        let mut shape = Vec::new();
        let mut pages = Vec::with_capacity((size as usize).div_ceil(PAGE));
        let mut raw = Vec::with_capacity(PAGE);
        let mut tokens = vec![];
        let (mut used, mut lines) = (0usize, 0u32);
        let mut next = 0;
        let mut page = Page {
            start: 0,
            line: 1,
            bits: [0; SIGN],
            pairs: [0; PAIRS],
        };
        loop {
            if used >= next {
                progress(used as u64, size);
                next = used + 262144;
            }
            cancelled(stop)?;
            raw.clear();
            let n = input
                .by_ref()
                .take((LINE + 1) as u64)
                .read_until(b'\n', &mut raw)
                .map_err(|_| BAD)?;
            if n == 0 {
                break;
            }
            if n > LINE {
                return Err(format!(
                    "Строка {} длиннее 64 КиБ. Раздели текст на абзацы.",
                    lines + 1
                ));
            }
            if (used + n) as u64 > size {
                return Err(INCOMPLETE.into());
            }
            if used - page.start as usize >= PAGE {
                pages.push(page);
                page = Page {
                    start: used as u32,
                    line: lines + 1,
                    bits: [0; SIGN],
                    pairs: [0; PAIRS],
                };
            }
            let line = safe(&raw)?;
            names.add(line);
            tokenize(line, &mut tokens);
            freq.count(&tokens);
            if patterns.as_mut().is_some_and(|p| {
                !p.add(
                    Location {
                        line: lines + 1,
                        offset: used as u32,
                        bytes: n as u32,
                    },
                    &tokens,
                    &mut shape,
                )
            }) {
                patterns = None;
                shape = Vec::new();
            }
            if cache
                .as_mut()
                .is_some_and(|c| !c.add(lines + 1, used, n, &tokens))
            {
                cache = None;
            }
            for w in &tokens {
                page.add(w.stem);
            }
            for pair in tokens.windows(2) {
                page.pair(pair[0].full, pair[1].full);
            }
            used += n;
            lines += 1;
        }
        if used as u64 != size
            || input.get_ref().metadata().and_then(|m| m.modified()).ok() != Some(modified)
        {
            return Err(INCOMPLETE.into());
        }
        if freq.rows == 0 {
            return Err("В тексте нет слов или чисел.".into());
        }
        pages.push(page);
        freq.freeze();
        progress(size, size);
        Ok(Self {
            names: Some(names),
            freq,
            pages,
            cache,
            patterns: patterns.filter(|p| p.useful()),
            modified,
            size,
            lines,
            build_ms: now.elapsed().as_secs_f64() * 1e3,
        })
    }

    pub fn bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, Cache::bytes)
            + self.patterns.as_ref().map_or(0, Patterns::bytes)
            + self.names.as_ref().map_or(0, spoken::Names::bytes)
            + self.freq.bytes()
            + self.pages.capacity() * std::mem::size_of::<Page>()
    }
    pub(super) fn release_cache(&mut self) {
        self.cache = None;
        self.names = None;
        self.patterns = None;
    }
    pub fn groups(&self) -> usize {
        self.patterns.as_ref().map_or(0, Patterns::len)
    }
    pub fn cached(&self) -> bool {
        self.cache.is_some()
    }
    pub(super) fn stable(&self, file: &File) -> Result<(), String> {
        let m = file.metadata().map_err(|_| BAD)?;
        if m.len() != self.size || m.modified().ok() != Some(self.modified) {
            Err(INCOMPLETE.into())
        } else {
            Ok(())
        }
    }
    pub fn pages(&self) -> usize {
        self.pages.len()
    }

    pub fn search(
        &self,
        file: &mut File,
        query: &str,
        stop: &dyn Fn() -> bool,
    ) -> Result<Results, String> {
        self.query(file, query, stop, true)
    }

    pub(super) fn query(
        &self,
        file: &mut File,
        query: &str,
        stop: &dyn Fn() -> bool,
        skip: bool,
    ) -> Result<Results, String> {
        let now = Instant::now();
        cancelled(stop)?;
        self.stable(file)?;
        let q = Question::new(query, &self.freq)?;
        let filter = Filter::new(&q);
        let mut answer = Results {
            quoted: !q.exact.is_empty(),
            ..Results::default()
        };
        let mut buf = Vec::with_capacity(PAGE * 2);
        let mut candidates: Vec<Candidate> = Vec::with_capacity(TOP);
        let mut words = Vec::<Word>::new();
        let mut next = None;
        let explicit = if answer.quoted {
            Some(normal(query))
        } else {
            None
        };

        let quoted = answer.quoted;
        let mut accept = |hit: Match, line: u32, pos: u64, bytes: usize, count: u32| {
            answer.count += count;
            let item = Candidate {
                hit,
                line,
                offset: pos,
                bytes,
            };
            let i = if quoted {
                candidates.len()
            } else {
                candidates.partition_point(|x| {
                    x.hit.score > hit.score || x.hit.score == hit.score && x.line < line
                })
            };
            if i < TOP {
                if candidates.len() >= TOP {
                    candidates.pop();
                }
                candidates.insert(i, item);
            }
        };
        let grouped = self
            .patterns
            .as_ref()
            .filter(|_| skip && q.numbers == 0 && !quoted);
        if let Some(groups) = grouped {
            groups.visit(&q, stop, |hit, loc, count| {
                accept(hit, loc.line, loc.offset as u64, loc.bytes as usize, count)
            })?;
        } else if let Some(cache) = self.cache.as_ref().filter(|_| skip) {
            cache.visit(&q, stop, |line, pos, bytes, tokens| {
                if let Some(hit) = q.score(tokens) {
                    if let Some(needle) = &explicit {
                        let len = hit.end - hit.at;
                        buf.resize(len, 0);
                        at(file, pos + hit.at as u64, &mut buf)?;
                        answer.read += len as u64;
                        if normal(safe(&buf)?) != *needle {
                            return Ok(());
                        }
                    }
                    accept(hit, line, pos, bytes, 1);
                }
                Ok(())
            })?;
        } else {
            for (p, page) in self.pages.iter().enumerate() {
                cancelled(stop)?;
                if skip && !filter.accepts(page) {
                    continue;
                }
                let start = page.start as u64;
                let end = self.pages.get(p + 1).map_or(self.size, |p| p.start as u64);
                let len = (end - start) as usize;
                buf.resize(len, 0);
                if next != Some(start) {
                    file.seek(SeekFrom::Start(start)).map_err(|_| BAD)?;
                }
                file.read_exact(&mut buf).map_err(|_| BAD)?;
                next = Some(end);
                answer.read += len as u64;
                answer.pages += 1;
                let mut offset = start;
                for (j, bytes) in buf.split_inclusive(|&c| c == b'\n').enumerate() {
                    let pos = offset;
                    offset += bytes.len() as u64;
                    let row = safe(bytes)?;
                    tokenize(row, &mut words);
                    let Some(hit) = q.score(&words) else {
                        continue;
                    };
                    if let Some(needle) = &explicit {
                        if normal(row.get(hit.at..hit.end).ok_or(INCOMPLETE)?) != *needle {
                            continue;
                        }
                    }

                    accept(hit, page.line + j as u32, pos, bytes.len(), 1);
                }
            }
        }
        answer.candidates = candidates.len() as u32;
        if !answer.quoted {
            for x in &mut candidates {
                x.hit.score = neural(&x.hit, weights());
            }
            candidates.sort_by(|a, b| b.hit.score.total_cmp(&a.hit.score));
        }
        for (rank, pick) in candidates.iter().take(N).enumerate() {
            cancelled(stop)?;
            buf.resize(pick.bytes, 0);
            at(file, pick.offset, &mut buf)?;
            answer.read += pick.bytes as u64;
            let text = safe(&buf)?.trim_end_matches(['\r', '\n']);
            // Recover the original word boundaries for grouped matches.
            let span = if grouped.is_some() {
                tokenize(text, &mut words);
                q.score(&words).ok_or(INCOMPLETE)?
            } else {
                pick.hit
            };
            let highlight = if answer.quoted {
                None
            } else {
                // Never cross a line, and keep even a pathological query/snippet bounded.
                super::focus::choose(query, text).filter(|(a, _)| a.len() <= 1200)
            };
            let confidence = highlight.as_ref().map_or(0., |(_, p)| *p);
            let (start, end, sentence, strong) = match highlight {
                Some((span, p)) => (span.start, span.end, true, p >= 0.80),
                None => (span.at, span.end, false, false),
            };
            if text.get(start..end).is_none() {
                return Err(INCOMPLETE.into());
            }
            let left = text[..start]
                .char_indices()
                .rev()
                .nth(199)
                .map_or(0, |(i, _)| i);
            let right = text[end..]
                .char_indices()
                .nth(275)
                .map_or(text.len(), |(i, _)| end + i);
            let value = if sentence && rank == 0 {
                let excerpt = &text[start..end];
                super::span::proposal(query, excerpt).and_then(|(s, p)| {
                    let rivals = candidates.iter().skip(1).map(|x| x.hit.score);
                    let f = super::judge::features(&q, &pick.hit, rivals, excerpt, confidence, p);
                    let support = super::judge::probability(&f);
                    (support >= super::judge::CUT)
                        .then_some((start - left + s.start, start - left + s.end))
                })
            } else {
                None
            };
            answer.quotes.push(Passage {
                value,
                line: pick.line,
                offset: pick.offset + start as u64,
                text: text[left..right].to_owned(),
                focus: (start - left, end - left),
                sentence,
                strong,
                left: left > 0,
                right: right < text.len(),
            });
        }
        cancelled(stop)?;
        self.stable(file)?;
        answer.ms = now.elapsed().as_secs_f64() * 1e3;
        Ok(answer)
    }
}

fn normal(text: &str) -> String {
    let mut out = String::new();
    let mut sep = false;
    for c in text.chars() {
        if matches!(c, '\u{0301}' | '\u{0300}' | '\u{00ad}') {
            continue;
        }
        if !c.is_alphanumeric() {
            sep = true;
            continue;
        }
        if sep && !out.is_empty() {
            out.push(' ');
        }
        sep = false;
        if matches!(c, 'ё' | 'Ё') {
            out.push('е');
        } else {
            out.extend(c.to_lowercase());
        }
    }
    out
}
