//! Exact shortcut for repeated table rows. A pattern retains every token in
//! order, discarding only fields the number-free ranker cannot observe. It is
//! never used for quoted or numeric queries. Positions are read at the end.
use super::super::rank::{Match, Question, Word, TOP};

const EMPTY: u32 = u32::MAX;
const SLOTS: usize = 1 << 14;
const GROUPS: usize = 8192;
const TOKENS: usize = 1 << 18;
const MIN_ROWS: u32 = 256;

#[derive(Clone, Copy, Default)]
pub struct Location {
    pub offset: u32,
    pub line: u32,
    pub bytes: u32,
}

struct Group {
    start: u32,
    end: u32,
    next: u32,
    count: u32,
    first: [Location; TOP],
}

pub struct Patterns {
    head: Vec<u32>,
    words: Vec<Word>,
    groups: Vec<Group>,
    count: u32,
}
impl Patterns {
    pub fn new() -> Self {
        Self {
            head: vec![EMPTY; SLOTS],
            words: Vec::with_capacity(2048),
            groups: Vec::with_capacity(16),
            count: 0,
        }
    }

    pub fn bytes(&self) -> usize {
        self.head.capacity() * 4
            + self.words.capacity() * std::mem::size_of::<Word>()
            + self.groups.capacity() * std::mem::size_of::<Group>()
    }

    pub fn useful(&self) -> bool {
        self.count >= MIN_ROWS && self.groups.len() * 6 <= self.count as usize
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn add(&mut self, loc: Location, original: &[Word], buf: &mut Vec<Word>) -> bool {
        if original.is_empty() {
            return true;
        }
        self.count += 1;
        buf.clear();
        let mut h = 0x243f6a8885a308d3u64;
        for w in original {
            // A digit contributes to the digit count and four-byte year
            // flag in score(). All other digit features require a digit query.
            let kind = if w.digit {
                Word {
                    digit: true,
                    width: if w.width == 4 { 4 } else { 1 },
                    ..Word::default()
                }
            } else {
                Word {
                    pos: 0,
                    width: 1,
                    stop: false,
                    ..*w
                }
            };
            h = (h.rotate_left(19) ^ kind.full ^ kind.width as u64 ^ (kind.named as u64) << 16)
                .wrapping_mul(0x9e3779b97f4a7c15);
            buf.push(kind);
        }
        let slot = (h ^ (h >> 35)) as usize & (SLOTS - 1);
        let mut at = self.head[slot];
        let mut hops = 0;
        while at != EMPTY {
            let group = &mut self.groups[at as usize];
            // A hash collision cannot merge non-equivalent token streams.
            if &self.words[group.start as usize..group.end as usize] == buf.as_slice() {
                if group.count < TOP as u32 {
                    group.first[group.count as usize] = loc;
                }
                group.count += 1;
                return true;
            }
            at = group.next;
            hops += 1;
            if hops > 96 {
                return false;
            }
        }
        if self.groups.len() >= GROUPS || self.words.len() + buf.len() > TOKENS {
            return false;
        }
        let mut group = Group {
            start: self.words.len() as u32,
            end: (self.words.len() + buf.len()) as u32,
            next: self.head[slot],
            count: 1,
            first: [Location::default(); TOP],
        };
        group.first[0] = loc;
        self.head[slot] = self.groups.len() as u32;
        self.groups.push(group);
        self.words.extend_from_slice(buf);
        true
    }

    pub fn visit(
        &self,
        q: &Question,
        stop: &dyn Fn() -> bool,
        mut accept: impl FnMut(Match, Location, u32),
    ) -> Result<(), String> {
        debug_assert!(q.numbers == 0 && q.exact.is_empty());
        for g in &self.groups {
            if stop() {
                return Err("Поиск остановлен.".to_owned());
            }
            if let Some(hit) = q.score(&self.words[g.start as usize..g.end as usize]) {
                // The 49th member of this group has at least 48 earlier
                // equal scorers, so it cannot enter the stable shortlist.
                for (j, &loc) in g.first.iter().take(g.count as usize).enumerate() {
                    accept(hit, loc, if j == 0 { g.count } else { 0 });
                }
            }
        }
        Ok(())
    }
}
