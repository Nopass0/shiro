//! Transient exact token cache for smaller documents. No file text or index
//! is written to disk. On a capacity miss the page filter remains authoritative.
use super::super::rank::{Question, Word};
const EMPTY: u32 = u32::MAX;
const BUDGET: usize = 64 << 20;
const SLOTS: usize = 1 << 17;

struct Link {
    prev: u32,
    row: u32,
}
#[derive(Clone, Copy)]
struct Row {
    offset: u32,
    start: u32,
    bytes: u32,
    line: u32,
}
pub struct Cache {
    heads: Vec<u32>,
    links: Vec<Link>,
    words: Vec<Word>,
    rows: Vec<Row>,
}
impl Cache {
    pub fn new(size: u64) -> Option<Self> {
        if size > 24 << 20 {
            return None;
        }
        let n = (size as usize / 10 + 256).min(1_300_000);
        Some(Self {
            heads: vec![EMPTY; SLOTS],
            links: Vec::with_capacity(n),
            words: Vec::with_capacity(n),
            rows: Vec::with_capacity((n / 30).clamp(16, 200_000)),
        })
    }
    pub fn bytes(&self) -> usize {
        self.heads.capacity() * 4
            + self.links.capacity() * std::mem::size_of::<Link>()
            + self.words.capacity() * std::mem::size_of::<Word>()
            + self.rows.capacity() * std::mem::size_of::<Row>()
    }
    pub fn add(&mut self, line: u32, pos: usize, bytes: usize, tokens: &[Word]) -> bool {
        if tokens.is_empty() {
            return true;
        }
        let need = self.words.len() + tokens.len();
        let rows = self.rows.len() + 1;
        let nt = if need > self.words.capacity() {
            need + 32768
        } else {
            self.words.capacity()
        };
        let nr = if rows > self.rows.capacity() {
            rows + 4096
        } else {
            self.rows.capacity()
        };
        if nt * (std::mem::size_of::<Word>() + std::mem::size_of::<Link>())
            + nr * std::mem::size_of::<Row>()
            + SLOTS * 4
            > BUDGET
        {
            return false;
        }
        if need > self.words.capacity() {
            self.words.reserve_exact(nt - self.words.len());
            self.links.reserve_exact(nt - self.links.len());
        }
        if rows > self.rows.capacity() {
            self.rows.reserve_exact(nr - self.rows.len());
        }
        let row = self.rows.len() as u32;
        self.rows.push(Row {
            line,
            offset: pos as u32,
            bytes: bytes as u32,
            start: self.words.len() as u32,
        });
        for w in tokens {
            let head = &mut self.heads[w.stem as usize & (SLOTS - 1)];
            let prev = *head;
            *head = self.links.len() as u32;
            self.links.push(Link { prev, row });
        }
        self.words.extend_from_slice(tokens);
        true
    }

    pub fn visit(
        &self,
        q: &Question,
        stop: &dyn Fn() -> bool,
        mut visit: impl FnMut(u32, u64, usize, &[Word]) -> Result<(), String>,
    ) -> Result<(), String> {
        // Mark once per row. Inspect every mandatory key at token level later.
        // For numeric or quoted requests it suffices to seed on one required key.
        let mut active = vec![0u64; self.rows.len().div_ceil(64)];
        for (k, w) in q.keys.iter().enumerate() {
            if q.numbers != 0 && q.numbers & (1 << k) == 0 {
                continue;
            }
            let mut p = self.heads[w.stem as usize & (SLOTS - 1)];
            let mut count = 0;
            while p != EMPTY {
                count += 1;
                if count & 1023 == 0 && stop() {
                    return Err("Поиск остановлен.".into());
                }
                let link = &self.links[p as usize];
                if w.stem == self.words[p as usize].stem {
                    let i = link.row as usize;
                    active[i >> 6] |= 1 << (i & 63);
                }
                p = link.prev;
            }
            if !q.exact.is_empty() || q.numbers != 0 {
                break;
            }
        }
        for (word, &start) in active.iter().enumerate() {
            let mut mask = start;
            while mask != 0 {
                let i = (word << 6) + mask.trailing_zeros() as usize;
                if stop() {
                    return Err("Поиск остановлен.".into());
                }
                let r = self.rows[i];
                let end = self
                    .rows
                    .get(i + 1)
                    .map_or(self.words.len(), |t| t.start as usize);
                visit(
                    r.line,
                    r.offset as u64,
                    r.bytes as usize,
                    &self.words[r.start as usize..end],
                )?;
                mask &= mask - 1;
            }
        }
        Ok(())
    }
}
