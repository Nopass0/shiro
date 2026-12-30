//! Производная таблица OpenCorpora, редакция 417150, CC BY-SA 3.0.
//! Сравниваем два слова по одной основе и одному классу окончаний.
//! На запрос не строим полный словарь, распаковываем только нужный блок.

use std::cmp::Ordering;

const DATA: &[u8; 942633] = include_bytes!("../../../../models/office-declension.bin");
const EXTRA: &[u8; 2042] = include_bytes!("../../../../models/office-short-roots.bin");
const N: usize = 20;
const ROOT_LIMIT: usize = 20;
const END_LIMIT: usize = 8;
const WORD_LIMIT: usize = ROOT_LIMIT + END_LIMIT;
pub(super) const NOUN: u8 = 1;
pub(super) const ADJ: u8 = 2;
pub(super) const PART: u8 = 4;
pub(super) const VERB: u8 = 8;

fn val(d: &[u8], n: usize) -> Option<usize> {
    Some(u16::from_le_bytes(d.get(n..n + 2)?.try_into().ok()?) as usize)
}
fn wide(d: &[u8], n: usize) -> Option<usize> {
    Some(u32::from_le_bytes(d.get(n..n + 4)?.try_into().ok()?) as usize)
}

struct Table<'a> {
    endings: &'a [u8],
    starts: &'a [u8],
    classes: &'a [u8],
    roots: &'a [u8],
}

fn at<'a>(index: &[u8], store: &'a [u8], i: usize) -> Option<&'a [u8]> {
    let low = wide(index, 4 * i)?;
    let high = wide(index, 4 * (i + 1))?;
    store.get(low..high)
}

impl<'a> Table<'a> {
    fn unpack(d: &'a [u8]) -> Option<Self> {
        let (forms, roots, records, endings) = match d.len() {
            n if n == DATA.len() => (726, 107222, 130901, 9299),
            n if n == EXTRA.len() => (26, 101, 104, 315),
            _ => return None,
        };
        if d.get(..4)? != b"SOD1"
            || val(d, 4)? != forms
            || val(d, 6)? != 16
            || wide(d, 8)? != roots
            || wide(d, 12)? != records
            || wide(d, 16)? != endings
        {
            return None;
        }
        let first = N + 4 * (val(d, 4)? + 1);
        let next = first + 4 * (wide(d, 8)?.div_ceil(val(d, 6)?) + 1);
        let endings = d.get(N..first)?;
        let starts = d.get(first..next)?;
        let pos = next + wide(endings, endings.len() - 4)?;
        if wide(endings, 0)? != 0
            || wide(starts, 0)? != 0
            || pos + wide(starts, starts.len() - 4)? != d.len()
        {
            return None;
        }
        Some(Self {
            endings,
            starts,
            classes: d.get(next..pos)?,
            roots: d.get(pos..)?,
        })
    }

    fn find(&self, wanted: &[u8]) -> Option<&[u8]> {
        // Нулевой префикс у первой записи блока позволяет перейти прямо к ней.
        let (mut lo, mut hi) = (0, self.starts.len() / 4 - 1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let data = at(self.starts, self.roots, mid)?;
            let flags = val(data, 0)?;
            let n = (flags >> 5) & 31;
            if flags & 31 != 0 || !(3..=ROOT_LIMIT).contains(&n) {
                return None;
            }
            if data.get(2..2 + n)? <= wanted {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        let mut block = at(self.starts, self.roots, lo.checked_sub(1)?)?;
        let mut old = [0u8; ROOT_LIMIT];
        let mut size = 0;
        for _ in 0..16 {
            let flags = val(block, 0)?;
            let (base, tail, count) = (flags & 31, (flags >> 5) & 31, flags >> 10);
            if base > size || tail == 0 || count == 0 || count > 28 {
                return None;
            }
            size = base + tail;
            old.get_mut(base..size)?
                .copy_from_slice(block.get(2..2 + tail)?);
            let begin = 2 + tail;
            let end = begin + count * 2;
            match old[..size].cmp(wanted) {
                Ordering::Less => block = block.get(end..)?,
                Ordering::Greater => return None,
                Ordering::Equal => return block.get(begin..end),
            }
        }
        None
    }

    fn check(&self, ix: usize, x: &[u8], y: &[u8]) -> Option<(u8, u8)> {
        let mut raw = at(self.endings, self.classes, ix)?;
        let (mut a, mut b) = (0, 0);
        while let Some((&flag, data)) = raw.split_first() {
            let n = usize::from(flag & 15);
            let tag = flag >> 4;
            if n > END_LIMIT || !matches!(tag, NOUN | ADJ | PART | VERB) {
                return None;
            }
            let s = data.get(..n)?;
            if s == x {
                a |= tag;
            }
            if s == y {
                b |= tag;
            }
            if a != 0 && b != 0 {
                return Some((a, b));
            }
            raw = data.get(n..)?;
        }
        None
    }
}

fn word(s: &str) -> Option<([u8; WORD_LIMIT], usize)> {
    if !(6..=2 * WORD_LIMIT).contains(&s.len()) {
        return None;
    }
    let mut data = [0u8; WORD_LIMIT];
    for (i, ch) in s.chars().enumerate() {
        if !('а'..='я').contains(&ch) {
            return None;
        }
        data[i] = (ch as u32 - 'а' as u32 + 1) as u8;
    }
    Some((data, s.len() / 2))
}

pub(super) fn pair(x: &str, y: &str) -> Option<(u8, u8)> {
    lookup(DATA, x, y)
}

pub(super) fn short(x: &str, y: &str) -> Option<(u8, u8)> {
    lookup(EXTRA, x, y)
}

fn lookup(data: &[u8], x: &str, y: &str) -> Option<(u8, u8)> {
    let (a, n) = word(x)?;
    let (b, m) = word(y)?;
    let common = (0..n.min(m))
        .take_while(|i| a[*i] == b[*i])
        .count()
        .min(ROOT_LIMIT);
    let start = 3.max(n.max(m).saturating_sub(END_LIMIT));
    if common < start {
        return None;
    }
    let table = Table::unpack(data)?;
    let (mut first, mut second) = (0, 0);
    for i in (start..=common).rev() {
        let Some(ids) = table.find(&a[..i]) else {
            continue;
        };
        for j in (0..ids.len()).step_by(2) {
            if let Some((u, v)) = table.check(val(ids, j)?, &a[i..n], &b[i..m]) {
                first |= u;
                second |= v;
            }
        }
    }
    (first != 0 && second != 0).then_some((first, second))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dictionary_read_bounds_and_symmetry() {
        let table = Table::unpack(DATA).unwrap();
        assert!(Table::unpack(&DATA[..DATA.len() - 1]).is_none());
        assert!(at(table.starts, table.roots, 0).is_some());
        assert!(Table::unpack(&EXTRA[..EXTRA.len() - 1]).is_none());
        assert_eq!(short("маленькая", "маленькие"), Some((ADJ, ADJ)));
        assert_eq!(short("чистые", "чистого"), Some((ADJ, ADJ)));
        assert_eq!(short("сухая", "сухими"), Some((ADJ, ADJ)));
        assert_eq!(short("желтые", "черные"), None);
        for n in [0, 4, 6, 8, 12, 16, 20, 20 + 4 * 726, 20 + 4 * 727] {
            let mut changed = DATA.to_vec();
            changed[n] ^= 255;
            assert!(Table::unpack(&changed).is_none());
        }
        for (a, b, left, right) in [
            ("пеня", "пени", NOUN, NOUN),
            ("курьер", "курьера", NOUN, NOUN),
            ("сроки", "срок", NOUN, NOUN),
            ("получен", "полученным", PART, PART),
            ("получено", "получили", PART, VERB),
            ("срочный", "срочной", ADJ, ADJ),
        ] {
            let (u, v) = pair(a, b).unwrap_or_else(|| panic!("{a} {b}"));
            assert!(u & left != 0 && v & right != 0);
            assert_eq!(pair(b, a), Some((v, u)));
        }
        for (a, b) in [
            ("рента", "рейс"),
            ("сроки", "срочный"),
            ("мин", "минусы"),
            ("дом", "дoм"),
            ("2026", "2027"),
            ("количество", "сколько"),
            ("минус", "плюс"),
            ("отказано", "подтверждено"),
        ] {
            assert_eq!(pair(a, b), None, "{a} {b}");
        }
    }
}
