//! A bounded ephemeral project dictionary. Never make a fuzzy match binding.
//! Used only in an opened diary, without running another ASR pass.
use std::collections::BTreeMap;

const ITEMS: usize = 4096;
pub const CHOICE: [&str; 4] = ["Первый", "Второй", "Третий", "Четвёртый"];

#[derive(Default)]
pub struct Names {
    entries: BTreeMap<String, String>,
    too_many: bool,
}

pub fn normal(s: &str) -> Option<String> {
    if s.len() > 96
        || s.chars().count() > 40
        || !s
            .chars()
            .all(|c| matches!(c,'А'..='Я'|'а'..='я'|'Ё'|'ё'|' '|'-'))
    {
        return None;
    }
    let s = s.to_lowercase().replace('ё', "е").replace('-', " ");
    if s.trim() != s
        || s.contains("  ")
        || s.split_whitespace().count() > 3
        || s.chars().count() < 2
    {
        return None;
    }
    Some(s)
}

fn header(line: &str) -> Option<&str> {
    let line = line.trim_start_matches('\u{FEFF}').trim_start();
    let rest = line
        .strip_prefix("Проект")
        .or_else(|| line.strip_prefix("проект"))
        .or_else(|| line.strip_prefix("ПРОЕКТ"))?
        .trim_start();
    let end = match rest.chars().next()? {
        '«' => '»',
        '"' => '"',
        '“' => '”',
        '„' => '“',
        _ => return None,
    };
    let (name, rest) = rest[rest.chars().next()?.len_utf8()..].split_once(end)?;
    if !rest
        .trim_start()
        .starts_with(['.', ':', '-', '—', '–', ','])
    {
        return None;
    }
    Some(name)
}
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Single(String),
    Ask(Vec<String>),
    Missing,
    Many,
}

pub fn target(q: &str) -> Option<String> {
    if q.chars().count() > 320 || q.contains(['\n', '\r', '\t']) {
        return None;
    }
    let s = q.to_lowercase().replace('ё', "е");
    let marks: Vec<_> = s
        .char_indices()
        .filter(|(_, ch)| "«»\"„“”".contains(*ch))
        .collect();
    let &[(a, left), (b, right)] = marks.as_slice() else {
        return None;
    };
    if !matches!(
        (left, right),
        ('«', '»') | ('"', '"') | ('„', '“') | ('“', '”') | ('„', '”')
    ) {
        return None;
    }
    let key = &s[(a + left.len_utf8())..b];
    if key.trim() != key
        || key.is_empty()
        || key.chars().count() > 48
        || !key
            .chars()
            .all(|c| c.is_alphanumeric() || c == ' ' || c == '-')
    {
        return None;
    }
    let stem = format!("{} {}", &s[..a], &s[b + right.len_utf8()..]);
    let has = |roots: &[&str]| {
        stem.split(|c: char| !c.is_alphabetic())
            .any(|word| roots.iter().any(|r| word.starts_with(r)))
    };
    let asks = has(&[
        "наброс",
        "состав",
        "сформулир",
        "напиш",
        "придума",
        "сдела",
        "сочини",
        "черновик",
        "помоги",
        "предлож",
        "приготов",
        "подготов",
        "представь",
        "оформ",
        "написа",
        "набери",
        "набрать",
        "заготовк",
        "ответ",
        "письмо",
        "текст",
        "сообщени",
        "напомни",
        "подтверди",
        "откаж",
        "отказать",
    ]);
    let intent = has(&[
        "подтверж",
        "подтверд",
        "напом",
        "отказ",
        "откаж",
        "приду",
        "буду",
        "присутств",
        "участ",
        "соглас",
        "забы",
        "приеду",
        "смог",
        "могу",
        "получ",
        "подходит",
        "успе",
        "пропущ",
        "пропуст",
        "попаду",
        "выйдет",
        "удастся",
    ]);
    (asks && intent).then(|| format!("«{key}»"))
}

pub fn split(query: &str) -> Option<(&str, &str)> {
    if query.len() > 600 || query.contains(['"', '«', '»', '“', '”', '„', '\t', '\r', '\n'])
    {
        return None;
    }
    let raw = query.trim().trim_end_matches(['.', ',', '!', '?']);
    let (prefix, tail) = raw.rsplit_once(' ').and_then(|_| {
        raw.char_indices()
            .filter(|(i, c)| *c == ' ' && *i > 0)
            .filter_map(|(i, _)| {
                let marker = raw[..i].split_whitespace().last()?;
                matches!(
                    marker.to_lowercase().as_str(),
                    "проекту" | "проекта" | "проект" | "проекте"
                )
                .then_some((&raw[..i], &raw[i + 1..]))
            })
            .next_back()
    })?;
    normal(tail)?;
    Some((prefix, tail))
}

pub fn quote(prefix: &str, tail: &str) -> String {
    format!("{} «{}»", prefix.trim(), tail)
}

fn distance(a: &[char], b: &str, bound: usize) -> usize {
    let mut row = [0usize; 41];
    for (i, x) in row[..=a.len()].iter_mut().enumerate() {
        *x = i
    }
    let mut n = 0;
    for c in b.chars() {
        n += 1;
        if n > a.len() + bound {
            return bound + 1;
        }
        let mut best = n;
        let mut corner = row[0];
        row[0] = n;
        for (ix, &d) in a.iter().enumerate() {
            let prev = row[ix + 1];
            row[ix + 1] = (corner + usize::from(d != c)).min(1 + row[ix].min(prev));
            best = best.min(row[ix + 1]);
            corner = prev;
        }
        if best > bound {
            return bound + 1;
        }
    }
    row[a.len()]
}

impl Names {
    pub fn add(&mut self, line: &str) {
        if self.too_many {
            return;
        }
        let Some(name) = header(line) else { return };
        let Some(k) = normal(name) else { return };
        if let Some(seen) = self.entries.get(&k) {
            if !seen.eq_ignore_ascii_case(name)
                && seen.to_lowercase().replace('ё', "е") != name.to_lowercase().replace('ё', "е")
            {
                self.too_many = true;
                self.entries.clear()
            }
            return;
        }
        if self.entries.len() >= ITEMS {
            self.too_many = true;
            self.entries.clear();
            return;
        }
        self.entries.insert(k, name.to_owned());
    }
    pub fn bytes(&self) -> usize {
        // Conservative allowance for both short strings, keys and tree nodes.
        self.entries.len() * 384
    }
    pub fn offered(&self, heard: &str) -> Outcome {
        let Some(key) = normal(heard) else {
            return Outcome::Missing;
        };
        if self.too_many {
            return Outcome::Many;
        }
        let chars: Vec<_> = key.chars().collect();
        let limit = if chars.len() <= 4 { 1 } else { 2 };
        let mut candidates = Vec::new();
        for (k, raw) in &self.entries {
            if k.len().abs_diff(key.len()) > limit * 2 {
                continue;
            }
            let d = distance(&chars, k, limit);
            if d <= limit {
                candidates.push((d, raw));
                if candidates.len() > 4 {
                    return Outcome::Many;
                }
            }
        }
        candidates.sort_unstable();
        match candidates.as_slice() {
            [] => Outcome::Missing,
            [(0, raw)] => Outcome::Single(raw.to_string()),
            _ => Outcome::Ask(candidates.into_iter().map(|(_, s)| s.clone()).collect()),
        }
    }
}

pub fn ordinal(s: &str) -> Option<usize> {
    let key = s
        .trim()
        .trim_end_matches(['!', '?', '.', ','])
        .trim()
        .to_lowercase()
        .replace('ё', "е");
    let v = key.strip_prefix("вариант ").unwrap_or(&key);
    let v = v.strip_prefix("номер ").unwrap_or(v);
    let v = v
        .strip_suffix(" вариант")
        .or_else(|| v.strip_suffix(" проект"))
        .unwrap_or(v);
    match v {
        "первый" | "один" | "1" => Some(0),
        "второй" | "два" | "2" => Some(1),
        "третий" | "три" | "3" => Some(2),
        "четвертый" | "четыре" | "4" => Some(3),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn never_silently_replace_a_name() {
        let mut list = Names::default();
        list.add("Проект «Капля». Звонок в 17:00.");
        assert_eq!(list.offered("Капля"), Outcome::Single("Капля".into()));
        assert_eq!(list.offered("Папля"), Outcome::Ask(vec!["Капля".into()]));
        list.add("Проект «Капли». Встреча в среду.");
        assert_eq!(
            list.offered("капли"),
            Outcome::Ask(vec!["Капли".into(), "Капля".into()])
        );
        assert_eq!(list.offered("Поле"), Outcome::Missing);
        assert_eq!(ordinal("второй проект"), Some(1));
        assert!(ordinal("не второй").is_none());
        assert_eq!(
            split("Составь отказ от занятия по проекту Красный мост."),
            Some(("Составь отказ от занятия по проекту", "Красный мост"))
        );
        assert!(split("найди встречу по проекту «Капля»").is_none());
        assert!(split("Покажи проект Капля и проект с _").is_none());
    }
    #[test]
    fn collisions_refuse_an_incomplete_dictionary() {
        let mut list = Names::default();
        list.add("Проект «Север-Юг». Встреча в 11:15.");
        list.add("Проект «Север Юг». Встреча в 13:00.");
        assert_eq!(list.offered("север юг"), Outcome::Many);
        assert_eq!(list.bytes(), 0);
    }
}
