//! Явная адресация двух показателей. Смотрим только заголовки и единицы.
//! Название должно совпасть целиком. При конкурирующих разборах отказываем.
//! Команда ничего не запускает. Для полей и расчёта нужны разные нажатия.

use super::{memory::Columns, *};

pub(super) const HELP: &str =
    "Назови два полных заголовка по порядку, например «Сравни цену и тариф». Либо укажи только условие.";
const UNIT: &str = "Для этой команды нужны одинаковые явные единицы в обоих заголовках.";
const DUPLICATE: &str = "Есть несколько подходящих столбцов. Уточни название или выбери вручную.";
const KEY: &str = "Показатель уже выбран как ключ. Сначала поменяй ключ.";

#[derive(PartialEq, Eq, Debug)]
pub(super) struct Intent {
    pub(super) fields: Option<[usize; 2]>,
    pub(super) query: Option<Query>,
    // Хранится только текст оставшегося условия для проверки и правки в форме.
    condition: String,
}

// Винительный и творительный падежи. Не обрезаем произвольные окончания:
// «ценой» подходит к «цена», а «цены» и «ценность» не заменяют «цену».
fn same(head: &str, word: &str) -> bool {
    if head == word {
        return true;
    }
    if head.chars().count() < 3 || !head.chars().all(|c| ('а'..='я').contains(&c)) {
        return false;
    }
    for (ending, variants) in [
        ("ая", &["ую", "ой"][..]),
        ("яя", &["юю", "ей"]),
        ("ое", &["ым"]),
        ("ее", &["им"]),
        ("ий", &["им"]),
        ("ый", &["ым"]),
        ("ой", &["ым"]),
        ("ые", &["ыми"]),
        ("ие", &["ими"]),
        ("а", &["у", "ой", "ою", "ами"]),
        ("я", &["ю", "ей", "ею", "ями"]),
        ("ь", &["ью", "ем"]),
        ("й", &["ем"]),
        ("ы", &["ами"]),
        ("и", &["ями", "ами"]),
        ("е", &["ем"]),
        ("о", &["ом"]),
    ] {
        if let Some(root) = head.strip_suffix(ending) {
            if let Some(tail) = word.strip_prefix(root) {
                if root.chars().count() >= 2 && variants.contains(&tail) {
                    return true;
                }
            }
        }
    }
    head.ends_with(|c| "бвгджзклмнпрстфхцчшщ".contains(c))
        && matches!(word.strip_prefix(head), Some("ом" | "ем"))
}

fn clean(s: &str) -> String {
    // Кавычки и скобки в заголовках служат границами слов.
    // Сохраняем знаки, цифры, отрицания, даты и уточнения.
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '₽' | '€' | '$' => {
                out.push(' ');
                out.push(c);
                out.push(' ');
            }
            '«' | '»' | '“' | '”' | '„' | '"' | ',' | ':' | ';' | '(' | ')' => {
                out.push(' ')
            }
            _ => out.push(c),
        }
    }
    out
}

fn take_unit<'a>(words: &mut &'a [&'a str]) -> Option<&'static str> {
    let (&end, mut others) = words.split_last()?;
    let token = end.trim_end_matches('.');
    let unit = condition::unit_word(token).or_else(|| {
        Some(match token {
            "рублях" | "rur" => "₽",
            "долларах" => "$",
            "штуках" | "pcs" => "шт",
            "килограммах" | "kg" => "кг",
            "литрах" => "л",
            "часах" => "ч",
            _ => return None,
        })
    })?;
    if others.ends_with(&["в"]) {
        others = &others[..others.len() - 1];
    }
    *words = others;
    Some(unit)
}

fn trim<'a>(mut words: &'a [&'a str], right: bool) -> &'a [&'a str] {
    let (adj, prep, folder, nom, loc) = if right {
        ("второй", "во", "второго", "втором", "справа")
    } else {
        ("первой", "в", "первого", "первом", "слева")
    };
    // Целиком поглощается только метка стороны. "Во второй" не может
    // относиться к первой, в частности при обратном порядке файлов.
    for _ in 0..3 {
        let before = words.len();
        for part in [
            &[loc][..],
            &["из", folder, "файла"],
            &["из", adj, "таблицы"],
            &["из", adj, "выгрузки"],
            &[prep, adj, "таблице"],
            &[prep, adj, "выгрузке"],
            &[prep, nom, "файле"],
            &["из", adj],
            &[prep, adj],
            &["для", adj, "таблицы"],
        ] {
            words = words
                .strip_prefix(part)
                .or_else(|| words.strip_suffix(part))
                .unwrap_or(words);
        }
        if words.len() == before {
            break;
        }
    }
    if let [prefix, tail @ ..] = words {
        if matches!(
            *prefix,
            "столбец"
                | "столбцом"
                | "колонку"
                | "колонкой"
                | "показатель"
                | "показателем"
                | "поле"
                | "полем"
        ) {
            words = tail;
        }
    }
    words
}

struct Name {
    words: Vec<String>,
    unit: Option<String>,
}
impl Name {
    fn prepare(s: &str, unit: &Option<String>) -> Self {
        let text = clean(&s.to_lowercase().replace('ё', "е"));
        let all: Vec<_> = text.split_whitespace().collect();
        let mut parts = all.as_slice();
        let marked = take_unit(&mut parts);
        let unit = unit.clone().filter(|u| marked.is_none_or(|m| m == u));
        Self {
            words: parts.iter().map(|w| (*w).to_string()).collect(),
            unit,
        }
    }
}

fn resolve(side: &[Name], raw: &[&str], right: bool) -> Result<Option<usize>, &'static str> {
    let mut sought = trim(raw, right);
    let unit = take_unit(&mut sought);
    if sought.is_empty() {
        return Ok(None);
    }
    let mut result = None;
    for (index, head) in side.iter().enumerate() {
        if head.words.len() == sought.len()
            && unit.is_none_or(|u| head.unit.as_deref() == Some(u))
            && head.words.iter().zip(sought).all(|(h, g)| same(h, g))
        {
            if result.is_some() {
                return Err(DUPLICATE);
            }
            result = Some(index);
        }
    }
    Ok(result)
}

fn pair(
    sides: &[Vec<Name>; 2],
    left: &[&str],
    right: &[&str],
) -> Result<Option<[usize; 2]>, &'static str> {
    let (Some(x), Some(y)) = (
        resolve(&sides[0], left, false)?,
        resolve(&sides[1], right, true)?,
    ) else {
        return Ok(None);
    };
    let unit = sides[0][x].unit.as_deref();
    if unit.is_none_or(str::is_empty) || unit != sides[1][y].unit.as_deref() {
        return Err(UNIT);
    }
    Ok(Some([x, y]))
}

fn addressing(line: &str) -> Option<&str> {
    let s = line.trim_start_matches([' ', ',']);
    let s = s
        .strip_prefix("пожалуйста")
        .or_else(|| s.strip_prefix("давай"))
        .unwrap_or(s)
        .trim_start_matches([' ', ',']);
    let (action, rest) = s.split_once([' ', ',', ':'])?;
    if !matches!(
        action,
        "сверь"
            | "сравни"
            | "сопоставь"
            | "сверить"
            | "сравнить"
            | "сопоставить"
            | "проверь"
            | "сравним"
            | "сверим"
            | "сопоставим"
    ) {
        return None;
    }
    let mut rest = rest.trim_start_matches([' ', ',', ':']);
    for part in [
        "пожалуйста",
        "в двух файлах",
        "в двух таблицах",
        "по строкам",
        "между собой",
        "столбцы",
        "колонки",
        "поля",
        "показатели",
    ] {
        if let Some(tail) = rest
            .strip_prefix(part)
            .filter(|s| s.starts_with([' ', ':', ',']))
        {
            rest = tail.trim_start_matches([' ', ',', ':']);
        }
    }
    Some(rest)
}

pub(super) fn parse(command: &str, cols: [Columns<'_>; 2]) -> Result<Intent, &'static str> {
    let error = match Query::parse(command) {
        Ok(query) => {
            return Ok(Intent {
                fields: None,
                query,
                condition: String::new(),
            })
        }
        Err(e) => e,
    };
    if command.chars().count() > 180 || command.chars().any(char::is_control) {
        return Err(HELP);
    }
    let normalized = command
        .to_lowercase()
        .replace('ё', "е")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let body = addressing(normalized.trim_end_matches(['.', '!'])).ok_or(error)?;
    let sides = cols.map(|c| {
        c.headers
            .iter()
            .zip(c.units)
            .map(|(h, u)| Name::prepare(h, u))
            .collect::<Vec<_>>()
    });
    let mut hit = None;
    // Перебираем границу между названиями и условием. Дробную запятую
    // и единицы в подзадаче оставляем исходному, более строгому парсеру.
    for split in body
        .match_indices([' ', '.', ',', ':', ';'])
        .map(|(i, _)| i)
        .chain([body.len()])
    {
        let rest = body[split..].trim_start_matches([' ', '.', ',', ':', ';']);
        let rest = rest
            .strip_prefix("и ")
            .or_else(|| rest.strip_prefix("а "))
            .unwrap_or(rest);
        let query = if split == body.len() {
            None
        } else if let Ok(Some(q)) = Query::parse(rest) {
            Some(q)
        } else {
            continue;
        };
        let clean = clean(body[..split].trim_end_matches([' ', '.', ',', ':', ';']));
        let all: Vec<_> = clean.split_whitespace().collect();
        if all.is_empty()
            || all.iter().any(|w| {
                matches!(
                    *w,
                    "не" | "или"
                        | "кроме"
                        | "отправь"
                        | "отправить"
                        | "удали"
                        | "удалить"
                        | "запиши"
                        | "перешли"
                        | "вместо"
                )
            })
        {
            continue;
        }
        let mut record = |[i, j]: [usize; 2]| -> Result<(), &'static str> {
            if query
                .as_ref()
                .is_some_and(|q| !q.units_match(&sides[0][i].unit, &sides[1][j].unit))
            {
                return Err(UNIT);
            }
            let value = Intent {
                fields: Some([i, j]),
                query: query.clone(),
                condition: rest.to_string(),
            };
            if hit.as_ref().is_some_and(|prev: &Intent| {
                prev.fields != value.fields || prev.query != value.query
            }) {
                return Err(DUPLICATE);
            }
            hit = Some(value);
            Ok(())
        };
        for (at, word) in all.iter().enumerate() {
            if matches!(*word, "и" | "с" | "со" | "против" | "а") {
                if let Some(pair) = pair(&sides, &all[..at], &all[at + 1..])? {
                    record(pair)?;
                }
            }
        }
        // Одно имя допустимо лишь при явном указании обеих таблиц.
        for part in [
            ["в", "обоих", "файлах"],
            ["в", "обеих", "таблицах"],
            ["в", "обеих", "выгрузках"],
        ] {
            if let Some(name) = all.strip_suffix(&part).or_else(|| all.strip_prefix(&part)) {
                if let Some(pair) = pair(&sides, name, name)? {
                    record(pair)?;
                }
            }
        }
    }
    hit.ok_or(HELP)
}

pub(super) fn interpret(line: &str, picks: [&Pick; 2]) -> Result<Intent, &'static str> {
    let goal = parse(line, picks.map(example::columns))?;
    if let Some(ids) = goal.fields {
        if picks.iter().zip(ids).any(|(p, i)| p.chosen[0] == Some(i)) {
            return Err(KEY);
        }
    }
    Ok(goal)
}

impl Panel {
    pub(super) fn apply_intent(&mut self, expected: &Intent) {
        if self.active()
            || !self.expanded
            || self.global.stopped()
            || self.awaiting()
            || self.preview.is_some()
            || self.saved.is_some()
        {
            return;
        }
        let [Some(a), Some(b)] = self
            .slots
            .each_ref()
            .map(|s| s.as_ref().and_then(|s| s.loaded.as_ref().ok()))
        else {
            return;
        };
        let Ok(current) = interpret(&self.request, [a, b]) else {
            return;
        };
        if current != *expected {
            return;
        }
        let Some(fields) = current.fields else {
            return;
        };
        self.changed_columns();
        for (slot, index) in self.slots.iter_mut().zip(fields) {
            if let Some(pick) = slot.as_mut().and_then(|s| s.loaded.as_mut().ok()) {
                pick.chosen[1] = Some(index);
            }
        }
        self.request = current.condition;
        self.message = "Показатели выбраны. Проверь ключи и примеры в обеих таблицах.".into();
    }
}
