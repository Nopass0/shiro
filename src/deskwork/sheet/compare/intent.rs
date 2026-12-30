//! Явная адресация двух показателей. Смотрим только заголовки и единицы.
//! Название должно совпасть целиком. При конкурирующих разборах отказываем.
//! Команда ничего не запускает. Для полей и расчёта нужны разные нажатия.

use super::{memory::Columns, *};
mod phrasing;

pub(super) const HELP: &str =
    "Назови два полных заголовка по порядку, например «Сравни цену и тариф». Либо укажи только условие.";
const UNIT: &str = "Для этой команды нужны одинаковые явные единицы в обоих заголовках.";
const DUPLICATE: &str = "Есть несколько подходящих столбцов. Уточни название или выбери вручную.";
const KEY: &str = "Показатель уже выбран как ключ. Сначала поменяй ключ.";
const ORDER: &str = "Для сверки по заказам выбери номер или код заказа как ключ в обеих таблицах.";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    #[cfg(test)]
    Direct,
    #[cfg(test)]
    Forms,
    #[cfg(test)]
    Previous,
    #[cfg(test)]
    Grammar,
    #[cfg(test)]
    Dictionary,
    #[cfg(test)]
    Strict,
    #[cfg(test)]
    Suffix,
    #[cfg(test)]
    Control,
    #[cfg(test)]
    Ordered,
    Full,
}

impl Mode {
    fn roles(self) -> bool {
        #[cfg(test)]
        if matches!(self, Self::Direct | Self::Forms) {
            return false;
        }
        true
    }
    fn expanded(self) -> bool {
        #[cfg(test)]
        if matches!(self, Self::Direct | Self::Forms | Self::Previous) {
            return false;
        }
        true
    }
    fn dictionary(self) -> bool {
        #[cfg(test)]
        if matches!(self, Self::Grammar) {
            return false;
        }
        self.expanded()
    }
    fn order(self, x: &str, y: &str) -> u8 {
        use word_order::Method;
        let mode = match self {
            Self::Full => Method::Joint,
            #[cfg(test)]
            Self::Ordered => Method::Joint,
            #[cfg(test)]
            Self::Strict => Method::Strict,
            #[cfg(test)]
            Self::Suffix => Method::Suffix,
            #[cfg(test)]
            Self::Control => Method::Control,
            #[cfg(test)]
            _ => return 0,
        };
        word_order::role(x, y, mode)
    }
}

#[derive(PartialEq, Eq, Debug)]
pub(super) struct Intent {
    pub(super) fields: Option<[usize; 2]>,
    pub(super) query: Option<Query>,
    pub(super) approximate: bool,
    pub(super) inverted: bool,
    by_order: bool,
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
        ("ов", &["ами"][..]),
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
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '₽' | '€' | '$' => {
                out.push(' ');
                out.push(c);
                out.push(' ');
            }
            ',' | ':'
                if out.ends_with(|c: char| c.is_ascii_digit())
                    && chars.peek().is_some_and(char::is_ascii_digit) =>
            {
                out.push(c)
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
            "метрах" => "м",
            "сантиметрах" => "см",
            "километрах" => "км",
            "минутах" => "мин",
            "днях" => "дн",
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
            &["из", folder],
            &["из", adj, "таблицы"],
            &["из", adj, "выгрузки"],
            &["из", adj, "книги"],
            &[prep, adj, "таблице"],
            &[prep, adj, "выгрузке"],
            &[prep, adj, "книге"],
            &[prep, nom, "файле"],
            &[prep, nom],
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
                | "графу"
                | "графой"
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

// Разрешаем разные падежи, сохраняя каждое уточнение. Не применяем
// расстояние редактирования и не меняем числа, отрицания или предлоги.
fn compatible(head: &str, word: &str, mode: Mode) -> Option<bool> {
    if same(head, word) {
        return Some(false);
    }
    #[cfg(test)]
    if mode == Mode::Direct {
        return None;
    }
    let russian = |s: &str| s.chars().count() >= 3 && s.chars().all(|c| ('а'..='я').contains(&c));
    if !russian(head) || !russian(word) {
        return None;
    }
    let protected = |s: &str| {
        matches!(
            s,
            "после"
                | "перед"
                | "через"
                | "без"
                | "под"
                | "над"
                | "вне"
                | "или"
                | "нет"
                | "при"
                | "для"
                | "вчера"
                | "сегодня"
                | "завтра"
                | "итого"
                | "всего"
        )
    };
    if protected(head) || protected(word) {
        return None;
    }
    if inflect::agrees(head, word) {
        return Some(true);
    }
    if mode.dictionary() && declension::pair(head, word).is_some() {
        return Some(true);
    }
    if mode == Mode::Full && declension::short(head, word).is_some() {
        return Some(true);
    }
    // Для перехода от названия к действию («зачислено» → «зачислили»)
    // нужно отдельное согласие классификатора роли и явные признаки
    // связанной формы. Общей категории «получено» недостаточно.
    if !mode.roles() || head.chars().count() < 5 || word.chars().count() < 5 {
        return None;
    }
    let prefix = head
        .chars()
        .zip(word.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let participle = |s: &str| s.ends_with("но") || s.ends_with("то");
    let nominal = |s: &str| {
        [
            "ние",
            "ния",
            "нию",
            "нием",
            "ний",
            "ниями",
            "ка",
            "ки",
            "ку",
            "кой",
        ]
        .iter()
        .any(|end| s.ends_with(end))
    };
    let operation = |a: &str, b: &str| {
        (participle(a) && (b.ends_with("ли") || nominal(b)))
            || (nominal(a) && b.ends_with("ли"))
            || (matches!(a, "возврат" | "возврата" | "возвраты" | "возвратов")
                && matches!(b, "вернули" | "возвращено"))
    };
    let action = operation(head, word) || operation(word, head);
    let related = (prefix >= 5
        && [head, word]
            .iter()
            .all(|s| s.chars().count().saturating_sub(prefix) <= 5))
        || (head.starts_with("возвр") && word.starts_with("верну"))
        || (word.starts_with("возвр") && head.starts_with("верну"));
    if action && related && memory::action_agrees(head, word) {
        return Some(true);
    }
    None
}

fn kind(word: &str, mask: u8) -> bool {
    declension::pair(word, word).is_some_and(|(k, _)| k & mask != 0 && k & !mask == 0)
}

// Не сортируем слова фразы. Меняем местами ровно два компонента,
// причём направление задаёт сеть. Оба слова должны соответствовать
// полному заголовку и ролям пары. «Стоимость заказа» и «заказ стоимости»
// переставлять нельзя, это два существительных.
fn reversed(header: &[String], sought: &[&str], mode: Mode) -> bool {
    use declension::{NOUN, PART, VERB};
    let ([a, b], [x, y]) = (header, sought) else {
        return false;
    };
    if compatible(a, y, mode).is_none() || compatible(b, x, mode).is_none() {
        return false;
    }
    let paired = |modifier: &str, word: &str, flag: u8| {
        if mode != Mode::Full {
            return false;
        }
        let adj = declension::ADJ | declension::PART;
        let supports =
            |forms: Option<(u8, u8)>| forms.is_some_and(|(m, n)| m & adj != 0 && n & adj != 0);
        if !supports(declension::short(modifier, word))
            && !supports(declension::pair(modifier, word))
        {
            return false;
        }
        // При омонимии уточняем категорию по общей парадигме двух форм.
        // Запрашиваем подтверждение направления для обеих пар слов.
        if word == modifier && declension::short(modifier, word).is_none() {
            return false;
        }
        let confirm = |a: &str, b: &str, expect: u8| {
            let k = mode.order(a, b);
            k == expect || (k == 0 && word_order::raw(a, b, word_order::MODEL) == expect)
        };
        confirm(x, y, flag) && confirm(a, b, 3 - flag)
    };
    let (object, noun) = match mode.order(x, y) {
        1 if mode.order(a, b) == 2 => (a, y),
        2 if mode.order(a, b) == 1 => (b, x),
        3 if kind(b, VERB | PART) => (a, y),
        4 if kind(a, VERB | PART) => (b, x),
        _ if paired(a, y, 2) => (b, x),
        _ if paired(b, x, 1) => (a, y),
        _ => return false,
    };
    kind(object, NOUN) && declension::pair(object, noun) == Some((NOUN, NOUN))
}

fn resolve(
    side: &[Name],
    raw: &[&str],
    right: bool,
    mode: Mode,
    both: bool,
) -> Result<Option<(usize, bool)>, &'static str> {
    let mut sought = trim(raw, right);
    let mut unit = take_unit(&mut sought);
    let spoken = sought
        .strip_prefix(&["тем", "сколько"])
        .or_else(|| sought.strip_prefix(&["сколько"]));
    if let Some(phrase) = spoken {
        sought = phrase;
        if let Some(u) = phrase.first().and_then(|word| condition::unit_word(word)) {
            if unit.replace(u).is_some() {
                return Err(UNIT);
            }
            sought = &phrase[1..];
        }
    }
    if sought.is_empty() {
        return Ok(None);
    }
    let mut result = None;
    for (index, head) in side.iter().enumerate() {
        if unit.is_some_and(|u| head.unit.as_deref() != Some(u)) {
            continue;
        }
        let matched = if head.words.len() == sought.len() {
            head.words
                .iter()
                .zip(sought)
                .try_fold(false, |prior, (a, b)| {
                    compatible(a, b, mode).map(|approx| approx || prior)
                })
                .or_else(|| reversed(&head.words, sought, mode).then_some(true))
                .or_else(|| {
                    (mode == Mode::Full && phrasing::agreement(&head.words, sought, mode))
                        .then_some(true)
                })
        } else if let ([name], ["стоимость", operation]) = (head.words.as_slice(), sought)
        {
            // Без явной валюты «стоимость» не подразумевается. Если кроме
            // «Резка» есть «Стоимость резки», ответ остаётся неоднозначным.
            (mode.dictionary()
                && both
                && matches!(head.unit.as_deref(), Some("₽" | "$" | "€"))
                && kind(name, declension::NOUN)
                && declension::pair(name, operation) == Some((declension::NOUN, declension::NOUN)))
            .then_some(true)
        } else {
            None
        };
        if let Some(approximate) = matched {
            if result.is_some() {
                return Err(DUPLICATE);
            }
            result = Some((index, approximate));
        }
    }
    Ok(result)
}

fn pair(
    sides: &[Vec<Name>; 2],
    left: &[&str],
    right: &[&str],
    mode: Mode,
    both: bool,
) -> Result<Option<([usize; 2], bool)>, &'static str> {
    let mut parts = [
        resolve(&sides[0], left, false, mode, both)?,
        resolve(&sides[1], right, true, mode, both)?,
    ];
    // Общий объект в «сколько квитанций выдали и сколько приняли».
    // Дополняем только явную конструкцию с двумя глаголами и меткой
    // количества с обеих сторон. Безымянный итог второй таблицы
    // конкурирует с восстановленной фразой и не подходит по умолчанию.
    if !both && mode.dictionary() {
        let words = [left, right];
        for i in 0..2 {
            let short = words[i].strip_prefix(&["тем"]).unwrap_or(words[i]);
            let long = words[1 - i].strip_prefix(&["тем"]).unwrap_or(words[1 - i]);
            if let (["сколько", x, y], ["сколько", action]) = (long, short) {
                if condition::unit_word(x).is_some() || condition::unit_word(y).is_some() {
                    continue;
                }
                let noun = match mode.order(x, y) {
                    3 => *y,
                    4 => *x,
                    _ => return Ok(None),
                };
                if !kind(action, declension::VERB) {
                    continue;
                }
                if parts[i].is_some() {
                    return Err(DUPLICATE);
                }
                if mode.order(noun, action) != 4 {
                    return Ok(None);
                }
                parts[i] = resolve(&sides[i], &[action, noun], i == 1, mode, false)?
                    .map(|(j, _)| (j, true));
            }
        }
    }
    let [Some((x, a)), Some((y, b))] = parts else {
        return Ok(None);
    };
    let unit = sides[0][x].unit.as_deref();
    if unit.is_none_or(str::is_empty) || unit != sides[1][y].unit.as_deref() {
        return Err(UNIT);
    }
    Ok(Some(([x, y], a || b)))
}

fn order_scope<'a>(mut s: &'a str, order: &mut bool) -> &'a str {
    for hint in [
        "по номерам заказов",
        "по номеру заказа",
        "по коду заказа",
        "по кодам заказов",
        "по заказам",
        "по каждому заказу",
        "заказ за заказом",
        "для каждого заказа",
    ] {
        if let Some(body) = s
            .strip_prefix(hint)
            .filter(|t| t.starts_with([' ', ',', ':']))
        {
            *order = true;
            s = body.trim_start_matches([' ', ',', ':']);
        } else if let Some(body) = s
            .strip_suffix(hint)
            .filter(|t| t.ends_with([' ', ',', ':']))
        {
            *order = true;
            s = body.trim_end_matches([' ', ',', ':']);
        }
    }
    s
}

fn addressing(line: &str, mode: Mode) -> Option<(&str, bool, bool)> {
    const ACTIONS: &[&str] = &[
        "нужна сверка",
        "сделай сопоставление",
        "найди разницу между",
        "покажи разницу между",
        "рассчитай разницу между",
        "нужно сопоставление",
        "нужно сравнение",
        "сделай сверку",
        "сделай сравнение",
        "проведи сверку",
        "можно сверку",
        "сверку",
        "сверка",
        "сравнение",
        "сопоставление",
        "сверь",
        "сравни",
        "сопоставь",
        "сверить",
        "сравнить",
        "сопоставить",
        "проверь",
        "проверить",
        "сравним",
        "сверим",
        "сопоставим",
        "проверим",
        "посмотрим",
        "сходится ли",
        "совпадает ли",
    ];
    let mut order = false;
    let trim = |s: &str, prefix: &str| {
        s.starts_with(prefix)
            && s.as_bytes()
                .get(prefix.len())
                .is_some_and(|c| matches!(*c, b' ' | b',' | b':'))
    };
    let mut body = line.trim_matches([' ', ',']);
    let mut both = false;
    if mode.expanded() {
        for _ in 0..4 {
            let old = body;
            body = order_scope(body, &mut order);
            for item in ["в обеих таблицах", "в обеих выгрузках", "в обоих файлах"]
            {
                if trim(body, item) {
                    body = body[item.len()..].trim_start_matches([' ', ',', ':']);
                    both = true;
                    break;
                }
            }
            for s in [
                "мне нужно",
                "мне надо",
                "давай",
                "пожалуйста",
                "можешь",
                "нужно",
                "надо",
            ] {
                if trim(body, s) {
                    body = body[s.len()..].trim_start_matches([' ', ',', ':']);
                    break;
                }
            }
            if body == old {
                break;
            }
        }
    }
    for s in [
        "пожалуйста",
        "можешь",
        "можно",
        "давай",
        "надо",
        "нужно",
        "хочу",
        "помоги",
        "попробуй",
    ] {
        if trim(body, s) {
            body = body[s.len()..].trim_start_matches([' ', ',', ':']);
        }
    }
    body = order_scope(body, &mut order);
    if mode.expanded() && trim(body, "посмотри") {
        body = body["посмотри".len()..].trim_start_matches([' ', ',', ':']);
    } else if let Some(action) = ACTIONS.iter().find(|s| trim(body, s)) {
        body = body[action.len()..].trim_start_matches([' ', ',', ':']);
    } else {
        if mode.expanded() {
            body = body
                .strip_suffix(" эти цифры")
                .or_else(|| body.strip_suffix(" эти показатели"))
                .unwrap_or(body);
        }
        let pos = ACTIONS.iter().find_map(|s| {
            body.strip_suffix(s)
                .filter(|part| part.ends_with([' ', ',']))
        })?;
        body = pos.trim_end_matches([' ', ',']);
    }
    for s in [
        "пожалуйста",
        "в двух файлах",
        "в двух таблицах",
        "по строкам",
        "между собой",
        "столбцы",
        "колонки",
        "поля",
        "показатели",
        "совпадают ли",
        "совпадает ли",
        "сходятся ли",
        "сходится ли",
        "одинаковы ли",
        "есть ли разница между",
        "разницу между",
    ] {
        if trim(body, s) {
            body = body[s.len()..].trim_start_matches([' ', ',', ':']);
        }
    }
    Some((order_scope(body, &mut order), order, both))
}

pub(super) fn parse(
    command: &str,
    cols: [Columns<'_>; 2],
    mode: Mode,
) -> Result<Intent, &'static str> {
    let error = match Query::parse(command) {
        Ok(query) => {
            return Ok(Intent {
                fields: None,
                approximate: false,
                inverted: false,
                by_order: false,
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
    let line = normalized.trim_end_matches(['.', '!', '?']);
    let mut scoped = false;
    let text = if mode == Mode::Full {
        phrasing::scoped(line, &mut scoped)
    } else {
        line
    };
    let terminal = if mode == Mode::Full {
        text.strip_prefix("а ").unwrap_or(text)
    } else {
        text
    };
    let use_infix = mode == Mode::Full
        && ["сравнить", "сверить", "сопоставить"]
            .iter()
            .any(|word| terminal.ends_with(&format!(" сможешь {word}")));
    let changed;
    let (body, by_order, both) =
        if let Some(regular) = addressing(terminal, mode).filter(|_| !use_infix) {
            regular
        } else if mode == Mode::Full {
            changed = phrasing::rewrite(text).ok_or(error)?;
            (changed.0.as_str(), changed.1, false)
        } else {
            return Err(error);
        };
    let by_order = by_order || scoped;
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
        let mut by_order = by_order;
        let clause = order_scope(
            body[..split].trim_end_matches([' ', '.', ',', ':', ';']),
            &mut by_order,
        );
        let clause = if mode == Mode::Full {
            phrasing::scoped(clause, &mut by_order)
        } else {
            clause
        };
        let clean = clean(clause);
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
        let mut record = |([i, j], approximate): ([usize; 2], bool),
                          inverted: bool|
         -> Result<(), &'static str> {
            if query
                .as_ref()
                .is_some_and(|q| !q.units_match(&sides[0][i].unit, &sides[1][j].unit))
            {
                return Err(UNIT);
            }
            let value = Intent {
                fields: Some([i, j]),
                approximate: approximate || inverted,
                inverted,
                by_order,
                query: query.clone(),
                condition: rest.to_string(),
            };
            if hit.as_ref().is_some_and(|prev: &Intent| {
                prev.fields != value.fields
                    || prev.query != value.query
                    || prev.by_order != value.by_order
            }) {
                return Err(DUPLICATE);
            }
            hit = Some(value);
            Ok(())
        };
        let mut directed =
            |left: &[&str], right: &[&str], shared: bool| -> Result<(), &'static str> {
                let regular = pair(&sides, left, right, mode, false)?;
                let extra = if shared && mode == Mode::Full {
                    phrasing::shared(&sides, left, right, mode, false)?
                } else {
                    None
                };
                if let Some(found) = regular {
                    record(found, false)?;
                }
                if let Some(found) = extra {
                    record(found, false)?;
                }
                if mode == Mode::Full && left != right {
                    let mut reverse = |rev: ([usize; 2], bool)| -> Result<(), &'static str> {
                        if regular.or(extra).is_none_or(|r| r.0 != rev.0) {
                            if phrasing::protected_direction(query.as_ref()) {
                                return Err(phrasing::DIRECTION);
                            }
                            record(rev, true)?;
                        }
                        Ok(())
                    };
                    if let Some(rev) = pair(&sides, right, left, mode, false)? {
                        reverse(rev)?;
                    }
                    if shared {
                        if let Some(found) = phrasing::shared(&sides, left, right, mode, true)? {
                            reverse(found)?;
                        }
                    }
                }
                Ok(())
            };
        for (at, word) in all.iter().enumerate() {
            if matches!(*word, "и" | "с" | "со" | "против" | "а" | "по") {
                directed(&all[..at], &all[at + 1..], *word == "и")?;
            }
            if *word == "по" && all[at + 1..].starts_with(&["сравнению", "с"]) {
                directed(&all[..at], &all[at + 3..], false)?;
            }
        }
        // Одно имя допустимо лишь при явном указании обеих таблиц.
        if both {
            if let Some(found) = pair(&sides, &all, &all, mode, true)? {
                record(found, false)?;
            }
        }
        for part in [
            ["в", "обоих", "файлах"],
            ["в", "обеих", "таблицах"],
            ["в", "обеих", "выгрузках"],
        ] {
            if let Some(name) = all.strip_suffix(&part).or_else(|| all.strip_prefix(&part)) {
                if let Some(pair) = pair(&sides, name, name, mode, true)? {
                    record(pair, false)?;
                }
            }
        }
    }
    hit.ok_or(HELP)
}

pub(super) fn interpret(line: &str, picks: [&Pick; 2]) -> Result<Intent, &'static str> {
    let goal = parse(line, picks.map(example::columns), Mode::Full)?;
    if goal.by_order
        && !picks.iter().all(|pick| {
            pick.chosen[0]
                .and_then(|i| pick.view.headers.get(i))
                .is_some_and(|h| {
                    matches!(
                        h.trim().to_lowercase().as_str(),
                        "номер заказа"
                            | "№ заказа"
                            | "код заказа"
                            | "заказ"
                            | "id заказа"
                            | "идентификатор заказа"
                    )
                })
        })
    {
        return Err(ORDER);
    }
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
