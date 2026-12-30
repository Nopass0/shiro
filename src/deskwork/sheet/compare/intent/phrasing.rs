//! Границы частей вопроса и порядок файлов. Шаблоны не подставляют
//! заголовки, не меняют отрицание и не поглощают текст после условия.

use super::*;

pub(super) const DIRECTION: &str =
    "Уточни направление. Назови сначала показатель из первого файла, затем из второго.";

fn before<'a>(body: &'a str, hints: &[&str]) -> Option<&'a str> {
    hints
        .iter()
        .find_map(|s| {
            body.strip_prefix(s)
                .filter(|r| r.starts_with([' ', ',', ':']))
        })
        .map(|r| r.trim_start_matches([' ', ',', ':']))
}
fn between<'a>(body: &'a str, hints: &[&str]) -> Option<(&'a str, &'a str)> {
    hints
        .iter()
        .find_map(|s| body.split_once(s))
        .map(|(a, b)| {
            (
                a.trim_end_matches([',', ' ']),
                b.trim_start_matches([',', ' ']),
            )
        })
        .filter(|(a, b)| !a.is_empty() && !b.is_empty())
}

// Один явный оператор в середине или в конце. Точный остаток затем
// проверяем обычным разбором, включая условие черновика или порога.
pub(super) fn rewrite(line: &str) -> Option<(String, bool)> {
    let mut body = line.trim_matches([' ', ',']);
    let mut scope = false;
    for _ in 0..4 {
        let prev = body;
        body = order_scope(body, &mut scope);
        body = before(
            body,
            &[
                "можешь",
                "пожалуйста",
                "а",
                "где",
                "давай",
                "скажи",
                "посмотри пожалуйста",
            ],
        )
        .unwrap_or(body);
        if body == prev {
            break;
        }
    }
    if let Some(rest) = before(body, &["с", "со"]) {
        let (front, tail) = between(
            rest,
            &[
                " сверь ",
                " сравни ",
                " сопоставь ",
                " сравним ",
                " проверь ",
            ],
        )?;
        return Some((format!("{front} и {tail}"), scope));
    }
    if let Some((first, last)) = between(
        body,
        &[
            " совпадает с ",
            " совпадает со ",
            " совпадают с ",
            " совпадают со ",
            " сходится с ",
            " сходится со ",
            " сходятся с ",
            " сходятся со ",
            " отличается от ",
            " отличаются от ",
            " равен ",
            " равна ",
            " равно ",
            " равны ",
        ],
    ) {
        return Some((format!("{first} и {last}"), scope));
    }
    let verbs = [
        "сравнить",
        "сопоставить",
        "сверить",
        "сравни",
        "сопоставь",
        "сверь",
        "проверить",
    ];
    for verb in verbs {
        for auxiliary in ["надо ", "нужно ", "можно ", "сможешь ", "помоги ", ""]
        {
            let op = format!(" {auxiliary}{verb}");
            if let Some(fragment) = body.strip_suffix(&op) {
                return Some((fragment.trim_end_matches([' ', ',']).to_owned(), scope));
            }
            if let Some((a, b)) = between(body, &[&format!("{op} ")]) {
                if b.starts_with("с ") || b.starts_with("со ") || b.starts_with("и ") {
                    return Some((format!("{a} {b}"), scope));
                }
                if let Some(other) = before(b, &["против", "по сравнению с"]) {
                    return Some((format!("{a} и {other}"), scope));
                }
            }
        }
    }
    None
}

pub(super) fn scoped<'a>(text: &'a str, scope: &mut bool) -> &'a str {
    let body = text;
    let hints = [
        "отдельно для каждого заказа",
        "отдельно по каждому заказу",
        "в каждом заказе",
        "в разрезе заказов",
    ];
    for hint in hints {
        if let Some(found) = before(body, &[hint]) {
            *scope = true;
            return found;
        }
        if let Some(found) = body
            .strip_suffix(hint)
            .filter(|s| s.ends_with([' ', ',', ':']))
        {
            *scope = true;
            return found.trim_end_matches([' ', ',', ':']);
        }
    }
    order_scope(body, scope)
}

pub(super) fn protected_direction(query: Option<&Query>) -> bool {
    use condition::Test::{DropGt, Left, Right, RiseGt};
    query.is_some_and(|q| matches!(q.test, Left | Right | RiseGt | DropGt))
}

pub(super) fn shared(
    sides: &[Vec<Name>; 2],
    left: &[&str],
    right: &[&str],
    mode: Mode,
    invert: bool,
) -> Result<Option<([usize; 2], bool)>, &'static str> {
    // В «расходы ткани и шнура» второй заголовок по-прежнему обязан
    // подтвердить оба слова. Не достраиваем название по одной категории.
    let ([head, first], [second]) = (left, right) else {
        return Ok(None);
    };
    if ![head, first, second]
        .iter()
        .all(|s| kind(s, declension::NOUN))
        || first == second
        || condition::unit_word(second).is_some()
    {
        return Ok(None);
    }
    let complete = [*head, *second];
    let first_side = usize::from(invert);
    let Some((j, _)) = resolve(&sides[1 - first_side], &complete, !invert, mode, false)? else {
        return Ok(None);
    };
    let Some((i, _)) = resolve(&sides[first_side], left, invert, mode, false)? else {
        return Ok(None);
    };
    let a = &sides[first_side][i];
    let b = &sides[1 - first_side][j];
    let ([a1, a2], [b1, b2]) = (a.words.as_slice(), b.words.as_slice()) else {
        return Ok(None);
    };
    if [
        (&a1[..], &b1[..]),
        (a1, head),
        (b1, head),
        (a2, first),
        (b2, second),
    ]
    .iter()
    .any(|(x, y)| declension::pair(x, y) != Some((declension::NOUN, declension::NOUN)))
    {
        return Ok(None);
    }
    if a.unit.as_ref().is_none_or(String::is_empty) || a.unit != b.unit {
        return Err(UNIT);
    }
    Ok(Some((if invert { [j, i] } else { [i, j] }, true)))
}

pub(super) fn agreement(header: &[String], asked: &[&str], mode: Mode) -> bool {
    if let ([prefix, a, b], [x, y, z]) = (header, asked) {
        if matches!(
            prefix.as_str(),
            "количество" | "число" | "сумма" | "объем" | "вес" | "масса" | "стоимость"
        ) && compatible(prefix, x, mode).is_some()
            && reversed(&header[1..], &asked[1..], mode)
        {
            return true;
        }
        // Переносим глагол целиком. Предлог и его объект остаются вместе.
        let group = |prep: &str, w: &str, item: &str| {
            matches!(
                prep,
                "на" | "в" | "за" | "из" | "до" | "после" | "от" | "без" | "для" | "по"
            ) && (item == w
                || declension::pair(item, w) == Some((declension::NOUN, declension::NOUN)))
        };
        let predicate = |u: &str, v: &str| {
            kind(u, declension::PART | declension::VERB)
                && kind(v, declension::PART | declension::VERB)
                && compatible(u, v, mode).is_some()
        };
        if a == x && group(x, y, b) && predicate(prefix, z) {
            return true;
        }
        if prefix == y && group(y, z, a) && predicate(b, x) {
            return true;
        }
    }
    false
}
