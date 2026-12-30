//! Предложение имени и полей. Не читает файл и не выполняет действий.
use super::{AGAIN, AMBIGUOUS};

fn normal(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

pub(super) fn suggestion<'a>(
    body: &str,
    names: impl Iterator<Item = &'a str>,
) -> Result<(usize, String), &'static str> {
    classify(body, names, true)
}

pub(super) fn classify<'a>(
    body: &str,
    names: impl Iterator<Item = &'a str>,
    short_form: bool,
) -> Result<(usize, String), &'static str> {
    if body.len() > 512
        || !body.chars().all(|c| {
            c == ' '
                || c.is_ascii_digit()
                || c.is_ascii_alphabetic()
                || matches!(c,'а'..='я'|'А'..='Я'|'ё'|'Ё')
        })
    {
        return Err(AGAIN);
    }
    let line = normal(body);
    let words = line.split_whitespace().collect::<Vec<_>>();
    let (kind, rest) = match words.as_slice() {
        ["выбери", kind @ ("таблицу" | "письмо"), rest @ ..] => (*kind, rest),
        ["таблица", rest @ ..] if short_form => ("таблицу", rest),
        ["письмо", rest @ ..] if short_form => ("письмо", rest),
        _ => return Err(AGAIN),
    };
    let Some(end) = rest
        .iter()
        .position(|w| matches!(*w, "сверь" | "проверь" | "пересчитай"))
    else {
        return Err(AGAIN);
    };
    let title = rest[..end]
        .strip_suffix(&["и"])
        .unwrap_or(&rest[..end])
        .join(" ");
    let full_title = rest[..end].join(" ");
    if title.is_empty() || title.chars().count() > 80 {
        return Err(AGAIN);
    }
    // Отдельные названия показателей. Остальные условия и единицы
    // можно набрать вручную. Никаких правок «похожего» слова.
    let argument = &rest[end + 1..];
    let suffix = preview_suffix(argument);
    let fields = suffix.map_or(argument, |(fields, _)| fields);
    if !valid_fields(fields) {
        return Err(AGAIN);
    }
    let mut hits = names.enumerate().filter_map(|(i, name)| {
        let (stem, ext) = name.rsplit_once('.')?;
        let extension = ext.to_ascii_lowercase();
        let allowed = match kind {
            "таблицу" => matches!(extension.as_str(), "csv" | "xlsx"),
            "письмо" => extension == "eml",
            _ => false,
        };
        let spoken = normal(stem);
        (allowed && (spoken == title || spoken == full_title)).then_some(i)
    });
    let index = hits.next().ok_or(AMBIGUOUS)?;
    if hits.next().is_some() {
        return Err(AMBIGUOUS);
    }
    let postfix = match suffix {
        Some((_, Requested::Letter)) => ". При разнице покажи черновик",
        Some((_, Requested::Word)) => ". При разнице покажи отчёт",
        None => "",
    };
    Ok((index, format!("Сверь {}{postfix}", fields.join(" "))))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Requested {
    Letter,
    Word,
}

fn preview_suffix<'a, 'b>(words: &'a [&'b str]) -> Option<(&'a [&'b str], Requested)> {
    let [body @ .., "покажи" | "подготовь", target] = words else {
        return None;
    };
    let request = match *target {
        "черновик" => Requested::Letter,
        "отчет" => Requested::Word,
        _ => return None,
    };
    let endings: &[&[&str]] = &[
        &["при", "разнице"],
        &["если", "итоги", "расходятся"],
        &["если", "есть", "расхождения"],
    ];
    endings
        .iter()
        .find_map(|ending| body.strip_suffix(*ending))
        .map(|prefix| (prefix, request))
}

fn valid_fields(fields: &[&str]) -> bool {
    !(fields.is_empty()
        || fields.len() > 9
        || fields.len() % 2 == 0
        || fields.iter().enumerate().any(|(i, w)| {
            if i % 2 == 1 {
                *w != "и"
            } else {
                !matches!(
                    *w,
                    "поставки"
                        | "заказы"
                        | "выручку"
                        | "возвраты"
                        | "расход"
                        | "расходы"
                        | "приход"
                        | "доход"
                        | "доходы"
                        | "итоги"
                        | "объем"
                        | "счета"
                        | "оплату"
                        | "сумму"
                        | "количество"
                        | "остатки"
                        | "продажи"
                        | "платежи"
                        | "скидки"
                        | "заявки"
                        | "доставку"
                ) || fields[..i].contains(w)
            }
        }))
}

/// Одинаковая строгая грамматика для клавиатуры и одноразовой диктовки.
/// В этом режиме не исполняется ни первая часть, ни условие по отдельности.
pub(crate) fn optional_preview(
    body: &str,
) -> Result<Option<(Vec<String>, Requested)>, &'static str> {
    let normalized = normal(body);
    let clean = normalized.trim().trim_end_matches(['.', '!']);
    let words = clean.split_whitespace().collect::<Vec<_>>();
    let Some((left, goal)) = preview_suffix(&words) else {
        let unknown = words.iter().any(|w| {
            let token = w.trim_matches(['.', ',']);
            matches!(
                token,
                "при"
                    | "если"
                    | "покажи"
                    | "подготовь"
                    | "черновик"
                    | "разнице"
                    | "отчет"
                    | "отправь"
                    | "сохрани"
            )
        });
        let old = clean
            .strip_prefix("покажи только расхождения по ")
            .or_else(|| clean.strip_suffix(" в черновик только расхождения"));
        if unknown
            && old.is_none_or(|rest| {
                rest.split_whitespace().any(|w| {
                    matches!(
                        w.trim_matches(['.', ',']),
                        "если"
                            | "при"
                            | "подготовь"
                            | "отправь"
                            | "покажи"
                            | "сохрани"
                            | "отчет"
                    )
                })
            })
        {
            return Err(AGAIN);
        }
        return Ok(None);
    };
    let ["сверь" | "проверь" | "пересчитай", rest @ ..] = left else {
        return Err(AGAIN);
    };
    let mut fields = rest.to_vec();
    let last = fields.last_mut().ok_or(AGAIN)?;
    *last = last.trim_end_matches(['.', ',']);
    if !valid_fields(&fields) {
        return Err(AGAIN);
    }
    Ok(Some((
        fields.into_iter().step_by(2).map(str::to_owned).collect(),
        goal,
    )))
}
