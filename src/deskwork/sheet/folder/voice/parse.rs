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
    let fields = &rest[end + 1..];
    if fields.is_empty()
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
        })
    {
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
    Ok((index, format!("Сверь {}", fields.join(" "))))
}
