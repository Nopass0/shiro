//! Второй, независимый от OCR, расчёт условий для однородной ведомости.
//! При расхождении не дополняем выбор по данным книги и не применяем часть.
use super::*;

pub(super) const SYNTAX: &str =
    "Напиши, например, «Итоги ₽ больше 1500» или «Итоги шт наименьшие 2».";
pub(super) const UNITS: &str =
    "Для сравнения укажи одну единицу во всех числовых заголовках — ₽, €, $ или шт.";
pub(super) const BAD: &str = "Сравнение остановлено. Проверь пропуски и единицы в таблице.";
pub(super) const EMPTY: &str =
    "Нет однозначного набора из 1–10 столбцов. Проверь порог и совпадения на границе.";
pub(super) const UNREADABLE: &str =
    "Не получилось проверить все итоги по окну. Проверь масштаб и заголовки или отметь вручную.";

#[derive(Clone, Copy, PartialEq, Debug)]
enum Rule {
    Above(i64),
    Below(i64),
    Min(i64),
    Max(i64),
    Equal(i64),
    First(usize),
    Last(usize),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Filter<'a> {
    unit: &'a str,
    rule: Rule,
}

fn digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

/// Значение хранится в сотых долях единицы. До 13 целых разрядов.
pub(in crate::deskwork::sheet) fn cents(input: &str) -> Option<i64> {
    let sign = if input.starts_with(['-', '−']) {
        -1
    } else {
        1
    };
    let s = input.strip_prefix(['+', '-', '−']).unwrap_or(input);
    let (whole, tail) = s.split_once([',', '.']).unwrap_or((s, "00"));
    if !digits(tail) || tail.len() > 2 {
        return None;
    }
    let mut groups = whole.split(' ');
    let first = groups.next()?;
    if !digits(first)
        || (whole.contains(' ') && first.len() > 3)
        || !groups.all(|g| g.len() == 3 && digits(g))
    {
        return None;
    }
    let compact = whole.replace(' ', "");
    if compact.len() > 13 {
        return None;
    }
    let amount = compact.parse::<i64>().ok()? * 100;
    let part = tail.parse::<i64>().ok()? * if tail.len() == 1 { 10 } else { 1 };
    Some((amount + part) * sign)
}

pub(super) fn unit(label: &str) -> Option<&str> {
    let label = label.trim_end().trim_end_matches('.');
    let signs = label
        .chars()
        .filter(|s| matches!(s, '₽' | '€' | '$' | '%' | '£' | '¥' | '₴' | '₸' | '₹'))
        .count();
    let (prefix, suffix) = label.rsplit_once([' ', ','])?;
    if prefix.trim_end_matches([',', ' ']).is_empty() {
        return None;
    }
    match suffix {
        "₽" | "€" | "$" if signs == 1 => Some(suffix),
        _ if signs == 0 && suffix.to_lowercase() == "шт" => Some("шт"),
        _ => None,
    }
}

impl<'a> Filter<'a> {
    pub(super) fn parse(command: &'a str) -> Result<Option<Self>, &'static str> {
        let Some(query) = command.strip_prefix("итоги ") else {
            return Ok(None);
        };
        let (suffix, test) = query.split_once(' ').ok_or(SYNTAX)?;
        let unit = match suffix {
            "₽" | "€" | "$" | "шт" => suffix,
            "шт." => "шт",
            _ => return Err(UNITS),
        };
        let get = |v: &str| cents(v).ok_or(SYNTAX);
        let count = |v: &str| {
            v.parse::<usize>()
                .ok()
                .filter(|n| (1..=10).contains(n) && n.to_string() == v)
                .ok_or(SYNTAX)
        };
        let rule = if let Some(rest) = test.strip_prefix("не больше ") {
            Rule::Max(get(rest)?)
        } else if let Some(rest) = test.strip_prefix("не меньше ") {
            Rule::Min(get(rest)?)
        } else {
            let (op, value) = test.split_once(' ').ok_or(SYNTAX)?;
            match op {
                "выше" | "больше" => Rule::Above(get(value)?),
                "ниже" | "меньше" => Rule::Below(get(value)?),
                "ровно" => Rule::Equal(get(value)?),
                "наименьшие" => Rule::First(count(value)?),
                "наибольшие" => Rule::Last(count(value)?),
                _ => return Err(SYNTAX),
            }
        };
        if unit == "шт" {
            match rule {
                Rule::Above(a) | Rule::Below(a) | Rule::Min(a) | Rule::Max(a) | Rule::Equal(a)
                    if a % 100 != 0 =>
                {
                    return Err(SYNTAX)
                }
                _ => {}
            }
        }
        Ok(Some(Self { unit, rule }))
    }

    fn number(&self, col: &Column) -> Result<i64, &'static str> {
        if unit(&col.name) != Some(self.unit) {
            return Err(UNITS);
        }
        let n = cents(&col.total).ok_or(BAD)?;
        if col.bad != 0
            || col.present == 0
            || col.amount_unit != self.unit
            || self.unit == "шт" && n % 100 != 0
        {
            return Err(BAD);
        }
        Ok(n)
    }

    pub(super) fn preflight(&self, columns: &[Column]) -> Result<(), &'static str> {
        if columns.is_empty() || columns.len() > 40 {
            return Err(BAD);
        }
        for col in columns {
            self.number(col)?;
        }
        Ok(())
    }

    // Если по столбцу с явной единицей нет ни одного числа, он
    // пропущен обычной сверкой и не входит в список флажков.
    pub(super) fn complete(&self, view: &Overview) -> Result<(), &'static str> {
        self.preflight(&view.columns)?;
        for (i, name) in view.headers.iter().enumerate() {
            if unit(name).is_some() && !view.columns.iter().any(|c| c.index == i) {
                return Err(BAD);
            }
        }
        Ok(())
    }

    /// Проверяется не только каждая положительная цель, но и каждое
    /// исключение. Никакой выдачи при ничьей вокруг последнего места.
    fn decide(&self, values: &[i64]) -> Result<Vec<bool>, &'static str> {
        let accepted = match self.rule {
            Rule::First(n) | Rule::Last(n) => {
                let top = matches!(self.rule, Rule::Last(_));
                let mut ordered = values.to_owned();
                ordered.sort_unstable();
                if top {
                    ordered.reverse();
                }
                let edge = ordered.get(n - 1).ok_or(EMPTY)?;
                if ordered.get(n) == Some(edge) {
                    return Err(EMPTY);
                }
                values
                    .iter()
                    .map(|v| if top { v >= edge } else { v <= edge })
                    .collect::<Vec<_>>()
            }
            op => values
                .iter()
                .map(|v| match op {
                    Rule::Above(n) => *v > n,
                    Rule::Below(n) => *v < n,
                    Rule::Min(n) => *v >= n,
                    Rule::Max(n) => *v <= n,
                    Rule::Equal(n) => *v == n,
                    _ => unreachable!(),
                })
                .collect(),
        };
        if !(1..=10).contains(&accepted.iter().filter(|v| **v).count()) {
            return Err(EMPTY);
        }
        Ok(accepted)
    }

    pub(super) fn unambiguous(&self, columns: &[Column]) -> Result<(), &'static str> {
        let values = columns
            .iter()
            .map(|c| self.number(c))
            .collect::<Result<Vec<_>, _>>()?;
        self.decide(&values).map(|_| ())
    }

    pub(super) fn validate(
        &self,
        proof: &Proof,
        rows: &Rows,
        columns: &[Column],
        hits: &[Hit],
    ) -> Result<Vec<usize>, &'static str> {
        self.preflight(columns)?;
        if hits.len() != columns.len() || rows.clipped || rows.boxes.len() != columns.len() {
            return Err(UNREADABLE);
        }
        let source = columns
            .iter()
            .map(|c| self.number(c))
            .collect::<Result<Vec<_>, _>>()?;
        let mask = self.decide(&source)?;
        let mut selection = vec![];
        let mut seen = vec![false; columns.len()];
        for hit in hits {
            let point = pos2(
                (proof.left as f32 + hit.x as f32) / proof.scale,
                (proof.top as f32 + hit.y as f32) / proof.scale,
            );
            let mut positions = rows
                .boxes
                .iter()
                .enumerate()
                .filter(|(_, (_, _, icon))| icon.contains(point));
            let Some((i, (id, _, _))) = positions.next() else {
                return Err(UNREADABLE);
            };
            let c = &columns[i];
            if positions.next().is_some()
                || seen[i]
                || *id != c.index
                || hit.x >= proof.width
                || hit.y >= proof.height
                || !(0.82..=1.).contains(&hit.score)
                || !plain(&hit.label, 100)
                || hit.unit != self.unit
                || unit(&hit.label) != Some(self.unit)
                || !agrees(&c.name, &hit.label)
                || hit.value != Some(source[i])
                || hit.selected != Some(mask[i])
                || columns
                    .iter()
                    .filter(|d| agrees(&d.name, &hit.label))
                    .count()
                    != 1
            {
                return Err(UNREADABLE);
            }
            seen[i] = true;
            if hit.selected == Some(true) {
                selection.push(*id);
            }
        }
        selection.sort_unstable();
        Ok(selection)
    }
}

#[cfg(test)]
#[path = "../../../../tests/deskwork/sheet_amount.rs"]
mod tests;
