//! Предпросмотр черновика или отчёта после отдельного подтверждения записи книги.
//! Срабатывает только с точным составом полей, подтверждённым со снимков.
use super::*;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::deskwork::sheet) enum Next {
    #[default]
    Manual,
    Unknown,
    Same,
    Show(usize),
    Word(usize),
}

#[derive(Default)]
pub(super) struct Review {
    expected: Vec<String>,
    ids: Vec<usize>,
    digest: String,
    sheet: usize,
    pub(super) request: Option<folder::Requested>,
}

fn canonical(field: &str) -> &str {
    match field {
        "выручку" => "выручка",
        "оплату" => "оплата",
        "сумму" => "сумма",
        "доставку" => "доставка",
        s => s,
    }
}

fn heading(name: &str) -> &str {
    if amount::unit(name).is_none() {
        return name.trim();
    }
    name.trim()
        .rsplit_once([' ', ','])
        .map_or(name, |(prefix, _)| prefix.trim_end_matches([',', ' ']))
}

/// Независимо сопоставляем распознанные слова с уникальными исходными
/// заголовками. Не предлагаем неполное подмножество или «похожее» поле.
pub(super) fn targets(view: &Overview, fields: &[String]) -> Option<Vec<usize>> {
    if fields.is_empty() || fields.len() > 5 {
        return None;
    }
    let mut ids = vec![];
    for field in fields {
        let mut candidates = view.headers.iter().enumerate().filter(|(_, header)| {
            heading(header).to_lowercase().replace('ё', "е") == canonical(field)
        });
        let id = candidates.next()?.0;
        if candidates.next().is_some() || ids.contains(&id) {
            return None;
        }
        ids.push(id);
    }
    ids.sort_unstable();
    Some(ids)
}

fn difference(column: &Column, rows: usize) -> Option<bool> {
    if column.bad != 0 || column.present != rows || rows == 0 {
        return None;
    }
    if let Some(unit) = amount::unit(&column.name) {
        if unit != column.amount_unit {
            return None;
        }
    }
    let total = amount::cents(&column.total)?;
    let before = amount::cents(&column.before)?;
    let delta = amount::cents(&column.delta)?;
    let different = delta != 0;
    if column.amount_unit == "шт" && (total % 100 != 0 || before % 100 != 0) {
        return None;
    }
    if total.checked_sub(before)? != delta
        || column.state
            != if different {
                "Расхождение"
            } else {
                "Совпало"
            }
    {
        return None;
    }
    Some(different)
}

fn choose(view: &Overview, requested: &[String], verified: &[usize]) -> Next {
    if targets(view, requested).as_deref() != Some(verified) || !view.has_total {
        return Next::Unknown;
    }
    let mut count = 0;
    for id in verified {
        let value = view
            .columns
            .iter()
            .find(|c| c.index == *id)
            .and_then(|c| difference(c, view.row_count));
        match value {
            Some(true) => count += 1,
            Some(false) => {}
            None => return Next::Unknown,
        }
    }
    if count > 0 {
        Next::Show(count)
    } else {
        Next::Same
    }
}

impl Review {
    pub(super) fn start(
        &mut self,
        query: &str,
        plan: &Check,
    ) -> Result<(String, bool), &'static str> {
        *self = Self::default();
        if plan.source.from_folder() {
            if let Some((fields, request)) = folder::optional_preview(query)? {
                let short = format!("сверь {}", fields.join(" и "));
                self.digest = plan.source.digest();
                self.sheet = plan.view.sheet;
                self.expected = fields;
                self.request = Some(request);
                return Ok((short, true));
            }
        }
        split_scope(query)
    }

    pub(super) fn read(&mut self, plan: &Check) {
        if !self.expected.is_empty() && self.ids.is_empty() && plan.only_differences {
            self.ids = plan.selected.clone();
        }
    }

    pub(super) fn decide(&self, plan: &Check) -> Next {
        if !plan.source.from_folder()
            || !plan.only_differences
            || self.expected.is_empty()
            || self.ids.is_empty()
            || self.ids != plan.selected
            || self.digest != plan.source.digest()
            || self.sheet != plan.view.sheet
        {
            return Next::Manual;
        }
        match (choose(&plan.view, &self.expected, &self.ids), self.request) {
            (Next::Show(n), Some(folder::Requested::Word)) => Next::Word(n),
            (_, None) => Next::Manual,
            (next, _) => next,
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/deskwork/sheet_follow.rs"]
mod tests;
