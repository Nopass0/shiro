//! Однократный перенос весов на следующий вручную выбранный файл.
//! Запись переноса не содержит текст запроса, имён файлов или значений строк.
use super::*;

const TTL: Duration = Duration::from_secs(600);

/// Сравниваем весь набор полей и размерности независимо от порядка.
/// Подпись включает имена текстовых полей и типы числовых столбцов.
/// Для EML и книг с несколькими листами перенос недоступен.
fn schema(plan: &Check) -> Option<Key> {
    let v = &plan.view;
    if !matches!(plan.source.kind(), "csv" | "xlsx")
        || v.sheets.len() != 1
        || v.sheet != 0
        || v.document.is_some()
        || v.sha256 != plan.source.digest()
        || plan.only_differences
    {
        return None;
    }
    let mut keys = vec![];
    for (i, name) in v.headers.iter().enumerate() {
        let unit = match v.columns.iter().find(|col| col.index == i) {
            Some(c) if c.bad == 0 && c.name == *name => format!("число {}", c.amount_unit),
            Some(_) => return None,
            None => "текст".to_owned(),
        };
        keys.push(digest(&format!("{unit}\0{}", name.trim().to_lowercase())));
    }
    keys.sort_unstable();
    if keys.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    let mut h = Sha256::new();
    h.update(digest(plan.source.kind()));
    h.update(digest(&v.sheets[0]));
    h.update([u8::from(v.has_total)]);
    for field in keys {
        h.update(field);
    }
    Some(h.finalize().into())
}

pub(in crate::deskwork::sheet) struct Ticket {
    schema: Key,
    request: Key,
    weights: Box<Features>,
    pub(super) agreed: Instant,
}

impl Ticket {
    pub(in crate::deskwork::sheet) fn active(&self) -> bool {
        self.agreed.elapsed() < TTL
    }
    fn fits(&self, plan: &Check) -> bool {
        self.active() && schema(plan) == Some(self.schema)
    }
    pub(super) fn accept(self, evidence: &Evidence, plan: &Check) -> Option<Model> {
        if !self.fits(plan) || evidence.request != self.request {
            return None;
        }
        let model = Model {
            scope: evidence.scope,
            request: self.request,
            weights: self.weights,
        };
        let proposed = model.recommend(evidence, &plan.view)?;
        // На следующей ведомости пропускаем только столбцы, где данные
        // полны и если была строка итогов, итог совпал.
        for col in &plan.view.columns {
            if evidence.predicted.contains(&col.index)
                && !proposed.contains(&col.index)
                && !matches!(col.state.as_str(), "Совпало" | "Посчитано")
            {
                return None;
            }
        }
        Some(model)
    }
}

#[derive(Default)]
pub(super) struct State {
    pub(super) incoming: Option<Ticket>,
    pub(super) imported: Option<Instant>,
    agreed: Option<Instant>,
    rejected: bool,
}

impl State {
    pub(super) fn outgoing_ui(&mut self, ui: &mut Ui, plan: &Check, free: bool) {
        if self.imported.is_some() || !free || schema(plan).is_none() {
            self.agreed = None;
            return;
        }
        if self.agreed.is_some_and(|t| t.elapsed() >= TTL) {
            self.agreed = None;
        }
        let mut keep = self.agreed.is_some();
        let clicked = ui.checkbox(
            &mut keep,
            text("Предложить эту правку в следующей таблице",13.,MINT)
        ).on_hover_text(
            "До 10 минут в памяти. Выбери копию того же формата и повтори запрос. Без автоматической отметки и записи."
        ).changed();
        if clicked {
            self.agreed = keep.then(Instant::now);
        }
        if keep {
            ui.label(text(
                "Для одной следующей копии. Сверю названия и единицы. Потребуется подтверждение.",
                12.,
                MUTE,
            ));
        }
    }
}

impl Adapt {
    pub(in crate::deskwork::sheet::vision) fn offer(
        &mut self,
        plan: &Check,
        ticket: Ticket,
    ) -> bool {
        if self.model.is_some() || !ticket.fits(plan) || !plan.selected.is_empty() {
            return false;
        }
        self.invalidate();
        self.transfer.incoming = Some(ticket);
        true
    }
    pub(in crate::deskwork::sheet::vision) fn take(&mut self, plan: &Check) -> Option<Ticket> {
        if self.pending.is_some() || self.transfer.imported.is_some() {
            return None;
        }
        let agreed = self.transfer.agreed.take()?;
        let schema = schema(plan)?;
        if agreed.elapsed() >= TTL {
            return None;
        }
        let model = self.model.take()?;
        Some(Ticket {
            schema,
            request: model.request,
            weights: model.weights,
            agreed,
        })
    }
    pub(super) fn expired(&self) -> bool {
        self.transfer.incoming.as_ref().is_some_and(|x| !x.active())
            || self.transfer.imported.is_some_and(|t| t.elapsed() >= TTL)
    }
    pub(in crate::deskwork::sheet::vision) fn maintain(&mut self, ctx: &Context) {
        if self.expired() {
            *self = Self::default();
            self.reject();
        } else if self.transfer.incoming.is_some()
            || self.transfer.imported.is_some()
            || self.transfer.agreed.is_some()
        {
            ctx.request_repaint_after(Duration::from_secs(1));
        }
    }
    pub(super) fn report(&mut self, ui: &mut Ui) {
        if self.transfer.rejected {
            ui.label(text(
                "Перенос отменён. Проверь отметки этой таблицы.",
                13.,
                AMBER,
            ));
        }
    }
    pub(super) fn reject(&mut self) {
        self.transfer.rejected = true;
    }
}

pub(super) fn preview(plan: &Check, retained: &[usize]) -> String {
    let mut remove = vec![];
    let mut keep = vec![];
    for c in &plan.view.columns {
        if plan.selected.contains(&c.index) {
            let part = format!("«{}» ({})", c.name, c.total);
            if retained.contains(&c.index) {
                keep.push(part);
            } else {
                remove.push(part);
            }
        }
    }
    format!(
        "Правка из предыдущей таблицы. Убрать {}. Оставить {}.",
        remove.join(", "),
        keep.join(", ")
    )
}

#[cfg(test)]
#[path = "../../../../../tests/deskwork/sheet_transfer.rs"]
mod tests;
