//! Переход к итогам ровно той копии и того листа, где обнаружена ошибка.
//! Пользователь может вернуться, не теряя сопоставление или письмо.

use super::*;
use crate::theme::*;
use egui::{Label, Ui};
use model::{money, Discrepancy};

const OPEN: [&str; 2] = [
    "Проверить итог первой выгрузки",
    "Проверить итог второй выгрузки",
];

pub(super) enum Request {
    Confirm(usize),
    Approved(usize),
}

pub(super) fn offer(ui: &mut Ui, cases: [Option<Discrepancy>; 2]) -> Option<Request> {
    let mut request = None;
    for (index, gap) in cases.into_iter().enumerate() {
        let Some(gap) = gap else { continue };
        ui.horizontal_wrapped(|ui| {
            if key(ui, OPEN[index], false) {
                request = Some(Request::Confirm(index));
            }
            ui.label(text(
                format!(
                    "В файле {}   ·   По строкам {}",
                    money(gap.prior),
                    money(gap.total)
                ),
                14.,
                AMBER,
            ));
        });
    }
    request
}

impl Panel {
    fn target(&self, index: usize) -> Option<(&Pick, Discrepancy)> {
        if self.active() || self.awaiting() || !self.expanded || self.global.stopped() {
            return None;
        }
        let gap = match (&self.preview, &self.saved) {
            (Some(preview), None) => preview.discrepancies(),
            (None, Some(saved)) => saved.discrepancies,
            _ => return None,
        };
        let value = (*gap.get(index)?)?;
        let slot = self.slots.get(index)?.as_ref()?;
        let pick = slot.loaded.as_ref().ok()?;
        if !pick.view.footer || pick.source.direct_mode() != Some(false) {
            return None;
        }
        Some((pick, value))
    }

    pub(super) fn confirmation(&mut self, ui: &mut Ui) {
        let Some(Request::Confirm(index)) = self.review else {
            return;
        };
        let Some((pick, gap)) = self.target(index) else {
            self.review = None;
            return;
        };
        let Some([_, col]) = pick.fields() else {
            self.review = None;
            return;
        };
        let path = pick.source.path();
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        let sheet = pick
            .view
            .tabs
            .get(pick.layout.tab)
            .map_or("", String::as_str);
        let header = &pick.view.headers[col];
        let mut approve = false;
        let mut cancel = false;
        card(PANEL, 14).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(title(OPEN[index], 17., INK));
            ui.add(Label::new(text(format!("{file}   ·   {sheet}"), 14., LILAC))
                .truncate()).on_hover_text(path.to_string_lossy());
            ui.horizontal_wrapped(|ui| {
                ui.label(title(header, 15., INK));
                ui.label(text(
                    format!("Указано {}   ·   Получилось {}", money(gap.prior), money(gap.total)),
                    14., AMBER));
                match gap.prior.zip(gap.total) {
                    Some((old, new)) => { ui.label(text(format!("Разница {}", money(Some(new - old))), 14., MINT)); }
                    None => { ui.label(text("Есть пропуск или нечитаемое число.", 14., AMBER)); }
                }
            });
            let status = if self.saved.is_none() {
                "Несохранённое сопоставление закроется."
            } else {
                "Сохранённые файлы останутся на месте. Просмотр сопоставления закроется."
            };
            ui.label(text(status, 14., INK));
            ui.label(text("Открою эту же копию повторно. Выбери столбцы заново. Новая папка с отменой появится только после сохранения.", 14., MUTE));
            ui.horizontal_wrapped(|ui| {
                approve = primary(ui, "Открыть копию для проверки");
                cancel = key(ui, "Оставить сравнение", false);
            });
        });
        if cancel {
            self.review = None;
        } else if approve {
            self.review = Some(Request::Approved(index));
        }
    }

    pub(in crate::deskwork::sheet) fn take_confirmed(&mut self) -> Option<(Snapshot, usize, Csv)> {
        let Some(Request::Approved(i)) = self.review else {
            return None;
        };
        self.review = None;
        let (pick, _) = self.target(i)?;
        pick.fields()?;
        Some((pick.source.clone(), pick.layout.tab, pick.layout.csv))
    }
}
