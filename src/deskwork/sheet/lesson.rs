//! Только для письма с подтверждённым хешем из учебной смены.
//! Окно выводит проверенные значения книги, без браузерного движка.
use super::*;
use crate::theme::*;
use egui::{Context, Grid, Id, Modal, Ui};

#[derive(Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub(super) struct Document {
    pub(super) title: String,
    leader: String,
    total: u64,
    pub(super) rows: Vec<[String; 4]>,
    sha256: String,
}

impl Document {
    pub(super) fn matches(&self, view: &Overview) -> bool {
        if !view.has_total
            || view.sheets != ["Сводка"]
            || view.codec != "EML · XLSX · значения ячеек"
            || view.headers.len() != 4
            || !matches!(&*view.headers[0], "Бригада" | "Район")
            || view.headers[1..] != ["Заказов", "Объём", "Сумма, ₽"]
            || !self.title.starts_with("Сводка по проекту «")
            || !self.title.ends_with('»')
            || !self
                .title
                .chars()
                .all(|c| c.is_alphabetic() || matches!(c, ' ' | '«' | '»'))
            || self.title.len() > 128
            || !(1..=6).contains(&self.rows.len())
            || self.rows.len() != view.row_count
            || self.rows[0][0] != self.leader
            || self.sha256.len() != 64
            || !self.sha256.bytes().all(|n| n.is_ascii_hexdigit())
            || view.columns.len() != 3
            || !self
                .rows
                .iter()
                .zip(&view.sample)
                .all(|(r, s)| r.as_slice() == s)
        {
            return false;
        }
        let mut previous = u64::MAX;
        let mut totals = [0_u64; 3];
        for (n, row) in self.rows.iter().enumerate() {
            if row[0].is_empty()
                || row[0].len() > 40
                || !row[0].chars().all(char::is_alphabetic)
                || self.rows[..n].iter().any(|r| r[0] == row[0])
            {
                return false;
            }
            for (j, raw) in row[1..].iter().enumerate() {
                let Ok(v @ 1..=100_000_000) = raw.parse::<u64>() else {
                    return false;
                };
                if raw != &v.to_string() || j == 2 && v > previous {
                    return false;
                }
                totals[j] += v;
                if j == 2 {
                    previous = v;
                }
            }
        }
        self.total == totals[2]
            && view.columns.iter().enumerate().all(|(i, c)| {
                c.index == i + 1
                    && c.bad == 0
                    && c.state == "Совпало"
                    && c.before == c.total
                    && c.total.replace(' ', "") == format!("{},00", totals[i])
            })
    }
}

#[derive(Default)]
pub(super) struct Panel {
    opened: bool,
}

impl Panel {
    pub(super) fn visible(&self) -> bool {
        self.opened
    }
    pub(super) fn close(&mut self) {
        self.opened = false
    }
    pub(super) fn link(&mut self, ui: &mut Ui, view: &Overview, busy: bool) {
        let Some(doc) = view.document.as_ref() else {
            return;
        };
        ui.horizontal_wrapped(|ui| {
            badge(ui, "Учебный EML", MINT, TURQ);
            ui.label(title(&doc.title, 15., INK));
            ui.label(text("Документ и таблица совпали", 13., MINT));
            if ui
                .add_enabled_ui(!busy, |ui| key(ui, "Открыть сводку", false))
                .inner
            {
                self.opened = true;
            }
        });
    }
    pub(super) fn show(&mut self, ctx: &Context, view: &Overview) {
        let Some(doc) = view.document.as_ref() else {
            return;
        };
        if !self.opened {
            return;
        }
        let id = Id::new("shiro-training-attachment");
        let modal=Modal::new(id).area(Modal::default_area(id).fade_in(false)).frame(card(PANEL,20)).show(ctx,|ui|{
            ui.set_width((ctx.screen_rect().width()-92.).clamp(380.,610.));
            ui.label(text("Загруженный черновик.eml   /   Сводка.html",13.,LILAC));
            ui.add_space(5.);
            ui.label(title(&doc.title,22.,INK));
            ui.horizontal_wrapped(|ui|{
                ui.label(title(format!("Лидер по сумме — {}",doc.leader),15.,MINT));
                ui.separator();
                ui.label(title(format!("Всего {} ₽",view.columns[2].total),15.,MINT));
            });
            ui.add_space(8.);
            Grid::new("shiro-training-document").striped(true).min_col_width(118.).spacing([20.,8.]).show(ui,|ui|{
                for caption in &view.headers{ui.label(title(caption,14.,LILAC));}
                ui.end_row();
                for row in &doc.rows{
                    for value in row {ui.label(text(value,15.,INK));}
                    ui.end_row();
                }
                ui.label(title("Итого",14.,MINT));
                for c in &view.columns{ui.label(title(&c.total,14.,MINT));}
                ui.end_row();
            });
            ui.add_space(10.);
            ui.label(text("Все строки и итог совпадают с вложением «Таблица.xlsx». В окне показан проверенный текст документа. Внешние ссылки не открываются.",13.,MUTE));
            ui.add_space(8.);
            primary(ui,"Вернуться к выбору")
        });
        if modal.inner || modal.should_close() {
            self.close();
        }
    }
}
