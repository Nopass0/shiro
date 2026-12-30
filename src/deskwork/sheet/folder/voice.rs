//! Одноразовая диктовка заголовка. Знает только имена уже перечисленных
//! файлов. Здесь нельзя читать содержимое, запускать задачу или записывать.
use super::*;

const LIFETIME: Duration = Duration::from_secs(25);
const AGAIN: &str = "Название или поля не разобраны. Назови их снова или выбери в списке.";
const AMBIGUOUS: &str = "Такого файла нет или названия совпадают. Выбери в списке.";
const CLEARED: &str = "Диктовка отменена. Файл не открывался.";
const REVIEW: &str = "Сверь имя и поля. Открытие только по кнопке ниже.";
const CHECK_WORD: &str = "Проверь одно слово";

struct Offer {
    created: Instant,
    name: String,
    fix: repair::Candidate,
}

#[derive(Default)]
pub(super) struct Dictation {
    generation: Option<u64>,
    idle: bool,
    armed: Option<Instant>,
    turn: Option<u64>,
    notice: &'static str,
    offer: Option<Offer>,
}

impl Sheet {
    #[cfg(test)]
    pub(in crate::deskwork) fn title_review(&self) -> Option<serde_json::Value> {
        let panel = &self.folder;
        if let Some(offer) = &panel.dictation.offer {
            if panel.selected.is_none() && panel.query.is_empty() && panel.filter.is_empty() {
                return Some(json!({"name":offer.name,"query":offer.fix.query,
                    "heard":offer.fix.heard,"proposed":offer.fix.suggested,"confirmed":false}));
            }
            return None;
        }
        match panel.dictation.notice {
            AGAIN | AMBIGUOUS if panel.selected.is_none() && panel.query.is_empty() => {
                Some(serde_json::Value::Null)
            }
            REVIEW => {
                let i = panel.selected?;
                let item = panel.catalog.as_ref()?.items.get(i)?;
                Some(json!([item.name(), panel.query]))
            }
            _ => None,
        }
    }

    pub(in crate::deskwork) fn awaiting_title(&self) -> bool {
        self.folder.dictation.busy()
            || self.awaiting_row()
            || self.vision.awaiting_columns()
            || self.pair.awaiting()
    }

    pub(in crate::deskwork) fn folder_audio(&mut self, generation: Option<u64>, idle: bool) {
        self.pair.audio(generation, idle);
        self.row_audio(generation, idle);
        self.vision.columns_audio(generation, idle);
        let voice = &mut self.folder.dictation;
        if voice.generation != generation || voice.expired() {
            voice.cancel();
        }
        voice.generation = generation;
        voice.idle = idle;
    }

    pub(in crate::deskwork) fn disarm_title(&mut self) {
        self.pair.cancel_voice();
        self.cancel_row();
        self.vision.cancel_columns();
        self.folder.dictation.cancel();
    }

    pub(in crate::deskwork) fn start_title(&mut self, turn: u64, generation: u64) -> bool {
        if self.pair.start_voice(turn, generation) {
            self.folder.dictation.cancel();
            self.vision.cancel_columns();
            self.cancel_row();
            return true;
        }
        if self.start_row(turn, generation) || self.vision.start_columns(turn, generation) {
            self.folder.dictation.cancel();
            return true;
        }
        let voice = &mut self.folder.dictation;
        if !voice.busy() {
            if voice.offer.is_some() {
                voice.cancel();
            }
            return false;
        }
        if voice.expired() || voice.generation != Some(generation) || voice.turn.is_some() {
            // Два перекрывающихся фрагмента не дают права принять последний
            // за отдельную команду. Оба поглощаются, даже если окно закрыто.
            voice.cancel();
        } else {
            voice.turn = Some(turn);
        }
        true
    }

    pub(in crate::deskwork) fn finish_title(
        &mut self,
        turn: u64,
        generation: u64,
        body: &str,
        row_vote: &serde_json::Value,
    ) {
        if self.pair.awaiting() {
            if !self.training_only && self.job.is_none() && !self.global.stopped() {
                self.pair.finish_voice(turn, generation, body);
            } else {
                self.pair.cancel_voice();
            }
            return;
        }
        if self.finish_row(turn, generation, body, row_vote) {
            self.folder.dictation.cancel();
            return;
        }
        if self.vision.awaiting_columns() {
            let allowed = self.expanded
                && !self.training_only
                && self.job.is_none()
                && !self.global.stopped();
            self.vision.finish_columns(
                turn,
                generation,
                body,
                self.preview.as_ref().filter(|_| allowed),
            );
            self.folder.dictation.cancel();
            return;
        }
        let panel = &mut self.folder;
        if !self.expanded
            || self.training_only
            || self.job.is_some()
            || self.global.stopped()
            || panel.dictation.expired()
            || panel.dictation.turn != Some(turn)
            || panel.dictation.generation != Some(generation)
            || !panel.dictation.busy()
            || panel.selected.is_some()
            || !panel.query.is_empty()
            || !panel.filter.is_empty()
        {
            panel.dictation.cancel();
            return;
        }
        panel.dictation.reset();
        let Some(listing) = &panel.catalog else {
            return;
        };
        match suggestion(body, listing.items.iter().map(Item::name)) {
            Ok((index, query)) => {
                panel.selected = Some(index);
                panel.filter = listing.items[index].name().to_owned();
                panel.query = query;
                panel.dictation.notice = REVIEW;
            }
            Err(AGAIN) => {
                let names = listing.items.iter().map(Item::name).collect::<Vec<_>>();
                if let Some(fix) = rank::propose(body, &names) {
                    panel.dictation.offer = Some(Offer {
                        created: Instant::now(),
                        name: names[fix.index].to_owned(),
                        fix,
                    });
                    panel.dictation.notice = CHECK_WORD;
                } else {
                    panel.dictation.notice = AGAIN;
                }
            }
            Err(reason) => panel.dictation.notice = reason,
        }
    }
}

impl Dictation {
    pub(super) fn busy(&self) -> bool {
        self.armed.is_some()
    }

    pub(super) fn awaiting_correction(&self) -> bool {
        self.offer.is_some()
    }

    fn expired(&self) -> bool {
        self.armed.is_some_and(|t| t.elapsed() >= LIFETIME)
            || self
                .offer
                .as_ref()
                .is_some_and(|v| v.created.elapsed() >= LIFETIME)
    }

    pub(super) fn reset(&mut self) {
        self.turn = None;
        self.armed = None;
        self.notice = "";
        self.offer = None;
    }

    pub(super) fn changed_source(&mut self, query: &mut String) {
        if self.notice == REVIEW {
            query.clear();
        }
        self.reset();
    }

    fn cancel(&mut self) {
        if self.busy() || self.offer.is_some() {
            self.reset();
            self.notice = CLEARED;
        }
    }

    fn accept(
        &mut self,
        catalog: &Catalog,
        filter: &mut String,
        query: &mut String,
        selected: &mut Option<usize>,
    ) {
        if self.expired()
            || self.busy()
            || self.notice != CHECK_WORD
            || self.generation.is_none()
            || selected.is_some()
            || !filter.is_empty()
            || !query.is_empty()
        {
            self.cancel();
            return;
        }
        let Some(proposal) = self.offer.take() else {
            return;
        };
        self.reset();
        if catalog
            .items
            .get(proposal.fix.index)
            .is_none_or(|entry| entry.name() != proposal.name)
        {
            self.notice = CLEARED;
            return;
        }
        *selected = Some(proposal.fix.index);
        *filter = proposal.name;
        *query = proposal.fix.query;
        self.notice = REVIEW;
    }

    pub(super) fn controls(
        &mut self,
        ui: &mut Ui,
        catalog: &Catalog,
        filter: &mut String,
        query: &mut String,
        selected: &mut Option<usize>,
    ) {
        if let Some(hint) = &self.offer {
            ui.label(text(
                format!(
                    "Возможно, «{}» вместо «{}»?",
                    hint.fix.suggested, hint.fix.heard
                ),
                15.,
                AMBER,
            ));
            ui.label(text(
                format!("{}    ·    {}", hint.name, hint.fix.query),
                14.,
                INK,
            ));
            ui.horizontal_wrapped(|ui| {
                if key(ui, "Отклонить", false) {
                    self.cancel();
                }
                if key(ui, "Принять поправку", false) {
                    self.accept(catalog, filter, query, selected);
                }
                ui.label(text("Затем отдельно подтверди открытие.", 13., MUTE));
            });
            ui.ctx().request_repaint_after(Duration::from_millis(450));
            return;
        }
        ui.horizontal_wrapped(|ui| {
            if self.busy() {
                if key(ui, "Отменить диктовку", false) {
                    self.cancel();
                }
                ui.label(text("Скажи «Таблица Смена, проверь выручку»", 13., MINT));
                ui.ctx().request_repaint_after(Duration::from_millis(400));
            } else if selected.is_some() || !filter.is_empty() || !query.is_empty() {
                if key(ui, "Очистить выбор", false) {
                    self.reset();
                    *selected = None;
                    query.clear();
                    filter.clear();
                    for tag in ["filter", "command"] {
                        ui.ctx().memory_mut(|m| m.surrender_focus(id(tag)));
                        ui.ctx()
                            .data_mut(|d| d.remove::<egui::text_edit::TextEditState>(id(tag)));
                    }
                }
                if self.notice == REVIEW {
                    ui.label(text(REVIEW, 13., MINT));
                }
            } else {
                if ui
                    .add_enabled_ui(self.generation.is_some() && self.idle, |ui| {
                        key(ui, "Продиктовать", false)
                    })
                    .inner
                {
                    self.notice = "";
                    self.armed = Some(Instant::now());
                    ui.ctx().request_repaint();
                }
                let description = if !self.notice.is_empty() {
                    self.notice
                } else if self.generation.is_none() {
                    "Для диктовки включи микрофон. Можно выбрать вручную."
                } else {
                    "Скажи «Письмо Отчёт, проверь возвраты»."
                };
                ui.label(text(
                    description,
                    13.,
                    if self.notice.is_empty() { MUTE } else { AMBER },
                ));
            }
        });
    }
}

mod parse;
mod rank;
mod repair;
use parse::suggestion;
pub(in crate::deskwork::sheet) use parse::{optional_preview, Requested};

#[cfg(test)]
#[path = "../../../../tests/deskwork/folder_voice.rs"]
mod tests;
