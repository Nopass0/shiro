//! Одноразовая диктовка заголовка. Знает только имена уже перечисленных
//! файлов. Здесь нельзя читать содержимое, запускать задачу или записывать.
use super::*;

const LIFETIME: Duration = Duration::from_secs(25);
const AGAIN: &str = "Название или поля не разобраны. Назови их снова или выбери в списке.";
const AMBIGUOUS: &str = "Такого файла нет или названия совпадают. Выбери в списке.";
const CLEARED: &str = "Диктовка отменена. Файл не открывался.";
const REVIEW: &str = "Сверь имя и поля. Открытие только по кнопке ниже.";

#[derive(Default)]
pub(super) struct Dictation {
    generation: Option<u64>,
    idle: bool,
    armed: Option<Instant>,
    turn: Option<u64>,
    notice: &'static str,
}

impl Sheet {
    #[cfg(test)]
    pub(in crate::deskwork) fn title_review(&self) -> Option<serde_json::Value> {
        let panel = &self.folder;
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
    }

    pub(in crate::deskwork) fn folder_audio(&mut self, generation: Option<u64>, idle: bool) {
        let voice = &mut self.folder.dictation;
        if voice.generation != generation || voice.expired() {
            voice.cancel();
        }
        voice.generation = generation;
        voice.idle = idle;
    }

    pub(in crate::deskwork) fn disarm_title(&mut self) {
        self.folder.dictation.cancel();
    }

    pub(in crate::deskwork) fn start_title(&mut self, turn: u64, generation: u64) -> bool {
        let voice = &mut self.folder.dictation;
        if !voice.busy() {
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

    pub(in crate::deskwork) fn finish_title(&mut self, turn: u64, generation: u64, body: &str) {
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
            Err(reason) => panel.dictation.notice = reason,
        }
    }
}

impl Dictation {
    pub(super) fn busy(&self) -> bool {
        self.armed.is_some()
    }

    fn expired(&self) -> bool {
        self.armed.is_some_and(|t| t.elapsed() >= LIFETIME)
    }

    pub(super) fn reset(&mut self) {
        self.turn = None;
        self.armed = None;
        self.notice = "";
    }

    pub(super) fn changed_source(&mut self, query: &mut String) {
        if self.notice == REVIEW {
            query.clear();
        }
        self.reset();
    }

    fn cancel(&mut self) {
        if self.busy() {
            self.reset();
            self.notice = CLEARED;
        }
    }

    pub(super) fn controls(
        &mut self,
        ui: &mut Ui,
        filter: &mut String,
        query: &mut String,
        selected: &mut Option<usize>,
    ) {
        ui.horizontal_wrapped(|ui| {
            if self.busy() {
                if key(ui, "Отменить диктовку", false) {
                    self.cancel();
                }
                ui.label(text(
                    "Скажи «Выбери таблицу Смена и сверь выручку»",
                    13.,
                    MINT,
                ));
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
                    "Одна команда. Скажи «Выбери письмо Отчёт и сверь возвраты»."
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

fn normal(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

fn suggestion<'a>(
    body: &str,
    names: impl Iterator<Item = &'a str>,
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
    let ["выбери", kind @ ("таблицу" | "письмо"), rest @ ..] = words.as_slice()
    else {
        return Err(AGAIN);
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
        let allowed = match *kind {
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

#[cfg(test)]
#[path = "../../../../tests/deskwork/folder_voice.rs"]
mod tests;
