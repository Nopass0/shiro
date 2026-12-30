//! Inspect or opt in to long-term conversational memory separately from notes.
use super::*;

impl App {
    pub fn archive_panel(&mut self, ui: &mut Ui, v: &Value) {
        let archive = &v["archive"];
        let enabled = archive["enabled"] == true;
        let available = archive["available"] == true;
        let count = archive["total"].as_u64().unwrap_or(0);
        let expanded = self.state.show_archive;
        card(PANEL, 14).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(title("Память разговоров", 16., INK));
                if enabled {
                    badge(ui, "Включена", MINT, TURQ);
                } else {
                    badge(ui, "Выключена", MUTE, EDGE);
                }
                ui.label(text(format!("Эпизодов   {count}"),13.,MUTE));
            });
            ui.add_space(3.);
            ui.label(text("С разрешения Широ запоминает твои реплики и типы успешных действий. Записи хранятся на этом компьютере без шифрования. Голос и снимки экрана в них не попадают.", 13., MUTE));
            if enabled {
                ui.label(text("В разговоре можно уточнять факты. Например, «Встреча с Анной в пять», затем «Встречу с Анной перенесли на шесть». Последний ответ можно раскрыть и сверить с исходной фразой.", 13., MUTE));
                ui.checkbox(&mut self.state.episode_mic, "Разрешить поправки и ответы из памяти по микрофону до выхода");
            }
            if !available && !archive.is_null() {
                ui.label(text("Хранилище недоступно. Закрой другие экземпляры приложения и обнови список.",13.,CORAL));
            }
            if archive["full"] == true {
                ui.label(text("Место для эпизодов закончилось. Удали ненужные записи, чтобы сохранять новые.",13.,CORAL));
            }
            if v["persistent"] == false {
                ui.label(text("Временный сеанс. После выхода записи исчезнут.", 13., CORAL));
            }
            ui.horizontal_wrapped(|ui| {
                if available {
                    let label = if enabled {"Выключить"} else {"Включить память"};
                    if key(ui, label, false) {
                        self.state.erase_archive = false;
                        self.state.episode_mic = false;
                        self.command(json!({"cmd":"archive","enabled":!enabled}));
                    }
                    if key(ui, if expanded {"Скрыть записи"} else {"Посмотреть записи"}, expanded) {
                        self.state.show_archive = !expanded;
                        self.state.erase_archive = false;
                        self.state.erase_episode = None;
                        self.notes();
                    }
                }
                if key(ui,"Обновить",false) { self.notes(); }
            });
            if v["archive"].is_object() && self.state.result["route"] == "memory" && self.state.result["saved"].is_boolean() {
                let color = if self.state.result["saved"] == true { MINT } else { CORAL };
                ui.label(text(string(&self.state.result["text"]),13.,color));
            }
            if !expanded { return; }
            ui.separator();
            let size = archive["bytes"].as_u64().unwrap_or(0) as f32 / 1048576.;
            let pins = archive["pinned"].as_u64().unwrap_or(0);
            ui.label(text(format!("Закреплено   {pins}     •     На диске   {size:.2} МиБ     •     До 40 результатов"),12.,MUTE));
            ui.horizontal_wrapped(|ui| {
                let w = (ui.available_width() - 228.).max(155.);
                if ui.add_sized([w,30.],TextEdit::singleline(&mut self.state.query).hint_text("Поиск по записям").char_limit(120)).changed() {
                    self.notes();
                }
                if key(ui, "Закреплённые", self.state.pins) {
                    self.state.pins = !self.state.pins;
                    self.notes();
                }
                if count > 0 && key(ui,"Удалить все",false) {
                    self.state.erase_episode = None;
                    self.state.erase_archive = true;
                }
            });
            if self.state.erase_archive {
                ui.label(text(format!("Очистить все эпизоды ({count}), включая закреплённые? Заметки и навыки останутся."),14.,CORAL));
                ui.horizontal_wrapped(|ui| {
                    if key(ui,"Подтверждаю удаление", false) {
                        self.command(json!({"cmd":"archive_clear","confirmed":true}));
                        self.state.erase_archive = false;
                    }
                    if key(ui,"Отмена",false) {self.state.erase_archive=false;}
                });
            }
            if let Some(rows) = v["episodes"].as_array().filter(|a|!a.is_empty()) {
                for row in rows {
                    let id = row["id"].as_i64().unwrap_or(0);
                    let pinned = row["pinned"] == true;
                    let kind = if row["kind"]=="success" {"Действие"} else {"Ты"};
                    ui.push_id(("episode", id), |ui| {
                        ui.separator();
                        ui.horizontal_wrapped(|ui| {
                            ui.label(text(format!("{kind}    №{id}"),12.,if pinned{ MINT }else{ MUTE }));
                            if ui.small_button(if pinned {"Открепить"} else {"Закрепить"}).clicked() {
                                self.command(json!({"cmd":"archive_pin","key":id,"pinned":!pinned}));
                            }
                            if self.state.erase_episode == Some(id) {
                                if ui.small_button(text("Удалить навсегда",12.,CORAL)).clicked() {
                                    self.command(json!({"cmd":"archive_forget","key":id,"confirmed":true}));
                                    self.state.erase_episode = None;
                                }
                                if ui.small_button("Отмена").clicked() {self.state.erase_episode = None;}
                            } else if ui.small_button("Удалить").clicked() {
                                self.state.erase_episode = Some(id);
                                self.state.erase_archive = false;
                            }
                        });
                        ui.label(text(string(&row["body"]),14.,INK));
                    });
                }
            } else {
                ui.label(text(if count == 0 {"Здесь пока нет записей."}else{"Записи не найдены."},13.,FAINT));
            }
        });
    }
}

/// Only the latest completed personal reply can reveal its supporting line.
/// The quote isn't copied into history or joined to the speech queue.
pub(crate) fn show_evidence(ui: &mut Ui, result: &Value) {
    if result["source"] != "episode" || result["route"] != "chat" {
        return;
    }
    let Some(id) = result["episode_id"].as_i64().filter(|i| *i > 0) else {
        return;
    };
    let detail = &result["episode_detail"];
    let Some(body) = detail["body"].as_str().filter(|s| !s.is_empty() && s.chars().count() <= 200) else {
        return;
    };
    let day = detail["date"].as_str().unwrap_or("");
    egui::CollapsingHeader::new(text(format!("Из разговора    №{id}  ·  {day}"), 12., MINT))
        .id_salt(("episode_detail", id, result["id"].as_u64()))
        .show(ui, |ui| {
            let previous = &detail["original"];
            if let (Some(from), Some(line)) = (
                previous["id"].as_i64().filter(|n| *n > 0 && *n < id),
                previous["body"].as_str().filter(|s| !s.is_empty() && s.chars().count() <= 200),
            ) {
                ui.label(text(format!("До поправки   №{from}"), 12., MUTE));
                ui.add(Label::new(text(line, 14., MUTE)).wrap().selectable(true));
                ui.label(text("Поправка", 12., MINT));
            }
            ui.add(Label::new(text(body, 14., MUTE)).wrap().selectable(true));
        });
}
