//! Explicit, file-based local comparisons. Results stay on this page.
use crate::{
    contact_files::{self, Mode},
    theme::{
        badge, card, key, primary, text, title, AMBER, BAR, CORAL, FAINT, INK, LILAC, MINT, MUTE,
        PANEL, PLUM, ROW, TURQ,
    },
};
use egui::{self, vec2, Align, Button, Color32, Layout, Stroke, Ui};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver, TryRecvError},
    time::{Duration, Instant},
};

const MAX: usize = 16;
const FAILED: &str =
    "Не удалось получить ответ от движка. Обнови список и проверь состояние профилей.";
const GONE: &str = "Профиль уже изменился. Обнови список.";
type Prepared = Result<Value, &'static str>;

struct Profile {
    id: String,
    name: String,
    face: bool,
    voice: bool,
}
impl Profile {
    fn parse(p: &Value) -> Option<Self> {
        let id = p.get("id")?.as_str()?;
        let name = p.get("name")?.as_str()?;
        let modes = p.get("modes")?.as_array()?;
        if id.len() != 32
            || !id.bytes().all(|b| b.is_ascii_hexdigit())
            || name.is_empty()
            || name.chars().count() > 48
            || name.chars().any(char::is_control)
            || modes.is_empty()
            || modes.len() > 2
            || modes.iter().any(|m| m != "face" && m != "voice")
        {
            return None;
        }
        Some(Self {
            id: id.to_owned(),
            name: name.to_owned(),
            face: modes.iter().any(|m| m == "face"),
            voice: modes.iter().any(|m| m == "voice"),
        })
    }
    fn has(&self, mode: Mode) -> bool {
        match mode {
            Mode::Face => self.face,
            Mode::Voice => self.voice,
        }
    }
    fn missing(&self) -> Option<Mode> {
        match (self.face, self.voice) {
            (true, false) => Some(Mode::Voice),
            (false, true) => Some(Mode::Face),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Task {
    #[default]
    Check,
    Add,
    Attach(usize),
    Delete(usize),
    Clear,
}

#[derive(Default)]
pub struct Contacts {
    visible: bool,
    synced: bool,
    enabled: bool,
    unreadable: bool,
    profiles: Vec<Profile>,
    task: Task,
    mode: Mode,
    name: String,
    consent: bool,
    files: Vec<PathBuf>,
    notice: Option<(String, Color32)>,
    refresh: bool,
    wait: Option<(String, Instant)>,
    reading: Option<Receiver<Prepared>>,
    send: Option<Value>,
    to_top: bool,
    reset_editor: bool,
}

impl Contacts {
    pub fn leave(&mut self) {
        // A background reader loses its receiver. No request can follow a page exit.
        *self = Self::default();
    }

    pub fn failed(&mut self) {
        if self.visible {
            *self = Self {
                visible: true,
                notice: Some((FAILED.to_owned(), CORAL)),
                ..Self::default()
            };
        }
    }

    fn select(&mut self, task: Task, mode: Mode) {
        self.files.clear();
        self.name.clear();
        self.consent = false;
        self.notice = None;
        self.task = task;
        self.mode = mode;
        self.reset_editor = true;
        self.to_top = true;
    }

    fn default_task(&self) -> Task {
        if self.profiles.is_empty() && self.enabled {
            Task::Add
        } else {
            Task::Check
        }
    }
    fn available(&self, mode: Mode) -> bool {
        self.profiles.iter().any(|p| p.has(mode))
    }
    fn list(&mut self, res: &Value) -> bool {
        let Some(entries) = res.get("profiles").and_then(Value::as_array) else {
            return false;
        };
        if entries.len() > MAX
            || res.get("count").and_then(Value::as_u64) != Some(entries.len() as u64)
        {
            return false;
        }
        let Some(profiles) = entries
            .iter()
            .map(Profile::parse)
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        if profiles
            .iter()
            .enumerate()
            .any(|(i, p)| profiles[..i].iter().any(|q| q.id == p.id))
        {
            return false;
        }
        self.profiles = profiles;
        self.synced = true;
        self.unreadable = false;
        let task = self.default_task();
        let mode =
            if task == Task::Check && !self.available(self.mode) && self.available(Mode::Voice) {
                Mode::Voice
            } else if task == Task::Check && !self.available(self.mode) {
                Mode::Face
            } else {
                self.mode
            };
        let notice = self.notice.take();
        self.select(task, mode);
        self.notice = notice;
        true
    }

    pub fn receive(&mut self, res: &Value) {
        if !self.visible {
            return;
        }
        let Some((op, since)) = self.wait.take() else {
            return;
        };
        let status = res.get("status").and_then(Value::as_str).unwrap_or("");
        if res.get("ok").and_then(Value::as_bool) != Some(true) {
            let code = res.get("error").and_then(Value::as_str).unwrap_or("");
            let msg = res
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or(FAILED)
                .chars()
                .take(240)
                .collect();
            if matches!(code, "storage" | "protection") || op == "list" || code == "disabled" {
                self.failed();
                self.unreadable = matches!(code, "storage" | "protection");
            }
            if matches!(code, "missing" | "existing") {
                self.refresh = true
            }
            self.consent = false;
            self.notice = Some((msg, CORAL));
            return;
        }
        if op == "list" && res.get("profiles").is_none() {
            // A mutation sent before navigation may still be in the worker queue.
            self.wait = Some((op, since));
            return;
        }
        let Some(enabled) = res.get("enabled").and_then(Value::as_bool) else {
            self.failed();
            return;
        };
        self.enabled = enabled;
        let (msg, color) = match (op.as_str(), status) {
            ("list", "disabled" | "ready") => {
                if !self.list(res) {
                    self.failed();
                }
                return;
            }
            ("recognize", "unknown") => {
                let hint = res.get("message").and_then(Value::as_str).unwrap_or("");
                self.notice = Some((
                    format!("Нет уверенного совпадения. {hint}")
                        .trim()
                        .to_owned(),
                    AMBER,
                ));
                return;
            }
            ("recognize", "match") => {
                let Some(person) = Profile::parse(res) else {
                    self.failed();
                    return;
                };
                if !enabled
                    || !self
                        .profiles
                        .iter()
                        .any(|p| p.id == person.id && p.name == person.name && p.has(self.mode))
                {
                    self.notice = Some((GONE.to_owned(), AMBER));
                    self.refresh = true;
                } else {
                    self.notice = Some((format!("Возможно, это {}.", person.name), MINT));
                }
                return;
            }
            ("enroll", "enrolled") => ("Образцы приняты. Эталон сохранён в профиле.", MINT),
            ("delete", "deleted") => ("Профиль и его эталоны удалены.", MINT),
            ("clear", "cleared") => ("Все профили удалены. Распознавание выключено.", MINT),
            ("disable", "disabled") => ("Распознавание выключено. Профили сохранены.", MUTE),
            ("enable", "enabled") => ("", MINT),
            _ => {
                self.failed();
                return;
            }
        };
        self.profiles.clear();
        self.synced = false;
        self.unreadable = false;
        self.select(Task::Check, self.mode);
        if !msg.is_empty() {
            self.notice = Some((msg.to_owned(), color))
        }
        self.refresh = true;
    }

    fn busy(&self) -> bool {
        self.wait.is_some() || self.reading.is_some() || self.send.is_some()
    }

    fn queue(&mut self, req: Value) {
        if self.busy() {
            return;
        }
        self.notice = None;
        self.consent = false;
        self.files.clear();
        self.send = Some(req);
    }

    fn poll(&mut self, ready: bool) {
        if !ready {
            self.leave();
            return;
        }
        if !self.visible {
            self.visible = true;
            self.refresh = true;
            self.reset_editor = true;
        }
        if self
            .wait
            .as_ref()
            .is_some_and(|(_, t)| t.elapsed() > Duration::from_secs(30))
        {
            self.failed();
        }
        if let Some(reader) = &self.reading {
            let result = match reader.try_recv() {
                Ok(value) => value,
                Err(TryRecvError::Disconnected) => Err("Не удалось подготовить файлы."),
                Err(TryRecvError::Empty) => return,
            };
            self.reading = None;
            match result {
                Ok(req) => self.queue(req),
                Err(msg) => self.notice = Some((msg.to_owned(), CORAL)),
            }
        }
        if self.refresh && !self.busy() {
            self.refresh = false;
            self.send = Some(json!({"op":"list"}));
        }
    }

    fn take_request(&mut self) -> Option<Value> {
        let req = self.send.take()?;
        self.wait = Some((req.get("op")?.as_str()?.to_owned(), Instant::now()));
        Some(req)
    }

    fn adding(&self) -> bool {
        matches!(self.task, Task::Add | Task::Attach(_))
    }

    fn allowed(&self) -> bool {
        if !self.synced || !self.enabled || self.busy() {
            return false;
        }
        match self.task {
            Task::Check => self.available(self.mode) && self.files.len() == 1,
            Task::Add => {
                self.consent
                    && self.files.len() == 3
                    && self.profiles.len() < MAX
                    && self.name.trim().chars().any(char::is_alphanumeric)
            }
            Task::Attach(i) => {
                self.consent
                    && self.files.len() == 3
                    && self
                        .profiles
                        .get(i)
                        .is_some_and(|p| p.missing() == Some(self.mode))
            }
            Task::Delete(_) | Task::Clear => false,
        }
    }

    fn prepare(&mut self) {
        if !self.allowed() {
            return;
        }
        let mut req = match self.task {
            Task::Check => json!({"op":"recognize","mode":self.mode.code()}),
            Task::Add => {
                json!({"op":"enroll","mode":self.mode.code(),"name":self.name.trim(),"consent":true})
            }
            Task::Attach(i) => {
                json!({"op":"enroll","mode":self.mode.code(),"id":self.profiles[i].id,"consent":true})
            }
            _ => return,
        };
        let paths = std::mem::take(&mut self.files);
        self.consent = false;
        self.notice = None;
        let mode = self.mode;
        let (tx, rx) = mpsc::sync_channel(1);
        let reader = std::thread::Builder::new()
            .name("shiro-files".to_owned())
            .spawn(move || {
                let result = contact_files::samples(mode, &paths).map(|files| {
                    req["samples"] = Value::Array(files.into_iter().map(Value::String).collect());
                    req
                });
                let _ = tx.send(result);
            });
        if reader.is_ok() {
            self.reading = Some(rx);
        } else {
            self.notice = Some(("Не удалось подготовить файлы.".to_owned(), CORAL));
        }
    }

    fn pick(&mut self, count: usize) {
        let room = count.saturating_sub(self.files.len());
        if !self.synced || !self.enabled || self.busy() || room == 0 {
            return;
        }
        let result = contact_files::choose(self.mode, room).and_then(|parts| {
            if !parts.is_empty() {
                contact_files::append(&mut self.files, parts, self.mode, count)?;
                self.consent = false;
                self.notice = None;
            }
            Ok(())
        });
        if let Err(reason) = result {
            self.notice = Some((reason.to_owned(), CORAL))
        }
    }

    fn header(&mut self, ui: &mut Ui, ready: bool) {
        card(PANEL, 13).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let stacked = ui.available_width() < 480.;
            ui.horizontal_wrapped(|ui| {
                let (color, s) = if !ready {
                    (MUTE, "Запуск движка")
                } else if self.reading.is_some() {
                    (LILAC, "Подготовка файлов")
                } else if self.busy() {
                    (LILAC, "Обработка запроса")
                } else if !self.synced {
                    (AMBER, "Состояние неизвестно")
                } else if self.enabled {
                    (MINT, "Распознавание включено")
                } else {
                    (MUTE, "Распознавание выключено")
                };
                if self.busy() {
                    ui.add(egui::Spinner::new().size(16.).color(color));
                } else {
                    let (r, _) = ui.allocate_exact_size(vec2(16., 20.), egui::Sense::hover());
                    ui.painter()
                        .circle_filled(r.center(), 7., color.gamma_multiply(0.18));
                    ui.painter().circle_filled(r.center(), 3.5, color);
                }
                ui.label(title(s, 14., color));
                if stacked {
                    ui.end_row();
                }
                let active = ready && !self.busy();
                let controls = |ui: &mut Ui| {
                    if self.synced {
                        let clicked = if self.enabled {
                            key(ui, "Выключить", false)
                        } else {
                            primary(ui, "Включить")
                        };
                        if clicked {
                            self.queue(json!({"op":if self.enabled {"disable"} else {"enable"}}));
                        }
                    }
                    if key(ui, "Обновить", false) {
                        self.select(Task::Check, self.mode);
                        self.queue(json!({"op":"list"}));
                    }
                };
                ui.add_enabled_ui(active, |ui| {
                    if ui.available_width() > 235. {
                        ui.with_layout(Layout::right_to_left(Align::Center), controls);
                    } else {
                        ui.horizontal_wrapped(controls);
                    }
                });
            });
            if let Some((notice, color)) = &self.notice {
                ui.label(text(notice, 13., *color));
            }
        });
    }

    fn confirm(&mut self, ui: &mut Ui) {
        let (heading, copy, button, req) = match self.task {
            Task::Delete(i) => {
                let Some(p) = self.profiles.get(i) else { return };
                (
                    "Удалить профиль?",
                    format!("Все сохранённые эталоны профиля «{}» будут удалены. Восстановить их нельзя.", p.name),
                    "Удалить профиль",
                    json!({"op":"delete","id":p.id}),
                )
            }
            Task::Clear => (
                "Удалить все профили?",
                "Будут удалены имена и эталоны всех участников. Распознавание выключится. Отменить это действие нельзя.".to_owned(),
                "Удалить всё",
                json!({"op":"clear"}),
            ),
            _ => return,
        };
        card(PLUM, 15).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(title(heading, 17., INK));
            ui.label(text(copy, 13., INK));
            ui.horizontal_wrapped(|ui| {
                if key(ui, "Отмена", false) || ui.input(|i| i.key_pressed(egui::Key::Escape))
                {
                    self.select(self.default_task(), self.mode);
                } else if ui
                    .add(Button::new(title(button, 13., BAR)).fill(CORAL))
                    .clicked()
                {
                    self.queue(req);
                }
            });
        });
    }

    fn form(&mut self, ui: &mut Ui) {
        let compact = ui.clip_rect().height() < 540.;
        card(PANEL, if compact { 12 } else { 15 }).show(ui, |ui| {
            if compact {
                ui.spacing_mut().item_spacing.y = 4.;
                ui.spacing_mut().interact_size.y = 21.;
                ui.spacing_mut().button_padding.y = 4.;
            }
            ui.set_min_width(ui.available_width());
            if let Task::Attach(i) = self.task {
                ui.horizontal_wrapped(|ui| {
                    badge(ui, self.mode.label(), LILAC, PLUM);
                    if key(ui, "Отмена", false) {
                        self.select(self.default_task(), self.mode);
                    }
                });
                if !matches!(self.task, Task::Attach(_)) {
                    return;
                }
                let Some(p) = self.profiles.get(i) else { return };
                ui.label(title(format!("Профиль «{}»", p.name), 16., INK));
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled_ui(!self.profiles.is_empty(), |ui| {
                        if key(ui, "Проверить", self.task == Task::Check) && self.task != Task::Check {
                            let mode = if self.available(self.mode) {
                                self.mode
                            } else if self.available(Mode::Face) {
                                Mode::Face
                            } else {
                                Mode::Voice
                            };
                            self.select(Task::Check, mode);
                        }
                    });
                    ui.add_enabled_ui(self.profiles.len() < MAX, |ui| {
                        if key(ui, "Новый профиль", self.task == Task::Add) && self.task != Task::Add {
                            self.select(Task::Add, self.mode);
                        }
                    });
                });
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    for mode in [Mode::Face, Mode::Voice] {
                        if key(ui, mode.label(), self.mode == mode) && self.mode != mode {
                            self.mode = mode;
                            self.files.clear();
                            self.consent = false;
                            self.notice = None;
                        }
                    }
                });
            }
            if self.task == Task::Add {
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut self.name)
                            .id(egui::Id::new("contacts_alias"))
                            .char_limit(48)
                            .desired_width(f32::INFINITY)
                            .hint_text("Имя или псевдоним"),
                    )
                    .changed()
                {
                    self.consent = false;
                }
            } else if self.task == Task::Check && !self.available(self.mode) {
                ui.label(text("Сначала добавь этот тип образца в один из профилей.", 13., MUTE));
                return;
            }
            let count = if self.adding() { 3 } else { 1 };
            let cue = match (self.mode, self.adding()) {
                (Mode::Face, true) => "Три разных фото одного человека",
                (Mode::Voice, true) => "Три разные фразы одного человека",
                (Mode::Face, false) => "Одно фото для проверки",
                (Mode::Voice, false) => "Одна запись для проверки",
            };
            ui.label(title(cue, 14., INK));
            ui.label(text(self.mode.hint(), 13., MUTE));
            let mut remove = None;
            for (i, file) in self.files.iter().enumerate() {
                let label = file.file_name().unwrap_or_default().to_string_lossy();
                card(BAR, if compact { 2 } else { 4 }).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        if ui.small_button("Убрать").clicked() {
                            remove = Some(i)
                        }
                        ui.add(egui::Label::new(text(label.as_ref(), 12., INK)).truncate()).on_hover_text(label.as_ref());
                    });
                });
            }
            if let Some(i) = remove {
                self.files.remove(i);
                self.consent = false;
            }
            if self.files.len() < count {
                ui.horizontal_wrapped(|ui| {
                    let pick = if count == 1 || self.files.len() + 1 == count { "Выбрать файл" } else { "Выбрать файлы" };
                    if key(ui, pick, false) {
                        self.pick(count)
                    }
                    ui.label(text(format!("Выбрано {} из {count}", self.files.len()), 12., FAINT));
                });
            }
            if self.adding() {
                let terms = match self.mode {
                    Mode::Face => "Участник согласен на обработку фото и хранение эталона лица на этом ПК.",
                    Mode::Voice => "Участник согласен на обработку записей и хранение эталона голоса на этом ПК.",
                };
                ui.checkbox(&mut self.consent, text(terms, 13., MUTE));
            } else {
                ui.label(text("Проверяй файл только с разрешения участника.", 12., MUTE));
            }
            let button = if self.adding() { "Сохранить эталон" } else { "Проверить файл" };
            let valid = self.allowed();
            ui.add_enabled_ui(valid, |ui| {
                if primary(ui, button) {
                    self.prepare();
                }
            });
        });
    }

    fn profiles(&mut self, ui: &mut Ui) {
        card(PANEL, 15).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(title("Профили", 17., INK));
                badge(
                    ui,
                    &format!("{} из {MAX}", self.profiles.len()),
                    LILAC,
                    PLUM,
                );
            });
            if self.profiles.is_empty() {
                let examples = if self.mode == Mode::Face {
                    "Подойдут три чётких фото при разном освещении или с разным поворотом головы."
                } else {
                    "Запиши три разные фразы без музыки и голосов других людей."
                };
                let steps = [
                    (
                        "Получи согласие",
                        "Спроси у участника, можно ли сохранить его эталон на этом компьютере.",
                    ),
                    (
                        "Выбери образцы",
                        if self.enabled {
                            examples
                        } else {
                            "Для первого профиля нужны три разных фото или три записи голоса."
                        },
                    ),
                    (
                        "Проверь совпадение",
                        "Выбери ещё один файл. При сомнении Широ не назовёт имя.",
                    ),
                ];
                for (i, (heading, copy)) in steps.into_iter().enumerate() {
                    ui.separator();
                    ui.horizontal_top(|ui| {
                        let (r, _) = ui.allocate_exact_size(vec2(24., 24.), egui::Sense::hover());
                        ui.painter().circle_filled(r.center(), 11., TURQ);
                        ui.painter().text(
                            r.center(),
                            egui::Align2::CENTER_CENTER,
                            (i + 1).to_string(),
                            crate::theme::font(12., true),
                            MINT,
                        );
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 3.;
                            ui.label(title(heading, 13., INK));
                            ui.label(text(copy, 12., MUTE));
                        });
                    });
                }
                return;
            }
            if self.enabled {
                ui.label(text(
                    "Второй способ можно добавить к тому же имени.",
                    12.,
                    MUTE,
                ));
            }
            let mut action = None;
            for (i, p) in self.profiles.iter().enumerate() {
                ui.push_id(&p.id, |ui| {
                    ui.separator();
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(vec2(32., 32.), egui::Sense::hover());
                        ui.painter().circle_filled(r.center(), 15., PLUM);
                        let initial = p
                            .name
                            .chars()
                            .find(|x| x.is_alphanumeric())
                            .unwrap_or('•')
                            .to_uppercase()
                            .to_string();
                        ui.painter().text(
                            r.center(),
                            egui::Align2::CENTER_CENTER,
                            initial,
                            crate::theme::font(14., true),
                            LILAC,
                        );
                        ui.vertical(|ui| {
                            ui.add(egui::Label::new(title(&p.name, 14., INK)).truncate())
                                .on_hover_text(&p.name);
                            let methods = match p.missing() {
                                Some(Mode::Face) => "Голос",
                                Some(Mode::Voice) => "Лицо",
                                None => "Лицо и голос",
                            };
                            ui.label(text(methods, 12., MUTE));
                        });
                    });
                    ui.horizontal_wrapped(|ui| {
                        if self.enabled {
                            if let Some(mode) = p.missing() {
                                let label = if mode == Mode::Face {
                                    "+ Лицо"
                                } else {
                                    "+ Голос"
                                };
                                if key(ui, label, matches!(self.task,Task::Attach(k) if i==k)) {
                                    action = Some((Task::Attach(i), mode));
                                }
                            }
                        }
                        if ui
                            .add(Button::new(text("Удалить", 12., CORAL)).frame(false))
                            .clicked()
                        {
                            action = Some((Task::Delete(i), self.mode));
                        }
                    });
                });
            }
            ui.separator();
            if ui
                .add(Button::new(text("Удалить все профили", 13., CORAL)).fill(ROW))
                .clicked()
            {
                action = Some((Task::Clear, self.mode));
            }
            if let Some((task, mode)) = action {
                self.select(task, mode)
            }
        });
    }

    pub fn ui(&mut self, ui: &mut Ui, ready: bool) -> Option<Value> {
        self.poll(ready);
        if self.reset_editor {
            ui.ctx().data_mut(|data| {
                data.remove::<egui::text_edit::TextEditState>(egui::Id::new("contacts_alias"))
            });
            self.reset_editor = false;
        }
        let mut scroll = egui::ScrollArea::vertical()
            .id_salt("local_profiles")
            .auto_shrink([false, false]);
        if std::mem::take(&mut self.to_top) {
            scroll = scroll.vertical_scroll_offset(0.)
        }
        scroll.show(ui, |ui| {
            self.header(ui, ready);
            ui.add_enabled_ui(ready && !self.busy(), |ui| {
                let confirm = matches!(self.task, Task::Clear | Task::Delete(_));
                if confirm {
                    self.confirm(ui);
                } else if self.unreadable {
                    if ui
                        .button(text("Удалить нечитаемую базу", 13., CORAL))
                        .clicked()
                    {
                        self.select(Task::Clear, self.mode);
                    }
                } else if self.synced {
                    let workspace = |state: &mut Self, ui: &mut Ui| {
                        if state.enabled {
                            state.form(ui)
                        } else {
                            intro(ui, !state.profiles.is_empty())
                        }
                    };
                    if ui.available_width() >= 590. {
                        ui.columns(2, |cols| {
                            workspace(self, &mut cols[0]);
                            self.profiles(&mut cols[1]);
                        });
                    } else {
                        workspace(self, ui);
                        self.profiles(ui);
                    }
                }
            });
            ui.label(text(
                "Совпадение может быть ошибочным. Оно не даёт права управлять компьютером.",
                12.,
                FAINT,
            ));
        });
        if self.busy() || self.refresh || self.to_top {
            ui.ctx().request_repaint_after(Duration::from_millis(60));
        }
        self.take_request()
    }
}

fn intro(ui: &mut Ui, saved: bool) {
    card(PANEL, 15).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 88.), egui::Sense::hover());
        let c = rect.center();
        let painter = ui.painter();
        for (offset, color, fill) in [(-34., LILAC, PLUM), (34., MINT, TURQ)] {
            let center = c + vec2(offset, 0.);
            painter.circle_filled(center, 30., fill);
            if offset < 0. {
                painter.circle_stroke(center - vec2(0., 6.), 7., Stroke::new(2_f32, color));
                let outline = (0..=24)
                    .map(|n| {
                        let a = std::f32::consts::PI * n as f32 / 24.;
                        center + vec2(14. * a.cos(), 14. - 9. * a.sin())
                    })
                    .collect::<Vec<_>>();
                painter.add(egui::Shape::line(outline, Stroke::new(2_f32, color)));
            } else {
                for (i, y) in [3., 8., 12., 5., 15., 9., 4.].into_iter().enumerate() {
                    let q = center + vec2(5. * (i as f32 - 3.), 0.);
                    painter.line_segment([q - vec2(0., y), q + vec2(0., y)], Stroke::new(2_f32, color));
                }
            }
        }
        ui.label(title(if saved { "Профили сохранены" } else { "Знакомые лица и голоса" }, 17., INK));
        ui.label(text(
            if saved {
                "Пока распознавание выключено, сравнение и добавление образцов недоступны. Профили можно удалять."
            } else {
                "Широ может узнать участника по фото или голосу. Для одного человека можно сохранить оба вида эталонов."
            },
            13.,
            MUTE,
        ));
        ui.separator();
        ui.label(text(
            "Камера и микрофон здесь не включаются. Широ хранит зашифрованные эталоны в учётной записи Windows, без копий исходных файлов.",
            13.,
            MUTE,
        ));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> Value {
        json!({"id":"1".repeat(32),"name":"Пример","modes":["face"]})
    }
    fn response(enabled: bool, profiles: Vec<Value>) -> Value {
        json!({"ok":true,"count":profiles.len(),"enabled":enabled,
            "status":if enabled {"ready"}else{"disabled"},"profiles":profiles})
    }
    fn page(enabled: bool, profiles: Vec<Value>) -> Contacts {
        let mut contacts = Contacts::default();
        contacts.poll(false);
        assert!(contacts.take_request().is_none());
        contacts.poll(true);
        assert_eq!(contacts.take_request(), Some(json!({"op":"list"})));
        contacts.receive(&response(enabled, profiles));
        contacts
    }
    fn files() -> Vec<PathBuf> {
        ["one.wav", "two.wav", "three.wav"]
            .into_iter()
            .map(PathBuf::from)
            .collect()
    }

    #[test]
    fn reading_requires_explicit_enable_and_new_consent() {
        let mut p = page(false, vec![profile()]);
        assert!(!p.enabled && p.synced);
        p.select(Task::Attach(0), Mode::Voice);
        p.files = files();
        p.consent = true;
        assert!(!p.allowed());
        p.prepare();
        assert!(!p.busy());
        p.queue(json!({"op":"enable"}));
        assert_eq!(p.take_request().unwrap()["op"], "enable");
        assert!(p.files.is_empty() && !p.consent);
        p.receive(&json!({"ok":true,"enabled":true,"count":1,"status":"enabled"}));
        p.poll(true);
        assert_eq!(p.take_request(), Some(json!({"op":"list"})));
        p.receive(&response(true, vec![profile()]));
        p.select(Task::Attach(0), Mode::Voice);
        p.files = files();
        assert!(!p.allowed());
        p.consent = true;
        assert!(p.allowed());
        p.select(Task::Attach(0), Mode::Face);
        assert!(p.files.is_empty() && !p.consent);
        p.files = files();
        p.consent = true;
        assert!(!p.allowed());
        p.select(Task::Add, Mode::Voice);
        p.files = files();
        p.consent = true;
        assert!(!p.allowed());
        p.name = "Второй".into();
        assert!(p.allowed());
    }

    #[test]
    fn departure_drops_pending_work_and_old_results() {
        let mut p = page(true, vec![profile()]);
        p.select(Task::Add, Mode::Voice);
        p.name = "Пример".into();
        p.files = files();
        p.consent = true;
        let (tx, rx) = mpsc::sync_channel(1);
        p.reading = Some(rx);
        p.leave();
        assert!(tx.send(Ok(json!({"op":"enroll"}))).is_err());
        assert!(p.name.is_empty() && p.files.is_empty() && !p.consent && p.profiles.is_empty());
        assert!(!p.busy());
        p.receive(&response(true, vec![profile()]));
        assert!(!p.visible && p.profiles.is_empty());
        p.poll(true);
        assert_eq!(p.take_request(), Some(json!({"op":"list"})));
        p.receive(&json!({"ok":true,"status":"match","enabled":true,"name":"Старый ответ"}));
        assert!(p.notice.is_none() && p.busy());
        p.receive(&response(false, vec![]));
        assert!(!p.enabled && !p.busy());
    }

    #[test]
    fn deletion_only_after_confirmation_and_list_refresh() {
        let mut p = page(false, vec![profile()]);
        p.select(Task::Delete(0), Mode::Face);
        assert!(p.take_request().is_none());
        let key = p.profiles[0].id.clone();
        p.queue(json!({"op":"delete","id":key}));
        assert_eq!(p.take_request().unwrap()["id"], key);
        p.receive(&json!({"ok":true,"enabled":false,"count":0,"status":"deleted"}));
        assert!(p.profiles.is_empty() && !p.synced && p.refresh);
        p.poll(true);
        assert_eq!(p.take_request(), Some(json!({"op":"list"})));
        p.receive(&response(false, vec![]));
        assert!(p.synced && !p.enabled);
    }

    #[test]
    fn only_confirmed_current_match_is_named() {
        let mut p = page(true, vec![profile()]);
        p.queue(json!({"op":"recognize"}));
        p.take_request();
        p.receive(&json!({"ok":true,"enabled":true,"status":"match","count":1,
            "name":"Пример","id":"1".repeat(32),"modes":["face"]}));
        assert!(p.notice.as_ref().unwrap().0.contains("Пример"));
        p.queue(json!({"op":"recognize"}));
        p.take_request();
        p.receive(&json!({"ok":true,"enabled":true,"status":"unknown","count":1}));
        assert!(!p.notice.as_ref().unwrap().0.contains("Пример"));
        p.queue(json!({"op":"recognize"}));
        p.take_request();
        p.receive(&json!({"ok":true,"enabled":true,"status":"match","count":1,
            "name":"Недоступный","id":"2".repeat(32),"modes":["face"]}));
        assert_eq!(p.notice.as_ref().unwrap().0, GONE);
        assert!(p.refresh);
    }

    #[test]
    fn stale_list_corrupt_store_and_disconnection_fail_closed() {
        let p = page(true, vec![profile(), profile()]);
        assert!(!p.synced && !p.enabled && p.profiles.is_empty());
        let mut p = page(true, vec![profile()]);
        p.queue(json!({"op":"list"}));
        p.take_request();
        p.receive(
            &json!({"ok":false,"status":"error","error":"protection","message":"Ошибка защиты"}),
        );
        assert!(p.unreadable && !p.synced && p.profiles.is_empty());
        p.select(Task::Clear, Mode::Face);
        assert!(p.take_request().is_none());
        p.failed();
        assert!(!p.enabled && !p.busy());
        p.poll(false);
        assert!(p.notice.is_none() && !p.visible);
    }
}
