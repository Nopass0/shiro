use super::{local, Check, Deskwork, FileItem, Preview, Session, Tab, DELAYS, MAX_STEPS};
use crate::theme::*;
use egui::*;
use serde_json::Value;

enum Intent {
    Step,
    Series,
    Pause,
    Resume,
    Cancel,
    Observe,
    Check,
    Preview(String),
    Folder,
    Html,
    Close,
}

fn button(ui: &mut Ui, label: &str, enabled: bool, on: bool) -> bool {
    ui.add_enabled_ui(enabled, |ui| {
        if on {
            primary(ui, label)
        } else {
            key(ui, label, false)
        }
    })
    .inner
}

fn workspace(id: &str) -> &str {
    match id {
        "files" => "Файлы",
        "document" => "Документ",
        "sheet" => "Таблица",
        "mail" => "Почта",
        "browser" => "Каталог",
        "review" => "Проверка",
        _ => "Задание",
    }
}
fn operation(kind: &str) -> &str {
    match kind {
        "read" => "Чтение",
        "write" => "Запись",
        "compute" => "Расчёт",
        "select" => "Выбор",
        _ => "Проверка",
    }
}
fn role(f: &FileItem) -> &str {
    match f.role.as_str() {
        "input" => "Исходный",
        "work" => "Рабочий",
        "result" => "Результат",
        "draft" => "Черновик",
        _ => "Файл",
    }
}

impl Deskwork {
    fn welcome(&mut self, ui: &mut Ui, free: bool) -> Option<Value> {
        let mut open = None;
        let mut browse = false;
        let mut reload = false;
        ScrollArea::vertical().id_salt("work-start").auto_shrink([false,false]).show(ui,|ui| {
            self.sheet.welcome(ui,self.picker.is_none());
            self.edge.welcome(ui,free, &mut self.outline.open);
            ui.label(text("Учебный сеанс объединяет таблицы, документы, почту и локальный сайт.",14.,INK));
            ui.add_space(4.);
            card(PANEL,14).show(ui,|ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    badge(ui,"1",MINT,TURQ);
                    ui.label(title("Локальная папка",16.,INK));
                });
                ui.label(text("Для новой задачи здесь будет создана отдельная папка. Для продолжения выбери саму папку сеанса.",13.,MUTE));
                if let Some(chosen)=&self.chosen {
                    ui.add(Label::new(text(chosen.display().to_string(),13.,LILAC)).truncate())
                        .on_hover_text(chosen.display().to_string());
                }
                ui.horizontal_wrapped(|ui| {
                    browse=button(ui,"Выбрать папку", self.picker.is_none() && self.pending.is_none(),self.chosen.is_none());
                    if button(ui,"Открыть сеанс",free && self.chosen.is_some(),false){open=Some(false)}
                    if self.picker.is_some() {ui.label(text("Открыт выбор папки…",12.,AMBER));}
                });
            });
            ui.add_space(4.);
            card(PANEL,14).show(ui,|ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    badge(ui,"2",MINT,TURQ);
                    ui.label(title("Новое задание",16.,INK));
                });
                if self.scenarios.is_empty() {
                    if self.pending.is_some(){ui.label(text("Загружаю список…",14.,MUTE));}
                    else {reload=button(ui,"Загрузить задания",free,false);}
                    return
                }
                ComboBox::from_id_salt("work-example")
                    .width(ui.available_width()).truncate().height(280.)
                    .selected_text(&self.scenarios[self.scenario].title)
                    .show_ui(ui,|ui|{
                        for (i,s) in self.scenarios.iter().enumerate(){
                            ui.selectable_value(&mut self.scenario,i,format!("{}   ·   {}",s.domain,s.title));
                        }
                    });
                ui.label(text(&self.scenarios[self.scenario].description,14.,INK));
                ui.horizontal_wrapped(|ui|{
                    ui.label(text("Строк",13.,MUTE));
                    ui.add(DragValue::new(&mut self.rows).range(24..=2000).speed(4));
                    ui.label(text("Номер варианта",13.,MUTE));
                    ui.add(DragValue::new(&mut self.seed).range(0..=2_147_483_647));
                    if button(ui,"Создать сеанс",free && self.chosen.is_some(),true) {open=Some(true)}
                });
            });
            ui.label(text("В учебном сеансе все данные вымышлены. Ши́ро готовит черновики без отправки писем. F9 прерывает серию.",13.,MUTE));
        });
        if browse {
            self.choose(ui.ctx())
        }
        if reload {
            return self.simple("scenarios");
        }
        open.and_then(|new| self.create(new))
    }

    fn summary(&self, ui: &mut Ui, s: &Session) {
        card(PANEL, 10).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let (state, c, b) = if !self.fresh {
                    ("Нужна сверка", AMBER, ROW)
                } else {
                    match s.status.as_str() {
                        "done" => ("Готово", MINT, TURQ),
                        "paused" => ("Пауза", AMBER, ROW),
                        _ => ("В работе", LILAC, PLUM),
                    }
                };
                badge(ui, state, c, b);
                ui.add(Label::new(title(&s.title, 16., INK)).truncate())
                    .on_hover_text(&s.title);
            });
            ui.horizontal(|ui| {
                let id = ui.id().with(("work-task", &s.path));
                let mut show = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
                if key(ui, "Всё задание", show) {
                    show = !show;
                }
                ui.add(
                    Label::new(text(s.task.lines().next().unwrap_or_default(), 13., INK))
                        .truncate(),
                )
                .on_hover_text(&s.task);
                if show {
                    egui::Window::new("Условия задания")
                        .id(id.with("dialog"))
                        .open(&mut show)
                        .default_width(520.)
                        .resizable(true)
                        .collapsible(false)
                        .vscroll(true)
                        .show(ui.ctx(), |ui| {
                            ui.label(text(&s.task, 15., INK));
                        });
                }
                ui.data_mut(|d| d.insert_temp(id, show));
            });
            ui.horizontal(|ui| {
                ui.label(title(format!("{:.0}%", s.progress * 100.), 13., MINT));
                meter(ui, s.progress, MINT, (ui.available_width() - 225.).max(65.));
                ui.label(text(
                    format!("Шагов {}   ·   {}", s.steps, workspace(&s.app)),
                    12.,
                    MUTE,
                ));
            });
        });
    }

    fn controls(&mut self, ui: &mut Ui, free: bool) -> Option<Intent> {
        let can_series = self.can_series();
        let s = self.session.as_ref()?;
        let mut intent = None;
        ui.horizontal_wrapped(|ui| {
            if let Some(series) = &self.series {
                if key(ui, "Остановить    F9", true) {
                    intent = Some(Intent::Cancel)
                }
                ui.label(text(
                    format!("В серии выполнено {} из {MAX_STEPS}", series.done),
                    13.,
                    MINT,
                ));
                if self.pending.is_some() {
                    ui.label(text("Жду результат шага…", 12., MUTE));
                } else {
                    ui.label(text("Пауза между шагами", 12., MUTE));
                    if free {
                        ui.ctx().request_repaint_after(
                            series
                                .after
                                .saturating_duration_since(std::time::Instant::now()),
                        );
                    }
                }
            } else if self.confirm {
                if button(ui, "Запустить серию", free && can_series, true) {
                    intent = Some(Intent::Series)
                }
                if key(ui, "Отмена", false) {
                    self.confirm = false
                }
                ui.label(text(
                    "По рекомендациям Широ, до 64 шагов. F9 остановит серию.",
                    12.,
                    AMBER,
                ));
            } else if self.pending.is_some() {
                ui.label(text("Обновляю сеанс…", 14., MUTE));
                if key(ui, "Остановить    F9", false) {
                    intent = Some(Intent::Cancel)
                }
            } else if !self.fresh {
                if button(ui, "Обновить состояние", free, true) {
                    intent = Some(Intent::Observe)
                }
            } else {
                if s.active() && self.tab == Tab::Steps {
                    let selected = s.candidates.iter().any(|c| c.id == self.selected);
                    if button(ui, "Выполнить шаг", free && selected, true) {
                        intent = Some(Intent::Step)
                    }
                    if button(ui, "Серия…", free && can_series, false) {
                        self.confirm = true;
                    }
                    let labels = ["0,5 с", "1 с", "2 с"];
                    ComboBox::from_id_salt("work-delay")
                        .width(83.)
                        .selected_text(labels[self.delay])
                        .show_ui(ui, |ui| {
                            for (idx, label) in labels.iter().enumerate().take(DELAYS.len()) {
                                ui.selectable_value(&mut self.delay, idx, *label);
                            }
                        })
                        .response
                        .on_hover_text("Пауза между подтверждёнными шагами серии.");
                    if button(ui, "Пауза", free, false) {
                        intent = Some(Intent::Pause)
                    }
                } else if s.status == "paused" && button(ui, "Продолжить", free, true) {
                    intent = Some(Intent::Resume);
                }
                if button(ui, "Проверить", free, false) {
                    intent = Some(Intent::Check)
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            for (tab, label) in [
                (Tab::Steps, "Шаги"),
                (Tab::Files, "Файлы"),
                (Tab::History, "Ход"),
                (Tab::Check, "Проверка"),
            ] {
                if key(ui, label, self.tab == tab) {
                    self.tab = tab;
                    self.confirm = false;
                }
            }
            if button(
                ui,
                "Папка",
                self.series.is_none() && self.pending.is_none(),
                false,
            ) {
                intent = Some(Intent::Folder)
            }
            if button(ui, "Закрыть", free && self.series.is_none(), false) {
                intent = Some(Intent::Close)
            }
        });
        intent
    }

    fn options(&mut self, ui: &mut Ui) {
        let Some(s) = self.session.as_ref() else {
            return;
        };
        if let Some(p) = s.suggestion() {
            ui.horizontal_wrapped(|ui| {
                badge(
                    ui,
                    &format!("Рекомендация {:.0}%", 100. * p.confidence),
                    LILAC,
                    PLUM,
                );
                ui.label(text(&p.reason, 13., MUTE));
            });
        }
        if !s.message.is_empty() {
            ui.label(text(&s.message, 13., INK));
        }
        if !s.active() || !self.fresh {
            return;
        }
        if s.sure().is_none() {
            ui.label(text(
                "Выбери следующий шаг вручную. Для серии нужна уверенность от 65%.",
                13.,
                AMBER,
            ));
        }
        let free = self.series.is_none() && self.pending.is_none() && !self.confirm;
        let pick = s.suggestion().map(|p| p.candidate.as_str());
        let mut options: Vec<_> = s.candidates.iter().collect();
        options.sort_by_key(|c| Some(c.id.as_str()) != pick);
        for c in options {
            let selected = self.selected == c.id;
            let recommended = Some(c.id.as_str()) == pick;
            let outer = card(if selected { TURQ } else { PANEL }, 10)
                .stroke(Stroke::new(1_f32, if selected { MINT } else { EDGE }))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(title(&c.title, 14., if selected { MINT } else { INK }));
                        if recommended {
                            ui.label(text("Совет Широ", 12., LILAC));
                        }
                    });
                    ui.label(text(&c.description, 13., MUTE));
                    ui.label(text(
                        format!("{}   ·   {}", workspace(&c.app), operation(&c.kind)),
                        12.,
                        FAINT,
                    ));
                });
            if free
                && ui
                    .interact(outer.response.rect, ui.id().with(&c.id), Sense::click())
                    .on_hover_cursor(CursorIcon::PointingHand)
                    .clicked()
            {
                self.selected = c.id.clone();
            }
        }
    }

    fn files(&mut self, ui: &mut Ui, free: bool) -> Option<Intent> {
        let session = self.session.as_ref()?;
        if let Some(preview) = &self.preview {
            if key(ui, "Все файлы", false) {
                self.preview = None;
                return None;
            }
            return file_view(ui, preview, session, free);
        }
        for file in &session.files {
            let mut picked = false;
            card(PANEL, 9).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    badge(ui, &file.kind.to_uppercase(), LILAC, PLUM);
                    ui.add(Label::new(title(&file.name, 14., INK)).truncate())
                        .on_hover_text(&file.path);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if file.available == Some(false) {
                            ui.label(text("Недоступен", 13., AMBER));
                        } else {
                            picked = button(ui, "Просмотр", free, false);
                        }
                    });
                });
                ui.add(
                    Label::new(text(
                        format!(
                            "{}   ·   {} байт   ·   {}",
                            role(file),
                            file.size,
                            file.path
                        ),
                        12.,
                        MUTE,
                    ))
                    .truncate(),
                );
            });
            if picked {
                return Some(Intent::Preview(file.path.clone()));
            }
        }
        None
    }

    fn run(&mut self, intent: Intent) -> Option<Value> {
        match intent {
            Intent::Step => self.step(),
            Intent::Series => self.start_series(),
            Intent::Pause => self.simple("pause"),
            Intent::Resume => self.simple("resume"),
            Intent::Observe => self.simple("observe"),
            Intent::Cancel => self.stop(),
            Intent::Check => self.simple("check"),
            Intent::Close => self.simple("close"),
            Intent::Preview(p) => self.read(p),
            Intent::Folder => {
                let path = &self.session.as_ref()?.path;
                self.notice = local::folder(path).err().unwrap_or_default();
                None
            }
            Intent::Html => {
                let path = &self.session.as_ref()?.path;
                let item = self.preview.as_ref()?;
                self.notice = local::html(
                    path,
                    &item.relative,
                    item.open_path.as_deref()?,
                    item.sha256.as_deref()?,
                )
                .err()
                .unwrap_or_default();
                None
            }
        }
    }

    pub fn ui(&mut self, ui: &mut Ui, ready: bool) -> Option<Value> {
        // Проверять отмену до отрисовки. В этом кадре может истечь время
        // предпросмотра и уйти квитанция на исполнение показанного шага.
        self.guard_rehearsal(ui.ctx());
        if let Some(panel) = self.rehearsal.as_mut() {
            if panel.ui(ui) {
                self.rehearsal = None;
                self.edge.expanded = true;
            }
            return None;
        }
        if !self.notice.is_empty() {
            ui.label(text(&self.notice, 13., AMBER));
        }
        let free = ready && self.pending.is_none() && self.picker.is_none();
        let Some(s) = &self.session else {
            if self.outline.open {
                return self.plan_ui(ui, free);
            }
            if self.edge.expanded {
                // Таблицы открываются собственным обработчиком даже при
                // остановленной фоновой модели диалога.
                let can_read = self.picker.is_none()
                    && self.pending.is_none()
                    && !self.sheet.active()
                    && self.sheet.available();
                if let Some(next) = self.edge.ui(ui, free, can_read) {
                    match next {
                        super::edge::Next::Review(file, guided) => {
                            self.sheet.accept_download(ui.ctx(), file, guided)
                        }
                        super::edge::Next::Training(panel) => self.rehearsal = Some(panel),
                    }
                }
                return None;
            }
            if self.sheet.ui(ui, self.picker.is_none()) {
                return None;
            }
            return self.welcome(ui, free);
        };
        self.summary(ui, s);
        let mut action = self.controls(ui, free);
        let id = (
            "work-body",
            self.tab as u8,
            self.seq,
            self.preview.as_ref().map(|p| p.relative.clone()),
        );
        ScrollArea::vertical()
            .id_salt(id)
            .auto_shrink([false, false])
            .min_scrolled_height(0.)
            .show(ui, |ui| match self.tab {
                Tab::Steps => self.options(ui),
                Tab::Files => {
                    if let Some(a) = self.files(ui, free && self.fresh && self.series.is_none()) {
                        action = Some(a)
                    }
                }
                Tab::History => {
                    if self.history.is_empty() {
                        ui.label(text(
                            "Здесь появятся результаты шагов этого сеанса.",
                            13.,
                            MUTE,
                        ));
                    }
                    for line in self.history.iter().rev() {
                        ui.label(text(line, 13., INK));
                        ui.separator();
                    }
                    if let Some(f) = self.session.as_ref().and_then(|s| s.facts.as_object()) {
                        for (name, value) in f
                            .iter()
                            .filter(|(_, v)| v.is_string() || v.is_number())
                            .take(24)
                        {
                            let value = value
                                .as_str()
                                .map(str::to_string)
                                .unwrap_or_else(|| value.to_string());
                            ui.label(text(format!("{name}   ·   {value}"), 13., MUTE));
                        }
                    }
                }
                Tab::Check => check_view(ui, self.check.as_ref()),
            });
        action.and_then(|intent| self.run(intent))
    }
}

fn check_view(ui: &mut Ui, result: Option<&Check>) {
    let Some(check) = result else {
        ui.label(text(
            "Нажми «Проверить», чтобы сверить готовые файлы.",
            13.,
            MUTE,
        ));
        return;
    };
    let color = if check.ok && check.score == 1. {
        MINT
    } else {
        AMBER
    };
    ui.label(title(
        format!("Результат   {:.0}%", 100. * check.score),
        18.,
        color,
    ));
    for c in &check.checks {
        ui.horizontal_wrapped(|ui| {
            if c.ok {
                badge(ui, "Готово", MINT, TURQ)
            } else {
                badge(ui, "Проверить", AMBER, ROW)
            }
            ui.label(title(&c.title, 14., INK));
        });
        if !c.detail.is_empty() {
            ui.label(text(&c.detail, 13., MUTE));
        }
    }
}

fn file_view(ui: &mut Ui, item: &Preview, s: &Session, free: bool) -> Option<Intent> {
    ui.label(title(&item.title, 16., INK));
    if item.open_path.is_some() && item.sha256.is_some() && button(ui, "Открыть HTML", free, false)
    {
        return Some(Intent::Html);
    }
    if !item.text.is_empty() {
        ui.label(text(&item.text, 13., INK));
    }
    for link in &item.links {
        if button(ui, &link.title, free && s.file(&link.path), false) {
            return Some(Intent::Preview(link.path.clone()));
        }
    }
    if !item.rows.is_empty() {
        ScrollArea::horizontal()
            .id_salt("work-table")
            .show(ui, |ui| {
                Grid::new("preview-grid").striped(true).show(ui, |ui| {
                    for (i, row) in item.rows.iter().enumerate() {
                        for cell in row {
                            let value: String = cell.chars().take(120).collect();
                            let label = if i == 0 {
                                title(value, 13., MINT)
                            } else {
                                text(value, 13., INK)
                            };
                            ui.add(Label::new(label).extend());
                        }
                        ui.end_row();
                    }
                });
            });
    }
    None
}
