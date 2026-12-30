use super::*;
const REQUEST: &str = "Открой браузер, зайди в почту и отсортируй письма по дате";

const CONFIRM_MARGIN: i8 = 12;

fn review_text_height(ui: &Ui) -> f32 {
    // Two lines for the operation and a smaller row of coordinates.
    ui.fonts(|f| 2. * f.row_height(&font(14., false)) + f.row_height(&font(12., false)))
        + ui.spacing().item_spacing.y
        + 3.
}

fn review_height(ui: &Ui) -> f32 {
    let spacing = ui.spacing();
    let buttons = ui.fonts(|f| f.row_height(&font(14., true))) + 2. * spacing.button_padding.y;
    2. * CONFIRM_MARGIN as f32
        + spacing.interact_size.y
        + review_text_height(ui)
        + buttons.max(spacing.interact_size.y)
        + 3. * spacing.item_spacing.y
}

impl App {
    pub fn entry(&mut self, ui: &mut Ui) {
        let mut fire = false;
        let active = matches!(self.page, Page::Chess | Page::Reflex | Page::Islands);
        let reading = self.page == Page::Chat && self.state.reader.active();
        let hint = if reading {
            "Вопрос по файлу или «точная фраза»"
        } else if self.page == Page::Islands && self.voxel.active_race() != 0 {
            "Вопрос или команда на ходу"
        } else if active {
            "Команда для игры"
        } else if self.page == Page::Desk && self.state.demo {
            "Команда для учебной почты"
        } else if self.page == Page::Desk
            && self.state.target.as_ref().is_some_and(desktop::needle_lab)
        {
            "Найди фразу «северный ветер»"
        } else {
            "Спроси или опиши задачу…"
        };
        card(PANEL, 9)
            .stroke(Stroke::new(1_f32, EDGE))
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.set_max_height(39.);
                    let w = ui.available_width();
                    let id = ui
                        .id()
                        .with(if reading { "reader-input" } else { "message" });
                    ui.add_space(6.);
                    let res = ui.add_sized(
                        [(w - 162.).max(150.), 32.],
                        TextEdit::singleline(&mut self.state.text)
                            .char_limit(4096)
                            .id(id)
                            .font(font(15., false))
                            .frame(false)
                            .hint_text(text(hint, 14., FAINT)),
                    );
                    if res.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        fire = true;
                        ui.memory_mut(|m| m.request_focus(id));
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        fire |= ui
                            .add_sized(
                                [119., 36.],
                                Button::new(title(
                                    if reading {
                                        "Найти"
                                    } else if self.page == Page::Desk && self.state.demo {
                                        "Проверить"
                                    } else {
                                        "Отправить"
                                    },
                                    13.,
                                    BG,
                                ))
                                .fill(MINT)
                                .stroke(Stroke::NONE)
                                .corner_radius(10),
                            )
                            .on_hover_cursor(CursorIcon::PointingHand)
                            .clicked();
                    });
                });
            });
        if fire {
            let q = std::mem::take(&mut self.state.text);
            if !reading && chess::looks_like_move(&q) && self.page == Page::Chat {
                self.navigate(Page::Chess);
            }
            self.ask(&q, self.page == Page::Desk && self.state.demo);
        }
    }

    fn awaiting_approval(&self) -> bool {
        self.state.result["status"] == "confirm"
            && (self.state.result["route"] != "needle" || self.state.search.is_some())
    }

    fn plan_controls(&mut self, ui: &mut Ui) {
        let v = self.state.result.clone();
        let needle = v["route"] == "needle";
        if self.awaiting_approval() {
            card(PLUM, CONFIRM_MARGIN).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    let heading = if needle {
                        "Разрешить поиск в ShiroNeedle?"
                    } else if v["route"] == "board" {
                        "Разрешить серию в упражнении?"
                    } else {
                        "Жду подтверждения шага"
                    };
                    ui.label(title(heading, 15., INK));
                    if let Some(t) = &self.state.target {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.add(
                                Label::new(text(format!("Окно   ·   {}", t.app), 12., MUTE))
                                    .truncate(),
                            );
                        });
                    }
                });

                let a = &v["action"];
                let body = |ui: &mut Ui| {
                    ui.label(text(string(&v["text"]), 14., INK));
                    if !needle {
                        if let Some([x, y]) = a["point"].as_array().map(Vec::as_slice) {
                            let xy = |x: &Value, y: &Value| {
                                format!(
                                    "X {:.1}%    Y {:.1}%",
                                    percent(x) * 100.,
                                    percent(y) * 100.
                                )
                            };
                            let detail = match a["end"].as_array().map(Vec::as_slice) {
                                Some([u, w]) => format!(
                                    "Взять    {}       •       Положить    {}",
                                    xy(x, y),
                                    xy(u, w),
                                ),
                                _ => format!(
                                    "{}   ·   {}   ·   {}",
                                    string(&a["label"]),
                                    xy(x, y),
                                    string(&a["proof"]),
                                ),
                            };
                            ui.label(text(detail, 12., LILAC));
                        }
                    }
                };
                if self.page == Page::Desk {
                    // Keep the window name and both decisions in view even for a long request.
                    ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
                    ScrollArea::vertical()
                        .id_salt(("review", self.state.id))
                        .max_height(review_text_height(ui))
                        .min_scrolled_height(0.)
                        .auto_shrink([false, false])
                        .show(ui, body);
                } else {
                    body(ui);
                }
                ui.horizontal_wrapped(|ui| {
                    if needle {
                        badge(ui, "F10   Начать поиск", MINT, TURQ);
                    } else if primary(ui, "Подтвердить    F10") {
                        self.approve();
                    }
                    let preview = if needle {
                        (v["needle"]["step"] == "click").then_some("Показать совпадение")
                    } else if a["point"].is_array() && self.state.shot.is_some() {
                        Some(if v["route"] == "board" {
                            "Показать перенос"
                        } else {
                            "Показать на экране"
                        })
                    } else {
                        None
                    };
                    if preview.is_some_and(|label| key(ui, label, false)) {
                        self.explain_point();
                    }
                    if key(ui, "Отменить    F9", false) {
                        self.emergency_stop();
                    }
                });
            });
        }
        if needle {
            return;
        }
        if let Some(options) = v["choices"].as_array() {
            if v["route"] != "memory" {
                ui.checkbox(
                    &mut self.state.learn,
                    "Запомнить выбор после успешной проверки",
                );
            }
            for (i, label) in options.iter().enumerate() {
                if ui
                    .add(
                        Button::new(text(format!("{}    {}", i + 1, string(label)), 14., INK))
                            .wrap(),
                    )
                    .clicked()
                {
                    self.command(json!({"cmd":"choose","index":i,"learn":self.state.learn}));
                }
            }
        }
        if let Some(k) = v["forget"].as_u64() {
            ui.horizontal(|ui| {
                if key(ui, "Удалить заметку", false) {
                    self.command(json!({"cmd":"forget","key":k}));
                }
                if key(ui, "Оставить", false) {
                    self.stop();
                }
            });
        }
    }

    pub fn chat(&mut self, ui: &mut Ui) {
        if self.reader_panel(ui) {
            return;
        }
        self.initiative_panel(ui);
        let busy = self.state.busy;
        let w = ui.available_width();
        let h = (ui.available_height() - 105.).max(32.);
        let empty = self.state.lines.is_empty();
        ui.allocate_ui_with_layout(vec2(w, h), Layout::top_down(Align::Min), |ui| {
            ScrollArea::vertical()
                .max_height(h)
                .min_scrolled_height(0.)
                .stick_to_bottom(!empty)
                .auto_shrink([false, false])
                .id_salt("conversation")
                .show(ui, |ui| {
                    if empty {
                        ui.vertical_centered(|ui| {
                            let r = (h * 0.20).clamp(58., 108.);
                            ui.add_space(((h - 2.5 * r - 190.) * 0.35).max(5.));
                            let (a, _) =
                                ui.allocate_exact_size(vec2(2.7 * r, 2.6 * r), Sense::hover());
                            orb(
                                ui,
                                a.center(),
                                r,
                                self.volume(),
                                self.clock.elapsed().as_secs_f32(),
                            );
                            ui.label(title("Привет, я Широ", 26., INK));
                            ui.label(text("Напиши мне или включи микрофон.", 15., MUTE));
                            ui.add_space(14.);
                        });
                        let mut fire = None;
                        ui.columns(3, |cols| {
                            for (i, kind, a, b) in [
                                (0, 2, "Разобрать почту", "Проверить на примере"),
                                (1, 1, "Услышать голос", "Подобрать интонацию"),
                                (2, 4, "Сыграть партию", "Белыми или чёрными"),
                            ] {
                                let u = &mut cols[i];
                                let (r, res) = u.allocate_exact_size(
                                    vec2(u.available_width(), 104.),
                                    Sense::click(),
                                );
                                let res = res.on_hover_cursor(CursorIcon::PointingHand);
                                let p = u.painter();
                                p.rect_filled(r, 14., if res.hovered() { ROW } else { PANEL });
                                icon(p, r.min + vec2(24., 24.), kind, [MINT, LILAC, AMBER][i]);
                                p.text(
                                    r.min + vec2(15., 42.),
                                    Align2::LEFT_TOP,
                                    a,
                                    font(15., true),
                                    INK,
                                );
                                p.text(
                                    r.min + vec2(15., 69.),
                                    Align2::LEFT_TOP,
                                    b,
                                    font(12., false),
                                    MUTE,
                                );
                                if res.clicked() {
                                    fire = Some(i);
                                }
                            }
                        });
                        if let Some(n) = fire {
                            match n {
                                0 => {
                                    self.navigate(Page::Desk);
                                    self.ask(REQUEST, true);
                                }
                                1 => self.navigate(Page::Voice),
                                _ => self.navigate(Page::Chess),
                            }
                        }
                    } else {
                        let mut play = None;
                        let mut correction = None;
                        for (i, line) in self.state.lines.iter().enumerate() {
                            ui.push_id(i, |ui| {
                                let color = if line.user { PLUM } else { PANEL };
                                ui.with_layout(
                                    Layout::top_down(if line.user {
                                        Align::Max
                                    } else {
                                        Align::Min
                                    }),
                                    |ui| {
                                        card(color, 14).show(ui, |ui| {
                                            ui.set_max_width((w * 0.76 - 12.).max(225.));
                                            ui.label(title(
                                                if line.user { "Ты" } else { "Широ" },
                                                12.,
                                                if line.user { LILAC } else { MINT },
                                            ));
                                            ui.add(
                                                Label::new(text(&line.body, 15.5, INK))
                                                    .wrap()
                                                    .selectable(true),
                                            );
                                            if !line.user {
                                                if !busy && i + 1 == self.state.lines.len()
                                                    && self.state.result["id"] == self.state.id
                                                    && self.state.result["text"] == line.body
                                                {
                                                    crate::archive::show_evidence(ui, &self.state.result);
                                                    if self.state.result["route"] == "wording"
                                                        && self.state.result["is_draft"] == true
                                                    {
                                                        ui.add_space(4.);
                                                        ui.horizontal_wrapped(|ui| {
                                                            if ui.small_button("Скопировать текст")
                                                                .on_hover_text("Поместить черновик в буфер обмена")
                                                                .clicked()
                                                            {
                                                                ui.ctx().copy_text(line.body.clone());
                                                            }
                                                            ui.label(text("Только в чате", 11.5, MINT));
                                                        });
                                                        ui.label(text("Уточни время или попроси «Сделай короче».", 12., MUTE));
                                                    }
                                                }
                                                ui.horizontal_wrapped(|ui| {
                                                    if ui.small_button("Слушать").clicked() {
                                                        play = Some(line.clone());
                                                    }
                                                    if !busy && i + 1 == self.state.lines.len()
                                                        && self.state.result["can_correct"] == true
                                                        && self.state.result["id"] == self.state.id
                                                        && self.state.result["text"] == line.body
                                                        && self.state.lines.get(i.saturating_sub(1)).is_some_and(
                                                            |q| q.user && q.body == self.state.current
                                                        )
                                                        && ui.small_button("Исправить").clicked()
                                                    {
                                                        let id = self.state.result["lesson_id"].as_i64().unwrap_or(0);
                                                        let a = if id > 0 { line.body.clone() } else { String::new() };
                                                        let question = self.state.result["lesson_question"]
                                                            .as_str().filter(|s| !s.is_empty() && id > 0)
                                                            .unwrap_or(&self.state.current).to_owned();
                                                        correction = Some((question, id, a));
                                                    }
                                                    if !line.info.is_empty() {
                                                        ui.label(text(&line.info, 11., MUTE));
                                                    }
                                                });
                                            }
                                        });
                                    },
                                );
                                ui.add_space(4.);
                            });
                        }
                        if let Some((q, id, a)) = correction {
                            self.silence();
                            self.state.answers.open(&q, id, &a);
                            self.navigate(Page::Notes);
                        }
                        if let Some(l) = play {
                            self.play(&l.body, &l.recording, true);
                        }
                        if busy || !self.state.status.is_empty() {
                            ui.add(
                                Label::new(text(
                                    if self.state.status.is_empty() {
                                        "Смотрю…"
                                    } else {
                                        &self.state.status
                                    },
                                    15.,
                                    MINT,
                                ))
                                .wrap(),
                            );
                        }
                        self.plan_controls(ui);
                    }
                });
        });
        ui.add_space(1.);
        ui.horizontal(|ui| {
            if !self.state.partial.is_empty() {
                ui.label(text(&self.state.partial, 13., MINT));
            } else if !self.state.listening_for.is_empty() {
                ui.label(text(&self.state.listening_for, 12., MUTE));
            } else if let Some(t) = &self.state.target {
                ui.label(text(format!("Окно  ·  {}", t.app), 12., MINT));
            } else if let Some(ev) = self.state.events.front() {
                ui.label(text(ev, 12., MUTE));
            } else {
                ui.label(text("Перебей голосом или нажми F9", 12., FAINT));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !empty && ui.small_button("Очистить диалог").clicked() {
                    self.stop();
                    self.state.lines.clear();
                    self.state.status.clear();
                    self.command(json!({"cmd":"clear"}));
                    self.state.busy = false;
                }
            });
        });
        self.entry(ui);
    }

    fn motor_panel(&mut self, ui: &mut Ui) {
        let active = self.state.series.is_some();
        let [accepted, slips] = self.motor.counts();
        let mut persist = self.motor.enabled();
        let mut reset = false;
        let mut changed = false;
        let help = "Сохранять только численные настройки ShiroBlocks. Отключение удалит файл. Изменение остановит текущую серию.";
        let clear =
            "Остановить серию и забыть темп для всех упражнений. Выбор сохранения останется.";
        ui.horizontal_wrapped(|ui| {
            ui.label(title("Переносы", 14., INK));
            let quick = Checkbox::new(&mut self.state.practice_fast, "Быстро");
            ui.add_enabled(!active, quick)
                .on_hover_text("Начать с 76 мс. При срыве увеличу время удержания.");
            changed = ui
                .checkbox(&mut persist, "Запоминать темп на этом ПК")
                .on_hover_text(help)
                .changed();
            reset = ui
                .small_button("Сбросить темп")
                .on_hover_text(clear)
                .clicked();
            if self.motor.storage_issue() && ui.small_button("Удалить файл темпа").clicked()
            {
                persist = false;
                changed = true;
            }
        });
        if changed || reset {
            if active {
                self.stop();
            }
            if changed {
                self.motor.enable(persist);
            } else {
                self.motor.reset();
            }
            self.state.hint.clear();
        }
        ui.label(text(self.motor.summary(), 12.5, MUTE));
        if !changed && !reset && (active || accepted > 0 || slips > 0) {
            ui.horizontal_wrapped(|ui| {
                if let Some(step) = &self.state.series {
                    badge(ui, &format!("{} мс", step.action.gesture_ms), MINT, TURQ);
                } else if let Some(ms) = self.motor.last_ms() {
                    badge(ui, &format!("Последний перенос   {ms} мс"), MINT, TURQ);
                }
                ui.label(text(
                    format!("За сеанс   ·   Принято {accepted}   ·   Проскальзывания {slips}"),
                    12.5,
                    LILAC,
                ));
            });
        }
    }

    fn drawing_controls(&mut self, ui: &mut Ui, practice: bool, needle: bool) {
        ui.horizontal_wrapped(|ui| {
            let s = &mut self.state;
            let label = if needle {
                "Подсветить совпадение"
            } else if practice {
                "Стрелки"
            } else {
                "Показывать ход"
            };
            ui.checkbox(&mut s.drawings, label).on_hover_text(if practice {
                "Показать стрелкой первый перенос и повтор после срыва."
            } else if needle {
                "Показать совпадение перед щелчком."
            } else {
                "Отмечать на экране место следующего действия."
            });
            if practice && s.pix {
                ui.add_enabled(s.drawings, Checkbox::new(&mut s.guided, "Каждый ход"))
                    .on_disabled_hover_text("Сначала включи стрелки.")
                    .on_hover_text("Показывать стрелку при каждом переносе. Лупа появится на первом ходе и при повторе.");
            }
            if practice || needle {
                ui.checkbox(&mut s.practice_speak, "Говорить в процессе");
            }
            if s.pix && (practice || needle || s.drawings) {
                // Preview can use the lens even when automatic arrows are disabled.
                let help = "При 1× лупа выключена. До подтверждения можно посмотреть подсказку без выполнения действия.";
                ui.add_space(4.);
                let label = ui.label(text("Лупа", 14., MUTE)).on_hover_text(help);
                ui.add(Slider::new(&mut s.zoom, 0.5..=4.).step_by(0.1).fixed_decimals(1).suffix("×"))
                    .labelled_by(label.id)
                    .on_hover_text(help);
            }
        });
    }

    pub fn desk(&mut self, ui: &mut Ui) {
        if self.feed.open {
            let ready = self.local_ready();
            if ready && self.camera.idle_for_window() {
                self.feed.prepare(self.worker.as_ref());
            }
            self.feed.ui(
                ui,
                self.state.target.as_ref(),
                ready,
                self.worker.as_ref(),
            );
            return;
        }
        if self.letters.open {
            self.letters.ui(ui);
            return;
        }
        if self.copies.open {
            self.copies.ui(ui);
            return;
        }
        let needle =
            self.state.target.as_ref().is_some_and(desktop::needle_lab) && !self.state.demo;
        let practice =
            self.state.target.as_ref().is_some_and(desktop::block_lab) && !self.state.demo;
        // The request, confirmation and input must never scroll over each other.
        let pinned = self.awaiting_approval();
        let review = if pinned { review_height(ui) } else { 0. };
        let h = (ui.available_height() - 76. - review).max(36.);
        ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
        ScrollArea::vertical()
            .id_salt("tasks")
            .max_height(h)
            .min_scrolled_height(0.)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                self.desk_settings(ui, practice, needle);
                if !self.state.demo && self.state.target.as_ref().is_none_or(desktop::block_lab) {
                    self.motor_panel(ui);
                }
                if !self.state.demo && self.state.target.is_none() {
                    self.practice_launchers(ui);
                }
                if !self.state.busy && !self.state.demo {
                    if !self.state.status.is_empty() {
                        ui.label(text(&self.state.status, 13., MINT));
                    }
                    if self.state.target.is_some() {
                        self.drawing_controls(ui, practice, needle);
                    }
                }
                self.desk_result(ui, pinned);
            });
        if pinned {
            self.plan_controls(ui);
        }
        self.entry(ui);
    }

    fn desk_settings(&mut self, ui: &mut Ui, practice: bool, needle: bool) {
        ui.horizontal_wrapped(|ui| {
            for (on, label) in [(false, "Окно Windows"), (true, "Учебная почта")] {
                if key(ui, label, on == self.state.demo) && self.state.demo != on {
                    self.stop();
                    self.state.status.clear();
                    self.state.current.clear();
                    self.state.demo = on;
                }
            }
            if !needle && !practice {
                if !self.state.demo && !self.state.busy && !self.state.pending
                    && !self.awaiting_approval() && key(ui,"Копия файла",false)
                {
                    self.stop();
                    self.state.status.clear();
                    self.state.warning.clear();
                    self.copies.open=true;
                }
                if !self.state.demo && !self.state.busy && !self.state.pending
                    && !self.awaiting_approval() && key(ui, "Документ и письмо", false)
                {
                    self.copies.leave();
                    self.state.status.clear();
                    self.state.warning.clear();
                    self.letters.open = true;
                }
                ui.add_space(5.);
                if key(ui, "Outlook", !self.state.gmail) {
                    self.state.gmail = false;
                }
                if key(ui, "Gmail", self.state.gmail) {
                    self.state.gmail = true;
                }
            }
        });
        ui.add_space(3.);
        if self.state.demo {
            ui.label(text(
                "Изолированный пример с пятью письмами. Твой почтовый ящик не подключается.",
                13.,
                MUTE,
            ));
            ui.horizontal_wrapped(|ui| {
                for (l, q) in [
                    ("По дате", REQUEST),
                    ("По отправителю", "Отсортируй письма по отправителю"),
                    ("Непрочитанные", "Сначала покажи непрочитанные письма"),
                    ("Найти письмо", "Найди в почте «проект»"),
                ] {
                    if key(ui, l, false) {
                        self.ask(q, true);
                    }
                }
            });
        } else {
            card(PANEL, 12).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let chosen = self.state.target.as_ref().map(|t| t.app.clone()).unwrap_or_default();
                if chosen.is_empty() {
                    ui.label(title("Подключить одно окно", 17., INK));
                    ui.label(text(
                        "Открой нужное приложение, нажми F8 и вернись сюда. Дай задачу текстом или голосом. Перед каждым действием я покажу следующий шаг.",
                        14.,
                        MUTE,
                    ));
                }
                ui.horizontal_wrapped(|ui| {
                    if !chosen.is_empty() {
                        badge(ui, &chosen, MINT, TURQ);
                        if !self.state.busy && !self.state.pending && !self.awaiting_approval()
                            && key(ui, "Поток окна", false)
                        {
                            self.stop();
                            self.state.status.clear();
                            self.state.warning.clear();
                            self.feed.open = true;
                        }
                        if key(ui, "Отключить", false) {
                            self.stop();
                            self.state.target = None;
                            self.state.pix = false;
                        }
                    }
                    if ui.checkbox(&mut self.state.pix, "Разрешить снимки только выбранного окна").changed() && !self.state.pix {
                        self.stop();
                    }
                });
                if needle {
                    ui.label(text(
                        "F5 в упражнении вернёт первую страницу. Искать буду образец в верхней рамке.",
                        13.,
                        MUTE,
                    ));
                }
                ui.label(text("F8  Выбрать окно      F9  Стоп      F10  Подтвердить", 12., MINT));
            });
            ui.horizontal_wrapped(|ui| {
                if needle && (self.state.search.is_some() || self.state.busy) {
                    return;
                }
                let targets = if needle {
                    [
                        "Найди по образцу",
                        "Найди слово",
                        "Найди фразу",
                        "Найди рисунок",
                    ]
                } else if self.state.target.as_ref().is_some_and(desktop::block_lab) {
                    [
                        "Собери пазл",
                        "Разложи карточки",
                        "Собери пазл без образца",
                        "Перенеси блоки",
                    ]
                } else {
                    [
                        "Что в этом окне?",
                        "Открой блокнот",
                        "Нажми «Сохранить»",
                        "Продолжи",
                    ]
                };
                for q in targets {
                    if key(ui, q, false) {
                        self.ask(q, false);
                    }
                }
            });
        }
    }

    fn practice_launchers(&mut self, ui: &mut Ui) {
        #[cfg(windows)]
        if key(ui, "Зрительная память", false) {
            self.stop();
            self.state.target = None;
            self.state.pix = false;
            self.state.warning.clear();
            match std::env::current_exe().and_then(|exe| {
                std::process::Command::new(exe)
                    .arg("--practice-visual")
                    .spawn()
            }) {
                Ok(_) => {
                    self.state.status =
                        "В тренажёре нажми Enter для одного прохода. F9 остановит поиск.".into()
                }
                Err(e) => self.state.warning = format!("Тренажёр не открылся. {e}"),
            }
        }
        if self.root.join("ShiroBlocks.exe").is_file() {
            ui.horizontal_wrapped(|ui| {
                if key(ui, "Фотомозаика", false) {
                    self.practice_app("mosaic", "pictures");
                }
                if key(ui, "Карточки", false) {
                    self.practice_app("mosaic", "cards");
                }
            });
        }
        if self.root.join(cues::CHASE).is_file() {
            card(PANEL, 14).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(title("Маяки", 16., INK));
                ui.label(text(
                    "Ши́ро движется по арене и ищет цель по цвету и знаку. Меняй цель на ходу клавишами 1–6. Ввод остаётся внутри тренажёра.",
                    13.,
                    MUTE,
                ));
                if key(ui, "Открыть 3D-арену", false) {
                    self.chase_app();
                }
            });
        }
        if self.root.join(cues::PRISM).is_file() {
            card(PANEL, 14).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(title("Призма", 16., INK));
                ui.label(text(
                    "Сравни два заезда Ши́ро при 5 кадрах в секунду. F2 покажет удачный маршрут, F3 — пропуск ворот, F4 — сбой камеры. Пробел запускает заезд.",
                    13.,
                    MUTE,
                ));
                if key(ui, "Сравнить заезды", false) {
                    self.prism_app();
                }
            });
        }
        if self.root.join("ShiroNeedle.exe").is_file() {
            card(PANEL, 14).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(title("Иголка в стоге", 16., INK));
                ui.label(text(
                    "Открой задание, нажми в нём F8 и вернись сюда. Разреши снимки и выбери «Найди по образцу».",
                    13.,
                    MUTE,
                ));
                ui.horizontal_wrapped(|ui| {
                    for (label, kind) in [
                        ("Слово", "word"),
                        ("Выражение", "phrase"),
                        ("Рисунок", "visual"),
                        ("Без совпадения", "absent"),
                    ] {
                        if key(ui, label, false) {
                            self.practice_app("search", kind);
                        }
                    }
                });
            });
        }
    }

    fn desk_result(&mut self, ui: &mut Ui, pinned: bool) {
        let v = self.state.result.clone();
        if !self.state.current.is_empty() && v.is_object() {
            ui.add_space(3.);
            ui.label(title(&self.state.current, 16., INK));
        }
        let progress = if v["board"].is_object() {
            &v["board"]
        } else {
            &self.state.progress
        };
        if let Some(search) = &self.state.search {
            needle_progress(ui, &search.progress, search.active());
        } else if v["needle"].is_object() {
            needle_progress(ui, &v["needle"], false);
        } else if progress.is_object() {
            board_progress(ui, progress, self.state.series.is_some());
            if !self.state.hint.is_empty() {
                ui.label(text(&self.state.hint, 14., LILAC));
            }
        } else if self.state.busy {
            ui.label(text("Проверяю…", 15., MINT));
        }
        if let Some(steps) = v["steps"].as_array().filter(|v| !v.is_empty()) {
            card(PANEL, 14).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(title("План", 15., INK));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if v["demo"]["verified"] == true {
                            badge(ui, "Проверено", MINT, TURQ);
                        }
                        ui.add(Label::new(text(string(&v["info"]), 12., FAINT)).truncate());
                    });
                });
                for (n, s) in steps.iter().take(12).enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(title(
                            format!("{:02}", n + 1),
                            12.,
                            if v["demo"]["verified"] == true {
                                MINT
                            } else {
                                LILAC
                            },
                        ));
                        ui.add(Label::new(text(string(s), 13.5, INK)).wrap());
                    });
                }
            });
        }
        if v["demo"].is_object() {
            ui.columns(2, |cols| {
                for (n, k, label) in [(0, "before", "До"), (1, "after", "После")] {
                    card(if n == 0 { BAR } else { TURQ }, 14).show(&mut cols[n], |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(title(label, 14., if n == 0 { MUTE } else { MINT }));
                        if let Some(a) = v["demo"][k].as_array() {
                            for row in a {
                                ui.label(text(string(row).replace('●', "•"), 12.5, INK));
                            }
                        }
                    });
                }
            });
        }
        if v["status"] != "confirm" && !string(&v["text"]).is_empty() {
            ui.label(text(string(&v["text"]), 14., MUTE));
        }
        if !pinned {
            self.plan_controls(ui);
        }
        if !self.state.events.is_empty() {
            ui.add_space(5.);
            ui.label(title("Звуки за последние секунды", 14., INK));
            for line in &self.state.events {
                ui.label(text(line, 12., MUTE));
            }
        }
    }

    pub fn memory(&mut self, ui: &mut Ui) {
        let v = self.state.notes.clone();
        ScrollArea::vertical().auto_shrink([false,false]).id_salt("memscroll").show(ui,|ui|{
   ui.label(text("Заметки, навыки и подтверждённые исправления сохраняются отдельно от памяти разговоров.",13.,MUTE));
   ui.add_space(4.);
   ui.horizontal_wrapped(|ui|{
    for (k,label)in [("notes","Заметки"),("skills","Навыки"),("updates","Исправления")]{
     badge(ui,&format!("{}    {}",label,v["stats"][k].as_u64().unwrap_or(0)),MINT,TURQ);
    }
   });
   ui.add_space(5.);
   self.reply_panel(ui, &v);
   self.familiar_panel(ui);
   self.archive_panel(ui, &v);
   card(PANEL,14).show(ui,|ui|{
    ui.set_min_width(ui.available_width());
    ui.label(title("Запомнить",16.,INK));
    ui.horizontal(|ui|{
     let w=ui.available_width();
     ui.add_sized([w-138.,34.],TextEdit::singleline(&mut self.state.remember).hint_text("Например, встречаемся по пятницам в семь").char_limit(600));
     if primary(ui,"Сохранить")&&!self.state.remember.trim().is_empty(){
      self.command(json!({"cmd":"save","body":self.state.remember}));
     }
    });
   });
   self.teach_panel(ui, v["skills"].as_array().map_or(&[], Vec::as_slice));
   let last=string(&self.state.result["text"]);
   if !last.is_empty() && self.state.result["lesson_updated"] != true{ui.label(text(last,14.,MINT));}
   ui.add_space(5.);
   if let Some((typ,id))=self.state.forget.clone(){
    ui.horizontal_wrapped(|ui|{
     ui.label(text(format!("Удалить запись №{id}?"),14.,CORAL));
     if key(ui,"Удалить",false){self.command(json!({"cmd":"delete","type":typ,"key":id}));self.state.forget=None;}
     if key(ui,"Оставить",false){self.state.forget=None;}
    });
   }
   for (k,label,typ,field)in [("skills","Навыки","skill","name"),("notes","Заметки","note","body")]{
    ui.horizontal(|ui|{
     ui.label(title(label,16.,INK));
     if k=="notes"{
      if ui.add(TextEdit::singleline(&mut self.state.query).hint_text("Найти заметку").char_limit(120)).changed(){self.notes();}
     }
    });
    if let Some(rows)=v[k].as_array().filter(|a|!a.is_empty()){
     for item in rows{
      if k=="skills" {self.skill_row(ui,item);continue;}
      let id=item["id"].as_i64().unwrap_or(0);
      ui.horizontal_wrapped(|ui|{
       ui.label(text(format!("№{id}"),12.,MUTE));
       if ui.small_button("Удалить").clicked(){self.state.forget=Some((typ.into(),id));}
       let value=string(&item[field]);
       ui.label(text(value,14.,INK));
      });
     }
    }else{ui.label(text("Пока пусто",13.,FAINT));}
    ui.add_space(4.);
   }
  });
    }
}

fn board_progress(ui: &mut Ui, p: &Value, running: bool) {
    let total = p["total"].as_u64().unwrap_or(0);
    let done = p["placed"].as_u64().unwrap_or(0);
    let desc = match string(&p["kind"]) {
        "cards" => "Сортировка по форме и цвету",
        "jigsaw" => "Сборка по стыкам",
        _ => "Сборка по образцу",
    };
    card(PANEL, 15).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.label(title(desc, 17., INK));
            badge(
                ui,
                if running {
                    "В процессе"
                } else if total == done {
                    "Проверено"
                } else {
                    "План готов"
                },
                MINT,
                TURQ,
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(text(format!("На месте    {done} из {total}"), 15., INK));
            });
        });
        ui.add_space(3.);
        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 10.), Sense::hover());
        let dx = r.width() / total.max(1) as f32;
        for i in 0..total {
            let pos = r.left_top() + vec2(i as f32 * dx, 0.);
            ui.painter().rect_filled(
                Rect::from_min_size(pos, vec2(dx - 3., 8.)),
                3.,
                if i < done { MINT } else { EDGE },
            );
        }
        ui.label(text(
            format!(
                "Анализ кадра    {:.0} мс     •     Оценка совпадения    {:.2}",
                percent(&p["ms"]),
                percent(&p["score"])
            ),
            13.,
            MUTE,
        ));
        if running {
            ui.label(text(
                "Захват   •   Перенос   •   Сверка с новым снимком",
                14.,
                LILAC,
            ));
            ui.label(text("F9   Прервать серию", 13., MINT));
        }
    });
}

fn needle_progress(ui: &mut Ui, p: &Value, running: bool) {
    let page = p["page"].as_u64().unwrap_or(0);
    let total = p["pages"].as_u64().unwrap_or(1).max(1);
    let mode = match string(&p["kind"]) {
        "visual" => "Рисунок",
        "phrase" => "Выражение",
        _ => "Слово",
    };
    let status = match string(&p["reason"]) {
        "found" => "Совпадение подтверждено",
        "not_found" => "Нет совпадения",
        _ if running && p["step"] == "click" => "Проверяю выбор",
        _ if running => "Ищу",
        _ => "Жду F10",
    };
    card(PANEL, 13).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.label(title(
                format!("{mode}    ·    Страница {page} из {total}"),
                16.,
                INK,
            ));
            badge(ui, status, MINT, TURQ);
        });
        ui.add_space(3.);
        ui.add(
            egui::ProgressBar::new((page as f32 / total as f32).clamp(0., 1.))
                .desired_height(6.)
                .fill(MINT),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label(text(
                format!("Анализ кадра    {:.0} мс", percent(&p["ms"])),
                13.,
                MUTE,
            ));
            if p["step"] == "click" || p["found"] == true {
                ui.label(text(
                    format!("Оценка совпадения    {:.2}", percent(&p["score"])),
                    13.,
                    MUTE,
                ));
            }
            if running {
                ui.label(text("F9    Прервать поиск", 13., MINT));
            }
        });
    });
}

#[cfg(test)]
#[path = "../tests/layout/egui.rs"]
pub(crate) mod layout_tests;
#[cfg(test)]
#[path = "../tests/layout/phrases.rs"]
mod phrase_panel;

impl App {
    pub fn stop_camera(&mut self) {
        let cancel = self.camera.stop();
        self.camera.issue(self.worker.as_ref(), cancel);
    }

    fn local_ready(&self) -> bool {
        self.state.ready
            && self.worker.is_some()
            && !self.state.busy
            && !self.state.pending
            && !self.state.halt.stopped()
            && self.state.series.is_none()
            && self.state.search.is_none()
            && !matches!(string(&self.state.result["status"]), "confirm" | "choose")
            && !self.state.result["forget"].is_number()
    }
    pub fn camera_page(&mut self, ui: &mut Ui) {
        let packet = self.camera.ui(ui, self.local_ready());
        self.camera.issue(self.worker.as_ref(), packet);
    }
    fn send_work(&mut self, msg: Option<Value>) {
        if msg.is_some() && self.state.halt.stopped() {
            self.stop_work();
        } else {
            self.work.issue(self.worker.as_ref(), msg);
        }
    }
    pub fn stop_work(&mut self) {
        let packet = self.work.stop();
        self.work.issue(self.worker.as_ref(), packet);
    }
    pub fn work_tick(&mut self, ctx: &Context) {
        let minimized =
            self.page == Page::Deskwork && ctx.input(|i| i.viewport().minimized == Some(true));
        if minimized {
            self.stop_work();
        }
        if self.page == Page::Deskwork || self.work.in_progress() {
            self.work.update_practice(&self.root, &self.state.halt, ctx);
        }
        self.sheet_feedback(!minimized && ctx.input(|i| i.focused));
        if minimized {
            return;
        }
        let msg = self
            .work
            .tick(self.page == Page::Deskwork && self.local_ready());
        self.send_work(msg);
    }
    pub fn work_page(&mut self, ui: &mut Ui) {
        let was_armed = self.work.row_armed();
        self.work
            .receipt_inputs(self.state.target.as_ref(), self.camera.idle_for_window());
        let audio = (self.state.mic && self.state.input_ready && self.local_ready())
            .then(|| self.sound.generation.load(Acquire))
            .filter(|g| *g != 0);
        self.work
            .folder_audio(audio, self.state.closed_turn >= self.state.listening_turn);
        let packet = self.work.ui(ui, self.local_ready());
        let armed = self.work.row_armed();
        if was_armed != armed && self.engine.is_some() && audio.is_some() {
            self.send_audio(json!({"cmd":"support","generation":audio,"chat":false,"row":armed}));
        }
        self.send_work(packet);
    }
}
