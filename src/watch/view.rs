use super::*;
use crate::theme::*;
use egui::{
    vec2, Align2, ColorImage, Id, Pos2, Rect, ScrollArea, Sense, Stroke, StrokeKind, TextEdit,
    TextureOptions, Ui,
};
pub(super) const ROUTE: &str = "watch-route-draft";
pub(super) const SEARCH: &str = "watch-visible-label";

fn preview(image: &Frame) -> ColorImage {
    let (w, h) = image.rgb.dimensions();
    let step = w.max(h).div_ceil(1152) as usize;
    if step <= 1 {
        return ColorImage::from_rgb([w as usize, h as usize], image.rgb.as_raw());
    }
    let size = [(w as usize).div_ceil(step), (h as usize).div_ceil(step)];
    let mut dst = ColorImage::new(size, BG);
    for (target, source) in dst.pixels.chunks_exact_mut(size[0]).zip(
        image
            .rgb
            .as_raw()
            .chunks_exact(w as usize * 3)
            .step_by(step),
    ) {
        for (out, p) in target.iter_mut().zip(source.chunks_exact(3).step_by(step)) {
            *out = egui::Color32::from_rgb(p[0], p[1], p[2]);
        }
    }
    dst
}

impl Session {
    fn paint(&mut self, ui: &mut Ui, h: f32) {
        self.guide.visible = None;
        let manual = self.manual();
        let comparing = self.compares();
        ui.horizontal_wrapped(|ui| {
            badge(ui, "СМОТРЮ", MINT, TURQ);
            ui.label(title(format!("«{}»", self.goal), 15., INK));
            ui.label(text(
                format!("{}   ·   F9 для остановки", self.win.app),
                13.,
                MUTE,
            ));
        });
        let Some(img) = self.latest.as_ref() else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(text(
                    if self.guide.showing {
                        "Показываю фрагмент. Клик отключён до нового чтения."
                    } else {
                        "Получаю первый кадр…"
                    },
                    14.,
                    MUTE,
                ));
            });
            return;
        };
        let ready = img.at.elapsed() <= FRESH;
        let hit = if self.clicked.is_some() {
            ui.label(text("Сверяю окно и проверяю результат нажатия…", 14., MINT));
            None
        } else if self.painting.is_some() {
            let status = if self.waiting_for_paint() {
                "Жду, пока отрисуется список…"
            } else {
                "Список пуст или ещё не виден. Подсказки нет."
            };
            ui.label(text(status, 14., AMBER));
            None
        } else if !ready {
            ui.label(text("Жду свежий кадр. Нажатие отключено.", 14., AMBER));
            None
        } else if let Some(proof) = &self.evidence {
            match &proof.answer {
                Answer::Hint(bounds, kind, _) if self.sample.is_some() => {
                    ui.label(title(format!("{kind}   ·   только подсветка"), 15., AMBER));
                    Some(*bounds)
                }
                Answer::Hint(bounds, kind, score) => {
                    ui.label(title(
                        format!(
                            "{kind}   ·   оценка {:.0}%   ·   только подсветка",
                            score * 100.
                        ),
                        15.,
                        AMBER,
                    ));
                    Some(*bounds)
                }
                Answer::Found(hit) if manual => {
                    ui.label(text(
                        "Вижу кнопку. Открой файл вручную, F10 здесь отключён.",
                        14.,
                        AMBER,
                    ));
                    Some(hit.bounds)
                }
                Answer::Found(hit) => {
                    ui.label(title(
                        format!(
                            "Подпись найдена   ·   {:.0}%   ·   F10 нажмёт один раз",
                            hit.score * 100.
                        ),
                        15.,
                        MINT,
                    ));
                    Some(hit.bounds)
                }
                Answer::Blocked(note) => {
                    ui.label(text(*note, 14., AMBER));
                    None
                }
                Answer::Absent => {
                    ui.label(text(
                        if self.voice.is_some() {
                            "Подпись не найдена однозначно. Повтори или уточни название."
                        } else if self.review.is_some() {
                            "Повторная проверка не пройдена. Выдели строку вручную."
                        } else if self.form == Some(FormRole::Compare) {
                            "Не вижу всех полей в одной строке. Прокрути список вручную."
                        } else if self.form == Some(FormRole::Row) {
                            "Нет однозначной строки. Листай список вручную."
                        } else {
                            "Видимой цели пока нет. Продолжаю смотреть."
                        },
                        14.,
                        MUTE,
                    ));
                    None
                }
            }
        } else {
            ui.label(text(
                if let Some(v) = &self.voice {
                    v.status(self.pending.is_some())
                } else if let Some(current) = &self.sample {
                    current.note.unwrap_or(if current.learned() {
                        "Сравниваю значки…"
                    } else {
                        sample::DRAW
                    })
                } else if self.review.is_some() {
                    "Заново сверяю номер, дату и сумму. Дождись зелёной рамки."
                } else if self.form == Some(FormRole::Compare) {
                    "Сверяю все три значения в одной строке."
                } else if self.form == Some(FormRole::Row) {
                    "Сверяю значения в видимой части списка. Клик недоступен."
                } else if self.hint {
                    "Ищу по описанию. Клик недоступен."
                } else {
                    "Ищу полную подпись. Клик недоступен."
                },
                14.,
                MUTE,
            ));
            None
        };
        if hit.is_none() {
            if let Some(proof) = &mut self.evidence {
                proof.shown = None;
            }
        }
        let fps = self.frames as f32 / self.began.elapsed().as_secs_f32().max(0.25);
        let ocr = if let Some(proof) = &self.evidence {
            if self.sample.is_some() {
                format!("поиск {} мс", proof.ocr_ms)
            } else {
                format!("OCR {} мс   ·   ответ {} мс", proof.ocr_ms, proof.round_ms)
            }
        } else if let Some(req) = &self.pending {
            format!("запрос {} мс", req.sent.elapsed().as_millis())
        } else {
            "ожидание".into()
        };
        ui.label(text(
            format!(
                "{fps:.1} кадр/с   ·   захват {} мс   ·   {ocr}",
                img.capture_ms
            ),
            13.,
            MUTE,
        ));
        if self
            .texture
            .as_ref()
            .is_none_or(|(stamp, _)| *stamp != img.at)
        {
            let picture = preview(img);
            let options = TextureOptions::LINEAR;
            if let Some((stamp, texture)) = &mut self.texture {
                texture.set(picture, options);
                *stamp = img.at;
            } else {
                self.texture = Some((
                    img.at,
                    ui.ctx()
                        .load_texture("live-selected-window", picture, options),
                ));
            }
        }
        let size = vec2(img.rgb.width() as f32, img.rgb.height() as f32);
        let scale = (ui.available_width() / size.x).min((h - 175.).max(172.) / size.y);
        let sense = if self.sample.is_some() && self.clicked.is_none() && !self.guide.showing {
            Sense::drag()
        } else {
            Sense::hover()
        };
        let (outer, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), size.y * scale), sense);
        let area = Rect::from_center_size(outer.center(), size * scale);
        let Some((_, texture)) = &self.texture else {
            return;
        };
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, 8., PANEL);
        painter.image(
            texture.id(),
            area,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
            egui::Color32::WHITE,
        );
        if self
            .sample
            .as_mut()
            .is_some_and(|state| state.drag(&response, area, img))
        {
            self.sample_changed();
            ui.ctx().request_repaint();
            return;
        }
        if let Some([x, y, r, b]) = hit {
            let accent = if manual { AMBER } else { MINT };
            let region = Rect::from_min_max(
                area.min + vec2(x, y) * area.size(),
                area.min + vec2(r, b) * area.size(),
            );
            let visible = ui.clip_rect().contains_rect(region)
                && ui.clip_rect().contains_rect(outer.shrink(1.));
            let marked = region.expand(3.);
            painter.rect_stroke(marked, 3., Stroke::new(5_f32, BG), StrokeKind::Outside);
            painter.rect_stroke(marked, 3., Stroke::new(3_f32, accent), StrokeKind::Outside);
            if let Some(fields) = self.evidence.as_ref().and_then(|p| p.fields) {
                for [l, t, r, b] in fields {
                    let rect = Rect::from_min_max(
                        area.min + vec2(l, t) * area.size(),
                        area.min + vec2(r, b) * area.size(),
                    );
                    painter.rect_stroke(
                        rect.expand(1.),
                        2.,
                        Stroke::new(2_f32, accent),
                        StrokeKind::Outside,
                    );
                }
            }
            let center = region.center();
            let hint_width = if manual { 84. } else { 42. };
            let edge = hint_width * 0.5 + 3.;
            let hint = Rect::from_center_size(
                Pos2::new(
                    center.x.clamp(
                        outer.left() + edge,
                        (outer.right() - edge).max(outer.left() + edge),
                    ),
                    if region.top() > area.top() + 32. {
                        region.top() - 19.
                    } else {
                        region.bottom() + 19.
                    },
                ),
                vec2(hint_width, 21.),
            );
            painter.rect_filled(hint, 5., accent);
            painter.text(
                hint.center(),
                Align2::CENTER_CENTER,
                if self.compares() && manual {
                    "Сверка"
                } else if manual {
                    "Вручную"
                } else {
                    "F10"
                },
                font(13., true),
                BG,
            );
            if let Some(proof) = self.evidence.as_mut() {
                if visible {
                    self.guide.visible = Some(proof.returned);
                }
                if visible && (!manual || comparing) {
                    proof.shown.get_or_insert_with(Instant::now);
                } else {
                    proof.shown = None;
                }
            }
        }
        ui.label(text(
            format!(
                "{} × {}   ·   {} кадров   ·   {} запросов   ·   {} устарело",
                img.rgb.width(),
                img.rgb.height(),
                self.frames,
                self.queries,
                self.stale
            ),
            12.,
            MUTE,
        ));
    }
}

impl route::Route {
    fn editor(&mut self, ui: &mut Ui, note: &mut String, permit: &mut bool) {
        if self.len() == 0 {
            ui.label(title("Маршрут из 2–10 шагов", 16., INK));
            ui.label(text("По одной точной подписи в строке. Раздели варианты знаком «|» и выбери нужный до запуска.",14.,INK));
            if ui
                .add(
                    TextEdit::multiline(&mut self.text)
                        .id(Id::new(ROUTE))
                        .char_limit(route::MAX_TEXT)
                        .desired_width(f32::INFINITY)
                        .desired_rows(5)
                        .hint_text("Имя | Name\nРазмер | Size"),
                )
                .changed()
            {
                note.clear();
            }
            let mut append = None;
            let draft = self.text.trim();
            if !draft.is_empty() && draft.lines().count() < route::MAX_STEPS {
                ui.horizontal_wrapped(|ui| {
                    ui.label(text("Искать ту же подпись в другом окне", 13., MUTE));
                    for (i, line) in draft.lines().enumerate() {
                        if !line.trim().is_empty() && !line.trim().starts_with('@') {
                            let caption = format!("Из шага {}", i + 1);
                            if ui.button(caption).on_hover_text(line).clicked() {
                                append = Some(i);
                            }
                        }
                    }
                });
            }
            if let Some(i) = append {
                *note = self.append_transfer(i).err().unwrap_or_default();
                *permit = false;
            }
            if key(ui, "Проверить список", true) {
                *note = self.plan().err().unwrap_or_default();
                *permit = false;
            }
            return;
        }
        ui.label(title(self.progress(), 15., MINT));
        if self.complete() {
            ui.label(text(
                "Изменение кадра не гарантирует результат. Проверь приложение.",
                14.,
                INK,
            ));
            if key(ui, "Новый список", false) {
                *self = Self::default();
                note.clear();
            }
            return;
        }
        if self.needs_review {
            ui.label(title(
                format!(
                    "Шаг {}   ·   «{}»",
                    self.done() + 1,
                    self.goal().unwrap_or_default()
                ),
                16.,
                AMBER,
            ));
            ui.label(text(
                if self.goal().is_some_and(practice::open) {
                    "Открылся именно тот файл, который ты выбрал?"
                } else {
                    "Нажатие могло пройти. Уже видишь нужный результат?"
                },
                14.,
                INK,
            ));
            ui.horizontal_wrapped(|ui| {
                if key(ui, "Да, проверено вручную", true) {
                    self.review(true);
                    note.clear();
                }
                if key(ui, "Нет, оставить шаг", false) {
                    self.review(false);
                    note.clear();
                }
            });
            *permit = false;
            return;
        }
        if self
            .options(self.len() - 1)
            .iter()
            .any(|s| practice::open(s))
        {
            ui.label(text(
                if practice::available() {
                    "Учебное открытие. Только локальный TXT в Блокноте после проверки выбора."
                } else {
                    "Открытие файла покажу жёлтой рамкой. Нажми кнопку самостоятельно."
                },
                14.,
                AMBER,
            ));
        }
        for i in self.done()..self.len() {
            let mut chosen = self.selection(i);
            ui.horizontal_wrapped(|ui| {
                ui.label(title(
                    format!("{}.", i + 1),
                    14.,
                    if i == self.done() { MINT } else { MUTE },
                ));
                let choices = self.options(i);
                if let Some(source) = self.source(i) {
                    ui.label(text(
                        format!(
                            "В другом окне найти «{}» из шага {}",
                            self.label(i).unwrap_or_default(),
                            source + 1
                        ),
                        14.,
                        MINT,
                    ));
                } else if choices.len() == 1 {
                    ui.label(text(
                        &choices[0],
                        14.,
                        if i == self.done() { INK } else { MUTE },
                    ));
                } else {
                    for (n, name) in choices.iter().enumerate() {
                        ui.selectable_value(&mut chosen, n, name);
                    }
                }
            });
            if self.select(i, chosen) {
                *permit = false;
            }
        }
        if key(ui, "Изменить список и начать заново", false) {
            self.edit();
            note.clear();
            *permit = false;
        }
    }
}

impl Watch {
    fn single_query(&mut self, ui: &mut Ui) {
        let previous = (self.hint, self.form, self.by_sample, self.by_voice);
        ui.horizontal_wrapped(|ui| {
            if ui.selectable_label(!self.hint, "Точная надпись").clicked() {
                self.by_sample = false;
                self.by_voice = false;
                self.hint = false;
                self.form = None;
            }
            if ui
                .selectable_label(
                    self.hint && self.form.is_none() && !self.by_sample && !self.by_voice,
                    "По описанию",
                )
                .clicked()
            {
                self.hint = true;
                self.by_sample = false;
                self.by_voice = false;
                self.form = None;
            }
            if ui
                .selectable_label(self.form.is_some(), "На форме")
                .clicked()
            {
                self.hint = true;
                self.by_sample = false;
                self.by_voice = false;
                self.form.get_or_insert(FormRole::Amount);
            }
            if ui.selectable_label(self.by_sample, sample::NAME).clicked() {
                self.hint = true;
                self.form = None;
                self.by_sample = true;
                self.by_voice = false;
            }
            if ui.selectable_label(self.by_voice, "Голосом").clicked() {
                self.hint = true;
                self.form = None;
                self.by_sample = false;
                self.by_voice = true;
            }
        });
        if self.by_voice {
            if !previous.3 {
                self.query.clear();
                self.permit = false;
                self.note.clear();
                self.forget = true;
            }
            ui.label(text("Скажи «покажи» и надпись на русском. Например, «покажи настройки». Затем можно сказать «приблизь». Клики отключены.", 14., INK));
            if !self.mic_ready {
                ui.label(text("Включи микрофон и выключи захват звука Windows.", 14., AMBER));
                self.permit = false;
            }
            return;
        }
        if self.by_sample {
            if !previous.2 {
                self.query.clear();
                self.permit = false;
                self.note.clear();
                self.forget = true;
            }
            ui.label(text("Обведи значок на кадре. Найду его после прокрутки или перестановки. Пример забуду при остановке.",14.,INK));
            return;
        }
        let example = if let Some(mut role) = self.form {
            ui.horizontal_wrapped(|ui| {
                for option in FormRole::ALL {
                    ui.selectable_value(&mut role, option, option.item());
                }
            });
            self.form = Some(role);
            ui.label(text(
                if role == FormRole::Amount {
                    "Введи сумму с копейками. Укажи валюту, если она видна рядом."
                } else if role == FormRole::Compare {
                    "Укажи документ с номером, дату и сумму через |. Новый F8 сохранит значения и выключит доступ к кадрам."
                } else if role == FormRole::Row {
                    "Слово и номер. Если видны столбцы «Документ», «Номер», «Папка», добавь номер папки через |. Листай вручную."
                } else {
                    "Введи полную надпись. Подсвечу совпадение выбранного типа."
                },
                14.,
                INK,
            ));
            role.example()
        } else if self.hint {
            ui.label(text(
                "Опиши поле, подпись или значок. Подсвечу вероятное место в окне.",
                14.,
                INK,
            ));
            "Например, значок настроек"
        } else {
            ui.label(text(
                "Введи точную надпись на кнопке. Буду искать её на свежих кадрах выбранного окна.",
                14.,
                INK,
            ));
            "Например, Каталог"
        };
        if previous != (self.hint, self.form, self.by_sample, self.by_voice) {
            if previous.1 == Some(FormRole::Compare) {
                self.query.clear();
                self.forget = true;
            }
            self.permit = false;
            self.note.clear();
        }
        if ui
            .add(
                TextEdit::singleline(&mut self.query)
                    .id(Id::new(SEARCH))
                    .char_limit(96)
                    .desired_width(f32::INFINITY)
                    .hint_text(example),
            )
            .changed()
        {
            self.permit = false;
        }
        if !self.query.trim().is_empty()
            && self.form.is_some_and(|role| !role.valid(self.query.trim()))
        {
            ui.label(text(format!("Проверь запрос. {example}"), 13., AMBER));
        }
    }
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        target: Option<&Target>,
        ready: bool,
        worker: Option<&Worker>,
    ) {
        if target.is_none() && self.route.is_none() {
            self.close(worker);
            return;
        }
        let (mut back, mut go, mut stop, mut switch, mut pause) =
            (false, false, false, false, false);
        let height = ui.available_height();
        let routed = self.route.is_some();
        ScrollArea::vertical().id_salt(("watch-screen",routed,self.active())).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                back=key(ui,"К действиям",false);
                ui.label(title("Поток окна",18.,INK));
                if self.active() {
                    if self.form==Some(FormRole::Compare) {
                        pause=ui.add_enabled_ui(self.session.as_ref().is_none_or(|s|s.clicked.is_none()),|ui|key(ui,"В другое окно",false)).inner;
                    } else if routed {
                        pause=ui.add_enabled_ui(self.session.as_ref().is_none_or(|s|s.clicked.is_none()),|ui|key(ui,"Пауза",false)).inner;
                    }
                    stop=key(ui,"Стоп   F9",true);
                } else {
                    switch=key(ui,if routed{"Одна подпись"}else{"Маршрут"},false);
                }
            });
            if !self.note.is_empty() {ui.label(text(&self.note,14.,AMBER));}
            if self.session.is_some(){self.guide_controls(ui);}
            if let Some(s)=&mut self.session {
                if s.sample.as_ref().is_some_and(|e|e.learned()){
                    ui.horizontal_wrapped(|ui|{
                        if key(ui,"Забыть образец",false){s.clear_sample();}
                        ui.label(text("Обведи другой значок, чтобы сменить цель. F10 отключён.",13.,MUTE));
                    });
                }
                if let Some(r)=&self.route {
                    ui.label(text(r.progress(),14.,MINT));
                    if s.manual(){
                        ui.label(text("Только подсветка. Проверь выбранный документ и продолжи вручную.",13.,AMBER));
                    } else if s.selected.is_some() {
                        ui.label(text("Учебный TXT. Проверь имя файла в Блокноте перед отдельным F10.",13.,AMBER));
                    } else if let Some(source) = r.source(r.done()) {
                        ui.label(text(format!("Подпись из шага {}. Проверь новую рамку и нажми F10.", source + 1), 13., MUTE));
                    } else if s.rechecked {
                        ui.label(text("Кадр изменился, клика не было. Проверь новую рамку и нажми F10.",13.,AMBER));
                    } else {
                        ui.label(text("F10 на каждый шаг. Прокручивай вручную. Для другого окна нажми F8.",13.,MUTE));
                    }
                } else if s.compares() {
                    if s.rechecked {
                        ui.label(text("Кадр изменился. Нажатие отменено, снова проверяю все три значения.",13.,AMBER));
                    }
                    if s.review.is_some() {
                        ui.label(text("Только в списке Windows. F10 нажмёт по номеру один раз. Проверь все три поля.",14.,MINT));
                    } else {
                        ui.horizontal_wrapped(|ui|{
                            if ui.add_enabled_ui(s.can_choose_row(),|ui|key(ui,"Проверить для выбора",false)).inner {
                                s.choose_row(&mut self.stream);
                                self.note.clear();
                            }
                            ui.label(text("Для следующей сверки нажми «В другое окно», затем F8.",13.,MUTE));
                        });
                    }
                } else if s.rechecked && s.clicked.is_none() {
                    ui.label(text("Кадр изменился. Клика не было. Проверь новую рамку перед F10.",13.,AMBER));
                }
                s.paint(ui,height-38.-if routed||s.compares()||s.sample.is_some(){62.}else if s.rechecked{22.}else{0.});
                return;
            }
            card(PANEL,12).show(ui,|ui| {
                ui.set_min_width(ui.available_width());
                let reviewing = self.route.as_ref().is_some_and(|r| r.complete() || r.needs_review);
                if !reviewing {
                    if let Some(target)=target {
                        ui.label(title(format!("Выбрано    ·    {}",target.app),16.,INK));
                    } else {
                        ui.label(title("Выбери окно по F8. Просмотр выключен.",16.,AMBER));
                    }
                }
                if let Some(r)=&mut self.route {
                    r.editor(ui,&mut self.note,&mut self.permit);
                    if r.source(r.done()).is_none() { self.chosen_for_step = None; }
                    if r.goal().is_none()||r.needs_review||target.is_none() {return;}
                    if r.source(r.done()).is_some() {
                        let win = target.unwrap();
                        if self.awaiting_selection(win) {
                            self.permit = false;
                            ui.label(text("Нажми F8 в нужном окне. Предыдущий доступ завершён.",14.,AMBER));
                            return;
                        }
                        ui.label(text("Только выбранное окно, до следующего перехода или остановки. Клик требует F10.",13.,MUTE));
                        if ui.add_enabled_ui(ready, |ui| primary(ui,"Разрешить кадры и найти подпись")).inner {
                            self.permit = true;
                            go = true;
                        }
                        if !ready {ui.label(text("Жду готовности локального движка.",13.,AMBER));}
                        return;
                    }
                } else {
                    self.single_query(ui);
                }
                ui.checkbox(&mut self.permit,if routed {
                    "Разрешить кадры этого окна до конца маршрута или остановки"
                }else{"Разрешить кадры этого окна на один просмотр"});
                ui.label(text("Кадры обрабатываются локально. Изображение не сохраняется. F9 остановит поток.",13.,MUTE));
                ui.add_enabled_ui((ready || self.by_sample) && self.permit && (routed || self.by_sample || (self.by_voice && self.mic_ready) || (!self.by_voice && self.form.map_or_else(||frame::valid_query(self.query.trim()), |role| role.valid(self.query.trim())))),|ui| {
                    go=primary(ui,if self.by_voice {"Начать голосовой поиск"} else {"Начать просмотр"});
                });
                if !ready && !self.by_sample {ui.label(text("Жду готовности локального движка.",13.,AMBER));}
                else if self.init.pending && !self.by_sample {ui.label(text("Готовлю модели. Кадры окна пока не нужны.",13.,MUTE));}
            });
            if self.route.as_ref().is_some_and(|r| r.complete() || r.needs_review) {
                return;
            }
            card(TURQ,10).show(ui,|ui| {
                ui.set_min_width(ui.available_width());
                ui.label(title(if self.form==Some(FormRole::Compare){"Сверка по трём значениям"}else if self.hint{"Только подсветка"}else{"Как подтвердить"},15.,MINT));
                ui.label(text(if self.form==Some(FormRole::Compare){
                    "Сначала подсвечу три поля. Для выбора строки в обычном списке Windows нажми «Проверить для выбора». Один клик возможен только после повторной сверки и F10."
                }else if self.hint {
                    "Янтарная рамка показывает подсказку. Проверь её и нажми в самом приложении вручную. F10 здесь отключён."
                }else if routed{
                    "Проверь зелёную рамку. Одно нажатие F10 разрешает один клик. После видимого изменения я найду следующую подпись. F9 очистит список."
                }else{"Поставь окна рядом. Проверь зелёную рамку и нажми F10. Широ заново сверит видимую цель, нажмёт один раз и остановится."},14.,INK));
                ui.label(text("Для другой программы нажми F8 в её окне. Не открывай в потоке приватные данные.",13.,MUTE));
            });
        });
        if back || ((routed || self.form == Some(FormRole::Compare)) && stop) {
            self.close(worker);
        } else if pause && self.form == Some(FormRole::Compare) {
            self.finish(
                worker,
                "Поток остановлен, значения сохранены. В нужном окне нажми F8.",
            );
        } else if stop || pause {
            self.finish(worker, "Поток остановлен.");
        } else if switch {
            self.by_sample = false;
            self.by_voice = false;
            self.hint = false;
            self.form = None;
            self.chosen_for_step = None;
            self.permit = false;
            self.query.clear();
            self.note.clear();
            self.forget = true;
            self.route = (!routed).then(route::Route::default);
        } else if go && self.permit && (ready || self.by_sample) {
            if let Some(win) = target {
                self.begin(win.clone(), ui.ctx());
            }
        }
    }
}
