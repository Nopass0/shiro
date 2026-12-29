use super::{Camera, Image, Point, Shot, Size, INTERVALS};
use crate::theme::*;
use egui::*;
use serde_json::Value;
use std::time::{Duration, Instant};

pub(super) fn fit(area: Rect, image: &Image) -> Rect {
    let size = vec2(image.w as f32, image.h as f32);
    Rect::from_center_size(
        area.center(),
        size * (area.width() / size.x).min(area.height() / size.y),
    )
}

fn point(area: Rect, cursor: Pos2) -> Option<Point> {
    if !area.contains(cursor) || !area.is_positive() {
        return None;
    }
    let delta = (cursor - area.min) / area.size();
    Some([delta.x.clamp(0., 1.), delta.y.clamp(0., 1.)])
}
fn screen(area: Rect, [x, y]: Point) -> Pos2 {
    area.min + vec2(x, y) * area.size()
}

fn upload(src: &Image, full: bool) -> ColorImage {
    if full || (src.w <= 960 && src.h <= 960 && src.w * src.h <= 960 * 540) {
        return ColorImage::from_rgb([src.w, src.h], &src.rgb);
    }
    // Only the preview is reduced. OCR, the frozen frame and the loupe
    // always use the camera's full pixels.
    let mut dst = ColorImage::new([src.w.div_ceil(2), src.h.div_ceil(2)], Color32::BLACK);
    for (out, row) in dst
        .pixels
        .chunks_mut(dst.size[0])
        .zip(src.rgb.chunks(src.w * 3).step_by(2))
    {
        for (pixel, rgb) in out.iter_mut().zip(row.chunks_exact(3).step_by(2)) {
            *pixel = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
        }
    }
    dst
}

fn loupe(p: &Painter, area: Rect, cursor: Pos2, texture: &TextureHandle, pos: Point) {
    let span = area.height().min(area.width()).min(120.);
    if span < 45. {
        return;
    }
    let size = Vec2::splat(span);
    let left = if cursor.x < area.center().x {
        area.right() - span - 4.
    } else {
        area.left() + 4.
    };
    let r = Rect::from_min_size(pos2(left, area.top() + 4.), size);
    let tex = texture.size_vec2();
    let window = (size / tex / 3.).min(Vec2::splat(1.));
    let origin = (vec2(pos[0], pos[1]) - window * 0.5).clamp(Vec2::ZERO, Vec2::splat(1.) - window);
    p.image(
        texture.id(),
        r,
        Rect::from_min_size(origin.to_pos2(), window),
        Color32::WHITE,
    );
    p.rect_stroke(r, 0., Stroke::new(2_f32, MINT), StrokeKind::Inside);
    let cross = r.min + (vec2(pos[0], pos[1]) - origin) / window * r.size();
    for dir in [vec2(8., 0.), vec2(0., 8.)] {
        p.line_segment([cross - dir, cross + dir], Stroke::new(2.5_f32, BG));
        p.line_segment([cross - dir, cross + dir], Stroke::new(1_f32, MINT));
    }
}

impl Shot {
    fn preview(&mut self, ui: &mut Ui, height: f32) {
        let (area, response) =
            ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click());
        let p = ui.painter_at(area);
        p.rect_filled(area, 12., rgb(7, 12, 22));
        let Some(image) = self.displayed().cloned() else {
            p.text(
                area.center(),
                Align2::CENTER_CENTER,
                "Жду кадр…",
                font(16., true),
                MUTE,
            );
            return;
        };
        let frozen = self.still.is_some();
        let id = (image.at, frozen);
        if self.uploaded != Some(id) {
            let pixels = upload(&image, frozen);
            if let Some(tex) = &mut self.texture {
                tex.set(pixels, TextureOptions::LINEAR);
            } else {
                self.texture = Some(ui.ctx().load_texture(
                    "local-camera",
                    pixels,
                    TextureOptions::LINEAR,
                ));
            }
            self.uploaded = Some(id);
        }
        let Some(tex) = &self.texture else { return };
        let r = fit(area.shrink(3.), &image);
        p.image(
            tex.id(),
            r,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color32::WHITE,
        );

        let editable = frozen && self.marking && self.pending.is_none() && !self.repeat;
        if editable {
            if response.secondary_clicked() {
                self.calibrated = None;
                self.pts.pop();
                self.scene = None;
            }
            if self.pts.len() < 4 {
                if let Some(cursor) = response.hover_pos().filter(|pos| r.contains(*pos)) {
                    ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
                    if response.clicked() {
                        if let Some(pos) = point(r, cursor) {
                            self.pts.push(pos);
                            self.scene = None;
                        }
                    }
                }
            }
        }
        let q = self.scene.as_ref().and_then(|s| s.quad);
        let corners = if self.marking {
            self.pts.as_slice()
        } else {
            q.as_ref().map_or(&[][..], |q| q.as_slice())
        };
        let color = if self.marking && corners.len() == 4 && !self.marked() {
            CORAL
        } else {
            MINT
        };
        let line = |a, b| {
            let ends = [screen(r, a), screen(r, b)];
            p.line_segment(ends, Stroke::new(4_f32, BG));
            p.line_segment(ends, Stroke::new(2_f32, color));
        };
        for pair in corners.windows(2) {
            line(pair[0], pair[1]);
        }
        if corners.len() == 4 {
            line(corners[3], corners[0]);
        }
        for (i, &xy) in corners.iter().enumerate() {
            let pos = screen(r, xy);
            p.circle_filled(pos, 5., color);
            p.circle_stroke(pos, 5., Stroke::new(1.5_f32, BG));
            if self.marking {
                let label = (pos + vec2(12., -12.))
                    .clamp(area.min + Vec2::splat(10.), area.max - Vec2::splat(10.));
                p.circle_filled(label, 9., BG);
                p.text(
                    label,
                    Align2::CENTER_CENTER,
                    (i + 1).to_string(),
                    font(12., true),
                    color,
                );
            }
        }
        if let Some(scene) = &self.scene {
            for (idx, mark) in scene.marks.iter().enumerate() {
                if let Some([a, b, c, d]) = mark.bbox {
                    let region = Rect::from_min_max(screen(r, [a, b]), screen(r, [c, d]));
                    p.rect_stroke(region, 2., Stroke::new(2_f32, AMBER), StrokeKind::Outside);
                    let label = (region.min + vec2(7., -9.))
                        .clamp(area.min + Vec2::splat(10.), area.max - Vec2::splat(10.));
                    p.circle_filled(label, 9., AMBER);
                    p.text(
                        label,
                        Align2::CENTER_CENTER,
                        (idx + 1).to_string(),
                        font(11., true),
                        BG,
                    );
                }
            }
        }
        if frozen {
            if let Some(cursor) = response.hover_pos() {
                if let Some(xy) = point(r, cursor) {
                    loupe(&p, area.shrink(2.), cursor, tex, xy);
                }
            }
        }
    }

    fn corners(&mut self, ui: &mut Ui, ready: bool) -> bool {
        let mut markers = false;
        let available = self.displayed().is_some() && self.pending.is_none() && !self.repeat;
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(available, |ui| {
                if !self.marking
                    && ui
                        .checkbox(&mut self.whole_frame, "По всему кадру")
                        .on_hover_text(
                            "Искать одну надпись на снимке, даже если монитор виден не целиком. При сомнении проверь выделение вручную.",
                        )
                        .changed()
                {
                    self.scene = None;
                }
                if !self.whole_frame {
                    if key(ui, "Указать углы", self.marking) {
                        self.select()
                    }
                    markers = ui
                        .add_enabled_ui(ready, |ui| key(ui, "По меткам", self.calibrated.is_some()))
                        .inner;
                }
                if self.marking {
                    if !self.pts.is_empty() && key(ui, "Назад", false) {
                        self.still = self.displayed().cloned();
                        self.calibrated = None;
                        self.pts.pop();
                        self.scene = None;
                    }
                    if key(ui, "Авто", false) {
                        self.clear_corners();
                    }
                }
                if self.still.is_some() && key(ui, "К эфиру", false) {
                    self.resume();
                }
            });
            if self.marking {
                let step = match self.pts.len() {
                    0 => "1/4  Верхний левый",
                    1 => "2/4  Верхний правый",
                    2 => "3/4  Нижний правый",
                    3 => "4/4  Нижний левый",
                    _ if self.calibrated.is_some() => "Метки проверены",
                    _ if self.marked() => "Область выбрана",
                    _ => "Проверь порядок углов",
                };
                ui.label(title(step, 12., if self.marked() { MINT } else { AMBER }));
            } else if self.whole_frame {
                ui.label(text("Ищу одну надпись без привязки к экрану.", 12., MUTE));
            } else {
                ui.label(text("Границы определю автоматически.", 12., MUTE));
            }
        });
        markers
    }
}

impl Camera {
    fn marker_controls(&mut self, ui: &mut Ui, ready: bool) -> bool {
        if self.calibration.painting() {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(text("Жду кадр с метками…  Esc — отмена", 14., MUTE));
                if key(ui, "Прервать", false) {
                    self.calibration.cancel();
                }
            });
            ui.ctx().request_repaint_after(Duration::from_millis(60));
            return true;
        }
        if self.calibration.options.is_empty() {
            return false;
        }
        let mut start = false;
        let mut cancel = false;
        ui.horizontal_wrapped(|ui| {
            let i = self.calibration.selected;
            ComboBox::from_id_salt("camera-monitor")
                .width(279.)
                .selected_text(self.calibration.options[i].name(i))
                .show_ui(ui, |ui| {
                    for (index, screen) in self.calibration.options.iter().enumerate() {
                        ui.selectable_value(
                            &mut self.calibration.selected,
                            index,
                            screen.name(index),
                        );
                    }
                });
            start = ui
                .add_enabled_ui(ready, |ui| primary(ui, "Показать метки"))
                .inner;
            cancel = key(ui, "Отмена", false);
        });
        ui.label(text("На выбранном мониторе на 1–4 секунды появится белый фон с четырьмя метками. Направь камеру на весь экран. Esc — отмена.", 13., MUTE));
        if cancel {
            self.calibration.cancel();
        } else if start {
            self.show_markers();
        }
        true
    }
    fn controls(&mut self, ui: &mut Ui) {
        let scanning = self.thread.is_some();
        let found = !self.devices.is_empty();
        let selected = self
            .devices
            .get(self.selected)
            .map(|d| d.label.as_str())
            .unwrap_or("Выбери устройство");
        let mut search = false;
        let mut start = false;
        ui.add_enabled_ui(!scanning, |ui| {
            ui.horizontal(|ui| {
                ui.add_enabled_ui(found, |ui| {
                    ComboBox::from_id_salt("cam-device")
                        .width((ui.available_width() - 166.).max(116.))
                        .selected_text(selected)
                        .truncate()
                        .show_ui(ui, |ui| {
                            for (i, device) in self.devices.iter().enumerate() {
                                ui.selectable_value(&mut self.selected, i, &device.label);
                            }
                        });
                });
                search = if found {
                    key(ui, "Обновить", false)
                } else {
                    primary(ui, "Найти камеры")
                };
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(text("Размер", 13., MUTE));
                ComboBox::from_id_salt("cam-res")
                    .width(110.)
                    .selected_text(if self.mode.size == Size::Full {
                        "До 1080p"
                    } else {
                        "До 720p"
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.mode.size, Size::Full, "До 1080p");
                        ui.selectable_value(&mut self.mode.size, Size::Hd, "До 720p");
                    });
                ui.add_space(8.);
                ui.label(text("Поворот", 13., MUTE));
                ComboBox::from_id_salt("cam-rotation")
                    .width(90.)
                    .selected_text(
                        self.mode
                            .turn
                            .map(|x| format!("{x}°"))
                            .unwrap_or_else(|| "Авто".into()),
                    )
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.mode.turn, None, "Авто");
                        for x in [0, 90, 180, 270] {
                            ui.selectable_value(&mut self.mode.turn, Some(x), format!("{x}°"));
                        }
                    });
                ui.add_space(8.);
                start = ui
                    .add_enabled_ui(found, |ui| primary(ui, "Включить камеру"))
                    .inner;
            });
        });
        if search || start {
            self.start(ui.ctx(), search)
        }
        let loading = self.thread.as_ref().is_some_and(|j| !j.feed.stopped());
        let title_text = if loading {
            if self.active() {
                "Подключаю камеру…"
            } else {
                "Ищу доступные камеры…"
            }
        } else if scanning {
            "Останавливаю камеру…"
        } else {
            "Камера выключена"
        };
        let h = (ui.available_height() - 117.).max(114.);
        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::hover());
        let p = ui.painter_at(r);
        p.rect_filled(r, 16., PANEL);
        let center = r.center() - vec2(0., 24.);
        p.circle_filled(center, 33., TURQ);
        p.circle_stroke(center, 24., Stroke::new(1.25_f32, MINT.gamma_multiply(0.5)));
        icon(&p, center, 9, MINT);
        p.text(
            center + vec2(0., 58.),
            Align2::CENTER_CENTER,
            title_text,
            font(18., true),
            INK,
        );
        if !self.note.is_empty() {
            ui.label(text(&self.note, 13., AMBER));
        }
        ui.label(text(
            "Сними монитор целиком. Если экран под углом, укажи его четыре угла на кадре.",
            14.,
            INK,
        ));
        ui.label(text("До нажатия «Включить камеру» съёмка не ведётся. Кадр обрабатывается на ПК. F9, сворачивание или уход со страницы остановят съёмку.",13.,MUTE));
    }

    fn live_header(&self, ui: &mut Ui) -> bool {
        let mut stop = false;
        ui.horizontal(|ui| {
            badge(ui, "●  Камера включена", CORAL, rgb(65, 34, 48));
            let info = self
                .shot
                .displayed()
                .map(|image| {
                    if self.shot.still.is_some() {
                        format!("{} × {}   ·   Стоп-кадр", image.w, image.h)
                    } else if image.at.elapsed() > Duration::from_secs(2) {
                        "Жду свежий кадр…".into()
                    } else {
                        format!(
                            "{} × {}   ·   {:.0} кадр/с",
                            image.w, image.h, self.shot.fps
                        )
                    }
                })
                .unwrap_or_else(|| "Подключение…".into());
            ui.label(text(info, 13., INK));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                stop = ui
                    .add(
                        Button::new(title("Выключить    F9", 13., CORAL))
                            .fill(rgb(65, 34, 48))
                            .corner_radius(9),
                    )
                    .clicked();
                if let Some(d) = self.devices.get(self.selected) {
                    ui.add(Label::new(text(&d.label, 12., MUTE)).truncate());
                }
            });
        });
        stop
    }

    fn analysis(&mut self, ui: &mut Ui, ready: bool) -> Option<Value> {
        let mut ask = false;
        let mut cancel = false;
        let mut period_changed = false;
        let s = &mut self.shot;
        let possible = ready && s.displayed().is_some();
        let pending = s.pending.is_some();
        let had_repeat = s.repeat;
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 338.).max(120.);
            let edit = TextEdit::singleline(&mut s.target)
                .id(Id::new(super::SEARCH))
                .char_limit(if s.whole_frame { 72 } else { 128 })
                .desired_width(w)
                .hint_text("Какую подпись найти?");
            if ui.add_enabled(!pending && !s.repeat, edit).changed() {
                s.scene = None;
            }
            if pending {
                cancel = key(ui, "Прервать", false);
            } else {
                ask = ui
                    .add_enabled_ui(possible && s.can_search(), |ui| primary(ui, "Рассмотреть"))
                    .inner;
            }
            ui.add_enabled(
                possible && s.marked() && !s.whole_frame && !pending || s.repeat,
                Checkbox::new(&mut s.repeat, "Повтор"),
            )
            .on_hover_text(
                "С подписью ищу одно точное совпадение. Без неё читаю весь экран. При смене окна повтор остановится.",
            );
            ComboBox::from_id_salt("cam-interval")
                .width(78.)
                .selected_text(format!("{} с", INTERVALS[self.period]))
                .show_ui(ui, |ui| {
                    for (i, n) in INTERVALS.into_iter().enumerate() {
                        period_changed |= ui
                            .selectable_value(&mut self.period, i, format!("{n} с"))
                            .changed();
                    }
                });
        });
        let focused = ui.input(|i| i.focused);
        if cancel || (had_repeat && (!s.repeat || !focused)) {
            self.note = if !focused {
                "Повтор выключен при смене окна."
            } else if pending {
                "Анализ остановлен."
            } else {
                ""
            }
            .into();
            return self.cancel();
        }
        if s.repeat && (period_changed || !had_repeat) {
            self.schedule();
        }
        if ask && focused {
            return self.request(false);
        }
        let s = &self.shot;
        if s.repeat && ready && focused && !pending && s.due.is_some_and(|at| at <= Instant::now())
        {
            return self.request(true);
        }
        None
    }

    fn results(&self, ui: &mut Ui, ready: bool) {
        card(PANEL,10).show(ui,|ui| {
            ui.set_min_width(ui.available_width());
            let h = ui.available_height().max(35.);
            ScrollArea::vertical().id_salt("camera-observations")
                .max_height(h).min_scrolled_height(0.).auto_shrink([false,false])
                .show(ui,|ui| {
                    if !self.note.is_empty() {
                        ui.label(text(&self.note,13.,AMBER));
                    } else if self.shot.pending.is_some() {
                        ui.label(title("Читаю экран на этом компьютере…",14.,MINT));
                    } else if let Some(scene) = &self.shot.scene {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(title("На кадре",14.,MINT));
                            if let Some(ms)=scene.ms {ui.label(text(format!("{ms} мс"),12.,MUTE));}
                            if self.shot.repeat {ui.label(text("Повтор включён",12.,AMBER));}
                        });
                        if !scene.description.is_empty() {ui.label(text(&scene.description,14.,INK));}
                        for (i,m) in scene.marks.iter().enumerate() {
                            let score = m.confidence.map(|n|format!("   ·   {:.0}%",100.*n)).unwrap_or_default();
                            ui.label(text(format!("{}   {}{score}",i+1,m.label),13.,AMBER));
                        }
                        if !scene.ocr.is_empty() {
                            ui.label(title("Текст на экране",13.,MUTE));
                            ui.label(text(&scene.ocr,14.,INK));
                        }
                    } else if !ready {
                        ui.label(text("Предпросмотр работает без анализа. Для распознавания нужен свободный локальный движок.",13.,MUTE));
                    } else if self.shot.whole_frame {
                        ui.label(text("Введи от 3 до 48 букв или цифр и нажми «Рассмотреть». Пробелы и знаки тоже допустимы. Получится одна подсказка на стоп-кадре.",13.,MUTE));
                        ui.label(text("Если видишь несколько копий или неясную надпись, проверь её лупой. Нажатий и передачи в чат нет.",12.,MUTE));
                    } else if self.shot.marking && !self.shot.marked() {
                        ui.label(text("Нажимай на углы по часовой стрелке. Лупа показывает исходные пиксели. Правый щелчок отменяет последнюю точку.",13.,MUTE));
                    } else {
                        ui.label(text("«Рассмотреть» отправит один кадр локальному движку. Для поиска мелкого текста можно ввести слово или фразу.",13.,MUTE));
                        ui.label(text("Распознанный текст остаётся на этой странице. Нажатия на мониторе не выполняются.",12.,MUTE));
                    }
                });
        });
    }

    pub(crate) fn ui(&mut self, ui: &mut Ui, ready: bool) -> Option<Value> {
        if !self.active() {
            self.controls(ui);
            return None;
        }
        if self.live_header(ui) {
            return self.stop();
        }
        let h =
            (ui.available_height() - 218.).clamp(140., ui.available_width().max(155.) * 0.88 + 8.);
        self.shot.preview(ui, h);
        if self.marker_controls(ui, ready) {
            return None;
        }
        if self.shot.corners(ui, ready) {
            if !self.calibration.list() {
                self.note = "Не найден доступный монитор. Укажи углы вручную.".into();
            }
            return None;
        }
        let cmd = self.analysis(ui, ready);
        self.results(ui, ready);
        // A frozen frame is not replaced while marking or reading. Only
        // acquire another RGB copy shortly before the next opt-in analysis.
        let s = &self.shot;
        if let Some(job) = &self.thread {
            let soon = s.repeat
                && s.due
                    .is_some_and(|t| t <= Instant::now() + Duration::from_secs(1));
            job.feed
                .want
                .store(s.still.is_none() || soon, super::Release);
        }
        cmd
    }
}
