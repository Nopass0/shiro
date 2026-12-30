use super::*;

pub(super) const NEURAL_CUES: [&str; 20] = [
    "whistle",
    "woo",
    "swoop",
    "tut",
    "clicks",
    "trill",
    "sigh",
    "ahem",
    "sniff",
    "puff",
    "effort",
    "grunt",
    "groan",
    "chuckle",
    "burst",
    "gasp",
    "ack",
    "scream",
    "whistle_low",
    "warble",
];

pub(super) fn voice_base(root: &std::path::Path) -> std::path::PathBuf {
    root.join(if root.join("runtime/python.exe").is_file() {
        "base"
    } else {
        ".local/models"
    })
}

pub(super) fn has_gestures(root: &std::path::Path) -> bool {
    let base = voice_base(root);
    base.join("mel/flow.onnx").is_file() && base.join("voice_gestures.npz").is_file()
}
const SETS: [(&str, &[(&str, &str)]); 5] = [
    (
        "Интонации",
        &[
            ("found_neutral", "Спокойно"),
            ("found_fun", "С восторгом"),
            ("found_hush", "Шёпотом"),
            ("serious", "Серьёзно"),
            ("joking", "Игриво"),
            ("secret", "По секрету"),
            ("ponder", "Задумчиво"),
            ("mumble", "Вполголоса"),
            ("support", "С поддержкой"),
            ("shy", "Смущённо"),
            ("tired", "Сонно"),
            ("trick", "С улыбкой"),
        ],
    ),
    (
        "Реакции",
        &[
            ("ack", "Угу"),
            ("aha", "Ага"),
            ("hmm", "Хм"),
            ("oops", "Эх"),
            ("surprise", "Ой!"),
            ("laugh", "Хитрый смех"),
            ("giggle", "Радость"),
            ("chuckle", "Смешок"),
            ("burst", "Хохот"),
            ("relief", "Фух"),
            ("gasp", "Ах!"),
            ("groan", "Досада"),
        ],
    ),
    (
        "Без слов",
        &[
            ("whistle", "Свист"),
            ("whistle_low", "Низкий свист"),
            ("swoop", "Перелив"),
            ("warble", "Свист трелью"),
            ("clicks", "Цоканье"),
            ("tut", "Щелчки"),
            ("trill", "Трель губами"),
            ("sigh", "Вздох"),
            ("ahem", "Кхм"),
            ("sniff", "Шмыганье"),
            ("puff", "Выдох"),
            ("effort", "Стон усилия"),
            ("grunt", "Ух!"),
        ],
    ),
    (
        "Возгласы",
        &[
            ("go", "Поехали!"),
            ("call", "Эй, сюда!"),
            ("cliff", "Осторожно!"),
            ("cheer", "Победа!"),
            ("scream", "Вскрик"),
            ("woo", "У-у-у"),
            ("delight", "Восторг"),
            ("count", "Отсчёт"),
            ("quiet", "Тише..."),
        ],
    ),
    (
        "Фразы",
        &[
            ("hello", "Приветствие"),
            ("here", "Я здесь"),
            ("name", "Знакомство"),
            ("interrupt", "Перебей меня"),
            ("retry", "Ещё раз?"),
            ("works", "Получилось"),
            ("agree", "Продолжим"),
            ("verify", "Проверю"),
            ("yawn", "Минутку"),
            ("move", "Хороший ход"),
            ("listen", "Я слушаю"),
            ("stop", "Остановилась"),
        ],
    ),
];

// The editor owns its scroll offset. Even a 650-character sample leaves
// the palette and playback controls in their usual positions.
fn sample_editor(ui: &mut Ui, sample: &mut String) -> Response {
    let size = vec2(ui.available_width() - 151., 48.);
    let editor = TextEdit::multiline(sample)
        .hint_text("Напиши текст для озвучивания")
        .char_limit(650)
        .font(font(14., false))
        .desired_width(f32::INFINITY)
        .desired_rows(2)
        .frame(false);
    ui.allocate_ui_with_layout(size, Layout::top_down(Align::Min), |ui| {
        ScrollArea::vertical()
            .id_salt("voice-sample")
            .max_height(size.y)
            .min_scrolled_height(0.)
            .auto_shrink([false, false])
            .show(ui, |ui| ui.add(editor))
            .inner
    })
    .inner
}

impl App {
    pub fn studio(&mut self, ui: &mut Ui) {
        let base = voice_base(&self.root);
        let neural = base.join("mel/flow.onnx").is_file();
        let expressive = has_gestures(&self.root);
        // Reserve a gutter when scrolling. A floating bar covers right-aligned labels.
        ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
        ScrollArea::vertical()
            .auto_shrink([false, false])
            .id_salt("voicepage")
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 6.;
                card(PANEL, 19).show(ui, |ui| {
                    let w = ui.available_width();
                    ui.horizontal(|ui| {
                        let body = (w * 0.28).clamp(150., 244.);
                        let (r, _) = ui.allocate_exact_size(vec2(body, 158.), Sense::hover());
                        let v = self.volume();
                        orb(
                            ui,
                            r.center(),
                            r.height() * 0.414,
                            v,
                            self.clock.elapsed().as_secs_f32(),
                        );
                        let part = ui.available_width();
                        ui.allocate_ui_with_layout(
                            vec2(part, 158.),
                            Layout::top_down(Align::LEFT),
                            |ui| {
                                ui.label(title("Манера речи", 18., INK));
                                ui.horizontal_wrapped(|ui| {
                                    let mode = string(&self.state.mood["persona"]).to_string();
                                    for (i, label) in [
                                        ("auto", "Авто"),
                                        ("serious", "Серьёзно"),
                                        ("playful", "Игриво"),
                                    ] {
                                        if key(
                                            ui,
                                            label,
                                            mode == i || (i == "auto" && mode.is_empty()),
                                        ) {
                                            self.feedback(i);
                                        }
                                    }
                                });
                                ui.add_space(5.);
                                ui.columns(2, |cs| {
                                    for (i, k, n, c) in [
                                        (0, "energy", "Энергия", MINT),
                                        (1, "focus", "Внимание", LILAC),
                                    ] {
                                        let x = percent(&self.state.mood[k]);
                                        let ui = &mut cs[i];
                                        let padding = 16.;
                                        let width = ui.available_width() - padding;
                                        let (r, _) = ui
                                            .allocate_exact_size(vec2(width, 20.), Sense::hover());
                                        ui.painter().text(
                                            r.left_center(),
                                            Align2::LEFT_CENTER,
                                            n,
                                            font(13., false),
                                            MUTE,
                                        );
                                        ui.painter().text(
                                            r.right_center(),
                                            Align2::RIGHT_CENTER,
                                            if self.state.ready {
                                                format!("{:.0}%", 100. * x)
                                            } else {
                                                "—".into()
                                            },
                                            font(13., true),
                                            c,
                                        );
                                        meter(ui, x, c, width);
                                    }
                                });
                                let note = match string(&self.state.mood["persona"]) {
                                    "playful" => "Живее и чуть быстрее. При тревоге тон смягчится.",
                                    "serious" => {
                                        "Сдержанный голос, короткие ответы и минимум реакций."
                                    }
                                    _ => "Темп и интонация меняются по ходу разговора.",
                                };
                                ui.label(text(note, 12., MUTE));
                            },
                        );
                    });
                });
                ui.add_space(7.);
                ui.horizontal(|ui| {
                    ui.label(title("Своя фраза", 18., INK));
                    ui.add_space(5.);
                    ui.spacing_mut().item_spacing.x = 5.;
                    ui.spacing_mut().slider_width = (ui.available_width() - 380.).clamp(64., 138.);
                    let mut volume = self.sound.output_percent();
                    ui.label(text("Громкость", 13., MUTE));
                    if ui
                        .add(Slider::new(&mut volume, 0..=100).suffix("%"))
                        .on_hover_text("Голос и звуки Ши́ро во всех режимах. Микрофон не меняется.")
                        .changed()
                    {
                        self.sound.set_output_percent(volume);
                    }
                    if ui
                        .small_button("−6 дБ")
                        .on_hover_text("Установить 51% громкости, примерно −6 дБ")
                        .clicked()
                    {
                        self.sound.set_output_percent(51);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(text(
                            if neural {
                                "Ши́ро   ·   24 кГц   ·   локально"
                            } else {
                                "Синтез на компьютере"
                            },
                            12.,
                            MUTE,
                        ));
                    });
                });
                card(BAR, 11)
                    .stroke(Stroke::new(1_f32, EDGE))
                    .show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            let edit = sample_editor(ui, &mut self.sample);
                            let fire = ui
                                .add_sized(
                                    [136., 44.],
                                    Button::new(title("Озвучить", 14., BG))
                                        .fill(MINT)
                                        .corner_radius(11)
                                        .stroke(Stroke::NONE),
                                )
                                .on_hover_cursor(CursorIcon::PointingHand)
                                .clicked();
                            if fire
                                || (edit.lost_focus()
                                    && ui.input(|i| i.modifiers.ctrl && i.key_pressed(Key::Enter)))
                            {
                                let text = self.sample.trim().to_owned();
                                if !text.is_empty() {
                                    self.play(&text, "", true);
                                }
                            }
                        });
                    });
                if neural {
                    ui.horizontal_wrapped(|ui| {
                        // Preserve the playback footer on compact laptop displays.
                        ui.spacing_mut().item_spacing.x = 4.;
                        ui.spacing_mut().button_padding.x = 5.;
                        for (mode, label) in [
                            ("auto", "По настроению"),
                            ("playful", "Игриво"),
                            ("joy", "Радостно"),
                            ("elated", "В восторге"),
                            ("curious", "С интересом"),
                            ("serious", "Серьёзно"),
                            ("calm", "Мягко"),
                            ("annoyed", "С досадой"),
                            ("angry", "Сердито"),
                            ("sad", "Грустно"),
                        ] {
                            if key(ui, label, self.voice_mode == mode) {
                                self.voice_mode = mode.to_owned();
                            }
                        }
                    });
                }
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().slider_width =
                        ui.available_width().mul_add(0.18, 0.).clamp(62., 170.);
                    ui.label(text("Темп", 13., MUTE));
                    ui.add(
                        Slider::new(&mut self.speed, 0.82..=1.20)
                            .fixed_decimals(2)
                            .suffix("×"),
                    );
                    ui.add_space(5.);
                    ui.label(text("Тембр", 13., MUTE));
                    ui.add(Slider::new(&mut self.tone, -1.0..=1.0).fixed_decimals(1));
                    if neural && base.join("voice_dialogue.npz").is_file() {
                        ui.checkbox(&mut self.state.breaths, text("Вдохи", 13., MUTE))
                            .on_hover_text("Иногда делать тихий вдох в паузе между фразами");
                        if base.join("voice_tint.npz").is_file()
                            || (base.ends_with(".local/models")
                                && self.root.join("models/voice_tint.npz").is_file())
                        {
                            let mut tint = !self.state.dry_voice;
                            ui.checkbox(&mut tint, text("Мягче", 13., MUTE))
                                .on_hover_text("Смягчать резкие высокие звуки в обычной речи");
                            self.state.dry_voice = !tint;
                        }
                    }
                    if ui.small_button("Сбросить").clicked() {
                        self.state.breaths = false;
                        self.state.dry_voice = false;
                        self.tone = 0.;
                        self.voice_mode = "auto".into();
                        self.speed = 1.;
                        self.sound.set_output_percent(100);
                    }
                });
                ui.add_space(4.);
                ui.horizontal_wrapped(|ui| {
                    ui.label(title("Палитра голоса", 18., INK));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(text(
                            if expressive {
                                "• Синтез   /   Остальные из студии"
                            } else {
                                "Студийные записи"
                            },
                            12.,
                            MUTE,
                        ));
                    });
                });
                ui.horizontal_wrapped(|ui| {
                    for (i, (label, _)) in SETS.iter().enumerate() {
                        if key(ui, label, self.state.mode == i) {
                            self.state.mode = i;
                        }
                    }
                });
                ui.add_space(2.);
                let cols = if ui.available_width() < 630. { 3 } else { 4 };
                let w = (ui.available_width() - (cols - 1) as f32 * 8.) / cols as f32;
                let palette = SETS[self.state.mode].1;
                // Keep the same height budget as the original twelve buttons,
                // including the gaps between rows, so feedback stays visible.
                let rows = palette.len().div_ceil(cols);
                let gap = ui.spacing().item_spacing.y;
                let h = ((45. + gap) * (12 / cols) as f32 / rows as f32 - gap)
                    .floor()
                    .clamp(32., 45.);
                for row in palette.chunks(cols) {
                    ui.horizontal(|ui| {
                        for &(file, label) in row {
                            let (r, res) = ui.allocate_exact_size(vec2(w, h), Sense::click());
                            let res = res.on_hover_cursor(CursorIcon::PointingHand);
                            let selected = self.state.playing == file
                                && (self.state.emitting || self.sound.queued() > 0);
                            let synthesise = expressive && NEURAL_CUES.contains(&file);
                            let color = if selected { MINT } else { LILAC };
                            ui.painter().rect_filled(
                                r,
                                11.,
                                if selected {
                                    TURQ
                                } else if res.hovered() {
                                    ROW
                                } else {
                                    PANEL
                                },
                            );
                            let m = r.left_center() + vec2(22., 0.);
                            ui.painter()
                                .circle_filled(m, 11., if selected { ROW } else { PLUM });
                            play_icon(ui.painter(), m, color);
                            if synthesise {
                                ui.painter().circle_filled(
                                    r.right_top() + vec2(-10., 9.),
                                    2.5,
                                    MINT,
                                );
                            }
                            ui.painter().text(
                                m + vec2(21., -1.),
                                Align2::LEFT_CENTER,
                                label,
                                font(13., false),
                                INK,
                            );
                            if res.clicked() {
                                if selected {
                                    self.silence();
                                } else {
                                    self.play(label, file, true);
                                }
                            }
                        }
                    });
                }
                ui.add_space(7.);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().button_padding.x = 8.;
                    ui.label(text("Ответы", 13., MUTE));
                    for (k, s) in [
                        ("warmer", "Теплее"),
                        ("calmer", "Спокойнее"),
                        ("shorter", "Короче"),
                        ("longer", "Подробней"),
                        ("undo", "Отменить"),
                        ("reset", "Сбросить"),
                    ] {
                        if ui.small_button(s).clicked() {
                            self.feedback(k);
                        }
                    }
                });
            });
    }
}

#[cfg(test)]
mod volume_tests {
    use super::*;
    use crate::pages::layout_tests::{click, draw, fixture, text_rect};

    #[test]
    fn studio_output_percent_fits_and_changes_the_sound_bus() {
        for size in [vec2(892., 832.), vec2(1100., 780.)] {
            let (ctx, mut app) = fixture(Page::Voice);
            let out = draw(&ctx, &mut app, size, vec![]);
            let label = text_rect(&out, "Громкость");
            let preset = text_rect(&out, "−6 дБ");
            assert!(text_rect(&out, "Своя фраза").right() < label.left());
            assert!(label.right() < preset.left());
            assert!(preset.right() < size.x - 20.);
            assert_eq!(app.sound.output_percent(), 100);
            click(&ctx, &mut app, size, preset.center());
            assert_eq!(app.sound.output_percent(), 51);
        }
    }
}
