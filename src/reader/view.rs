use super::{agenda, index::Passage, Reader, CHOOSE, FILES};
use crate::{theme::*, App, Page};
use egui::{self, text::LayoutJob, *};
use serde_json::json;
use std::sync::atomic::Ordering;

enum Intent {
    Play(String),
    Draft(agenda::Action),
    Explain(usize, bool),
    Pick,
    Release,
    Voice(bool),
    Select(usize),
    Dismiss,
}

fn quoted(p: &Passage, literal: Option<(usize, usize)>, show_hint: bool) -> LayoutJob {
    let (from, to) = literal.unwrap_or(p.focus);
    let mut job = LayoutJob::default();
    let plain = TextFormat {
        font_id: font(15., false),
        color: INK,
        ..Default::default()
    };
    let focus = TextFormat {
        font_id: font(15., true),
        color: MINT,
        background: TURQ,
        ..Default::default()
    };
    if p.left {
        job.append("…", 0., plain.clone());
    }
    if literal.is_none() && !show_hint {
        job.append(&p.text, 0., plain.clone());
        if p.right {
            job.append("…", 0., plain);
        }
        return job;
    }
    job.append(&p.text[..from], 0., plain.clone());
    if let Some((a, b)) = literal.or(p.value.filter(|_| p.strong)) {
        let key = TextFormat {
            font_id: font(15., true),
            color: Color32::from_rgb(9, 35, 38),
            background: MINT,
            ..Default::default()
        };
        job.append(&p.text[from..a], 0., focus.clone());
        job.append(&p.text[a..b], 0., key);
        job.append(&p.text[b..to], 0., focus);
    } else {
        job.append(&p.text[p.focus.0..p.focus.1], 0., focus);
    }
    job.append(&p.text[to..], 0., plain.clone());
    if p.right {
        job.append("…", 0., plain);
    }
    job
}

fn short(s: &str, limit: usize) -> String {
    let mut c = s.chars();
    let mut v = c.by_ref().take(limit).collect::<String>();
    if c.next().is_some() {
        v.push('…');
    }
    v
}

impl Reader {
    fn render(
        &self,
        ui: &mut Ui,
        ready: bool,
        can_explain: bool,
        microphone: bool,
    ) -> Option<Intent> {
        let mut intent = None;
        if let Some(doc) = self.doc.as_ref() {
            card(PANEL, 12).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    badge(
                        ui,
                        if doc.index.groups() != 0 {
                            "Повторы"
                        } else if doc.index.cached() {
                            "Кэш"
                        } else {
                            "Диск"
                        },
                        MINT,
                        TURQ,
                    );
                    ui.label(title(short(&doc.name, 38), 15., INK))
                        .on_hover_text(&doc.name);
                    if !self.working() && ui.small_button("Другой файл").clicked() {
                        intent = Some(Intent::Pick);
                    }
                    if !self.working()
                        && self.agenda.prompt.is_none() && (doc.index.cached() || doc.index.groups() > 0)
                        && ui
                            .small_button("Освободить кэш")
                            .on_hover_text(
                                "Оставить только указатели страниц. Поиск может занять дольше.",
                            )
                            .clicked()
                    {
                        intent = Some(Intent::Release);
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    let mut selected = self.hands_free;
                    if ui.add_enabled(microphone && ready, Checkbox::new(&mut selected, "Отвечать вслух на вопросы с микрофона"))
                        .on_hover_text("Для этого файла. При одной подходящей строке Широ попробует найти короткую цитату и прочесть её вслух.")
                        .on_disabled_hover_text("Включи микрофон и голос Широ. Дождись соединения.")
                        .changed() {
                        intent = Some(Intent::Voice(selected));
                    }
                });
                ui.label(text(
                    format!(
                        "{} строк   ·   {:.2} МиБ   ·   индекс {:.1} МиБ   ·   создан за {:.0} мс",
                        doc.index.lines,
                        doc.index.size as f64 / 1048576.,
                        doc.index.bytes() as f64 / 1048576.,
                        doc.index.build_ms
                    ),
                    12.,
                    MUTE,
                ));
            });
            ui.add_space(8.);
            if self.agenda.prompt.is_some() {
                if let Some(action) = self.agenda.menu(ui) {
                    intent = Some(Intent::Draft(action));
                }
            } else if self.task.is_some() {
                ui.horizontal_wrapped(|ui| {
                    ui.spinner();
                    ui.label(text("Читаю нужные строки…", 15., MINT));
                });
            } else if let Some(found) = &self.found {
                ui.label(title(short(&self.query, 180), 18., INK));
                if let Some((name, adjusted)) = &self.selected {
                    if *adjusted {
                        ui.label(text(
                            format!("По звучанию подходит «{name}». Сверь название."),
                            14.,
                            AMBER,
                        ));
                    } else {
                        ui.label(text(format!("Вопрос по записи «{name}»"), 14., MINT));
                    }
                }
                ui.label(text(format!("{}  {}   ·   {:.2} мс   ·   прочитано {:.1} КиБ",
                  if found.quoted {"Совпадений по строкам"}else{"Строк с совпадениями"},found.count,found.ms,found.read as f64/1024.),13.,MUTE))
                  .on_hover_text(if found.quoted{"Фраза в кавычках ищется по целым словам в пределах одной строки. Регистр, знаки и ё не различаются. Показаны первые пять совпадений."}
                    else{"До пяти самых вероятных фрагментов. Совпавшие части слов могут быть у разных слов. Проверяй источник."});
                if let Some(action) = self.agenda.render(ui, self.draft_line()) {
                    intent = Some(Intent::Draft(action));
                }
                if found.quotes.is_empty() {
                    ui.add_space(12.);
                    ui.label(text(
                        "Совпадений нет. Проверь номер или попробуй другую формулировку.",
                        15.,
                        MUTE,
                    ));
                }
                let focus = self.draft_line();
                let mut order: Vec<_> = found.quotes.iter().enumerate().collect();
                order.sort_by_key(|(_, p)| Some(p.line) != focus);
                for (n, p) in order {
                    ui.add_space(8.);
                    let selected = focus.map_or(n == 0, |line| p.line == line);
                    let fill = if selected { PANEL } else { BAR };
                    card(fill,12).stroke(Stroke::new(1_f32,if selected{TURQ}else{EDGE})).show(ui,|ui|{
                        ui.set_min_width(ui.available_width());
                        ui.horizontal_wrapped(|ui|{
                            badge(ui,&format!("Строка {}",p.line),MINT,TURQ);
                            ui.label(text(format!("Байт {}",p.offset+1),11.,FAINT));
                            let play=if p.sentence{"Читать фразу"}else{"Слушать"};
                            if ui.small_button(play).clicked(){
                                intent=Some(Intent::Play(if p.sentence{p.text[p.focus.0..p.focus.1].to_owned()}else{p.text.clone()}));
                            }
                            if ui.small_button("Скопировать").on_hover_text("Скопировать цитату с именем файла и номером строки").clicked(){
                                ui.ctx().copy_text(format!("{} · строка {}\n{}{}{}",doc.name,p.line,if p.left{"…"}else{""},p.text,if p.right{"…"}else{""}));
                            }
                            if ui.add_enabled(ready && !self.working()&&!found.quoted,Button::new("Найти ответ").small())
                                    .on_hover_text("Проверить весь видимый фрагмент и выделить точную цитату. Работает и в Lite.")
                                    .on_disabled_hover_text(if found.quoted{"Введи вопрос вместо точной фразы."}else{"Дождись готовности помощницы."})
                                    .clicked(){intent=Some(Intent::Explain(n,true));}
                            if ui.add_enabled(ready && can_explain && !self.working()&&!found.quoted,Button::new("Объяснить").small())
                                    .on_hover_text("Отправить только этот фрагмент и вопрос локальной языковой модели")
                                    .on_disabled_hover_text(if found.quoted{"Для объяснения задай вопрос без кавычек."}else{"Нужна полная сборка с локальным языковым модулем."})
                                    .clicked(){intent=Some(Intent::Explain(n,false));}
                        });
                        ui.add_space(2.);
                        let literal = self.literal.and_then(|(idx,a,b)| (idx==n).then_some((a,b)));
                        let show_hint = self.requested != Some(n);
                        if p.sentence && !p.strong && show_hint {
                            ui.label(text("Подходят разные фразы. Сверь с контекстом.",12.,AMBER));
                        }
                        if let Some((a,b))=literal.or(p.value.filter(|_|p.strong && show_hint)).filter(|_| focus.is_none()) {
                            let v=&p.text[a..b];
                            ui.horizontal_wrapped(|ui|{
                                if literal.is_some() && self.review_literal{
                                    ui.label(text("Возможная цитата · проверь по тексту",13.,AMBER));
                                }else{
                                    ui.label(text(if literal.is_some(){"Цитата · сверь с вопросом"}else{"Возможный ответ"},13.,MUTE));
                                }
                                ui.add(Label::new(title(v,17.,MINT)).wrap().selectable(true));
                                if literal.is_some() && ui.small_button("Копировать ответ").clicked() {
                                    ui.ctx().copy_text(v.to_owned());
                                }
                                if ui.small_button("Слушать ответ").clicked(){
                                    intent=Some(Intent::Play(v.to_owned()));
                                }
                            });
                        }
                        ui.add(Label::new(quoted(p, literal, show_hint)).wrap().selectable(true));
                        if !show_hint && literal.is_none() && self.pending.is_none() && !self.notice.is_empty() {
                            ui.label(text(&self.notice,13.,AMBER));
                            if self.choosing(){
                                ui.horizontal_wrapped(|ui|{
                                    for (i,name) in self.choices.iter().enumerate(){
                                        if ui.button(format!("{} · {}",i+1,name)).clicked(){intent=Some(Intent::Select(i));}
                                    }
                                    if ui.small_button("Ни один").clicked(){intent=Some(Intent::Dismiss);}
                                });
                            }
                        }
                        if let Some((_,extract))=self.pending.filter(|(idx,_)|*idx==n){
                            ui.horizontal_wrapped(|ui|{ui.spinner();ui.label(text(if extract{"Сверяю цитату…"}else{"Готовлю объяснение…"},13.,LILAC));});
                        }
                        if let Some((idx,answer))=&self.explained {
                            if *idx==n {
                                ui.add_space(10.);
                                ui.horizontal(|ui|{
                                    ui.label(title("Широ   ·   проверь по цитате",13.,LILAC));
                                    if ui.small_button("Слушать").clicked(){intent=Some(Intent::Play(answer.clone()));}
                                });
                                ui.add(Label::new(text(answer,15.,INK)).wrap().selectable(true));
                            }
                        }
                    });
                }
            } else {
                ui.add_space(14.);
                ui.label(title("Что найти в этом файле?", 21., INK));
                ui.label(text("Спроси голосом или напиши ниже. Чтобы найти фразу целиком в одной строке, поставь её в кавычки.",15.,MUTE));
                ui.add_space(10.);
                ui.label(text(
                    "Например, «северный ветер» или Когда привезут заказ 704?",
                    14.,
                    MINT,
                ));
                ui.add_space(12.);
                ui.label(title("Черновик по расписанию", 16., INK));
                ui.label(text("Запиши проект, событие и время в одной строке. Например, Проект «Родник». Встреча в 14:30.",14.,MUTE));
                ui.label(text(
                    "Напиши подтверждение встречи по проекту «Родник»",
                    14.,
                    MINT,
                ));
                ui.label(text(
                    "Голосом назови проект в конце фразы. Если названия похожи, выбери номер.",
                    13.,
                    MUTE,
                ));
            }
        } else if self.task.is_some() {
            ui.add_space(26.);
            let p = self.progress.load(Ordering::Relaxed) as f32 / 1000.;
            ui.label(title(
                if p > 0. {
                    "Составляю индекс"
                } else {
                    "Открываю файл…"
                },
                20.,
                INK,
            ));
            ui.add(ProgressBar::new(p).show_percentage());
        } else {
            ui.add_space(12.);
            card(PANEL,18).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                ui.label(title("Поиск в большом тексте",23.,INK));
                ui.label(text("Перетащи один файл сюда. Широ найдёт нужные фрагменты и покажет строки, из которых их взяла.",15.,MUTE));
                ui.add_space(15.);
                if primary(ui,"Выбрать файл    Ctrl+O"){intent=Some(Intent::Pick);}
                ui.add_space(9.);
                ui.label(text(FILES,13.,MUTE));
            });
            ui.add_space(14.);
            ui.label(title("Только на этом компьютере", 16., MINT));
            ui.label(text("Здесь голос и клавиатура задают поиск по файлу. Запросы и цитаты не добавляются в историю диалога. При выходе из раздела индекс освобождается.",14.,MUTE));
        }
        intent
    }
}

impl App {
    fn start_reader(&mut self) {
        if self.page != Page::Chat || self.state.reader.active() {
            return;
        }
        self.stop();
        self.state.status.clear();
        self.state
            .reader
            .begin(std::mem::take(&mut self.state.text));
    }
    pub fn close_reader(&mut self) {
        if !self.state.reader.active() {
            return;
        }
        self.stop();
        self.file_speech_mode(false);
        self.state.text = self.state.reader.close();
        self.state.status.clear();
    }
    pub fn reader_toggle(&mut self, ui: &mut Ui) {
        if self.state.reader.active() {
            if ui
                .small_button("К диалогу")
                .on_hover_text("Закрыть файл и освободить индекс")
                .clicked()
            {
                self.close_reader();
            }
        } else if ui
            .small_button("Поиск в файле")
            .on_hover_text("Открыть текстовый документ для вопросов   ·   Ctrl+O")
            .clicked()
        {
            self.start_reader();
        }
    }
    pub fn reader_input(&mut self, q: &str, spoken: bool) {
        let key = q.trim_end_matches(['.', ',', '!', '?']).to_lowercase();
        let command = key.trim_start_matches("широ, ").trim_start_matches("широ ");
        if matches!(
            command,
            "стоп" | "остановись" | "отмена" | "останови поиск" | "хватит"
        ) {
            self.stop();
        } else if matches!(command, "закрой документ" | "закрой файл" | "к диалогу")
        {
            self.close_reader();
        } else if self.state.reader.choosing()
            && matches!(command, "ни один" | "нет" | "не надо" | "ничего")
        {
            self.stop();
        } else if let Some(index) = self.state.reader.ordinal(command) {
            self.silence();
            self.state.reader.choose(index);
        } else if self.state.reader.working() {
            self.state.reader.notice = "Поиск ещё идёт. Для остановки нажми F9.".into();
        } else if ((spoken || self.state.reader.agenda.prompt.is_some())
            && self.spoken_agenda(command))
            || self.draft_command(command, spoken)
        {
            return;
        } else {
            self.silence();
            self.state.reader.drop_choices();
            self.state.reader.disarm();
            let armed = spoken
                && self.state.reader.hands_free
                && self.file_voice_ready()
                && command.split(|c: char| !c.is_alphabetic()).any(|w| {
                    matches!(
                        w,
                        "что"
                            | "где"
                            | "когда"
                            | "сколько"
                            | "кто"
                            | "кого"
                            | "кому"
                            | "зачем"
                            | "почему"
                            | "куда"
                            | "чем"
                            | "как"
                            | "какой"
                            | "каких"
                            | "каком"
                            | "какая"
                            | "какое"
                            | "какие"
                            | "какую"
                            | "какого"
                            | "каков"
                            | "чей"
                            | "назови"
                    )
                });
            self.state.reader.queued = Some((q.to_string(), armed));
        }
    }
    fn file_speech_mode(&mut self, enabled: bool) {
        if self.state.mic && self.engine.is_some() {
            self.send_audio(json!({"cmd":"support","generation":self.state.generation,"chat":true,"document":enabled}));
        }
    }
    pub(crate) fn file_voice_ready(&self) -> bool {
        self.page == Page::Chat
            && self.state.mic
            && self.state.input_ready
            && self.state.talk
            && self.state.ready
            && self.engine.is_some()
    }
    pub fn reader_panel(&mut self, ui: &mut Ui) -> bool {
        let ctx = ui.ctx().clone();
        let open = ctx.input_mut(|i| i.consume_key(Modifiers::CTRL, Key::O));
        let drop = ctx.input(|i| match i.raw.dropped_files.as_slice() {
            [] => None,
            [item] => Some(item.path.clone()),
            _ => Some(None),
        });
        if open || drop.is_some() {
            self.start_reader();
        }
        if !self.state.reader.active() {
            return false;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
            self.close_reader();
            return true;
        }
        if !self.file_voice_ready() && self.state.reader.hands_free {
            self.file_speech_mode(false);
            self.state.reader.mute_file();
        }
        if let Some(time) = self.state.reader.choose_until {
            if time <= std::time::Instant::now() {
                self.state.reader.drop_choices();
                self.state.reader.notice = "Время на выбор истекло. Задай вопрос ещё раз.".into();
            } else {
                ctx.request_repaint_after(
                    time.saturating_duration_since(std::time::Instant::now()),
                );
            }
        }
        self.state.reader.poll(&ctx);
        if !self.state.reader.working() {
            if open || drop.is_some() {
                self.silence();
                self.file_speech_mode(false);
                self.state.reader.mute_file();
                self.state.reader.queued = None;
                self.state.text.clear();
                if drop == Some(None) {
                    self.state.reader.notice = CHOOSE.into();
                } else {
                    self.state
                        .reader
                        .pick(drop.flatten(), &ctx, &self.state.halt);
                }
            } else if let Some((q, armed)) = self.state.reader.queued.take() {
                let trace = self.state.reader.file_scores.take();
                self.state.reader.search(&q, &ctx, &self.state.halt);
                self.state.reader.ask_aloud = armed && self.state.reader.task.is_some();
                if self.state.reader.ask_aloud {
                    self.state.reader.file_scores = trace;
                }
            }
        }
        self.tick_agenda(&ctx);
        let r = &self.state.reader;
        let h = (ui.available_height() - 103.).max(48.);
        let w = ui.available_width();
        let mut intent = None;
        ui.allocate_ui_with_layout(vec2(w, h), Layout::top_down(Align::Min), |ui| {
            ScrollArea::vertical()
                .id_salt(("passages", r.round))
                .max_height(h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let full = self.root.join("gguf/Qwen3.5-2B-Q4_K_M.gguf").is_file()
                        || self
                            .root
                            .join(".local/gguf/Qwen3.5-2B-Q4_K_M.gguf")
                            .is_file();
                    intent = r.render(ui, self.state.ready, full, self.file_voice_ready());
                });
        });
        let status = if !self.state.partial.is_empty() {
            &self.state.partial
        } else if !r.notice.is_empty() && (r.requested.is_none() || r.literal.is_some()) {
            &r.notice
        } else {
            "Поиск в файле    ·    F9 остановить    ·    Esc закрыть"
        };
        ui.label(text(
            short(status, 86),
            13.,
            if r.notice.is_empty() || r.requested.is_some() && r.literal.is_none() {
                MUTE
            } else {
                AMBER
            },
        ));
        if let Some(Intent::Select(n)) = intent {
            self.silence();
            self.state.reader.choose(n);
            intent = None;
        }
        if intent.is_none()
            && (self.state.reader.chosen.is_some() || self.state.reader.auto_check())
        {
            intent = Some(Intent::Explain(0, true));
        } else if intent.is_some() {
            self.state.reader.drop_choices();
            self.state.reader.disarm();
        }
        match intent {
            Some(Intent::Dismiss) => self.stop(),
            Some(Intent::Draft(action)) => self.draft_action(action, Some(&ctx)),
            Some(Intent::Select(_)) => unreachable!(),
            Some(Intent::Voice(enabled)) => {
                self.state.reader.begin_draft_turn(0, 0);
                self.state.reader.hands_free = enabled && self.file_voice_ready();
                self.file_speech_mode(self.state.reader.hands_free);
                if !enabled {
                    self.silence();
                }
            }
            Some(Intent::Pick) => {
                self.file_speech_mode(false);
                self.state.text.clear();
                self.silence();
                self.state.reader.pick(None, &ctx, &self.state.halt);
            }
            Some(Intent::Release) => {
                if let Some(d) = self
                    .state
                    .reader
                    .doc
                    .as_mut()
                    .and_then(std::sync::Arc::get_mut)
                {
                    d.index.release_cache();
                }
            }
            Some(Intent::Play(t)) => self.play(&t, "", true),
            Some(Intent::Explain(n, extract)) => {
                let r = &mut self.state.reader;
                let p = &r.found.as_ref().unwrap().quotes[n];
                let msg = if extract {
                    r.selected = None;
                    json!({"cmd":"excerpt","query":r.query,"excerpt":p.text,"extract":true,"from_mic":r.say_reply,"file_scores":r.file_scores.take(), "selection":r.chosen.take()})
                } else {
                    json!({"cmd":"excerpt","query":r.query,"excerpt":if p.sentence{&p.text[p.focus.0..p.focus.1]}else{&p.text}})
                };
                r.drop_choices();
                r.notice.clear();
                r.explained = None;
                if extract {
                    r.requested = Some(n);
                    r.literal = None;
                    r.review_literal = false;
                    // An explicit check supersedes all preliminary value guesses.
                    if let Some(found) = &mut r.found {
                        for quote in &mut found.quotes {
                            quote.value = None;
                        }
                    }
                }
                self.command(msg);
                if self.state.busy {
                    self.state.reader.pending = Some((n, extract));
                } else {
                    self.state.reader.disarm();
                }
            }
            None => {}
        }
        self.entry(ui);
        if self.state.reader.queued.is_some() {
            ctx.request_repaint();
        }
        true
    }
}
