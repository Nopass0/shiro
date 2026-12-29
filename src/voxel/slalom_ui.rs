//! In-client closed-loop trial, isolated from Windows input.
use super::{
    canvas, keyboard_input,
    motion::Decision,
    pause_requested,
    render::Frame,
    reticle,
    slalom::{
        brain::{Driver, Head},
        lag::Pending,
        track::{State, Track, DT, GATES},
    },
    GOLD, LIGHT, MINT, MUTED, PANEL, UNDER,
};
use egui::{vec2, Align2, Color32, FontId, Rect, RichText, Ui};
use std::time::{Duration, Instant};

const MODEL: &[u8] = include_bytes!("../../models/slalom.bin");

const LAG_MODEL: &[u8] = include_bytes!("../../models/slalom_lag.bin");

pub(super) struct Arena {
    pub active: bool,
    pub event: Option<String>,
    course: Track,
    hard: bool,
    wind: bool,
    auto: bool,
    network: Head,
    delayed: Head,
    pending: Pending,
    delay: usize,
    compensate: bool,
    driver: Driver,
    frame: Frame,
    dirty: bool,
    texture: Option<egui::TextureHandle>,
    prev: Option<Instant>,
    rest: f32,
    keys: [bool; 8],
    jump: bool,
    mouse: [f32; 2],
    latest: Decision,
    together: u32,
    turns: u32,
    latency: f32,
    peak: f32,
    flash_until: u32,
    cue_until: u32,
    began: bool,
}

impl Arena {
    pub fn new(seed: u32) -> Self {
        let mut track = Track::new(seed, 0, true);
        track.late = true;
        let mut frame = Frame::new();
        track.paint(&mut frame);
        Self {
            active: false,
            event: None,
            course: track,
            hard: true,
            wind: true,
            auto: true,
            network: Head::read(MODEL).expect("slalom weights"),
            delayed: Head::read(LAG_MODEL).expect("delayed slalom weights"),
            pending: Pending::default(),
            delay: 0,
            compensate: true,
            driver: Driver::default(),
            frame,
            dirty: true,
            texture: None,
            prev: None,
            rest: 0.,
            keys: [false; 8],
            jump: false,
            mouse: [0.; 2],
            latest: Decision::default(),
            together: 0,
            turns: 0,
            latency: 0.,
            peak: 0.,
            flash_until: 0,
            cue_until: 0,
            began: false,
        }
    }
    // Redraws can outnumber physics ticks. Only a stop, restart or switch
    // of driver may invalidate the autopilot queue.
    fn clear_keys(&mut self) {
        self.keys.fill(false);
        self.jump = false;
        self.mouse = [0.; 2];
    }
    fn reset_inputs(&mut self) {
        self.clear_keys();
        self.pending = Pending::default();
        self.latest = Decision::default();
    }
    pub fn pause(&mut self) {
        self.active = false;
        self.prev = None;
        self.rest = 0.;
        self.reset_inputs();
        self.flash_until = 0;
        self.event = None;
    }
    fn restart(&mut self, seed: u32, goal: usize) {
        self.pause();
        self.course = Track::new(seed, goal, self.hard);
        self.course.late = self.wind;
        self.driver.reset();
        self.latest = Decision::default();
        self.turns = 0;
        self.together = 0;
        self.latency = 0.;
        self.peak = 0.;
        self.cue_until = 0;
        self.flash_until = 0;
        self.began = false;
        self.course.paint(&mut self.frame);
        self.dirty = true;
    }
    fn begin(&mut self, auto: bool) {
        if self.course.state != State::Running {
            self.restart(self.course.seed, self.course.goal);
        }
        self.pause();
        if auto != self.auto {
            self.driver.reset();
        }
        self.began = true;
        self.auto = auto;
        self.active = true;
    }
    fn goal(&self) -> &'static str {
        if self.course.goal == 0 {
            "бирюзовые"
        } else {
            "янтарные"
        }
    }

    pub fn brief(&self) -> [u32; 4] {
        [
            self.course.done as u32,
            self.course.jumps,
            self.course.faults,
            u32::from(self.active),
        ]
    }
    fn label(&self) -> &'static str {
        match self.course.state {
            State::Complete => "Финиш",
            State::WrongGate => "Мимо ворот",
            State::Timeout => "Время вышло",
            State::Edge => "Сход с трассы",
            State::Running if !self.began => "На старте",
            State::Running if !self.active => "Пауза",
            State::Running if self.auto => "Ведёт Ши́ро",
            _ => "Ведёшь ты",
        }
    }
    pub fn status(&self) -> String {
        format!(
            "{}. Пройдено ворот — {} из {}. Прыжков — {}. Время — {:.1} с.",
            self.label(),
            self.course.done,
            GATES,
            self.course.jumps,
            self.course.ticks as f32 * DT
        )
    }
    pub fn command(&mut self, text: &str) -> String {
        let has = |term: &str| text.contains(term);
        if pause_requested(text) || text.split_whitespace().any(|s| s == "не") {
            self.pause();
            return "Ставлю забег на паузу.".into();
        }
        if text.split_whitespace().any(Self::question_or_note) {
            return self.status();
        }
        if has("нов") && (has("трасс") || has("маршрут")) {
            self.restart(self.course.seed.wrapping_add(1), self.course.goal);
        }
        let goal = if has("янтар") || has("оранж") {
            1
        } else if has("бирюз") || has("зелен") {
            0
        } else {
            self.course.goal
        };
        if has("заново") || has("повтор") || goal != self.course.goal {
            self.restart(self.course.seed, goal);
        }
        if has("веду я") || has("дай управление") || has("сам пройду") {
            self.begin(false);
            "Твоя очередь. Беги через нужный цвет, прыгай через красную планку.".into()
        } else if Self::requested(text)
            || [
                "продолж",
                "старт",
                "играй сама",
                "пройди",
                "повтор",
                "заново",
                "беги",
            ]
            .iter()
            .any(|s| has(s))
        {
            self.begin(true);
            format!("Бегу через {} ворота.", self.goal())
        } else {
            self.status()
        }
    }
    fn question_or_note(s: &str) -> bool {
        matches!(
            s,
            "нет"
                | "как"
                | "что"
                | "зачем"
                | "почему"
                | "объясни"
                | "расскажи"
                | "запомни"
                | "запиши"
                | "напомни"
                | "можно"
                | "нельзя"
                | "заметку"
                | "текст"
                | "письмо"
                | "сообщение"
        )
    }
    pub fn requested(text: &str) -> bool {
        let text = text.to_lowercase();
        let words: Vec<_> = text.split(|c: char| !c.is_alphanumeric()).collect();
        !pause_requested(&text)
            && !words
                .iter()
                .any(|s| *s == "не" || Self::question_or_note(s))
            && words.iter().any(|s| {
                matches!(*s, "слалом" | "трассу" | "забег")
                    || (*s == "ворота"
                        && words.iter().any(|v| matches!(*v, "бирюзовые" | "янтарные")))
            })
            && words.iter().any(|s| {
                matches!(
                    *s,
                    "старт"
                        | "пройди"
                        | "пробеги"
                        | "беги"
                        | "включи"
                        | "запусти"
                        | "начни"
                        | "повтори"
                        | "играй"
                )
            })
    }
    fn manual(&mut self) -> Decision {
        let k = self.keys;
        let mut mask = 0u8;
        for i in 0..4 {
            if k[i] && !k[i ^ 1] {
                mask |= 1 << i;
            }
        }
        if mask & 1 != 0 {
            mask |= 32;
        }
        if self.jump {
            mask |= 16;
        }
        let angle = |u: usize, v: usize| {
            if k[u] == k[v] {
                0.
            } else if k[u] {
                1.
            } else {
                -1.
            }
        };
        let mouse = self.mouse;
        self.mouse = [0.; 2];
        self.jump = false;
        Decision {
            mask,
            pitch: (4. * angle(7, 6) + mouse[1]).clamp(-9., 9.),
            yaw: (6.8 * angle(5, 4) + mouse[0]).clamp(-14., 14.),
        }
    }
    fn step(&mut self) {
        if !self.active {
            return;
        }
        let t = Instant::now();
        let a = if self.auto {
            if self.delay == 0 {
                self.driver
                    .command(Some(&self.network), &self.frame.rgb, self.course.goal)
            } else {
                let net = if self.compensate {
                    &self.delayed
                } else {
                    &self.network
                };
                let planned = self.driver.planned(
                    Some(net),
                    &self.frame.rgb,
                    self.course.goal,
                    self.pending.planned(self.delay),
                );
                let applied = self.pending.push(planned, self.delay);
                self.driver.sensor.acted(applied);
                applied
            }
        } else {
            self.manual()
        };
        let cost = t.elapsed().as_secs_f32() * 1000.;
        self.latency = if self.latency == 0. {
            cost
        } else {
            self.latency * 0.9 + cost * 0.1
        };
        self.peak = self.peak.max(cost);
        let jumping = self.course.jumps;
        let knocks = self.course.gusts + self.course.knocks;
        let passed = self.course.done;
        self.course.step(a);
        if self.course.jumps != jumping {
            self.flash_until = self.course.ticks + 5;
        }
        if self.course.gusts + self.course.knocks != knocks {
            self.cue_until = self.course.ticks + 6;
        }
        if a.mask & 1 != 0 && a.yaw.abs() >= 0.75 {
            self.turns += 1;
            if a.mask & 16 != 0 {
                self.together += 1;
            }
        }
        self.latest = a;
        self.course.paint(&mut self.frame);
        self.dirty = true;
        if self.course.state != State::Running {
            self.pause();
            self.event = Some(match self.course.state {
                State::Complete => format!(
                    "Финиш! Все шесть ворот за {:.1} секунды.",
                    self.course.ticks as f32 * DT
                ),
                State::WrongGate => "Промах. Можно повторить ту же трассу.".into(),
                _ => self.status(),
            });
        } else if self.auto && passed == 2 && self.course.done == 3 {
            self.event = Some("Половина позади.".into());
        }
    }
    fn update(&mut self, ui: &Ui) {
        self.update_at(ui, Instant::now());
    }
    fn update_at(&mut self, ui: &Ui, now: Instant) {
        if !self.active {
            return;
        }
        if !ui.input(|s| s.focused) {
            if !self.auto {
                self.pause();
                return;
            }
            self.clear_keys();
        } else if !self.auto && !ui.ctx().wants_keyboard_input() {
            keyboard_input(ui, &mut self.keys, &mut self.jump);
        } else {
            self.clear_keys();
        }
        if let Some(before) = self.prev.replace(now) {
            let dt = now.duration_since(before).as_secs_f32();
            if dt <= 0.35 {
                self.rest += dt;
            }
        }
        let n = (self.rest / DT).floor() as usize;
        self.rest = (self.rest - DT * n as f32).max(0.);
        for _ in 0..n.min(3) {
            self.step();
        }
        if self.active {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f32((DT - self.rest).max(0.001)));
        }
    }
    fn show(&mut self, ui: &mut Ui, width: f32) {
        let (rect, response, p) = canvas(
            ui,
            width,
            &self.frame,
            &mut self.dirty,
            &mut self.texture,
            "shiro-slalom",
        );
        let color = if self.course.goal == 0 { MINT } else { GOLD };
        let bg = Color32::from_rgba_unmultiplied(12, 21, 39, 227);
        let size = if width < 450. { 12. } else { 14. };
        let tag = |pos, align, text: String, ink| {
            let galley = p.layout_no_wrap(text, FontId::proportional(size), ink);
            let area = Align2::anchor_size(align, pos, galley.size() + vec2(18., 10.));
            p.rect_filled(area, 6., bg);
            p.galley(area.min + vec2(9., 5.), galley, ink);
        };
        tag(
            rect.min + vec2(8., 8.),
            Align2::LEFT_TOP,
            format!(
                "{} / {}    •    {:.1} с",
                self.course.done,
                GATES,
                self.course.ticks as f32 * DT
            ),
            LIGHT,
        );
        if width > 275. {
            tag(
                rect.right_top() + vec2(-8., 8.),
                Align2::RIGHT_TOP,
                self.goal().to_owned(),
                color,
            );
        }
        reticle(&p, rect);
        if self.cue_until > self.course.ticks {
            tag(
                rect.center_top() + vec2(0., 46.),
                Align2::CENTER_TOP,
                "Порыв ветра".into(),
                GOLD,
            );
        }
        if self.course.impact > 0 && self.course.ticks - self.course.impact < 9 {
            tag(
                rect.center_bottom() - vec2(0., 38.),
                Align2::CENTER_BOTTOM,
                "Касание планки".into(),
                GOLD,
            );
        }
        if !self.active && self.began {
            let r = Rect::from_center_size(rect.center(), vec2(width.min(282.) - 10., 57.));
            p.rect_filled(r, 11., bg);
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                self.label(),
                FontId::proportional(21.),
                LIGHT,
            );
        }
        if width > 255. {
            tag(
                rect.left_bottom() + vec2(8., -8.),
                Align2::LEFT_BOTTOM,
                self.label().to_string(),
                MINT,
            );
            tag(
                rect.right_bottom() + vec2(-8., -8.),
                Align2::RIGHT_BOTTOM,
                format!("{:+.1}°    {:+.1}°", self.latest.yaw, self.latest.pitch),
                LIGHT,
            );
        }
        if response.dragged() && self.active && !self.auto {
            let d = ui.input(|s| s.pointer.delta());
            self.mouse[0] += d.x * 98. / width;
            self.mouse[1] += d.y * 98. / width;
        }
    }
    pub fn page(&mut self, ui: &mut Ui) -> Option<String> {
        self.update(ui);
        let mut out = None;
        let h = ui.available_height();
        egui::ScrollArea::vertical().id_salt("shiro-slalom-page").auto_shrink([false,true]).show(ui,|ui|{
            ui.horizontal_wrapped(|ui|{
                let start=if self.active{"Пауза"}else if self.began&&self.course.state==State::Running{"Продолжить"}else{"Старт"};
                if ui.button(RichText::new(start).strong().color(MINT)).clicked(){
                    if self.active{self.pause();}else{self.begin(self.auto);}
                }
                if ui.button("Сначала").clicked(){self.restart(self.course.seed,self.course.goal);}
                if ui.button("Новая трасса").clicked(){self.restart(self.course.seed.wrapping_add(1),self.course.goal);}
                let mut ai=self.auto;
                ui.selectable_value(&mut ai,true,"Ведёт Ши́ро");
                ui.selectable_value(&mut ai,false,"Веду я");
                if ai!=self.auto{
                    self.reset_inputs();
                    self.driver.reset();
                    self.auto=ai;
                }
            });
            ui.horizontal_wrapped(|ui|{
                let mut goal=self.course.goal;
                ui.selectable_value(&mut goal,0,RichText::new("Бирюзовые").color(MINT));
                ui.selectable_value(&mut goal,1,RichText::new("Янтарные").color(GOLD));
                let level=ui.checkbox(&mut self.hard,"Узкие ворота").changed();
                let gust=ui.checkbox(&mut self.wind,"Порывы ветра").changed();
                if goal!=self.course.goal||level||gust{self.restart(self.course.seed,goal);}
            });
            if self.auto {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Задержка ввода").color(MUTED).size(13.))
                        .on_hover_text("Искусственная задержка движения и поворота внутри трассы. Изменение перезапускает забег.");
                    let before = (self.delay, self.compensate);
                    for (n, ms) in ["Нет", "50 мс", "100 мс"].into_iter().enumerate() {
                        ui.selectable_value(&mut self.delay, n, ms);
                    }
                    if self.delay != 0 {
                        ui.checkbox(&mut self.compensate,"Учитывать очередь")
                            .on_hover_text("Вторая сеть видит ещё не исполненные команды. Выключи для сравнения с первой на том же маршруте.");
                    }
                    if before != (self.delay, self.compensate) {
                        self.restart(self.course.seed, self.course.goal);
                    }
                });
            }
            ui.add_space(6.);
            let w=ui.available_width();
            let reserve=(if w<560.{264.}else{205.})+if !self.auto {0.}else if w<455.{69.}else{35.};
            let width=w.min((h-reserve).max(158.)*16./9.).clamp(16.,1152.);
            ui.vertical_centered(|ui|self.show(ui,width));
            ui.add_space(6.);
            egui::Frame::new().fill(PANEL).inner_margin(10).corner_radius(11).show(ui,|ui|{
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui|{
                    for (n,key) in ["W","S","A","D","Пробел","Бег"].into_iter().enumerate(){
                        let active=if n==4{self.flash_until>self.course.ticks}else{self.latest.mask&(1<<n)!=0};
                        let bg=if active{MINT}else{UNDER};
                        ui.label(RichText::new(format!(" {key} ")).monospace().size(13.).background_color(bg).color(if active{UNDER}else{MUTED}));
                    }
                    if self.auto{ui.label(RichText::new(format!("Решение  {:.2} мс",self.latency)).size(13.).color(MUTED))
                        .on_hover_text(format!("Максимум с начала забега {:.3} мс. Без отрисовки.",self.peak));}
                });
                ui.add_space(5.);
                ui.horizontal_wrapped(|ui|{
                    ui.label(RichText::new(format!("Планки  {}/3     Касания  {}     Бег с поворотом  {}     С прыжком  {}",
                        self.course.bars,self.course.faults,self.turns,self.together)).size(13.).color(LIGHT));
                    if ui.small_button("Итог").clicked(){out=Some(self.status());}
                });
                let hint=if self.auto {"Пройди ворота своего цвета. Красные планки нужно перепрыгнуть."}else{
                    "WASD — движение, пробел — прыжок, мышь с зажатой кнопкой или стрелки — взгляд."};
                ui.label(RichText::new(hint).size(13.).color(MUTED));
            });
        });
        out
    }
}
#[cfg(test)]
#[path = "slalom_tests.rs"]
mod tests;
