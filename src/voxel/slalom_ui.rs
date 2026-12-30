//! In-client closed-loop trial, isolated from Windows input.
use super::{
    canvas, keyboard_input,
    motion::Decision,
    optical::Sensor,
    pause_requested,
    render::Frame,
    reticle,
    slalom::{
        brain::{Driver, Head},
        cadence::{Cadence, VisualClock},
        lag::Pending,
        track::{State, Track, DT, GATES},
    },
    GOLD, LIGHT, MINT, MUTED, PANEL, UNDER,
};
use egui::{vec2, Align2, Color32, FontId, Rect, RichText, Ui};
use std::time::{Duration, Instant};

const MODEL: &[u8] = include_bytes!("../../models/slalom.bin");

const LAG_MODEL: &[u8] = include_bytes!("../../models/slalom_lag.bin");

const CADENCE_MODEL: &[u8] = include_bytes!("../../models/slalom_cadence.bin");
const CLOCK_POLICY: u32 = 6;

#[path = "slalom_optics.rs"]
mod optics;

#[path = "slalom_thread.rs"]
mod runner;

#[path = "slalom_timer.rs"]
mod timer;

fn jump_model() -> &'static timer::Clock {
    static MODEL: std::sync::OnceLock<timer::Clock> = std::sync::OnceLock::new();
    MODEL.get_or_init(|| timer::Clock::read(include_bytes!("../../models/gain_visual.bin")))
}

enum TargetRequest {
    Switch,
    Colour(usize),
    Alternate,
    Keep,
}

pub(super) struct Arena {
    lane: Option<runner::Lane>,
    pub parallel: bool,
    guard: std::sync::Arc<std::sync::atomic::AtomicU64>,
    #[cfg(test)]
    last_tick: Option<Instant>,
    pub active: bool,
    epoch: u64,
    pub event: Option<String>,
    course: Track,
    hard: bool,
    wind: bool,
    auto: bool,
    network: Head,
    delayed: Head,
    sparse: Head,
    economy: bool,
    optics: optics::Settings,
    calibration: Option<Box<Sensor>>,
    estimate: Option<f32>,
    jump_timer: Option<Box<timer::Visual>>,
    jump_note: Option<(u32, u8)>,
    cadence: Cadence,
    clock: VisualClock,
    seen: u32,
    first: usize,
    alternate: bool,
    next_goal: Option<usize>,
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
    #[cfg(test)]
    pub clock_samples: Option<Vec<[f32; 4]>>,
    #[cfg(test)]
    pub(in crate::voxel) optical_samples: Option<Vec<[f32; 12]>>,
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
            lane: None,
            parallel: true,
            guard: Default::default(),
            #[cfg(test)]
            last_tick: None,
            active: false,
            epoch: 0,
            event: None,
            course: track,
            hard: true,
            wind: true,
            auto: true,
            network: Head::read(MODEL).expect("slalom weights"),
            delayed: Head::read(LAG_MODEL).expect("delayed slalom weights"),
            sparse: Head::read(CADENCE_MODEL).expect("two-rate slalom weights"),
            economy: false,
            optics: optics::Settings::default(),
            calibration: None,
            estimate: None,
            jump_timer: None,
            jump_note: None,
            cadence: Cadence::default(),
            clock: VisualClock::default(),
            first: 0,
            seen: 0,
            alternate: false,
            next_goal: None,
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
            #[cfg(test)]
            clock_samples: None,
            #[cfg(test)]
            optical_samples: None,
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
        self.clock.reset();
        self.cadence.reset();
        self.calibration = None;
        self.jump_timer = None;
        self.jump_note = None;
        self.next_goal = None;
        self.latest = Decision::default();
    }
    pub fn pause(&mut self) {
        self.halt_worker();
        self.active = false;
        self.prev = None;
        self.rest = 0.;
        self.reset_inputs();
        self.flash_until = 0;
        self.event = None;
    }
    fn restart(&mut self, seed: u32, goal: usize) {
        self.pause();
        self.first = goal;
        self.seen = 0;
        self.estimate = None;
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
            self.restart(self.course.seed, self.first);
        }
        self.pause();
        if auto != self.auto || self.economy {
            self.driver.reset();
        }
        self.began = true;
        self.estimate = None;
        self.epoch = self.epoch.saturating_add(1);
        self.auto = auto;
        self.active = true;
    }
    fn goal(&self) -> &'static str {
        Self::colour(self.course.goal)
    }
    fn colour(goal: usize) -> &'static str {
        if goal == 0 {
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
    pub fn active_session(&self) -> u64 {
        if self.active && self.auto {
            self.epoch
        } else {
            0
        }
    }

    /// A turn that began during this race may finish after the last
    /// gate. Only immutable counters remain accessible through this route.
    pub fn recap(&self, session: u64, words: &str, vote: Option<u64>) -> Option<String> {
        if !self.began
            || !self.auto
            || self.active
            || self.epoch != session
            || session == 0
            || self.course.state == State::Running
        {
            return None;
        }
        let request = match vote {
            Some(0) => "какой цвет",
            Some(1) => "сколько осталось",
            Some(2) => "сколько прыжков",
            Some(3) => "как успехи",
            Some(_) => return None,
            None => words,
        };
        match request {
            "сколько прыжков" | "сколько раз прыгнула" => {
                Some(format!("Прыжков за забег — {}.", self.course.jumps))
            }
            "сколько осталось"
            | "сколько еще"
            | "сколько еще ворот"
            | "сколько ворот осталось"
            | "далеко еще"
            | "сколько осталось ворот" => {
                Some(if self.course.state == State::Complete {
                    self.left().into()
                } else {
                    self.status()
                })
            }
            "какой цвет"
            | "какой сейчас цвет"
            | "какого цвета ворота"
            | "какие ворота"
            | "какие сейчас ворота" => {
                Some(format!("В конце цель была — {} ворота.", self.goal()))
            }
            "как успехи" | "статус" | "результат" | "счет" => {
                Some(self.status())
            }
            _ => None,
        }
    }

    #[cfg(test)]
    pub fn finish_for_test(&mut self) {
        self.pause();
        self.course.done = GATES;
        self.course.state = State::Complete;
    }

    pub fn context(&self) -> [u32; 6] {
        [
            self.course.done as u32,
            self.course.jumps,
            self.course.faults,
            self.course.goal as u32,
            self.alternate as u32,
            self.course.ticks,
        ]
    }

    #[cfg(test)]
    pub fn diagnostics(&self) -> [u32; 6] {
        [
            self.course.ticks,
            self.seen,
            self.turns,
            self.together,
            self.latest.mask as u32,
            self.course.state as u32,
        ]
    }

    #[cfg(test)]
    pub fn test_options(&mut self, delay: usize, economy: bool) {
        self.delay = delay;
        self.economy = economy;
    }

    pub fn assessment(&self) -> Option<&'static str> {
        if !self.began {
            return None;
        }
        match self.course.state {
            State::Complete => Some("success"),
            State::Running if self.active => Some("running"),
            State::Running => Some("paused"),
            _ => Some("failure"),
        }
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
        let progress = match self.course.done {
            0 => "Впереди шесть ворот.",
            1 => "Пройдены первые ворота.",
            2 => "Позади двое ворот из шести.",
            3 => "Половина ворот уже позади.",
            4 => "Позади четверо ворот из шести.",
            5 => "Остались последние ворота.",
            _ => "Все шесть ворот пройдены.",
        };
        if self.active {
            return format!("{} Сейчас цель — {} ворота.", progress, self.goal());
        }
        format!("{}. {}", self.label(), progress)
    }
    fn queue_goal(&mut self, goal: usize) -> String {
        if self.course.done + 1 >= GATES {
            return "Уже последние ворота. Цвет менять поздно.".into();
        }
        self.alternate = false;
        self.next_goal = Some(goal);
        self.send_goal();
        format!("После этих ворот выбираю {}.", Self::colour(goal))
    }
    fn left(&self) -> &'static str {
        match GATES.saturating_sub(self.course.done) {
            0 => "Всё, финиш!",
            1 => "Остались одни ворота.",
            2 => "Ещё двое ворот.",
            3 => "Ещё трое ворот.",
            4 => "Осталось четверо ворот.",
            5 => "Осталось пять ворот.",
            _ => "Впереди шесть ворот.",
        }
    }
    pub fn live_reply(&mut self, text: &str, typed_or_scored: bool) -> Option<String> {
        self.receive();
        match text {
            "какой цвет"
            | "какой сейчас цвет"
            | "куда бежишь"
            | "какого цвета ворота"
            | "какие ворота"
            | "куда сейчас"
            | "какие сейчас ворота"
                if self.course.state == State::Running =>
            {
                Some(format!("Сейчас {} ворота.", self.goal()))
            }
            "сколько осталось"
            | "сколько еще"
            | "сколько еще ворот"
            | "сколько ворот осталось"
            | "далеко еще"
            | "сколько осталось ворот" => Some(self.left().into()),
            "сколько прыжков" | "сколько раз прыгнула" => {
                Some(format!("Прыжков за забег — {}.", self.course.jumps))
            }
            _ if !self.active => None,
            _ => {
                let request = match text {
                    "смени цвет"
                    | "поменяй цвет"
                    | "другой цвет"
                    | "смени ворота"
                    | "другие ворота"
                    | "поменяй ворота" => TargetRequest::Switch,
                    "теперь бирюзовые"
                    | "дальше бирюзовые"
                    | "теперь бирюзовые ворота"
                    | "дальше бирюзовые ворота"
                    | "выбери бирюзовые" => TargetRequest::Colour(0),
                    "теперь янтарные"
                    | "дальше янтарные"
                    | "теперь янтарные ворота"
                    | "дальше янтарные ворота"
                    | "выбери янтарные" => TargetRequest::Colour(1),
                    "чередуй цвета"
                    | "чередуй"
                    | "по очереди"
                    | "чередуй ворота"
                    | "меняй цвета"
                    | "чередуй цвет" => TargetRequest::Alternate,
                    "оставь этот цвет" | "оставь цвет" | "один цвет" => {
                        TargetRequest::Keep
                    }
                    _ => return None,
                };
                if !typed_or_scored {
                    return Some("Не уверена, что расслышала. Повторишь?".into());
                }
                match request {
                    TargetRequest::Switch => Some(self.queue_goal(self.course.goal ^ 1)),
                    TargetRequest::Colour(c) => Some(self.queue_goal(c)),
                    TargetRequest::Alternate => {
                        if self.course.done + 1 >= GATES {
                            return Some("Уже последние ворота.".into());
                        }
                        self.next_goal = None;
                        self.alternate = true;
                        self.send_goal();
                        Some("Хорошо, буду чередовать.".into())
                    }
                    TargetRequest::Keep => {
                        self.alternate = false;
                        self.next_goal = None;
                        self.send_goal();
                        Some(format!("Оставляю {}.", self.goal()))
                    }
                }
            }
        }
    }
    pub fn command(&mut self, text: &str) -> String {
        let has = |term: &str| text.contains(term);
        if pause_requested(text) || text.split_whitespace().any(|s| s == "не") {
            self.pause();
            return "Ставлю забег на паузу.".into();
        }
        if let Some(s) = self.live_reply(text, true) {
            return s;
        }
        if text.split_whitespace().any(Self::question_or_note) {
            return self.status();
        }
        if has("нов") && (has("трасс") || has("маршрут")) {
            self.restart(self.course.seed.wrapping_add(1), self.first);
        }
        let goal = if has("янтар") || has("оранж") {
            1
        } else if has("бирюз") || has("зелен") {
            0
        } else if has("заново") || has("повтор") {
            self.first
        } else {
            self.course.goal
        };
        if self.active && goal != self.course.goal && !has("заново") && !has("повтор") {
            return if Self::requested(text) {
                self.queue_goal(goal)
            } else {
                self.status()
            };
        }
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
        #[cfg(test)]
        let tick_start = Instant::now();
        let sparse = self.auto && self.economy;
        let fresh = !sparse || self.clock.next(self.driver.out[7], CLOCK_POLICY);
        if self.auto && fresh {
            self.seen += 1;
            if sparse && self.course.ticks > 0 {
                self.course.paint(&mut self.frame);
                self.dirty = true;
            }
        }
        let t = Instant::now();
        if sparse && self.optics.adapt && fresh {
            let sensor = self
                .calibration
                .get_or_insert_with(|| Box::new(Sensor::new()));
            let _ = sensor.observe(&self.frame.rgb);
            self.estimate = Some(sensor.scale());
        }
        let a = if sparse {
            self.cadence.decide(
                &mut self.driver,
                &self.sparse,
                fresh.then_some(self.frame.rgb.as_slice()),
                self.course.goal,
                &mut self.pending,
                self.delay,
            )
        } else if self.auto {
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
        // Adjust at the actuator, never on a pending action or manual input.
        let mut a = match &mut self.calibration {
            Some(sensor) if sparse && self.optics.adapt => sensor.apply(a),
            _ => a,
        };
        if sparse && self.optics.retime {
            // Only visual history and previously requested controls are
            // visible to the clock. The environment applies lost steps later.
            let timer = self.jump_timer.get_or_insert_with(Default::default);
            timer.observe(&self.driver, a, fresh);
            let (mask, request) =
                timer.command(jump_model(), a, self.delay, self.estimate.unwrap_or(1.), 0.);
            a.mask = mask;
            if let Some((_, _, wait)) = request {
                self.jump_note = Some((self.course.ticks, wait));
            }
        }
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
        // Only the private simulator applies the disturbance. The estimator
        // cannot inspect the selected factor, tick, seed or true sensitivity.
        let base = self.course.scale;
        if sparse {
            self.course.scale *= self.optics.factor(self.course.seed, self.course.ticks);
            if self
                .optics
                .drops_sprint(self.course.seed, self.course.ticks)
            {
                a.mask &= !32;
            }
        }
        #[cfg(test)]
        let target = self.course.goal;
        self.course.step(a);
        #[cfg(test)]
        if let Some(samples) = &mut self.optical_samples {
            samples.push([
                self.course.ticks as f32,
                self.course.scale,
                self.estimate.unwrap_or(1.),
                target as f32,
                self.course.done as f32,
                self.course.jumps as f32,
                a.mask as f32,
                a.yaw,
                a.pitch,
                self.course.gusts as f32,
                self.course.knocks as f32,
                self.course.faults as f32,
            ]);
        }
        self.course.scale = base;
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
        // The colour token changes at the boundary. The eye will see the
        // new instruction with the next real frame, exactly as in training.
        if passed != self.course.done && self.course.state == State::Running {
            if let Some(goal) = self.next_goal.take() {
                self.course.goal = goal;
            } else if self.alternate {
                self.course.goal ^= 1;
            }
        }
        if !sparse || self.course.state != State::Running {
            self.course.paint(&mut self.frame);
            self.dirty = true;
        }
        #[cfg(test)]
        if let Some(samples) = &mut self.clock_samples {
            samples.push([
                if fresh { 1. } else { 0. },
                cost,
                tick_start.elapsed().as_secs_f32() * 1000.,
                self.last_tick
                    .replace(tick_start)
                    .map_or(0., |p| tick_start.duration_since(p).as_secs_f32() * 1000.),
            ]);
        }
        if self.course.state != State::Running {
            self.pause();
            self.event = Some(match self.course.state {
                State::Complete => "Финиш! Я прошла все шесть ворот!".to_string(),
                State::WrongGate => "Промах. Можно повторить ту же трассу.".into(),
                _ => self.status(),
            });
        } else if self.auto && passed == 2 && self.course.done == 3 {
            self.event = Some("Половина позади.".into());
        }
    }
    fn update(&mut self, ui: &Ui) {
        self.receive();
        if self.active && self.auto && self.parallel {
            if self.lane.is_none() {
                self.lane = runner::Lane::start(self);
                if self.lane.is_none() {
                    self.parallel = false;
                    self.prev = None;
                }
            }
            if self.lane.is_some() {
                ui.ctx().request_repaint_after(Duration::from_millis(24));
                return;
            }
        }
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
                if ui.button("Сначала").clicked(){self.restart(self.course.seed,self.first);}
                if ui.button("Новая трасса").clicked(){self.restart(self.course.seed.wrapping_add(1),self.first);}
                let mut ai=self.auto;
                ui.selectable_value(&mut ai,true,"Ведёт Ши́ро");
                ui.selectable_value(&mut ai,false,"Веду я");
                if ai!=self.auto{
                    self.halt_worker();
                    self.reset_inputs();
                    self.driver.reset();
                    self.auto=ai;
                    self.epoch=self.epoch.saturating_add(1);
                }
            });
            ui.horizontal_wrapped(|ui|{
                let mut goal=self.next_goal.unwrap_or(self.course.goal);
                let shown=goal;
                ui.selectable_value(&mut goal,0,RichText::new("Бирюзовые").color(MINT));
                ui.selectable_value(&mut goal,1,RichText::new("Янтарные").color(GOLD));
                let level=ui.checkbox(&mut self.hard,"Узкие ворота").changed();
                let gust=ui.checkbox(&mut self.wind,"Порывы ветра").changed();
                if goal!=shown {
                    if self.active {out=Some(self.queue_goal(goal));}
                    else {self.restart(self.course.seed,goal);}
                } else if level||gust{self.restart(self.course.seed,self.first);}
                if ui.checkbox(&mut self.alternate,"Чередовать").on_hover_text("Менять цель после каждых пройденных ворот").changed(){
                    self.next_goal=None;
                    self.send_goal();
                }
            });
            if self.auto {
                ui.horizontal_wrapped(|ui| {
                    if ui.checkbox(&mut self.parallel,"Отдельный поток")
                        .on_hover_text("Движение и повороты продолжаются, пока окно рисует кадр. F9 останавливает забег.")
                        .changed(){
                        self.halt_worker();
                        self.prev=None;
                        self.rest=0.;
                        self.reset_inputs();
                        self.driver.reset();
                        self.epoch=self.epoch.saturating_add(1);
                    }
                    ui.label(RichText::new("Задержка ввода").color(MUTED).size(13.))
                        .on_hover_text("Искусственная задержка движения и поворота внутри трассы. Изменение перезапускает забег.");
                    let before = (self.delay, self.compensate, self.economy);
                    for (n, ms) in ["Нет", "50 мс", "100 мс"].into_iter().enumerate() {
                        ui.selectable_value(&mut self.delay, n, ms);
                    }
                    ui.checkbox(&mut self.economy,"Экономить кадры")
                        .on_hover_text("Ши́ро оценивает расстояние до ворот и запрашивает от 5 до 20 кадров в секунду. Команды пересчитывает 20 раз в секунду с учётом очереди.");
                    if self.delay != 0 && !self.economy {
                        ui.checkbox(&mut self.compensate,"Учитывать очередь")
                            .on_hover_text("Вторая сеть видит ещё не исполненные команды. Выключи для сравнения с первой на том же маршруте.");
                    }
                    if before != (self.delay, self.compensate, self.economy) {
                        if !self.economy {
                            self.optics = optics::Settings::default();
                        }
                        self.restart(self.course.seed, self.first);
                    }
                });
                if self.economy {
                    self.optical_controls(ui);
                }
            }
            ui.add_space(6.);
            let w=ui.available_width();
            let reserve=(if w<560.{264.}else{205.})+if !self.auto {0.}else if w<610.{70.}else{35.}+if self.auto && self.economy {62.}else{0.};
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
                    ui.label(RichText::new(format!("Планки  {}     Касания  {}     Бег с поворотом  {}     С прыжком  {}",
                        self.course.bars,self.course.faults,self.turns,self.together)).size(13.).color(LIGHT));
                    if ui.small_button("Итог").clicked(){out=Some(self.status());}
                });
                if self.economy && self.auto {
                    ui.horizontal_wrapped(|ui|{
                        ui.label(RichText::new(format!("Кадров  {}     Решений  {}",self.seen,self.course.ticks)).size(13.).color(MINT))
                            .on_hover_text("Сколько раз модель запросила изображение и сколько раз выбрала действие с начала забега.");
                        if let Some(next)=self.next_goal {
                            ui.label(format!("Дальше — {}",Self::colour(next)));
                        }
                    });
                }
                let hint=if self.auto {"Во время забега скажи «чередуй цвета» или спроси «сколько осталось?»."}else{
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
