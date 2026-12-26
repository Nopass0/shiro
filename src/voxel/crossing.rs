//! Footbridge challenge. The controls see the same RGB as the player before
//! reticles and UI text, plus the delayed result of the previous interaction.
#[path = "crossing/draw.rs"]
mod draw;
#[cfg(test)]
#[path = "crossing/experience.rs"]
mod experience;
#[path = "crossing/world.rs"]
mod world;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bundle = 1,
    Joint,
    Beacon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Response {
    None,
    Collected,
    Extended,
    Miss,
    Fall,
    Returned,
    Lit,
}

#[path = "crossing/control.rs"]
mod control;
#[cfg(test)]
#[path = "crossing/results.rs"]
mod results;

#[path = "crossing/ui.rs"]
mod ui;

use super::{
    pause_requested,
    render::Frame,
    scene::{Input, Rng, DT},
};
use control::Builder;
use std::time::Instant;
use world::{Level, Runner};

pub(super) struct Challenge {
    level: Level,
    run: Runner,
    frame: Frame,
    pilot: Builder,
    long: bool,
    pub running: bool,
    auto: bool,
    learn: bool,
    guide: bool,
    pub notice: String,
    pub event: Option<String>,
    texture: Option<egui::TextureHandle>,
    dirty: bool,
    last: Option<Instant>,
    fraction: f32,
    keys: [bool; 8],
    select: bool,
    impulse: Option<(Input, f32)>,
    cost_ms: f32,
    guard: Guard,
}

impl Challenge {
    pub fn new(seed: u32) -> Self {
        let level = Level::new(seed, false);
        let run = Runner::new(&level);
        let mut frame = Frame::new();
        draw::render(&mut frame, &level, &run);
        Self {
            level,
            run,
            frame,
            pilot: Builder::default(),
            long: false,
            running: false,
            auto: true,
            learn: true,
            guide: true,
            notice: "Собери доски, наведи прицел на розовый замок и построй мост к маяку.".into(),
            event: None,
            texture: None,
            dirty: true,
            last: None,
            fraction: 0.,
            keys: [false; 8],
            select: false,
            impulse: None,
            cost_ms: 0.,
            guard: Guard::default(),
        }
    }
    pub fn brief(&self) -> [u32; 4] {
        [
            self.run.points(),
            self.run.attempts,
            self.run.errors,
            u32::from(self.running),
        ]
    }
    pub fn status(&self) -> String {
        let state = if self.run.lit {
            "Маяк зажжён."
        } else if !self.running {
            "Игра на паузе."
        } else if !self.auto {
            "Управление у тебя."
        } else {
            match self.pilot.goal {
                Kind::Bundle => "Ищу связки досок.",
                Kind::Joint => "Строю мост.",
                Kind::Beacon => "Иду к маяку.",
            }
        };
        format!(
            "{state} Досок в запасе — {}. Секций моста — {} из {}. Падений — {}. Время — {:.1} с.",
            self.run.in_bag(),
            self.run.built,
            self.level.bundles.len(),
            self.run.falls,
            self.run.elapsed
        )
    }
    fn release(&mut self) {
        self.keys = [false; 8];
        self.select = false;
        self.impulse = None;
        self.event = None;
        self.last = None;
        self.fraction = 0.;
    }
    pub fn pause(&mut self) {
        self.running = false;
        self.release();
        self.notice = "Пауза. Доски и секции моста сохранены в этой игре.".into();
    }
    fn reset(&mut self, shuffle: bool) {
        self.pause();
        let seed = if shuffle {
            Rng(self.level.seed).bits()
        } else {
            self.level.seed
        };
        self.level = Level::new(seed, self.long);
        self.run = Runner::new(&self.level);
        self.pilot.restart(true);
        self.cost_ms = 0.;
        self.guard = Guard::default();
        self.redraw();
    }
    fn redraw(&mut self) {
        draw::render(&mut self.frame, &self.level, &self.run);
        self.dirty = true;
    }
    fn start(&mut self, auto: bool) -> String {
        if self.run.lit {
            self.reset(false);
        }
        self.release();
        if auto != self.auto {
            self.pilot.clear();
        }
        self.auto = auto;
        self.running = true;
        self.guard = Guard::default();
        if !auto {
            "Управление у тебя. Пробел подбирает доски, кладёт секцию или зажигает маяк.".into()
        } else if self.run.points() > 0 {
            self.status()
        } else {
            "Соберу доски, построю мост через пролив и зажгу маяк на другом берегу.".into()
        }
    }
    pub fn command(&mut self, words: &str, request: bool) -> String {
        let has = |parts: &[&str]| parts.iter().any(|s| words.contains(s));
        let manual = has(&[
            "дай управление",
            "ручное управление",
            "я сам",
            "я играю",
            "веду я",
            "выключи автопилот",
            "передай управление",
        ]);
        let off = has(&[
            "отключи обучение",
            "выключи обучение",
            "не учись",
            "не обучайся",
            "без обучения",
        ]);
        let on = has(&["включи обучение", "учись", "с обучением"]);
        let result = if pause_requested(words)
            || has(&["не строй", "не собирай", "не переходи", "прекрати строить"])
        {
            self.pause();
            self.notice.clone()
        } else if off && !request {
            self.learn = false;
            "Отключила обучение в игре с мостом.".into()
        } else if words.split_whitespace().any(|w| w == "не") {
            "Оставлю игру без изменений.".into()
        } else if has(&["сбрось опыт", "сбросить опыт", "забудь опыт"])
        {
            self.pilot.forget();
            "Сбросила поправки за сеанс. Мост остаётся на месте.".into()
        } else if on && !request {
            self.learn = true;
            "Буду уточнять момент действия после своих попыток.".into()
        } else if request {
            if off || on {
                self.learn = !off;
            }
            let long = if has(&["длинн", "сложн", "узк"]) {
                true
            } else if has(&["коротк", "обычн", "прост"]) {
                false
            } else {
                self.long
            };
            if long != self.long || has(&["заново", "сначала", "новый мост"])
            {
                self.long = long;
                self.reset(has(&["новый мост"]));
            }
            self.start(!manual)
        } else if has(&[
            "новый мир",
            "другой мир",
            "другая карта",
            "новые острова",
            "новая игра",
            "заново",
            "начни снова",
            "сначала",
        ]) {
            self.reset(!has(&["заново", "начни снова", "сначала"]));
            self.start(self.auto)
        } else if manual {
            self.start(false)
        } else if has(&[
            "играй сама",
            "автопилот",
            "веди сама",
            "ты играешь",
            "сама играй",
            "строй дальше",
        ]) {
            self.start(true)
        } else if has(&[
            "выбери",
            "подбери",
            "возьми",
            "поставь секцию",
            "положи",
            "активируй",
            "зажги",
        ]) {
            self.start(false);
            self.select = true;
            "Проверяю, до чего можно дотянуться.".into()
        } else if has(&["вперед", "назад", "вправо", "влево", "вверх", "вниз"])
        {
            self.start(false);
            let mut a = Input::default();
            let axis = |plus: &str, minus: &str| {
                f32::from(words.contains(plus)) - f32::from(words.contains(minus))
            };
            a.ahead = axis("вперед", "назад");
            a.tilt = axis("вверх", "вниз");
            if has(&["смести", "в сторону"]) {
                a.slide = axis("вправо", "влево");
            } else {
                a.turn = axis("вправо", "влево") * 1.55;
            }
            self.impulse = Some((a, 0.3));
            "Выполняю движение.".into()
        } else if has(&["старт", "начни", "продолж", "запусти", "играй"])
        {
            self.start(self.auto)
        } else {
            "Скажи «построй мост», «дай управление», «пауза» или «вернись к полёту».".into()
        };
        self.notice.clone_from(&result);
        result
    }
    fn manual(&mut self) -> Input {
        let mut a = if let Some((action, left)) = self.impulse {
            self.impulse = (left > DT).then_some((action, left - DT));
            action
        } else {
            let axis = |a: usize, b: usize| f32::from(self.keys[a]) - f32::from(self.keys[b]);
            Input {
                ahead: axis(0, 1),
                slide: axis(3, 2),
                turn: axis(5, 4) * 1.52,
                tilt: axis(6, 7) * 1.12,
                select: false,
            }
        };
        a.select = std::mem::take(&mut self.select);
        a
    }
    fn step(&mut self) {
        if !self.running {
            return;
        }
        let goal = self.pilot.goal;
        let action = if self.auto {
            let start = Instant::now();
            let choice = self.pilot.decide(&self.frame.rgb, DT);
            let ms = start.elapsed().as_secs_f32() * 1000.;
            self.cost_ms = if self.cost_ms == 0. {
                ms
            } else {
                self.cost_ms * 0.89 + ms * 0.11
            };
            choice
        } else {
            self.manual()
        };
        let event = self.run.advance(&self.level, action, DT);
        self.pilot.feedback(event, self.auto && self.learn);
        let message = match event {
            Response::Lit => {
                self.running = false;
                self.last = None;
                Some("Мост готов, я на другом берегу. Маяк зажжён!")
            }
            Response::Fall => Some("Сорвалась в пролив. Вернусь на причал."),
            Response::Returned => Some("Снова на берегу. Построенные секции на месте."),
            Response::Miss if self.run.errors == 1 => {
                Some("Промах. Нужно подойти ближе и навести прицел.")
            }
            Response::Collected if self.run.points() == 1 => Some("Есть первая связка досок!"),
            Response::Extended if self.run.in_bag() == 0 => {
                Some("Доски уложены. Проверю путь к маяку.")
            }
            Response::Extended if self.run.built == 1 => Some("Первая секция держится. Продолжаю."),
            Response::None
                if self.auto && goal != self.pilot.goal && self.pilot.goal == Kind::Joint =>
            {
                Some("Осмотрела берег. Ищу место для моста.")
            }
            _ => None,
        };
        if let Some(line) = message {
            self.notice = line.to_owned();
            self.event = Some(self.notice.clone());
        }
        if self.auto && self.guard.stop(event) {
            self.pause();
            self.notice =
                "Не получается продолжить. Поставила игру на паузу, можно взять управление.".into();
            self.event = Some(self.notice.clone());
        }
        self.redraw();
    }
}

// Shared by UI and benchmarks. Releasing/reacquiring control starts a new
// budget and does not reset the visible count of earlier failed attempts.
#[derive(Default)]
struct Guard {
    idle: u32,
    errors: u8,
}

impl Guard {
    fn stop(&mut self, event: Response) -> bool {
        self.idle += 1;
        match event {
            Response::Collected | Response::Extended | Response::Lit => *self = Self::default(),
            Response::Miss | Response::Fall => self.errors += 1,
            _ => {}
        }
        self.idle >= 660 || self.errors >= 5
    }
}

#[cfg(test)]
#[path = "crossing/checks.rs"]
mod checks;
