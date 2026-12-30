//! Moving targets inside Ши́ро. An explicit Start opens one isolated voice
//! session. Input is consumed here and cannot enter the desktop dispatcher.
use super::{pause_requested, RaceInput};
use shiro_chase::{
    relay::{Config, Series, Status, GOALS},
    scene::Action,
    trial::{Rate, State},
};
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    Arc,
};
#[cfg(test)]
use std::time::Instant;

#[path = "beacons/runner.rs"]
mod runner;
#[cfg(test)]
#[path = "beacons/tests.rs"]
mod tests;
#[path = "beacons/view.rs"]
mod view;

const NAMES: [&str; 6] = [
    "Бирюзовое кольцо",
    "Бирюзовый плюс",
    "Жёлтое кольцо",
    "Жёлтый плюс",
    "Алое кольцо",
    "Алый плюс",
];
// Shared only with shira/beacons_ear.py. Slalom epochs start at 1.
// Within a process, closing and reopening the tab cannot recycle a session.
const SCOPE: u64 = 1 << 52;
static NEXT: AtomicU64 = AtomicU64::new(1);

pub(super) struct Arena {
    cfg: Config,
    epoch: u64,
    lane: Option<runner::Runner>,
    guard: Arc<AtomicU64>,
    view: Status,
    pending: Option<(u64, u8)>,
    pixels: Vec<u8>,
    dirty: bool,
    texture: Option<egui::TextureHandle>,
    notice: String,
    pub event: Option<String>,
    #[cfg(test)]
    samples: Vec<(Instant, Status, f64)>,
}

impl Arena {
    pub fn new() -> Self {
        let cfg = Config {
            seed: 1_046_201,
            rate: Rate::Mixed,
            varied: false,
            walk: false,
        };
        let preview = Series::new(cfg);
        Self {
            cfg,
            view: preview.status(),
            pixels: preview.pixels().to_vec(),
            epoch: 0,
            lane: None,
            guard: Arc::new(AtomicU64::new(0)),
            pending: None,
            dirty: true,
            texture: None,
            notice: String::new(),
            event: None,
            #[cfg(test)]
            samples: Vec::new(),
        }
    }

    pub fn set_guard(&mut self, guard: &Arc<AtomicU64>) {
        if !Arc::ptr_eq(guard, &self.guard) {
            if self.lane.is_some() {
                self.stop();
            }
            self.guard = guard.clone();
        }
    }

    fn preview(&mut self) {
        self.stop();
        self.epoch = 0;
        self.notice.clear();
        let preview = Series::new(self.cfg);
        self.pixels.copy_from_slice(preview.pixels());
        self.dirty = true;
        self.view = preview.status();
    }

    #[cfg(test)]
    pub(super) fn test_start(&mut self, rate: Rate) {
        self.cfg.rate = rate;
        self.start();
    }

    fn start(&mut self) {
        self.preview();
        #[cfg(test)]
        self.samples.clear();
        let Some(lane) = runner::Runner::launch(self.cfg, self.guard.clone()) else {
            self.notice = "Не удалось запустить управление. Попробуй ещё раз.".into();
            return;
        };
        self.epoch = SCOPE | NEXT.fetch_add(1, Relaxed);
        self.lane = Some(lane);
        self.notice = "Смотрю на картинку и ищу первый маяк.".into();
    }

    pub fn active_session(&self) -> u64 {
        if self.lane.as_ref().is_some_and(|l| l.current(&self.guard)) {
            self.epoch
        } else {
            0
        }
    }

    pub fn stop(&mut self) {
        if let Some(lane) = self.lane.take() {
            #[cfg(test)]
            lane.drain(&mut self.samples);
            drop(lane);
            self.notice = "Серия остановлена. Управление отпущено.".into();
        }
        self.pending = None;
        self.view.action = Action::default();
        self.event = None;
    }

    pub(super) fn update(&mut self) {
        let Some(lane) = self.lane.as_ref() else {
            return;
        };
        if !lane.current(&self.guard) {
            self.stop();
            return;
        }
        let Some(view) = lane.read(self.view.frame, &mut self.pixels) else {
            self.stop();
            self.notice = "Управление прервано из-за задержки. Начни новую серию.".into();
            return;
        };
        #[cfg(test)]
        lane.drain(&mut self.samples);
        self.dirty |= view.frame != self.view.frame;
        self.view = view;
        if let Some((revision, goal)) = self.pending {
            if revision == view.revision {
                self.pending = None;
                self.notice = format!("Приняла цель «{}».", NAMES[goal as usize]);
            }
        }
        if view.state != State::Active {
            self.stop();
            self.notice = self.status();
            self.event = Some(self.notice.clone());
        }
    }

    pub fn assessment(&self) -> Option<&'static str> {
        if self.epoch == 0 {
            return None;
        }
        Some(match self.view.state {
            State::Done => "success",
            State::Active if self.active_session() != 0 => "running",
            State::Active => "paused",
            _ => "failure",
        })
    }

    pub fn brief(&self) -> [u32; 4] {
        [
            self.view.hits,
            self.view.jumps,
            self.view.mistakes,
            u32::from(self.active_session() != 0),
        ]
    }

    pub fn status(&self) -> String {
        let note = match self.view.state {
            State::Done => "Все маяки собраны!",
            State::Expired => "Не успела закончить раунд.",
            State::Interrupted => "Пропало изображение. Я остановилась.",
            State::Active if self.active_session() != 0 => "Я на трассе.",
            State::Active if self.epoch == 0 => return "Маяки. Нажми «Начать серию».".into(),
            State::Active => "Я остановилась.",
        };
        format!("{note} Собрано {} из {GOALS}.", self.view.hits)
    }

    fn order(&mut self, goal: u8) -> String {
        let Some(rev) = self.lane.as_mut().and_then(|l| l.order(&self.guard, goal)) else {
            return "Эта серия уже закончилась.".into();
        };
        self.pending = Some((rev, goal));
        self.notice = format!("Новая цель — {}.", NAMES[goal as usize].to_lowercase());
        self.notice.clone()
    }

    fn response(&self, code: u64) -> Option<String> {
        match code {
            108 if self.active_session() != 0 => {
                let id = self.pending.map_or(self.view.goal, |(_, goal)| goal);
                Some(format!("Ищу {}.", NAMES[id as usize].to_lowercase()))
            }
            108 | 109 => Some(self.status()),
            110 => Some(format!("Прыжков — {}.", self.view.jumps)),
            _ => None,
        }
    }

    pub fn recap(&self, epoch: u64, words: &str, vote: Option<u64>) -> Option<String> {
        if self.epoch == 0
            || self.epoch != epoch
            || self.view.state == State::Active
            || pause_requested(words)
            || negated(words)
        {
            return None;
        }
        self.response(vote.or_else(|| question(words))?)
    }

    pub fn answer(&mut self, words: &str, source: RaceInput) -> String {
        self.update();
        let word = words.trim_end_matches(['.', '?', '!']).trim();
        if pause_requested(word) || matches!(source, RaceInput::Speech(Some(111))) {
            self.stop();
            return self.status();
        }
        if negated(word) {
            return "Цель не меняю.".into();
        }
        let cue = match source {
            RaceInput::Typed => typed(word),
            // Even a perfect transcript cannot authorize a target change.
            RaceInput::Speech(vote) => vote.or_else(|| question(word)),
        };
        match cue {
            Some(code @ 100..=105) => self.order((code - 100) as u8),
            Some(code @ 108..=110) => self.response(code).unwrap(),
            _ => "Не разобрала. Назови цвет и форму, например «теперь жёлтый плюс».".into(),
        }
    }

    #[cfg(test)]
    pub(super) fn trace(&mut self) -> Vec<(Instant, Status, f64)> {
        self.update();
        std::mem::take(&mut self.samples)
    }
}

fn negated(words: &str) -> bool {
    words
        .split_whitespace()
        .any(|w| matches!(w, "не" | "нет" | "ни" | "никогда" | "без" | "нельзя"))
}

fn question(words: &str) -> Option<u64> {
    match words {
        "какая цель" | "что ты ищешь" | "куда бежишь" | "какой сейчас цвет" => {
            Some(108)
        }
        "сколько осталось"
        | "сколько уже собрала"
        | "как успехи"
        | "сколько собрала"
        | "результат"
        | "статус" => Some(109),
        "сколько прыжков" | "сколько раз прыгнула" => Some(110),
        _ => None,
    }
}

fn typed(words: &str) -> Option<u64> {
    if let Some(q) = question(words) {
        return Some(q);
    }
    let (verb, target) = words.split_once(' ')?;
    if !matches!(verb, "теперь" | "выбери" | "дальше") {
        return None;
    }
    Some(match target {
        "бирюзовое кольцо" => 100,
        "бирюзовый плюс" => 101,
        "желтое кольцо" | "жёлтое кольцо" => 102,
        "желтый плюс" | "жёлтый плюс" => 103,
        "алое кольцо" | "красное кольцо" => 104,
        "алый плюс" | "красный плюс" => 105,
        _ => return None,
    })
}
