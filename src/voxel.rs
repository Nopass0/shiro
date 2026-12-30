//! Light Islands — original flight and footbridge exercises inside the Shiro UI.
//! There is no native mouse/keyboard output, audio access or file-backed replay.

#[path = "voxel/beacons.rs"]
mod beacons;
#[cfg(test)]
#[path = "voxel/bench.rs"]
mod bench;
#[cfg(test)]
#[path = "voxel/checks.rs"]
mod checks;
#[path = "voxel/crossing.rs"]
mod crossing;
#[cfg(test)]
#[path = "voxel/experience.rs"]
mod experience;
#[path = "voxel/motion.rs"]
mod motion;
#[path = "voxel/optical.rs"]
mod optical;
#[path = "voxel/pilot.rs"]
mod pilot;
#[path = "voxel/render.rs"]
mod render;
#[path = "voxel/scene.rs"]
mod scene;
#[path = "voxel/slalom.rs"]
mod slalom;
#[path = "voxel/slalom_ui.rs"]
mod slalom_ui;
#[path = "voxel/vision.rs"]
mod vision;

use egui::{pos2, vec2, Align2, Color32, FontId, Key, Rect, RichText, Stroke, Ui};
use pilot::Pilot;
use render::{Frame, H, W};
use scene::{wrap, Input, Outcome, Rng, Run, World, DT, LAMPS, START};
use std::time::{Duration, Instant};

const MINT: Color32 = Color32::from_rgb(101, 223, 194);
const GOLD: Color32 = Color32::from_rgb(255, 205, 125);
const LIGHT: Color32 = Color32::from_rgb(239, 244, 252);
const MUTED: Color32 = Color32::from_rgb(167, 184, 209);
const PANEL: Color32 = Color32::from_rgb(25, 33, 52);
const UNDER: Color32 = Color32::from_rgb(24, 32, 53);

/// A transcript on its own can query the simulator. Changing its target by
/// voice requires an acoustic decision for this utterance and this race.
#[derive(Clone, Copy)]
pub(crate) enum RaceInput {
    Typed,
    Speech(Option<u64>),
}

/// Instantiate only when the player opens the page. Other Shiro features pay
/// neither the renderer's initialization cost nor its per-frame memory cost.
#[derive(Default)]
pub struct Voxel {
    flight: Option<Box<Flight>>,
    crossing: Option<Box<crossing::Challenge>>,
    bridge: bool,
    track: Option<Box<slalom_ui::Arena>>,
    race: bool,
    show_beacons: bool,
    beacons: Option<Box<beacons::Arena>>,
    guard: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
}

impl Voxel {
    pub fn at_slalom() -> Self {
        Self {
            race: true,
            ..Self::default()
        }
    }
    pub fn slalom_request(text: &str) -> bool {
        slalom_ui::Arena::requested(text)
    }
    fn arena(&mut self) -> &mut slalom_ui::Arena {
        self.track
            .get_or_insert_with(|| Box::new(slalom_ui::Arena::new(777100)))
    }
    fn select_race(&mut self) {
        if !self.race {
            self.stop();
            self.bridge = false;
            self.show_beacons = false;
            self.race = true;
        }
    }

    fn choose_beacons(&mut self) -> &mut beacons::Arena {
        if !self.show_beacons {
            self.stop();
            self.race = false;
            self.bridge = false;
            self.show_beacons = true;
        }
        let arena = self.beacons.get_or_insert_with(|| Box::new(beacons::Arena::new()));
        if let Some(guard) = &self.guard {
            arena.set_guard(guard);
        }
        arena
    }
    #[cfg(test)]
    pub(crate) fn test_beacon_run(&mut self, rate: shiro_chase::trial::Rate) {
        let arena = self.choose_beacons();
        arena.test_start(rate);
    }
    #[cfg(test)]
    pub(crate) fn test_beacon_samples(&mut self) -> Vec<(Instant, shiro_chase::relay::Status, f64)> {
        self.beacons.as_mut().unwrap().trace()
    }

    /// Accept positive game commands only. A mention in chat should not switch modes.
    pub fn bridge_request(text: &str) -> bool {
        let normalized = text.to_lowercase().replace('ё', "е");
        let words = normalized.split(|c: char| !c.is_alphanumeric());
        !pause_requested(&normalized)
            && !words.clone().any(|w| {
                matches!(
                    w,
                    "не" | "нет"
                        | "нельзя"
                        | "как"
                        | "почему"
                        | "зачем"
                        | "объясни"
                        | "расскажи"
                        | "что"
                        | "заметку"
                        | "напоминание"
                        | "запомни"
                        | "письмо"
                        | "сообщение"
                        | "текст"
                        | "рассказ"
                )
            })
            && words
                .clone()
                .any(|w| matches!(w, "мост" | "мостик" | "переправа" | "переправу"))
            && words.into_iter().any(|w| {
                matches!(
                    w,
                    "построй"
                        | "построить"
                        | "строй"
                        | "сделай"
                        | "собери"
                        | "собрать"
                        | "поставь"
                        | "поставить"
                        | "проложи"
                        | "перейди"
                        | "играй"
                        | "запусти"
                        | "сыграй"
                        | "сыграем"
                        | "поиграй"
                        | "построим"
                        | "возведи"
                        | "сооруди"
                )
            })
    }

    fn challenge(&mut self) -> &mut crossing::Challenge {
        self.crossing
            .get_or_insert_with(|| Box::new(crossing::Challenge::new(START)))
    }
    fn select_bridge(&mut self, bridge: bool) {
        if self.show_beacons || self.race || bridge != self.bridge {
            self.stop();
            self.race = false;
            self.show_beacons = false;
            self.bridge = bridge;
        }
    }
    fn flight(&mut self) -> &mut Flight {
        self.flight
            .get_or_insert_with(|| Box::new(Flight::new(START)))
    }
    pub fn active_race(&self) -> u64 {
        if self.show_beacons {
            return self.beacons.as_ref().map_or(0, |a| a.active_session());
        }
        if !self.race {
            return 0;
        }
        self.track.as_ref().map_or(0, |t| t.active_session())
    }
    pub fn set_race_guard(&mut self, guard: &std::sync::Arc<std::sync::atomic::AtomicU64>) {
        self.guard = Some(guard.clone());
        if self.show_beacons {
            self.beacons.as_mut().unwrap().set_guard(guard);
        } else if self.race {
            self.arena().set_guard(guard);
        }
    }
    pub fn race_recap(&self, epoch: u64, key: &str, vote: Option<u64>) -> Option<String> {
        if self.show_beacons {
            return self.beacons.as_ref()?.recap(epoch, key, vote);
        }
        if !self.race {
            return None;
        }
        self.track.as_ref()?.recap(epoch, key, vote)
    }
    #[cfg(test)]
    pub fn finish_race_for_test(&mut self) {
        self.arena().finish_for_test();
    }

    pub fn race_context(&self) -> Option<[u32; 6]> {
        (self.race && self.active_race() != 0).then(|| self.track.as_ref().unwrap().context())
    }
    pub fn race_assessment(&self) -> Option<&'static str> {
        if self.show_beacons {
            return self.beacons.as_ref()?.assessment();
        }
        if !self.race {
            return None;
        }
        self.track.as_ref()?.assessment()
    }
    #[cfg(test)]
    pub fn test_race_options(&mut self, delay: usize, economy: bool) {
        self.select_race();
        self.arena().test_options(delay, economy);
    }
    #[cfg(test)]
    pub fn test_optics(&mut self, factor: &str, adapt: bool) {
        self.arena().set_optical_trial(factor, adapt);
    }
    #[cfg(test)]
    pub fn test_optical_record(&mut self) -> Option<Vec<[f32; 12]>> {
        self.arena().optical_samples.take()
    }
    #[cfg(test)]
    pub fn test_race_thread(&mut self, enabled: bool) {
        self.arena().parallel = enabled;
    }
    #[cfg(test)]
    pub fn test_race_sampler(&mut self, enable: bool) -> Option<Vec<[f32; 4]>> {
        self.arena().receive();
        std::mem::replace(
            &mut self.arena().clock_samples,
            enable.then(|| Vec::with_capacity(500)),
        )
    }
    #[cfg(test)]
    pub fn test_race_stats(&self) -> [u32; 6] {
        self.track.as_ref().unwrap().diagnostics()
    }
    pub fn active(&self) -> bool {
        if self.show_beacons {
            return self.active_race() != 0;
        }
        if self.race {
            return self.track.as_ref().is_some_and(|t| t.active);
        }
        if self.bridge {
            return self.crossing.as_ref().is_some_and(|c| c.running);
        }
        self.flight.as_ref().is_some_and(|f| f.running)
    }
    pub fn brief(&self) -> [u32; 4] {
        if self.show_beacons {
            return self.beacons.as_ref().map_or([0; 4], |a| a.brief());
        }
        if self.race {
            return self.track.as_ref().map_or([0; 4], |t| t.brief());
        }
        if self.bridge {
            return self.crossing.as_ref().map_or([0; 4], |c| c.brief());
        }
        self.flight.as_ref().map_or([0; 4], |f| {
            [
                f.run.points as u32,
                f.run.attempts,
                f.run.errors,
                u32::from(self.active()),
            ]
        })
    }
    pub fn take_event(&mut self) -> Option<String> {
        if self.show_beacons {
            return self.beacons.as_mut()?.event.take();
        }
        if self.race {
            return self.track.as_mut()?.event.take();
        }
        if self.bridge {
            return self.crossing.as_mut()?.event.take();
        }
        self.flight.as_mut()?.event.take()
    }
    pub fn status(&self) -> String {
        if self.show_beacons {
            return self.beacons.as_ref().unwrap().status();
        }
        if self.race {
            return self
                .track
                .as_ref()
                .map_or_else(|| "Слалом. Забег ещё не начался.".into(), |t| t.status());
        }
        if self.bridge {
            return self.crossing.as_ref().map_or_else(
                || "Мост к маяку. Игра ещё не началась.".into(),
                |c| c.status(),
            );
        }
        let Some(f) = &self.flight else {
            return "Световые острова. Полёт ещё не начался.".into();
        };
        let [points, attempts, _, running] = self.brief();
        let state = if f.run.finished() {
            "Все острова освещены."
        } else if running == 0 {
            "Полёт на паузе."
        } else if f.auto {
            "Я веду аппарат."
        } else {
            "Управление у тебя."
        };
        format!(
            "{state} Фонари — {points} из {LAMPS}. Попыток — {attempts}. Время — {:.1} с.",
            f.run.time
        )
    }
    // The speech verifier only votes for an enumerated, local race intent.
    // Do not run its text through the generic request or desktop dispatcher.
    pub fn answer_while_running(&mut self, words: &str, source: RaceInput) -> Option<String> {
        if self.active_race() == 0 {
            return None;
        }
        if self.show_beacons {
            return Some(self.choose_beacons().answer(words, source));
        }
        if pause_requested(words) || words.split_whitespace().any(|w| w == "не") {
            return Some(self.arena().command(words));
        }
        if let RaceInput::Speech(Some(code)) = source {
            let phrase = match code {
                0 => "какой цвет",
                1 => "сколько осталось",
                2 => "сколько прыжков",
                3 => "как успехи",
                4 => "смени цвет",
                5 => "теперь бирюзовые",
                6 => "теперь янтарные",
                7 => "чередуй цвета",
                8 => "оставь цвет",
                _ => return Some("Не уверена, что расслышала. Повторишь?".into()),
            };
            return Some(self.arena().command(phrase));
        }
        if let Some(reply) = self
            .arena()
            .live_reply(words, matches!(source, RaceInput::Typed))
        {
            return Some(reply);
        }
        if matches!(
            words,
            "как успехи"
                | "статус"
                | "результат"
                | "счет"
                | "что происходит"
                | "что ты делаешь"
                | "как дела на трассе"
                | "продолжай"
                | "продолжи"
                | "дай управление"
                | "веду я"
                | "повтори"
                | "заново"
                | "сначала"
                | "новая трасса"
                | "новый маршрут"
                | "играй сама"
                | "построй мост"
                | "вернись к полету"
                | "запусти полет"
        ) || Self::slalom_request(words)
            || Self::bridge_request(words)
        {
            if matches!(words, "продолжай" | "продолжи" | "играй сама") {
                return Some("Я уже бегу.".into());
            }
            return Some(self.command(if words == "сначала" {
                "заново"
            } else {
                words
            }));
        }
        None
    }
    pub fn command(&mut self, text: &str) -> String {
        let normalized = text.to_lowercase().replace('ё', "е").replace('\u{301}', "");
        let words = normalized
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty() && !matches!(*w, "широ" | "shiro" | "пожалуйста"))
            .collect::<Vec<_>>()
            .join(" ");
        let query = words
            .split_whitespace()
            .any(|w| matches!(w, "статус" | "результат" | "сколько" | "счет"))
            || words.contains("как успехи");
        if self.show_beacons && (query || pause_requested(&words)) {
            if pause_requested(&words) {
                self.stop();
            }
            return self.status();
        }
        if query && self.race && !pause_requested(&words) {
            return self.arena().command(&words);
        }
        if query && !pause_requested(&words) {
            let result = self.status();
            if self.bridge {
                self.challenge().notice.clone_from(&result);
            } else if let Some(f) = &mut self.flight {
                f.notice.clone_from(&result);
            }
            return result;
        }
        let request = Self::bridge_request(&words);
        if request {
            self.select_bridge(true);
        } else if Self::slalom_request(&words) {
            self.select_race();
        } else if (self.bridge || self.race || self.show_beacons)
            && !pause_requested(&words)
            && !words.split_whitespace().any(|w| w == "не")
            && [
                "вернись к полету",
                "режим полета",
                "запусти полет",
                "полетели",
                "играй в полет",
                "световые острова",
                "открой острова",
            ]
            .iter()
            .any(|s| words.contains(s))
        {
            self.select_bridge(false);
        }
        if self.show_beacons {
            // Only a scoped, live request or a local button may change a target.
            return self.status();
        }
        if self.race {
            return self.arena().command(&words);
        }
        if self.bridge {
            return self.challenge().command(&words, request);
        }
        self.flight().command(&words)
    }
    pub fn stop(&mut self) {
        if self.show_beacons {
            if let Some(a) = self.beacons.as_mut() {
                a.stop();
            }
            return;
        }
        if self.race {
            if let Some(t) = self.track.as_mut() {
                t.pause();
            }
            return;
        }
        if self.bridge {
            if let Some(c) = self.crossing.as_mut() {
                c.pause();
            }
            return;
        }
        if let Some(f) = &mut self.flight {
            f.pause();
        }
    }
    #[cfg(test)]
    pub fn ui(&mut self, ui: &mut Ui) -> Option<String> {
        self.ui_with_caption(ui, "")
    }

    pub fn ui_with_caption(&mut self, ui: &mut Ui, caption: &str) -> Option<String> {
        let mut choice = if self.show_beacons {
            3
        } else if self.race {
            2
        } else {
            usize::from(self.bridge)
        };
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut choice, 0, "Полёт");
            ui.selectable_value(&mut choice, 1, "Мост к маяку");
            ui.selectable_value(&mut choice, 2, "Слалом");
            ui.selectable_value(&mut choice, 3, "Маяки");
            if !caption.is_empty() && choice >= 2 && ui.available_width() > 100. {
                ui.add(egui::Label::new(RichText::new(caption).color(MINT).size(14.)).truncate())
                    .on_hover_text(caption);
            }
        });
        if choice == 3 {
            return self.choose_beacons().page(ui);
        }
        if choice == 2 {
            self.select_race();
            return self.arena().page(ui);
        }
        self.select_bridge(choice == 1);
        if self.bridge {
            self.challenge().page(ui)
        } else {
            self.flight().page(ui)
        }
    }
}

fn pause_requested(words: &str) -> bool {
    words
        .split(|c: char| !c.is_alphanumeric())
        .any(|s| matches!(s, "стой" | "остановись" | "постой"))
        || [
            "пауза",
            "на паузу",
            "останов",
            "стоп",
            "замри",
            "не запускай",
            "не играй",
            "не лети",
            "не продолжай",
            "не начинай",
            "отмени",
        ]
        .iter()
        .any(|s| words.contains(s))
}

struct Flight {
    world: World,
    run: Run,
    frame: Frame,
    pilot: Pilot,
    running: bool,
    auto: bool,
    learn: bool,
    guide: bool,
    notice: String,
    event: Option<String>,
    texture: Option<egui::TextureHandle>,
    dirty: bool,
    last: Option<Instant>,
    fraction: f32,
    keys: [bool; 8],
    select: bool,
    impulse: Option<(Input, f32)>,
    cost_ms: f32,
}

impl Flight {
    fn new(seed: u32) -> Self {
        let world = World::new(seed);
        let run = Run::new(&world);
        let mut frame = Frame::new();
        frame.render(&world, &run);
        Self {
            world,
            run,
            frame,
            pilot: Pilot::default(),
            running: false,
            auto: true,
            learn: true,
            guide: true,
            notice: "Найди янтарный фонарь, подлети ближе и зажги его.".into(),
            event: None,
            texture: None,
            dirty: true,
            last: None,
            fraction: 0.,
            keys: [false; 8],
            select: false,
            impulse: None,
            cost_ms: 0.,
        }
    }
    fn pause(&mut self) {
        self.running = false;
        self.keys = [false; 8];
        self.select = false;
        self.impulse = None;
        self.fraction = 0.;
        self.last = None;
        self.event = None;
        self.notice = "Пауза. Полёт и обучение остановлены.".into();
    }
    fn reset(&mut self, new_world: bool) {
        self.pause();
        if new_world {
            self.world = World::new(Rng(self.world.seed).bits());
        }
        self.run = Run::new(&self.world);
        self.pilot.begin_route();
        self.frame.render(&self.world, &self.run);
        self.dirty = true;
        self.cost_ms = 0.;
    }
    fn start(&mut self, auto: bool) -> String {
        if self.run.finished() {
            self.reset(false);
        }
        if auto != self.auto {
            self.keys = [false; 8];
            self.select = false;
            self.impulse = None;
            self.pilot.clear_tracking();
            self.event = None;
        }
        self.auto = auto;
        self.running = true;
        self.last = None;
        if auto {
            "Веду аппарат по изображению. Ищу янтарный фонарь."
        } else {
            "Управление у тебя. Для активации фонаря нажми пробел."
        }
        .into()
    }
    fn command(&mut self, words: &str) -> String {
        let has = |parts: &[&str]| parts.iter().any(|s| words.contains(s));
        let result = if pause_requested(words) {
            self.pause();
            self.notice.clone()
        } else if has(&[
            "не учись",
            "не обучайся",
            "не включай обучение",
            "выключи обучение",
            "отключи обучение",
            "без обучения",
        ]) {
            self.learn = false;
            "Обучение выключено. Новые попытки не меняют модель.".into()
        } else if words.split_whitespace().any(|w| w == "не") {
            "Оставлю управление и настройки без изменений.".into()
        } else if has(&["сбросить опыт", "сбрось опыт", "забудь опыт"])
        {
            self.pilot = Pilot::default();
            "Сбросила опыт полётов за этот сеанс.".into()
        } else if has(&["включи обучение", "учись", "с обучением"]) {
            self.learn = true;
            "Буду учиться на результатах своих попыток.".into()
        } else if has(&[
            "новые острова",
            "новый мир",
            "новая карта",
            "другой мир",
            "новая игра",
            "другие острова",
        ]) {
            self.reset(true);
            self.start(self.auto);
            "Начинаем полёт над новыми островами.".into()
        } else if has(&["заново", "сначала", "начни снова", "еще раз"])
        {
            self.reset(false);
            self.start(self.auto);
            "Начинаем тот же маршрут заново.".into()
        } else if has(&[
            "дай управление",
            "ручное управление",
            "я сам",
            "я играю",
            "я веду",
            "веду я",
            "выключи автопилот",
            "передай управление",
        ]) {
            self.start(false)
        } else if has(&[
            "играй сама",
            "автопилот",
            "веди сама",
            "ты играешь",
            "лети сама",
            "сама играй",
        ]) {
            self.start(true)
        } else if has(&[
            "влево",
            "вправо",
            "вперед",
            "назад",
            "вверх",
            "вниз",
            "выбери",
            "зажги",
            "активируй",
        ]) {
            self.start(false);
            let mut action = Input::default();
            let selecting = has(&["выбери", "зажги", "активируй"]);
            if selecting {
                self.select = true;
            } else {
                if has(&["вперед"]) {
                    action.ahead = 1.;
                }
                if has(&["назад"]) {
                    action.ahead = -1.;
                }
                if has(&["влево", "вправо"]) {
                    let sign = if has(&["влево"]) { -1. } else { 1. };
                    if has(&["смести", "в сторону"]) {
                        action.slide = sign;
                    } else {
                        action.turn = sign * 1.43;
                    }
                }
                if has(&["вверх", "вниз"]) {
                    action.tilt = if has(&["вверх"]) { 0.93 } else { -0.93 };
                }
                self.impulse = Some((action, 0.30));
            }
            if selecting {
                "Проверяю фонарь."
            } else {
                "Выполняю манёвр."
            }
            .into()
        } else if has(&[
            "старт",
            "начать",
            "начни",
            "запусти",
            "продолж",
            "полетели",
            "играть",
            "остров",
            "полет",
            "играй",
            "воксел",
        ]) {
            self.start(self.auto)
        } else {
            "Скажи «играй сама», «дай управление», «пауза» или «новые острова».".into()
        };
        self.notice.clone_from(&result);
        result
    }

    fn manual(&mut self) -> Input {
        let mut input = if let Some((pulse, left)) = self.impulse {
            self.impulse = (left > DT).then_some((pulse, left - DT));
            pulse
        } else {
            let axis = |a: usize, b: usize| f32::from(self.keys[a]) - f32::from(self.keys[b]);
            Input {
                ahead: axis(0, 1),
                slide: axis(3, 2),
                turn: axis(5, 4) * 1.5,
                tilt: axis(6, 7) * 1.12,
                select: false,
            }
        };
        input.select = std::mem::take(&mut self.select);
        input
    }
    fn step(&mut self) {
        if !self.running || self.run.finished() {
            return;
        }
        let input = if self.auto {
            let start = Instant::now();
            let decision = self.pilot.decide(&self.frame.rgb, DT);
            let ms = start.elapsed().as_secs_f32() * 1000.;
            self.cost_ms = if self.cost_ms == 0. {
                ms
            } else {
                self.cost_ms * 0.89 + ms * 0.11
            };
            decision
        } else {
            self.manual()
        };
        let outcome = self.run.advance(&self.world, input, DT);
        let changed = self.auto && self.pilot.feedback(outcome, self.learn);
        let message = match outcome {
            Outcome::Finished => {
                self.running = false;
                self.last = None;
                Some("Готово, все семь островов освещены!".to_owned())
            }
            Outcome::Success if changed => {
                Some("Фонарь зажжён. Дальше поверну в другую сторону.".into())
            }
            Outcome::Success => Some(
                match self.run.points {
                    1 => "Первый фонарь горит!",
                    2 => "Есть второй!",
                    3 => "Ещё один остров освещён.",
                    4 => "Уже больше половины!",
                    5 => "Пятый горит. Осталось два.",
                    _ => "Вижу свет. Остался один остров.",
                }
                .into(),
            ),
            Outcome::Miss => Some(
                if self.auto {
                    "Промахнулась. Уточню положение."
                } else {
                    "Пока мимо. Подлети ближе и наведи перекрестие на свет."
                }
                .into(),
            ),
            Outcome::Stuck if changed => Some("Путь закрыт. Зайду сбоку.".into()),
            _ => None,
        };
        if let Some(text) = message {
            self.notice.clone_from(&text);
            self.event = Some(text);
        }
        self.frame.render(&self.world, &self.run);
        self.dirty = true;
    }

    fn update(&mut self, ui: &Ui) {
        if !self.running {
            return;
        }
        let now = Instant::now();
        if let Some(prev) = self.last.replace(now) {
            let elapsed = now.duration_since(prev).as_secs_f32();
            if elapsed < 0.34 {
                self.fraction += elapsed;
            }
        }
        let n = (self.fraction / DT).floor() as u32;
        self.fraction = (self.fraction - DT * n as f32).max(0.);
        for _ in 0..n.min(3) {
            self.step();
        }
        if self.running {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f32((DT - self.fraction).max(0.001)));
        }
    }

    fn keyboard(&mut self, ui: &Ui) {
        let focused = ui.input(|i| i.focused);
        if !focused {
            self.impulse = None;
            self.select = false;
        }
        if self.auto || !self.running || !focused || ui.ctx().wants_keyboard_input() {
            self.keys = [false; 8];
            return;
        }
        keyboard_input(ui, &mut self.keys, &mut self.select);
    }
}

fn keyboard_input(ui: &Ui, keys: &mut [bool; 8], select: &mut bool) {
    let mapping = [
        Key::W,
        Key::S,
        Key::A,
        Key::D,
        Key::ArrowLeft,
        Key::ArrowRight,
        Key::ArrowUp,
        Key::ArrowDown,
    ];
    ui.input_mut(|input| {
        let mut consume = None;
        for event in &input.events {
            if let egui::Event::Key {
                key,
                physical_key,
                pressed,
                repeat,
                modifiers,
            } = event
            {
                let code = physical_key.unwrap_or(*key);
                if *pressed && !modifiers.is_none() {
                    continue;
                }
                if let Some(k) = mapping.iter().position(|v| *v == code) {
                    keys[k] = *pressed;
                }
                if code == Key::Space && *pressed && !*repeat {
                    *select = true;
                    consume = Some(*key);
                }
            }
        }
        if let Some(key) = consume {
            input.consume_key(egui::Modifiers::NONE, key);
        }
    });
}

fn canvas(
    ui: &mut Ui,
    width: f32,
    frame: &Frame,
    dirty: &mut bool,
    texture: &mut Option<egui::TextureHandle>,
    name: &str,
) -> (Rect, egui::Response, egui::Painter) {
    if *dirty {
        let pixels = egui::ColorImage::from_rgb([W, H], &frame.rgb);
        if let Some(texture) = texture {
            texture.set(pixels, egui::TextureOptions::NEAREST);
        } else {
            *texture = Some(
                ui.ctx()
                    .load_texture(name, pixels, egui::TextureOptions::NEAREST),
            );
        }
        *dirty = false;
    }
    let (rect, response) = ui.allocate_exact_size(
        vec2(width, width * H as f32 / W as f32),
        egui::Sense::click_and_drag(),
    );
    let p = ui.painter_at(rect);
    if let Some(texture) = texture.as_ref() {
        p.image(
            texture.id(),
            rect,
            Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
            Color32::WHITE,
        );
    }
    (rect, response, p)
}

fn guide_box(p: &egui::Painter, rect: Rect, region: vision::Region, ready: bool) {
    let width = rect.width();
    let k = width / W as f32;
    let left = rect.min + vec2(region.left as f32 * k, region.top as f32 * k) - vec2(5., 5.);
    let right = rect.min + vec2(region.right as f32 * k, region.bottom as f32 * k) + vec2(5., 5.);
    let stroke = Stroke::new(1.8_f32, if ready { MINT } else { GOLD });
    for point in [left, pos2(left.x, right.y), pos2(right.x, left.y), right] {
        let dx = if point.x == left.x { 1. } else { -1. };
        let dy = if point.y == left.y { 1. } else { -1. };
        p.line_segment([point, point + vec2(dx * 7., 0.)], stroke);
        p.line_segment([point, point + vec2(0., dy * 7.)], stroke);
    }
}

fn reticle(p: &egui::Painter, rect: Rect) {
    let focus = rect.center();
    for axis in [vec2(1., 0.), vec2(-1., 0.), vec2(0., 1.), vec2(0., -1.)] {
        let points = [focus + axis * 4., focus + axis * 10.];
        p.line_segment(points, Stroke::new(3_f32, UNDER));
        p.line_segment(points, Stroke::new(1.4_f32, LIGHT));
    }
}

impl Flight {
    fn display(&mut self, ui: &mut Ui, width: f32) {
        let (rect, response, p) = canvas(
            ui,
            width,
            &self.frame,
            &mut self.dirty,
            &mut self.texture,
            "shiro-islands",
        );
        let heading = rect.left_top() + vec2(10., 10.);
        let badge = Color32::from_rgba_unmultiplied(15, 25, 48, 208);
        let size = if width > 400. { 166. } else { 124. };
        p.rect_filled(Rect::from_min_size(heading, vec2(size, 28.)), 8., badge);
        p.text(
            heading + vec2(10., 14.),
            Align2::LEFT_CENTER,
            format!("{} / {LAMPS}", self.run.points),
            FontId::proportional(13.),
            LIGHT,
        );
        let stride = if width > 400. { 15. } else { 9.5 };
        for i in 0..LAMPS {
            let center = heading + vec2(57. + stride * i as f32, 14.);
            let colour = if i < self.run.points {
                MINT
            } else if i == self.run.points {
                GOLD
            } else {
                Color32::from_rgb(118, 130, 156)
            };
            let r = if width > 400. { 5. } else { 3.6 };
            p.add(egui::Shape::convex_polygon(
                vec![
                    center - vec2(r, 0.),
                    center - vec2(0., r + 1.),
                    center + vec2(r, 0.),
                    center + vec2(0., r + 1.),
                ],
                colour,
                Stroke::NONE,
            ));
        }
        if width > 258. {
            let time = rect.right_top() + vec2(-91., 10.);
            p.rect_filled(Rect::from_min_size(time, vec2(81., 28.)), 8., badge);
            let seconds = self.run.time as u32;
            p.text(
                time + vec2(40.5, 14.),
                Align2::CENTER_CENTER,
                format!("{:02} : {:02}", seconds / 60, seconds % 60),
                FontId::proportional(14.),
                LIGHT,
            );
        }
        if self.run.finished() {
            let panel = Rect::from_center_size(rect.center(), vec2(294f32.min(width - 12.), 70.));
            p.rect_filled(panel, 12., badge);
            p.text(
                panel.center() - vec2(0., 12.),
                Align2::CENTER_CENTER,
                "Острова освещены",
                FontId::proportional(19.),
                MINT,
            );
            p.text(
                panel.center() + vec2(0., 14.),
                Align2::CENTER_CENTER,
                format!("{} попыток   ·   {:.1} с", self.run.attempts, self.run.time),
                FontId::proportional(14.),
                LIGHT,
            );
            return;
        }
        if self.guide && self.auto && self.running {
            if let Some(v) = self.pilot.prediction {
                guide_box(&p, rect, v.region, v.activate > 0.68);
            }
        }
        reticle(&p, rect);
        let state = if !self.running {
            if self.run.time > 0. {
                "Пауза".into()
            } else {
                "Найди янтарный фонарь".into()
            }
        } else if self.auto {
            self.pilot.prediction.map_or_else(
                || "Ищу свет".into(),
                |q| {
                    if q.activate > 0.68 {
                        "Зажигаю фонарь".into()
                    } else {
                        format!("Подлетаю   ·   {:.1} м", q.range)
                    }
                },
            )
        } else if self.run.can_select(&self.world) {
            "Пробел  ·  Зажечь".into()
        } else {
            "Ручное управление".into()
        };
        let marker = rect.left_bottom() + vec2(10., -38.);
        let legend = p.layout_no_wrap(state, FontId::proportional(13.), LIGHT);
        p.rect_filled(
            Rect::from_min_size(marker, vec2(legend.size().x + 22., 28.)),
            8.,
            badge,
        );
        let origin = marker + vec2(11., (28. - legend.size().y) / 2.);
        p.galley(origin, legend, LIGHT);
        if !self.auto && self.running {
            if response.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            if response.dragged() {
                let delta = response.drag_delta();
                self.run.camera.yaw = wrap(self.run.camera.yaw + delta.x * 1.6 / width);
                self.run.camera.pitch =
                    (self.run.camera.pitch - delta.y * 1.6 / width).clamp(-0.77, 0.77);
                self.frame.render(&self.world, &self.run);
                self.dirty = true;
                ui.ctx().request_repaint();
            } else if response.clicked() {
                self.select = true;
            }
        }
    }

    fn toolbar(&mut self, ui: &mut Ui, output: &mut Option<String>) {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Световые острова")
                    .strong()
                    .size(21.)
                    .color(LIGHT),
            );
            ui.add_space(5.);
            let action = if self.running {
                "Пауза"
            } else if self.run.finished() {
                "Ещё раз"
            } else if self.run.time > 0. {
                "Продолжить"
            } else {
                "Старт"
            };
            let button = egui::Button::new(RichText::new(action).strong().color(MINT))
                .fill(Color32::from_rgb(28, 61, 64));
            if ui.add(button).clicked() {
                *output = Some(self.command(if self.running {
                    "пауза"
                } else {
                    "старт"
                }));
            }
            if self.run.time > 0.
                && !self.run.finished()
                && ui
                    .button("Сначала")
                    .on_hover_text("Повторить полёт над этими островами")
                    .clicked()
            {
                *output = Some(self.command("заново"));
            }
            if ui.button("Другой мир").clicked() {
                *output = Some(self.command("другой мир"));
            }
        });
    }

    fn options(&mut self, ui: &mut Ui, output: &mut Option<String>) {
        let learning = "Уточнять момент активации и запоминать направление обхода";
        let guide = "Показывать, какой фонарь заметила Широ";
        let discard = "Удалить поправки за сеанс. Исходная модель останется.";
        ui.horizontal_wrapped(|ui| {
            if ui.selectable_label(self.auto, "Ведёт Широ").clicked() {
                *output = Some(self.command("играй сама"));
            }
            if ui.selectable_label(!self.auto, "Веду я").clicked() {
                *output = Some(self.command("дай управление"));
            }
            let mut enabled = self.learn;
            if ui
                .checkbox(&mut enabled, "Учиться")
                .on_hover_text(learning)
                .changed()
            {
                *output = Some(self.command(if enabled {
                    "включи обучение"
                } else {
                    "отключи обучение"
                }));
            }
            ui.checkbox(&mut self.guide, "Подсветка")
                .on_hover_text(guide);
            if ui.button("Сбросить опыт").on_hover_text(discard).clicked() {
                *output = Some(self.command("сбросить опыт"));
            }
        });
    }

    fn metrics(&self, ui: &mut Ui) {
        let learned = "Число обновлений модели по результатам попыток Широ";
        let cost = "Время распознавания и выбора действия на процессоре, без отрисовки";
        let offset = "Оценка углов от перекрестия до фонаря";
        let level = "Оценка наклона камеры по изображению";
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("Попытки   {}", self.run.attempts)).color(LIGHT));
            ui.label(RichText::new(format!("Опыт   {}", self.pilot.examples)).color(MINT))
                .on_hover_text(learned);
            if self.auto && self.cost_ms > 0. {
                ui.label(RichText::new(format!("Решение   {:.2} мс", self.cost_ms)).color(MUTED))
                    .on_hover_text(cost);
            }
            if self.auto && self.guide && self.running {
                if let Some(v) = self.pilot.prediction {
                    let text = format!(
                        "Поворот {:+.1}°   Наклон {:+.1}°",
                        v.yaw.to_degrees(),
                        v.pitch.to_degrees()
                    );
                    ui.label(RichText::new(text).color(GOLD))
                        .on_hover_text(offset);
                } else if let Some(pitch) = self.pilot.inclination {
                    let text = format!("Камера {:+.1}°", pitch.to_degrees());
                    ui.label(RichText::new(text).color(GOLD))
                        .on_hover_text(level);
                }
            }
        });
    }

    fn page(&mut self, ui: &mut Ui) -> Option<String> {
        self.keyboard(ui);
        self.update(ui);
        let height = ui.available_height();
        let hint = concat!(
            "WASD — движение   ·   Стрелки или мышь — взгляд",
            "   ·   Пробел или щелчок — зажечь"
        );
        let mut output = None;
        egui::ScrollArea::vertical()
            .id_salt("light-islands")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                self.toolbar(ui, &mut output);
                ui.add_space(7.);
                let reserve = if ui.available_width() > 620. {
                    177.
                } else {
                    227.
                };
                let fit = (height - reserve).max(163.) * W as f32 / H as f32;
                let width = ui.available_width().min(fit).clamp(16., 1152.);
                ui.vertical_centered(|ui| self.display(ui, width));
                ui.add_space(6.);
                egui::Frame::new()
                    .fill(PANEL)
                    .corner_radius(11)
                    .inner_margin(10)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        self.options(ui, &mut output);
                        ui.add_space(2.);
                        self.metrics(ui);
                        if !self.auto {
                            ui.label(RichText::new(hint).size(13.).color(MUTED));
                        }
                        ui.label(RichText::new(&self.notice).size(13.).color(LIGHT));
                    });
            });
        if output.is_some() {
            ui.ctx().request_repaint();
        }
        output
    }
}
