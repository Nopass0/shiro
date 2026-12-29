//! Session-only permission for suggestions. No route from a card to a planner,
//! an input device or an exercise. Only a checked, current reply may be spoken.
use super::*;

const IDLE: Duration = Duration::from_secs(120);
const PROBE: Duration = Duration::from_secs(30);
const EXPIRES: Duration = Duration::from_secs(300);
const TIMEOUT: Duration = Duration::from_secs(12);

struct Offer {
    seq: u64,
    text: String,
    shown: Instant,
    rateable: bool,
}

#[derive(Default)]
pub struct Ideas {
    enabled: bool,
    voice: bool,
    learned: bool,
    can_undo: bool,
    persistent: bool,
    reset_confirm: bool,
    focused: bool,
    armed: bool,
    seq: u64,
    waiting: Option<(&'static str, Instant)>,
    quiet_since: Option<Instant>,
    last_probe: Option<Instant>,
    not_before: Option<Instant>,
    speaker: Option<u64>,
    offer: Option<Offer>,
    note: String,
}

impl Ideas {
    fn begin(&mut self, op: &'static str) -> u64 {
        self.seq = self.seq.saturating_add(1);
        self.waiting = Some((op, Instant::now()));
        self.seq
    }
    fn touch(&mut self) {
        self.quiet_since = Some(Instant::now());
        if matches!(self.waiting, Some(("tick", _))) {
            self.waiting = None;
        }
    }
    fn clear(&mut self) {
        self.armed = false;
        self.waiting = None;
        self.offer = None;
        self.reset_confirm = false;
        self.note.clear();
        self.touch();
    }
    fn disable(&mut self) {
        self.clear();
        self.enabled = false;
        self.voice = false;
        self.speaker = None;
    }
    fn idle(&self) -> Duration {
        self.quiet_since.map(|x| x.elapsed()).unwrap_or_default()
    }
    fn due(&self) -> bool {
        self.enabled
            && self.armed
            && self.focused
            && self.waiting.is_none()
            && self.offer.is_none()
            && !self.reset_confirm
            && self.not_before.is_none_or(|t| Instant::now() >= t)
            && self.idle() >= IDLE
            && self.last_probe.is_none_or(|t| t.elapsed() >= PROBE)
    }
    fn consume(&mut self, v: &Value, free: bool) -> Option<String> {
        if v.get("id").is_some() || v["seq"].as_u64() != Some(self.seq) {
            return None;
        }
        let (op, sent) = self.waiting.take()?;
        if let Some(msg) = v["error"].as_str() {
            self.note = msg.chars().take(110).collect();
            return None;
        }
        let state = &v["state"];
        let enabled = state["enabled"].as_bool()?;
        // A refresh, a delayed proposal or text from another module cannot opt in.
        if !enabled {
            self.disable();
        } else if op == "enable" {
            self.enabled = true;
            self.armed = true;
            self.touch();
        } else if !self.enabled {
            return None;
        }
        if let Some(delay) = state.get("tick_in") {
            self.armed = self.enabled && delay.is_u64();
            self.not_before = delay
                .as_u64()
                .map(|n| Instant::now() + Duration::from_secs(n.min(1800)));
        }
        self.learned = state["learned"] == true;
        self.can_undo = state["can_undo"] == true;
        self.persistent = state["persistent"] == true;
        self.note = if state["paused"] == true {
            "Поставила предложения на паузу минимум на 30 минут.".into()
        } else {
            String::new()
        };
        if !free
            || sent.elapsed() > TIMEOUT
            || !(op == "opinion"
                || (op == "tick" && self.enabled && self.focused && self.idle() >= IDLE))
        {
            return None;
        }
        let card = &v["idea"];
        let rateable = match (string(&card["kind"]), card["activity"].as_str()) {
            ("suggestion", Some("chess" | "reflex" | "arc" | "mosaic")) => {
                self.enabled && state["selected"] == card["activity"]
            }
            ("pause" | "reminder", None) => false,
            _ => return None,
        };
        let body = card["text"].as_str()?.trim();
        if body.is_empty() || body.chars().count() > 180 || body.chars().any(char::is_control) {
            return None;
        }
        self.offer = Some(Offer {
            seq: self.seq,
            text: body.into(),
            shown: Instant::now(),
            rateable,
        });
        self.armed = false;
        (op == "opinion" || (self.enabled && self.voice)).then(|| body.to_owned())
    }
}

impl App {
    fn free_for_idea(&self) -> bool {
        let s = &self.state;
        self.page == Page::Chat
            && !s.reader.active()
            && s.ready
            && !s.busy
            && !s.pending
            && s.series.is_none()
            && s.search.is_none()
            && !s.halt.stopped()
            && s.partial.is_empty()
            && s.text.trim().is_empty()
            && s.listening_for.is_empty()
            && s.warning.is_empty()
            && !s.emitting
            && self.sound.queued() == 0
            && !self.sound.held()
            && !matches!(string(&s.result["status"]), "confirm" | "choose")
            && !s.result["forget"].is_number()
    }

    fn idea_send(&mut self, op: &'static str, mut msg: Value) {
        let s = &mut self.state.ideas;
        msg["cmd"] = json!("initiative");
        msg["op"] = json!(op);
        msg["seq"] = json!(s.begin(op));
        // No planner id or busy indicator. A full optional queue is not an action failure.
        if !self.worker.as_ref().is_some_and(|w| w.send(msg)) {
            s.waiting = None;
            if op != "stop" && op != "state" {
                s.note = "Не удалось отправить запрос об идеях.".into();
            }
        }
    }

    pub fn idea_state(&mut self) {
        self.idea_send("state", json!({}));
    }

    pub fn idea_message(&mut self, msg: &Value) {
        let free = self.free_for_idea();
        if let Some(line) = self.state.ideas.consume(msg, free) {
            if self.state.talk && !self.state.halt.stopped() {
                self.play(&line, "", false);
                self.state.ideas.speaker = Some(self.state.token);
            }
        }
    }

    fn quiet_idea(&mut self) {
        if self.state.ideas.speaker.take() == Some(self.state.token) {
            self.silence();
        }
    }

    fn disable_ideas(&mut self) {
        self.quiet_idea();
        let send = self.state.ideas.enabled
            || self.state.ideas.waiting.is_some()
            || self.state.ideas.offer.is_some();
        self.state.ideas.disable();
        if send {
            self.idea_send("stop", json!({}));
            self.state.ideas.waiting = None;
        }
    }

    pub fn emergency_stop(&mut self) {
        self.disable_ideas();
        self.stop();
    }

    pub fn cancel_idea(&mut self) {
        if matches!(self.state.ideas.waiting, Some(("enable", _))) {
            self.disable_ideas();
            return;
        }
        self.state.ideas.clear();
        if self.state.ideas.enabled {
            self.idea_send("cancelled", json!({}));
        }
    }

    pub fn idea_touch(&mut self) {
        self.state.ideas.touch();
    }

    pub fn idea_turn(&mut self, msg: &mut Value) {
        let s = &mut self.state.ideas;
        s.touch();
        s.offer = None;
        s.reset_confirm = false;
        if s.enabled && msg["cmd"] == "ask" && msg["demo"] != true {
            s.armed = true;
            // The worker will mask the existing human request, not a duplicate
            // or the assistant's reply. Keep this counter separate from id.
            msg["idea_seq"] = json!(s.begin("turn"));
        }
    }

    pub fn idea_outcome(&mut self, activity: &str, success: bool) {
        if self.state.ideas.enabled {
            self.idea_touch();
            self.state.ideas.offer = None;
            let outcome = if success { "success" } else { "failure" };
            self.idea_send("observe", json!({"activity":activity,"outcome":outcome}));
        }
    }

    pub fn idea_input(&mut self, ctx: &Context) {
        let (focused, active) =
            ctx.input(|i| (i.focused, !i.events.is_empty() || i.pointer.any_down()));
        self.state.ideas.focused = focused;
        if active || !focused || !self.free_for_idea() {
            self.idea_touch();
        }
    }

    pub fn idea_tick(&mut self) {
        if let Some((op, sent)) = self.state.ideas.waiting {
            if sent.elapsed() > TIMEOUT {
                if op == "enable" {
                    self.disable_ideas();
                }
                self.state.ideas.waiting = None;
                self.state.ideas.note = "Нет ответа на запрос об идеях.".into();
            }
        }
        // Consume each receipt once, even while learning is off.
        for (activity, result) in [
            ("chess", self.chess.take_result()),
            ("reflex", self.reflex.take_result()),
            ("arc", self.arc.take_result()),
        ] {
            if let Some(won) = result {
                self.idea_outcome(activity, won);
            }
        }
        let free = self.free_for_idea();
        let s = &mut self.state.ideas;
        if !self.state.talk {
            s.voice = false;
        }
        if s.offer
            .as_ref()
            .is_some_and(|a| a.shown.elapsed() >= EXPIRES)
        {
            s.offer = None;
        }
        if !free {
            s.touch();
        } else if s.due() {
            s.last_probe = Some(Instant::now());
            let seconds = s.idle().as_secs();
            self.idea_send("tick", json!({"idle_s":seconds,"busy":false}));
        }
    }

    fn opinion(&mut self) {
        if self.free_for_idea() {
            self.state.ideas.offer = None;
            self.state.ideas.touch();
            self.idea_send("opinion", json!({}));
        }
    }

    fn idea_vote(&mut self, value: &str) {
        let card = self.state.ideas.offer.as_ref().map(|c| c.seq);
        self.quiet_idea();
        self.state.ideas.clear();
        self.idea_send("feedback", json!({"value":value,"card":card}));
    }

    pub fn idea_phrase(&mut self, key: &str) -> bool {
        match key {
            "выключи инициативу"
            | "не мешай"
            | "не беспокой меня"
            | "не предлагай"
            | "не отвлекай" => {
                self.disable_ideas();
                self.state.ideas.note = "Инициатива выключена.".into();
            }
            "не сейчас" | "давай позже" | "позже" | "давай потом"
                if self.state.ideas.offer.is_some() =>
            {
                if self.state.ideas.enabled {
                    self.idea_vote("later");
                } else {
                    self.quiet_idea();
                    self.state.ideas.offer = None;
                }
            }
            "ты что думаешь"
            | "а ты что думаешь"
            | "что ты думаешь"
            | "что предложишь"
            | "предложи занятие"
            | "во что поиграем"
                if self.page == Page::Chat && self.free_for_idea() =>
            {
                self.opinion()
            }
            _ => return false,
        }
        true
    }

    pub fn initiative_panel(&mut self, ui: &mut Ui) {
        let s = &self.state.ideas;
        let (mut enabled, mut voice) = (s.enabled, s.voice);
        let mut ask = false;
        let mut vote = None;
        let mut reset = s.reset_confirm;
        let waiting = matches!(s.waiting, Some(("opinion" | "enable" | "feedback", _)));
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled(
                self.state.ready && (s.enabled || !waiting),
                Checkbox::new(&mut enabled, "Инициатива"),
            )
            .on_hover_text("Только на этот сеанс. F9 отключает инициативу.");
            ask = ui
                .add_enabled(
                    !waiting && self.free_for_idea(),
                    Button::new(title("Предложи", 13., MINT)).fill(TURQ),
                )
                .on_hover_text("Разовая идея по просьбе. Фон останется в прежнем состоянии.")
                .clicked();
            if s.enabled {
                ui.add_enabled(
                    self.state.talk,
                    Checkbox::new(&mut voice, "Озвучивать идеи"),
                )
                .on_disabled_hover_text("Для озвучки включи «Голос Shiro». Микрофон не нужен.");
            }
            if s.enabled && s.can_undo && ui.small_button("Отменить оценку").clicked()
            {
                vote = Some("undo");
            }
            if s.learned
                && !reset
                && ui
                    .small_button("Сбросить")
                    .on_hover_text("Забыть оценки и результаты упражнений для выбора идей.")
                    .clicked()
            {
                reset = true;
            }
        });
        if reset {
            ui.horizontal_wrapped(|ui| {
                ui.label(text(
                    "Забыть оценки и результаты для выбора идей?",
                    13.,
                    INK,
                ));
                if key(ui, "Забыть", false) {
                    vote = Some("reset");
                }
                if key(ui, "Оставить", false) {
                    reset = false;
                }
            });
        }
        if !s.note.is_empty() {
            ui.label(text(&s.note, 12.5, MUTE));
        } else if s.offer.is_none() && !reset {
            let help = match (s.enabled, s.persistent) {
                (true, true) => "Предлагаю после 2 мин тишины. На ПК остаются только счётчики. F9 выключит инициативу.",
                (true, false) => "Предлагаю после 2 мин тишины. Оценки только на этот сеанс. F9 выключит инициативу.",
                (false, true) => "Включи для идей в паузах. Сохраню на ПК только число оценок и результатов занятий.",
                (false, false) => "Могу предложить занятие в паузе. Для этого микрофон не нужен.",
            };
            ui.label(text(help, 12., MUTE));
        }
        let mut close = false;
        if let Some(c) = &s.offer {
            card(PANEL, 12).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(text(&c.text, 14., INK));
                ui.horizontal_wrapped(|ui| {
                    if c.rateable {
                        if key(ui, "Нравится", false) {
                            vote = Some("like");
                        }
                        if key(ui, "Не подходит", false) {
                            vote = Some("dislike");
                        }
                    }
                    if s.enabled && key(ui, "Позже", false) {
                        vote = Some("later");
                    }
                    close = key(ui, "Закрыть", false);
                    if !s.enabled {
                        ui.label(text(
                            "Чтобы оценивать новые идеи, включи инициативу.",
                            12.,
                            MUTE,
                        ));
                    }
                });
            });
        }
        if enabled != s.enabled {
            if enabled {
                self.state.ideas.offer = None;
                self.idea_send("enable", json!({"enabled":true}));
            } else {
                self.disable_ideas();
            }
        } else if close {
            self.quiet_idea();
            self.state.ideas.offer = None;
        } else if let Some(value) = vote {
            self.idea_vote(value);
        } else if ask {
            self.opinion();
        } else {
            self.state.ideas.reset_confirm = reset;
            if self.state.ideas.voice && !voice {
                self.quiet_idea();
            }
            self.state.ideas.voice = voice && self.state.talk;
        }
    }
}

#[cfg(test)]
#[path = "../tests/initiative/client.rs"]
mod tests;
