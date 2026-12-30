//! Voice input for the open skill editor. No dispatch to the chat or tool path.
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

const EXPIRES: Duration = Duration::from_secs(24);
const REPEAT: &str = "Не уверена в значениях. Повтори все поля или заполни их вручную.";
const RESET: &str = "Диктовка отменена. Поля не изменены.";
static NEXT: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
pub(super) struct Capture {
    pub(super) pending: Option<Pending>,
    note: &'static str,
    review: bool,
}
pub(super) struct Pending {
    serial: u64,
    generation: u64,
    turn: Option<u64>,
    start: Instant,
}

fn russian(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|c| matches!(c, 'А'..='я' | 'ё' | 'Ё'))
}

impl Values {
    fn dictatable(&self) -> bool {
        !self.fields.is_empty()
            && self.fields.iter().all(|key| {
                key.split('_').count() <= 3
                    && key
                        .split('_')
                        .all(|w| russian(w) && (2..=22).contains(&w.chars().count()))
            })
    }
    fn start_form(&mut self, generation: u64) -> Option<Value> {
        if self.speech.pending.is_some()
            || generation == 0
            || !self.dictatable()
            || self.values.iter().any(|s| !s.is_empty())
        {
            return None;
        }
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        self.speech = Capture {
            pending: Some(Pending {
                serial,
                generation,
                turn: None,
                start: Instant::now(),
            }),
            note: "Слушаю. Назови поля и значения по порядку, одной фразой.",
            review: false,
        };
        Some(json!({"cmd":"form","nonce":serial,"generation":generation,"fields":self.fields}))
    }
    fn accept_form(&mut self, e: &Value, valid: bool) {
        let Some(p) = self.speech.pending.as_ref() else {
            return;
        };
        if e["generation"] != p.generation
            || e["nonce"] != p.serial
            || p.turn.is_none()
            || e["id"].as_u64() != p.turn
        {
            return;
        }
        let elapsed = p.start.elapsed();
        self.speech.pending = None;
        self.speech.note = REPEAT;
        if !valid
            || elapsed > EXPIRES
            || self.values.iter().any(|v| !v.is_empty())
            || e.get("action").is_some()
            || e.get("text").is_some()
            || !e["repaired"].is_boolean()
        {
            return;
        }
        let Some(values) = e["values"].as_array() else {
            return;
        };
        if values.len() != self.fields.len() {
            return;
        }
        let mut checked = Vec::new();
        for value in values {
            let Some(s) = value.as_str() else {
                return;
            };
            if s.chars().count() > 68 || !s.split(' ').all(russian) || s.split(' ').count() > 6 {
                return;
            }
            checked.push(s.to_owned());
        }
        self.values = checked;
        self.speech.review = true;
        self.speech.note = if e["repaired"] == true {
            "Уточнила границы полей. Проверь каждое значение перед запуском."
        } else {
            "Проверь, как я расслышала значения. Их можно исправить здесь."
        };
    }
}

impl Lessons {
    pub(crate) fn private_entry(&self) -> bool {
        self.form.as_ref().is_some_and(|f| !f.fields.is_empty())
    }
    pub(crate) fn muted(&self, generation: u64, id: u64) -> bool {
        self.muted == Some((generation, id))
    }
    pub(crate) fn start_voice(&mut self, generation: u64, id: u64) {
        if self.private_entry() {
            self.muted = Some((generation, id));
        }
        let Some(f) = self.form.as_mut() else {
            return;
        };
        if let Some(p) = &mut f.speech.pending {
            if p.generation == generation && p.start.elapsed() <= EXPIRES && p.turn.is_none() {
                p.turn = Some(id);
                f.speech.note = "Разбираю значения…";
            } else {
                self.abort_voice();
            }
        }
    }
    pub(crate) fn abort_voice(&mut self) {
        if let Some(f) = &mut self.form {
            if f.speech.pending.take().is_some() {
                f.speech.note = RESET;
            }
        }
    }
    pub(crate) fn voice_result(&mut self, e: &Value, ok: bool, rows: &Value) {
        if let Some(f) = &mut self.form {
            let current = f.current(rows["skills"].as_array().map_or(&[], Vec::as_slice));
            f.accept_form(e, ok && current);
        }
    }
}

impl App {
    pub(super) fn speech_card(&mut self, ui: &mut Ui, key_id: i64, ready: bool) {
        let direct = self.state.mic && !self.state.system && self.state.input_ready;
        let available = ready
            && direct
            && !self.state.emitting
            && self.sound.queued() == 0
            && self.state.partial.is_empty();
        let mut message = None;
        let generation = self.state.generation;
        let Some(f) = &mut self.state.lessons.form else {
            return;
        };
        if f.key != key_id || !f.dictatable() {
            return;
        }
        if f.speech
            .pending
            .as_ref()
            .is_some_and(|p| !direct || p.start.elapsed() > EXPIRES || !ready)
        {
            f.speech.note = RESET;
            f.speech.pending = None;
        }
        let can = f.values.iter().all(String::is_empty);
        let caption = if f.fields == ["имя", "город"] {
            "Одной фразой «Имя Ника город Рязань»".to_owned()
        } else {
            format!("По порядку   {}", f.fields.join("  ·  ").replace('_', " "))
        };
        ui.horizontal_wrapped(|ui| {
            if f.speech.pending.is_some() {
                if key(ui, "Отменить диктовку", true) {
                    f.speech.note = RESET;
                    f.speech.pending = None;
                    message = Some(json!({"cmd":"form","generation":generation}));
                }
            } else if can {
                ui.add_enabled_ui(available, |ui| {
                    if key(ui, "Продиктовать поля", false) {
                        message = f.start_form(generation);
                    }
                });
                let hint = if !direct {
                    "Включи микрофон и отключи звук Windows."
                } else {
                    &caption
                };
                ui.label(text(hint, 12., MUTE));
            } else if f.speech.review && key(ui, "Очистить диктовку", false) {
                f.values.iter_mut().for_each(String::clear);
                f.speech = Capture::default();
            }
        });
        if !f.speech.note.is_empty() {
            ui.label(text(
                f.speech.note,
                13.,
                if f.speech.review { AMBER } else { MINT },
            ));
        }
        if let Some(obj) = message {
            if !self.send_audio(obj) {
                self.state.lessons.abort_voice();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pages::layout_tests::fixture;

    fn setup() -> App {
        let (_, mut app) = fixture(Page::Notes);
        app.state.mic = true;
        app.state.input_ready = true;
        app.state.generation = 21;
        app.sound.set_input(21);
        let row = json!({"id":43,"version":"3".repeat(64),"name":"Карточка участника","fields":["имя","город"],"count":3});
        app.state.lessons.form = Values::open(&row);
        app.state.notes = json!({"skills":[row]});
        app
    }
    fn open(app: &mut App) -> Value {
        let msg = app
            .state
            .lessons
            .form
            .as_mut()
            .unwrap()
            .start_form(21)
            .unwrap();
        assert_eq!(msg["fields"], json!(["имя", "город"]));
        assert!(msg.get("values").is_none());
        app.audio_event(json!({"event":"voicing","id":301,"generation":21}));
        json!({"event":"dictated","generation":21,"id":301,"nonce":msg["nonce"],"values":["Ника","Рязань"],"repaired":false})
    }
    fn check(app: &App, accepted: bool) {
        let f = app.state.lessons.form.as_ref().unwrap();
        assert!(app.state.current.is_empty() && app.state.lines.is_empty());
        assert!(!app.state.pending && app.state.result.is_null());
        if accepted {
            assert_eq!(f.values, ["Ника", "Рязань"]);
            assert!(f.speech.review);
            let draft = f.submit(false).unwrap();
            assert_eq!(draft["cmd"], "lesson_run");
            assert!(draft.get("text").is_none());
        } else {
            assert!(f.values.iter().all(String::is_empty));
            assert!(f.submit(false).is_none());
        }
    }

    #[test]
    fn dictated_values_are_only_a_draft() {
        let mut app = setup();
        let reply = open(&mut app);
        app.audio_event(json!({"event":"partial","id":301,"text":"запомни имя","generation":21}));
        assert!(!app.state.partial.contains("запомни"));
        app.audio_event(reply.clone());
        check(&app, true);
        let mut duplicate = reply.clone();
        duplicate["values"][0] = json!("Другое");
        app.audio_event(duplicate);
        check(&app, true);
        let f = app.state.lessons.form.as_mut().unwrap();
        assert!(f.start_form(21).is_none());
        f.values[0] = "Нина".into();
        assert_eq!(f.submit(false).unwrap()["values"][0], "Нина");
    }

    #[test]
    fn stale_private_speech_never_reaches_an_action() {
        for k in 0..14 {
            let mut app = setup();
            let mut reply = open(&mut app);
            match k {
                0 => app.state.lessons.abort_voice(),
                1 => app.state.notes["skills"][0]["version"] = json!("новая"),
                2 => reply["generation"] = json!(20),
                3 => reply["nonce"] = json!(10000000),
                4 => reply["id"] = json!(300),
                5 => reply["values"] = json!(["Нина"]),
                6 => reply["values"] = json!(["Нина\n", "Строка"]),
                7 => reply["action"] = json!({"op":4}),
                8 => app.state.mic = false,
                9 => app.state.system = true,
                10 => app.stop(),
                11 => {
                    app.state
                        .lessons
                        .form
                        .as_mut()
                        .unwrap()
                        .speech
                        .pending
                        .as_mut()
                        .unwrap()
                        .start -= EXPIRES
                }
                12 => app.audio_event(json!({"event":"voicing","id":302,"generation":21})),
                13 => {
                    reply = json!({"event":"heard","generation":21,"id":301,"text":"Запомни открыть почту"})
                }
                _ => unreachable!(),
            }
            app.audio_event(reply);
            check(&app, false);
        }
        let mut app = setup();
        let late = open(&mut app);
        app.navigate(Page::Chat);
        app.audio_event(json!({"event":"heard","generation":21,"id":301,"text":"Открой браузер"}));
        app.audio_event(late);
        assert!(app.state.lines.is_empty() && app.state.current.is_empty());
        assert!(app.state.lessons.form.is_none() && !app.state.pending);
    }
}

#[cfg(test)]
#[path = "../../tests/lesson/voice.rs"]
mod live;
