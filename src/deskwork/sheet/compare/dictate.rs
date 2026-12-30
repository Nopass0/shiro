//! Одна фраза только для открытой пары. Внешний речевой канал не получает
//! ни значений из таблиц, ни параметров сформированного сравнения.
use super::*;

const LIFETIME: Duration = Duration::from_secs(25);
const CHECK: &str = "Проверь распознанное условие. Расчёт начнётся только по кнопке.";
const STOP: &str = "Диктовка остановлена. Можно повторить.";

#[derive(PartialEq)]
struct Target {
    path: PathBuf,
    digest: String,
    tab: usize,
    csv: Csv,
    fields: [Option<usize>; 2],
}

impl Target {
    fn bind(pick: &Pick) -> Self {
        Self {
            path: pick.source.path().to_owned(),
            digest: pick.source.digest(),
            tab: pick.layout.tab,
            csv: pick.layout.csv,
            fields: pick.chosen,
        }
    }
}

struct Waiting {
    files: [Target; 2],
    since: Instant,
    turn: Option<u64>,
}

#[derive(Default)]
pub(super) struct Voice {
    generation: Option<u64>,
    idle: bool,
    waiting: Option<Waiting>,
}

impl Voice {
    pub(super) fn visible(&self) -> bool {
        self.generation.is_some()
    }
    pub(super) fn ready(&self) -> bool {
        self.visible() && self.idle && !self.pending()
    }
    pub(super) fn pending(&self) -> bool {
        self.waiting.is_some()
    }
    pub(super) fn arm(&mut self, a: &Pick, b: &Pick) {
        if self.ready() {
            self.waiting = Some(Waiting {
                files: [a, b].map(Target::bind),
                since: Instant::now(),
                turn: None,
            });
        }
    }
    fn expired(&self) -> bool {
        self.waiting
            .as_ref()
            .is_some_and(|w| w.since.elapsed() >= LIFETIME)
    }
    pub(super) fn clear(&mut self) {
        self.waiting = None;
    }
}

impl Panel {
    pub(in crate::deskwork::sheet) fn awaiting(&self) -> bool {
        self.voice.pending()
    }
    pub(in crate::deskwork::sheet) fn audio(&mut self, generation: Option<u64>, idle: bool) {
        if self.voice.generation != generation || self.voice.expired() {
            self.cancel_voice()
        }
        self.voice.generation = generation;
        self.voice.idle = idle;
    }
    pub(in crate::deskwork::sheet) fn cancel_voice(&mut self) {
        if self.voice.pending() {
            self.voice.clear();
            self.message = STOP.into();
        }
    }
    pub(in crate::deskwork::sheet) fn start_voice(&mut self, turn: u64, generation: u64) -> bool {
        if !self.awaiting() {
            return false;
        }
        if turn == 0 || self.voice.generation != Some(generation) || self.voice.expired() {
            self.cancel_voice()
        } else if let Some(wait) = self.voice.waiting.as_mut() {
            if wait.turn.replace(turn).is_some() {
                self.cancel_voice()
            }
        }
        true
    }
    pub(in crate::deskwork::sheet) fn finish_voice(
        &mut self,
        turn: u64,
        generation: u64,
        body: &str,
    ) {
        let Some(wait) = self.voice.waiting.take() else {
            return;
        };
        self.message = STOP.into();
        if !self.expanded
            || self.active()
            || self.global.stopped()
            || self.saved.is_some()
            || self.preview.is_some()
            || !self.request.is_empty()
            || wait.turn != Some(turn)
            || wait.since.elapsed() >= LIFETIME
            || self.voice.generation != Some(generation)
        {
            return;
        }
        let [Some(a), Some(b)] = self
            .slots
            .each_ref()
            .map(|s| s.as_ref().and_then(|slot| slot.loaded.as_ref().ok()))
        else {
            return;
        };
        if [a, b].map(Target::bind) != wait.files {
            return;
        }
        match intent::interpret(body, [a, b]) {
            Ok(goal) if goal.fields.is_some() || goal.query.is_some() => {}
            other => {
                self.message = other.err().unwrap_or(intent::HELP).into();
                return;
            }
        }
        self.forget_editor();
        self.request = body.trim().to_owned();
        self.message = CHECK.into();
    }
}

#[cfg(test)]
impl Sheet {
    pub(in crate::deskwork) fn condition_review(&self) -> Option<serde_json::Value> {
        let panel = &self.pair;
        if !panel.expanded
            || panel.active()
            || panel.awaiting()
            || panel.saved.is_some()
            || panel.preview.is_some()
            || panel.message != CHECK
        {
            return None;
        }
        let [Some(a), Some(b)] = panel
            .slots
            .each_ref()
            .map(|s| s.as_ref().and_then(|s| s.loaded.as_ref().ok()))
        else {
            return None;
        };
        let goal = intent::interpret(&panel.request, [a, b]).ok()?;
        if let Some(fields) = goal.fields {
            let mut result = json!({"fields":fields,"query":goal.query.as_ref().map(Query::label),"draft":goal.query.is_some_and(|q|q.draft),"confirmed":false});
            if goal.approximate {
                // Положение и текст колонок не сообщаются тестовой программой.
                // На той же расшифровке проверяем, что без модели разбора нет.
                let direct = intent::parse(
                    &panel.request,
                    [a, b].map(example::columns),
                    intent::Mode::Direct,
                );
                result["forms"] = json!(direct.is_err());
            }
            return Some(result);
        }
        let query = goal.query?;
        Some(json!({"query":query.label(),"draft":query.draft,"confirmed":false}))
    }
}
