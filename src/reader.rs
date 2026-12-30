//! A separate local document scope within Chat. No action proposal, planning,
//! archive, contact or screen traffic is originated by this mode.
mod agenda;
#[cfg(test)]
mod demo;
mod focus;
mod index;
mod judge;
mod rank;
mod span;
#[cfg(test)]
mod tests;
mod view;

use super::{file_copy, Halt};
use index::{Index, Results};
use std::{
    fs::File,
    path::PathBuf,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    thread::{Builder, JoinHandle},
};

const FILES: &str = "Поддерживаются TXT, MD, CSV, TSV и LOG в UTF-8, до 512 МиБ.";
const CHOOSE: &str = "Выбери один текстовый файл на локальном диске.";
const RETRY: &str = "Не удалось запустить чтение. Закрой файл и попробуй ещё раз.";

struct Document {
    name: String,
    file: File,
    index: Index,
}
impl Document {
    fn open(path: PathBuf, halt: &Halt, progress: &AtomicU32) -> Result<Self, String> {
        halt.check()?;
        if !path.extension().and_then(|s| s.to_str()).is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "txt" | "md" | "csv" | "tsv" | "log"
            )
        }) {
            return Err(FILES.into());
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or(CHOOSE)?
            .to_owned();
        let mut file = file_copy::read_document(&path)?;
        let index = Index::build(&mut file, &|| halt.stopped(), &|used, total| {
            progress.store((1000 * used / total) as u32, Ordering::Relaxed);
        })?;
        halt.check()?;
        Ok(Self { name, file, index })
    }
    fn search(&self, q: &str, halt: &Halt) -> Result<Results, String> {
        halt.check()?;
        let mut file = self.file.try_clone().map_err(|_| RETRY)?;
        self.index.search(&mut file, q, &|| halt.stopped())
    }
}

enum Completed {
    File(Option<Document>),
    Search(Results),
}
type Task = JoinHandle<Result<Completed, String>>;

#[derive(Default)]
pub struct Reader {
    open: bool,
    agenda: agenda::Agenda,
    draft: String,
    queued: Option<(String, bool)>,
    // A new file always starts silent. Only a final microphone question in
    // this document may arm the next verified quote for automatic playout.
    hands_free: bool,
    ask_aloud: bool,
    say_reply: bool,
    review_literal: bool,
    file_scores: Option<String>,
    selected: Option<(String, bool)>,
    choices: Vec<String>,
    chosen: Option<usize>,
    choose_until: Option<std::time::Instant>,
    doc: Option<Arc<Document>>,
    task: Option<Task>,
    halt: Halt,
    progress: Arc<AtomicU32>,
    query: String,
    found: Option<Results>,
    explained: Option<(usize, String)>,
    pending: Option<(usize, bool)>,
    literal: Option<(usize, usize, usize)>,
    requested: Option<usize>,
    notice: String,
    round: u64,
}

impl Reader {
    pub fn active(&self) -> bool {
        self.open
    }
    pub fn working(&self) -> bool {
        self.task.is_some() || self.pending.is_some() || self.agenda.waiting()
    }
    pub fn stop(&mut self) {
        // A new search uses a fresh handle only after this thread has stopped.
        if self.task.is_some() {
            self.halt.stop();
        }
        if self.working() || !self.choices.is_empty() {
            self.notice = "Остановлено.".into();
        }
        self.queued = None;
        self.clear_draft();
        self.pending = None;
        self.drop_choices();
        self.disarm();
    }
    fn disarm(&mut self) {
        self.ask_aloud = false;
        self.say_reply = false;
        self.file_scores = None;
        if let Some((_, from_mic)) = &mut self.queued {
            *from_mic = false;
        }
    }
    fn drop_choices(&mut self) {
        self.choices.clear();
        self.chosen = None;
        self.choose_until = None;
    }
    pub(crate) fn choosing(&self) -> bool {
        self.open
            && self.hands_free
            && !self.working()
            && !self.choices.is_empty()
            && self
                .choose_until
                .is_some_and(|v| v > std::time::Instant::now())
    }
    pub(crate) fn offer_choices(&mut self, choices: Option<&Vec<serde_json::Value>>) {
        self.drop_choices();
        let Some(names) = choices else { return };
        if !self.say_reply
            || !self.open
            || !self.hands_free
            || !(2..=4).contains(&names.len())
            || self.literal.is_some()
            || self.requested != Some(0)
            || !self.unchanged()
        {
            return;
        }
        let Some(line) = self.found.as_ref().and_then(|r| r.quotes.first()) else {
            return;
        };
        let mut list = Vec::<String>::new();
        for item in names {
            let Some(s) = item.as_str() else { return };
            if s.is_empty()
                || s.chars().count() > 32
                || !s.chars().all(|v| v.is_alphanumeric() || v == ' ')
                || !line.text.contains(s)
                || list.iter().any(|p| p.to_lowercase() == s.to_lowercase())
            {
                return;
            }
            list.push(s.to_owned());
        }
        self.choices = list;
        self.choose_until = Some(std::time::Instant::now() + std::time::Duration::from_secs(30));
    }
    fn choose(&mut self, n: usize) -> bool {
        if !self.choosing() || n >= self.choices.len() || !self.unchanged() {
            self.drop_choices();
            self.disarm();
            self.notice = "Выбор уже недоступен. Проверь файл и задай вопрос ещё раз.".into();
            return false;
        }
        self.say_reply = true;
        self.chosen = Some(n);
        true
    }
    fn ordinal(&self, s: &str) -> Option<usize> {
        if !self.choosing() {
            return None;
        }
        match s {
            "первый"
            | "первый вариант"
            | "вариант один"
            | "вариант номер один"
            | "первый проект" => Some(0),
            "второй" | "второй вариант" | "вариант два" | "вариант номер два" | "второй проект" => {
                Some(1)
            }
            "третий" | "третий вариант" | "вариант три" | "вариант номер три" | "третий проект" => {
                Some(2)
            }
            "четвертый"
            | "четвёртый"
            | "четвертый вариант"
            | "четвёртый вариант"
            | "вариант четыре" => Some(3),
            _ => None,
        }
    }
    pub(crate) fn mute_file(&mut self) {
        self.begin_draft_turn(0, 0);
        self.drop_choices();
        self.hands_free = false;
        self.disarm();
    }
    pub(crate) fn receive_scores(&mut self, payload: Option<&str>) {
        if self.hands_free && self.queued.as_ref().is_some_and(|(_, armed)| *armed) {
            self.file_scores = payload
                .filter(|s| (1400..=16800).contains(&s.len()) && s.is_ascii())
                .map(str::to_owned);
        }
    }
    pub(crate) fn receive_name(&mut self, name: Option<&str>, adjusted: bool) {
        if self.say_reply && self.hands_free && self.literal.is_some() {
            self.selected = name
                .filter(|s| {
                    !s.is_empty() && s.chars().count() <= 72 && !s.chars().any(char::is_control)
                })
                .map(|s| (s.to_owned(), adjusted));
        }
    }
    fn reset(&mut self) {
        self.agenda.reset();
        self.drop_choices();
        self.disarm();
        self.query.clear();
        self.selected = None;
        self.review_literal = false;
        self.found = None;
        self.explained = None;
        self.literal = None;
        self.requested = None;
        self.pending = None;
        self.notice.clear();
        self.round = self.round.wrapping_add(1);
    }
    fn begin(&mut self, draft: String) {
        self.open = true;
        self.draft = draft;
        self.reset();
    }
    fn close(&mut self) -> String {
        self.stop();
        self.task = None;
        self.doc = None;
        self.open = false;
        self.mute_file();
        self.reset();
        std::mem::take(&mut self.draft)
    }
    fn pick(&mut self, path: Option<PathBuf>, ctx: &egui::Context, halt: &Halt) {
        if self.working() {
            return;
        }
        self.queued = None;
        self.mute_file();
        self.reset();
        self.doc = None;
        self.progress = Arc::new(AtomicU32::new(0));
        let progress = self.progress.clone();
        self.spawn(halt, ctx, move |stop| {
            let choice = match path {
                Some(p) => Some(p),
                None => super::local::choose(false)?,
            };
            stop.check()?;
            let doc = choice
                .map(|p| Document::open(p, stop, &progress))
                .transpose()?;
            Ok(Completed::File(doc))
        });
    }
    fn spawn(
        &mut self,
        halt: &Halt,
        ctx: &egui::Context,
        job: impl FnOnce(&Halt) -> Result<Completed, String> + Send + 'static,
    ) {
        self.halt = halt.clone();
        let cancel = halt.clone();
        let repaint = ctx.clone();
        self.task = Builder::new()
            .name("shiro-document".into())
            .spawn(move || {
                let done = job(&cancel);
                repaint.request_repaint();
                done
            })
            .map_err(|_| self.notice = RETRY.into())
            .ok();
    }

    fn search(&mut self, q: &str, ctx: &egui::Context, halt: &Halt) {
        if self.working() {
            self.notice = "Сначала останови текущий поиск клавишей F9.".into();
            return;
        }
        let Some(doc) = self.doc.clone() else {
            self.notice = CHOOSE.into();
            return;
        };
        self.reset();
        self.query = q.trim().chars().take(1025).collect();
        if self.query.chars().count() > 1024 {
            self.query.clear();
            self.notice = "Сократи вопрос.".into();
            return;
        }
        let token = agenda::target(&self.query);
        self.agenda.armed = token.is_some();
        let input = token.unwrap_or_else(|| self.query.clone());
        self.spawn(halt, ctx, move |stop| {
            doc.search(&input, stop).map(Completed::Search)
        });
    }
    fn poll(&mut self, ctx: &egui::Context) {
        let Some(task) = self.task.as_ref() else {
            return;
        };
        if !task.is_finished() {
            ctx.request_repaint_after(std::time::Duration::from_millis(32));
            return;
        }
        let completed = self
            .task
            .take()
            .unwrap()
            .join()
            .unwrap_or_else(|_| Err(RETRY.into()));
        if !self.open || self.halt.stopped() {
            return;
        }
        self.notice.clear();
        match completed {
            Ok(Completed::File(doc)) => self.doc = doc.map(Arc::new),
            Ok(Completed::Search(found)) => self.found = Some(found),
            Err(message) => self.notice = message,
        }
    }
    fn unchanged(&self) -> bool {
        self.doc
            .as_ref()
            .is_some_and(|d| d.index.stable(&d.file).is_ok())
    }
    // Consume permission when the result arrives. Re-renders, late worker
    // events, manual checks and text searches cannot re-use it.
    fn auto_check(&mut self) -> bool {
        if self.task.is_some() || !std::mem::take(&mut self.ask_aloud) || !self.hands_free {
            return false;
        }
        let Some(hits) = self.found.as_ref() else {
            self.file_scores = None;
            return false;
        };
        if hits.quoted
            || hits.count != 1
            || hits.quotes.len() != 1
            || hits.quotes[0].left
            || hits.quotes[0].right
        {
            self.file_scores = None;
            if !hits.quoted && !hits.quotes.is_empty() {
                self.notice = "Выбери фрагмент для проверки. Для автоматического ответа нужна одна полная строка.".into();
            }
            return false;
        }
        if !self.unchanged() {
            self.file_scores = None;
            self.notice = "Файл изменился. Открой его заново.".into();
            return false;
        }
        self.say_reply = true;
        true
    }
    pub(crate) fn require_review(&mut self, on: bool) {
        self.review_literal = on && self.literal.is_some();
        if on {
            self.drop_choices();
            self.disarm();
        }
    }
    pub(crate) fn reply_once(&mut self) -> Option<String> {
        if !std::mem::take(&mut self.say_reply) || !self.hands_free || !self.open {
            return None;
        }
        if self.choosing() {
            if !self.unchanged() {
                self.drop_choices();
                return None;
            }
            return Some(
                match self.choices.len() {
                    2 => "Какой проект, первый или второй?",
                    3 => "Уточни, пожалуйста. Первый, второй или третий проект?",
                    _ => "Выбери проект на экране или скажи номер варианта.",
                }
                .to_string(),
            );
        }
        if self.review_literal {
            return None;
        }
        let (n, a, b) = self.literal?;
        let text = self.found.as_ref()?.quotes.get(n)?.text.get(a..b)?;
        if n != 0
            || text.chars().count() > 128
            || text.chars().any(char::is_control)
            || !self.unchanged()
        {
            return None;
        }
        if let Some((name, true)) = self.selected.as_ref() {
            Some(format!("Если это «{name}», {text}."))
        } else {
            Some(text.to_owned())
        }
    }
    pub fn receive(&mut self, s: &str, error: bool) {
        if error && self.agenda.waiting() {
            self.clear_draft();
            self.notice = "Ошибка при подготовке черновика. Попробуй ещё раз.".into();
        }
        self.disarm();
        self.receive_at(s, error, None);
    }
    pub fn receive_at(&mut self, s: &str, error: bool, position: Option<u64>) {
        let Some((n, extract)) = self.pending.take() else {
            return;
        };
        if self.open {
            if error || s.is_empty() {
                self.notice = if s.is_empty() {
                    "Нет ответа по этому фрагменту.".to_owned()
                } else {
                    s.into()
                };
            } else if extract {
                // Python sends Unicode character indices. Resolve to the exact
                // UTF-8 bytes of this passage and verify the complete substring.
                self.literal = self.found.as_ref().and_then(|found| {
                    let p = found.quotes.get(n)?;
                    if s.chars().count() > 230 || s.trim().is_empty() || s.contains(['\n', '\r']) {
                        return None;
                    }
                    let start = usize::try_from(position?).ok()?;
                    let a = p.text.char_indices().nth(start)?.0;
                    let b = a.checked_add(s.len())?;
                    (p.text.get(a..b) == Some(s)).then_some((n, a, b))
                });
                if self.literal.is_none() {
                    self.notice = "Ответ не совпал с текстом строки. Выбери другую цитату.".into();
                }
            } else {
                self.explained = Some((n, s.chars().take(1400).collect()));
            }
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
impl Reader {
    pub(crate) fn audio_fixture(&mut self, file: PathBuf, ctx: &egui::Context, halt: &Halt) {
        self.begin(String::new());
        self.pick(Some(file), ctx, halt);
        let time = std::time::Instant::now();
        while self.task.is_some() {
            self.poll(ctx);
            assert!(time.elapsed().as_secs() < 10);
            std::thread::yield_now();
        }
        assert!(self.doc.is_some(), "{}", self.notice);
        assert!(!self.hands_free);
    }
    pub(crate) fn test_log(&self) -> serde_json::Value {
        let result = self
            .literal
            .and_then(|(n, i, j)| self.found.as_ref()?.quotes.get(n)?.text.get(i..j));
        serde_json::json!({"enabled":self.hands_free,"name":self.selected,"choices":self.choices,"query":self.query,"quote":result,"notice":self.notice,
          "count":self.found.as_ref().map(|rows|rows.count)})
    }
}
