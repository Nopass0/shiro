//! A separate local document scope within Chat. No action proposal, planning,
//! archive, contact or screen traffic is originated by this mode.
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
    draft: String,
    queued: Option<String>,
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
        self.task.is_some() || self.pending.is_some()
    }
    pub fn stop(&mut self) {
        // A new search uses a fresh handle only after this thread has stopped.
        if self.task.is_some() {
            self.halt.stop();
        }
        if self.working() {
            self.notice = "Остановлено.".into();
        }
        self.queued = None;
        self.pending = None;
    }
    fn reset(&mut self) {
        self.query.clear();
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
        self.reset();
        std::mem::take(&mut self.draft)
    }
    fn pick(&mut self, path: Option<PathBuf>, ctx: &egui::Context, halt: &Halt) {
        if self.working() {
            return;
        }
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
        let input = self.query.clone();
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
    pub fn receive(&mut self, s: &str, error: bool) {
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
