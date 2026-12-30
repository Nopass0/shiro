//! Сопоставление двух явно выбранных копий. Путь к файлам знает только клиент.
//! Выбор столбцов, расчёт, запись книги и запись письма — отдельные действия.

use super::*;
mod condition;
mod declension;
mod dictate;
mod example;
mod inflect;
mod intent;
mod memory;
mod model;
mod review;
mod ui;
mod word_order;
use condition::{Query, Selection};
use model::{Layout, Pick, Preview, Saved};

const BAD_DROP: &str = "Перетащи одну или две локальные копии CSV или XLSX.";

struct Slot {
    source: Snapshot,
    layout: Layout,
    tabs: Vec<String>,
    loaded: Result<Pick, String>,
}

impl Slot {
    fn read(
        root: &Path,
        source: Snapshot,
        layout: Layout,
        mut tabs: Vec<String>,
        stop: &Halt,
        global: &Halt,
    ) -> Self {
        let loaded = model::load(root, source.clone(), layout, stop, global, &mut tabs);
        if layout.tab >= tabs.len() && loaded.is_err() {
            tabs.clear();
        }
        let tabs = loaded.as_ref().map_or(tabs, |pick| pick.view.tabs.clone());
        Slot {
            source,
            layout,
            tabs,
            loaded,
        }
    }
}

enum Task {
    Choose(usize),
    Copies(Vec<(usize, PathBuf)>),
    Reload(usize, Snapshot, Layout, Vec<String>),
    Suggest(Box<[Pick; 2]>),
    Compare(Box<[Pick; 2]>, bool, Option<Query>),
    Save(Box<Preview>),
    Write(Box<Saved>),
}

enum ResultView {
    Nothing,
    Selected(Vec<(usize, Slot)>),
    Suggested([[usize; 2]; 2]),
    Preview(Box<Preview>),
    Saved(Box<Saved>),
}

fn run(root: &Path, task: Task, stop: &Halt, global: &Halt) -> Result<ResultView, String> {
    stop.check()?;
    global.check()?;
    let task = if let Task::Choose(index) = task {
        let Some(path) = crate::local::choose(false)? else {
            return Ok(ResultView::Nothing);
        };
        Task::Copies(vec![(index, path)])
    } else {
        task
    };
    stop.check()?;
    global.check()?;
    let result = match task {
        Task::Choose(_) => return Err(INVALID.into()),
        Task::Copies(files) => {
            let mut selected = Vec::new();
            for (index, path) in files {
                stop.check()?;
                global.check()?;
                if index > 1
                    || !path.extension().and_then(|v| v.to_str()).is_some_and(|s| {
                        s.eq_ignore_ascii_case("csv") || s.eq_ignore_ascii_case("xlsx")
                    })
                {
                    return Err(BAD_DROP.into());
                }
                let (source, _) = Snapshot::load(path, stop)?;
                selected.push((
                    index,
                    Slot::read(root, source, Layout::default(), vec![], stop, global),
                ));
            }
            ResultView::Selected(selected)
        }
        Task::Reload(index, source, layout, tabs) => ResultView::Selected(vec![(
            index,
            Slot::read(root, source, layout, tabs, stop, global),
        )]),
        Task::Suggest(picks) => ResultView::Suggested(model::suggest(root, *picks, stop, global)?),
        Task::Compare(picks, confirmed, query) => ResultView::Preview(Box::new(model::compare(
            root, *picks, confirmed, query, stop, global,
        )?)),
        Task::Save(preview) => ResultView::Saved(Box::new(preview.save(stop, global)?)),
        Task::Write(saved) => ResultView::Saved(Box::new(saved.write(stop, global)?)),
    };
    stop.check()?;
    global.check()?;
    Ok(result)
}

#[derive(Default)]
pub(super) struct Panel {
    expanded: bool,
    root: PathBuf,
    global: Halt,
    cancel: Halt,
    slots: [Option<Slot>; 2],
    confirmed: bool,
    suggested: bool,
    example: example::Example,
    request: String,
    voice: dictate::Voice,
    editor: Option<Context>,
    preview: Option<Box<Preview>>,
    saved: Option<Box<Saved>>,
    review: Option<review::Request>,
    message: String,
    progress: &'static str,
    job: Option<JoinHandle<Result<ResultView, String>>>,
    queued: Option<Vec<(usize, PathBuf)>>,
}

impl Panel {
    pub(super) fn active(&self) -> bool {
        self.job.is_some() || self.queued.is_some()
    }
    pub(super) fn open(&mut self) {
        self.expanded = true;
    }
    fn forget_editor(&mut self) {
        if let Some(ctx) = self.editor.take() {
            let id = egui::Id::new("shiro-pair-condition");
            ctx.memory_mut(|mem| mem.surrender_focus(id));
            ctx.data_mut(|data| data.remove::<egui::text_edit::TextEditState>(id));
        }
    }
    fn reset(&mut self) {
        self.forget_editor();
        self.example.reset();
        self.voice.clear();
        self.confirmed = false;
        self.suggested = false;
        self.request.clear();
        self.preview = None;
        self.saved = None;
        self.review = None;
        self.message.clear();
    }
    fn changed_columns(&mut self) {
        let keep = std::mem::take(&mut self.request);
        let may_extend = self.example.may_extend();
        self.reset();
        self.example.preserve_eligibility(may_extend);
        self.request = keep;
    }
    pub(super) fn clear(&mut self) {
        self.cancel.stop();
        self.reset();
        self.example = example::Example::default();
        self.slots = [None, None];
        self.queued = None;
        self.expanded = false;
    }
    fn choose_slot(&self) -> usize {
        self.slots.iter().position(Option::is_none).unwrap_or(0)
    }
    fn load_drop(&mut self, ctx: &Context, files: &[egui::DroppedFile]) {
        // Даже неверный перенос отзывает прежний расчёт. Поздний ответ старой
        // проверки не должен вернуть кнопку сохранения для предыдущей пары.
        self.cancel.stop();
        self.reset();
        self.queued = None;
        let indices = if files.len() == 1 {
            vec![self.choose_slot()]
        } else {
            vec![0, 1]
        };
        for &index in &indices {
            self.slots[index] = None;
        }
        let Some(paths) = files
            .iter()
            .map(|f| f.path.clone())
            .collect::<Option<Vec<_>>>()
            .filter(|paths| !paths.is_empty() && paths.len() == indices.len())
        else {
            self.message = BAD_DROP.into();
            return;
        };
        let selection = indices.into_iter().zip(paths).collect();
        if self.job.is_some() {
            self.queued = Some(selection);
        } else {
            self.start(ctx, Task::Copies(selection));
        }
    }
    fn start(&mut self, ctx: &Context, task: Task) {
        if self.active() || !self.expanded || self.global.stopped() {
            return;
        }
        if let Task::Compare(_, _, query) = &task {
            if self.awaiting() || Query::parse(&self.request).as_ref() != Ok(query) {
                self.message = "Проверь запрос и подтверди выбор показателей.".into();
                return;
            }
        }
        // Даже если при импорте автоматически заполнились ровно эти четыре
        // поля, предложение из двух примеров требует отдельного решения.
        if self.example.mixed().is_some() && matches!(task, Task::Compare(..)) {
            self.message = "Подтверди общую задачу или измени выбор вручную.".into();
            return;
        }
        if matches!(task, Task::Choose(_) | Task::Copies(_) | Task::Reload(..)) {
            self.reset();
        } else if matches!(task, Task::Suggest(_)) {
            self.changed_columns();
        }
        self.voice.clear();
        if let Task::Choose(i) | Task::Reload(i, ..) = &task {
            // Пока диалог или повторное чтение не подтвердили новую копию,
            // прежние строки не участвуют в расчёте.
            self.slots[*i] = None;
        }
        self.message.clear();
        self.cancel.renew();
        self.progress = match &task {
            Task::Choose(_) => "Выбери локальную копию CSV или XLSX.",
            Task::Copies(_) | Task::Reload(..) => "Читаю выбранные копии…",
            Task::Suggest(_) => "Сопоставляю столбцы по совпадениям в обеих таблицах…",
            Task::Compare(..) => "Сопоставляю строки и проверяю итоги…",
            Task::Save(_) => "Повторно проверяю обе копии и сохраняю книгу…",
            Task::Write(_) => "Проверяю входные файлы, книгу и вложение…",
        };
        let (root, cancel, global, paint) = (
            self.root.clone(),
            self.cancel.clone(),
            self.global.clone(),
            ctx.clone(),
        );
        match thread::Builder::new()
            .name("shiro-pair".into())
            .spawn(move || {
                let output = run(&root, task, &cancel, &global);
                paint.request_repaint();
                output
            }) {
            Ok(job) => self.job = Some(job),
            Err(_) => self.message = INVALID.into(),
        }
    }
    pub(super) fn poll(&mut self, ctx: &Context, root: &Path, global: &Halt) {
        if self.root != root || self.global.stopped() || global.stopped() {
            self.clear();
            self.root = root.to_owned();
        }
        self.global = global.clone();
        if let Some(job) = &self.job {
            ctx.request_repaint_after(Duration::from_millis(60));
            if !job.is_finished() {
                return;
            }
            let result = self.job.take().unwrap().join();
            if self.expanded && !self.cancel.stopped() && !global.stopped() {
                match result {
                    Ok(Ok(ResultView::Nothing)) => (),
                    Ok(Ok(ResultView::Selected(items))) => {
                        for (index, value) in items {
                            self.slots[index] = Some(value);
                        }
                        self.propose();
                    }
                    Ok(Ok(ResultView::Preview(view))) => self.preview = Some(view),
                    Ok(Ok(ResultView::Suggested(pairs))) => {
                        for (entry, pair) in self.slots.iter_mut().zip(pairs) {
                            if let Some(Ok(pick)) = entry.as_mut().map(|slot| &mut slot.loaded) {
                                pick.chosen = pair.map(Some);
                            }
                        }
                        self.suggested = true;
                    }
                    Ok(Ok(ResultView::Saved(saved))) => self.saved = Some(saved),
                    Ok(Err(error)) => self.message = error,
                    Err(_) => self.message = INVALID.into(),
                }
            }
        }
        if let Some(files) = self.queued.take() {
            self.start(ctx, Task::Copies(files));
        }
    }
}
impl Drop for Panel {
    fn drop(&mut self) {
        self.cancel.stop();
        self.forget_editor();
    }
}

#[cfg(test)]
#[path = "../../../tests/deskwork/compare.rs"]
mod tests;
