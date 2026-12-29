use super::*;
use crate::theme::*;
use egui::{Context, Id, ScrollArea, TextEdit, Ui};
use std::thread::{Builder, JoinHandle};

enum Action {
    Pick,
    Select(PathBuf),
    Create,
    Edit,
    Read,
    Save,
    ShowFolder,
}
enum Outcome {
    Cancel,
    Listed(Vec<PathBuf>),
    Selected(Case, String),
    Created,
    Editing,
    Reviewed(Checked),
    Showing,
}
type Job = JoinHandle<Result<Outcome, String>>;

#[derive(Default)]
pub struct Letters {
    pub open: bool,
    halt: Halt,
    job: Option<Job>,
    writing: bool,
    files: Vec<PathBuf>,
    case: Option<Case>,
    initial: String,
    review: Option<Checked>,
    letter: Letter,
    approved: bool,
    page: usize,
    note: String,
    forget_edits: bool,
}

impl Letters {
    pub fn in_progress(&self) -> bool {
        self.job.is_some()
    }
    pub fn emergency(&self) -> Halt {
        self.halt.clone()
    }
    // Leave the page to work with the native editor. Returning must
    // always involve a new read and a new attachment confirmation.
    pub fn hide(&mut self) {
        self.open = false;
        self.halt.stop();
        self.invalidate();
        self.note.clear();
    }
    pub fn stop(&mut self) {
        self.hide();
        self.clear_case();
        self.files.clear();
    }
    fn invalidate(&mut self) {
        self.approved = false;
        self.review = None;
        self.page = 0;
    }
    fn clear_case(&mut self) {
        self.case = None;
        self.initial.clear();
        self.letter = Letter::default();
        self.forget_edits = true;
        self.note.clear();
        self.invalidate();
    }
    fn can_save(&self) -> bool {
        self.open
            && self.job.is_none()
            && self.case.as_ref().is_some_and(|v| v.working)
            && self.approved
            && self.review.as_ref().is_some_and(|v| v.draft.is_none())
            && self.letter.valid()
            && !self.halt.stopped()
    }
    fn start(&mut self, ctx: &Context, action: Action) {
        if !self.open || self.job.is_some() {
            return;
        }
        let mut save = None;
        match &action {
            Action::Pick => {
                self.clear_case();
                self.files.clear();
            }
            Action::Select(path) => {
                if !self.files.contains(path) {
                    return;
                }
                self.clear_case();
            }
            Action::Save => {
                if !self.can_save() {
                    return;
                }
                save = self
                    .review
                    .as_ref()
                    .map(|v| (v.stamp.clone(), self.letter.clone()));
            }
            _ => (),
        }
        let case = self.case.clone();
        self.writing = matches!(action, Action::Create | Action::Save);
        if !matches!(action, Action::ShowFolder) {
            self.invalidate();
        }
        self.note.clear();
        self.halt.renew();
        let stop = self.halt.clone();
        let repaint = ctx.clone();
        let job = Builder::new().name("local-document".into()).spawn(move || {
            let result = (|| {
                stop.check()?;
                match action {
                    Action::Pick => match local::choose(true)? {
                        Some(root) => files(&root, &stop).map(Outcome::Listed),
                        None => Ok(Outcome::Cancel),
                    },
                    Action::Select(path) => {
                        let (case, text) = Case::load(path, &stop)?;
                        Ok(Outcome::Selected(case, text))
                    }
                    other => {
                        let case = case.ok_or(INVALID)?;
                        match other {
                            Action::Create => {
                                case.create(&stop)?;
                                Ok(Outcome::Created)
                            }
                            Action::Edit => {
                                case.edit(&stop)?;
                                Ok(Outcome::Editing)
                            }
                            Action::Read => case.review(&stop).map(Outcome::Reviewed),
                            Action::Save => {
                                let (stamp, letter) = save.ok_or(REVIEW)?;
                                case.save(&stamp, &letter, &stop).map(Outcome::Reviewed)
                            }
                            Action::ShowFolder if !case.csv() && case.working => {
                                let _guard = guard_dirs(&case.folder())?;
                                stop.check()?;
                                local::folder(&case.folder())?;
                                Ok(Outcome::Showing)
                            }
                            _ => Err(INVALID.into()),
                        }
                    }
                }
            })();
            repaint.request_repaint();
            result
        });
        match job {
            Ok(job) => self.job = Some(job),
            Err(_) => self.note = "Не удалось начать работу с документом.".into(),
        }
    }

    pub fn poll(&mut self, ctx: &Context) {
        if std::mem::take(&mut self.forget_edits) {
            for id in ["local-letter-subject", "local-letter-body"] {
                TextEdit::store_state(ctx, Id::new(id), Default::default());
            }
        }
        let Some(job) = &self.job else { return };
        if !job.is_finished() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
            return;
        }
        let result = self.job.take().unwrap().join();
        self.writing = false;
        if self.halt.stopped() || !self.open {
            return;
        }
        match result {
            Ok(Ok(Outcome::Listed(files))) => self.files = files,
            Ok(Ok(Outcome::Selected(case, initial))) => {
                self.letter = Letter {
                    subject: format!("Документ «{}»", case.name())
                        .chars()
                        .take(125)
                        .collect(),
                    body: "Добрый день!\n\nПрилагаю документ для проверки.".into(),
                };
                self.case = Some(case);
                self.initial = initial;
            }
            Ok(Ok(Outcome::Created)) => {
                if let Some(case) = &mut self.case {
                    case.working = true;
                }
                self.note = "Копия создана. SHA-256 совпадает с исходником.".into();
            }
            Ok(Ok(Outcome::Editing)) => {
                self.note = "Сохрани текст в Блокноте и перечитай копию здесь.".into()
            }
            Ok(Ok(Outcome::Reviewed(review))) => {
                self.review = Some(review);
                self.approved = false;
            }
            Ok(Ok(Outcome::Cancel | Outcome::Showing)) => (),
            Ok(Err(e)) => self.note = e,
            Err(_) => self.note = FAILED.into(),
        }
    }
}

impl Drop for Letters {
    fn drop(&mut self) {
        self.stop();
        if self.writing {
            if let Some(job) = self.job.take() {
                let _ = job.join();
            }
        }
    }
}

fn preview(ui: &mut Ui, data: &str, page: &mut usize) {
    const CHARS: usize = 2800;
    let count = data.chars().count().div_ceil(CHARS).max(1);
    *page = (*page).min(count - 1);
    if count > 1 {
        ui.horizontal_wrapped(|ui| {
            if key(ui, "Назад", false) {
                *page = page.saturating_sub(1);
            }
            ui.label(text(format!("{} / {count}", *page + 1), 13., MUTE));
            if key(ui, "Дальше", false) {
                *page = (*page + 1).min(count - 1);
            }
        });
    }
    let slice = data
        .chars()
        .skip(*page * CHARS)
        .take(CHARS)
        .collect::<String>();
    ScrollArea::vertical()
        .id_salt(("letter-preview", *page))
        .max_height(93.)
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(text(slice, 14., INK))
                    .wrap()
                    .selectable(true),
            );
        });
}

impl Letters {
    pub fn ui(&mut self, ui: &mut Ui) {
        let mut action = None;
        let mut back = false;
        let mut clear = false;
        let mut list = false;
        ScrollArea::vertical().id_salt("local-document").show(ui,|ui|{
            ui.horizontal_wrapped(|ui|{
                back=key(ui,"К действиям",false);
                ui.label(title("Документ и письмо",18.,INK));
                if self.job.is_none(){
                    if key(ui,"Выбрать папку",self.files.is_empty()){action=Some(Action::Pick);}
                    if self.case.is_some(){list=key(ui,"К списку",false);}
                }
                if !self.files.is_empty() || self.job.is_some(){clear=key(ui,"Закрыть",false);}
            });
            ui.label(text("Локальный черновик без адресатов и отправки. F9 останавливает работу.",13.,MUTE));
            if !self.note.is_empty(){ui.label(text(&self.note,14.,AMBER));}
            if self.job.is_some(){
                ui.horizontal(|ui|{
                    ui.spinner();
                    ui.label(text(if self.writing{"Записываю и сверяю…"}else{"Жду выбора или проверки…"},14.,MUTE));
                });
                return;
            }
            let Some(case)=self.case.as_ref() else {
                card(PANEL,12).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("1   Выбери исходный документ",16.,INK));
                    ui.label(text("TXT или CSV до 1 МиБ. Для копии и письма рядом с исходником появится папка «Письмо Shiro».",14.,INK));
                    ui.label(text("CSV читается как текст. Формулы не выполняются.",13.,MUTE));
                    for path in &self.files{
                        let name=path.file_name().and_then(|n|n.to_str()).unwrap_or_default();
                        if key(ui,name,false){action=Some(Action::Select(path.clone()));}
                    }
                });
                return;
            };
            let checked=self.review.as_ref();
            let saved=checked.and_then(|v|v.draft.as_ref());
            card(PANEL,10).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                let (role,stamp,contents)=match checked {
                    Some(v)=>("Рабочая копия",&v.stamp,v.text.as_str()),
                    None=>("Исходник",&case.original,self.initial.as_str()),
                };
                ui.label(title(format!("{role}    ·    {}    ·    {} байт",case.name(),stamp.bytes),15.,INK));
                ui.label(text(format!("SHA-256   {}",local::sha256_hex(stamp.digest)),12.,MUTE));
                preview(ui,contents,&mut self.page);
                if checked.is_some(){
                    ui.label(text(if stamp.digest==case.original.digest{"Копия совпадает с исходником."}else{"Копия отличается от исходника. Проверь текст выше."},13.,MINT));
                }
            });
            if !case.working {
                ui.label(text(format!("2   Новая копия    ·    {FOLDER}   /   {}",case.name()),14.,INK));
                if primary(ui,"Создать рабочую копию"){action=Some(Action::Create);}
                return;
            }
            if checked.is_none() {
                ui.label(text(if case.csv(){"CSV будет вложен без изменения байтов. Проверь данные перед сохранением."}
                    else{"2   Сохрани правки в Блокноте. Для ввода через Широ выбери «К действиям», затем F8 в окне Блокнота."},14.,INK));
            }
            ui.horizontal_wrapped(|ui|{
                if !case.csv() && saved.is_none() && key(ui,"Открыть в Блокноте",false){action=Some(Action::Edit);}
                if key(ui,"Перечитать и проверить",checked.is_none()){action=Some(Action::Read);}
                if !case.csv() && key(ui,"Показать папку",false){action=Some(Action::ShowFolder);}
            });
            if checked.is_none(){return;}
            if let Some(saved)=saved{
                card(TURQ,10).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Черновик и вложение проверены",16.,MINT));
                    ui.label(text(format!("{FOLDER}   /   {}.eml",case.name()),14.,INK));
                    ui.label(text(format!("Одно вложение    ·    {}",case.name()),14.,INK));
                    ui.label(title(&saved.subject,14.,INK));
                    ui.label(text(&saved.body,14.,INK));
                });
                return;
            }
            let name=case.name().to_owned();
            card(PLUM,10).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                ui.label(title("3   Тема и текст черновика",15.,INK));
                let changed=ui.add(TextEdit::singleline(&mut self.letter.subject)
                    .id(Id::new("local-letter-subject")).hint_text("Тема").char_limit(125).desired_width(f32::INFINITY)).changed();
                let body=ui.add(TextEdit::multiline(&mut self.letter.body)
                    .id(Id::new("local-letter-body")).hint_text("Текст письма").char_limit(3000).desired_rows(3).desired_width(f32::INFINITY));
                if changed || body.changed() {self.approved=false;}
                ui.label(text(format!("{FOLDER}   /   {}.eml",name),13.,MUTE));
                ui.checkbox(&mut self.approved,text(format!("Подтверждаю единственное вложение — {}",name),14.,INK));
                ui.add_enabled_ui(self.can_save(),|ui|{
                    if primary(ui,"Сохранить черновик"){action=Some(Action::Save);}
                });
                if !self.letter.valid(){ui.label(text("Заполни тему и текст без служебных символов.",13.,AMBER));}
            });
        });
        if clear {
            self.stop();
        } else if back {
            self.hide();
        } else if list {
            self.clear_case();
        } else if let Some(action) = action {
            self.start(ui.ctx(), action);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/file_copy/letter_ui.rs"]
mod tests;
