//! Самостоятельная цель ограничена одним письмом текущей учебной смены.
//! Изолированный экземпляр обычной панели сверки принимает события egui
//! только от контроллера. Он не получает пользовательский ввод или файлы.
use super::*;
use crate::deskwork::edge::Download;
use egui::{ColorImage, FullOutput, Pos2};
use std::sync::mpsc::{self, Receiver, SyncSender};
mod canvas;
mod paint;
pub(super) mod policy;
mod preview;
use policy::{Answer, Policy, ACTIONS};
pub(in crate::deskwork) use preview::Preview;

const W: usize = 1120;
const H: usize = 870;
const BLOCKED: &str = "Не удалось однозначно подтвердить действие по снимку. Сеанс остановлен.";
const UNAVAILABLE: &str = "Учебный модуль не ответил. Проверь, полностью ли распакована сборка.";
const STOP: &str = "Сеанс остановлен. Уже сохранённые файлы остались в учебной папке.";

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(in crate::deskwork) enum Goal {
    #[default]
    Review,
    Book,
    Amount,
}

impl Goal {
    pub(in crate::deskwork) const ALL: [Goal; 3] = [Goal::Review, Goal::Book, Goal::Amount];
    pub(in crate::deskwork) fn name(self) -> &'static str {
        match self {
            Self::Review => "Заказы и сумма · книга и черновик",
            Self::Book => "Заказы и объём · только книга",
            Self::Amount => "Только сумма · книга и черновик",
        }
    }
    fn tokens(self) -> (u8, bool, bool) {
        match self {
            Self::Review => (5, true, true),
            Self::Book => (3, false, false),
            Self::Amount => (4, true, true),
        }
    }
}

fn receive<T>(rx: &Receiver<T>, check: impl Fn() -> Result<(), String>) -> Result<T, String> {
    let start = Instant::now();
    loop {
        check()?;
        match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(data) => {
                check()?;
                return Ok(data);
            }
            Err(mpsc::RecvTimeoutError::Timeout) if start.elapsed() < Duration::from_secs(20) => (),
            _ => return Err(UNAVAILABLE.into()),
        }
    }
}

struct Screen {
    image: ColorImage,
    #[cfg(test)]
    png: Vec<u8>,
    answer: Answer,
    step: u8,
}
struct Task {
    root: PathBuf,
    file: Download,
    goal: Goal,
    cancel: Halt,
    global: Halt,
}

impl Task {
    fn check(&self) -> Result<(), String> {
        self.cancel.check()?;
        self.global.check()
    }
    // Проверяем только уже предложенную команду. Она не
    // сообщает сети ни геометрию интерфейса, ни тип следующего шага.
    fn permit(
        &self,
        sheet: &Sheet,
        out: &FullOutput,
        a: &Answer,
        read: bool,
        output: &Path,
    ) -> Result<Option<Pos2>, String> {
        self.check()?;
        if !sheet.training_only
            || !sheet.expanded
            || sheet.active()
            || a.read != read
            || !sheet.status.is_empty()
        {
            return Err(BLOCKED.into());
        }
        let (page, mask) = if let Some(plan) = &sheet.preview {
            if plan.view.document.is_none()
                || plan.source.path() != self.file.path
                || plan.source.digest() != self.file.digest
                || plan.source.output() != output
                || output.exists()
                || plan.diff_count() != 0
                || plan.only_differences
                || plan.selected.is_empty()
                || !plan.selected.iter().all(|i| (1..=3).contains(i))
            {
                return Err(BLOCKED.into());
            }
            if sheet.lesson.visible() {
                ("report", 0)
            } else {
                (
                    "table",
                    plan.selected.iter().fold(0u8, |m, i| m | (1 << (i - 1))),
                )
            }
        } else if let Some(saved) = &sheet.saved {
            if saved.book.path() != output
                || saved.details
                || saved.only_differences
                || saved.audit.is_empty()
                || !saved.letter.valid()
            {
                return Err(BLOCKED.into());
            }
            (if saved.preview { "letter" } else { "book" }, 0)
        } else if sheet
            .written
            .as_ref()
            .is_some_and(|(path, draft)| path == output && draft.parent() == path.parent())
        {
            ("saved", 0)
        } else {
            return Err(BLOCKED.into());
        };
        if page != a.page || a.selected != mask || !allowed(a, self.goal) {
            return Err(BLOCKED.into());
        }
        if a.action == 0 {
            return Ok(None);
        }
        let [x, y] = a.point.ok_or(BLOCKED)?;
        if x >= W as u32 || y >= H as u32 {
            return Err(BLOCKED.into());
        }
        let point = Pos2::new(x as f32, y as f32);
        let label = ACTIONS[a.action];
        let valid = out.shapes.iter().any(|s| {
            let egui::Shape::Text(t) = &s.shape else {
                return false;
            };
            if t.galley.text() != label {
                return false;
            }
            let mut area = t.galley.rect.translate(t.pos.to_vec2());
            if !s.clip_rect.expand(0.5).contains_rect(area) {
                return false;
            }
            if matches!(a.action, 3..=5) {
                area.min.x -= 20.;
            }
            area.expand(1.).contains(point)
        });
        if !valid {
            return Err(BLOCKED.into());
        }
        Ok(Some(point))
    }
    fn run(&self, mut before: impl FnMut(Screen) -> Result<(), String>) -> Result<PathBuf, String> {
        self.check()?;
        let mut canvas = canvas::Canvas::new(self);
        let policy = Policy::start(&self.root)?;
        canvas.settle()?;
        let initial = canvas.sheet.preview.as_mut().ok_or(BLOCKED)?;
        if initial.selected != [1, 2, 3] || initial.view.document.is_none() {
            return Err(BLOCKED.into());
        }
        let output = initial.source.output();
        let folder = output.parent().ok_or(BLOCKED)?;
        if !std::fs::symlink_metadata(folder)
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
        {
            return Err(BLOCKED.into());
        }
        initial.source.require_new_folder();
        // Первая проверка уже завершена. Убираем анимированный ореол
        // флажков, чтобы в снимках следующей модели оставались сами знаки.
        canvas.sheet.vision.manual();
        canvas.sheet.status.clear();
        canvas.settle()?;
        let mut read = false;
        for step in 1..=12 {
            self.check()?;
            let (image, png) = canvas.frame()?;
            let answer = policy.decide(&png, self.goal.tokens(), || self.check())?;
            read |= canvas.sheet.lesson.visible();
            let point = self.permit(&canvas.sheet, &canvas.out, &answer, read, &output)?;
            before(Screen {
                image,
                #[cfg(test)]
                png,
                answer,
                step,
            })?;
            self.check()?;
            if let Some(pos) = point {
                canvas.click(pos)?;
                canvas.settle()?;
            } else {
                return Ok(output);
            }
        }
        Err(BLOCKED.into())
    }
}

fn allowed(a: &Answer, goal: Goal) -> bool {
    let (target, inspect, mail) = goal.tokens();
    if a.read && !inspect {
        return false;
    }
    match a.action {
        0 => {
            a.point.is_none() && a.page == if mail { "saved" } else { "book" } && a.read == inspect
        }
        1 => a.page == "table" && inspect && !a.read,
        2 => a.page == "report" && inspect && a.read,
        3..=5 => a.page == "table" && (a.selected ^ target) & (1 << (a.action - 3)) != 0,
        6 => a.page == "table" && a.selected == target && a.read == inspect,
        7 => a.page == "book" && mail && a.read == inspect,
        8 => a.page == "letter" && mail && a.read == inspect,
        _ => false,
    }
}

#[cfg(test)]
#[path = "../../../tests/deskwork/autoplay.rs"]
mod tests;
