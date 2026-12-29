use super::*;
use crate::theme::*;
use egui::{Button, Context, ScrollArea, Ui};
use std::thread::{Builder, JoinHandle};

enum Stage {
    Empty,
    Review(Plan),
    Verified(Receipt),
}
type Job = JoinHandle<Result<Stage, String>>;
#[derive(Default)]
pub struct Copies {
    pub open: bool,
    halt: Halt,
    job: Option<Job>,
    writing: bool,
    plan: Option<Plan>,
    result: Option<Receipt>,
    message: String,
}
impl Copies {
    pub fn in_progress(&self) -> bool {
        self.job.is_some()
    }
    pub fn emergency(&self) -> Halt {
        self.halt.clone()
    }
    pub fn stop(&mut self) {
        self.halt.stop();
        self.plan = None;
        self.result = None;
        self.message.clear();
        if self.job.is_some() && self.open {
            self.message = "Остановлено. Если запись уже завершилась, проверь папку копий.".into();
        }
    }
    pub fn leave(&mut self) {
        self.open = false;
        self.stop();
    }
    fn begin(&mut self, ctx: &Context, write: bool) {
        if !self.open || self.job.is_some() || write && self.plan.is_none() {
            return;
        }
        let plan = self.plan.take();
        self.message.clear();
        self.result = None;
        self.writing = write;
        self.halt.renew();
        let stop = self.halt.clone();
        let repaint = ctx.clone();
        let job = Builder::new().name("one-local-file".into()).spawn(move || {
            let ret = (|| {
                stop.check()?;
                if write {
                    let plan = plan.ok_or(CHANGED)?;
                    return plan.execute(&stop).map(Stage::Verified);
                }
                match local::choose(false)? {
                    Some(path) => Plan::prepare(path, &stop).map(Stage::Review),
                    None => Ok(Stage::Empty),
                }
            })();
            repaint.request_repaint();
            ret
        });
        match job {
            Ok(job) => self.job = Some(job),
            Err(_) => self.message = "Не удалось начать работу с файлом.".into(),
        }
    }
    pub fn poll(&mut self, ctx: &Context) {
        let Some(job) = &self.job else { return };
        if !job.is_finished() {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
            return;
        }
        let receipt = self.job.take().unwrap().join();
        self.writing = false;
        if self.halt.stopped() || !self.open {
            return;
        }
        match receipt {
            Ok(Ok(Stage::Verified(r))) => self.result = Some(r),
            Ok(Ok(Stage::Review(plan))) => self.plan = Some(plan),
            Ok(Ok(Stage::Empty)) => (),
            Ok(Err(e)) => self.message = e,
            Err(_) => self.message = FAILED.into(),
        }
    }
    pub fn ui(&mut self, ui: &mut Ui) {
        let mut back = false;
        let mut choose = false;
        let mut confirm = false;
        let mut cancel = false;
        ScrollArea::vertical().id_salt("one-file").show(ui,|ui| {
            ui.horizontal_wrapped(|ui|{
                back=key(ui,"К действиям",false);
                ui.label(title("Копия файла",18.,INK));
            });
            card(PANEL,12).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                ui.label(text(format!("Выбери один файл до 512 МиБ. В той же папке появится подпапка «{CHILD}». Уже существующие копии сохранятся."),14.,INK));
                ui.label(text("Локально  ·  Без буфера обмена  ·  F9 отменяет операцию",13.,MUTE));
                if self.job.is_none() {
                    choose=key(ui,"Выбрать файл",self.plan.is_none());
                }
            });
            if !self.message.is_empty(){ui.label(text(&self.message,14.,AMBER));}
            if self.job.is_some() {
                ui.horizontal_wrapped(|ui|{
                    ui.spinner();
                    ui.label(text(if self.writing {"Сверяю исходник и копию…"}else{"Выбираю и проверяю файл…"},14.,MUTE));
                    cancel=key(ui,"Остановить",false);
                });
            } else if let Some(plan)=&self.plan {
                let file=plan.path.file_name().and_then(|s|s.to_str()).unwrap_or_default();
                card(PLUM,12).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Подтверди создание копии",16.,INK));
                    ui.label(text(format!("Исходник     {file}    ·    {} байт",plan.stamp.bytes),14.,INK));
                    ui.label(text(format!("Назначение     {CHILD}   /   {file}"),14.,INK));
                    ui.label(text(format!("SHA-256    {}",local::sha256_hex(plan.stamp.digest)),13.,MUTE));
                    ui.horizontal_wrapped(|ui|{
                        confirm=ui.add(Button::new(title("Создать копию",14.,BG)).fill(MINT)).clicked();
                        cancel=key(ui,"Отмена",false);
                    });
                });
            } else if let Some(v)=&self.result{
                card(TURQ,12).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Копия проверена",17.,MINT));
                    ui.label(text(format!("{CHILD}   /   {}    ·    {} байт",v.name,v.bytes),14.,INK));
                    ui.label(text("SHA-256 исходника и копии совпадают.",14.,INK));
                    ui.label(text(&v.hash,13.,MUTE));
                });
            }
        });
        if back {
            self.leave()
        } else if cancel {
            self.stop()
        } else if choose || confirm {
            self.begin(ui.ctx(), confirm);
        }
    }
}
impl Drop for Copies {
    fn drop(&mut self) {
        self.stop();
        // Let an interrupted write discard its own unverified output. Never
        // block shutdown on the native file picker.
        if self.writing {
            if let Some(job) = self.job.take() {
                let _ = job.join();
            }
        }
    }
}
