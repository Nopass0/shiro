use super::*;
use crate::{deskwork::local, theme::*};
use egui::{vec2, Color32, Image, Stroke, TextureHandle, TextureOptions, Ui};

pub(in crate::deskwork) struct Preview {
    goal: Goal,
    global: Halt,
    cancel: Halt,
    result: Option<JoinHandle<Result<PathBuf, String>>>,
    screens: Receiver<Screen>,
    grant: SyncSender<u8>,
    frame: Option<TextureHandle>,
    answer: Option<Answer>,
    #[cfg(test)]
    png: Vec<u8>,
    seen: Option<Instant>,
    step: u8,
    status: String,
    outcome: String,
    folder: Option<PathBuf>,
}

impl Preview {
    pub(in crate::deskwork) fn start(
        ctx: &Context,
        root: PathBuf,
        file: Download,
        goal: Goal,
        global: Halt,
    ) -> Self {
        let cancel = Halt::default();
        let (frames, screens) = mpsc::sync_channel(1);
        let (grant, next) = mpsc::sync_channel(1);
        let task = Task {
            global: global.clone(),
            cancel: cancel.clone(),
            root,
            file,
            goal,
        };
        let redraw = ctx.clone();
        let result = thread::Builder::new()
            .name("shiro-office-preview".into())
            .spawn(move || {
                let out = task.run(|screen| {
                    let step = screen.step;
                    frames.try_send(screen).map_err(|_| STOP)?;
                    redraw.request_repaint();
                    if receive(&next, || task.check())? != step {
                        return Err(STOP.into());
                    }
                    Ok(())
                });
                redraw.request_repaint();
                out
            })
            .ok();
        let status = if result.is_some() {
            "Проверяю загруженное письмо и вложения…"
        } else {
            UNAVAILABLE
        }
        .to_owned();
        Self {
            goal,
            cancel,
            global,
            result,
            screens,
            grant,
            frame: None,
            answer: None,
            #[cfg(test)]
            png: vec![],
            step: 0,
            seen: None,
            status,
            outcome: String::new(),
            folder: None,
        }
    }
    pub(in crate::deskwork) fn active(&self) -> bool {
        self.result.is_some()
    }
    #[cfg(test)]
    pub(in crate::deskwork::sheet) fn observed(&self) -> (u8, Option<&Answer>, &str, &[u8]) {
        (self.step, self.answer.as_ref(), &self.status, &self.png)
    }
    pub(in crate::deskwork) fn cancel(&mut self) {
        self.cancel.stop();
        self.seen = None;
        if self.active() {
            self.status = STOP.into()
        }
    }
    fn poll(&mut self, ctx: &Context) {
        if !self.active() {
            return;
        }
        ctx.request_repaint_after(Duration::from_millis(28));
        if self.global.stopped() {
            self.cancel()
        }
        if !self.cancel.stopped() {
            if let Ok(Screen {
                goal,
                outcome,
                save_note,
                retry,
                image,
                #[cfg(test)]
                png,
                answer,
                step,
            }) = self.screens.try_recv()
            {
                if self.seen.is_some() || self.step + 1 != step {
                    self.cancel();
                    return;
                }
                if let Some(frame) = &mut self.frame {
                    frame.set(image, TextureOptions::LINEAR);
                } else {
                    self.frame =
                        Some(ctx.load_texture("shiro-desk-preview", image, TextureOptions::LINEAR));
                }
                self.step = step;
                self.goal = goal;
                self.outcome = outcome;
                #[cfg(test)]
                {
                    self.png = png;
                }
                self.status = if save_note {
                    if answer.action == 0 {
                        "Сохранить записку DOCX и закончить сверку".into()
                    } else {
                        "Сохранить записку DOCX и подготовить письмо".into()
                    }
                } else if retry {
                    format!(
                        "Отметка не изменилась. Ещё одна попытка — «{}»",
                        ACTIONS[answer.action]
                    )
                } else if (3..=5).contains(&answer.action) {
                    format!("Изменить отметку «{}»", ACTIONS[answer.action])
                } else {
                    ACTIONS[answer.action].to_owned()
                };
                self.answer = Some(answer);
                self.seen = Some(Instant::now());
            }
        }
        if self.result.as_ref().is_some_and(|h| h.is_finished()) {
            let Some(thread) = self.result.take() else {
                return;
            };
            let done = thread.join().unwrap_or_else(|_| Err(BLOCKED.into()));
            if self.cancel.stopped() || self.global.stopped() {
                self.status = STOP.into();
                return;
            }
            self.status = match done {
                Ok(book) => {
                    self.folder = book.parent().map(Path::to_owned);
                    if self.goal.request.is_some_and(|job| job.document) {
                        if self.goal.tokens().2 {
                            "Книга, записка и черновик проверены. Отправки нет."
                        } else {
                            "Книга и записка проверены. Дополнительного черновика нет."
                        }
                    } else if !self.goal.tokens().2 {
                        "Книга проверена. Дополнительный черновик не создавался."
                    } else {
                        "Книга и черновик проверены. В черновике только сводка, получателя нет."
                    }
                    .into()
                }
                Err(s) => s,
            };
        }
    }

    // Действие остаётся на экране не менее 350 мс. Если кадры не рисуются,
    // поток не получает квитанцию и завершает сеанс по тайм-ауту.
    fn release(&mut self) {
        if self
            .seen
            .is_some_and(|s| s.elapsed() >= Duration::from_millis(350))
        {
            self.seen = None;
            if self.cancel.stopped()
                || self.global.stopped()
                || self.grant.try_send(self.step).is_err()
            {
                self.cancel();
            }
        }
    }
    pub(in crate::deskwork) fn ui(&mut self, ui: &mut Ui) -> bool {
        self.poll(ui.ctx());
        let mut close = false;
        ui.horizontal_wrapped(|ui| {
            badge(ui, "Учебный сеанс", LILAC, PLUM);
            ui.label(title(self.goal.name(), 16., INK));
            if self.active() {
                if key(ui, "Остановить    F9", false) {
                    self.cancel()
                }
            } else {
                if let Some(path) = &self.folder {
                    if key(ui, "Показать папку", false) {
                        if let Err(e) = local::folder(path) {
                            self.status = e;
                        }
                    }
                }
                close = key(ui, "К заданию", false);
            }
        });
        let info = if self.outcome.is_empty() {
            "Ши́ро нажимает кнопки только в учебной панели. Отправки нет."
        } else {
            &self.outcome
        };
        ui.label(text(info, 13., MUTE));
        ui.horizontal_wrapped(|ui| {
            if self.step > 0 {
                badge(ui, &format!("Шаг {}", self.step), MINT, TURQ);
            }
            if self.active() {
                ui.spinner();
            }
            ui.label(text(
                &self.status,
                14.,
                if self.active() || self.folder.is_some() {
                    INK
                } else {
                    AMBER
                },
            ));
        });
        if let Some(frame) = &self.frame {
            let ratio = (ui.available_width() / W as f32)
                .min(ui.available_height() / H as f32)
                .min(1.);
            if ratio < 0.22 {
                self.cancel();
                return close;
            }
            let size = vec2(W as f32, H as f32) * ratio;
            let response = ui.add(Image::new((frame.id(), size)));
            if self.active() && !self.cancel.stopped() {
                if let Some([x, y]) = self.answer.as_ref().and_then(|a| a.point) {
                    let p = response.rect.min + vec2(x as f32 + 0.5, y as f32 + 0.5) * ratio;
                    let pen = ui.painter().with_clip_rect(response.rect);
                    pen.circle_stroke(p, 9., Stroke::new(4_f32, Color32::WHITE));
                    pen.circle_stroke(p, 9., Stroke::new(2_f32, rgb(206, 59, 26)));
                    pen.circle_filled(p, 2., rgb(206, 59, 26));
                }
                if !ui.is_sizing_pass() && ui.is_rect_visible(response.rect) {
                    self.release()
                }
            }
        }
        close
    }
}
impl Drop for Preview {
    fn drop(&mut self) {
        self.cancel()
    }
}
