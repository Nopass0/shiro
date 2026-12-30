//! Просмотр длинной формы. Модели передаётся только вертикальная склейка
//! участков реальных кадров. Никаких названий или координат виджетов в IPC.
use super::*;

const MAX_PIXELS: usize = 2_500_000;
const NO_SPACE: &str =
    "Не помещаются даже отдельные строки. Увеличь окно или выбери столбцы вручную.";

struct Page {
    start: usize,
    visible: Rows,
    proof: Proof,
}

#[derive(Default)]
struct Album {
    pages: Vec<Page>,
    rgb: Vec<Vec<u8>>,
    width: usize,
    height: usize,
}
impl Album {
    fn append(
        &mut self,
        start: usize,
        visible: Rows,
        proof: Proof,
        rgb: Vec<u8>,
    ) -> Result<(), String> {
        let w = proof.width as usize;
        let h = proof.height as usize;
        let width = self.width.max(w);
        let height = self.height + h;
        if start != self.len()
            || visible.boxes.is_empty()
            || visible.clipped
            || self.pages.len() >= 40
            || width > 4096
            || height > 4096
            || width * height > MAX_PIXELS
            || rgb.len() != w * h * 3
            || w == 0
            || h == 0
            || self
                .pages
                .first()
                .is_some_and(|p| p.proof.scale != proof.scale)
        {
            return Err(INCOMPLETE.into());
        }
        self.pages.push(Page {
            start,
            visible,
            proof,
        });
        self.rgb.push(rgb);
        self.width = width;
        self.height = height;
        Ok(())
    }
    fn len(&self) -> usize {
        self.pages
            .last()
            .map_or(0, |p| p.start + p.visible.boxes.len())
    }
    fn join(&mut self) -> Result<(Rows, Proof, Vec<u8>), String> {
        let Some(first) = self.pages.first() else {
            return Err(INCOMPLETE.into());
        };
        if self.rgb.len() != self.pages.len() {
            return Err(CHANGED.into());
        }
        let scale = first.proof.scale;
        let mut boxes = Vec::with_capacity(self.len());
        let mut bytes = Vec::with_capacity(self.width * self.height * 3);
        let mut offset = 0;
        for (page, source) in self.pages.iter().zip(self.rgb.drain(..)) {
            let p = &page.proof;
            let delta = egui::vec2(-(p.left as f32), offset as f32 - p.top as f32) / scale;
            for &(id, area, icon) in &page.visible.boxes {
                boxes.push((id, area.translate(delta), icon.translate(delta)));
            }
            // Дополняем справа цветом последнего пикселя каждой строки.
            // Внутри участков штрихи остаются без масштабирования.
            for row in source.chunks_exact(p.width as usize * 3) {
                bytes.extend_from_slice(row);
                for _ in p.width as usize..self.width {
                    bytes.extend_from_slice(&row[row.len() - 3..]);
                }
            }
            offset += p.height;
        }
        let proof = Proof {
            left: 0,
            top: 0,
            width: self.width as u32,
            height: self.height as u32,
            scale,
            hash: Sha256::digest(&bytes).into(),
        };
        Ok((
            Rows {
                boxes,
                clipped: false,
            },
            proof,
            bytes,
        ))
    }
}

impl Rows {
    fn page(&self, start: usize, clip: Rect) -> Result<Rows, String> {
        let Some(rest) = self.boxes.get(start..) else {
            return Err(CHANGED.into());
        };
        let boxes = rest
            .iter()
            .copied()
            .take_while(|(_, area, _)| clip.contains_rect(area.expand(7.)))
            .collect::<Vec<_>>();
        if boxes.is_empty() {
            return Err(NO_SPACE.into());
        }
        Ok(Rows {
            boxes,
            clipped: false,
        })
    }
    fn same_layout(&self, other: &Self, scale: f32) -> bool {
        if self.boxes.is_empty() || self.boxes.len() != other.boxes.len() {
            return false;
        }
        let delta = egui::vec2(0., other.boxes[0].1.top() - self.boxes[0].1.top());
        let near = |a: Rect, b: Rect| {
            let a = a.translate(delta);
            a.min.distance(b.min) * scale <= 1.15 && a.max.distance(b.max) * scale <= 1.15
        };
        self.boxes
            .iter()
            .zip(&other.boxes)
            .all(|((i, r, a), (j, s, b))| i == j && near(*r, *s) && near(*a, *b))
    }
}

enum Stage {
    Go,
    Position,
    Read(UserData, Rows),
    Predict(JoinHandle<Result<(Proof, Vec<Hit>), String>>, Rows),
    Final(JoinHandle<Result<(), String>>),
}

pub(super) struct Sweep {
    command: String,
    differences: bool,
    worker: session::Reader,
    source: Snapshot,
    sheet: usize,
    started: Instant,
    reference: Option<(Rect, Rows, f32)>,
    album: Album,
    verifying: Option<usize>,
    accepted: Vec<usize>,
    stage: Stage,
    frozen: Option<Rows>,
}
impl Sweep {
    pub(super) fn new(
        worker: session::Reader,
        command: String,
        differences: bool,
        plan: &Check,
    ) -> Self {
        Self {
            command,
            differences,
            worker,
            source: plan.source.clone(),
            sheet: plan.view.sheet,
            started: Instant::now(),
            reference: None,
            album: Album::default(),
            verifying: None,
            accepted: vec![],
            stage: Stage::Go,
            frozen: None,
        }
    }

    pub(super) fn progress(&self) -> String {
        if matches!(self.stage, Stage::Final(_)) {
            return "Повторно проверяю файл…".into();
        }
        if let Some(i) = self.verifying {
            return format!(
                "Сверяю снимки — {} из {}",
                self.album.pages.len() - i,
                self.album.pages.len()
            );
        }
        if matches!(self.stage, Stage::Predict(..)) {
            return "Ищу названия на снимках…".into();
        }
        format!("Листаю список · прочитано строк — {}", self.album.len())
    }
    fn start(&self) -> usize {
        self.verifying
            .map_or_else(|| self.album.len(), |i| self.album.pages[i].start)
    }

    pub(super) fn advance(
        &mut self,
        ui: &Ui,
        rows: Rows,
        plan: &mut Check,
        stop: &Halt,
        global: &Halt,
        voice: &dictate::Voice,
    ) -> Result<bool, String> {
        let ctx = ui.ctx();
        let clip = ui.clip_rect();
        let scale = ctx.pixels_per_point();
        stop.check()?;
        global.check()?;
        if self.started.elapsed() > Duration::from_secs(32) {
            return Err("Не хватило времени на просмотр. Выбери столбцы вручную.".into());
        }
        if rows.boxes.is_empty()
            || rows.boxes.len() != plan.view.columns.len()
            || rows.boxes.len() > 40
            || !plan.selected.is_empty()
            || plan.view.sheet != self.sheet
            || plan.source.path() != self.source.path()
            || plan.source.digest() != self.source.digest()
            || !rows
                .boxes
                .iter()
                .zip(&plan.view.columns)
                .all(|(r, c)| r.0 == c.index)
            || self.frozen.as_ref().is_some_and(|prev| prev != &rows)
        {
            return Err(CHANGED.into());
        }
        if let Some((area, base, zoom)) = &self.reference {
            if *area != clip || *zoom != scale || !base.same_layout(&rows, scale) {
                return Err(CHANGED.into());
            }
        }
        ctx.request_repaint_after(Duration::from_millis(20));
        let step = std::mem::replace(&mut self.stage, Stage::Go);
        self.stage = match step {
            Stage::Go => {
                let start = self.start();
                let target = rows.boxes.get(start).ok_or(CHANGED)?.1.expand(18.);
                ui.scroll_to_rect(target, Some(egui::Align::Min));
                Stage::Position
            }
            Stage::Position => {
                if self.reference.is_none() {
                    self.reference = Some((clip, rows.clone(), scale));
                }
                let visible = rows.page(self.start(), clip)?;
                if let Some(i) = self.verifying {
                    if self.album.pages[i].visible != visible {
                        return Err(CHANGED.into());
                    }
                }
                self.frozen = Some(rows);
                Stage::Read(screenshot(ctx), visible)
            }
            Stage::Read(token, visible) => match frame(ctx, &token, &visible)? {
                None => Stage::Read(token, visible),
                Some((proof, rgb)) => {
                    self.frozen = None;
                    if let Some(i) = self.verifying {
                        if self.album.pages[i].proof != proof {
                            return Err(CHANGED.into());
                        }
                        if i > 0 {
                            self.verifying = Some(i - 1);
                            Stage::Go
                        } else {
                            self.frozen = Some(rows);
                            let source = self.source.clone();
                            let stop = stop.clone();
                            let repaint = ctx.clone();
                            Stage::Final(
                                thread::Builder::new()
                                    .name("shiro-list-file".into())
                                    .spawn(move || {
                                        let result = source.read(&stop).map(|_| ());
                                        repaint.request_repaint();
                                        result
                                    })
                                    .map_err(|_| UNAVAILABLE)?,
                            )
                        }
                    } else {
                        self.album.append(self.start(), visible, proof, rgb)?;
                        if self.album.len() < rows.boxes.len() {
                            Stage::Go
                        } else {
                            self.frozen = Some(rows);
                            let (geometry, proof, rgb) = self.album.join()?;
                            let source = self.source.clone();
                            let worker = self.worker.clone();
                            let query = self.command.clone();
                            let stop = stop.clone();
                            let global = global.clone();
                            let repaint = ctx.clone();
                            Stage::Predict(
                                thread::Builder::new()
                                    .name("shiro-list-pixels".into())
                                    .spawn(move || {
                                        let result =
                                            infer(worker, query, proof, rgb, source, stop, global);
                                        repaint.request_repaint();
                                        result
                                    })
                                    .map_err(|_| UNAVAILABLE)?,
                                geometry,
                            )
                        }
                    }
                }
            },
            Stage::Predict(job, geometry) if job.is_finished() => {
                let (proof, hits) = job.join().map_err(|_| UNAVAILABLE)??;
                self.accepted =
                    proof.verify(&self.command, &geometry, &plan.view.columns, &hits)?;
                self.frozen = None;
                self.verifying = Some(self.album.pages.len() - 1);
                Stage::Go
            }
            Stage::Final(job) if job.is_finished() => {
                job.join().map_err(|_| UNAVAILABLE)??;
                stop.check()?;
                global.check()?;
                if self.accepted.is_empty() || !voice.matches(&self.accepted) {
                    return Err(MISMATCH.into());
                }
                plan.selected = std::mem::take(&mut self.accepted);
                plan.only_differences |= self.differences;
                return Ok(true);
            }
            other => other,
        };
        Ok(false)
    }
}

#[cfg(test)]
#[path = "../../../../tests/deskwork/sheet_scroll.rs"]
mod tests;
