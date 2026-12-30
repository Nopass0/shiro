//! Temporary visual demonstration for one window. No disk, IPC, or input.
use super::exemplar::{Decision, Example, View};
use super::*;
use egui::{vec2, Color32, Rect, Response, Stroke, StrokeKind};

pub(super) const NAME: &str = "По образцу";
pub(super) const DRAW: &str = "Обведи значок с небольшим полем. Протяни мышью прямо по кадру.";
const AGAIN: &str = "Нужен один контрастный значок размером от 12 до 144 пикселей. Обведи снова.";
const CHANGED: &str = "Изображение изменилось во время выделения. Обведи значок ещё раз.";

#[derive(Default)]
pub(super) struct Demonstration {
    mark: Option<Arc<Example>>,
    version: u64,
    dragging: Option<([f32; 2], Arc<Frame>)>,
    pub(super) note: Option<&'static str>,
}

pub(super) struct Observation {
    revision: u64,
    decision: Decision,
    ms: u32,
}

pub(super) struct Job {
    mark: Arc<Example>,
    revision: u64,
    recent: Option<Arc<Frame>>,
}

fn view(img: &Frame) -> Option<View<'_>> {
    let (w, h) = img.rgb.dimensions();
    View::new(img.rgb.as_raw(), w as usize, h as usize)
}

impl Job {
    pub(super) fn run(&self, frame: &Frame) -> Option<Observation> {
        if frame.paint_pending || frame.at.elapsed() > FRESH {
            return None;
        }
        if self
            .recent
            .as_ref()
            .is_some_and(|v| v.unchanged_client(frame))
        {
            return None;
        }
        let now = Instant::now();
        let decision =
            super::foil_rule::search(&self.mark, &view(frame)?, frame.client.map(|z| z as usize));
        Some(Observation {
            decision,
            revision: self.revision,
            ms: now.elapsed().as_millis() as u32,
        })
    }
}

impl Demonstration {
    pub(super) fn learned(&self) -> bool {
        self.mark.is_some()
    }
    fn clear(&mut self) {
        self.version = self.version.wrapping_add(1);
        self.mark = None;
        self.dragging = None;
        self.note = None;
    }
    fn learn(&mut self, img: &Frame, bounds: [u32; 4]) -> bool {
        self.clear();
        if img.paint_pending || img.at.elapsed() > FRESH {
            self.note = Some(CHANGED);
            return false;
        }
        let [l, t, r, b] = img.client;
        let [x, y, u, v] = bounds;
        if x >= l && y >= t && u <= r && v <= b {
            if let Some(mark) =
                view(img).and_then(|view| Example::learn(&view, bounds.map(|n| n as usize)))
            {
                self.mark = Some(Arc::new(mark));
                return true;
            }
        }
        self.note = Some(AGAIN);
        false
    }
    // Coordinates are normalized to the drawn image, not the padded preview.
    pub(super) fn drag(&mut self, response: &Response, area: Rect, image: &Arc<Frame>) -> bool {
        let unit = |p: egui::Pos2| {
            let value = ((p - area.min) / area.size()).clamp(egui::Vec2::ZERO, vec2(1., 1.));
            [value.x, value.y]
        };
        let painter = response
            .ctx
            .layer_painter(response.layer_id)
            .with_clip_rect(area.intersect(response.rect));
        let mut changed = false;
        if response.drag_started_by(egui::PointerButton::Primary) {
            if let Some(origin) = response
                .ctx
                .input(|i| i.pointer.press_origin())
                .filter(|p| area.contains(*p))
            {
                self.clear();
                self.dragging = Some((unit(origin), image.clone()));
                changed = true;
            }
        }
        if let Some((first, base)) = &self.dragging {
            let stop = response.drag_stopped_by(egui::PointerButton::Primary);
            if !image.unchanged_client(base)
                || image.at.elapsed() > FRESH
                || response.ctx.input(|i| i.key_pressed(egui::Key::Escape))
            {
                self.clear();
                self.note = Some(CHANGED);
                return true;
            }
            let Some(pos) = response
                .interact_pointer_pos()
                .or_else(|| response.ctx.input(|i| i.pointer.latest_pos()))
            else {
                if stop || !response.ctx.input(|i| i.pointer.primary_down()) {
                    self.clear();
                    return true;
                }
                return changed;
            };
            let [x, y] = *first;
            let [u, v] = unit(pos);
            let region = Rect::from_two_pos(
                area.min + vec2(x, y) * area.size(),
                area.min + vec2(u, v) * area.size(),
            );
            painter.rect_stroke(
                region,
                2.,
                Stroke::new(4_f32, Color32::BLACK),
                StrokeKind::Outside,
            );
            painter.rect_stroke(
                region,
                2.,
                Stroke::new(2_f32, crate::theme::MINT),
                StrokeKind::Outside,
            );
            if stop {
                let (w, h) = (image.rgb.width() as f32, image.rgb.height() as f32);
                let pixels = [x.min(u) * w, y.min(v) * h, x.max(u) * w, y.max(v) * h]
                    .map(|n| n.round() as u32);
                self.learn(image, pixels);
                return true;
            }
            if !response.ctx.input(|i| i.pointer.primary_down()) {
                self.clear();
                return true;
            }
        }
        changed
    }
}

impl Session {
    pub(super) fn sample_job(&self) -> Option<Job> {
        let state = self.sample.as_ref()?;
        let mark = state.mark.as_ref()?.clone();
        let recent = self
            .evidence
            .as_ref()
            .filter(|e| e.returned.elapsed() < VALID - Duration::from_millis(500))
            .map(|e| e.image.clone());
        Some(Job {
            mark,
            revision: state.version,
            recent,
        })
    }
    pub(super) fn apply_sample(&mut self, obs: Observation) {
        let Some(state) = self.sample.as_ref() else {
            return;
        };
        let Some(frame) = self.latest.as_ref() else {
            return;
        };
        if !self.hint
            || !state.learned()
            || state.version != obs.revision
            || self.clicked.is_some()
            || frame.at.elapsed() > FRESH
            || frame.paint_pending
        {
            return;
        }
        let answer = match obs.decision {
            Decision::Precise(rect) | Decision::Similar(rect) => {
                let [l, t, r, b] = rect.map(|n| n as f32);
                let (w, h) = (frame.rgb.width() as f32, frame.rgb.height() as f32);
                let bounds = [l / w, t / h, r / w, b / h];
                if frame.region(bounds).is_none() {
                    Answer::Blocked("Объект у границы окна или слишком велик для подсветки.")
                } else {
                    let kind = if matches!(obs.decision, Decision::Precise(_)) {
                        "Совпадает с образцом"
                    } else {
                        "Похоже на образец"
                    };
                    // These are categorical labels. Never present a made-up probability.
                    Answer::Hint(bounds, kind, 0.)
                }
            }
            Decision::Ambiguous => {
                Answer::Blocked("Есть похожие варианты. Выдели более характерную деталь.")
            }
            Decision::Unknown => Answer::Absent,
            Decision::Limit => {
                Answer::Blocked("Слишком много деталей. Выбери меньшую область окна.")
            }
        };
        self.queries = self.queries.saturating_add(1);
        self.evidence = Some(Evidence {
            image: frame.clone(),
            answer,
            fields: None,
            returned: Instant::now(),
            shown: None,
            ocr_ms: obs.ms,
            round_ms: frame.at.elapsed().as_millis() as u32,
        });
    }
    pub(super) fn clear_sample(&mut self) {
        if let Some(state) = &mut self.sample {
            state.clear();
            self.sample_changed();
        }
    }
    pub(super) fn sample_changed(&mut self) {
        self.evidence = None;
        if !self.guide.showing {
            self.guide = Default::default();
        }
        self.due = Instant::now();
    }
}

#[cfg(test)]
#[path = "../../tests/watch/sample.rs"]
mod tests;
