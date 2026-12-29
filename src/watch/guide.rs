//! One explicit, short-lived guide over an approved stream. Never sends
//! input. Commands are local and the voice receives only a fixed direction.
use super::*;
use crate::theme::key;

#[cfg(windows)]
pub(crate) const DURATION: u64 = 1750;

#[derive(Default)]
pub(super) struct Overlay {
    pub(super) visible: Option<Instant>,
    pub(super) showing: bool,
    narrated: bool,
    line: Option<(Instant, &'static str)>,
}
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Action {
    Say,
    Arrow,
    Zoom,
}
fn command(key: &str) -> Option<Action> {
    match key {
        "где цель" | "где рамка" | "скажи где" | "подскажи где" => {
            Some(Action::Say)
        }
        "покажи стрелкой" | "покажи на окне" | "отметь стрелкой" | "покажи стрелку" => {
            Some(Action::Arrow)
        }
        "увеличь фрагмент" | "приблизь" | "покажи крупнее" | "покажи лупу" => {
            Some(Action::Zoom)
        }
        _ => None,
    }
}

fn location([l, t, r, b]: frame::Bounds) -> &'static str {
    fn index(z: f32) -> usize {
        if z < 0.35 {
            0
        } else if z > 0.65 {
            2
        } else {
            1
        }
    }
    let x = index((l + r) * 0.5);
    let y = index((t + b) * 0.5);
    [
        [
            "Посмотри вверху слева.",
            "Сверху, ближе к центру.",
            "Посмотри вверху справа.",
        ],
        [
            "Слева, на середине окна.",
            "Посмотри в центре окна.",
            "Справа, на середине окна.",
        ],
        [
            "Посмотри внизу слева.",
            "Снизу, ближе к центру.",
            "Посмотри внизу справа.",
        ],
    ][y][x]
}

impl Session {
    fn guide_bounds(&self) -> Option<frame::Bounds> {
        if self.clicked.is_some()
            || self.painting.is_some()
            || self.pending.is_some()
            || self.review.is_some()
            || self.guide.showing
        {
            return None;
        }
        let proof = self.evidence.as_ref()?;
        let current = self.latest.as_ref()?;
        if current.paint_pending
            || self.guide.visible? != proof.returned
            || current.at.elapsed() > FRESH
            || proof.returned.elapsed() > VALID
        {
            return None;
        }
        let rect = proof.answer.bounds()?;
        let [l, t, r, b] = rect;
        (rect.iter().all(|v| (0.0..=1.0).contains(v)) && l < r && t < b).then_some(rect)
    }
    fn guide_data(&self) -> Option<(frame::Bounds, Arc<Frame>)> {
        let bounds = self.guide_bounds()?;
        let proof = self.evidence.as_ref()?;
        let current = self.latest.as_ref()?;
        if !Arc::ptr_eq(&proof.image, current) && !proof.image.unchanged_client(current) {
            return None;
        }
        Some((bounds, current.clone()))
    }
    fn clear_preview(&mut self) {
        self.latest = None;
        self.texture = None;
        self.evidence = None;
        self.guide.line = None;
        self.guide.visible = None;
        self.guide.showing = true;
        self.capture = Some(Instant::now());
    }
}

impl Watch {
    pub fn guide_stream(&self) -> Option<u64> {
        (self.open && self.active() && self.permit && !self.halt.stopped()).then_some(self.stream)
    }
    pub fn take_guide_line(&mut self) -> Option<&'static str> {
        if !self.open || !self.permit || self.halt.stopped() {
            return None;
        }
        let s = self.session.as_mut()?;
        if !self.auto_say && s.guide.line.is_none() {
            return None;
        }
        let requested = s.guide.line.take();
        if requested.is_none() && s.guide.narrated {
            return None;
        }
        let (bounds, _) = s.guide_data()?;
        let direction = location(bounds);
        if let Some((returned, old)) = requested {
            if old != direction || returned != s.evidence.as_ref()?.returned {
                return None;
            }
        }
        s.guide.narrated = true;
        Some(direction)
    }
    pub fn guide_phrase(&mut self, key: &str) -> bool {
        let Some(action) = command(key) else {
            return false;
        };
        if !self.open || !self.active() || !self.permit || self.halt.stopped() {
            return false;
        }
        self.guide_request(action, false);
        true
    }
    fn guide_request(&mut self, action: Action, may_activate: bool) {
        if !self.open || !self.permit || self.halt.stopped() {
            return;
        }
        let Some(s) = &mut self.session else {
            return;
        };
        let Some((bounds, proof)) = s.guide_data() else {
            self.note = "Подожди, пока свежая рамка будет целиком видна.".into();
            return;
        };
        if action == Action::Say {
            if let Some(p) = &s.evidence {
                s.guide.line = Some((p.returned, location(bounds)));
            }
            return;
        }
        let Some(lane) = &self.lane else {
            return;
        };
        let win = s.win.clone();
        let stream = self.stream;
        let lens = action == Action::Zoom;
        // Revoke the displayed proof *before* a queued F10 or capture can
        // act on it. No verification request is in flight at this point.
        s.clear_preview();
        self.note.clear();
        let scheduled = lane.submit(self.halt.clone(), move |stop| {
            #[cfg(windows)]
            let result =
                crate::desktop::watch_guide(&win, &proof, bounds, lens, may_activate, &stop)
                    .map(Event::Guided);
            #[cfg(not(windows))]
            let result = {
                let _ = (win, proof, bounds, lens, may_activate, stop);
                Err(PLATFORM.into())
            };
            Reply { stream, result }
        });
        if let Err(reason) = scheduled {
            s.guide.showing = false;
            s.capture = None;
            self.note = reason;
        }
    }
    pub(super) fn guide_controls(&mut self, ui: &mut egui::Ui) {
        let Some(s) = &self.session else {
            return;
        };
        let ready = s.guide_bounds().is_some();
        let mut request = None;
        ui.horizontal_wrapped(|ui|{
            ui.add_enabled_ui(ready,|ui|{
                if key(ui,"Где цель",false){request=Some(Action::Say);}
                if key(ui,"Стрелка на окне",false){request=Some(Action::Arrow);}
                if key(ui,"Увеличить",false){request=Some(Action::Zoom);}
            }).response.on_hover_text("Стрелка и лупа откроют выбранное окно на переднем плане. Клика не будет. По голосу они работают в уже открытом окне.");
            ui.checkbox(&mut self.auto_say,"Озвучивать").on_hover_text("Один раз за просмотр при включённом голосе. Ши́ро скажет, где рамка. Содержимое окна останется на экране.");
        });
        if let Some(action) = request {
            self.guide_request(action, true);
            ui.ctx().request_repaint();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn positions_are_coarse_and_utterances_are_exact() {
        for y in 0..3 {
            for x in 0..3 {
                let l = x as f32 / 3.0;
                let t = y as f32 / 3.0;
                let label = location([l, t, l + 0.2, t + 0.2]);
                assert!(label.len() < 90);
                assert!(label.ends_with('.'));
            }
        }
        assert_eq!(command("покажи стрелкой"), Some(Action::Arrow));
        assert_eq!(command("покажи крупнее"), Some(Action::Zoom));
        for q in [
            "покажи стрелкой и нажми",
            "кликни",
            "покажи пароль",
            "не показывай стрелку",
            "где цель нажми",
        ] {
            assert_eq!(command(q), None);
        }
    }
}
