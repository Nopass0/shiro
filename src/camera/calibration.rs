//! Four temporary, physical-pixel ArUco markers. The popup owns no camera,
//! never takes focus, and cannot deliver input to the application behind it.
use super::{Camera, Feed, Image, Shot};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
#[cfg(windows)]
mod native;

const CANCELLED: &str = "Калибровка остановлена. Углы не сохранены.";
const NO_SCREEN: &str = "Не удалось открыть выбранный монитор. Проверь подключение.";
const NOT_FOUND: &str = "Не удалось сверить четыре метки. Покажи камере весь монитор и повтори.";
const MOVED: &str = "Ракурс изменился. Повтори калибровку или укажи углы заново.";
const WAIT: Duration = Duration::from_millis(950);
const TIMEOUT: Duration = Duration::from_secs(4);

// OpenCV DICT_4X4_50, IDs 0..3, markerSize=6 including the black border.
// Most significant bit on the left. One denotes white. The same iterator
// drives GDI and the independent synthetic RGB test.
#[cfg(any(windows, test))]
const CODES: [[u8; 6]; 4] = [
    [0, 22, 10, 6, 4, 0],
    [0, 0, 30, 18, 20, 0],
    [0, 6, 6, 4, 26, 0],
    [0, 18, 18, 8, 12, 0],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pattern {
    pub size: [u32; 2],
    pub marker: u32,
    pub inset: u32,
}
impl Pattern {
    #[cfg(any(windows, test))]
    pub fn new([w, h]: [u32; 2]) -> Option<Self> {
        let side = w.min(h);
        if side < 240 || w.max(h) > 16384 || !(0.38..=3.65).contains(&(w as f64 / h as f64)) {
            return None;
        }
        let marker = 6 * (side / 30);
        let inset = marker.div_ceil(4);
        Some(Self {
            size: [w, h],
            marker,
            inset,
        })
    }
    #[cfg(any(windows, test))]
    pub fn cells(self, mut cell: impl FnMut(i32, i32, i32, bool)) {
        let [w, h] = self.size;
        let (s, m) = (self.marker, self.inset);
        let n = s / 6;
        for ([x, y], rows) in [
            [m, m],
            [w - m - s, m],
            [w - m - s, h - m - s],
            [m, h - m - s],
        ]
        .into_iter()
        .zip(CODES)
        {
            for (r, row) in rows.into_iter().enumerate() {
                for c in 0..6 {
                    cell(
                        (x + c * n) as i32,
                        (y + r as u32 * n) as i32,
                        n as i32,
                        row & (1 << (5 - c)) != 0,
                    )
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Monitor {
    id: usize,
    origin: [i32; 2],
    pattern: Pattern,
    primary: bool,
}
impl Monitor {
    pub fn name(&self, i: usize) -> String {
        let [w, h] = self.pattern.size;
        format!(
            "Монитор {}  ·  {w} × {h}{}",
            i + 1,
            if self.primary {
                "  ·  основной"
            } else {
                ""
            }
        )
    }
}
type Sample = Result<(Pattern, Arc<Image>), String>;
#[derive(Default)]
pub(super) struct Calibration {
    pub options: Vec<Monitor>,
    pub selected: usize,
    cancel: Arc<AtomicBool>,
    job: Option<JoinHandle<Sample>>,
}
impl Calibration {
    pub fn painting(&self) -> bool {
        self.job.is_some()
    }
    pub fn cancel(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.options.clear();
        self.selected = 0;
    }
    pub fn list(&mut self) -> bool {
        self.selected = 0;
        #[cfg(windows)]
        {
            self.options = native::monitors();
        }
        !self.options.is_empty()
    }
    fn start(&mut self, feed: Arc<Feed>) -> Result<(), String> {
        if self.painting() || feed.stopped() {
            return Err(CANCELLED.into());
        }
        let selected = *self.options.get(self.selected).ok_or(NO_SCREEN)?;
        self.options.clear();
        self.selected = 0;
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        feed.want.store(true, Ordering::Release);
        self.job = Some(
            std::thread::Builder::new()
                .name("camera-markers".into())
                .spawn(move || {
                    #[cfg(windows)]
                    let result = native::sample(selected, &feed, &cancel);
                    #[cfg(not(windows))]
                    let result = {
                        let _ = (cancel, selected);
                        Err(NO_SCREEN.into())
                    };
                    feed.repaint.request_repaint();
                    result
                })
                .map_err(|_| NO_SCREEN)?,
        );
        Ok(())
    }
    fn take(&mut self) -> Option<Sample> {
        if !self.job.as_ref().is_some_and(JoinHandle::is_finished) {
            return None;
        }
        let result = self
            .job
            .take()?
            .join()
            .unwrap_or_else(|_| Err(NO_SCREEN.into()));
        (!self.cancel.load(Ordering::Acquire)).then_some(result)
    }
}

#[cfg(any(windows, test))]
fn frame(feed: &Feed, shown: Instant, now: Instant) -> Result<Option<Arc<Image>>, String> {
    if feed.stopped() {
        return Err(CANCELLED.into());
    }
    if now.saturating_duration_since(shown) >= TIMEOUT {
        return Err("Камера не передала свежий кадр. Калибровка прервана.".into());
    }
    let mut latest = feed.latest.lock().map_err(|_| CANCELLED)?;
    if latest
        .as_ref()
        .is_some_and(|v| v.at >= shown + WAIT && v.at <= now)
    {
        Ok(latest.take())
    } else {
        Ok(None)
    }
}

impl Shot {
    pub(super) fn clear_corners(&mut self) {
        self.whole_frame = false;
        self.marking = false;
        self.pts.clear();
        self.calibrated = None;
        self.scene = None;
    }
}

impl Camera {
    pub(super) fn show_markers(&mut self) {
        if !self.active()
            || self.shot.repeat
            || self.shot.whole_frame
            || self.shot.pending.is_some()
            || self.calibration.painting()
        {
            return;
        }
        let Some(job) = self.thread.as_ref() else {
            return;
        };
        if let Err(e) = self.calibration.start(job.feed.clone()) {
            self.note = e;
            return;
        }
        self.note.clear();
        self.shot.clear_corners();
        self.shot.resume();
    }

    pub(super) fn send_markers(&mut self, sample: Sample) -> Option<Value> {
        if !self.active() || self.shot.pending.is_some() {
            return None;
        }
        let (pattern, image) = match sample {
            Ok((p, v))
                if v.valid(self.mode.size)
                    && v.w.min(v.h) >= 32
                    && v.at.elapsed() < Duration::from_secs(2) =>
            {
                (p, v)
            }
            Ok(_) => {
                self.note = NOT_FOUND.into();
                return None;
            }
            Err(e) => {
                self.note = e;
                return None;
            }
        };
        self.seq = self.seq.checked_add(1)?;
        let mut msg = json!({"cmd":"camera","op":"calibrate","seq":self.seq,
            "width":image.w,"height":image.h,"monitor":pattern.size,
            "marker_px":pattern.marker,"inset_px":pattern.inset});
        msg["rgb"] = Value::String(STANDARD.encode(&image.rgb));
        if self.halt.stopped() {
            return None;
        }
        self.shot.calibrating = Some(pattern);
        self.shot.pending = Some(Instant::now());
        Some(msg)
    }

    pub(super) fn marker_tick(&mut self) -> Option<Value> {
        let sample = self.calibration.take()?;
        self.send_markers(sample)
    }

    pub(super) fn marker_result(&mut self, v: &Value) -> bool {
        let s = &mut self.shot;
        if v["moved"] == true && s.calibrated.is_some() {
            s.clear_corners();
            s.repeat = false;
            s.due = None;
            s.resume();
            self.note = MOVED.into();
            return true;
        }
        let Some(pattern) = s.calibrating.take() else {
            return false;
        };
        if let Some(reason) = v["error"].as_str().filter(|e| !e.is_empty()) {
            self.note = super::clean(reason, 220);
            return true;
        }
        let quad = serde_json::from_value(v["quad"].clone())
            .ok()
            .filter(super::valid_quad);
        let confidence = v["confidence"].as_f64().unwrap_or_default();
        if let Some(q) =
            quad.filter(|_| v["calibration"] == true && confidence > 0. && confidence <= 1.)
        {
            s.pts = q.to_vec();
            s.marking = true;
            s.calibrated = Some(pattern);
            s.scene = None;
            self.note.clear();
        } else {
            self.note = NOT_FOUND.into();
        }
        true
    }
}

#[cfg(test)]
#[path = "../../tests/camera/calibration.rs"]
mod tests;
