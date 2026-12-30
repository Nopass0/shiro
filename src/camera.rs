//! A local camera is an observation source only. No camera text goes to ask,
//! desktop, voice, mood or history. Dropping a session revokes all older replies.
mod calibration;
pub(crate) mod document;
mod frame;
#[cfg(windows)]
#[path = "camera/windows.rs"]
mod media;
mod view;

use super::{bridge::Worker, desktop::Halt};
use base64::{engine::general_purpose::STANDARD, Engine};
use egui::{Context, Id, TextEdit, TextureHandle};
use frame::{Image, Size};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering::Release},
        Arc, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

const INTERVALS: [u64; 4] = [3, 5, 10, 30];
const TTL: Duration = Duration::from_secs(45);
const CONNECT: Duration = Duration::from_secs(15);
const SEARCH: &str = "camera-search-phrase";
type Point = [f32; 2];
type Quad = [Point; 4];

#[derive(Clone, Default)]
struct Device {
    label: String,
    #[cfg(windows)]
    link: Vec<u16>,
}
#[derive(Clone, Copy)]
struct Mode {
    size: Size,
    turn: Option<u32>,
}
impl Default for Mode {
    fn default() -> Self {
        Self {
            size: Size::Full,
            turn: None,
        }
    }
}

struct Feed {
    halt: Halt,
    want: AtomicBool,
    latest: Mutex<Option<Arc<Image>>>,
    repaint: Context,
}

impl Feed {
    fn stopped(&self) -> bool {
        self.halt.stopped()
    }
    #[cfg(any(windows, test))]
    fn wanted(&self) -> bool {
        self.want.load(std::sync::atomic::Ordering::Acquire)
    }
    #[cfg(any(windows, test))]
    fn publish(&self, image: Image) {
        if let Ok(mut slot) = self.latest.lock() {
            if !self.stopped() && self.wanted() {
                *slot = Some(Arc::new(image));
                drop(slot);
                self.repaint.request_repaint();
            }
        }
    }
}

type Capture = Result<Vec<Device>, String>;
struct Job {
    thread: JoinHandle<Capture>,
    feed: Arc<Feed>,
    streaming: bool,
    connecting: Option<Instant>,
}

#[cfg(not(windows))]
mod media {
    use super::*;
    pub(super) fn run(_: Option<Device>, _: Mode, _: Arc<Feed>) -> Capture {
        Err("Захват с камеры доступен в Windows 10 и 11.".into())
    }
}

#[derive(Default)]
struct Scene {
    description: String,
    ocr: String,
    quad: Option<Quad>,
    marks: Vec<Mark>,
    ms: Option<u64>,
}
struct Mark {
    label: String,
    confidence: Option<f32>,
    bbox: Option<[f32; 4]>,
}

fn clean(value: &str, limit: usize) -> String {
    value
        .chars()
        .filter(|&c| {
            (c == '\n' || !c.is_control())
                && !matches!(c,'\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
        })
        .take(limit)
        .collect::<String>()
        .trim()
        .to_owned()
}

fn valid_quad(q: &Quad) -> bool {
    // Clockwise in screen space, top-left first. Reject folded or tiny patches.
    q.iter().flatten().all(|v| (0.0..=1.).contains(v))
        && q[0][1] + q[1][1] < q[2][1] + q[3][1]
        && q[0][0] + q[3][0] < q[1][0] + q[2][0]
        && (0..4)
            .map(|i| {
                let [a, b] = q[i];
                let [c, d] = q[(i + 1) % 4];
                a * d - b * c
            })
            .sum::<f32>()
            >= 0.07
        && (0..4).all(|i| {
            let [a, b] = q[i];
            let [c, d] = q[(i + 1) % 4];
            let [e, f] = q[(i + 2) % 4];
            (c - a).hypot(d - b) >= 0.06 && (c - a) * (f - b) - (e - a) * (d - b) >= 0.008
        })
}

impl Scene {
    fn read(v: &Value) -> Self {
        let mut result = Self {
            description: clean(v["text"].as_str().unwrap_or_default(), 900),
            ocr: clean(v["ocr"].as_str().unwrap_or_default(), 4500),
            quad: serde_json::from_value(v["quad"].clone())
                .ok()
                .filter(valid_quad),
            ms: v["ms"]
                .as_f64()
                .filter(|n| (0.0..=600_000.).contains(n))
                .map(|n| n.round() as u64),
            ..Default::default()
        };
        if let Some(objects) = v["objects"].as_array() {
            for obj in objects.iter().take(24) {
                let label = clean(obj["label"].as_str().unwrap_or_default(), 80);
                let confidence = obj["confidence"]
                    .as_f64()
                    .filter(|n| (0.0..=1.).contains(n))
                    .map(|n| n as f32);
                let bbox = serde_json::from_value::<[f32; 4]>(obj["bbox"].clone())
                    .ok()
                    .filter(|b| {
                        b.iter().all(|n| (0.0..=1.).contains(n)) && b[0] < b[2] && b[1] < b[3]
                    });
                if !label.is_empty() || bbox.is_some() {
                    result.marks.push(Mark {
                        label,
                        confidence,
                        bbox,
                    });
                }
            }
        }
        result
    }
}

#[derive(Default)]
struct Shot {
    live: Option<Arc<Image>>,
    still: Option<Arc<Image>>,
    texture: Option<TextureHandle>,
    uploaded: Option<(Instant, bool)>,
    scene: Option<Scene>,
    target: String,
    whole_frame: bool,
    pts: Vec<Point>,
    marking: bool,
    calibrated: Option<calibration::Pattern>,
    calibrating: Option<calibration::Pattern>,
    repeat: bool,
    due: Option<Instant>,
    pending: Option<Instant>,
    previous: Option<Instant>,
    fps: f32,
}

impl Shot {
    fn displayed(&self) -> Option<&Arc<Image>> {
        self.still.as_ref().or(self.live.as_ref())
    }
    fn can_search(&self) -> bool {
        if !self.whole_frame {
            return self.marked();
        }
        let label = self.target.trim();
        !self.repeat
            && !self.marking
            && self.pts.is_empty()
            && self.calibrated.is_none()
            && self.calibrating.is_none()
            && label.chars().count() <= 72
            && (3..=48).contains(&label.chars().filter(|c| c.is_alphanumeric()).count())
    }

    fn select(&mut self) {
        self.whole_frame = false;
        self.still = self.displayed().cloned();
        self.scene = None;
        self.marking = true;
        self.calibrated = None;
        self.pts.clear();
        self.repeat = false;
        self.due = None;
    }
    fn quad(&self) -> Option<Quad> {
        self.pts.as_slice().try_into().ok().filter(valid_quad)
    }
    fn marked(&self) -> bool {
        !self.marking || self.quad().is_some()
    }
    fn resume(&mut self) {
        self.still = None;
        self.scene = None;
        self.live = None;
        self.previous = None;
        self.uploaded = None;
        self.texture = None;
        if self.quad().is_none() {
            self.pts.clear()
        }
        self.marking = !self.pts.is_empty();
    }
    fn receive(&mut self, image: Arc<Image>) {
        if let Some(prev) = self.previous {
            let interval = image.at.saturating_duration_since(prev).as_secs_f32();
            if interval > 0. {
                let fps = (1. / interval).min(60.);
                self.fps = if self.fps == 0. {
                    fps
                } else {
                    0.8 * self.fps + 0.2 * fps
                };
            }
        }
        self.previous = Some(image.at);
        self.live = Some(image);
    }
}

pub struct Camera {
    // The media thread can stop on F9 even if the UI is drawing a texture.
    halt: Halt,
    thread: Option<Job>,
    devices: Vec<Device>,
    selected: usize,
    mode: Mode,
    period: usize,
    seq: u64,
    shot: Shot,
    calibration: calibration::Calibration,
    note: String,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            halt: Halt::default(),
            thread: None,
            devices: Vec::new(),
            selected: 0,
            mode: Mode::default(),
            period: 1,
            seq: 0,
            shot: Shot::default(),
            calibration: Default::default(),
            note: String::new(),
        }
    }
}

impl Camera {
    pub fn emergency(&self) -> Halt {
        self.halt.clone()
    }
    pub fn idle_for_window(&self) -> bool {
        self.thread.is_none()
            && self.shot.pending.is_none()
            && self.shot.calibrating.is_none()
            && !self.calibration.painting()
    }
    fn active(&self) -> bool {
        self.thread
            .as_ref()
            .is_some_and(|j| j.streaming && !j.feed.stopped())
    }
    fn start(&mut self, ctx: &Context, scan: bool) {
        if self.thread.is_some() {
            return;
        }
        let device = if scan {
            self.devices.clear();
            self.selected = 0;
            None
        } else {
            let Some(device) = self.devices.get(self.selected).cloned() else {
                return;
            };
            Some(device)
        };
        self.note.clear();
        self.shot = Shot::default();
        self.calibration.cancel();
        self.halt.renew();
        let feed = Arc::new(Feed {
            halt: self.halt.clone(),
            want: AtomicBool::new(true),
            latest: Mutex::new(None),
            repaint: ctx.clone(),
        });
        let source = feed.clone();
        let mode = self.mode;
        match std::thread::Builder::new()
            .name("shiro-camera".into())
            .spawn(move || {
                let result = media::run(device, mode, source.clone());
                source.repaint.request_repaint();
                result
            }) {
            Ok(thread) => {
                self.thread = Some(Job {
                    thread,
                    feed,
                    streaming: !scan,
                    connecting: Some(Instant::now()),
                })
            }
            Err(_) => self.note = "Не удалось запустить поток камеры.".into(),
        }
    }

    fn cancel(&mut self) -> Option<Value> {
        self.calibration.cancel();
        self.shot.calibrating = None;
        self.shot.repeat = false;
        self.shot.due = None;
        self.shot.pending.take()?;
        Some(json!({"cmd":"camera","op":"cancel","seq":self.seq}))
    }

    pub fn stop(&mut self) -> Option<Value> {
        self.halt.stop();
        if let Some(job) = &self.thread {
            // Also drop egui's private undo history for the search field.
            TextEdit::store_state(&job.feed.repaint, Id::new(SEARCH), Default::default());
            if let Ok(mut slot) = job.feed.latest.lock() {
                *slot = None;
            }
        }
        let cancel = self.cancel();
        self.shot = Shot::default();
        self.note.clear();
        cancel
    }

    fn poll(&mut self) -> Option<Value> {
        let mut cancel = None;
        if self
            .thread
            .as_ref()
            .is_some_and(|job| job.thread.is_finished())
        {
            let job = self.thread.take()?;
            let stopped = job.feed.stopped();
            TextEdit::store_state(&job.feed.repaint, Id::new(SEARCH), Default::default());
            let outcome = job
                .thread
                .join()
                .unwrap_or_else(|_| Err("Поток камеры остановлен.".into()));
            if !stopped || self.shot.displayed().is_some() || self.shot.pending.is_some() {
                cancel = self.stop();
            }
            if !stopped {
                match outcome {
                    Ok(devices) if !job.streaming => {
                        self.devices = devices;
                        if self.devices.is_empty() {
                            self.note = "Камеры не найдены. Подключи камеру и обнови список.".into()
                        }
                    }
                    Ok(_) => self.note = "Видеопоток завершён.".into(),
                    Err(reason) => self.note = reason,
                }
            }
        }
        if let Some(job) = &mut self.thread {
            if job.feed.stopped() {
                if self.shot.displayed().is_some() || self.shot.pending.is_some() {
                    return self.stop();
                }
            } else if job
                .connecting
                .is_some_and(|started| started.elapsed() > CONNECT)
            {
                cancel = self.stop();
                self.note = "Камера не ответила. Проверь подключение и драйвер.".into();
            } else if !self.calibration.painting() {
                if let Some(image) = job.feed.latest.lock().ok().and_then(|mut v| v.take()) {
                    if image.valid(self.mode.size) {
                        job.connecting = None;
                        self.shot.receive(image);
                    }
                }
            }
        }
        if self.shot.pending.is_some_and(|at| at.elapsed() > TTL) {
            cancel = self.cancel();
            self.note = "Анализ не ответил вовремя. Повтори вручную.".into();
        }
        cancel.or_else(|| self.marker_tick())
    }

    fn request(&mut self, automatic: bool) -> Option<Value> {
        if !self.active() || self.calibration.painting() {
            return None;
        }
        let s = &mut self.shot;
        if s.pending.is_some() || !s.can_search() || (automatic && !s.repeat) {
            return None;
        }
        let image = if automatic || s.still.is_none() {
            s.live
                .as_ref()
                .filter(|p| p.at.elapsed() < Duration::from_secs(2))?
                .clone()
        } else {
            s.still.clone()?
        };
        if image.w.min(image.h) < 32
            || !image.valid(self.mode.size)
            || (automatic && s.still.as_ref().is_some_and(|p| p.at >= image.at))
        {
            return None;
        }
        self.seq = self.seq.checked_add(1)?;
        let mut packet = json!({
            "cmd":"camera", "op":"inspect", "seq":self.seq,
            "width":image.w, "height":image.h, "repeat":automatic,
            "target":clean(&s.target,128), "quad":s.quad()
        });
        if s.whole_frame {
            packet["whole_frame"] = json!(true);
        }
        if let Some(pattern) = s.calibrated {
            if s.quad().is_none() {
                return None;
            }
            packet["calibrated"] = json!(true);
            packet["monitor"] = json!(pattern.size);
        }
        packet["rgb"] = Value::String(STANDARD.encode(&image.rgb));
        if self.halt.stopped() {
            return None;
        }
        s.still = Some(image);
        s.scene = None;
        s.pending = Some(Instant::now());
        s.due = None;
        self.note.clear();
        Some(packet)
    }

    pub fn receive(&mut self, v: &Value) {
        if v["event"] != "camera"
            || self.halt.stopped()
            || self.shot.pending.is_none_or(|sent| sent.elapsed() > TTL)
            || v.get("id").is_some()
            || v["seq"].as_u64() != Some(self.seq)
        {
            return;
        }
        self.shot.pending = None;
        if self.marker_result(v) {
            return;
        }
        if let Some(reason) = v["error"].as_str().filter(|e| !e.is_empty()) {
            self.shot.repeat = false;
            self.note = clean(reason, 220);
            return;
        }
        let scene = Scene::read(v);
        if scene.description.is_empty()
            && scene.ocr.is_empty()
            && scene.marks.is_empty()
            && scene.quad.is_none()
        {
            self.shot.repeat = false;
            self.note = "На кадре ничего не удалось разобрать.".into();
            return;
        }
        self.shot.scene = Some(scene);
        self.schedule();
    }

    fn schedule(&mut self) {
        self.shot.due = self
            .shot
            .repeat
            .then(|| Instant::now() + Duration::from_secs(INTERVALS[self.period]));
    }

    pub fn issue(&mut self, worker: Option<&Worker>, packet: Option<Value>) {
        if let Some(packet) = packet {
            let inspect = packet["op"] == "inspect" || packet["op"] == "calibrate";
            if inspect && self.halt.stopped() {
                return;
            }
            if !worker.is_some_and(|w| w.send(packet)) && inspect {
                let _ = self.cancel();
                self.note = "Локальный анализ недоступен. Повтори вручную.".into();
            }
        }
    }

    pub fn tick(&mut self, worker: Option<&Worker>, hidden: bool) {
        let packet = if hidden && self.active() {
            self.stop()
        } else {
            self.poll()
        };
        self.issue(worker, packet);
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        self.calibration.cancel();
        self.halt.stop();
    }
}

#[cfg(test)]
#[path = "../tests/camera/client.rs"]
mod tests;
