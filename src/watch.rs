//! A private, explicitly started RGB feed from one selected window. One
//! native capture at a time, one unresolved OCR request, one F10 at most.
//! The worker returns observations only. It has no access to input APIs.
pub(crate) mod frame;
mod view;
#[cfg(windows)]
use crate::desktop::{watch_capture, watch_click};
use crate::{
    desktop::{Halt, Lane},
    Target, Worker,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use egui::{Context, TextureHandle};
use frame::{Answer, Frame, Hit};
use serde_json::{json, Value};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const PERIOD: Duration = Duration::from_millis(125);
const QUIET: Duration = Duration::from_millis(180);
const FRESH: Duration = Duration::from_millis(650);
const TIMEOUT: Duration = Duration::from_secs(25);
const VALID: Duration = Duration::from_secs(7);
const NO_TARGET: Duration = Duration::from_secs(24);
const TAG: u64 = 1 << 63;
const PREPARE: u64 = 1 << 62;
const DISCONNECTED: &str = "Распознавание окна остановлено. Проверь локальный движок.";
#[cfg(not(windows))]
const PLATFORM: &str = "Поток окна доступен в Windows 10 и 11.";
#[cfg(not(windows))]
fn watch_capture(_win: &Target, _halt: &Halt) -> Result<Frame, String> {
    Err(PLATFORM.into())
}
#[cfg(not(windows))]
fn watch_click(
    _win: &Target,
    _goal: &str,
    _hit: &Hit,
    _proof: &Frame,
    _stop: &Halt,
    _pressed: Instant,
) -> Result<(), String> {
    Err(PLATFORM.into())
}

enum Event {
    Image(Arc<Frame>),
    Clicked,
}
struct Reply {
    stream: u64,
    result: Result<Event, String>,
}
struct Request {
    image: Arc<Frame>,
    sent: Instant,
}
struct Evidence {
    image: Arc<Frame>,
    answer: Answer,
    returned: Instant,
    shown: Option<Instant>,
    ocr_ms: u32,
    round_ms: u32,
}
struct Session {
    win: Target,
    goal: String,
    latest: Option<Arc<Frame>>,
    pending: Option<Request>,
    evidence: Option<Evidence>,
    texture: Option<(Instant, TextureHandle)>,
    capture: Option<Instant>,
    clicked: Option<Instant>,
    began: Instant,
    due: Instant,
    frames: u32,
    queries: u32,
    stale: u32,
}
impl Session {
    fn new(win: Target, goal: String) -> Self {
        let now = Instant::now();
        Self {
            win,
            goal,
            latest: None,
            pending: None,
            evidence: None,
            texture: None,
            capture: None,
            clicked: None,
            began: now,
            due: now,
            frames: 0,
            queries: 0,
            stale: 0,
        }
    }
    fn next(&mut self, image: Arc<Frame>) {
        self.capture = None;
        if self.clicked.is_some() {
            return;
        }
        self.frames = self.frames.saturating_add(1);
        let identical = self
            .latest
            .as_ref()
            .is_some_and(|prev| prev.client == image.client && prev.rgb == image.rgb);
        if identical {
            if let (Some(prev), Some((stamp, _))) = (&self.latest, &mut self.texture) {
                if *stamp == prev.at {
                    *stamp = image.at;
                }
            }
        }
        if self.evidence.as_ref().is_some_and(|proof| {
            let bounds = proof.answer.bounds();
            let interval = if bounds.is_some() { VALID } else { NO_TARGET };
            proof.returned.elapsed() > interval || (!identical && !proof.image.same(&image, bounds))
        }) {
            self.evidence = None;
        }
        let interval = if identical && self.evidence.is_some() {
            QUIET
        } else {
            PERIOD
        };
        // Slow software-rendered windows need breathing room. Do not
        // continually schedule synchronous captures once rendering dominates.
        let budget = Duration::from_millis((3 * u64::from(image.capture_ms)).min(350));
        self.due = image.at + interval.max(budget);
        self.latest = Some(image);
    }
    fn request(&mut self, seq: u64, stream: u64) -> Option<Value> {
        if self.pending.is_some() || self.evidence.is_some() || self.clicked.is_some() {
            return None;
        }
        let img = self.latest.as_ref()?;
        if img.at.elapsed() > FRESH {
            return None;
        }
        let mut packet = json!({"cmd":"camera","op":"watch","seq":seq,"stream":stream,
            "target":self.goal,"repeat":true,"width":img.rgb.width(),"height":img.rgb.height()});
        packet["rgb"] = Value::String(STANDARD.encode(img.rgb.as_raw()));
        self.pending = Some(Request {
            image: img.clone(),
            sent: Instant::now(),
        });
        self.queries = self.queries.saturating_add(1);
        Some(packet)
    }
    fn receive(&mut self, v: &Value) -> Result<(), String> {
        let Some(request) = self.pending.take() else {
            return Ok(());
        };
        if request.sent.elapsed() > TIMEOUT
            || v.get("error").is_some_and(|e| !e.is_null() && e != "")
        {
            return Err(DISCONNECTED.into());
        }
        if v["protected"] == true {
            return Err("Защищённые данные. Продолжи самостоятельно.".into());
        }
        let answer = Answer::read(v, &self.goal, &request.image);
        if self
            .latest
            .as_ref()
            .is_none_or(|latest| !request.image.same(latest, answer.bounds()))
        {
            self.stale = self.stale.saturating_add(1);
            return Ok(());
        }
        self.evidence = Some(Evidence {
            image: request.image,
            answer,
            returned: Instant::now(),
            shown: None,
            ocr_ms: v["ms"]
                .as_f64()
                .filter(|v| (0.0..=60000.).contains(v))
                .unwrap_or_default()
                .round() as u32,
            round_ms: request.sent.elapsed().as_millis() as u32,
        });
        Ok(())
    }
    fn confirmation(&self, pressed: Instant) -> Option<(Hit, Arc<Frame>)> {
        let proof = self.evidence.as_ref()?;
        let Answer::Found(hit) = &proof.answer else {
            return None;
        };
        let current = self.latest.as_ref()?;
        if pressed.elapsed() > Duration::from_millis(620)
            || pressed < proof.shown?
            || current.at.elapsed() > FRESH
            || proof.returned.elapsed() > VALID
            || self.clicked.is_some()
            || self.pending.is_some()
            || !proof.image.same(current, Some(hit.bounds))
        {
            return None;
        }
        Some((hit.clone(), proof.image.clone()))
    }
}

#[derive(Default)]
struct Preparation {
    seq: u64,
    pending: bool,
    tried: bool,
}

#[derive(Default)]
pub struct Watch {
    pub open: bool,
    permit: bool,
    query: String,
    halt: Halt,
    lane: Option<Lane<Reply>>,
    session: Option<Session>,
    seq: u64,
    stream: u64,
    init: Preparation,
    note: String,
    detached: Option<String>,
    forget: bool,
}
impl Watch {
    pub fn emergency(&self) -> Halt {
        self.halt.clone()
    }
    pub fn tagged(v: &Value) -> bool {
        v["op"] == "watch"
            || v["op"] == "prepare_watch"
            || v["seq"].as_u64().is_some_and(|v| v >= PREPARE)
    }
    pub fn active(&self) -> bool {
        self.session.is_some()
    }
    fn prepare_packet(&mut self) -> Option<Value> {
        if !self.open || self.active() || self.init.tried || self.init.pending {
            return None;
        }
        self.init.seq = PREPARE | (self.init.seq.wrapping_add(1) & (PREPARE - 1));
        self.init.pending = true;
        // Empty-window warm-up only. No target, text, pixels or consent.
        Some(json!({"cmd":"camera","op":"prepare_watch","seq":self.init.seq}))
    }
    pub fn prepare(&mut self, worker: Option<&Worker>) {
        let Some(w) = worker else {
            return;
        };
        if let Some(msg) = self.prepare_packet() {
            if !w.send(msg) {
                self.init.pending = false;
                self.init.tried = true;
            }
        }
    }
    fn begin(&mut self, win: Target, ctx: &Context) {
        if !self.open || !self.permit || self.active() || !frame::valid_query(self.query.trim()) {
            return;
        }
        if frame::forbidden(self.query.trim()) || frame::private_context(&win.title) {
            self.finish(None, "Эту цель оставлю тебе. Кадры не запрашивались.");
            return;
        }
        self.halt.renew();
        self.stream = self.stream.wrapping_add(1).max(1);
        self.note.clear();
        self.lane.get_or_insert_with(|| {
            let wake = ctx.clone();
            Lane::new(move || wake.request_repaint())
        });
        self.session = Some(Session::new(win, self.query.trim().to_string()));
    }
    fn finish(&mut self, worker: Option<&Worker>, reason: impl Into<String>) {
        self.permit = false;
        self.halt.stop();
        if std::mem::take(&mut self.init.pending) {
            if let Some(w) = worker {
                w.send(json!({"cmd":"camera","op":"cancel","seq":self.init.seq}));
            }
        }
        if self.session.take().is_some() && self.seq >= TAG {
            if let Some(w) = worker {
                w.send(json!({"cmd":"camera","op":"cancel","seq":self.seq,"stream":self.stream}));
            }
        }
        if let Some(lane) = &self.lane {
            while lane.poll().is_ok() {}
        }
        self.note = reason.into();
    }
    pub fn close(&mut self, worker: Option<&Worker>) {
        self.finish(worker, "");
        self.detached = None;
        self.open = false;
        self.query.clear();
        self.forget = true;
    }
    fn reject(&mut self, worker: Option<&Worker>, reason: String) {
        self.close(worker);
        self.detached = Some(reason);
    }
    pub fn take_detach(&mut self) -> Option<String> {
        self.detached.take()
    }
    pub fn receive(&mut self, v: &Value, worker: Option<&Worker>) {
        if v["op"] == "prepare_watch" {
            if self.init.pending
                && v["event"] == "camera"
                && v.get("id").is_none()
                && v["seq"].as_u64() == Some(self.init.seq)
            {
                self.init.pending = false;
                self.init.tried = true;
            }
            return;
        }
        if self.halt.stopped()
            || v["event"] != "camera"
            || v.get("id").is_some()
            || v["seq"].as_u64() != Some(self.seq)
            || v.get("stream")
                .is_some_and(|n| n.as_u64() != Some(self.stream))
            || v["op"] != "watch"
        {
            return;
        }
        if let Some(s) = &mut self.session {
            self.note.clear();
            if let Err(reason) = s.receive(v) {
                self.reject(worker, reason);
            }
        }
    }

    pub fn approve(&mut self, pressed: Instant, worker: Option<&Worker>) {
        let (Some(lane), Some(s)) = (&self.lane, &mut self.session) else {
            return;
        };
        if !self.permit || self.halt.stopped() || s.clicked.is_some() {
            return;
        }
        let Some((hit, proof)) = s.confirmation(pressed) else {
            self.note = "Дождись зелёной рамки и нажми F10 ещё раз.".into();
            return;
        };
        let (win, goal, stream) = (s.win.clone(), s.goal.clone(), self.stream);
        self.note.clear();
        s.clicked = Some(pressed);
        s.evidence = None;
        if let Err(reason) = lane.submit(self.halt.clone(), move |stop| {
            let result =
                watch_click(&win, &goal, &hit, &proof, &stop, pressed).map(|_| Event::Clicked);
            Reply { stream, result }
        }) {
            self.finish(worker, reason);
        }
    }
    fn pump(&mut self, ctx: &Context, worker: &Worker) -> Result<Option<&'static str>, String> {
        let (Some(lane), Some(s)) = (&self.lane, &mut self.session) else {
            return Ok(None);
        };
        self.halt.check()?;
        while let Ok(reply) = lane.poll() {
            if reply.stream != self.stream {
                continue;
            }
            match reply.result? {
                Event::Image(image) => s.next(image),
                Event::Clicked => {
                    return Ok(Some(
                        "Нажала один раз. Поток остановлен. Проверь результат в окне.",
                    ))
                }
            }
        }
        if s.pending
            .as_ref()
            .is_some_and(|v| v.sent.elapsed() > TIMEOUT)
            || s.capture
                .is_some_and(|v| v.elapsed() > Duration::from_secs(3))
            || s.clicked
                .is_some_and(|v| v.elapsed() > Duration::from_secs(3))
        {
            return Err(
                "Окно или распознавание не ответило вовремя. Проверь результат вручную.".into(),
            );
        }
        if s.clicked.is_some() {
            ctx.request_repaint_after(Duration::from_millis(240));
            return Ok(None);
        }
        let now = Instant::now();
        if s.capture.is_none() && now >= s.due {
            let win = s.win.clone();
            let stream = self.stream;
            lane.submit(self.halt.clone(), move |stop| {
                let result = watch_capture(&win, &stop).map(|img| Event::Image(Arc::new(img)));
                Reply { stream, result }
            })?;
            s.capture = Some(now);
            s.due = now + PERIOD;
        }
        // The native lane wakes egui when a frame arrives. While it is
        // idle, wake at the next capture deadline instead of polling.
        ctx.request_repaint_after(if s.capture.is_some() {
            Duration::from_millis(360)
        } else {
            s.due.saturating_duration_since(now)
        });
        let next = TAG | (self.seq.wrapping_add(1) & !TAG);
        if let Some(packet) = s.request(next, self.stream) {
            self.halt.check()?;
            if !worker.send(packet) {
                return Err(DISCONNECTED.into());
            }
            // CameraLink atomically replaces any unfinished warm-up.
            self.init.pending = false;
            self.init.tried = true;
            self.seq = next;
            self.note.clear();
        }
        Ok(None)
    }
    pub fn tick(&mut self, ctx: &Context, worker: Option<&Worker>, target: Option<&Target>) {
        if std::mem::take(&mut self.forget) {
            egui::TextEdit::store_state(ctx, egui::Id::new(view::SEARCH), Default::default());
        }
        if !self.active() {
            if let Some(lane) = &self.lane {
                while lane.poll().is_ok() {}
            }
            return;
        }
        if !self.open
            || !self.permit
            || self.halt.stopped()
            || self.session.as_ref().map(|v| &v.win) != target
        {
            self.close(worker);
            return;
        }
        let Some(w) = worker else {
            self.finish(None, DISCONNECTED);
            return;
        };
        match self.pump(ctx, w) {
            Ok(Some(note)) => self.finish(worker, note),
            Err(reason) => self.reject(worker, reason),
            _ => (),
        }
    }
}
impl Drop for Watch {
    fn drop(&mut self) {
        self.halt.stop();
    }
}

#[cfg(test)]
#[path = "../tests/watch/client.rs"]
mod tests;
