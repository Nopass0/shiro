//! A private, explicitly started RGB feed from one selected window. One
//! native capture at a time, one unresolved OCR request, one click per F10.
//! The worker returns observations only. It has no access to input APIs.
mod exemplar;
mod foil;
mod foil_rule;
mod form;
pub(crate) mod frame;
pub(crate) mod guide;
pub(crate) mod practice;
mod route;
mod runs;
mod sample;
mod spoken;
#[cfg(any(windows, test))]
pub(crate) mod selection;
#[cfg(any(windows, test))]
mod trail;
#[cfg(windows)]
pub(crate) mod trail_window;
mod view;
#[cfg(windows)]
use crate::desktop::{watch_capture, watch_click};
use crate::{
    desktop::{Halt, Lane},
    Target, Worker,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use egui::{Context, TextureHandle};
use form::FormRole;
use frame::{Answer, Click, Frame, Hit};
use serde_json::{json, Value};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const PERIOD: Duration = Duration::from_millis(125);
const QUIET: Duration = Duration::from_millis(180);
pub(crate) const FRESH: Duration = Duration::from_millis(650);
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
    _file: Option<&practice::Selection>,
    _stop: &Halt,
    _pressed: Instant,
) -> Result<Click, String> {
    Err(PLATFORM.into())
}

enum Receipt {
    Single,
    Selection(bool),
    Step(route::Change),
}
enum Event {
    Image(Arc<Frame>),
    Marked(Arc<Frame>, Option<sample::Observation>),
    Recheck(Arc<Frame>),
    #[cfg(windows)]
    Guided(bool),
    Clicked(Receipt),
}
struct Reply {
    stream: u64,
    result: Result<Event, String>,
}
struct Request {
    image: Arc<Frame>,
    sent: Instant,
    invalidated: bool,
}
struct Evidence {
    image: Arc<Frame>,
    answer: Answer,
    fields: Option<[frame::Bounds; 2]>,
    returned: Instant,
    shown: Option<Instant>,
    ocr_ms: u32,
    round_ms: u32,
}
// Explicit request for one fresh verification of exactly the three fields
// just shown. Any changed client pixel revokes this request, even if it
// changes back while the independent OCR is running.
struct Review {
    image: Arc<Frame>,
    boxes: [frame::Bounds; 3],
    started: Instant,
}
struct Session {
    voice: Option<spoken::Vocal>,
    sample: Option<sample::Demonstration>,
    guide: guide::Overlay,
    win: Target,
    goal: String,
    hint: bool,
    form: Option<FormRole>,
    review: Option<Review>,
    transfer: bool,
    selected: Option<practice::Selection>,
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
    rechecked: bool,
    painting: Option<Instant>,
}

/// One channel suffices if every RGB triplet agrees. The sparse pass only
/// rejects colourful windows early. Every accepted pixel is checked below.
fn gray_rows(rgb: &image::RgbImage) -> Option<Vec<u8>> {
    let pixels = rgb.as_raw().chunks_exact(3);
    let color = |p: &[u8]| p[0] != p[1] || p[0] != p[2];
    if pixels.clone().step_by(257).any(color) {
        return None;
    }
    let mut gray = Vec::with_capacity(pixels.len());
    for p in pixels {
        if color(p) {
            return None;
        }
        gray.push(p[0]);
    }
    Some(gray)
}

impl Session {
    fn new(win: Target, goal: String) -> Self {
        let now = Instant::now();
        Self {
            win,
            goal,
            hint: false,
            sample: None,
            voice: None,
            form: None,
            transfer: false,
            review: None,
            selected: None,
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
            rechecked: false,
            painting: None,
            guide: Default::default(),
        }
    }
    fn recheck(&mut self, fresh: Arc<Frame>) {
        // A preflight veto guarantees that no input was dispatched. Keep
        // only the selected window and label, not the old authorization.
        let (hint, form, transfer) = (self.hint, self.form, self.transfer);
        *self = Self::new(self.win.clone(), self.goal.clone());
        self.hint = hint;
        self.form = form;
        self.transfer = transfer;
        self.rechecked = true;
        self.next(fresh);
    }
    fn after_veto(&mut self, stream: &mut u64, fresh: Arc<Frame>) -> Result<(), String> {
        // Only an actual attempted input may be vetoed. A failed capture,
        // new client size, lost focus or dispatch error must stop the feed.
        if self.manual()
            || self.clicked.take().is_none()
            || fresh.at.elapsed() > FRESH
            || self.latest.as_ref().is_none_or(|old| {
                old.client != fresh.client || old.rgb.dimensions() != fresh.rgb.dimensions()
            })
        {
            return Err(frame::CHANGED.into());
        }
        *stream = stream.wrapping_add(1).max(1);
        self.recheck(fresh);
        Ok(())
    }
    fn compares(&self) -> bool {
        self.hint
            && self.form == Some(FormRole::Compare)
            && !self.transfer
            && self.selected.is_none()
            && form::comparison(&self.goal).is_some()
    }
    fn manual(&self) -> bool {
        if self.voice.is_some() || self.sample.is_some() {
            return true;
        }
        if self.compares() && self.review.is_some() {
            return false;
        }
        self.hint || self.form.is_some() || (practice::open(&self.goal) && self.selected.is_none())
    }
    fn can_choose_row(&self) -> bool {
        self.compares()
            && self.review.is_none()
            && self.clicked.is_none()
            && self.pending.is_none()
            && self.evidence.as_ref().is_some_and(|proof| {
                matches!(proof.answer, Answer::Hint(..))
                    && proof.fields.is_some()
                    && proof.shown.is_some()
                    && proof.returned.elapsed() <= VALID
                    && self.latest.as_ref().is_some_and(|img| {
                        img.at.elapsed() <= FRESH && proof.image.unchanged_client(img)
                    })
            })
    }
    fn choose_row(&mut self, stream: &mut u64) {
        if self.can_choose_row() {
            // A preview can never be promoted to a click. Require a fresh
            // capture, an independent OCR, a visible overlay and a new F10.
            let Some(proof) = self.evidence.take() else {
                return;
            };
            let (Some(id), Some([date, amount])) = (proof.answer.bounds(), proof.fields) else {
                return;
            };
            self.review = Some(Review {
                image: proof.image,
                boxes: [id, date, amount],
                started: Instant::now(),
            });
            self.latest = None;
            self.texture = None;
            self.capture = None;
            self.rechecked = false;
            self.due = Instant::now();
            *stream = stream.wrapping_add(1).max(1);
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
        if self.review.as_ref().is_some_and(|requested| {
            image.paint_pending
                || requested.started.elapsed() > TIMEOUT
                || (!identical && !requested.image.unchanged_client(&image))
        }) {
            self.review = None;
            self.evidence = None;
            self.rechecked = true;
            if let Some(query) = &mut self.pending {
                query.invalidated = true;
            }
        }
        if identical {
            if let (Some(prev), Some((stamp, _))) = (&self.latest, &mut self.texture) {
                if *stamp == prev.at {
                    *stamp = image.at;
                }
            }
        }
        // A transient duplicate must invalidate pending OCR even if the
        // original image returns before the reply is received.
        if !identical {
            if let Some(query) = self.pending.as_mut().filter(|q| !q.invalidated) {
                query.invalidated = if self.voice.is_some() || self.transfer || self.form.is_some() {
                    !query.image.unchanged_client(&image)
                } else {
                    !query.image.same(&image, None)
                };
            }
        }
        if (self.hint || self.transfer) && image.paint_pending {
            self.painting.get_or_insert(image.at);
            self.evidence = None;
            // Even if a similar row reappears, require a new inference.
            if let Some(query) = self.pending.as_mut() {
                query.invalidated = true;
            }
            let budget = Duration::from_millis((3 * u64::from(image.capture_ms)).min(350));
            let delay = if self.waiting_for_paint() {
                Duration::from_millis(50)
            } else {
                QUIET
            };
            self.due = image.at + budget.max(delay);
            self.latest = Some(image);
            return;
        }
        self.painting = None;
        if self.evidence.as_ref().is_some_and(|proof| {
            let bounds = proof.answer.bounds();
            let interval = if bounds.is_some() { VALID } else { NO_TARGET };
            proof.returned.elapsed() > interval
                || (!identical && !self.matches(&proof.image, &image, bounds))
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
    fn matches(&self, original: &Frame, current: &Frame, bounds: Option<frame::Bounds>) -> bool {
        if self.voice.is_some() || self.transfer || self.form.is_some() || self.sample.is_some() {
            original.unchanged_client(current)
        } else {
            original.same(current, bounds)
        }
    }
    fn waiting_for_paint(&self) -> bool {
        (self.hint || self.transfer)
            && self
                .painting
                .is_some_and(|at| at.elapsed() < frame::PAINT_BUDGET)
    }
    fn request(&mut self, seq: u64, stream: u64) -> Option<Value> {
        if self.sample.is_some() || self.painting.is_some() {
            return None;
        }
        if self.pending.is_some() || self.evidence.is_some() || self.clicked.is_some() {
            return None;
        }
        let img = self.latest.as_ref()?;
        if img.at.elapsed() > FRESH {
            return None;
        }
        let mut packet = json!({"cmd":"camera","op":"watch","seq":seq,"stream":stream,
            "target":self.goal,"repeat":true,"width":img.rgb.width(),"height":img.rgb.height()});
        if self.hint {
            packet["hint"] = Value::Bool(true);
            if let Some(role) = self.form {
                packet["target"] = Value::String(role.instruction(&self.goal));
            }
        }
        if let Some(v) = &mut self.voice {
            if !self.hint || self.form.is_some() || self.transfer || self.goal != spoken::GOAL {
                return None;
            }
            packet["spoken"] = v.for_image(img)?;
        }
        if self.compares() && self.review.is_some() {
            packet["choose_row"] = Value::Bool(true);
        }
        let rgb = img.rgb.as_raw();
        let preview = self.hint && !self.transfer && self.review.is_none();
        let mono = preview && self.form == Some(FormRole::Row);
        if let Some(gray) = mono.then(|| gray_rows(&img.rgb)).flatten() {
            packet["gray"] = Value::String(STANDARD.encode(gray));
        } else if let Some(data) = preview.then(|| runs::encode(rgb)).flatten() {
            packet["runs"] = Value::String(STANDARD.encode(data));
        } else {
            packet["rgb"] = Value::String(STANDARD.encode(rgb));
        }
        self.pending = Some(Request {
            image: img.clone(),
            sent: Instant::now(),
            invalidated: false,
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
        let (mut answer, fields) = if self.compares() {
            let (answer, fields) =
                Answer::comparison(v, &self.goal, &request.image, self.review.is_some());
            if let Some(review) = &self.review {
                match (answer.bounds(), fields) {
                    (Some(id), Some([date, amount]))
                        if review.boxes == [id, date, amount]
                            && review.image.unchanged_client(&request.image) =>
                    {
                        (answer, fields)
                    }
                    _ => (Answer::Absent, None),
                }
            } else {
                (answer, fields)
            }
        } else if self.voice.is_some() {
            if v["source"] == "spoken-label" && v["label"] == spoken::GOAL && self.hint {
                (Answer::hint(v, &request.image), None)
            } else {
                (Answer::Absent, None)
            }
        } else if self.hint {
            if v["source"] == "spoken-label" || self.form.is_some_and(|role| {
                v["label"].as_str() != Some(self.goal.as_str())
                    || !v["source"].as_str().is_some_and(|name| role.accepts(name))
            }) {
                (Answer::Absent, None)
            } else {
                (Answer::hint(v, &request.image), None)
            }
        } else {
            (Answer::read(v, &self.goal, &request.image), None)
        };
        if let Answer::Found(hit) = &mut answer {
            hit.transferred = self.transfer;
        }
        if request.invalidated
            || self
                .latest
                .as_ref()
                .is_none_or(|latest| !self.matches(&request.image, latest, answer.bounds()))
        {
            self.stale = self.stale.saturating_add(1);
            return Ok(());
        }
        self.evidence = Some(Evidence {
            image: request.image,
            answer,
            fields,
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
        if self.manual() {
            return None;
        }
        let proof = self.evidence.as_ref()?;
        let Answer::Found(hit) = &proof.answer else {
            return None;
        };
        if hit.compared.is_some() != (self.compares() && self.review.is_some())
            || (hit.compared.is_some()
                && (proof.fields != hit.compared
                    || self
                        .review
                        .as_ref()
                        .is_none_or(|r| r.started.elapsed() > TIMEOUT)
                    || form::comparison(&self.goal) != Some(hit.label.as_str())))
        {
            return None;
        }
        let current = self.latest.as_ref()?;
        if pressed.elapsed() > Duration::from_millis(620)
            || pressed < proof.shown?
            || current.at.elapsed() > FRESH
            || proof.returned.elapsed() > VALID
            || self.clicked.is_some()
            || self.pending.is_some()
            || !self.matches(&proof.image, current, Some(hit.bounds))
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
    auto_say: bool,
    permit: bool,
    query: String,
    by_sample: bool,
    by_voice: bool,
    mic_ready: bool,
    hint: bool,
    form: Option<FormRole>,
    route: Option<route::Route>,
    // F8 only identifies the intended window for this one transfer.
    // Reading the window still requires the explicit start button.
    chosen_for_step: Option<(usize, Target)>,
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
        if !self.open || self.by_sample || self.active() || self.init.tried || self.init.pending {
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
    pub fn selected_after_f8(&mut self, win: &Target) {
        self.chosen_for_step = self.route.as_ref().and_then(|r| {
            (r.source(r.done()).is_some() && !r.needs_review && !self.active() && self.open)
                .then(|| (r.done(), win.clone()))
        });
    }
    fn awaiting_selection(&self, win: &Target) -> bool {
        self.route.as_ref().is_some_and(|r| {
            r.source(r.done()).is_some()
                && self
                    .chosen_for_step
                    .as_ref()
                    .is_none_or(|(step, choice)| *step != r.done() || choice != win)
        })
    }
    fn begin(&mut self, win: Target, ctx: &Context) {
        if !self.open || !self.permit || self.active() {
            return;
        }
        if (self.by_voice && (!self.mic_ready || !self.hint || self.route.is_some()
            || self.form.is_some() || self.by_sample))
            || (self.by_sample && (!self.hint || self.route.is_some() || self.form.is_some()))
            || self.awaiting_selection(&win)
            || (self.form.is_some() && (!self.hint || self.route.is_some()))
        {
            self.permit = false;
            return;
        }
        let goal = match self.route.as_ref() {
            Some(r) if r.needs_review => None,
            Some(r) => r.goal(),
            None if self.by_voice => Some(spoken::GOAL),
            None if self.by_sample => Some(sample::NAME),
            None => Some(self.query.trim()),
        };
        let Some(goal) = goal.filter(|s| frame::valid_query(s)).map(str::to_owned) else {
            self.permit = false;
            return;
        };
        let form = self.form;
        let forbidden = form.map_or_else(
            || frame::forbidden(&goal) && !practice::open(&goal),
            |role| !role.valid(&goal),
        );
        if forbidden || frame::private_context(&win.title) {
            self.finish(None, "Эту цель оставлю тебе. Кадры не запрашивались.");
            return;
        }
        self.chosen_for_step = None;
        self.halt.renew();
        self.stream = self.stream.wrapping_add(1).max(1);
        self.note.clear();
        self.lane.get_or_insert_with(|| {
            let wake = ctx.clone();
            Lane::new(move || wake.request_repaint())
        });
        let mut session = Session::new(win, goal);
        session.hint = self.hint && self.route.is_none();
        session.form = form;
        if self.by_voice {
            session.voice = Some(Default::default());
        }
        if self.by_sample {
            session.sample = Some(Default::default());
        }
        session.transfer = self
            .route
            .as_ref()
            .is_some_and(|r| r.source(r.done()).is_some());
        self.session = Some(session);
    }
    fn finish(&mut self, worker: Option<&Worker>, reason: impl Into<String>) {
        self.permit = false;
        self.auto_say = false;
        self.chosen_for_step = None;
        self.halt.stop();
        if self.session.as_ref().is_some_and(|s| s.guide.showing) {
            crate::ink::hide();
        }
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
        self.by_sample = false;
        self.by_voice = false;
        self.query.clear();
        self.hint = false;
        self.form = None;
        self.route = None;
        self.forget = true;
    }
    // An explicit F8 always revokes access to the old window. Only the
    // user's list and step index or their own comparison query can carry
    // over to a new consent screen.
    pub fn reselect(&mut self, worker: Option<&Worker>) {
        if self.open
            && self.route.is_none()
            && self.hint
            && self.form == Some(FormRole::Compare)
            && FormRole::Compare.valid(self.query.trim())
            && self.session.as_ref().is_none_or(|s| s.clicked.is_none())
        {
            self.finish(
                worker,
                "Окно выбрано заново. Проверь свои три значения и разреши просмотр.",
            );
            self.detached = None;
            return;
        }
        if self.route.is_none() {
            self.close(worker);
            return;
        }
        if self.session.as_ref().is_some_and(|s| s.clicked.is_some()) {
            if let Some(r) = &mut self.route {
                r.receipt(route::Change::Unclear);
            }
        }
        self.finish(
            worker,
            "Окно выбрано заново. Проверь шаг и разреши просмотр.",
        );
        self.detached = None;
    }
    fn reject(&mut self, worker: Option<&Worker>, reason: String) {
        if self.form == Some(FormRole::Compare) {
            // Only explicit F8 may carry this tuple into another window.
            self.close(worker);
            self.detached = Some(reason);
            return;
        }
        if reason == frame::CHANGED || reason == practice::MANUAL_OPEN {
            // This failure is raised before dispatch, including a target
            // moving on hover. Do not offer to mark such a step complete.
            if let Some(s) = self.session.as_mut() {
                s.clicked = None;
            }
        }
        let manual = self.session.as_ref().is_some_and(|s| {
            s.manual()
                && s.evidence
                    .as_ref()
                    .is_some_and(|p| matches!(p.answer, Answer::Found(_)))
        });
        self.reselect(worker);
        if self.open {
            if let Some(r) = self.route.as_mut().filter(|_| manual) {
                // The user may have opened the file. No automatic credit.
                r.receipt(route::Change::Unclear);
            }
            self.note = reason;
            // Clear the target, but do not duplicate the in-panel message.
            self.detached = Some(String::new());
        } else {
            self.detached = Some(reason);
        }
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
        if s.manual() {
            self.note = if s.hint {
                "Подсказка только для просмотра. F10 отключён."
            } else {
                "Открой файл вручную. F10 для этого действия отключён."
            }
            .into();
            return;
        }
        let Some((hit, proof)) = s.confirmation(pressed) else {
            self.note = "Дождись зелёной рамки и нажми F10 ещё раз.".into();
            return;
        };
        let goal = if hit.compared.is_some() {
            let Some(key) = form::comparison(&s.goal) else {
                return;
            };
            key.to_owned()
        } else {
            s.goal.clone()
        };
        let (win, stream) = (s.win.clone(), self.stream);
        let file = s.selected.clone();
        let routed = self.route.is_some();
        self.note.clear();
        s.clicked = Some(pressed);
        s.evidence = None;
        if let Err(reason) = lane.submit(self.halt.clone(), move |stop| {
            let result = match watch_click(&win, &goal, &hit, &proof, file.as_ref(), &stop, pressed)
            {
                Ok(Click::Sent) if routed => Ok(Event::Clicked(Receipt::Step(route::verify(
                    &win, &proof, hit.bounds, &stop,
                )))),
                Ok(Click::Sent) => Ok(Event::Clicked(Receipt::Single)),
                Ok(Click::Selection(ok)) => Ok(Event::Clicked(Receipt::Selection(ok))),
                Ok(Click::PixelsChanged(image)) => Ok(Event::Recheck(Arc::new(image))),
                Err(reason) => Err(reason),
            };
            Reply { stream, result }
        }) {
            self.finish(worker, reason);
        }
    }
    fn after_click(&mut self, worker: Option<&Worker>, receipt: Receipt) {
        if let Receipt::Selection(visible) = receipt {
            if visible
                && self.permit
                && !self.halt.stopped()
                && self
                    .session
                    .as_ref()
                    .is_some_and(|s| s.compares() && s.clicked.is_some() && s.review.is_some())
            {
                self.finish(worker, "Вижу выделенную строку. Номер, дата и сумма остались на месте. Просмотр остановлен.");
            } else {
                // The click may already have taken effect. Revoke the tuple
                // and never offer a retry or transfer to the next window.
                self.close(worker);
                self.detached = Some("Один клик отправлен. Не удалось подтвердить выделение и все три поля. Проверь окно вручную, я остановилась.".into());
            }
            return;
        }
        let Receipt::Step(change) = receipt else {
            self.finish(
                worker,
                "Нажала один раз. Поток остановлен. Проверь результат в окне.",
            );
            return;
        };
        let (Some(r), Some(s)) = (&mut self.route, &mut self.session) else {
            return;
        };
        if self.halt.stopped()
            || !self.permit
            || s.clicked.take().is_none()
            || r.goal() != Some(&s.goal)
        {
            self.close(worker);
            return;
        }
        // Never infer which document opened from a closed dialog or a
        // changed button. Revoke the grant before asking for manual review.
        if s.selected.is_some() {
            r.receipt(route::Change::Unclear);
            self.reject(
                worker,
                "Просмотр остановлен. Проверь имя и содержимое файла в Блокноте.".into(),
            );
            return;
        }
        r.receipt(change);
        match change {
            route::Change::Detached => self.reject(
                worker,
                "После нажатия окно недоступно. Проверь результат и выбери окно по F8.".into(),
            ),
            route::Change::Unclear => self.finish(
                worker,
                "Не вижу устойчивого изменения. Проверь результат вручную.",
            ),
            route::Change::Stable => {
                if r.source(r.done()).is_some() {
                    self.finish(
                        worker,
                        "Подпись сохранена для следующего шага. Выбери окно по F8.",
                    );
                    self.detached = Some(String::new());
                    return;
                }
                if let Some(goal) = r.goal() {
                    // Even consecutive equal captions need a new, visible
                    // proof and a new press. Never transfer OCR or a frame.
                    self.stream = self.stream.wrapping_add(1).max(1);
                    let mut next = Session::new(s.win.clone(), goal.to_owned());
                    if practice::open(goal) && practice::available() && r.done() + 1 == r.len() {
                        // This capability is never reconstructed after F8, a
                        // pause, a failed preflight, or a manual completion.
                        next.selected = practice::Selection::new(&s.win, &s.goal);
                    }
                    *s = next;
                    self.note.clear();
                } else {
                    self.finish(worker, "Просмотр завершён. Проверь итог в приложении.");
                }
            }
        }
    }
    fn pump(&mut self, ctx: &Context, worker: Option<&Worker>) -> Result<Option<Receipt>, String> {
        let (Some(lane), Some(s)) = (&self.lane, &mut self.session) else {
            return Ok(None);
        };
        self.halt.check()?;
        while let Ok(reply) = lane.poll() {
            if reply.stream != self.stream {
                continue;
            }
            match reply.result? {
                Event::Marked(image, observation) => {
                    if !s.guide.showing && s.sample.is_some() {
                        s.next(image);
                        if let Some(obs) = observation {
                            s.apply_sample(obs);
                        }
                    }
                }
                Event::Image(image) => {
                    // A capture from immediately before the guide may still arrive.
                    if !s.guide.showing {
                        s.next(image);
                    }
                }
                #[cfg(windows)]
                Event::Guided(displayed) => {
                    s.capture = None;
                    s.guide.showing = displayed;
                    s.due = Instant::now();
                    if displayed {
                        s.due += Duration::from_millis(guide::DURATION + 60);
                    } else {
                        self.note =
                            "Кадр изменился или окно не на переднем плане. Ищу заново.".into();
                    }
                }
                Event::Recheck(image) => s.after_veto(&mut self.stream, image)?,
                Event::Clicked(receipt) => return Ok(Some(receipt)),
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
            s.guide.showing = false;
            let win = s.win.clone();
            let stream = self.stream;
            let job = s.sample_job();
            lane.submit(self.halt.clone(), move |stop| {
                let result = watch_capture(&win, &stop).map(|img| {
                    if let Some(job) = job {
                        let obs = job.run(&img);
                        Event::Marked(Arc::new(img), obs)
                    } else {
                        Event::Image(Arc::new(img))
                    }
                });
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
            if !worker.is_some_and(|w| w.send(packet)) {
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
            egui::TextEdit::store_state(ctx, egui::Id::new(view::ROUTE), Default::default());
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
        if worker.is_none() && !self.by_sample {
            self.finish(None, DISCONNECTED);
            return;
        }
        match self.pump(ctx, worker) {
            Ok(Some(receipt)) => self.after_click(worker, receipt),
            Err(reason) => self.reject(worker, reason),
            _ => (),
        }
    }
}
impl Drop for Watch {
    fn drop(&mut self) {
        self.halt.stop();
        if self.session.as_ref().is_some_and(|s| s.guide.showing) {
            crate::ink::hide();
        }
    }
}

#[cfg(test)]
#[path = "../tests/watch/client.rs"]
mod tests;

#[cfg(all(test, windows))]
#[path = "../tests/watch/transfer_windows.rs"]
mod transfer_windows;

#[cfg(test)]
#[path = "../tests/watch/form.rs"]
mod form_tests;

#[cfg(all(test, windows))]
#[path = "../tests/watch/spoken_windows.rs"]
mod spoken_windows;
