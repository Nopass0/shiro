//! Local practice sessions. The UI never derives operations from displayed
//! text. Every step cites one candidate from the current revision and waits
//! for the worker's receipt before considering another.
mod edge;
mod local;
mod plan;
mod sheet;
mod view;

use crate::bridge::Worker;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{HashSet, VecDeque},
    path::{Path, PathBuf},
    thread::JoinHandle,
    time::{Duration, Instant},
};

const MAX_STEPS: u8 = 64;
const DELAYS: [u64; 3] = [500, 1000, 2000];
const MIN_SCORE: f64 = 0.65;
const BAD: &str = "Не удалось сверить состояние задания. Обнови сеанс.";
const OFFLINE: &str = "Модуль заданий недоступен. Проверь локальный движок.";

#[derive(Deserialize)]
struct Scenario {
    id: String,
    title: String,
    description: String,
    domain: String,
}
#[derive(Deserialize)]
struct Candidate {
    id: String,
    app: String,
    kind: String,
    title: String,
    description: String,
}
#[derive(Deserialize)]
struct FileItem {
    path: String,
    name: String,
    kind: String,
    role: String,
    size: u64,
    available: Option<bool>,
}
#[derive(Deserialize)]
struct Suggestion {
    candidate: String,
    confidence: f64,
    reason: String,
}
#[derive(Deserialize)]
struct Session {
    ok: bool,
    scenario: String,
    title: String,
    task: String,
    status: String,
    revision: u64,
    steps: u64,
    app: String,
    progress: f32,
    message: String,
    files: Vec<FileItem>,
    candidates: Vec<Candidate>,
    path: PathBuf,
    #[serde(default)]
    facts: Value,
    suggest: Option<Suggestion>,
}
#[derive(Deserialize)]
struct Link {
    title: String,
    path: String,
}
#[derive(Deserialize)]
struct Preview {
    ok: bool,
    title: String,
    text: String,
    rows: Vec<Vec<String>>,
    links: Vec<Link>,
    open_path: Option<PathBuf>,
    sha256: Option<String>,
    #[serde(skip)]
    relative: String,
}
#[derive(Deserialize)]
struct Check {
    ok: bool,
    score: f32,
    checks: Vec<CheckItem>,
}
#[derive(Deserialize)]
struct CheckItem {
    title: String,
    ok: bool,
    detail: String,
}

impl Session {
    fn valid(&self) -> bool {
        let mut ids = HashSet::new();
        let mut paths = HashSet::new();
        !self.scenario.is_empty()
            && !self.title.trim().is_empty()
            && matches!(self.status.as_str(), "active" | "paused" | "done")
            && (0.0..=1.).contains(&self.progress)
            && self.candidates.len() <= 100
            && self.files.len() <= 300
            && (self.status == "active" || self.candidates.is_empty())
            && self.candidates.iter().all(|c| {
                !c.id.is_empty()
                    && c.id.len() <= 200
                    && !c.title.trim().is_empty()
                    && matches!(
                        c.app.as_str(),
                        "files" | "document" | "sheet" | "mail" | "browser" | "review"
                    )
                    && matches!(
                        c.kind.as_str(),
                        "read" | "select" | "compute" | "write" | "review"
                    )
                    && ids.insert(&c.id)
            })
            && self
                .files
                .iter()
                .all(|f| local::relative(&f.path) && paths.insert(&f.path))
    }
    fn active(&self) -> bool {
        self.ok && self.status == "active"
    }
    fn suggestion(&self) -> Option<&Suggestion> {
        let pick = self.suggest.as_ref()?;
        ((0.0..=1.).contains(&pick.confidence)
            && self.candidates.iter().any(|c| c.id == pick.candidate))
        .then_some(pick)
    }
    fn sure(&self) -> Option<&str> {
        self.suggestion()
            .filter(|p| p.confidence >= MIN_SCORE)
            .map(|p| p.candidate.as_str())
    }
    fn file(&self, path: &str) -> bool {
        self.files
            .iter()
            .any(|f| f.path == path && f.available != Some(false))
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Tab {
    #[default]
    Steps,
    Files,
    History,
    Check,
}
enum Scope {
    Parent(PathBuf),
    Exact(PathBuf),
}
impl Scope {
    fn accepts(&self, p: &Path) -> bool {
        let expected = match self {
            Self::Parent(root) => p.parent() == Some(root.as_path()),
            Self::Exact(root) => p == root,
        };
        expected && local::directory(p)
    }
}

struct Pending {
    op: &'static str,
    at: Instant,
    revision: Option<u64>,
    detail: String,
}
struct Series {
    done: u8,
    after: Instant,
}
type Picker = JoinHandle<Result<Option<PathBuf>, String>>;

pub struct Deskwork {
    edge: edge::Practice,
    outline: plan::Outline,
    sheet: sheet::Sheet,
    // Текст зарезервированной для каталога реплики не попадает в чат,
    // даже если окно закрыли до прихода последнего ответа распознавания.
    folder_turn: Option<(u64, u64)>,
    rehearsal: Option<sheet::autoplay::Preview>,
    scenarios: Vec<Scenario>,
    loaded: bool,
    scenario: usize,
    rows: u32,
    seed: u32,
    chosen: Option<PathBuf>,
    picker: Option<Picker>,
    picker_live: bool,
    scope: Option<Scope>,
    session: Option<Session>,
    tab: Tab,
    preview: Option<Preview>,
    check: Option<Check>,
    check_due: bool,
    history: VecDeque<String>,
    selected: String,
    delay: usize,
    series: Option<Series>,
    confirm: bool,
    fresh: bool,
    seq: u64,
    pending: Option<Pending>,
    notice: String,
}
impl Default for Deskwork {
    fn default() -> Self {
        Self {
            edge: Default::default(),
            outline: Default::default(),
            sheet: Default::default(),
            folder_turn: None,
            rehearsal: None,
            scenarios: vec![],
            loaded: false,
            scenario: 0,
            rows: 240,
            seed: 1,
            chosen: None,
            picker: None,
            picker_live: false,
            scope: None,
            session: None,
            tab: Tab::Steps,
            preview: None,
            check: None,
            check_due: false,
            history: VecDeque::new(),
            selected: String::new(),
            delay: 1,
            series: None,
            confirm: false,
            fresh: false,
            seq: 0,
            pending: None,
            notice: String::new(),
        }
    }
}

impl Deskwork {
    pub fn update_practice(
        &mut self,
        root: &Path,
        halt: &crate::desktop::Halt,
        ctx: &egui::Context,
    ) {
        self.guard_rehearsal(ctx);
        self.edge.attach(root, halt);
        self.edge.poll(ctx);
        self.sheet.update(root, halt, ctx);
    }
    fn begin(&mut self, op: &'static str, mut body: Value, detail: String) -> Option<Value> {
        if self.pending.is_some() && op != "cancel" {
            return None;
        }
        self.seq = self.seq.checked_add(1)?;
        self.notice.clear();
        self.confirm = false;
        self.pending = Some(Pending {
            op,
            at: Instant::now(),
            revision: self.session.as_ref().map(|s| s.revision),
            detail,
        });
        body["cmd"] = json!("deskwork");
        body["seq"] = json!(self.seq);
        body["op"] = json!(op);
        Some(body)
    }

    fn simple(&mut self, op: &'static str) -> Option<Value> {
        self.begin(op, json!({}), String::new())
    }

    fn create(&mut self, new: bool) -> Option<Value> {
        let folder = self.chosen.as_ref()?;
        if self.pending.is_some() || self.session.is_some() || !local::directory(folder) {
            self.notice = "Папка недоступна. Выбери её заново.".into();
            return None;
        }
        if new {
            let s = self.scenarios.get(self.scenario)?;
            self.scope = Some(Scope::Parent(folder.clone()));
            let body = json!({"root":folder,"scenario":s.id,"rows":self.rows,"seed":self.seed});
            self.begin("create", body, String::new())
        } else {
            self.scope = Some(Scope::Exact(folder.clone()));
            self.begin("open", json!({"path":folder}), String::new())
        }
    }

    fn can_series(&self) -> bool {
        self.fresh
            && self.pending.is_none()
            && self
                .session
                .as_ref()
                .is_some_and(|s| s.active() && s.sure().is_some())
    }

    fn step(&mut self) -> Option<Value> {
        let s = self.session.as_ref()?;
        if !s.active() || !self.fresh || self.pending.is_some() {
            return None;
        }
        let id = if self.series.is_some() {
            s.sure()?
        } else {
            &self.selected
        };
        let c = s.candidates.iter().find(|c| c.id == id)?;
        let body = json!({"candidate":c.id,"revision":s.revision});
        let title = c.title.chars().take(150).collect();
        self.begin("step", body, title)
    }

    fn start_series(&mut self) -> Option<Value> {
        if self.tab != Tab::Steps || !self.confirm || !self.can_series() {
            return None;
        }
        self.tab = Tab::Steps;
        self.series = Some(Series {
            done: 0,
            after: Instant::now(),
        });
        self.step()
    }

    fn read(&mut self, path: String) -> Option<Value> {
        if !self.fresh || self.series.is_some() || !self.session.as_ref()?.file(&path) {
            return None;
        }
        self.begin("preview", json!({"path":path}), path)
    }

    pub fn in_progress(&self) -> bool {
        self.edge.active()
            || self.sheet.active()
            || self.sheet.awaiting_title()
            || self.rehearsal.as_ref().is_some_and(|p| p.active())
            || self.series.is_some()
            || self.pending.is_some()
    }
    fn guard_rehearsal(&mut self, ctx: &egui::Context) {
        if let Some(panel) = self.rehearsal.as_mut() {
            if ctx.input(|i| {
                i.viewport().minimized == Some(true)
                    || i.key_pressed(egui::Key::Escape)
                    || !i.raw.dropped_files.is_empty()
                    || i.modifiers.command && i.key_pressed(egui::Key::O)
            }) {
                panel.cancel();
            }
        }
    }
    pub fn stop(&mut self) -> Option<Value> {
        self.outline = Default::default();
        self.edge.stop();
        self.rehearsal = None;
        self.sheet.stop();
        self.picker_live = false;
        self.series = None;
        self.confirm = false;
        self.check_due = false;
        self.preview = None;
        if self.pending.as_ref().is_some_and(|p| p.op == "cancel") {
            return None;
        }
        if self.session.as_ref().is_some_and(|s| s.status == "active")
            || self
                .pending
                .as_ref()
                .is_some_and(|p| matches!(p.op, "create" | "open" | "step" | "pause" | "resume"))
        {
            self.fresh = false;
            return self.simple("cancel");
        }
        self.pending = None;
        None
    }

    fn reset_session(&mut self) {
        self.session = None;
        self.scope = None;
        self.preview = None;
        self.history.clear();
        self.check = None;
        self.check_due = false;
        self.tab = Tab::Steps;
        self.selected.clear();
        self.confirm = false;
        self.series = None;
        self.fresh = false;
    }

    pub fn failed(&mut self, reason: &str) {
        if !self
            .pending
            .as_ref()
            .is_some_and(|p| matches!(p.op, "preview" | "check" | "scenarios"))
        {
            self.fresh = false;
        }
        self.pending = None;
        self.series = None;
        self.check_due = false;
        self.confirm = false;
        self.notice = reason.chars().take(240).collect();
    }

    fn remember(&mut self, s: &Session, last: &Pending) {
        if self.history.len() >= 80 {
            self.history.pop_front();
        }
        if last.op == "step" && s.ok {
            let note: String = s.message.chars().take(320).collect();
            self.history
                .push_back(format!("{}   ·   {}\n{note}", s.steps, last.detail));
        } else if !s.message.is_empty() {
            self.history
                .push_back(s.message.chars().take(320).collect());
        }
    }

    fn update(&mut self, s: Session, last: Pending) -> Result<(), &'static str> {
        if !s.valid()
            || !self
                .scope
                .as_ref()
                .is_some_and(|scope| scope.accepts(&s.path))
        {
            return Err(BAD);
        }
        if self
            .session
            .as_ref()
            .is_some_and(|prior| prior.scenario != s.scenario)
            || last.revision.is_some_and(|r| s.revision < r)
        {
            return Err(BAD);
        }
        if last.op == "step" && last.revision.is_none_or(|r| s.revision <= r) {
            return Err("Шаг не изменил состояние. Серия остановлена. Обнови сеанс.");
        }
        if matches!(last.op, "cancel" | "pause") && s.status == "active" {
            return Err("Пауза не подтверждена. Обнови состояние задания.");
        }
        self.fresh = s.ok;
        self.scope = Some(Scope::Exact(s.path.clone()));
        self.selected = s.sure().unwrap_or_default().into();
        self.check = None;
        self.preview = None;
        self.remember(&s, &last);
        if !s.ok {
            self.series = None;
            self.notice = if s.message.is_empty() {
                BAD.into()
            } else {
                s.message.chars().take(220).collect()
            };
        } else if s.status == "done" {
            self.series = None;
            self.tab = Tab::Check;
            self.check_due = true;
        } else if s.status == "paused" {
            self.series = None;
            self.tab = Tab::Steps;
        } else if let Some(series) = &mut self.series {
            series.done += 1;
            if series.done >= MAX_STEPS {
                self.series = None;
                self.notice = "Выполнено 64 шага. Для новой серии нужно подтверждение.".into();
            } else if s.sure().is_none() {
                self.series = None;
                self.notice = "Нет уверенного следующего шага. Выбери действие вручную.".into();
            } else {
                series.after = Instant::now() + Duration::from_millis(DELAYS[self.delay]);
            }
        }
        self.session = Some(s);
        Ok(())
    }

    fn parse(&mut self, v: &Value, last: Pending) -> Result<(), &'static str> {
        match last.op {
            "office_plan" => self.accept_outline(v)?,
            "scenarios" => {
                self.loaded = true;
                let list: Vec<Scenario> =
                    serde_json::from_value(v["scenarios"].clone()).map_err(|_| BAD)?;
                if list.is_empty()
                    || list.len() > 128
                    || list.iter().any(|s| s.id.is_empty() || s.title.is_empty())
                {
                    return Err(BAD);
                }
                self.scenarios = list;
                self.scenario = 0;
            }
            "close" => self.reset_session(),
            "check" => {
                let check: Check = serde_json::from_value(v["check"].clone()).map_err(|_| BAD)?;
                if !(0.0..=1.).contains(&check.score) || check.checks.len() > 128 {
                    return Err(BAD);
                }
                self.check = Some(check);
                self.tab = Tab::Check;
            }
            "preview" => {
                let mut preview: Preview =
                    serde_json::from_value(v["preview"].clone()).map_err(|_| BAD)?;
                if !preview.ok
                    || preview.text.chars().count() > 6000
                    || preview.rows.len() > 40
                    || preview.rows.iter().any(|r| r.len() > 100)
                    || preview.links.len() > 100
                {
                    return Err("Просмотр этого файла недоступен.");
                }
                preview.relative = last.detail;
                self.preview = Some(preview);
                self.tab = Tab::Files;
            }
            "cancel" if v["session"].is_null() && self.session.is_none() => self.reset_session(),
            _ => {
                let s: Session = serde_json::from_value(v["session"].clone()).map_err(|_| BAD)?;
                self.update(s, last)?;
            }
        }
        Ok(())
    }

    pub fn receive(&mut self, v: &Value) {
        if v["event"] != "deskwork" || v.get("id").is_some() || v["seq"].as_u64() != Some(self.seq)
        {
            return;
        }
        let Some(last) = self.pending.take() else {
            return;
        };
        if let Some(error) = v["error"].as_str().filter(|e| !e.is_empty()) {
            self.pending = Some(last);
            self.failed(error);
        } else if let Err(reason) = self.parse(v, last) {
            self.failed(reason);
        }
    }

    fn choose(&mut self, ctx: &egui::Context) {
        if self.picker.is_some() {
            return;
        }
        self.picker_live = true;
        let repaint = ctx.clone();
        self.picker = std::thread::Builder::new()
            .name("shiro-folder".into())
            .spawn(move || {
                let pick = local::choose();
                repaint.request_repaint();
                pick
            })
            .ok();
        if self.picker.is_none() {
            self.notice = "Не удалось открыть выбор папки.".into()
        }
    }

    pub fn tick(&mut self, ready: bool) -> Option<Value> {
        if self.edge.active() {
            return None;
        }
        if self.picker.as_ref().is_some_and(|p| p.is_finished()) {
            let result = self.picker.take()?.join();
            if self.picker_live {
                match result {
                    Ok(Ok(Some(root))) => {
                        self.chosen = Some(root);
                        self.notice.clear();
                    }
                    Ok(Ok(None)) => (),
                    Ok(Err(error)) => self.notice = error,
                    Err(_) => self.notice = "Диалог папки закрыт.".into(),
                }
            }
            self.picker_live = false;
        }
        if let Some(p) = &self.pending {
            if p.at.elapsed() > Duration::from_secs(60) {
                let cancel = matches!(p.op, "create" | "open" | "step" | "resume");
                if cancel {
                    return self.stop();
                }
                self.failed("Сеанс не ответил вовремя. Проверь состояние.");
            }
            return None;
        }
        if !ready {
            return None;
        }
        if self.outline.open {
            return self.submit_outline();
        }
        if !self.loaded {
            self.loaded = true;
            return self.simple("scenarios");
        }
        if self.check_due && self.fresh {
            self.check_due = false;
            return self.simple("check");
        }
        if self
            .series
            .as_ref()
            .is_some_and(|series| series.after <= Instant::now())
        {
            if self.can_series() {
                return self.step();
            }
            self.series = None;
        }
        None
    }

    pub fn issue(&mut self, worker: Option<&Worker>, packet: Option<Value>) {
        if let Some(msg) = packet {
            if !worker.is_some_and(|w| w.send(msg)) {
                self.failed(OFFLINE)
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/deskwork/client.rs"]
mod tests;
