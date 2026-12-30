//! Capabilities for the one window explicitly attached by the user.
//! The model can select an index. It cannot send native addresses or scripts.
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Target {
    pub handle: usize,
    pub pid: u32,
    pub title: String,
    pub app: String,
    pub class: String,
    pub rect: [i32; 4],
}
#[derive(Clone, Debug, Serialize)]
pub struct Node {
    pub label: String,
    pub role: String,
    #[serde(rename = "box")]
    pub bounds: [f32; 4],
    pub enabled: bool,
    pub sensitive: bool,
    pub source: String,
}
#[derive(Clone, Debug, Serialize)]
pub struct Snapshot {
    // Stays on the native side, including when the user opts into OCR.
    #[serde(skip)]
    pub editor: Option<EditorState>,
    // Only the result of an exact comparison. No value, handle or hash.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub field_checked: bool,
    pub win: Target,
    pub nodes: Vec<Node>,
    pub focus: String,
    pub protected: bool,
    pub via: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pixels: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditorState {
    pub control: usize,
    pub selection: [usize; 2],
    pub digest: [u8; 32],
    pub modified: bool,
    pub verified: Option<&'static str>,
}

#[cfg(any(windows, test))]
pub fn editor_window(before: &Target, after: &Target, saving: bool) -> bool {
    // Only the leading unsaved-change indicator may appear/disappear.
    // No translated app name or fixed language-specific suffix is assumed.
    !before.title.is_empty()
        && before.title.encode_utf16().count() < 319
        && before.handle == after.handle
        && before.pid == after.pid
        && before.app == "notepad.exe"
        && before.app == after.app
        && before.class.eq_ignore_ascii_case("Notepad")
        && before.class == after.class
        && before.rect == after.rect
        && (before.title == after.title
            || if saving {
                before.title.strip_prefix('*') == Some(after.title.as_str())
            } else {
                after.title.strip_prefix('*') == Some(before.title.as_str())
            })
}
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Action {
    pub op: u8,
    #[serde(default)]
    pub arg: String,
    #[serde(default)]
    pub point: Option<[f32; 2]>,
    #[serde(default)]
    pub end: Option<[f32; 2]>,
    #[serde(default)]
    pub source_box: Option<[f32; 4]>,
    #[serde(default)]
    pub target_box: Option<[f32; 4]>,
    #[serde(skip)]
    pub gesture_ms: u64,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub proof: String,
}
pub const DRAG: u8 = 33;
pub const NEEDLE_SCROLL: u8 = 34;
pub const NEEDLE_CLICK: u8 = 35;
pub fn needle_op(op: u8) -> bool {
    matches!(op, NEEDLE_SCROLL | NEEDLE_CLICK)
}
pub fn needle_lab(t: &Target) -> bool {
    t.app.eq_ignore_ascii_case("shironeedle.exe") && t.class == "ShiroNeedleLab"
}
pub fn block_lab(t: &Target) -> bool {
    t.app.eq_ignore_ascii_case("shiroblocks.exe") && t.class == "ShiroBlockLab"
}
pub fn board_path(a: &Action) -> Result<([f32; 2], [f32; 2]), String> {
    fn verified(point: Option<[f32; 2]>, bounds: Option<[f32; 4]>) -> Result<[f32; 2], String> {
        let p = point.ok_or("Нет положения детали.")?;
        let [l, t, r, b] = bounds.ok_or("Нет рамки детали.")?;
        if ![l, t, r, b, p[0], p[1]]
            .iter()
            .all(|v| (0.004..0.996).contains(v))
            || !(0.028..0.27).contains(&(r - l))
            || !(0.028..0.27).contains(&(b - t))
            || (p[0] - (l + r) * 0.5).abs() > 0.003
            || (p[1] - (b + t) * 0.5).abs() > 0.003
        {
            return Err("Проверь границы фрагмента.".into());
        }
        Ok(p)
    }
    if a.op != DRAG || a.proof != "board" || !a.arg.is_empty() {
        return Err("Нет проверки поля.".into());
    }
    let (a, b) = (
        verified(a.point, a.source_box)?,
        verified(a.end, a.target_box)?,
    );
    if a == b {
        return Err("Пустая траектория.".into());
    }
    Ok((a, b))
}
pub fn trajectory(from: [f32; 2], to: [f32; 2], i: u32, n: u32) -> [f32; 2] {
    if i == 0 {
        return from;
    }
    if i >= n {
        return to;
    }
    // Minimum integrated squared jerk, zero velocity and acceleration at both ends.
    let u = i as f32 / n as f32;
    let f = u * u * u * (10. + u * (-15. + 6. * u));
    [
        from[0] + (to[0] - from[0]) * f,
        from[1] + (to[1] - from[1]) * f,
    ]
}
pub const CHANGED: &str = "Кнопка переместилась. Нажатия не было. Проверяю новое положение.";
pub const CLICK: u8 = 2;
pub const DOUBLE: u8 = 3;
pub const TYPE: u8 = 4;
pub const DOWN: u8 = 5;
pub const UP: u8 = 6;
pub const KEY: u8 = 7;
pub const BROWSER: u8 = 8;
pub const MAIL: u8 = 9;
pub const NOTEPAD: u8 = 19;
pub const EXPLORER: u8 = 20;
pub const CALC: u8 = 21;

pub fn launch_op(op: u8) -> bool {
    matches!(op, BROWSER | MAIL | NOTEPAD | EXPLORER | CALC)
}
pub fn valid_text(text: &str) -> bool {
    !text.trim().is_empty()
        && text.chars().count() <= 600
        && !text
            .chars()
            .any(|c| c.is_control() || matches!(c,'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'))
}
pub fn unsafe_app(app: &str, class: &str) -> bool {
    let app = app.to_ascii_lowercase();
    let class = class.to_ascii_lowercase();
    [
        "powershell",
        "pwsh",
        "cmd.",
        "conhost",
        "windowsterminal",
        "openssh",
        "ssh.",
        "wsl.",
        "bash.",
        "mintty",
        "regedit",
        "credential",
        "keepass",
        "bitwarden",
        "1password",
        "password",
        "taskmgr",
        "mmc.",
        "mstsc",
        "teamviewer",
        "anydesk",
        "msra.",
        "rundll",
        "consent.",
        "logonui",
        "processhacker",
        "procexp",
        "putty",
        "wezterm",
        "alacritty",
        "taskschd",
    ]
    .iter()
    .any(|tag| app.contains(tag))
        || [
            "consolewindowclass",
            "cascadia_hosting_window_class",
            "credential",
            "password",
            "terminal",
            "progman",
            "workerw",
            "shell_traywnd",
        ]
        .iter()
        .any(|tag| class.contains(tag))
}
pub fn safe_key(key: &str) -> bool {
    matches!(
        key,
        "ctrl+a"
            | "ctrl+c"
            | "ctrl+f"
            | "ctrl+l"
            | "ctrl+t"
            | "ctrl+shift+t"
            | "ctrl+s"
            | "ctrl+v"
            | "ctrl+z"
            | "ctrl+y"
            | "alt+left"
            | "esc"
            | "enter"
            | "tab"
            | "f5"
            | "up"
            | "down"
            | "left"
            | "right"
            | "space"
            | "home"
            | "end"
            | "pageup"
            | "pagedown"
    )
}
pub fn center(target: &Target, point: [f32; 2]) -> Result<(i32, i32), String> {
    let [x, y] = point;
    let [l, t, r, b] = target.rect;
    if !(0.0..1.0).contains(&x)
        || !(0.0..1.0).contains(&y)
        || l >= r
        || t >= b
        || r.saturating_sub(l) > 16384
        || b.saturating_sub(t) > 16384
    {
        return Err("Цель за границей окна.".into());
    }
    Ok((
        l + ((r - l) as f32 * x).floor() as i32,
        t + ((b - t) as f32 * y).floor() as i32,
    ))
}
#[derive(Clone, Default)]
pub struct Halt(Arc<AtomicU64>, u64);
impl Halt {
    // F9 is sampled on a separate thread. Revoke the current generation
    // even if the UI queue is full or a frame is still being rendered.
    pub fn interrupt(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
    pub fn renew(&mut self) {
        self.stop();
        self.1 = self.0.load(Ordering::Acquire);
    }
    pub fn stop(&self) {
        // A late result from an old generation cannot cancel a newer one.
        let _ = self.0.compare_exchange(
            self.1,
            self.1.wrapping_add(1),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    pub fn stopped(&self) -> bool {
        self.0.load(Ordering::Acquire) != self.1
    }
    pub fn check(&self) -> Result<(), String> {
        if self.stopped() {
            Err("Действие остановлено.".into())
        } else {
            Ok(())
        }
    }
}
// One OS thread owns both reading and acting on the attached window.
// At most one request may wait behind the currently executing operation.
type Work<T> = (Halt, Box<dyn FnOnce(Halt) -> T + Send>);

pub struct Lane<T> {
    requests: Option<std::sync::mpsc::SyncSender<Work<T>>>,
    replies: Option<std::sync::mpsc::Receiver<T>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl<T: Send + 'static> Lane<T> {
    pub fn new(wake: impl Fn() + Send + 'static) -> Self {
        use std::sync::mpsc::sync_channel;
        let (tx, jobs) = sync_channel::<Work<T>>(1);
        let (out, rx) = sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("shiro-desktop".into())
            .spawn(move || {
                #[cfg(windows)]
                let _observer = native::keep_automation();
                for (stop, job) in jobs {
                    if stop.stopped() {
                        continue;
                    }
                    let result = job(stop.clone());
                    if !stop.stopped() && out.send(result).is_err() {
                        break;
                    }
                    wake();
                }
            })
            .ok();
        Self {
            requests: Some(tx),
            replies: Some(rx),
            worker,
        }
    }
    pub fn submit(
        &self,
        stop: Halt,
        work: impl FnOnce(Halt) -> T + Send + 'static,
    ) -> Result<(), String> {
        use std::sync::mpsc::TrySendError;
        stop.check()?;
        self.requests
            .as_ref()
            .unwrap()
            .try_send((stop, Box::new(work)))
            .map_err(|e| match e {
                TrySendError::Full(_) => "Очередь действий занята. Остановила серию.".into(),
                TrySendError::Disconnected(_) => "Поток управления окном недоступен.".into(),
            })
    }
    pub fn poll(&self) -> Result<T, std::sync::mpsc::TryRecvError> {
        self.replies.as_ref().unwrap().try_recv()
    }
}

impl<T> Drop for Lane<T> {
    fn drop(&mut self) {
        // App has revoked its Halt before destroying the lane. Drop both
        // ends first to unblock a receive or a pending result delivery.
        self.requests.take();
        self.replies.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

// One issued ShiroBlocks gesture. Kept only until its matching RGB result.
// The gesture duration is selected locally, never taken from the worker.
#[derive(Debug)]
pub struct BoardStep {
    win: Target,
    observed_id: u64,
    pub action: Action,
    pub kind: String,
    pub total: u64,
    pub left: u64,
    pub retry: bool,
    pub repaired: bool,
    pub distance: f32,
}

#[derive(Debug)]
pub enum BoardReply {
    Next(BoardStep),
    Complete,
    Uncertain,
}

pub fn board_reply(
    id: u64,
    win: &Target,
    shot: &Snapshot,
    reply: &serde_json::Value,
    prior: Option<&BoardStep>,
) -> Result<BoardReply, String> {
    const CHANGED: &str = "Проверка серии не прошла. Запроси новый план.";
    if reply["route"] != "board"
        || reply["source"] != "board"
        || reply["id"].as_u64() != Some(id)
        || !block_lab(win)
        || win.pid == 0
        || win.handle == 0
        || shot.win != *win
        || shot.via != "RGB"
        || shot.protected
        || shot.focus != "none"
        || !shot.nodes.is_empty()
        || shot
            .pixels
            .as_ref()
            .is_none_or(|p| p.is_empty() || p.len() > 10_666_668)
        || prior.is_some_and(|p| p.win != *win || p.observed_id.checked_add(1) != Some(id))
    {
        return Err(CHANGED.into());
    }
    let info = &reply["board"];
    if prior.is_some()
        && matches!(reply["status"].as_str(), Some("ask" | "blocked"))
        && reply["action"].is_null()
        && info.is_null()
    {
        return Ok(BoardReply::Uncertain);
    }
    let kind = info["kind"]
        .as_str()
        .filter(|s| matches!(*s, "puzzle" | "cards" | "jigsaw"))
        .ok_or(CHANGED)?;
    let total = info["total"]
        .as_u64()
        .filter(|n| matches!(n, 4 | 9 | 16))
        .ok_or(CHANGED)?;
    let left = info["left"]
        .as_u64()
        .filter(|n| *n <= total)
        .ok_or(CHANGED)?;
    let retry = info["retry"].as_bool().ok_or(CHANGED)?;
    if info["placed"].as_u64() != Some(total - left) {
        return Err(CHANGED.into());
    }
    if let Some(p) = prior {
        if p.kind != kind
            || p.total != total
            || (retry && p.repaired)
            || left != if retry { p.left } else { p.left - 1 }
        {
            return Err(CHANGED.into());
        }
        if left == 0 && reply["status"] == "done" && reply["action"].is_null() {
            return Ok(BoardReply::Complete);
        }
    } else if retry {
        return Err(CHANGED.into());
    }
    if left == 0
        || reply["status"] != "confirm"
        || reply["silent"].as_bool() != Some(prior.is_some())
    {
        return Err(CHANGED.into());
    }
    let action: Action = serde_json::from_value(reply["action"].clone()).map_err(|_| CHANGED)?;
    let (a, b) = board_path(&action)?;
    if let Some(p) = prior {
        let old = &p.action;
        if (old.point == action.point) != retry
            || (old.source_box == action.source_box) != retry
            || (old.end == action.end) != retry
            || (old.target_box == action.target_box) != retry
        {
            return Err(CHANGED.into());
        }
    }
    let [l, t, r, bottom] = win.rect;
    let w = r.saturating_sub(l);
    let h = bottom.saturating_sub(t);
    if !(1..=1700).contains(&w) || !(1..=1700).contains(&h) {
        return Err(CHANGED.into());
    }
    let distance = ((b[0] - a[0]) * w as f32).hypot((b[1] - a[1]) * h as f32);
    if !(1.0..=2405.).contains(&distance) {
        return Err(CHANGED.into());
    }
    Ok(BoardReply::Next(BoardStep {
        win: win.clone(),
        observed_id: id,
        action,
        kind: kind.into(),
        total,
        left,
        retry,
        repaired: retry || prior.is_some_and(|p| p.repaired),
        distance,
    }))
}

#[cfg(windows)]
#[path = "windows.rs"]
mod native;
#[cfg(windows)]
pub use native::*;
#[cfg(not(windows))]
mod unavailable {
    use super::*;
    pub fn foreground() -> Result<Target, String> {
        Err("Выбор окна доступен только в Windows.".into())
    }
    pub fn inspect(_: Target, _: bool, _: Halt) -> Result<Snapshot, String> {
        Err("Для чтения окна нужна Windows.".into())
    }
    pub fn inspect_exercise(_: Target, _: bool, _: Halt) -> Result<Snapshot, String> {
        Err("Нужна Windows.".into())
    }
    pub fn perform(_: Option<Snapshot>, _: Action, _: Halt) -> Result<Option<Snapshot>, String> {
        Err("Для управления окном нужна Windows.".into())
    }
    pub fn foreground_target(_: &Target, _: &Halt) -> Result<(), String> {
        Err("Подсказки доступны в Windows.".into())
    }
    pub fn down(_: i32) -> bool {
        false
    }
}
#[cfg(not(windows))]
pub use unavailable::*;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_notepad_titles_may_only_change_the_unsaved_marker() {
        for title in [
            "Документ.txt — Блокнот",
            "Item.txt - Notepad",
            "Texte.txt - Bloc-notes",
        ] {
            let a = Target {
                handle: 10,
                pid: 20,
                title: title.into(),
                app: "notepad.exe".into(),
                class: "Notepad".into(),
                rect: [0, 0, 680, 480],
            };
            let dirty = Target {
                title: format!("*{title}"),
                ..a.clone()
            };
            assert!(editor_window(&a, &a, false) && editor_window(&a, &dirty, false));
            assert!(editor_window(&dirty, &a, true) && !editor_window(&a, &dirty, true));
            for other in [
                Target {
                    handle: 11,
                    ..a.clone()
                },
                Target {
                    pid: 21,
                    ..a.clone()
                },
                Target {
                    app: "other.exe".into(),
                    ..a.clone()
                },
                Target {
                    class: "Edit".into(),
                    ..a.clone()
                },
                Target {
                    rect: [1, 0, 681, 480],
                    ..a.clone()
                },
                Target {
                    title: format!("2 - {title}"),
                    ..a.clone()
                },
            ] {
                assert!(!editor_window(&a, &other, true) && !editor_window(&a, &other, false));
            }
            let snap = Snapshot {
                field_checked: false,
                editor: Some(EditorState {
                    control: 101,
                    selection: [2, 7],
                    modified: true,
                    digest: [11; 32],
                    verified: Some("typed"),
                }),
                win: a,
                focus: "edit".into(),
                nodes: vec![],
                pixels: None,
                via: "Win32".into(),
                protected: false,
            };
            let payload = serde_json::to_value(&snap).unwrap();
            assert!(payload.get("editor").is_none() && payload.get("editor_checked").is_none());
        }
    }

    #[test]
    fn interrupt_is_immediate_and_old_receipts_stay_revoked() {
        let mut ui = Halt::default();
        let keyboard = ui.clone();
        let first = ui.clone();
        ui.renew();
        assert!(first.stopped());
        first.stop();
        assert!(!ui.stopped());
        let active = ui.clone();
        keyboard.interrupt();
        assert!(active.check().is_err());
        ui.renew();
        active.stop();
        assert!(active.stopped() && !ui.stopped());
        keyboard.interrupt();
        assert!(ui.stopped());
    }
    #[test]
    fn allowlist() {
        assert!(safe_key("ctrl+f"));
        assert!(!safe_key("alt+f4"));
        assert!(!safe_key("win+r"));
        assert!(!valid_text("hello\n"));
        assert!(valid_text("Это заметка."));
        assert!(!valid_text("\u{202e}abc"));
        assert!(unsafe_app("powershell.exe", ""));
        assert!(unsafe_app("", "ConsoleWindowClass"));
        assert!(!unsafe_app("notepad.exe", "notepad"));
    }
    #[test]
    fn map_window() {
        let target = Target {
            handle: 2,
            pid: 123,
            title: "".into(),
            app: "".into(),
            class: "".into(),
            rect: [-800, 0, -200, 400],
        };
        assert_eq!(center(&target, [0.5, 0.5]).unwrap(), (-500, 200));
        assert!(center(&target, [0.1, f32::NAN]).is_err());
        assert!(center(&target, [1., 0.5]).is_err());
    }
}
