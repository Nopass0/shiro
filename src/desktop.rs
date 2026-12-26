//! Capabilities for the one window explicitly attached by the user.
//! The model can select an index. It cannot send native addresses or scripts.
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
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
    pub win: Target,
    pub nodes: Vec<Node>,
    pub focus: String,
    pub protected: bool,
    pub via: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pixels: Option<String>,
}
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Action {
    pub op: u8,
    #[serde(default)]
    pub arg: String,
    #[serde(default)]
    pub point: Option<[f32; 2]>,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub proof: String,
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
pub struct Halt(Arc<AtomicBool>);
impl Halt {
    pub fn stop(&self) {
        self.0.store(true, Ordering::Release)
    }
    pub fn stopped(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    pub fn check(&self) -> Result<(), String> {
        if self.stopped() {
            Err("Действие остановлено.".into())
        } else {
            Ok(())
        }
    }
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
    pub fn perform(_: Option<Snapshot>, _: Action, _: Halt) -> Result<(), String> {
        Err("Для управления окном нужна Windows.".into())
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
