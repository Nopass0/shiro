//! A private, short-lived guard for one explicitly selected Notepad editor.
//! Never read other processes' text, search inputs, dialogs or hidden tabs.
use super::*;
use sha2::{Digest, Sha256};
use windows::Win32::{
    Foundation::WPARAM,
    UI::Controls::{EM_GETMODIFY, EM_GETSEL},
};

const LIMIT: usize = 16_384;
const CHANGED: &str =
    "Блокнот, документ, курсор или выделение изменились. Проверь окно и нажми F8 заново.";
const UNCERTAIN: &str =
    "Не удалось подтвердить результат в том же документе. Проверь Блокнот. Действие не повторю.";

pub(super) fn supports(win: &Target) -> bool {
    if !editor_window(win, win, false) {
        return false;
    }
    let Ok(path) = image_path(win.pid) else {
        return false;
    };
    let path = path.to_ascii_lowercase();
    [false, true]
        .into_iter()
        .filter_map(|is_root| system_path(is_root).ok())
        .any(|root| {
            root.join("notepad.exe")
                .to_string_lossy()
                .eq_ignore_ascii_case(&path)
        })
        || (path.contains(r"\program files\windowsapps\microsoft.windowsnotepad_")
            && path.ends_with(r"__8wekyb3d8bbwe\notepad\notepad.exe"))
}

unsafe extern "system" fn child_edit(h: HWND, l: LPARAM) -> BOOL {
    if IsWindowVisible(h).as_bool() && IsWindowEnabled(h).as_bool() && edit(h) && !password(h) {
        let controls = &mut *(l.0 as *mut Vec<HWND>);
        controls.push(h);
        return BOOL((controls.len() < 2) as i32);
    }
    BOOL(1)
}

fn single_edit(win: &Target, active: bool) -> Option<HWND> {
    let parent = hwnd(win);
    let mut edits = Vec::<HWND>::new();
    unsafe {
        let popup = GetLastActivePopup(parent);
        if !IsWindowEnabled(parent).as_bool()
            || (popup != parent && IsWindowVisible(popup).as_bool())
        {
            return None;
        }
        let _ = EnumChildWindows(
            Some(parent),
            Some(child_edit),
            LPARAM(&mut edits as *mut _ as isize),
        );
        let [editor] = edits.as_slice() else {
            return None;
        };
        let mut pid = 0;
        GetWindowThreadProcessId(*editor, Some(&mut pid));
        if pid != win.pid
            || GetAncestor(*editor, GA_ROOT) != parent
            || GetWindowLongW(*editor, GWL_STYLE) & (ES_MULTILINE | ES_READONLY) != ES_MULTILINE
        {
            return None;
        }
        let focus = native_focus(win);
        if (active || focus.is_some()) && focus != Some(*editor) {
            return None;
        }
        Some(*editor)
    }
}

fn query(h: HWND, msg: u32, w: usize, l: isize) -> Option<usize> {
    let mut value = 0;
    let ok = unsafe {
        SendMessageTimeoutW(
            h,
            msg,
            WPARAM(w),
            LPARAM(l),
            SMTO_ABORTIFHUNG | SMTO_BLOCK | SMTO_ERRORONEXIT,
            140,
            Some(&mut value),
        )
    };
    (ok.0 != 0).then_some(value)
}

fn digest(data: impl Iterator<Item = u16>) -> [u8; 32] {
    let mut hash = Sha256::new();
    for ch in data {
        hash.update(ch.to_le_bytes());
    }
    hash.finalize().into()
}

// Reacquire the document around confirmation, with checked, bounded WM_GETTEXT.
// Only its fingerprint and cursor state survive the call.
fn read(win: &Target, active: bool, insert: Option<&str>) -> Option<(EditorState, [u8; 32])> {
    let h = single_edit(win, active)?;
    let n = query(h, WM_GETTEXTLENGTH, 0, 0)?;
    let range = query(h, EM_GETSEL, 0, 0)?;
    let selection = [range & 0xffff, range >> 16];
    let [a, b] = selection;
    if n > LIMIT || a > b || b > n {
        return None;
    }
    let mut data = vec![0u16; n + 1];
    let got = query(h, WM_GETTEXT, data.len(), data.as_mut_ptr() as isize)?;
    if got != n || data[n] != 0 || data[..n].contains(&0) || query(h, EM_GETSEL, 0, 0)? != range {
        return None;
    }
    let original = digest(data[..n].iter().copied());
    let expected = if let Some(text) = insert {
        if n - (b - a) + text.encode_utf16().count() > LIMIT {
            return None;
        }
        digest(
            data[..a]
                .iter()
                .copied()
                .chain(text.encode_utf16())
                .chain(data[b..n].iter().copied()),
        )
    } else {
        original
    };
    data.fill(0);
    let modified = query(h, EM_GETMODIFY, 0, 0)? != 0;
    Some((
        EditorState {
            control: h.0 as usize,
            selection,
            digest: original,
            modified,
            verified: None,
        },
        expected,
    ))
}

pub(super) fn guard(shot: &mut Snapshot) {
    // Even with an apparently unique child edit, multiple UIA tabs would
    // make the apparent title and selection ambiguous.
    let tabs = shot.nodes.iter().filter(|n| n.role == "tab").count();
    if tabs > 1 {
        return;
    }
    if let Some((state, _)) = read(&shot.win, false, None) {
        // The packaged Windows 11 editor can switch documents inside a
        // single HWND. In that case require an unambiguous UIA tab too.
        if class(HWND(state.control as *mut _))
            .to_ascii_lowercase()
            .starts_with("richedit")
            && (shot.via != "UI Automation" || tabs != 1)
        {
            return;
        }
        shot.editor = Some(state);
        if shot.focus == "none" {
            shot.focus = "edit".into();
        }
    }
}

pub(super) fn perform(screen: &Snapshot, a: &Action, halt: &Halt) -> Result<Snapshot, String> {
    let win = &screen.win;
    if !supports(win) || screen.focus != "edit" {
        return Err(CHANGED.into());
    }
    let prior = screen.editor.as_ref().ok_or(
        "Открой один документ Блокнота до 16 тысяч знаков, закрой поиск и выбери окно клавишей F8.",
    )?;
    let saving = a.op == KEY && a.arg == "ctrl+s";
    if !saving && (a.op != TYPE || !valid_text(&a.arg)) {
        return Err(CHANGED.into());
    }
    // Windows can report the newly active top-level HWND before the child
    // receives focus. Never redirect focus from an already focused control.
    let focused = Some(HWND(prior.control as *mut _));
    for _ in 0..24 {
        live(win, halt)?;
        match native_focus(win) {
            Some(h) if Some(h) == focused => break,
            Some(_) => return Err(CHANGED.into()),
            None => std::thread::sleep(std::time::Duration::from_millis(8)),
        }
    }
    live_edit(win, focused, halt)?;
    focus_safe(win, true)?;
    live(win, halt)?;
    if class(HWND(prior.control as *mut _))
        .to_ascii_lowercase()
        .starts_with("richedit")
    {
        let mut prior = prior.clone();
        prior.verified = None;
        if inspect(win.clone(), false, halt.clone())?.editor != Some(prior) {
            return Err(CHANGED.into());
        }
    }
    let (current, expected) =
        read(win, true, (!saving).then_some(a.arg.as_str())).ok_or(CHANGED)?;
    if current.control != prior.control
        || current.digest != prior.digest
        || current.selection != prior.selection
        || current.modified != prior.modified
    {
        return Err(CHANGED.into());
    }
    live(win, halt)?;
    live_edit(win, focused, halt)?;
    if saving {
        send_key(win, "ctrl+s")?;
    } else {
        write_text(win, &a.arg, halt)?;
    }
    // Dispatch exactly once. EM_GETSEL, length and WM_GETTEXT are separate
    // queued requests. A sample can straddle two characters being typed.
    // Retry only the observation while the exact editor remains focused.
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1250);
    let end = prior.selection[0] + a.arg.encode_utf16().count();
    while std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(32));
        halt.check()?;
        live_edit(win, focused, halt)?;
        let after = foreground().map_err(|_| UNCERTAIN)?;
        if !editor_window(win, &after, saving) {
            return Err(UNCERTAIN.into());
        }
        let Some((measured, _)) = read(&after, true, None) else {
            if single_edit(&after, true) != focused {
                return Err(UNCERTAIN.into());
            }
            continue;
        };
        if measured.control != prior.control {
            return Err(UNCERTAIN.into());
        }
        if measured.digest != expected
            || saving && (measured.modified || measured.selection != prior.selection)
            || !saving && measured.selection != [end, end]
        {
            continue;
        }
        let mut snapshot = inspect(after, screen.pixels.is_some(), halt.clone())?;
        let state = snapshot.editor.as_mut().ok_or(UNCERTAIN)?;
        if *state != measured {
            return Err(UNCERTAIN.into());
        }
        live_edit(&snapshot.win, focused, halt)?;
        // A clean-to-clean Ctrl+S does not certify a write.
        state.verified = Some(if !saving {
            "typed"
        } else if prior.modified {
            "saved"
        } else {
            "unchanged"
        });
        return Ok(snapshot);
    }
    Err(UNCERTAIN.into())
}
