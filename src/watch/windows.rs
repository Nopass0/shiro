//! Win32 guardrails for the pixel stream. Native window metadata is used
//! only to reject an unsafe capture or click, never to locate a label.
use super::*;
use crate::watch::frame::{private_context, Click, Frame, Hit, CHANGED};
use crate::watch::practice::{self, MANUAL_OPEN};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::WPARAM;

const PRIVATE: &str = "Обнаружено защищённое поле. Продолжи вручную.";
const FOCUS: &str = "Сменилось активное окно. Поток остановлен.";
const CONCEALED: &str = "Подпись перекрыта или недоступна. Открой выбранное окно.";

unsafe extern "system" fn protected(h: HWND, data: LPARAM) -> BOOL {
    let n = &mut *(data.0 as *mut u32);
    *n = n.saturating_add(1);
    if *n > 1200 || (IsWindowVisible(h).as_bool() && password(h)) {
        *n = u32::MAX;
        return BOOL(0);
    }
    BOOL(1)
}

fn guard(t: &Target, stop: &Halt) -> Result<[i32; 4], String> {
    stop.check()?;
    if down(120) {
        stop.stop();
        return Err("Действие остановлено.".into());
    }
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        unchanged(t)?;
        let h = hwnd(t);
        let active = GetForegroundWindow();
        let mut owner = 0;
        GetWindowThreadProcessId(active, Some(&mut owner));
        if active != h && owner != std::process::id() {
            return Err(FOCUS.into());
        }
        if !IsWindowEnabled(h).as_bool()
            || IsHungAppWindow(h).as_bool()
            || t.title.encode_utf16().count() >= 319
            || SendMessageTimeoutW(
                h,
                WM_NULL,
                WPARAM::default(),
                LPARAM::default(),
                SMTO_ABORTIFHUNG | SMTO_BLOCK,
                120,
                None,
            )
            .0 == 0
        {
            return Err("Окно недоступно или не отвечает.".into());
        }
        let mut count = 0_u32;
        let _ = EnumChildWindows(
            Some(h),
            Some(protected),
            LPARAM((&mut count as *mut u32) as isize),
        );
        if count == u32::MAX
            || password(h)
            || native_focus(t).is_some_and(password)
            || private_context(&t.title)
        {
            return Err(PRIVATE.into());
        }
        let mut client = RECT::default();
        GetClientRect(h, &mut client).map_err(|_| CONCEALED)?;
        let mut origin = POINT::default();
        if !ClientToScreen(h, &mut origin).as_bool() {
            return Err(CONCEALED.into());
        }
        stop.check()?;
        let x = origin.x.saturating_sub(t.rect[0]);
        let y = origin.y.saturating_sub(t.rect[1]);
        Ok([
            x,
            y,
            x.saturating_add(client.right),
            y.saturating_add(client.bottom),
        ])
    }
}

struct Lists {
    pid: u32,
    seen: u32,
    areas: Vec<[i32; 4]>,
}
unsafe extern "system" fn list_area(child: HWND, data: LPARAM) -> BOOL {
    let context = &mut *(data.0 as *mut Lists);
    context.seen += 1;
    if context.seen > 1200 || context.areas.len() >= 8 {
        return BOOL(0);
    }
    if !IsWindowVisible(child).as_bool() || !class(child).eq_ignore_ascii_case("SysListView32") {
        return BOOL(1);
    }
    let mut pid = 0;
    GetWindowThreadProcessId(child, Some(&mut pid));
    if pid != context.pid {
        return BOOL(1);
    }
    let mut area = RECT::default();
    let mut pt = POINT::default();
    if GetClientRect(child, &mut area).is_ok()
        && area.right >= 100
        && area.bottom >= 60
        && ClientToScreen(child, &mut pt).as_bool()
    {
        let bottom = pt.y.saturating_add(area.bottom);
        let mut top = pt.y;
        // A report view can paint its column names before any data rows.
        // Exclude the visible header as a whole, without reading its text.
        if let Ok(header) = FindWindowExW(Some(child), None, w!("SysHeader32"), PCWSTR::null()) {
            let mut owner = 0;
            GetWindowThreadProcessId(header, Some(&mut owner));
            let mut rect = RECT::default();
            if owner == context.pid
                && IsWindowVisible(header).as_bool()
                && GetWindowRect(header, &mut rect).is_ok()
                && rect.top <= pt.y.saturating_add(4)
                && rect.bottom > pt.y
                && rect.bottom < bottom
            {
                top = rect.bottom;
            }
        }
        context
            .areas
            .push([pt.x, top, pt.x.saturating_add(area.right), bottom]);
    }
    BOOL(1)
}

/// Even a fully populated shell list can produce a blank PrintWindow view
/// while the shell builds its UI. Inspect the list client only as a whole.
/// No list item names, accessible nodes or target rectangles are requested.
fn waiting_for_list(t: &Target, rgb: &image::RgbImage) -> bool {
    if t.class != "#32770" {
        return false;
    }
    let mut context = Lists {
        pid: t.pid,
        seen: 0,
        areas: Vec::new(),
    };
    unsafe {
        let _ = EnumChildWindows(
            Some(hwnd(t)),
            Some(list_area),
            LPARAM((&mut context as *mut Lists) as isize),
        );
    }
    context.areas.into_iter().any(|area| {
        let Some([l, y, r, b]) = normalized(t, area) else {
            return false;
        };
        let (w, h) = (rgb.width() as f32, rgb.height() as f32);
        let coords = [
            (l * w).ceil() as u32,
            (y * h).ceil() as u32,
            (r * w).floor() as u32,
            (b * h).floor() as u32,
        ];
        !crate::watch::frame::list_ink(rgb, coords)
    })
}

/// A one-shot request has no subsequent frames. Poll on the worker thread
/// only while the list still looks empty. Existing capture and action paths
/// keep their separate security checks and retain their original pixel sizes.
pub(super) fn inspect_pixels(
    t: &Target,
    stop: &Halt,
    mut rgb: image::RgbImage,
) -> Result<image::RgbImage, String> {
    let started = Instant::now();
    while waiting_for_list(t, &rgb) {
        stop.check()?;
        if started.elapsed() >= crate::watch::frame::PAINT_BUDGET {
            return Err("Список пуст или ещё не виден. Повтори снимок позже.".into());
        }
        // Short chunks let F9 interrupt the wait before requesting more pixels.
        for _ in 0..5 {
            std::thread::sleep(Duration::from_millis(9));
            stop.check()?;
        }
        let rect = guard(t, stop)?;
        rgb = capture(t)?;
        if guard(t, stop)? != rect {
            return Err(CHANGED.into());
        }
    }
    stop.check()?;
    Ok(rgb)
}

pub(crate) fn watch_capture(t: &Target, stop: &Halt) -> Result<Frame, String> {
    let at = Instant::now();
    let rect = guard(t, stop)?;
    let rgb = crate::ink::with_hidden(|| {
        stop.check()?;
        capture_unmarked(t, true)
    })?;
    if guard(t, stop)? != rect || at.elapsed() > Duration::from_secs(2) {
        return Err(CHANGED.into());
    }
    let (w, h) = rgb.dimensions();
    let x = w as f64 / f64::from(t.rect[2] - t.rect[0]);
    let y = h as f64 / f64::from(t.rect[3] - t.rect[1]);
    let client = [
        (rect[0] as f64 * x).ceil() as u32,
        (rect[1] as f64 * y).ceil() as u32,
        ((rect[2] as f64 * x).floor() as u32).min(w),
        ((rect[3] as f64 * y).floor() as u32).min(h),
    ];
    let mut frame = Frame::new(rgb, client, at)?;
    frame.paint_pending = waiting_for_list(t, &frame.rgb);
    Ok(frame)
}
// Veto only. Never choose a row from accessibility names or the list's index.
// The optional three-field confirmation can select a standard list item,
// but not an edit, hyperlink, checkbox, owner-drawn row, or arbitrary button.
fn ordinary_list(t: &Target, h: HWND) -> bool {
    use windows::Win32::UI::Controls::{
        LVM_GETEXTENDEDLISTVIEWSTYLE, LVS_EDITLABELS, LVS_EX_CHECKBOXES, LVS_EX_FULLROWSELECT,
        LVS_EX_ONECLICKACTIVATE, LVS_EX_TRACKSELECT, LVS_NOCOLUMNHEADER, LVS_OWNERDRAWFIXED,
        LVS_REPORT, LVS_TYPEMASK,
    };
    unsafe {
        let style = GetWindowLongW(h, GWL_STYLE) as u32;
        if !class(h).eq_ignore_ascii_case("SysListView32")
            || !IsChild(hwnd(t), h).as_bool()
            || !IsWindowVisible(h).as_bool()
            || style & LVS_TYPEMASK != LVS_REPORT
            || style & (LVS_EDITLABELS | LVS_OWNERDRAWFIXED | LVS_NOCOLUMNHEADER) != 0
        {
            return false;
        }
        let mut extra = 0;
        if SendMessageTimeoutW(
            h,
            LVM_GETEXTENDEDLISTVIEWSTYLE,
            WPARAM(0),
            LPARAM(0),
            SMTO_ABORTIFHUNG | SMTO_BLOCK | SMTO_ERRORONEXIT,
            60,
            Some(&mut extra),
        )
        .0 == 0
        {
            return false;
        }
        let extension = extra as u32;
        extension & LVS_EX_FULLROWSELECT != 0
            && extension & (LVS_EX_CHECKBOXES | LVS_EX_ONECLICKACTIVATE | LVS_EX_TRACKSELECT) == 0
    }
}
fn exposed(t: &Target, hit: &Hit) -> Result<POINT, String> {
    let corners = |[l, y, r, b]: [f32; 4]| {
        let dx = (r - l) * 0.12;
        let dy = (b - y) * 0.18;
        [
            [l + dx, y + dy],
            [r - dx, b - dy],
            [l + dx, b - dy],
            [r - dx, y + dy],
        ]
    };
    let p = point_for(t, hit.center())?;
    unsafe {
        let h = WindowFromPoint(p);
        if password(h) || !IsWindowEnabled(h).as_bool() {
            return Err(PRIVATE.into());
        }
        let mut pid = 0;
        GetWindowThreadProcessId(h, Some(&mut pid));
        if pid != t.pid {
            return Err(CONCEALED.into());
        }
        if let Some(fields) = hit.compared {
            if !ordinary_list(t, h) {
                return Err("Это не обычный список Windows. Выдели строку вручную.".into());
            }
            for bounds @ [l, y, r, b] in [hit.bounds, fields[0], fields[1]] {
                let center = [(l + r) * 0.5, (y + b) * 0.5];
                for q in corners(bounds).into_iter().chain([center]) {
                    if WindowFromPoint(point_for(t, q)?) != h {
                        return Err(CONCEALED.into());
                    }
                }
            }
        } else {
            for q in corners(hit.bounds) {
                point_for(t, q)?;
            }
        }
    }
    Ok(p)
}

// This check can only veto an exact, independently located RGB hit. Never
// return a control's position or text to the model, UI, log, or the route.
fn validate_open(
    t: &Target,
    goal: &str,
    file: Option<&practice::Selection>,
    point: POINT,
) -> Result<(), String> {
    if !practice::open(goal) {
        return file
            .is_none()
            .then_some(())
            .ok_or_else(|| MANUAL_OPEN.into());
    }
    let selection = file.ok_or(MANUAL_OPEN)?;
    if !practice::available() || !practice::dialog(t) {
        return Err(MANUAL_OPEN.into());
    }
    unsafe {
        let dialog = hwnd(t);
        let owner =
            get(GetWindow(dialog, GW_OWNER).map_err(|_| MANUAL_OPEN)?).map_err(|_| MANUAL_OPEN)?;
        if owner.pid != t.pid || !notepad::supports(&owner) {
            return Err(MANUAL_OPEN.into());
        }
        let read = |id, expected: &str, under_cursor: bool| -> Result<String, String> {
            let ctrl = GetDlgItem(Some(dialog), id).map_err(|_| MANUAL_OPEN)?;
            let mut pid = 0;
            GetWindowThreadProcessId(ctrl, Some(&mut pid));
            if pid != t.pid
                || GetParent(ctrl).ok() != Some(dialog)
                || !class(ctrl).eq_ignore_ascii_case(expected)
                || !IsWindowVisible(ctrl).as_bool()
                || !IsWindowEnabled(ctrl).as_bool()
                || password(ctrl)
                || (under_cursor && WindowFromPoint(point) != ctrl)
            {
                return Err(MANUAL_OPEN.into());
            }
            let mut buf = [0u16; 88];
            let mut len = 0;
            if SendMessageTimeoutW(
                ctrl,
                WM_GETTEXT,
                WPARAM(buf.len()),
                LPARAM(buf.as_mut_ptr() as isize),
                SMTO_ABORTIFHUNG | SMTO_BLOCK | SMTO_ERRORONEXIT,
                70,
                Some(&mut len),
            )
            .0 == 0
                || len == 0
                || len >= buf.len() - 1
            {
                return Err(MANUAL_OPEN.into());
            }
            String::from_utf16(&buf[..len]).map_err(|_| MANUAL_OPEN.into())
        };
        let button = read(1, "Button", true)?;
        if button.strip_prefix('&').unwrap_or(&button).to_lowercase() != goal.to_lowercase()
            || !selection.matches(t, &read(0x047c, "ComboBoxEx32", false)?)
        {
            return Err(MANUAL_OPEN.into());
        }
    }
    Ok(())
}

pub(crate) fn watch_click(
    t: &Target,
    goal: &str,
    hit: &Hit,
    proof: &Frame,
    file: Option<&practice::Selection>,
    stop: &Halt,
    pressed: Instant,
) -> Result<Click, String> {
    proof.validate(goal, hit)?;
    guard(t, stop)?;
    validate_open(t, goal, file, exposed(t, hit)?)?;
    foreground_target(t, stop)?;
    live(t, stop)?;
    let before = watch_capture(t, stop)?;
    if !proof.matches_hit(&before, hit) {
        live(t, stop)?;
        return Ok(Click::PixelsChanged(before));
    }
    let p = exposed(t, hit)?;
    if aim(t, hit.center(), stop)? != p {
        return Err(CHANGED.into());
    }
    // A hover may move or replace the text. Never follow it automatically.
    std::thread::sleep(Duration::from_millis(45));
    live(t, stop)?;
    let fresh = watch_capture(t, stop)?;
    let changed = !proof.matches_hit(&fresh, hit);
    live(t, stop)?;
    validate_open(t, goal, file, p)?;
    let mut cursor = POINT::default();
    if pressed.elapsed() > Duration::from_millis(1300)
        || fresh.at.elapsed() > Duration::from_millis(450)
        || exposed(t, hit)? != p
        || unsafe { GetCursorPos(&mut cursor) }.is_err()
        || cursor != p
    {
        return Err(CHANGED.into());
    }
    live(t, stop)?;
    if changed {
        return Ok(Click::PixelsChanged(fresh));
    }
    let list = hit.compared.map(|_| unsafe { WindowFromPoint(p) });
    dispatch(&[mouse(MOUSEEVENTF_LEFTDOWN, 0), mouse(MOUSEEVENTF_LEFTUP, 0)])?;
    Ok(match list {
        Some(h) => Click::Selection(selected(t, hit, proof, h, stop)),
        None => Click::Sent,
    })
}

// No item index, text or rectangle is requested. The count alone can veto
// a receipt, but never confer permission or choose an action.
fn selected(t: &Target, hit: &Hit, proof: &Frame, list: HWND, stop: &Halt) -> bool {
    use windows::Win32::UI::Controls::LVM_GETSELECTEDCOUNT;
    let at = Instant::now();
    let focused = || unsafe {
        let mut count = 0;
        live(t, stop).is_ok()
            && native_focus(t) == Some(list)
            && exposed(t, hit).is_ok_and(|p| WindowFromPoint(p) == list)
            && SendMessageTimeoutW(
                list,
                LVM_GETSELECTEDCOUNT,
                WPARAM(0),
                LPARAM(0),
                SMTO_ABORTIFHUNG | SMTO_BLOCK | SMTO_ERRORONEXIT,
                50,
                Some(&mut count),
            )
            .0 != 0
            && count == 1
    };
    let color = |kind| {
        let [r, g, b, _] = unsafe { GetSysColor(kind) }.to_le_bytes();
        [r, g, b]
    };
    let mut prev = None;
    for _ in 0..3 {
        for _ in 0..8 {
            if stop.stopped() || at.elapsed() > Duration::from_millis(800) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if !focused() {
            return false;
        }
        let Ok(after) = watch_capture(t, stop) else {
            return false;
        };
        if !focused() || at.elapsed() > Duration::from_millis(950) {
            return false;
        }
        if let Some(first) = prev {
            if crate::watch::selection::visible(
                proof,
                &first,
                &after,
                hit,
                color(COLOR_WINDOW),
                color(COLOR_HIGHLIGHT),
            ) {
                return true;
            }
        }
        prev = Some(after);
    }
    false
}

#[cfg(test)]
#[path = "../../tests/watch/paint_windows.rs"]
mod paint_windows;

/// Show a direction over this one window. A recognized spoken command is
/// observational only. Only a button explicitly labelled "на окне" may
/// activate the attached HWND from the Shiro process.
pub(crate) fn watch_guide(
    target: &Target,
    proof: &Frame,
    bounds: [f32; 4],
    lens: bool,
    may_activate: bool,
    stop: &Halt,
) -> Result<bool, String> {
    use crate::ink::Mark;
    let [l, t, r, b] = bounds;
    if l >= r
        || t >= b
        || !bounds.iter().all(|v| (0.0..=1.0).contains(v))
        || proof.at.elapsed() > crate::watch::FRESH
        || proof.paint_pending
    {
        return Ok(false);
    }
    guard(target, stop)?;
    if may_activate {
        foreground_target(target, stop)?;
    } else if unsafe { GetForegroundWindow() } != hwnd(target) {
        return Ok(false);
    }
    let fresh = watch_capture(target, stop)?;
    if !proof.unchanged_client(&fresh) || proof.at.elapsed() > crate::watch::FRESH {
        return Ok(false);
    }
    let [x1, y1, x2, y2] = target.rect;
    let (w, h) = (x2.saturating_sub(x1), y2.saturating_sub(y1));
    if !(72..=16384).contains(&w) || !(72..=16384).contains(&h) {
        return Ok(false);
    }
    let x = (l + r) * 0.5;
    let y = (t + b) * 0.5;
    let wf = w as f32;
    let hf = h as f32;
    let line = if (1. - b) * hf >= 14. {
        b + 11. / hf
    } else if t * hf >= 14. {
        t - 11. / hf
    } else {
        return Ok(false);
    };
    let mut marks = vec![Mark::Pencil(vec![[l, line], [x, line], [r, line]])];
    let pixels = if lens {
        marks.push(Mark::Detail(bounds));
        let m = w.max(h).max(1700);
        let dims = ((1700 * w / m).max(1) as u32, (1700 * h / m).max(1) as u32);
        let rgb = if fresh.rgb.dimensions() == dims {
            fresh.rgb
        } else {
            image::imageops::resize(
                &fresh.rgb,
                dims.0,
                dims.1,
                image::imageops::FilterType::Triangle,
            )
        };
        Some(png(rgb)?)
    } else {
        let mut tail_y = y + if y > 0.5 { -0.12 } else { 0.12 };
        tail_y = tail_y.clamp(0.05, 0.95);
        if l * wf >= 69. && l >= 1. - r {
            marks.push(Mark::Arrow(
                [(l - 84. / wf).max(0.03), tail_y],
                [l - 15. / wf, y],
            ));
        } else if (1. - r) * wf >= 69. {
            marks.push(Mark::Arrow(
                [(r + 84. / wf).min(0.97), tail_y],
                [r + 15. / wf, y],
            ));
        } else if t * hf >= 69. {
            marks.push(Mark::Arrow(
                [x, (t - 76. / hf).max(0.03)],
                [x, t - 16. / hf],
            ));
        } else if (1. - b) * hf >= 69. {
            marks.push(Mark::Arrow(
                [x, (b + 76. / hf).min(0.97)],
                [x, b + 16. / hf],
            ));
        }
        None
    };
    let shot = Snapshot {
        win: target.clone(),
        editor: None,
        nodes: Vec::new(),
        focus: String::new(),
        protected: false,
        via: "stream".into(),
        pixels,
    };
    guard(target, stop)?;
    if fresh.at.elapsed() > crate::watch::FRESH || unsafe { GetForegroundWindow() } != hwnd(target)
    {
        return Ok(false);
    }
    stop.check()?;
    crate::ink::show(&shot, &marks, crate::watch::guide::DURATION)?;
    if let Err(reason) = stop.check() {
        crate::ink::hide();
        return Err(reason);
    }
    Ok(true)
}
