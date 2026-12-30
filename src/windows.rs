//! Windows 10/11, x64. Only snapshot the explicitly selected window.
//! All COM and potentially slow window calls are made away from the UI thread.
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{
    codecs::png::{CompressionType, FilterType, PngEncoder},
    ExtendedColorType, ImageEncoder,
};
use std::{mem::size_of, path::PathBuf, process::Command};
use windows::{
    core::{w, BOOL, PCWSTR, PWSTR},
    Win32::{
        Foundation::{CloseHandle, HWND, LPARAM, POINT, RECT},
        Graphics::Gdi::*,
        Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS},
        System::{
            Com::*,
            SystemInformation::{GetSystemDirectoryW, GetWindowsDirectoryW},
            Threading::*,
        },
        UI::{
            Accessibility::*, HiDpi::*, Input::KeyboardAndMouse::*, Shell::ShellExecuteW,
            WindowsAndMessaging::*,
        },
    },
};

#[path = "notepad.rs"]
mod notepad;
#[path = "watch/windows.rs"]
mod stream;
#[path = "verified_field.rs"]
mod verified_field;
pub(crate) use stream::{watch_capture, watch_click, watch_guide};

fn hwnd(t: &Target) -> HWND {
    HWND(t.handle as *mut _)
}
pub fn down(v: i32) -> bool {
    unsafe { GetAsyncKeyState(v) < 0 }
}
fn class(h: HWND) -> String {
    let mut buf = [0u16; 180];
    let n = unsafe { GetClassNameW(h, &mut buf) };
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
}
fn title(h: HWND) -> String {
    let mut buf = [0u16; 320];
    let n = unsafe { GetWindowTextW(h, &mut buf) };
    String::from_utf16_lossy(&buf[..n.max(0) as usize])
}
fn image_path(pid: u32) -> Result<String, String> {
    unsafe {
        let proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid)
            .map_err(|_| "Не удалось проверить приложение.")?;
        let mut buf = [0u16; 1024];
        let mut n = buf.len() as u32;
        let res =
            QueryFullProcessImageNameW(proc, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut n);
        let _ = CloseHandle(proc);
        res.map_err(|_| "Не удалось проверить процесс окна.")?;
        let path = String::from_utf16_lossy(&buf[..n as usize]);
        Ok(path)
    }
}
fn rect(h: HWND) -> Option<[i32; 4]> {
    let mut r = RECT::default();
    unsafe { GetWindowRect(h, &mut r) }.ok()?;
    Some([r.left, r.top, r.right, r.bottom])
}
fn get(h: HWND) -> Result<Target, String> {
    unsafe {
        if h.0.is_null()
            || !IsWindow(Some(h)).as_bool()
            || IsIconic(h).as_bool()
            || !IsWindowVisible(h).as_bool()
            || h == GetDesktopWindow()
            || h == GetShellWindow()
        {
            return Err("Выбери открытое окно и нажми F8.".into());
        }
        let mut pid = 0;
        GetWindowThreadProcessId(h, Some(&mut pid));
        if pid == 0 || pid == std::process::id() {
            return Err("Нажми F8 в окне другого приложения.".into());
        }
        let mut affinity = 0;
        if GetWindowDisplayAffinity(h, &mut affinity).is_ok() && affinity != 0 {
            return Err("Приложение защищает содержимое окна.".into());
        }
        let app = image_path(pid)?
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or("")
            .to_lowercase();
        let class = class(h);
        if app.is_empty() || unsafe_app(&app, &class) {
            return Err("Управление этим приложением отключено.".into());
        }
        let rect = rect(h).ok_or("Не удалось определить границы окна.")?;
        let [l, t, r, b] = rect;
        if !(8..=16384).contains(&r.saturating_sub(l))
            || !(8..=16384).contains(&b.saturating_sub(t))
        {
            return Err("Размер окна вне допустимых границ.".into());
        }
        Ok(Target {
            handle: h.0 as usize,
            pid,
            title: title(h),
            app,
            class,
            rect,
        })
    }
}
pub fn foreground() -> Result<Target, String> {
    unsafe { get(GetForegroundWindow()) }
}
fn unchanged(t: &Target) -> Result<(), String> {
    let now = get(hwnd(t))?;
    if &now == t {
        Ok(())
    } else {
        Err("Окно изменилось. Обнови выбор клавишей F8.".into())
    }
}
fn normalized(t: &Target, r: [i32; 4]) -> Option<[f32; 4]> {
    let [l, y, b, z] = t.rect;
    let mut v = [0.; 4];
    for i in 0..4 {
        let (a, d) = if i % 2 == 0 { (l, b - l) } else { (y, z - y) };
        v[i] = (r[i].saturating_sub(a) as f32 / d as f32).clamp(0., 1.);
    }
    (v[2] > v[0] && v[3] > v[1]).then_some(v)
}
fn role(code: UIA_CONTROLTYPE_ID) -> &'static str {
    match code.0 {
        50000 | 50031 => "button",
        50002 | 50013 => "check",
        50003 | 50004 | 50030 => "entry",
        50005 => "link",
        50006 => "icon",
        50007 | 50024 | 50029 => "list",
        50009 | 50011 => "menu",
        50019 => "tab",
        50020 => "text",
        _ => "other",
    }
}
fn focus_kind(name: &str) -> String {
    if name.to_lowercase().contains("поиск") || name.to_ascii_lowercase().contains("search") {
        "search".into()
    } else {
        "edit".into()
    }
}
struct Apartment;
impl Apartment {
    fn init() -> Option<Self> {
        unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }
            .ok()
            .ok()
            .map(|_| Self)
    }
}
impl Drop for Apartment {
    fn drop(&mut self) {
        unsafe { CoUninitialize() }
    }
}
// Cache only the UIA client on the owning worker. No element, window,
// selection, focus, value, or screen information lives across requests.
thread_local! {
    static OBSERVER: std::cell::RefCell<Option<IUIAutomation>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    // Only varies the property transport. All validations stay enabled.
    static CACHE_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TIMINGS: std::cell::RefCell<Option<Profile>> = const {std::cell::RefCell::new(None)};
}
#[cfg(test)]
type Profile = (std::time::Instant, Vec<(&'static str, u64)>);
#[cfg(test)]
pub(crate) fn profile_start() {
    TIMINGS.with(|t| {
        t.replace(Some((std::time::Instant::now(), Vec::with_capacity(96))));
    });
}
#[cfg(test)]
pub(crate) fn profile_finish() -> Vec<(&'static str, u64)> {
    tick("end");
    TIMINGS.with(|t| t.take().unwrap().1)
}
#[inline(always)]
fn tick(_id: &'static str) {
    #[cfg(test)]
    TIMINGS.with(|t| {
        if let Some((last, trace)) = t.borrow_mut().as_mut() {
            let now = std::time::Instant::now();
            trace.push((_id, (now - *last).as_micros() as u64));
            *last = now;
        }
    });
}
#[cfg(test)]
pub(crate) fn compare_tree_calls(cache_only: bool) {
    CACHE_ONLY.with(|v| v.set(cache_only));
}

pub(crate) struct Observer {
    _com: Apartment,
    _local: std::marker::PhantomData<std::rc::Rc<()>>,
}
pub(crate) fn keep_automation() -> Option<Observer> {
    let com = Apartment::init()?;
    let u: IUIAutomation =
        unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()? };
    OBSERVER.with(|x| {
        let mut x = x.borrow_mut();
        if x.is_some() {
            return None;
        }
        *x = Some(u);
        Some(Observer {
            _com: com,
            _local: std::marker::PhantomData,
        })
    })
}
impl Drop for Observer {
    fn drop(&mut self) {
        // Release the COM object on this thread before CoUninitialize.
        let _old = OBSERVER.with(|x| x.take());
    }
}
fn automation() -> windows::core::Result<IUIAutomation> {
    if let Some(u) = OBSERVER.with(|x| x.borrow().clone()) {
        Ok(u)
    } else {
        unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) }
    }
}
unsafe fn tree(s: &mut Snapshot, halt: &Halt) -> windows::core::Result<()> {
    tick("tree.begin");
    let u = automation()?;
    tick("tree.client");
    let root = u.ElementFromHandle(hwnd(&s.win))?;
    tick("tree.root");
    let request = u.CreateCacheRequest()?;
    for id in [
        UIA_ControlTypePropertyId,
        UIA_NamePropertyId,
        UIA_BoundingRectanglePropertyId,
        UIA_IsPasswordPropertyId,
        UIA_IsOffscreenPropertyId,
        UIA_IsEnabledPropertyId,
        UIA_HasKeyboardFocusPropertyId,
    ] {
        request.AddProperty(id)?;
    }
    #[cfg(test)]
    if CACHE_ONLY.with(|v| v.get()) {
        request.SetAutomationElementMode(AutomationElementMode_None)?;
    }
    let cond = u.CreateTrueCondition()?;
    tick("tree.request");
    let elements = root.FindAllBuildCache(TreeScope_Descendants, &cond, &request)?;
    let count = elements.Length()?;
    tick("tree.search");
    for i in 0..count.min(3000) {
        if halt.stopped() {
            break;
        }
        let Ok(e) = elements.GetElement(i) else {
            continue;
        };
        if e.CachedIsOffscreen().map(|a| a.as_bool()).unwrap_or(true) {
            continue;
        }
        if e.CachedIsPassword().map(|a| a.as_bool()).unwrap_or(true) {
            s.protected = true;
            s.focus = "protected".into();
            s.nodes.clear();
            break;
        }
        let Ok(r) = e.CachedBoundingRectangle() else {
            continue;
        };
        let Some(bounds) = normalized(&s.win, [r.left, r.top, r.right, r.bottom]) else {
            continue;
        };
        let role = role(e.CachedControlType().unwrap_or_default());
        let label = e
            .CachedName()
            .map(|a| a.to_string().chars().take(170).collect::<String>())
            .unwrap_or_default();
        if e.CachedHasKeyboardFocus().is_ok_and(|x| x.as_bool()) && role == "entry" {
            s.focus = focus_kind(&label);
        }
        let label = if role == "entry" && s.win.app == "notepad.exe" {
            String::new()
        } else {
            label
        };
        if (label.is_empty() && !matches!(role, "entry" | "tab")) || s.nodes.len() >= 700 {
            continue;
        }
        s.nodes.push(Node {
            label,
            role: role.into(),
            bounds,
            enabled: e.CachedIsEnabled().is_ok_and(|a| a.as_bool()),
            sensitive: false,
            source: "uia".into(),
        });
    }
    tick("tree.properties");
    if !s.nodes.is_empty() {
        s.via = "UI Automation".into();
    }
    Ok(())
}
fn edit(h: HWND) -> bool {
    let c = class(h).to_ascii_lowercase();
    c == "edit" || c.starts_with("richedit")
}
fn password(h: HWND) -> bool {
    edit(h) && unsafe { GetWindowLongW(h, GWL_STYLE) } & ES_PASSWORD != 0
}
fn native_focus(win: &Target) -> Option<HWND> {
    unsafe {
        let mut info = GUITHREADINFO {
            cbSize: size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        let tid = GetWindowThreadProcessId(hwnd(win), None);
        GetGUIThreadInfo(tid, &mut info).ok()?;
        let h = info.hwndFocus;
        if h.0.is_null() || GetAncestor(h, GA_ROOT) != hwnd(win) {
            None
        } else {
            Some(h)
        }
    }
}
unsafe extern "system" fn child(h: HWND, l: LPARAM) -> BOOL {
    let s = &mut *(l.0 as *mut Snapshot);
    if !IsWindowVisible(h).as_bool() {
        return BOOL(1);
    }
    if password(h) {
        s.protected = true;
        s.focus = "protected".into();
        s.nodes.clear();
        return BOOL(0);
    }
    if s.via == "UI Automation" || s.nodes.len() >= 700 {
        return BOOL(1);
    }
    let role = if edit(h) {
        "entry"
    } else {
        match class(h).to_ascii_lowercase().as_str() {
            "button" => "button",
            "static" => "text",
            "syslink" => "link",
            "combobox" | "listbox" => "list",
            "systabcontrol32" => "tab",
            _ => return BOOL(1),
        }
    };
    if let Some(bounds) = rect(h).and_then(|r| normalized(&s.win, r)) {
        let label = if role == "entry" {
            String::new()
        } else {
            title(h).replace('&', "")
        };
        s.nodes.push(Node {
            label,
            role: role.into(),
            bounds,
            enabled: IsWindowEnabled(h).as_bool(),
            sensitive: false,
            source: "win32".into(),
        });
        s.via = "Win32".into();
    }
    BOOL(1)
}
fn capture(t: &Target) -> Result<image::RgbImage, String> {
    crate::ink::with_hidden(|| capture_unmarked(t, false))
}
#[cfg(test)]
pub(crate) fn fixture_pixels(t: &Target) -> Result<image::RgbImage, String> {
    capture_unmarked(t, true)
}

fn capture_unmarked(t: &Target, feed: bool) -> Result<image::RgbImage, String> {
    // Print the selected HWND into a private DIB. Never take a desktop crop
    // containing unrelated windows. Blank images are treated as unavailable.
    let [l, top, r, b] = t.rect;
    let (w, h) = (r - l, b - top);
    if w * h > 10_000_000 {
        return Err("Уменьши окно для распознавания.".into());
    }
    unsafe {
        let dc = GetWindowDC(Some(hwnd(t)));
        if dc.is_invalid() {
            return Err("Окно недоступно.".into());
        }
        let mem = CreateCompatibleDC(Some(dc));
        let _ = ReleaseDC(Some(hwnd(t)), dc);
        if mem.is_invalid() {
            return Err("Не удалось подготовить буфер.".into());
        }
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits = std::ptr::null_mut();
        let Ok(bitmap) = CreateDIBSection(Some(mem), &info, DIB_RGB_COLORS, &mut bits, None, 0)
        else {
            let _ = DeleteDC(mem);
            return Err("Не удалось создать изображение.".into());
        };
        let old = SelectObject(mem, bitmap.into());
        let good = !bits.is_null()
            && !old.is_invalid()
            && PrintWindow(hwnd(t), mem, PRINT_WINDOW_FLAGS(PW_RENDERFULLCONTENT)).as_bool();
        let _ = GdiFlush();
        let mut output = Vec::new();
        if good {
            let raw = std::slice::from_raw_parts(bits as *const u8, (w * h * 4) as usize);
            output.reserve((w * h * 3) as usize);
            for p in raw.chunks_exact(4) {
                output.extend_from_slice(&[p[2], p[1], p[0]]);
            }
        }
        let _ = SelectObject(mem, old);
        let _ = DeleteObject(bitmap.into());
        let _ = DeleteDC(mem);
        if output.iter().step_by(151).all(|&x| x == 0) {
            return Err("Приложение не предоставило изображение окна.".into());
        }
        let src = image::RgbImage::from_raw(w as u32, h as u32, output).ok_or("Пустой кадр.")?;
        let m = w.max(h);
        if feed {
            // Constrain both portrait and landscape streams without upscaling.
            let scale = (2_073_600. / f64::from(w * h))
                .sqrt()
                .min(3840. / f64::from(m));
            return Ok(if scale < 1. {
                image::imageops::resize(
                    &src,
                    (w as f64 * scale).floor().max(1.) as u32,
                    (h as f64 * scale).floor().max(1.) as u32,
                    image::imageops::FilterType::Triangle,
                )
            } else {
                src
            });
        }
        Ok(if m > 1700 {
            image::imageops::resize(
                &src,
                (1700 * w / m).max(1) as u32,
                (1700 * h / m).max(1) as u32,
                image::imageops::FilterType::Triangle,
            )
        } else {
            src
        })
    }
}
fn png(frame: image::RgbImage) -> Result<String, String> {
    let mut b = Vec::new();
    PngEncoder::new_with_quality(&mut b, CompressionType::Fast, FilterType::Sub)
        .write_image(
            frame.as_raw(),
            frame.width(),
            frame.height(),
            ExtendedColorType::Rgb8,
        )
        .map_err(|e| e.to_string())?;
    if b.len() > 8_000_000 {
        return Err("Окно слишком велико.".into());
    }
    Ok(STANDARD.encode(b))
}
pub fn inspect(win: Target, pixels: bool, halt: Halt) -> Result<Snapshot, String> {
    halt.check()?;
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    unchanged(&win)?;
    tick("inspect.identity");
    let mut s = Snapshot {
        field_checked: false,
        editor: None,
        win,
        nodes: Vec::new(),
        protected: false,
        focus: "none".into(),
        via: "Окно".into(),
        pixels: None,
    };
    let apartment = Apartment::init();
    if apartment.is_some() {
        let _ = unsafe { tree(&mut s, &halt) };
    }
    tick("inspect.after_tree");
    halt.check()?;
    if !s.protected {
        unsafe {
            let _ = EnumChildWindows(
                Some(hwnd(&s.win)),
                Some(child),
                LPARAM(&mut s as *mut Snapshot as isize),
            );
        }
        if let Some(h) = native_focus(&s.win) {
            if password(h) {
                s.protected = true;
            } else if edit(h) && s.focus == "none" {
                s.focus = "edit".into();
            }
        }
    }
    tick("inspect.children");
    if !s.protected && notepad::supports(&s.win) {
        // The native edit can lose keyboard focus while the user types the
        // request into Shiro. A single stable editor can be proposed, but
        // dispatch still requires that exact control to have focus again.
        notepad::guard(&mut s);
    }
    if s.protected {
        s.focus = "protected".into();
        s.nodes.clear();
    } else if pixels {
        // Unavailable pixels may fall back to UIA. A mid-retry focus or
        // protection change must invalidate the entire snapshot.
        let captured = match capture(&s.win) {
            Ok(frame) => png(stream::inspect_pixels(&s.win, &halt, frame)?),
            Err(error) => Err(error),
        };
        match captured {
            Ok(data) => s.pixels = Some(data),
            Err(e) if s.nodes.is_empty() => return Err(e),
            Err(_) => {}
        }
    }
    unchanged(&s.win)?;
    halt.check()?;
    tick("inspect.finish");
    Ok(s)
}

pub(crate) fn system_path(windows: bool) -> Result<PathBuf, String> {
    let mut buf = [0u16; 512];
    let n = unsafe {
        if windows {
            GetWindowsDirectoryW(Some(&mut buf))
        } else {
            GetSystemDirectoryW(Some(&mut buf))
        }
    } as usize;
    if n == 0 || n >= buf.len() {
        return Err("Путь Windows недоступен.".into());
    }
    Ok(PathBuf::from(String::from_utf16_lossy(&buf[..n])))
}
fn launch(op: u8, arg: &str) -> Result<(), String> {
    match op {
        NOTEPAD | CALC | EXPLORER => {
            let exe = system_path(op == EXPLORER)?.join(match op {
                NOTEPAD => "notepad.exe",
                CALC => "calc.exe",
                _ => "explorer.exe",
            });
            let _child = Command::new(exe)
                .spawn()
                .map_err(|_| "Не удалось открыть приложение.")?;
        }
        BROWSER | MAIL => {
            let target = match (op, arg) {
                (MAIL, "gmail") => w!("https://mail.google.com/"),
                (MAIL, "outlook") => w!("https://outlook.live.com/mail/"),
                (BROWSER, _) => w!("https://www.google.com/"),
                _ => return Err("Выбери почтовый сервис.".into()),
            };
            let result = unsafe {
                ShellExecuteW(
                    None,
                    w!("open"),
                    target,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    SW_SHOWNORMAL,
                )
            };
            if result.0 as isize <= 32 {
                return Err("Не удалось открыть браузер.".into());
            }
        }
        _ => return Err("Приложение вне разрешённого списка.".into()),
    }
    Ok(())
}

fn vk(key: &str) -> Result<VIRTUAL_KEY, String> {
    Ok(match key {
        "ctrl" => VK_CONTROL,
        "alt" => VK_MENU,
        "shift" => VK_SHIFT,
        "left" => VK_LEFT,
        "right" => VK_RIGHT,
        "up" => VK_UP,
        "down" => VK_DOWN,
        "esc" => VK_ESCAPE,
        "space" => VK_SPACE,
        "tab" => VK_TAB,
        "f5" => VK_F5,
        "enter" => VK_RETURN,
        "pageup" => VK_PRIOR,
        "pagedown" => VK_NEXT,
        "home" => VK_HOME,
        "end" => VK_END,
        s if s.len() == 1 && s.as_bytes()[0].is_ascii_alphabetic() => {
            VIRTUAL_KEY(s.as_bytes()[0].to_ascii_uppercase() as u16)
        }
        _ => return Err("Неизвестная клавиша.".into()),
    })
}
fn keyboard(vk: VIRTUAL_KEY, unit: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: unit,
                dwFlags: flags,
                ..Default::default()
            },
        },
    }
}
fn mouse(flags: MOUSE_EVENT_FLAGS, data: i32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dwFlags: flags,
                mouseData: data as u32,
                ..Default::default()
            },
        },
    }
}
fn dispatch(batch: &[INPUT]) -> Result<(), String> {
    tick("send.before");
    let sent = unsafe { SendInput(batch, size_of::<INPUT>() as i32) } as usize;
    tick("send.input");
    if sent != batch.len() {
        if sent > 0 {
            let mut release = vec![];
            for e in batch[..sent].iter().rev() {
                if e.r#type == INPUT_KEYBOARD {
                    let key = unsafe { e.Anonymous.ki };
                    if !key.dwFlags.contains(KEYEVENTF_KEYUP) {
                        release.push(keyboard(key.wVk, key.wScan, key.dwFlags | KEYEVENTF_KEYUP));
                    }
                } else if unsafe { e.Anonymous.mi.dwFlags }.contains(MOUSEEVENTF_LEFTDOWN) {
                    release.push(mouse(MOUSEEVENTF_LEFTUP, 0));
                }
            }
            if !release.is_empty() {
                unsafe { SendInput(&release, size_of::<INPUT>() as i32) };
            }
        }
        return Err("Windows отклонила ввод. Проверь окно и права приложения.".into());
    }
    Ok(())
}
fn live(win: &Target, halt: &Halt) -> Result<(), String> {
    halt.check()?;
    if down(120) {
        halt.stop();
        return halt.check();
    }
    if [16, 17, 18, 91, 92, 1, 2].iter().any(|k| down(*k)) {
        return Err("Отпусти кнопки мыши и клавиши управления.".into());
    }
    if unsafe { GetForegroundWindow() } != hwnd(win) {
        return Err("Фокус ушёл в другое окно. Я остановилась.".into());
    }
    unchanged(win)
}
fn focus_safe(w: &Target, require_edit: bool) -> Result<(), String> {
    let native = native_focus(w);
    if native.is_some_and(password) {
        return Err("Введи данные для входа самостоятельно.".into());
    }
    let mut confirmed = native.is_some_and(edit);
    let apartment = Apartment::init();
    if apartment.is_some() {
        unsafe {
            if let Ok(u) = automation() {
                if let Ok(e) = u.GetFocusedElement() {
                    if e.CurrentIsPassword().is_ok_and(|p| p.as_bool()) {
                        return Err("Я не ввожу данные в защищённое поле.".into());
                    }
                    if e.CurrentIsPassword().is_ok_and(|p| !p.as_bool())
                        && e.CurrentIsEnabled().is_ok_and(|b| b.as_bool())
                        && e.CurrentControlType().is_ok_and(|r| role(r) == "entry")
                    {
                        let id = e.CurrentProcessId().unwrap_or_default() as u32;
                        let belongs = e
                            .CurrentNativeWindowHandle()
                            .is_ok_and(|h| !h.0.is_null() && GetAncestor(h, GA_ROOT) == hwnd(w));
                        if id == w.pid || belongs {
                            confirmed = true;
                        }
                    }
                }
            }
        }
    }
    if require_edit && !confirmed {
        Err("Сначала выбери редактируемое поле в окне и нажми F8.".into())
    } else {
        Ok(())
    }
}
fn write_text(win: &Target, text: &str, halt: &Halt) -> Result<(), String> {
    if !valid_text(text) {
        return Err("Для ввода нужна одна строка до 600 символов.".into());
    }
    focus_safe(win, true)?;
    let start = native_focus(win);
    send_text(win, text, halt, start)
}
fn send_text(win: &Target, text: &str, halt: &Halt, start: Option<HWND>) -> Result<(), String> {
    let mut inputs = Vec::with_capacity(32);
    for ch in text.chars() {
        for &mut u in ch.encode_utf16(&mut [0; 2]) {
            inputs.push(keyboard(VIRTUAL_KEY(0), u, KEYEVENTF_UNICODE));
            inputs.push(keyboard(
                VIRTUAL_KEY(0),
                u,
                KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
            ));
        }
        if inputs.len() >= 24 {
            live_edit(win, start, halt)?;
            dispatch(&inputs)?;
            inputs.clear();
        }
    }
    if !inputs.is_empty() {
        live_edit(win, start, halt)?;
        dispatch(&inputs)?;
    }
    Ok(())
}
fn live_edit(win: &Target, focus: Option<HWND>, halt: &Halt) -> Result<(), String> {
    halt.check()?;
    if down(120) {
        halt.stop();
        return halt.check();
    }
    let current = native_focus(win);
    if unsafe { GetForegroundWindow() } != hwnd(win)
        || focus != current
        || current.is_some_and(password)
        || rect(hwnd(win)) != Some(win.rect)
    {
        return Err("Фокус изменился во время ввода.".into());
    }
    Ok(())
}
fn send_key(win: &Target, key: &str) -> Result<(), String> {
    if !safe_key(key) {
        return Err("Такого сочетания нет в разрешённом списке.".into());
    }
    let keys = key.split('+').map(vk).collect::<Result<Vec<_>, _>>()?;
    let mut inputs = Vec::new();
    for &k in &keys {
        inputs.push(keyboard(k, 0, KEYBD_EVENT_FLAGS::default()));
    }
    for &k in keys.iter().rev() {
        inputs.push(keyboard(k, 0, KEYEVENTF_KEYUP));
    }
    if unsafe { GetForegroundWindow() } != hwnd(win) {
        return Err("Окно потеряло фокус.".into());
    }
    dispatch(&inputs)
}
fn point_for(win: &Target, q: [f32; 2]) -> Result<POINT, String> {
    let (x, y) = center(win, q)?;
    let p = POINT { x, y };
    if unsafe { GetAncestor(WindowFromPoint(p), GA_ROOT) } != hwnd(win) {
        return Err("Элемент закрыт другим окном.".into());
    }
    Ok(p)
}
fn click(s: &Snapshot, a: &Action, halt: &Halt) -> Result<(), String> {
    let q = a.point.ok_or("Нет координат элемента.")?;
    let win = &s.win;
    if a.proof == "uia" || a.proof == "win32" {
        if !s.nodes.iter().any(|n| {
            n.enabled
                && !n.sensitive
                && n.label == a.label
                && n.source == a.proof
                && n.bounds[0] <= q[0]
                && n.bounds[1] <= q[1]
                && n.bounds[2] >= q[0]
                && n.bounds[3] >= q[1]
        }) {
            return Err("Не удалось проверить цель.".into());
        }
        let fresh = inspect(win.clone(), false, halt.clone())?;
        if fresh.protected
            || (a.target_box.is_some() && !verified_field::target(&fresh, a))
            || !fresh.nodes.iter().any(|n| {
                n.enabled
                    && !n.sensitive
                    && n.label == a.label
                    && n.source == a.proof
                    && n.bounds[0] <= q[0]
                    && n.bounds[1] <= q[1]
                    && n.bounds[2] >= q[0]
                    && n.bounds[3] >= q[1]
            })
        {
            return Err(CHANGED.into());
        }
    } else if matches!(a.proof.as_str(), "ocr" | "icon" | "glyph" | "pixels") {
        let previous = s.pixels.as_deref().ok_or("Нет кадра для проверки.")?;
        let bytes = STANDARD
            .decode(previous)
            .map_err(|_| "Повреждённый кадр.")?;
        let old = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .map_err(|_| "Пустой кадр.")?
            .into_rgb8();
        let frame = capture(win)?;
        if frame.dimensions() != old.dimensions() {
            return Err("Окно изменилось.".into());
        }
        let w = frame.width();
        let h = frame.height();
        let x = (w as f32 * q[0]) as u32;
        let y = (h as f32 * q[1]) as u32;
        let mut n = 0;
        let mut d = 0;
        for j in y.saturating_sub(18)..(y + 19).min(h) {
            for i in x.saturating_sub(34)..(x + 35).min(w) {
                n += 1;
                if frame
                    .get_pixel(i, j)
                    .0
                    .iter()
                    .zip(old.get_pixel(i, j).0)
                    .any(|(a, b)| a.abs_diff(b) > 22)
                {
                    d += 1;
                }
            }
        }
        if n == 0 || d * 20 > n {
            return Err(CHANGED.into());
        }
    } else {
        return Err("Нет подтверждения расположения цели.".into());
    }
    tick("click.before_aim");
    aim(win, q, halt)?;
    tick("click.aim");
    let seq = [mouse(MOUSEEVENTF_LEFTDOWN, 0), mouse(MOUSEEVENTF_LEFTUP, 0)];
    if a.op == DOUBLE {
        dispatch(&[seq[0], seq[1], seq[0], seq[1]])
    } else {
        dispatch(&seq)
    }
}
fn aim(win: &Target, q: [f32; 2], halt: &Halt) -> Result<POINT, String> {
    live(win, halt)?;
    let p = point_for(win, q)?;
    let cursor = || -> Result<POINT, String> {
        let mut pos = POINT::default();
        unsafe { GetCursorPos(&mut pos) }.map_err(|_| "Нет позиции курсора.")?;
        Ok(pos)
    };
    let prior = cursor()?;
    if p != prior {
        unsafe { SetCursorPos(p.x, p.y) }.map_err(|_| "Не удалось навести курсор.")?;
        // The desktop may publish the new coordinates asynchronously.
        // Wait only for an unchanged old position. Never move twice or
        // override intervening user input.
        for _ in 0..12 {
            let pos = cursor()?;
            if pos == p {
                break;
            }
            if pos != prior {
                return Err("Положение курсора изменилось.".into());
            }
            live(win, halt)?;
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
    }
    live(win, halt)?;
    if point_for(win, q)? != p || cursor()? != p {
        return Err("Положение курсора изменилось.".into());
    }
    Ok(p)
}
pub fn foreground_target(win: &Target, halt: &Halt) -> Result<(), String> {
    halt.check()?;
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    unchanged(win)?;
    // Reactivate only the user-selected window and only after explicit approval.
    if unsafe { GetForegroundWindow() } != hwnd(win) {
        let current = unsafe { GetForegroundWindow() };
        let mut pid = 0;
        unsafe {
            GetWindowThreadProcessId(current, Some(&mut pid));
        }
        if pid != std::process::id() || !unsafe { SetForegroundWindow(hwnd(win)) }.as_bool() {
            return Err("Активируй выбранное окно. Для выполнения нажми F10 в нём.".into());
        }
        // Win32 posts a cross-thread activation request asynchronously.
        // Continue only once Windows actually reports the intended window.
        for _ in 0..32 {
            halt.check()?;
            if down(120) {
                halt.stop();
                return halt.check();
            }
            let observed = unsafe { GetForegroundWindow() };
            if observed == hwnd(win) {
                break;
            }
            if !observed.0.is_null() && observed != current {
                return Err("Выбрано другое окно.".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
    }
    if unsafe { GetForegroundWindow() } != hwnd(win) {
        return Err("Выбранное окно сейчас неактивно.".into());
    }
    unchanged(win)
}
pub fn perform(s: Option<Snapshot>, a: Action, halt: Halt) -> Result<Option<Snapshot>, String> {
    halt.check()?;
    if launch_op(a.op) {
        if s.as_ref().is_some_and(|shot| needle_lab(&shot.win)) {
            return Err("Запуск программ недоступен во время поиска.".into());
        }
        return launch(a.op, &a.arg).map(|_| None);
    }
    let screen = s.ok_or("Сначала выбери окно клавишей F8.")?;
    let win = &screen.win;
    if screen.protected || screen.focus == "protected" {
        return Err("Пройди вход прямо в приложении.".into());
    }
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    unchanged(win)?;
    if needle_lab(win) || needle_op(a.op) {
        return needle_input(&screen, &a, &halt).map(|_| None);
    }
    foreground_target(win, &halt)?;
    live(win, &halt)?;
    tick("perform.focus");
    if a.op == CLICK && a.proof == "uia" && a.target_box.is_some() {
        verified_field::click_empty(&screen, &a, &halt)?;
        return verified_field::focused(win, &a, &halt).map(Some);
    }
    if a.op == TYPE && a.proof == "lesson-edit" {
        return verified_field::perform(&screen, &a, &halt).map(Some);
    }
    if win.app == "notepad.exe" && (a.op == TYPE || a.op == KEY && a.arg == "ctrl+s") {
        return notepad::perform(&screen, &a, &halt).map(Some);
    }
    match a.op {
        CLICK | DOUBLE => click(&screen, &a, &halt),
        DRAG => drag_block(&screen, &a, &halt),
        TYPE => write_text(win, &a.arg, &halt),
        KEY => {
            focus_safe(win, a.arg == "ctrl+v")?;
            live(win, &halt)?;
            send_key(win, &a.arg)
        }
        DOWN | UP => {
            let p = point_for(win, [0.5, 0.52])?;
            unsafe { SetCursorPos(p.x, p.y) }.map_err(|_| "Курсор недоступен.")?;
            live(win, &halt)?;
            dispatch(&[mouse(
                MOUSEEVENTF_WHEEL,
                if a.op == DOWN { -360 } else { 360 },
            )])
        }
        _ => Err("Неизвестное действие.".into()),
    }?;
    Ok(None)
}

// Explicit exercise capability. No calls to accessible names, no model-provided
// HWND, no client-to-client API. Both the source and target are read from pixels.
pub fn inspect_exercise(win: Target, pixels: bool, halt: Halt) -> Result<Snapshot, String> {
    halt.check()?;
    if !(needle_lab(&win) || block_lab(&win)) {
        return Err("Выбери окно упражнения клавишей F8.".into());
    }
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    unchanged(&win)?;
    if unsafe { GetWindow(hwnd(&win), GW_CHILD) }.is_ok() {
        return Err("Внутри упражнения появилось другое окно.".into());
    }
    let pixels = if pixels {
        Some(png(capture(&win)?)?)
    } else {
        None
    };
    unchanged(&win)?;
    halt.check()?;
    Ok(Snapshot {
        field_checked: false,
        editor: None,
        win,
        nodes: Vec::new(),
        focus: "none".into(),
        protected: false,
        via: "RGB".into(),
        pixels,
    })
}

fn client_bounds(win: &Target) -> Result<[i32; 4], String> {
    let [l, t, _, _] = win.rect;
    Ok(unsafe {
        let mut rc = RECT::default();
        GetClientRect(hwnd(win), &mut rc).map_err(|_| "Нет поля.")?;
        let mut pt = POINT::default();
        if !ClientToScreen(hwnd(win), &mut pt).as_bool() {
            return Err("Нет поля.".into());
        }
        [
            pt.x - l,
            pt.y - t,
            pt.x - l + rc.right,
            pt.y - t + rc.bottom,
        ]
    })
}

// Restrict both the wheel and the one permitted click to the native exercise.
// The chosen window must remain in front. Never refocus it mid-series.
fn needle_input(screen: &Snapshot, a: &Action, halt: &Halt) -> Result<(), String> {
    let win = &screen.win;
    if !crate::needle::snapshot_ok(win, screen) || !needle_op(a.op) {
        return Err("Поиск разрешён только в выбранном окне ShiroNeedle.".into());
    }
    let (expected, _) = crate::needle::geometry(win, a)?;
    let q = a.point.ok_or("Нет точки поиска.")?;
    let bytes = STANDARD
        .decode(screen.pixels.as_deref().ok_or("Нет снимка.")?)
        .map_err(|_| "Повреждён снимок поиска.")?;
    let [l, t, r, b] = win.rect;
    if bytes.get(16..20) != Some(&((r - l) as u32).to_be_bytes()[..])
        || bytes.get(20..24) != Some(&((b - t) as u32).to_be_bytes()[..])
    {
        return Err("Сменился размер снимка поиска.".into());
    }
    let old = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
        .map_err(|_| "Не удалось проверить снимок поиска.")?
        .into_rgb8();
    let cursor = || -> Result<POINT, String> {
        let mut pt = POINT::default();
        unsafe { GetCursorPos(&mut pt) }.map_err(|_| "Курсор недоступен.")?;
        Ok(pt)
    };
    let check = || -> Result<POINT, String> {
        live(win, halt)?;
        if unsafe { GetWindow(hwnd(win), GW_CHILD) }.is_ok()
            || !unsafe { IsWindowEnabled(hwnd(win)) }.as_bool()
            || client_bounds(win)? != expected
        {
            return Err("Изменилась область упражнения. Поиск остановлен.".into());
        }
        point_for(win, q)
    };
    let verify = || -> Result<(), String> {
        if !crate::needle::same_client(&old, &capture(win)?, expected) {
            return Err("Страница или образец изменились. Остановилась до нажатия.".into());
        }
        Ok(())
    };
    let point = check()?;
    if cursor()? != point {
        verify()?;
        if check()? != point {
            return Err("Сместилось окно поиска.".into());
        }
        unsafe { SetCursorPos(point.x, point.y) }.map_err(|_| "Курсор недоступен.")?;
    }
    verify()?;
    if check()? != point || cursor()? != point {
        return Err("Сместился курсор. Поиск остановлен.".into());
    }
    halt.check()?;
    match a.op {
        NEEDLE_SCROLL => dispatch(&[mouse(MOUSEEVENTF_WHEEL, -360)]),
        NEEDLE_CLICK => dispatch(&[mouse(MOUSEEVENTF_LEFTDOWN, 0), mouse(MOUSEEVENTF_LEFTUP, 0)]),
        _ => Err("Неизвестный шаг поиска.".into()),
    }
}

struct Held(bool);
impl Held {
    fn release(&mut self) -> Result<(), String> {
        if self.0 {
            dispatch(&[mouse(MOUSEEVENTF_LEFTUP, 0)])?;
            self.0 = false;
        }
        Ok(())
    }
}
impl Drop for Held {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn drag_block(screen: &Snapshot, a: &Action, halt: &Halt) -> Result<(), String> {
    use std::time::{Duration, Instant};
    let win = &screen.win;
    let (source, target) = board_path(a)?;
    if !block_lab(win) || screen.protected || screen.via != "RGB" {
        return Err("Перенос разрешён только в выбранном упражнении.".into());
    }
    // Re-read the whole client area. Including neighbouring tiles here is
    // intentional; changing another tile can change the optimal assignment.
    let [l, t, r, b] = win.rect;
    let client = client_bounds(win)?;
    if r - l > 1700
        || b - t > 1700
        || client[0] < 0
        || client[1] < 0
        || client[2] > r - l
        || client[3] > b - t
    {
        return Err("Не удалось проверить размер поля.".into());
    }
    let bytes = STANDARD
        .decode(screen.pixels.as_deref().ok_or("Нет изображения поля.")?)
        .map_err(|_| "Неверный формат изображения.")?;
    let old = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
        .map_err(|_| "Не удалось проверить изображение.")?
        .into_rgb8();
    let fresh = capture(win)?;
    if old.dimensions() != fresh.dimensions()
        || fresh.dimensions() != ((r - l) as u32, (b - t) as u32)
    {
        return Err(CHANGED.into());
    }
    let w = fresh.width() as usize;
    let h = fresh.height() as usize;
    // The exercise also shows a live elapsed-time label. The source and
    // destination must match exactly, including their borders. Elsewhere a
    // small number of changing timer glyphs may differ.
    for bounds in [a.source_box, a.target_box].into_iter().flatten() {
        let [x, y, u, v] = bounds;
        let lo = (x * w as f32).floor() as usize;
        let hi = (u * w as f32).ceil() as usize;
        for row in (y * h as f32).floor() as usize..(v * h as f32).ceil() as usize {
            let range = 3 * (row * w + lo)..3 * (row * w + hi);
            if old.as_raw()[range.clone()] != fresh.as_raw()[range] {
                return Err("Положение деталей изменилось. Запроси новый план.".into());
            }
        }
    }
    let mut changed = 0;
    for y in client[1]..client[3] {
        let idx =
            3 * (y as usize * w + client[0] as usize)..3 * (y as usize * w + client[2] as usize);
        let row_0 = &old.as_raw()[idx.clone()];
        let row_1 = &fresh.as_raw()[idx];
        if row_0 == row_1 {
            continue;
        }
        changed += row_0
            .chunks_exact(3)
            .zip(row_1.chunks_exact(3))
            .filter(|(a, b)| a != b)
            .count();
        if changed > w * h / 900 {
            return Err("Детали изменились. Остановилась до захвата. Запроси новый план.".into());
        }
    }
    let inside = |p: POINT| {
        p.x >= l + client[0] && p.y >= t + client[1] && p.x < l + client[2] && p.y < t + client[3]
    };
    live(win, halt)?;
    let a0 = point_for(win, source)?;
    let b0 = point_for(win, target)?;
    if !inside(a0) || !inside(b0) {
        return Err("Перенос за пределы поля отключён.".into());
    }
    let pos = || -> Result<POINT, String> {
        let mut pt = POINT::default();
        unsafe { GetCursorPos(&mut pt) }.map_err(|_| "Курсор недоступен.")?;
        Ok(pt)
    };
    let goto = |pt: POINT| -> Result<(), String> {
        unsafe { SetCursorPos(pt.x, pt.y) }.map_err(|_| "Не удалось переместить курсор.")?;
        Ok(())
    };
    goto(a0)?;
    live(win, halt)?;
    if pos()? != a0 || point_for(win, source)? != a0 {
        return Err("Курсор сместился.".into());
    }
    let mut held = Held(false);
    dispatch(&[mouse(MOUSEEVENTF_LEFTDOWN, 0)])?;
    held.0 = true;
    let start = Instant::now();
    let duration = Duration::from_millis(a.gesture_ms.clamp(76, 200));
    let mut last = a0;
    let edges = 12;
    for i in 1..=edges {
        let deadline = start + duration * i / edges;
        if let Some(delay) = deadline.checked_duration_since(Instant::now()) {
            std::thread::sleep(delay);
        }
        if down(120) {
            halt.stop();
        }
        halt.check()?;
        if [2, 16, 17, 18, 91, 92].iter().any(|v| down(*v))
            || !down(1)
            || unsafe { GetForegroundWindow() } != hwnd(win)
            || rect(hwnd(win)) != Some(win.rect)
            || pos()? != last
        {
            return Err("Мышь или окно изменили положение. Перенос остановлен.".into());
        }
        let next = point_for(win, trajectory(source, target, i, edges))?;
        if !inside(next) {
            return Err("Курсор за рамками задания.".into());
        }
        goto(next)?;
        last = next;
    }
    halt.check()?;
    unchanged(win)?;
    if pos()? != b0
        || point_for(win, target)? != b0
        || unsafe { GetForegroundWindow() } != hwnd(win)
    {
        return Err("Точка назначения сместилась.".into());
    }
    held.release()
}
