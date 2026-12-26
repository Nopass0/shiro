//! One short-lived GDI window owned and destroyed by the same OS thread.
use super::*;
use std::sync::OnceLock;
use windows::{
    core::{w, BOOL, PCWSTR},
    Win32::{
        Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
        Graphics::Gdi::*,
        System::LibraryLoader::GetModuleHandleW,
        UI::{HiDpi::*, WindowsAndMessaging::*},
    },
};

unsafe extern "system" fn collect(m: HMONITOR, _: HDC, _: *mut RECT, l: LPARAM) -> BOOL {
    let list = &mut *(l.0 as *mut Vec<Monitor>);
    let mut info = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    if GetMonitorInfoW(m, &mut info).as_bool() {
        let r = info.rcMonitor;
        let size = [
            r.right.saturating_sub(r.left) as u32,
            r.bottom.saturating_sub(r.top) as u32,
        ];
        if let Some(pattern) = Pattern::new(size) {
            list.push(Monitor {
                id: m.0 as usize,
                origin: [r.left, r.top],
                pattern,
                primary: info.dwFlags & MONITORINFOF_PRIMARY != 0,
            });
        }
    }
    BOOL(1)
}

pub(super) fn monitors() -> Vec<Monitor> {
    let mut targets = Vec::new();
    unsafe {
        let prev = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let _ = EnumDisplayMonitors(
            None,
            None,
            Some(collect),
            LPARAM(&mut targets as *mut _ as isize),
        );
        if !prev.0.is_null() {
            let _ = SetThreadDpiAwarenessContext(prev);
        }
    }
    targets.sort_by_key(|m: &Monitor| (!m.primary, m.origin));
    targets
}

const CLASS: PCWSTR = w!("ShiroCameraCalibration");
unsafe extern "system" fn procedure(h: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let dc = BeginPaint(h, &mut ps);
            let mut r = RECT::default();
            let mut ok = false;
            if GetClientRect(h, &mut r).is_ok() {
                if let Some(grid) = Pattern::new([r.right as u32, r.bottom as u32]) {
                    ok = PatBlt(dc, 0, 0, r.right, r.bottom, WHITENESS).as_bool();
                    grid.cells(|x, y, n, white| {
                        if !white {
                            ok &= PatBlt(dc, x, y, n, n, BLACKNESS).as_bool();
                        }
                    });
                }
            }
            let _ = EndPaint(h, &ps);
            if !ok {
                let _ = PostMessageW(Some(h), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
            LRESULT(0)
        }
        WM_MOUSEACTIVATE => {
            let _ = PostMessageW(Some(h), WM_CLOSE, WPARAM(0), LPARAM(0));
            LRESULT(MA_NOACTIVATEANDEAT as isize)
        }
        WM_DISPLAYCHANGE | WM_DPICHANGED | WM_CLOSE => {
            let _ = DestroyWindow(h);
            LRESULT(0)
        }
        _ => DefWindowProcW(h, msg, w, l),
    }
}

struct Popup(HWND);
impl Drop for Popup {
    fn drop(&mut self) {
        unsafe {
            if IsWindow(Some(self.0)).as_bool() {
                let _ = DestroyWindow(self.0);
            }
        }
    }
}
impl Popup {
    unsafe fn open(monitor: Monitor) -> Result<Self, String> {
        static REGISTERED: OnceLock<bool> = OnceLock::new();
        let instance: HINSTANCE = GetModuleHandleW(None).map_err(|_| NO_SCREEN)?.into();
        if !*REGISTERED.get_or_init(|| {
            RegisterClassW(&WNDCLASSW {
                hInstance: instance,
                lpszClassName: CLASS,
                lpfnWndProc: Some(procedure),
                ..Default::default()
            }) != 0
        }) {
            return Err(NO_SCREEN.into());
        }
        let [x, y] = monitor.origin;
        let [w, h] = monitor.pattern.size.map(|d| d as i32);
        let popup = Self(
            CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST,
                CLASS,
                w!("Широ · Калибровка"),
                WS_POPUP,
                x,
                y,
                w,
                h,
                None,
                None,
                Some(instance),
                None,
            )
            .map_err(|_| NO_SCREEN)?,
        );
        SetWindowPos(
            popup.0,
            Some(HWND_TOPMOST),
            x,
            y,
            w,
            h,
            SWP_SHOWWINDOW | SWP_NOACTIVATE,
        )
        .map_err(|_| NO_SCREEN)?;
        if !UpdateWindow(popup.0).as_bool() {
            return Err(NO_SCREEN.into());
        }
        let _ = GdiFlush();
        Ok(popup)
    }
    unsafe fn valid(&self, m: Monitor) -> bool {
        let mut msg = MSG::default();
        for _ in 0..32 {
            if !PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                break;
            }
            let _ = DispatchMessageW(&msg);
        }
        let [x, y] = m.origin;
        let [w, h] = m.pattern.size.map(|v| v as i32);
        let mut r = RECT::default();
        if !IsWindowVisible(self.0).as_bool()
            || GetWindowRect(self.0, &mut r).is_err()
            || r != (RECT {
                left: x,
                top: y,
                right: x + w,
                bottom: y + h,
            })
        {
            return false;
        }
        let d = (m.pattern.inset + m.pattern.marker / 2) as i32;
        [[d, d], [w - d, d], [w - d, h - d], [d, h - d]]
            .iter()
            .all(|[a, b]| WindowFromPoint(POINT { x: x + a, y: y + b }) == self.0)
    }
}

fn active() -> bool {
    let mut pid = 0;
    unsafe {
        GetWindowThreadProcessId(GetForegroundWindow(), Some(&mut pid));
    }
    pid == std::process::id() && !crate::desktop::down(27) && !crate::desktop::down(120)
}

pub(super) fn sample(m: Monitor, feed: &Feed, cancel: &AtomicBool) -> Sample {
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    if !monitors().contains(&m) {
        return Err(NO_SCREEN.into());
    }
    if feed.stopped() || cancel.load(Ordering::Acquire) || !active() {
        return Err(CANCELLED.into());
    }
    let popup = unsafe { Popup::open(m)? };
    let shown = Instant::now();
    loop {
        if cancel.load(Ordering::Acquire) || !active() || !unsafe { popup.valid(m) } {
            return Err(CANCELLED.into());
        }
        if let Some(image) = frame(feed, shown, Instant::now())? {
            if cancel.load(Ordering::Acquire) || feed.stopped() || !active() {
                return Err(CANCELLED.into());
            }
            return Ok((m.pattern, image));
        }
        std::thread::sleep(Duration::from_millis(14));
    }
}

#[cfg(test)]
#[path = "../../../tests/camera/windows_overlay.rs"]
mod tests;
