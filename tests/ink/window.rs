//! Explicit opt-in only. Two processes own all windows and synthetic pixels.
//! No desktop sampling or input injection. Run on a dedicated test desktop.

use super::*;
use crate::desktop;
use std::{
    process::{Child, Command},
    time::{Duration, Instant},
};
use windows::{
    core::w,
    Win32::{
        Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
        Graphics::Gdi::*,
        System::{
            LibraryLoader::GetModuleHandleW,
            Threading::{GetCurrentProcess, GetGuiResources, GR_GDIOBJECTS},
        },
        UI::{HiDpi::*, WindowsAndMessaging::*},
    },
};

const SWITCH: u32 = WM_APP + 72;

unsafe fn whiteboard(dc: HDC) {
    let brush = CreateSolidBrush(COLORREF(0xecd6ac));
    FillRect(
        dc,
        &RECT {
            left: 0,
            top: 0,
            right: 512,
            bottom: 320,
        },
        brush,
    );
    let _ = DeleteObject(brush.into());
    let _ = Ellipse(dc, 212, 118, 268, 174);
}
unsafe extern "system" fn procedure(h: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let dc = BeginPaint(h, &mut ps);
            whiteboard(dc);
            let _ = EndPaint(h, &ps);
        }
        WM_PRINT | WM_PRINTCLIENT => whiteboard(HDC(w.0 as _)),
        SWITCH => {
            if let Ok(second) = CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                w!("Other fixture"),
                WS_POPUP | WS_VISIBLE,
                32,
                20,
                96,
                60,
                None,
                None,
                None,
                None,
            ) {
                let _ = SetForegroundWindow(second);
            }
        }
        WM_TIMER | WM_DESTROY => PostQuitMessage(0),
        _ => return DefWindowProcW(h, msg, w, l),
    }
    LRESULT(0)
}

#[test]
#[ignore = "internal synthetic test window, launched by overlay_on_fixture"]
fn fixture() {
    if std::env::var_os("SHIRO_TEST_WINDOW").is_none() {
        return;
    }
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let wc = WNDCLASSW {
            lpfnWndProc: Some(procedure),
            hInstance: GetModuleHandleW(None).unwrap().into(),
            lpszClassName: w!("ShiroInkFixture"),
            ..Default::default()
        };
        assert_ne!(RegisterClassW(&wc), 0);
        let h = CreateWindowExW(
            Default::default(),
            wc.lpszClassName,
            w!("Shiro test window"),
            WS_POPUP | WS_VISIBLE,
            80,
            60,
            512,
            320,
            None,
            None,
            Some(wc.hInstance),
            None,
        )
        .unwrap();
        let _ = SetForegroundWindow(h);
        let _ = UpdateWindow(h);
        assert_ne!(SetTimer(Some(h), 1, 18000, None), 0);
        let mut m = MSG::default();
        while GetMessageW(&mut m, None, 0, 0).0 > 0 {
            let _ = DispatchMessageW(&m);
        }
    }
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn await_state(timeout: u64, mut ready: impl FnMut() -> bool) {
    let until = Instant::now() + Duration::from_millis(timeout);
    while !ready() {
        assert!(Instant::now() < until, "window condition timed out");
        std::thread::sleep(Duration::from_millis(12));
    }
}

unsafe fn belongs(h: HWND, id: u32) -> bool {
    let mut pid = 0;
    GetWindowThreadProcessId(h, Some(&mut pid));
    pid == id
}

// Read the exact same top-down RGB DIB as the native screen reader.
// A freshly created popup can be in the foreground before its first paint.
unsafe fn pixels(win: &crate::Target, child: u32, marked: bool) -> Vec<u8> {
    assert!(belongs(HWND(win.handle as _), child));
    let until = Instant::now() + Duration::from_secs(2);
    loop {
        let attempt = desktop::fixture_pixels(win);
        if let Ok(ref rgb) = attempt {
            assert_eq!(rgb.dimensions(), (512, 320));
            // Check the entire swatch, not a single (possibly unrelated) byte.
            let count = rgb
                .pixels()
                .filter(|p| {
                    p.0.iter()
                        .zip([0xac, 0xd6, 0xec])
                        .all(|(&x, y)| x.abs_diff(y) <= 4)
                })
                .count();
            // PrintWindow can include the live foreground layer under Wine.
            // Measure the difference in that case. The 90% swatch and the
            // subsequent equality check both apply when the layer is hidden.
            if marked || count > 512 * 320 * 9 / 10 {
                return rgb.as_raw().clone();
            }
            if Instant::now() >= until {
                panic!(
                    "expected light blue in 90% of fixture. got {count} and sample {:?}",
                    rgb.get_pixel(42, 42)
                );
            }
        } else if Instant::now() >= until {
            panic!("window capture failed: {:?}", attempt.err());
        }
        std::thread::sleep(Duration::from_millis(18));
    }
}

#[test]
#[ignore = "opens synthetic test windows, requires dedicated Windows desktop"]
fn overlay_on_fixture() {
    let child = ChildGuard(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "ink::window::fixture",
                "--test-threads=1",
            ])
            .env("SHIRO_TEST_WINDOW", "1")
            .spawn()
            .unwrap(),
    );
    let id = child.0.id();
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        await_state(5000, || belongs(GetForegroundWindow(), id));
        let win = desktop::foreground().unwrap();
        assert_eq!(win.pid, id);
        let h = HWND(win.handle as _);
        let original = pixels(&win, id, false);
        let mut shot = super::tests::shot();
        shot.win = win;
        shot.pixels = Some(super::tests::picture(512, 320));
        let overlay = || {
            FindWindowW(w!("ShiroInkV1"), None)
                .ok()
                .filter(|&n| belongs(n, std::process::id()) && IsWindowVisible(n).as_bool())
        };
        let marks = [
            Mark::Ring([0.5, 0.5]),
            Mark::Pencil(vec![[0.05, 0.73], [0.14, 0.62], [0.22, 0.71]]),
            Mark::Arrow([0.3, 0.81], [0.5, 0.5]),
            Mark::Text([0.34, 0.40], "Пример подсказки".into()),
            Mark::Lens([0.5, 0.5], 2.),
        ];
        show(&shot, &marks, 4000).unwrap();
        let layer = overlay().expect("visible annotation");
        let style = GetWindowLongPtrW(layer, GWL_EXSTYLE) as u32;
        let expected = (WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_TOOLWINDOW
            | WS_EX_NOACTIVATE
            | WS_EX_TOPMOST)
            .0;
        assert_eq!(style & expected, expected);
        assert_eq!(GetForegroundWindow(), h);
        assert_eq!(
            SendMessageW(layer, WM_NCHITTEST, None, None).0,
            HTTRANSPARENT as isize
        );
        assert_eq!(
            SendMessageW(layer, WM_MOUSEACTIVATE, None, None).0,
            MA_NOACTIVATE as isize
        );
        let [x, y, _, _] = shot.win.rect;
        assert_eq!(
            WindowFromPoint(POINT {
                x: x + 274,
                y: y + 160
            }),
            h
        );
        let difference = |actual: &[u8]| {
            actual
                .chunks_exact(3)
                .zip(original.chunks_exact(3))
                .filter(|(a, b)| a != b)
                .count()
        };
        let during = difference(&pixels(&shot.win, id, true));
        eprintln!("Pixels changed before the capture barrier: {during}");
        with_hidden(|| {
            assert!(overlay().is_none());
            assert!(show(&shot, &marks, 500).is_err());
            let after = difference(&pixels(&shot.win, id, false));
            eprintln!("Pixels changed after the capture barrier: {after}");
            assert_eq!(after, 0);
            Ok(())
        })
        .unwrap();
        let resources = GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS);
        for _ in 0..8 {
            show(&shot, &marks[..4], 320).unwrap();
            hide_sync().unwrap();
            assert!(overlay().is_none());
        }
        let after = GetGuiResources(GetCurrentProcess(), GR_GDIOBJECTS);
        assert!(
            after <= resources + 2,
            "GDI objects grew from {resources} to {after}"
        );
        let start = Instant::now();
        show(&shot, &marks[..1], 50).unwrap();
        await_state(1200, || overlay().is_none());
        assert!(start.elapsed() >= Duration::from_millis(195));
        show(&shot, &marks[..1], 3200).unwrap();
        hide();
        await_state(450, || overlay().is_none());
        show(&shot, &marks[..1], 3200).unwrap();
        assert!(belongs(h, id));
        PostMessageW(Some(h), SWITCH, WPARAM(0), LPARAM(0)).unwrap();
        await_state(800, || GetForegroundWindow() != h && overlay().is_none());
        assert!(show(&shot, &marks[..1], 600).is_err());
        assert!(overlay().is_none());
    }
}
