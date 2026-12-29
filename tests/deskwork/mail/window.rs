//! Только своё окно. Проверяем каждый пиксель из Win32 DIB и регистрируем
//! способ захвата. Никаких событий для чужих окон или чтения экрана.
use super::{H, W};
use egui::{ColorImage, Pos2};
use std::{
    cell::{Cell, RefCell},
    mem::size_of,
};
use windows::{
    core::w,
    Win32::{
        Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
        Graphics::Gdi::*,
        Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS},
        System::LibraryLoader::GetModuleHandleW,
        UI::{HiDpi::*, WindowsAndMessaging::*},
    },
};

thread_local! {
    static FRAME: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static EXPECT: RefCell<Option<(u32,isize)>> = const {RefCell::new(None)};
}
const BYTES: usize = W * H * 4;

fn header() -> BITMAPINFO {
    BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: W as i32,
            biHeight: -(H as i32),
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    }
}

unsafe fn blit(dc: HDC) {
    FRAME.with(|f| {
        let buf = f.borrow();
        if buf.len() == BYTES {
            SetDIBitsToDevice(
                dc,
                0,
                0,
                W as u32,
                H as u32,
                0,
                0,
                0,
                H as u32,
                buf.as_ptr().cast(),
                &header(),
                DIB_RGB_COLORS,
            );
        }
    });
}

unsafe extern "system" fn procedure(h: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_PRINT | WM_PRINTCLIENT => blit(HDC(w.0 as _)),
        WM_PAINT => {
            let mut paint = PAINTSTRUCT::default();
            let dc = BeginPaint(h, &mut paint);
            blit(dc);
            let _ = EndPaint(h, &paint);
        }
        WM_LBUTTONDOWN | WM_LBUTTONUP => {
            if EXPECT.with(|e| e.take() == Some((msg, l.0))) {
                return LRESULT(1);
            }
        }
        _ => return DefWindowProcW(h, msg, w, l),
    }
    LRESULT(0)
}

pub(super) struct Window(HWND, Cell<usize>, Cell<usize>);
impl Window {
    pub(super) fn new() -> Self {
        unsafe {
            let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            let wc = WNDCLASSW {
                lpfnWndProc: Some(procedure),
                hInstance: GetModuleHandleW(None).unwrap().into(),
                lpszClassName: w!("ShiroLocalSheetTrial"),
                ..Default::default()
            };
            // Несколько независимых сценариев создают по окну в одном процессе.
            static REGISTER: std::sync::Once = std::sync::Once::new();
            REGISTER.call_once(|| assert_ne!(RegisterClassW(&wc), 0));
            let handle = CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                wc.lpszClassName,
                w!("Shiro · учебная сверка"),
                WS_POPUP,
                0,
                0,
                W as i32,
                H as i32,
                None,
                None,
                Some(wc.hInstance),
                None,
            )
            .unwrap();
            let window = Self(handle, Cell::new(0), Cell::new(0));
            window.check();
            let _ = ShowWindow(handle, SW_SHOWNOACTIVATE);
            window
        }
    }
    fn check(&self) {
        unsafe {
            let mut pid = 0;
            GetWindowThreadProcessId(self.0, Some(&mut pid));
            assert_eq!(pid, std::process::id());
            let mut rc = RECT::default();
            GetClientRect(self.0, &mut rc).unwrap();
            assert_eq!((rc.right, rc.bottom), (W as i32, H as i32));
        }
    }

    pub(super) fn button(&self, pos: Pos2, down: bool) {
        self.check();
        let msg = if down { WM_LBUTTONDOWN } else { WM_LBUTTONUP };
        let point = ((pos.y as isize) << 16) | pos.x as isize;
        EXPECT.with(|e| e.replace(Some((msg, point))));
        let status = unsafe {
            SendMessageW(
                self.0,
                msg,
                Some(WPARAM(down as usize)),
                Some(LPARAM(point)),
            )
        };
        assert_eq!(status.0, 1);
        assert!(EXPECT.with(|e| e.take().is_none()));
    }

    pub(super) fn transport(&self) -> &'static str {
        match (self.1.get(), self.2.get()) {
            (0, 0) => "Win32 failed",
            (_, 0) => "Win32 PrintWindow",
            (0, _) => "Win32 WM_PRINTCLIENT",
            _ => "Win32 PrintWindow + WM_PRINTCLIENT",
        }
    }
    pub(super) fn captures(&self) -> [usize; 2] {
        [self.1.get(), self.2.get()]
    }
    pub(super) fn capture(&self, rendered: ColorImage) -> ColorImage {
        self.check();
        assert_eq!(rendered.size, [W, H]);
        assert!(rendered.pixels.iter().all(|v| v.a() == 255));
        FRAME.with(|f| {
            let mut raw = f.borrow_mut();
            raw.clear();
            raw.reserve(BYTES);
            for c in &rendered.pixels {
                raw.extend_from_slice(&[c.b(), c.g(), c.r(), 255]);
            }
        });
        unsafe {
            let _ = RedrawWindow(Some(self.0), None, None, RDW_UPDATENOW | RDW_INVALIDATE);
            let dc = GetDC(Some(self.0));
            assert!(!dc.is_invalid());
            let mem = CreateCompatibleDC(Some(dc));
            let _ = ReleaseDC(Some(self.0), dc);
            assert!(!mem.is_invalid());
            let mut raw = std::ptr::null_mut();
            let bitmap =
                CreateDIBSection(Some(mem), &header(), DIB_RGB_COLORS, &mut raw, None, 0).unwrap();
            let old = SelectObject(mem, bitmap.into());
            let mut image = None;
            // A headless session can accept PrintWindow before the DWM surface
            // is ready. Never use the reference image as the captured pixels.
            // If that happens ask our own client window to paint directly into
            // a cleared DIB. WM_PRINTCLIENT is synchronous on this same thread.
            if !raw.is_null() && !old.is_invalid() {
                for pass in 0..3 {
                    let _ = GdiFlush();
                    std::ptr::write_bytes(raw.cast::<u8>(), 0x7d, BYTES);
                    let ok = if pass == 2 {
                        SendMessageW(
                            self.0,
                            WM_PRINTCLIENT,
                            Some(WPARAM(mem.0 as usize)),
                            Some(LPARAM(PRF_CLIENT as isize)),
                        );
                        true
                    } else {
                        if pass == 1 {
                            std::thread::sleep(std::time::Duration::from_millis(35));
                            let _ = RedrawWindow(
                                Some(self.0),
                                None,
                                None,
                                RDW_UPDATENOW | RDW_INVALIDATE,
                            );
                        }
                        PrintWindow(self.0, mem, PRINT_WINDOW_FLAGS(1)).as_bool()
                    };
                    if !ok || !GdiFlush().as_bool() {
                        continue;
                    }
                    let bytes = std::slice::from_raw_parts(raw.cast::<u8>(), BYTES);
                    let rgb = |p: &[u8]| egui::Color32::from_rgb(p[2], p[1], p[0]);
                    let mut pixels = Vec::with_capacity(W * H);
                    for (i, p) in bytes.chunks_exact(4).enumerate() {
                        let color = rgb(p);
                        if color != rendered.pixels[i] {
                            eprintln!(
                                "capture {} first mismatch ({}, {}) {:?} expected {:?}",
                                pass,
                                i % W,
                                i / W,
                                color,
                                rendered.pixels[i]
                            );
                            break;
                        }
                        pixels.push(color);
                    }
                    if pixels.len() == W * H {
                        let counter = if pass == 2 { &self.2 } else { &self.1 };
                        counter.set(counter.get() + 1);
                        image = Some(ColorImage {
                            size: [W, H],
                            pixels,
                        });
                        break;
                    }
                }
            }
            let _ = SelectObject(mem, old);
            let _ = DeleteObject(bitmap.into());
            let _ = DeleteDC(mem);
            let image = image.expect("Ни один способ захвата Win32 не дал точного RGB");
            assert!(image == rendered);
            image
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.0);
        }
        FRAME.with(|f| {
            f.take();
        });
    }
}
