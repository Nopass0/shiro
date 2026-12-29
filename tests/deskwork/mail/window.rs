//! Только своё окно. Контрольные снимки PrintWindow должны побайтно
//! совпадать с отрисованным RGB. Глобальных событий ввода нет.
use super::{H, W};
use egui::{ColorImage, Pos2};
use std::{cell::RefCell, mem::size_of};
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

pub(super) struct Window(HWND);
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
            assert_ne!(RegisterClassW(&wc), 0);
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
            let window = Self(handle);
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

    pub(super) fn capture(&self, rendered: ColorImage) -> ColorImage {
        self.check();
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
            let ok = !raw.is_null()
                && !old.is_invalid()
                && PrintWindow(self.0, mem, PRINT_WINDOW_FLAGS(1)).as_bool();
            let _ = GdiFlush();
            let image = if ok {
                let bytes = std::slice::from_raw_parts(raw as *const u8, BYTES);
                let pixels = bytes
                    .chunks_exact(4)
                    .map(|p| egui::Color32::from_rgb(p[2], p[1], p[0]))
                    .collect();
                Some(ColorImage {
                    size: [W, H],
                    pixels,
                })
            } else {
                None
            };
            let _ = SelectObject(mem, old);
            let _ = DeleteObject(bitmap.into());
            let _ = DeleteDC(mem);
            let image = image.expect("PrintWindow не вернул снимок");
            assert!(
                image == rendered,
                "Кадр Win32 не соответствует отрисованному"
            );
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
