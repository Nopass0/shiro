//! Fixed logical canvas. All media is exported from our own DIB, never the desktop.
use super::api::*;
use std::io::{self, Write};
use std::path::Path;
use std::ptr::null_mut;

pub const W: i32 = 1280;
pub const H: i32 = 824;
pub const DARK: u32 = 0x0e1823;
pub const PANEL: u32 = 0x192a3b;
pub const LITE: u32 = 0x22394d;
pub const MUTED: u32 = 0xa1b9cb;
pub const DIM: u32 = 0x7897ad;
pub const WHITE: u32 = 0xf2f6f9;
pub const MINT: u32 = 0x51e4bd;
pub const AMBER: u32 = 0xffc477;
pub const BLUE: u32 = 0x91c6ff;
pub const CORAL: u32 = 0xff957d;
pub const BGRA_COPY: u32 = 0x00CC0020;
pub const CENTER: u32 = 1;

fn bgr(c: u32) -> u32 {
    (c & 255) << 16 | (c & 0xff00) | ((c >> 16) & 255)
}
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

pub struct Canvas {
    dc: Handle,
    bitmap: Handle,
    old: Handle,
    ptr: *mut u8,
    fonts: Vec<(i32, bool, Handle)>,
    buf: Vec<u32>,
}
impl Canvas {
    pub fn new() -> io::Result<Self> {
        unsafe {
            let dc = CreateCompatibleDC(0);
            if dc == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut ptr = null_mut();
            let bitmap = CreateDIBSection(dc, &Info::bgra(W, H), 0, &mut ptr, 0, 0);
            if bitmap == 0 || ptr.is_null() {
                DeleteDC(dc);
                return Err(io::Error::last_os_error());
            }
            let old = SelectObject(dc, bitmap);
            if old == 0 {
                DeleteObject(bitmap);
                DeleteDC(dc);
                return Err(io::Error::last_os_error());
            }
            SetBkMode(dc, 1);
            SelectObject(dc, GetStockObject(8));
            Ok(Self {
                dc,
                bitmap,
                old,
                ptr,
                fonts: Vec::new(),
                buf: Vec::new(),
            })
        }
    }
    pub fn rect(&self, x: i32, y: i32, w: i32, h: i32, color: u32, round: i32) {
        if w <= 0 || h <= 0 {
            return;
        }
        unsafe {
            let brush = CreateSolidBrush(bgr(color));
            if round == 0 {
                FillRect(
                    self.dc,
                    &Rect {
                        left: x,
                        top: y,
                        right: x + w,
                        bottom: y + h,
                    },
                    brush,
                );
            } else {
                let prior = SelectObject(self.dc, brush);
                RoundRect(self.dc, x, y, x + w + 1, y + h + 1, round, round);
                SelectObject(self.dc, prior);
            }
            DeleteObject(brush);
        }
    }
    pub fn line(&self, from: (i32, i32), to: (i32, i32), width: i32, color: u32) {
        unsafe {
            let pen = CreatePen(0, width, bgr(color));
            let old = SelectObject(self.dc, pen);
            MoveToEx(self.dc, from.0, from.1, null_mut());
            LineTo(self.dc, to.0, to.1);
            SelectObject(self.dc, old);
            DeleteObject(pen);
        }
    }
    pub fn text(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        size: i32,
        bold: bool,
        color: u32,
        align: u32,
        s: &str,
    ) {
        let font = match self.fonts.iter().find(|(n, b, _)| *n == size && *b == bold) {
            Some((_, _, font)) => *font,
            None => {
                let font = unsafe {
                    CreateFontW(
                        -size,
                        0,
                        0,
                        0,
                        if bold { 650 } else { 420 },
                        0,
                        0,
                        0,
                        1,
                        0,
                        0,
                        4,
                        0,
                        wide("Segoe UI").as_ptr(),
                    )
                };
                self.fonts.push((size, bold, font));
                font
            }
        };
        let string = wide(s);
        let mut area = Rect {
            left: x,
            top: y - size,
            right: x + w,
            bottom: y + size,
        };
        unsafe {
            let old = SelectObject(self.dc, font);
            SetTextColor(self.dc, bgr(color));
            DrawTextW(
                self.dc,
                string.as_ptr(),
                -1,
                &mut area,
                align | 4 | 0x20 | 0x800 | 0x8000,
            );
            SelectObject(self.dc, old);
        }
    }
    pub fn image(&mut self, x: i32, y: i32, w: i32, h: i32, src: &[u8], sw: i32, sh: i32) {
        assert_eq!(src.len(), (sw * sh * 3) as usize);
        self.buf.clear();
        self.buf.extend(
            src.chunks_exact(3)
                .map(|c| u32::from_be_bytes([0, c[0], c[1], c[2]])),
        );
        unsafe {
            SetStretchBltMode(self.dc, 3);
            StretchDIBits(
                self.dc,
                x,
                y,
                w,
                h,
                0,
                0,
                sw,
                sh,
                self.buf.as_ptr(),
                &Info::bgra(sw, sh),
                0,
                BGRA_COPY,
            );
        }
    }
    pub fn show(&self, dc: Handle, dest: Rect) {
        unsafe {
            SetStretchBltMode(dc, 4);
            SetBrushOrgEx(dc, 0, 0, null_mut());
            StretchBlt(
                dc,
                dest.left,
                dest.top,
                dest.right - dest.left,
                dest.bottom - dest.top,
                self.dc,
                0,
                0,
                W,
                H,
                BGRA_COPY,
            );
        }
    }
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut f = std::fs::File::create_new(path)?;
        let n = (W * H * 4) as u32;
        f.write_all(b"BM")?;
        for word in [
            54 + n,
            0,
            54,
            40,
            W as u32,
            (-H) as u32,
            32 << 16 | 1,
            0,
            n,
            0,
            0,
            0,
            0,
        ] {
            f.write_all(&word.to_le_bytes())?;
        }
        self.emit(&mut f)
    }
    pub fn emit(&self, f: &mut impl Write) -> io::Result<()> {
        let n = (W * H * 4) as usize;
        unsafe {
            GdiFlush();
            f.write_all(std::slice::from_raw_parts(self.ptr, n))
        }
    }
}
impl Drop for Canvas {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            DeleteObject(self.bitmap);
            for (_, _, f) in self.fonts.drain(..) {
                DeleteObject(f);
            }
            DeleteDC(self.dc);
        }
    }
}
