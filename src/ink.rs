//! Temporary, non-interactive annotations over the attached foreground window.
//! A lens uses the caller's existing PNG. This module has no capture or input API.

use crate::desktop::Snapshot;
use std::sync::Mutex;

pub type Point = [f32; 2];

#[derive(Clone, Debug)]
pub enum Mark {
    Ring(Point),
    Pencil(Vec<Point>),
    #[cfg(any(test, windows))]
    Rule(Point, Point),
    Arrow(Point, Point),
    Text(Point, String),
    Lens(Point, f32),
    #[cfg(any(test, windows))]
    Detail([f32; 4]),
}

// Only an explicit show can create a layer. A capture holds this gate until it
// is finished. Requests made during capture are discarded, never replayed.
static GATE: Mutex<()> = Mutex::new(());
const BUSY: &str = "Слой подсказок сейчас недоступен.";

pub fn show(shot: &Snapshot, marks: &[Mark], ttl_ms: u64) -> Result<(), String> {
    let _hold = GATE.try_lock().map_err(|_| BUSY)?;
    #[cfg(windows)]
    {
        let generation = native::cancel();
        let frame = layout::Frame::new(shot, marks, ttl_ms)?;
        native::show(frame, generation)
    }
    #[cfg(not(windows))]
    {
        let _ = (shot, marks, ttl_ms);
        Err("Подсказки поверх окна доступны в Windows.".into())
    }
}

/// Asynchronous cancellation for Escape, stop, detach and application shutdown.
pub fn hide() {
    #[cfg(windows)]
    native::cancel();
}

/// Wait for the owner thread to hide and release any visible layer.
pub fn hide_sync() -> Result<(), String> {
    with_hidden(|| Ok(()))
}

/// Place a two-device-pixel rule in a quiet strip near the bottom of an
/// OCR box. A line-height rectangle may already include the row spacing.
/// Never paint a fixed offset into the next row. An arrow or magnifier
/// remains usable even if there is no safe margin for the rule.
#[cfg(any(windows, test))]
pub(crate) fn reader_rule(rgb: &image::RgbImage, [l, t, r, b]: [f32; 4]) -> Option<Mark> {
    let (w, h) = rgb.dimensions();
    if w < 8
        || h < 8
        || l >= r
        || t >= b
        || ![l, t, r, b].into_iter().all(|v| (0.0..=1.).contains(&v))
    {
        return None;
    }
    let x0 = (l * (w - 1) as f32).round() as u32;
    let x1 = (r * (w - 1) as f32).round() as u32;
    if x1.saturating_sub(x0) < 5 {
        return None;
    }
    let top = (t * (h - 1) as f32).round() as u32;
    let bottom = (b * (h - 1) as f32).round() as u32;
    let height = bottom.saturating_sub(top);
    if height < 5 {
        return None;
    }
    let reach = (height / 4).clamp(2, 7);
    let start = bottom.saturating_sub(reach).max(1);
    let end = (bottom + reach).min(h - 3);
    // Test the two painted rows plus a pixel of clearance on each side.
    // Bound the colour range over the whole strip, including thin descenders.
    let score = |y: &u32| {
        let ref_pixel = rgb.get_pixel(x0, *y).0;
        (*y - 1..=*y + 2).all(|row| {
            (x0..=x1).all(|x| {
                let c = rgb.get_pixel(x, row).0;
                (0..3).all(|k| ref_pixel[k].abs_diff(c[k]) <= 16)
            })
        })
    };
    let at = (start..=end)
        .filter(score)
        .min_by_key(|&y| y.abs_diff(bottom))?;
    let y = at as f32 / (h - 1) as f32;
    Some(Mark::Rule([l, y], [r, y]))
}

/// Use around the actual PrintWindow call. Never call show or hide_sync inside.
pub fn with_hidden<T>(capture: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let _hold = GATE.lock().map_err(|_| BUSY)?;
    #[cfg(windows)]
    native::sync()?;
    capture()
}

#[cfg(any(windows, test))]
mod layout {
    use super::*;
    use crate::desktop::{valid_text, Target};
    use base64::{engine::general_purpose::STANDARD, Engine};
    use image::{ImageFormat, RgbImage};
    use std::time::Duration;

    pub struct Frame {
        pub target: Target,
        pub marks: Vec<Mark>,
        pub pixels: Option<RgbImage>,
        pub ttl: Duration,
        pub width: i32,
        pub height: i32,
    }

    fn point(p: Point) -> bool {
        p.into_iter().all(|x| (0.0..=1.0).contains(&x))
    }

    fn image(shot: &Snapshot, w: i32, h: i32) -> Result<RgbImage, String> {
        const BAD: &str = "Лупе нужен снимок выбранного окна.";
        let data = shot
            .pixels
            .as_deref()
            .filter(|s| s.len() <= 10_666_668)
            .ok_or(BAD)?;
        let buf = STANDARD.decode(data).map_err(|_| BAD)?;
        // Bound dimensions before invoking the PNG decoder. Match desktop::capture
        // exactly, including its downscale and integer rounding for large windows.
        let span = w.max(h).max(1700);
        let expected = (
            (1700 * w / span).max(1) as u32,
            (1700 * h / span).max(1) as u32,
        );
        if buf.len() < 33
            || buf.len() > 8_000_000
            || &buf[..16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
            || buf[16..20] != expected.0.to_be_bytes()
            || buf[20..24] != expected.1.to_be_bytes()
            || buf[24..26] != [8, 2]
        {
            return Err(BAD.into());
        }
        let rgb = image::load_from_memory_with_format(&buf, ImageFormat::Png)
            .map_err(|_| BAD)?
            .into_rgb8();
        if rgb.dimensions() != expected {
            return Err(BAD.into());
        }
        Ok(rgb)
    }

    #[derive(Debug, Clone, Copy)]
    pub(super) struct Detail {
        pub dst: [i32; 4],
        pub src: [i32; 4],
        pub zoom: f32,
    }
    // Estimate how much existing content a candidate would hide. The score
    // uses only the same immutable RGB from the selected window. Sampling
    // is capped per box, even on a 16K desktop. Text, tab edges and icons
    // carry high contrast in either direction on both light and dark themes.
    fn occupied(img: &RgbImage, rect: [i32; 4], w: i32, h: i32) -> u64 {
        let [x, y, r, b] = rect;
        let nx = img.width();
        let ny = img.height();
        if nx < 2 || ny < 2 {
            return 0;
        }
        let map = |v: i32, n: u32, d: i32| (v as u32 * n / d as u32).min(n - 1);
        let (x, y) = (map(x, nx, w), map(y, ny, h));
        let (r, b) = (map(r, nx, w), map(b, ny, h));
        let dx = (r - x).div_ceil(84).max(1);
        let dy = (b - y).div_ceil(42).max(1);
        let mut edges = 0;
        let mut sites = 0;
        for j in (y..b).step_by(dy as usize) {
            for i in (x..r).step_by(dx as usize) {
                let p = img.get_pixel(i, j).0;
                let u = img.get_pixel(i + 1, j).0;
                let v = img.get_pixel(i, j + 1).0;
                sites += 1;
                if (0..3).any(|k| p[k].abs_diff(u[k]).max(p[k].abs_diff(v[k])) > 38) {
                    edges += 1;
                }
            }
        }
        100_000 * edges / sites.max(1)
    }

    // Try a full 2x inset, then trade magnification for the *entire*
    // caption. Never place the inset over the rectangle it explains.
    pub(super) fn detail(b: [f32; 4], w: i32, h: i32, dpi: f32) -> Option<Detail> {
        place(b, w, h, dpi, None)
    }

    pub(super) fn place(
        b: [f32; 4],
        w: i32,
        h: i32,
        dpi: f32,
        image: Option<&RgbImage>,
    ) -> Option<Detail> {
        if !(72..=16384).contains(&w)
            || !(72..=16384).contains(&h)
            || !(1.0..=2.5).contains(&dpi)
            || !b.iter().all(|x| (0.0..=1.0).contains(x))
            || b[0] >= b[2]
            || b[1] >= b[3]
        {
            return None;
        }
        let px = |n: f32| (n * dpi).ceil() as i32;
        let at = |p: f32, d: i32| (p * d as f32).round() as i32;
        let gap = px(11.);
        let [l, t, r, b] = [
            (at(b[0], w) - px(6.)).max(0),
            (at(b[1], h) - px(5.)).max(0),
            (at(b[2], w) + px(6.)).min(w),
            (at(b[3], h) + px(5.)).min(h),
        ];
        let src = [l, t, r, b];
        let (sw, sh) = (r - l, b - t);
        let (cx, cy) = ((l + r) / 2, (t + b) / 2);
        if sw <= 0 || sh <= 0 {
            return None;
        }
        for zoom in [2.0_f32, 1.8, 1.6, 1.4, 1.2] {
            let (dw, dh) = (
                (sw as f32 * zoom).ceil() as i32,
                (sh as f32 * zoom).ceil() as i32,
            );
            if dw > px(640.) || dh > px(256.) || dw + 2 * gap > w || dh + 2 * gap > h {
                continue;
            }
            let x = (cx - dw / 2).clamp(gap, w - gap - dw);
            let y = (cy - dh / 2).clamp(gap, h - gap - dh);
            let space = px(20.);
            let mut best = None;
            let mut min = u64::MAX;
            let nearby = [
                (x, b + space),
                (x, t - space - dh),
                (r + space, y),
                (l - space - dw, y),
            ];
            let grid = (0..=6).flat_map(|i| {
                (0..=5).map(move |j| {
                    (
                        gap + (w - 2 * gap - dw) * i / 6,
                        gap + (h - 2 * gap - dh) * j / 5,
                    )
                })
            });
            for (left, top) in nearby.into_iter().chain(grid) {
                let (right, bottom) = (left + dw, top + dh);
                if left < gap
                    || top < gap
                    || right > w - gap
                    || bottom > h - gap
                    || !(bottom + space <= t
                        || b + space <= top
                        || right + space <= l
                        || r + space <= left)
                {
                    continue;
                }
                let candidate = Detail {
                    dst: [left, top, right, bottom],
                    src,
                    zoom,
                };
                let Some(pixels) = image else {
                    return Some(candidate);
                };
                let margin = px(5.);
                let area = [left - margin, top - margin, right + margin, bottom + margin];
                let clutter = occupied(pixels, area, w, h);
                let delta = ((left + dw / 2 - cx).unsigned_abs()
                    + (top + dh / 2 - cy).unsigned_abs()) as u64;
                let cost = clutter + delta * 120 / (w + h) as u64;
                if cost < min {
                    min = cost;
                    best = Some(candidate);
                }
            }
            if best.is_some() {
                return best;
            }
        }
        None
    }

    impl Frame {
        pub fn new(shot: &Snapshot, marks: &[Mark], ttl: u64) -> Result<Self, String> {
            let [l, t, r, b] = shot.win.rect;
            let (w, h) = (r.saturating_sub(l), b.saturating_sub(t));
            if shot.protected
                || shot.focus == "protected"
                || shot.nodes.iter().any(|n| n.sensitive)
                || shot.win.handle == 0
                || shot.win.pid == 0
                || shot.win.pid == std::process::id()
                || !(8..=16384).contains(&w)
                || !(8..=16384).contains(&h)
                || marks.is_empty()
                || marks.len() > 16
            {
                return Err("Проверь выбор окна и доступность подсказки.".into());
            }
            let mut lens = false;
            for mark in marks {
                let valid = match mark {
                    Mark::Ring(p) => point(*p),
                    Mark::Pencil(line) => {
                        (2..=128).contains(&line.len())
                            && line.iter().copied().all(point)
                            && line.windows(2).any(|p| p[0] != p[1])
                    }
                    Mark::Rule(p, q) => point(*p) && point(*q) && p[0] < q[0] && p[1] == q[1],
                    Mark::Arrow(p, q) => point(*p) && point(*q) && p != q,
                    Mark::Text(p, text) => {
                        point(*p)
                            && text.len() <= 288
                            && text.chars().count() <= 72
                            && valid_text(text)
                            && w >= 60
                            && h >= 30
                    }
                    Mark::Detail(bounds) => {
                        let ok = !lens && detail(*bounds, w, h, 1.).is_some();
                        lens = true;
                        ok
                    }
                    Mark::Lens(p, zoom) => {
                        let ok =
                            !lens && point(*p) && (0.5..=4.0).contains(zoom) && w >= 72 && h >= 72;
                        lens = true;
                        ok
                    }
                };
                if !valid {
                    return Err("Неверные параметры подсказки.".into());
                }
            }
            Ok(Self {
                target: shot.win.clone(),
                marks: marks.to_vec(),
                pixels: if lens { Some(image(shot, w, h)?) } else { None },
                ttl: Duration::from_millis(ttl.clamp(200, 4000)),
                width: w,
                height: h,
            })
        }

        // Reserve only the union of the glyph bounds, clipped to the window.
        pub fn crop(&self, dpi: f32) -> Result<[i32; 4], String> {
            let (mut l, mut t, mut r, mut b) = (self.width, self.height, 0, 0);
            let mut extend = |p: Point, dx: i32, dy: i32| {
                let x = (p[0] * (self.width - 1) as f32).round() as i32;
                let y = (p[1] * (self.height - 1) as f32).round() as i32;
                let dx = (dx as f32 * dpi).ceil() as i32;
                let dy = (dy as f32 * dpi).ceil() as i32;
                l = l.min((x - dx).max(0));
                t = t.min((y - dy).max(0));
                r = r.max((x + dx + 1).min(self.width));
                b = b.max((y + dy + 1).min(self.height));
            };
            for mark in &self.marks {
                match mark {
                    Mark::Ring(p) => extend(*p, 25, 25),
                    Mark::Rule(p, q) => {
                        extend(*p, 3, 3);
                        extend(*q, 3, 3);
                    }
                    Mark::Arrow(p, q) => {
                        extend(*p, 18, 18);
                        extend(*q, 18, 18);
                    }
                    Mark::Pencil(path) => {
                        for &p in path {
                            extend(p, 6, 6);
                        }
                    }
                    Mark::Text(p, _) => extend(*p, 332, 72),
                    Mark::Lens(p, _) => extend(*p, 176, 176),
                    Mark::Detail(bounds) => {
                        let Detail {
                            dst: [x, y, u, v], ..
                        } = place(*bounds, self.width, self.height, dpi, self.pixels.as_ref())
                            .ok_or("Недостаточно места, чтобы показать надпись целиком.")?;
                        for (i, j) in [(x, y), (u, v)] {
                            extend(
                                [
                                    i as f32 / (self.width - 1) as f32,
                                    j as f32 / (self.height - 1) as f32,
                                ],
                                8,
                                8,
                            );
                        }
                    }
                }
            }
            if (r - l) * (b - t) > 10_000_000 {
                return Err("Уменьши область подсказки.".into());
            }
            Ok([l, t, r, b])
        }
    }
}

// Test-only access to the exact premultiplied pixels sent to
// UpdateLayeredWindow, excluding the desktop and any unrelated windows.
#[cfg(all(test, windows))]
pub(crate) mod fixture {
    use std::sync::Mutex;
    pub struct Bitmap {
        pub rect: [i32; 4],
        pub argb: Vec<u32>,
    }
    pub static LAYER: Mutex<Option<Bitmap>> = Mutex::new(None);
}

#[cfg(windows)]
mod native {
    use super::{layout::Frame, Mark, Point, BUSY};
    use crate::desktop::{self, Target};
    use std::{
        mem::size_of,
        sync::{
            atomic::{AtomicU64, Ordering::SeqCst},
            mpsc::{self, Receiver, RecvTimeoutError, Sender},
            OnceLock,
        },
        thread,
        time::{Duration, Instant},
    };
    use windows::{
        core::{w, PCWSTR},
        Win32::{
            Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM},
            Graphics::{Dwm::DwmFlush, Gdi::*},
            System::LibraryLoader::GetModuleHandleW,
            UI::{HiDpi::*, WindowsAndMessaging::*},
        },
    };

    static GENERATION: AtomicU64 = AtomicU64::new(0);
    static OWNER: OnceLock<Result<Sender<Job>, String>> = OnceLock::new();
    type Ack = Sender<Result<(), String>>;
    enum Job {
        Show(Box<Frame>, u64, Ack),
        Clear(Ack),
    }

    pub fn cancel() -> u64 {
        GENERATION.fetch_add(1, SeqCst).wrapping_add(1)
    }

    fn submit(tx: &Sender<Job>, job: impl FnOnce(Ack) -> Job) -> Result<(), String> {
        let (ack, rx) = mpsc::channel();
        tx.send(job(ack)).map_err(|_| BUSY)?;
        rx.recv_timeout(Duration::from_secs(2)).map_err(|_| {
            cancel();
            BUSY
        })?
    }

    pub fn show(frame: Frame, generation: u64) -> Result<(), String> {
        let tx = OWNER
            .get_or_init(|| {
                let (tx, rx) = mpsc::channel();
                thread::Builder::new()
                    .name("Shiro ink".into())
                    .spawn(move || run(rx))
                    .map_err(|_| BUSY)?;
                Ok(tx)
            })
            .as_ref()
            .map_err(Clone::clone)?;
        submit(tx, |ack| Job::Show(Box::new(frame), generation, ack))
    }

    pub fn sync() -> Result<(), String> {
        cancel();
        if let Some(Ok(tx)) = OWNER.get() {
            submit(tx, Job::Clear)?;
        }
        Ok(())
    }

    struct Visible {
        window: Layer,
        target: Target,
        generation: u64,
        end: Instant,
    }
    impl Visible {
        fn valid(&self) -> bool {
            self.generation == GENERATION.load(SeqCst)
                && Instant::now() < self.end
                && selected(&self.target)
                && unsafe { IsWindowVisible(self.window.0).as_bool() }
        }
    }

    fn selected(t: &Target) -> bool {
        // Never open a handle to a different foreground application.
        let h = HWND(t.handle as _);
        unsafe {
            if GetForegroundWindow() != h || IsIconic(h).as_bool() || !IsWindowVisible(h).as_bool()
            {
                return false;
            }
            let mut pid = 0;
            let mut rect = RECT::default();
            let mut affinity = 0;
            GetWindowThreadProcessId(h, Some(&mut pid));
            if pid != t.pid
                || GetWindowRect(h, &mut rect).is_err()
                || [rect.left, rect.top, rect.right, rect.bottom] != t.rect
                || (GetWindowDisplayAffinity(h, &mut affinity).is_ok() && affinity != 0)
            {
                return false;
            }
            let mut title = [0u16; 320];
            let n = GetWindowTextW(h, &mut title).max(0) as usize;
            String::from_utf16_lossy(&title[..n]) == t.title
        }
    }

    // The owner sleeps indefinitely with no window or image when hidden.
    fn run(rx: Receiver<Job>) {
        unsafe {
            let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
        let mut live: Option<Visible> = None;
        loop {
            if let Some(layer) = &live {
                let mut msg = MSG::default();
                for _ in 0..32 {
                    unsafe {
                        if !PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                            break;
                        }
                        let _ = DispatchMessageW(&msg);
                    }
                }
                if !layer.valid() {
                    live = None;
                }
            }
            let job = if let Some(layer) = &live {
                let span = layer
                    .end
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(16));
                match rx.recv_timeout(span) {
                    Ok(job) => job,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            } else {
                let Ok(job) = rx.recv() else {
                    return;
                };
                job
            };
            live = None;
            match job {
                Job::Clear(ack) => {
                    let _ = ack.send(Ok(()));
                }
                Job::Show(frame, generation, ack) => match paint(*frame, generation) {
                    Ok(layer) => {
                        live = Some(layer);
                        if ack.send(Ok(())).is_err() {
                            live = None;
                        }
                    }
                    Err(e) => {
                        let _ = ack.send(Err(e));
                    }
                },
            }
        }
    }

    const CLASS: PCWSTR = w!("ShiroInkV1");
    unsafe extern "system" fn procedure(h: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        match msg {
            WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
            _ => DefWindowProcW(h, msg, w, l),
        }
    }

    struct Layer(HWND);
    impl Layer {
        unsafe fn new() -> Result<Self, String> {
            static REGISTERED: OnceLock<bool> = OnceLock::new();
            let instance: HINSTANCE = GetModuleHandleW(None).map_err(|_| BUSY)?.into();
            if !*REGISTERED.get_or_init(|| {
                RegisterClassW(&WNDCLASSW {
                    lpfnWndProc: Some(procedure),
                    hInstance: instance,
                    lpszClassName: CLASS,
                    ..Default::default()
                }) != 0
            }) {
                return Err(BUSY.into());
            }
            let h = CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT,
                CLASS,
                w!(""),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(instance),
                None,
            )
            .map_err(|_| BUSY)?;
            // Supplementary when supported. PrintWindow targets only the other
            // HWND and with_hidden() releases the layer before every capture.
            let _ = SetWindowDisplayAffinity(h, WDA_EXCLUDEFROMCAPTURE);
            Ok(Self(h))
        }
    }
    impl Drop for Layer {
        fn drop(&mut self) {
            unsafe {
                let _ = ShowWindow(self.0, SW_HIDE);
                let _ = DestroyWindow(self.0);
                let _ = GdiFlush();
                let _ = DwmFlush();
            }
        }
    }

    fn paint(frame: Frame, generation: u64) -> Result<Visible, String> {
        let target = &frame.target;
        const STALE: &str = "Нужна свежая подсказка для выбранного активного окна.";
        let current = || generation == GENERATION.load(SeqCst) && selected(target);
        if !current() || desktop::foreground().as_ref() != Ok(target) {
            return Err(STALE.into());
        }
        unsafe {
            let dpi = (GetDpiForWindow(HWND(target.handle as _)) as f32 / 96.0).clamp(1.0, 2.5);
            let [l, t, r, b] = frame.crop(dpi)?;
            let dst = POINT {
                x: target.rect[0] + l,
                y: target.rect[1] + t,
            };
            let size = SIZE {
                cx: r - l,
                cy: b - t,
            };
            let mut bitmap = Canvas::new(size, dpi)?;
            bitmap.render(&frame, l, t)?;
            if !current() {
                return Err(STALE.into());
            }
            let layer = Layer::new()?;
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
                BlendFlags: 0,
            };
            UpdateLayeredWindow(
                layer.0,
                None,
                Some(&dst),
                Some(&size),
                Some(bitmap.dc),
                Some(&POINT::default()),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            )
            .map_err(|_| BUSY)?;
            if !current() {
                return Err(STALE.into());
            }
            SetWindowPos(
                layer.0,
                Some(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            )
            .map_err(|_| BUSY)?;
            if !current() {
                return Err(STALE.into());
            }
            #[cfg(test)]
            if target.class == "ShiroTransferTest"
                && target.title == "Shiro route test"
                && std::env::var("SHIRO_TRANSFER_LAB").as_deref() == Ok("1")
            {
                let buf = std::slice::from_raw_parts(bitmap.bits, (bitmap.w * bitmap.h) as usize);
                let argb = buf
                    .chunks_exact(bitmap.w as usize)
                    .take(size.cy as usize)
                    .flat_map(|row| row[..size.cx as usize].iter().copied())
                    .collect();
                *super::fixture::LAYER.lock().unwrap() = Some(super::fixture::Bitmap {
                    rect: [l, t, r, b],
                    argb,
                });
            }
            Ok(Visible {
                window: layer,
                target: frame.target,
                generation,
                end: Instant::now() + frame.ttl,
            })
        }
    }

    // COLORREF is 0x00BBGGRR. Every stroke has a contrasting edge so it
    // stays visible over both a light document and a dark application.
    const EDGE: COLORREF = COLORREF(0x302119);
    const MINT: COLORREF = COLORREF(0xbbe74e);
    const GOLD: COLORREF = COLORREF(0x77d6ff);
    const WHITE: COLORREF = COLORREF(0xf7fbfc);

    // Restore the previous pen, brush or font before deleting our GDI object.
    struct Selected(HDC, HGDIOBJ, HGDIOBJ, bool);
    impl Selected {
        unsafe fn new(dc: HDC, obj: HGDIOBJ, owned: bool) -> Result<Self, String> {
            if obj.is_invalid() {
                return Err(BUSY.into());
            }
            let old = SelectObject(dc, obj);
            if old.is_invalid() {
                if owned {
                    let _ = DeleteObject(obj);
                }
                return Err(BUSY.into());
            }
            Ok(Self(dc, old, obj, owned))
        }
    }
    impl Drop for Selected {
        fn drop(&mut self) {
            unsafe {
                let _ = SelectObject(self.0, self.1);
                if self.3 {
                    let _ = DeleteObject(self.2);
                }
            }
        }
    }

    struct Canvas {
        dc: HDC,
        bitmap: HBITMAP,
        old: HGDIOBJ,
        bits: *mut u32,
        w: i32,
        h: i32,
        sample: i32,
        unit: f32,
    }
    impl Drop for Canvas {
        fn drop(&mut self) {
            unsafe {
                let _ = SelectObject(self.dc, self.old);
                let _ = DeleteObject(self.bitmap.into());
                let _ = DeleteDC(self.dc);
            }
        }
    }

    impl Canvas {
        unsafe fn new(size: SIZE, dpi: f32) -> Result<Self, String> {
            // Small marks get 2x edge smoothing. A long line crossing a large
            // window never allocates more than one 10 MP, 32-bit bitmap.
            let sample = if size.cx * size.cy <= 1_000_000 { 2 } else { 1 };
            let (w, h) = (size.cx * sample, size.cy * sample);
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return Err(BUSY.into());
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
            let mut ptr = std::ptr::null_mut();
            let Ok(bitmap) = CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut ptr, None, 0)
            else {
                let _ = DeleteDC(dc);
                return Err(BUSY.into());
            };
            let bits = ptr.cast::<u32>();
            let old = SelectObject(dc, bitmap.into());
            let canvas = Self {
                dc,
                bitmap,
                old,
                bits,
                w,
                h,
                sample,
                unit: dpi * sample as f32,
            };
            if bits.is_null() || old.is_invalid() {
                return Err(BUSY.into());
            }
            bits.write_bytes(0, (w * h) as usize);
            Ok(canvas)
        }

        fn px(&self, n: i32) -> i32 {
            (n as f32 * self.unit).round() as i32
        }

        unsafe fn pen(&self, width: i32, color: COLORREF) -> Result<Selected, String> {
            Selected::new(
                self.dc,
                CreatePen(PS_SOLID, self.px(width), color).into(),
                true,
            )
        }

        unsafe fn circle(&self, p: POINT, r: i32, color: COLORREF) -> Result<(), String> {
            let _brush = Selected::new(self.dc, GetStockObject(NULL_BRUSH), false)?;
            for (thick, ink) in [(7, EDGE), (3, color)] {
                let _pen = self.pen(thick, ink)?;
                if !Ellipse(self.dc, p.x - r, p.y - r, p.x + r, p.y + r).as_bool() {
                    return Err(BUSY.into());
                }
            }
            Ok(())
        }

        unsafe fn path(&self, line: &[POINT], ink: COLORREF) -> Result<(), String> {
            for (thick, color) in [(7, EDGE), (3, ink)] {
                let _pen = self.pen(thick, color)?;
                if !Polyline(self.dc, line).as_bool() {
                    return Err(BUSY.into());
                }
            }
            Ok(())
        }

        unsafe fn arrow(&self, a: POINT, b: POINT) -> Result<(), String> {
            let (x, y) = ((b.x - a.x) as f32, (b.y - a.y) as f32);
            let d = x.hypot(y);
            if d < self.px(5) as f32 {
                return self.circle(b, self.px(9), GOLD);
            }
            let length = (self.px(14) as f32).min(d * 0.56);
            let wing = |sign: f32| POINT {
                x: b.x - ((x + sign * y * 0.6) * length / d).round() as i32,
                y: b.y - ((y - sign * x * 0.6) * length / d).round() as i32,
            };
            self.path(&[a, b, wing(1.), b, wing(-1.)], GOLD)?;
            self.circle(a, self.px(5), GOLD)
        }

        unsafe fn label(&self, p: POINT, text: &str) -> Result<(), String> {
            let mut text: Vec<_> = text.encode_utf16().collect();
            let height = self.px(34).min(self.h);
            let font = CreateFontW(
                -self.px(16).min(height * 2 / 3),
                0,
                0,
                0,
                FW_SEMIBOLD.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                DEFAULT_PITCH.0 as u32,
                w!("Segoe UI"),
            );
            let _font = Selected::new(self.dc, font.into(), true)?;
            let mut size = SIZE::default();
            if !GetTextExtentPoint32W(self.dc, &text, &mut size).as_bool() {
                return Err(BUSY.into());
            }
            let pad = self.px(12).min(self.w / 6);
            let width = (size.cx + 2 * pad).min(self.px(318)).min(self.w);
            let left = (p.x - width / 2).clamp(0, self.w - width);
            let above = p.y - height - self.px(23);
            let top =
                (if above >= 0 { above } else { p.y + self.px(23) }).clamp(0, self.h - height);
            let _brush = Selected::new(self.dc, CreateSolidBrush(EDGE).into(), true)?;
            let _pen = self.pen(1, MINT)?;
            if !RoundRect(
                self.dc,
                left,
                top,
                left + width,
                top + height,
                self.px(17),
                self.px(17),
            )
            .as_bool()
            {
                return Err(BUSY.into());
            }
            SetBkMode(self.dc, TRANSPARENT);
            SetTextColor(self.dc, WHITE);
            let mut rect = RECT {
                left: left + pad,
                top,
                right: left + width - pad,
                bottom: top + height,
            };
            let opts = DT_NOPREFIX | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_CENTER;
            if DrawTextW(self.dc, &mut text, &mut rect, opts) == 0 {
                return Err(BUSY.into());
            }
            Ok(())
        }

        unsafe fn detail(
            &mut self,
            bounds: [f32; 4],
            frame: &Frame,
            left: i32,
            top: i32,
        ) -> Result<(), String> {
            let image = frame.pixels.as_ref().ok_or(BUSY)?;
            let zoom = super::layout::place(
                bounds,
                frame.width,
                frame.height,
                self.unit / self.sample as f32,
                Some(image),
            )
            .ok_or(BUSY)?;
            let [l, t, r, b] = zoom.dst;
            let [sx, sy, ex, ey] = zoom.src;
            let x0 = (l - left) * self.sample;
            let y0 = (t - top) * self.sample;
            let x1 = (r - left) * self.sample;
            let y1 = (b - top) * self.sample;
            if x0 < 0 || y0 < 0 || x1 >= self.w || y1 >= self.h || !GdiFlush().as_bool() {
                return Err(BUSY.into());
            }
            let step = 1. / (zoom.zoom * self.sample as f32);
            let (iw, ih) = (image.width(), image.height());
            let dst = std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize);
            for y in y0..y1 {
                let v = (sy as f32 + (y - y0) as f32 * step).min((ey - 1) as f32);
                let v = ((v * ih as f32 / frame.height as f32) as u32).min(ih - 1);
                for x in x0..x1 {
                    let u = (sx as f32 + (x - x0) as f32 * step).min((ex - 1) as f32);
                    let u = ((u * iw as f32 / frame.width as f32) as u32).min(iw - 1);
                    let [red, green, blue] = image.get_pixel(u, v).0;
                    dst[(y * self.w + x) as usize] = u32::from_le_bytes([blue, green, red, 255]);
                }
            }
            let corners =
                [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)].map(|(x, y)| POINT { x, y });
            self.path(&corners, MINT)
        }

        unsafe fn lens(
            &mut self,
            p: POINT,
            source: Point,
            zoom: f32,
            frame: &Frame,
        ) -> Result<(), String> {
            let image = frame.pixels.as_ref().ok_or(BUSY)?;
            let radius = self.px(68).min((self.w.min(self.h) - self.px(12)) / 2);
            let inset = radius + self.px(5);
            let offset = radius + self.px(24);
            let cx = (if p.x + offset + inset <= self.w {
                p.x + offset
            } else {
                p.x - offset
            })
            .clamp(inset, self.w - inset);
            let cy = (p.y - offset / 2).clamp(inset, self.h - inset);
            let (iw, ih) = (image.width() as f32, image.height() as f32);
            let step = 1.0 / (self.sample as f32 * zoom);
            let size = (self.w * self.h) as usize;
            if !GdiFlush().as_bool() {
                return Err(BUSY.into());
            }
            let dst = std::slice::from_raw_parts_mut(self.bits, size);
            for y in -radius..=radius {
                let v = (source[1] * (ih - 1.) + y as f32 * step * ih / frame.height as f32).round()
                    as i32;
                for x in -radius..=radius {
                    if x * x + y * y > radius * radius {
                        continue;
                    }
                    let u = (source[0] * (iw - 1.) + x as f32 * step * iw / frame.width as f32)
                        .round() as i32;
                    let rgb = if (0..image.width() as i32).contains(&u)
                        && (0..image.height() as i32).contains(&v)
                    {
                        let [r, g, b] = image.get_pixel(u as u32, v as u32).0;
                        u32::from_le_bytes([b, g, r, 255])
                    } else {
                        0xff192130
                    };
                    dst[((cy + y) * self.w + cx + x) as usize] = rgb;
                }
            }
            self.circle(POINT { x: cx, y: cy }, radius, MINT)?;
            self.circle(p, self.px(11), MINT)
        }

        unsafe fn render(&mut self, frame: &Frame, left: i32, top: i32) -> Result<(), String> {
            let sample = self.sample;
            let point = |p: Point| POINT {
                x: ((p[0] * (frame.width - 1) as f32).round() as i32 - left) * sample,
                y: ((p[1] * (frame.height - 1) as f32).round() as i32 - top) * sample,
            };
            for mark in &frame.marks {
                match mark {
                    Mark::Ring(p) => self.circle(point(*p), self.px(18), MINT)?,
                    Mark::Pencil(line) => {
                        self.path(&line.iter().copied().map(point).collect::<Vec<_>>(), MINT)?
                    }
                    Mark::Rule(a, b) => {
                        let (p, q) = (point(*a), point(*b));
                        if p.x < 0
                            || p.y < 0
                            || q.x + sample > self.w
                            || p.y + 2 * sample > self.h
                            || !GdiFlush().as_bool()
                        {
                            return Err(BUSY.into());
                        }
                        // Already in device space. Keep exactly two physical rows
                        // even for 200% DPI and supersampled overlays.
                        let pixels =
                            std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize);
                        for y in p.y..p.y + 2 * sample {
                            let at = y * self.w;
                            let ink = if y - p.y < sample {
                                0xff4ee7bb
                            } else {
                                0xff193544
                            };
                            pixels[(at + p.x) as usize..(at + q.x + sample) as usize].fill(ink);
                        }
                    }
                    Mark::Arrow(a, b) => self.arrow(point(*a), point(*b))?,
                    Mark::Text(p, s) => self.label(point(*p), s)?,
                    Mark::Lens(p, zoom) => self.lens(point(*p), *p, *zoom, frame)?,
                    Mark::Detail(bounds) => self.detail(*bounds, frame, left, top)?,
                }
            }
            if !GdiFlush().as_bool() {
                return Err(BUSY.into());
            }
            // GDI does not set alpha. Unpainted pixels are zero. Lens pixels
            // have explicit alpha including for pure black. Average premultiplied
            // BGRA into the upper-left part of the DIB, keeping its native stride.
            let buf = std::slice::from_raw_parts_mut(self.bits, (self.w * self.h) as usize);
            if sample == 1 {
                for p in buf {
                    if *p != 0 {
                        *p |= 0xff000000;
                    }
                }
            } else {
                let w = self.w as usize;
                for row in 0..self.h as usize / 2 {
                    for col in 0..w / 2 {
                        let dst = row * w + col;
                        let i = dst * 2;
                        let (mut rb, mut ga) = (0, 0);
                        for j in [i, i + 1, i + w, i + w + 1] {
                            let p = buf[j];
                            if p != 0 {
                                rb += p & 0x00ff00ff;
                                ga += 0x00ff0000 | ((p >> 8) & 0xff);
                            }
                        }
                        buf[dst] = ((rb >> 2) & 0x00ff00ff) | (((ga >> 2) & 0x00ff00ff) << 8);
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn raster_keeps_opaque_black_and_transparent_corners() {
        let mut shot = super::tests::shot();
        shot.pixels = Some(super::tests::picture(512, 320));
        let marks = [
            Mark::Lens([0.5, 0.5], 2.0),
            Mark::Text([0.25, 0.40], "Пример".into()),
            Mark::Arrow([0.13, 0.81], [0.45, 0.56]),
        ];
        let frame = Frame::new(&shot, &marks, 500).unwrap();
        let size = SIZE { cx: 512, cy: 320 };
        unsafe {
            let mut canvas = Canvas::new(size, 1.0).unwrap();
            canvas.render(&frame, 0, 0).unwrap();
            let pixels = std::slice::from_raw_parts(canvas.bits, (canvas.w * canvas.h) as usize);
            let visible: Vec<_> = pixels
                .chunks_exact(canvas.w as usize)
                .take(size.cy as usize)
                .flat_map(|line| &line[..size.cx as usize])
                .copied()
                .collect();
            assert_eq!(visible[0], 0);
            assert!(visible.contains(&0xff000000));
            assert!(visible.contains(&0xff4ee7bb));
            assert!(visible.contains(&0xffffd677));
            assert!(visible.iter().any(|p| (1..255).contains(&(p >> 24))));
            for p in visible {
                let [b, g, r, a] = p.to_le_bytes();
                assert!(r <= a && g <= a && b <= a, "non-premultiplied color");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{layout::Frame, *};
    use crate::desktop::Target;
    use base64::{engine::general_purpose::STANDARD, Engine};
    use image::{ImageFormat, Rgb, RgbImage};
    use std::{io::Cursor, time::Duration};

    #[test]
    fn compact_document_rows_leave_the_next_text_visible() {
        for shade in [0u8, 255] {
            let mut image = RgbImage::from_pixel(110, 88, Rgb([shade; 3]));
            for start in [3, 24, 45, 66] {
                for y in start..start + 17 {
                    for x in (10..70).step_by(3) {
                        image.put_pixel(x, y, Rgb([255 - shade; 3]));
                    }
                }
            }
            // Visible quiet region 41..=44. The previous +11 offset hit row 3.
            for bottom in 41..=45 {
                let area = [0.07, 22. / 87., 0.7, bottom as f32 / 87.];
                let Some(Mark::Rule(p, q)) = reader_rule(&image, area) else {
                    panic!("missing rule")
                };
                assert_eq!(p[1], q[1]);
                assert_eq!((p[1] * 87.).round(), 42.);
                Frame::new(&shot(), &[Mark::Rule(p, q)], 500).unwrap();
            }
            image.put_pixel(20, 43, Rgb([255 - shade; 3]));
            assert!(reader_rule(&image, [0.07, 22. / 87., 0.7, 43. / 87.]).is_none());
            assert!(reader_rule(&image, [f32::NAN, 0., 1., 1.]).is_none());
            assert!(reader_rule(&image, [0., 0., 0., 1.]).is_none());
        }
    }

    #[test]
    fn avoid_other_text_on_both_themes() {
        let target = [458. / 690., 134. / 430., 561. / 690., 160. / 430.];
        for shade in [0u8, 255] {
            let mut frame = RgbImage::from_pixel(690, 430, Rgb([shade; 3]));
            for (x, y) in [(450, 220), (450, 310), (135, 130), (135, 220), (135, 310)] {
                for j in y..y + 27 {
                    for i in x..x + 125 {
                        if (i + j) % 6 < 3 {
                            frame.put_pixel(i, j, Rgb([255 - shade; 3]));
                        }
                    }
                }
            }
            let mask = layout::place(target, 690, 430, 1., Some(&frame)).unwrap();
            let [x, y, r, b] = mask.dst;
            for j in y..b {
                for i in x..r {
                    assert_eq!(frame.get_pixel(i as u32, j as u32).0, [shade; 3]);
                }
            }
            assert_eq!(mask.zoom, 2.);
        }
    }

    #[test]
    fn label_detail_contains_both_edges_without_hiding_the_source() {
        for dpi in [1., 1.25, 1.5, 2., 2.5] {
            for l in [0., 0.08, 0.4, 0.66, 0.82] {
                for t in [0., 0.06, 0.43, 0.84, 0.9] {
                    let q = [l, t, l + 0.16, t + 0.072];
                    let region = layout::detail(q, 690, 430, dpi).unwrap();
                    let [x, y, u, v] = region.dst;
                    let [a, b, c, d] = region.src;
                    assert!(a <= (l * 690.).round() as i32 && c >= (q[2] * 690.).round() as i32);
                    assert!(b <= (t * 430.).round() as i32 && d >= (q[3] * 430.).round() as i32);
                    assert!(x > 0 && y > 0 && u < 690 && v < 430);
                    assert!(u < a || x > c || y > d || v < b);
                    assert!((u - x) as f32 >= (c - a) as f32 * region.zoom);
                    assert!((v - y) as f32 >= (d - b) as f32 * region.zoom);
                }
            }
        }
        assert!(layout::detail([0., 0., 1., 1.], 690, 430, 1.).is_none());
        assert!(layout::detail([0., 0., 0.2, f32::NAN], 690, 430, 1.).is_none());
        let mut shot = shot();
        shot.pixels = Some(picture(512, 320));
        let mark = Mark::Detail([0.56, 0.3, 0.72, 0.37]);
        assert!(Frame::new(&shot, std::slice::from_ref(&mark), 1400)
            .unwrap()
            .crop(1.5)
            .is_ok());
        assert!(Frame::new(&shot, &[mark, Mark::Lens([0.3, 0.4], 2.)], 1000).is_err());
    }

    pub(super) fn shot() -> Snapshot {
        Snapshot {
            field_checked: false,
            editor: None,
            win: Target {
                handle: 1,
                pid: std::process::id().saturating_add(1),
                rect: [-512, 24, 0, 344],
                title: "test".into(),
                app: "test".into(),
                class: "test".into(),
            },
            focus: "none".into(),
            protected: false,
            pixels: None,
            nodes: vec![],
            via: "fixture".into(),
        }
    }

    pub(super) fn picture(w: u32, h: u32) -> String {
        let mut png = Cursor::new(Vec::new());
        RgbImage::from_fn(w, h, |x, y| {
            if x < w / 2 {
                Rgb([0, 0, 0])
            } else {
                Rgb([61, y as u8, 236])
            }
        })
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
        STANDARD.encode(png.into_inner())
    }

    #[test]
    fn ttl_crop_and_window_edges() {
        let s = shot();
        let small = Frame::new(&s, &[Mark::Ring([0., 0.])], 0).unwrap();
        assert_eq!(small.ttl, Duration::from_millis(200));
        assert_eq!(small.crop(1.).unwrap(), [0, 0, 26, 26]);
        let composite = Frame::new(
            &s,
            &[
                Mark::Pencil(vec![[0., 1.], [0.25, 0.5], [1., 0.]]),
                Mark::Text([1., 1.], "Здесь".into()),
                Mark::Arrow([0., 1.], [0., 0.]),
            ],
            u64::MAX,
        )
        .unwrap();
        assert_eq!(composite.ttl, Duration::from_secs(4));
        assert_eq!(composite.crop(2.).unwrap(), [0, 0, 512, 320]);
        assert!(composite.pixels.is_none());
    }

    #[test]
    fn reject_bad_geometry_and_protected_snapshots() {
        let mut s = shot();
        let p = [0.5, 0.5];
        for invalid in [
            Mark::Ring([f32::NAN, 0.]),
            Mark::Ring([f32::INFINITY, 0.]),
            Mark::Arrow(p, p),
            Mark::Text([-0.1, 0.], "A".into()),
            Mark::Text(p, "".into()),
            Mark::Text(p, "\n".into()),
            Mark::Text(p, "a\u{202e}b".into()),
            Mark::Text(p, "x".repeat(73)),
            Mark::Pencil(vec![p]),
            Mark::Pencil(vec![p, p]),
            Mark::Pencil(vec![p; 129]),
            Mark::Lens(p, f32::NAN),
            Mark::Lens(p, 0.49),
            Mark::Lens(p, 4.01),
        ] {
            assert!(Frame::new(&s, &[invalid], 1000).is_err());
        }
        assert!(Frame::new(&s, &[], 1000).is_err());
        assert!(Frame::new(&s, &vec![Mark::Ring(p); 17], 1000).is_err());
        s.protected = true;
        assert!(Frame::new(&s, &[Mark::Ring(p)], 500).is_err());
        s.protected = false;
        s.focus = "protected".into();
        assert!(Frame::new(&s, &[Mark::Ring(p)], 500).is_err());
        s.focus.clear();
        s.win.rect = [i32::MIN, 0, i32::MAX, 1234];
        assert!(Frame::new(&s, &[Mark::Ring(p)], 500).is_err());
        s.win.rect = [0, 0, 16000, 16000];
        let span = Frame::new(&s, &[Mark::Arrow([0., 0.], [1., 1.])], 500).unwrap();
        assert!(span.crop(1.).is_err());
    }

    #[test]
    fn only_a_lens_decodes_a_matching_supplied_frame() {
        let mut s = shot();
        let ring = [Mark::Ring([0., 0.])];
        let lens = [Mark::Lens([0., 0.], 2.)];
        assert!(Frame::new(&s, &lens, 500).is_err());
        for invalid in ["not a png".to_string(), picture(511, 320)] {
            s.pixels = Some(invalid);
            assert!(Frame::new(&s, &ring, 500).unwrap().pixels.is_none());
            assert!(Frame::new(&s, &lens, 500).is_err());
        }
        s.pixels = Some(picture(512, 320));
        for zoom in [0.5, 2.0, 4.0] {
            let frame = Frame::new(&s, &[Mark::Lens([1., 0.], zoom)], 500).unwrap();
            assert_eq!(frame.pixels.unwrap().dimensions(), (512, 320));
        }
        assert!(Frame::new(&s, &[lens[0].clone(), lens[0].clone()], 500).is_err());
        s.win.rect = [0, 0, 3400, 640];
        s.pixels = Some(picture(1700, 320));
        assert!(Frame::new(&s, &lens, 500).is_ok());
    }

    #[test]
    fn capture_guard_releases_on_failure_and_drops_concurrent_shows() {
        let failure = with_hidden(|| {
            assert!(GATE.try_lock().is_err());
            Err::<(), _>("Нет кадра.".to_string())
        });
        assert_eq!(failure.unwrap_err(), "Нет кадра.");
        assert_eq!(with_hidden(|| Ok(19)).unwrap(), 19);
        hide();
        hide_sync().unwrap();
    }
}

#[cfg(all(test, windows))]
#[path = "../tests/ink/window.rs"]
mod window;
