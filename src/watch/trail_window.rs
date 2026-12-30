//! Self-contained, one-shot Windows practice. The renderer and referee know
//! the answer. The controller receives a private GDI frame and no answer.
//! All events stay in this process's own, fixed-size, foreground popup.
use super::{exemplar::Example, trail::*};
use std::{
    cell::RefCell,
    mem::size_of,
    time::{Duration, Instant},
};
use windows::{
    core::w,
    Win32::{
        Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
        Graphics::Gdi::*,
        System::LibraryLoader::GetModuleHandleW,
        UI::{HiDpi::*, Input::KeyboardAndMouse::*, WindowsAndMessaging::*},
    },
};

const TITLE: u32 = 0x392516;
const TEAL: u32 = 0x6b5b08;
const GRAY: u32 = 0x7d6c5b;
const LIGHT: u32 = 0xf5f8f7;
const MINT: u32 = 0xd5ea7a;
const WHITE: u32 = 0xffffff;
const STOP: u32 = 0x37359f;
const LABELS: [&str; 4] = ["F2  Поиск", "F3  Пусто", "F4  Две цели", "F5  Сдвиг"];
const MODES: [Kind; 4] = [Kind::Find, Kind::Missing, Kind::Twins, Kind::Stale];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Ready,
    Search,
    Moved,
    Found,
    Absent,
    Uncertain,
    Miss,
    Stopped,
}
impl State {
    fn busy(self) -> bool {
        matches!(self, Self::Search | Self::Moved)
    }
    fn note(self) -> &'static str {
        match self {
            Self::Ready => "Найду точную копию и нажму один раз. Если их две, остановлюсь.",
            Self::Search => "Сравниваю образец с каждой карточкой. F9 остановит поиск.",
            Self::Moved => "Карточки сдвинулись. Отменила нажатие и проверю ещё раз.",
            Self::Found => "Нажала на нужную карточку. Окно подтвердило попадание.",
            Self::Absent => "Проверила все страницы. Точной копии нет, нажимать не буду.",
            Self::Uncertain => "Однозначного совпадения нет. Остановилась без нажатия.",
            Self::Miss => "Не попала в цель. Повторно нажимать не буду.",
            Self::Stopped => "Остановилась. Для новой попытки нажми Enter.",
        }
    }
}
struct Game {
    puzzle: Puzzle,
    page: usize,
    shift: bool,
    state: State,
    mark: Option<[usize; 4]>,
    clicks: u32,
    wheels: u32,
    time_us: u64,
    checks: u32,
}
impl Game {
    fn new(puzzle: Puzzle) -> Self {
        Self {
            puzzle,
            page: 0,
            shift: false,
            state: State::Ready,
            mark: None,
            clicks: 0,
            wheels: 0,
            time_us: 0,
            checks: 0,
        }
    }
    fn received(&mut self, x: usize, y: usize) {
        self.clicks += 1;
        let slot = selected(x, y);
        self.mark = slot.map(area);
        self.state = if matches!(self.puzzle.kind, Kind::Find | Kind::Stale)
            && self.page == self.puzzle.page()
            && slot == Some(self.puzzle.seat(self.shift))
        {
            State::Found
        } else {
            State::Miss
        };
    }
    fn interfere(&mut self) {
        if self.puzzle.kind == Kind::Stale && !self.shift {
            self.shift = true;
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Await {
    Wheel,
    Click,
}
struct Driver {
    own: HWND,
    game: Game,
    example: Option<Example>,
    due: Instant,
    waiting: Option<Await>,
    rapid: bool,
    position: Option<POINT>,
    invalidated: bool,
}
impl Driver {
    fn reset(&mut self, p: Puzzle) {
        self.game = Game::new(p);
        self.example = None;
        self.position = None;
        self.waiting = None;
        self.invalidated = false;
    }
    fn start(&mut self) {
        self.reset(self.game.puzzle);
        self.game.state = State::Search;
        self.defer();
    }
    fn defer(&mut self) {
        let ms = if self.rapid {
            50
        } else if self.game.state == State::Moved {
            640
        } else {
            185
        };
        self.due = Instant::now() + Duration::from_millis(ms);
    }
    fn halt(&mut self, why: State) {
        self.game.state = why;
        self.waiting = None;
        self.example = None;
        self.position = None;
    }
    // The input is an actual RGB frame. Page number is bounded by the
    // number of received wheel messages, never read from the puzzle key.
    fn decide(&mut self, rgb: &[u8]) -> Option<Step> {
        if self.example.is_none() {
            self.example = demonstrate(rgb);
        }
        let example = self.example.as_ref()?;
        let start = Instant::now();
        let action = step(example, rgb);
        self.game.time_us = start.elapsed().as_micros() as u64;
        self.game.checks += 1;
        match action {
            Step::Next if self.game.wheels as usize + 1 >= STEPS => {
                self.halt(State::Absent);
                None
            }
            Step::Stop => {
                self.halt(State::Uncertain);
                None
            }
            _ => Some(action),
        }
    }
}
thread_local! {static TASK: RefCell<Option<Driver>> = const { RefCell::new(None) };}
fn with<R>(f: impl FnOnce(&mut Driver) -> R) -> Option<R> {
    TASK.with(|c| c.try_borrow_mut().ok()?.as_mut().map(f))
}
fn seed(kind: Kind) -> Puzzle {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    Puzzle {
        kind,
        seed: now.as_nanos() as u32,
    }
}
fn info() -> BITMAPINFO {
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
fn rect(l: i32, t: i32, r: i32, b: i32) -> RECT {
    RECT {
        left: l,
        top: t,
        right: r,
        bottom: b,
    }
}
unsafe fn fill(dc: HDC, a: RECT, col: u32) {
    let brush = CreateSolidBrush(COLORREF(col));
    FillRect(dc, &a, brush);
    let _ = DeleteObject(brush.into());
}
unsafe fn text(
    dc: HDC,
    mut a: RECT,
    s: &str,
    c: u32,
    px: i32,
    bold: bool,
    align: DRAW_TEXT_FORMAT,
) {
    let font = CreateFontW(
        -px,
        0,
        0,
        0,
        if bold { 650 } else { 400 },
        0,
        0,
        0,
        DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY,
        0,
        w!("Segoe UI"),
    );
    let old = SelectObject(dc, font.into());
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, COLORREF(c));
    DrawTextW(
        dc,
        &mut s.encode_utf16().collect::<Vec<_>>(),
        &mut a,
        DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | align,
    );
    let _ = SelectObject(dc, old);
    let _ = DeleteObject(font.into());
}
fn choice(i: usize) -> RECT {
    let x = 20 + 133 * i as i32;
    rect(x, 531, x + 124, 571)
}
fn primary() -> RECT {
    rect(575, 531, 800, 571)
}
fn quit() -> RECT {
    rect(740, 11, 808, 52)
}
unsafe fn paint(dc: HDC, g: &Game) {
    let mut rgb = vec![0; W * H * 3];
    g.puzzle.draw(&mut rgb, g.page, g.shift);
    let mut bgr = Vec::with_capacity(W * H * 4);
    for px in rgb.chunks_exact(3) {
        bgr.extend_from_slice(&[px[2], px[1], px[0], 255]);
    }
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
        bgr.as_ptr().cast(),
        &info(),
        DIB_RGB_COLORS,
    );
    fill(dc, rect(0, 0, W as i32, 64), TITLE);
    fill(dc, rect(0, 64, W as i32, 85), LIGHT);
    fill(dc, rect(0, 85, 32, 140), LIGHT);
    fill(dc, rect(86, 85, W as i32, 140), LIGHT);
    fill(dc, rect(0, 140, W as i32, 164), LIGHT);
    fill(dc, rect(0, 164, 20, 512), LIGHT);
    fill(dc, rect(800, 164, 820, 512), LIGHT);
    fill(dc, rect(0, 512, 820, H as i32), LIGHT);
    text(dc, rect(22, 0, 135, 64), "SHIRO", MINT, 21, true, DT_LEFT);
    text(
        dc,
        rect(112, 0, 443, 64),
        "Зрительная память",
        WHITE,
        23,
        true,
        DT_LEFT,
    );
    text(
        dc,
        rect(400, 0, 732, 64),
        &format!("Страница  {:02}  /  {:02}", g.page + 1, STEPS),
        WHITE,
        18,
        false,
        DT_RIGHT,
    );
    text(dc, quit(), "Esc  ×", MINT, 17, true, DT_CENTER);
    let label = match g.state {
        State::Ready => "Образец".to_owned(),
        _ => format!(
            "Проверок  {}      Прокруток  {}      Нажатий  {}      Поиск за кадр  {:.1} мс",
            g.checks,
            g.wheels,
            g.clicks,
            g.time_us as f64 * 0.001
        ),
    };
    let accent = if matches!(g.state, State::Miss | State::Stopped) {
        STOP
    } else {
        TEAL
    };
    text(
        dc,
        rect(109, 78, 800, 104),
        &label,
        accent,
        16,
        true,
        DT_LEFT,
    );
    text(
        dc,
        rect(109, 104, 807, 139),
        g.state.note(),
        TITLE,
        18,
        false,
        DT_LEFT,
    );
    fill(dc, rect(20, 152, 800, 155), 0xdeebe7);
    fill(dc, rect(20, 152, 20 + 65 * (g.page + 1) as i32, 155), TEAL);
    for (i, s) in LABELS.iter().enumerate() {
        let active = MODES[i] == g.puzzle.kind;
        fill(dc, choice(i), if active { TITLE } else { 0xe7eeeb });
        text(
            dc,
            choice(i),
            s,
            if active { WHITE } else { GRAY },
            16,
            true,
            DT_CENTER,
        );
    }
    let busy = g.state.busy();
    fill(dc, primary(), if busy { STOP } else { TEAL });
    text(
        dc,
        primary(),
        if busy {
            "F9    Остановить"
        } else {
            "Enter    Начать"
        },
        WHITE,
        17,
        true,
        DT_CENTER,
    );
    if let Some([x, y, r, b]) = g.mark {
        let (x, y, r, b) = (x as i32, y as i32, r as i32, b as i32);
        let c = if g.state == State::Found {
            0x35951e
        } else {
            STOP
        };
        for strip in [
            rect(x - 1, y - 2, r + 1, y + 2),
            rect(x - 1, b - 2, r + 1, b + 2),
            rect(x - 1, y, x + 3, b),
            rect(r - 3, y, r + 1, b),
        ] {
            fill(dc, strip, c);
        }
    }
}

unsafe fn redraw(h: HWND) {
    let _ = InvalidateRect(Some(h), None, false);
    let _ = UpdateWindow(h);
}
unsafe fn snapshot(h: HWND) -> Option<Vec<u8>> {
    // GetDC is scoped to our own client, no screen crop, no external HWND.
    let dc = GetDC(Some(h));
    if dc.is_invalid() {
        return None;
    }
    let mem = CreateCompatibleDC(Some(dc));
    let mut ptr = std::ptr::null_mut();
    let mut result = None;
    if !mem.is_invalid() {
        if let Ok(bitmap) = CreateDIBSection(Some(mem), &info(), DIB_RGB_COLORS, &mut ptr, None, 0)
        {
            let old = SelectObject(mem, bitmap.into());
            if !old.is_invalid() {
                if !ptr.is_null()
                    && BitBlt(mem, 0, 0, W as i32, H as i32, Some(dc), 0, 0, SRCCOPY).is_ok()
                    && GdiFlush().as_bool()
                {
                    let raw = std::slice::from_raw_parts(ptr.cast::<u8>(), W * H * 4);
                    let mut out = Vec::with_capacity(W * H * 3);
                    for p in raw.chunks_exact(4) {
                        out.extend_from_slice(&[p[2], p[1], p[0]]);
                    }
                    result = Some(out);
                }
                let _ = SelectObject(mem, old);
            }
            let _ = DeleteObject(bitmap.into());
        }
        let _ = DeleteDC(mem);
    }
    let _ = ReleaseDC(Some(h), dc);
    result
}

unsafe fn cursor() -> Option<POINT> {
    let mut pt = POINT::default();
    GetCursorPos(&mut pt).ok()?;
    Some(pt)
}
unsafe fn guard(h: HWND) -> Option<RECT> {
    if with(|d| d.own == h && d.game.state.busy()) != Some(true)
        || GetForegroundWindow() != h
        || !IsWindowVisible(h).as_bool()
        || IsIconic(h).as_bool()
    {
        return None;
    }
    if [
        VK_F9, VK_ESCAPE, VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN, VK_LBUTTON, VK_RBUTTON,
        VK_MBUTTON,
    ]
    .iter()
    .any(|v| GetAsyncKeyState(v.0 as i32) < 0)
    {
        return None;
    }
    let mut r = RECT::default();
    GetWindowRect(h, &mut r).ok()?;
    if r.right - r.left != W as i32 || r.bottom - r.top != H as i32 {
        return None;
    }
    for (x, y) in [(2, 2), (2, 585), (817, 2), (817, 585), (48, 94), (410, 344)] {
        if WindowFromPoint(POINT {
            x: r.left + x,
            y: r.top + y,
        }) != h
        {
            return None;
        }
    }
    if let Some(p) = with(|d| d.position).flatten() {
        if cursor()? != p {
            return None;
        }
    }
    Some(r)
}
const TAG: usize = 0x5348524f;
fn mouse(flags: MOUSE_EVENT_FLAGS, data: i32) -> INPUT {
    INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dwFlags: flags,
                mouseData: data as u32,
                dwExtraInfo: TAG,
                ..Default::default()
            },
        },
    }
}
unsafe fn stop(h: HWND) {
    if with(|d| {
        if d.game.state.busy() {
            d.halt(State::Stopped);
            true
        } else {
            false
        }
    }) == Some(true)
    {
        redraw(h);
    }
}

unsafe fn tick(h: HWND) {
    if GetAsyncKeyState(VK_F9.0 as i32) < 0 {
        return stop(h);
    }
    if with(|d| d.game.state.busy() && Instant::now() >= d.due) != Some(true) {
        return;
    }
    if with(|d| d.waiting.is_some()) != Some(false) {
        return stop(h);
    }
    let Some(bounds) = guard(h) else {
        return stop(h);
    };
    let Some(rgb) = snapshot(h) else {
        return stop(h);
    };
    #[cfg(test)]
    tests::record(&rgb, "scan");
    let Some(step) = with(|d| d.decide(&rgb)).flatten() else {
        stop(h);
        redraw(h);
        return;
    };
    let (x, y, awaiting) = match step {
        Step::Next => (410, 333, Await::Wheel),
        Step::Choose([l, t, r, b]) => ((l + r) / 2, (t + b) / 2, Await::Click),
        Step::Stop => return stop(h),
    };
    if awaiting == Await::Click {
        // Renderer-side disturbance after inference but before input.
        with(|d| d.game.interfere());
        redraw(h);
        let Some(updated) = snapshot(h) else {
            return stop(h);
        };
        if !unchanged(&rgb, &updated) {
            if with(|d| d.invalidated) != Some(false) {
                return stop(h);
            }
            with(|d| {
                d.invalidated = true;
                d.game.state = State::Moved;
                d.defer();
            });
            redraw(h);
            #[cfg(test)]
            if let Some(frame) = snapshot(h) {
                tests::record(&frame, "cancel");
            }
            return;
        }
        #[cfg(test)]
        tests::record(&updated, "verify");
    }
    if guard(h) != Some(bounds) {
        return stop(h);
    }
    let pt = POINT {
        x: bounds.left + x as i32,
        y: bounds.top + y as i32,
    };
    if WindowFromPoint(pt) != h || SetCursorPos(pt.x, pt.y).is_err() {
        return stop(h);
    }
    with(|d| d.position = Some(pt));
    if guard(h) != Some(bounds) || WindowFromPoint(pt) != h {
        return stop(h);
    }
    let wheel = [mouse(MOUSEEVENTF_WHEEL, -120)];
    let click = [mouse(MOUSEEVENTF_LEFTDOWN, 0), mouse(MOUSEEVENTF_LEFTUP, 0)];
    let inputs: &[INPUT] = if awaiting == Await::Wheel {
        &wheel
    } else {
        &click
    };
    with(|d| {
        d.due = Instant::now() + Duration::from_millis(800);
        d.waiting = Some(awaiting);
    });
    let sent = SendInput(inputs, size_of::<INPUT>() as i32) as usize;
    if sent != inputs.len() {
        if sent == 1 && awaiting == Await::Click {
            SendInput(&click[1..], size_of::<INPUT>() as i32);
        }
        stop(h);
    }
}

fn hit(r: RECT, x: i32, y: i32) -> bool {
    (r.left..r.right).contains(&x) && (r.top..r.bottom).contains(&y)
}
unsafe fn control(h: HWND, code: u16) {
    if code == VK_ESCAPE.0 {
        let _ = DestroyWindow(h);
        return;
    }
    if code == VK_F9.0 {
        return stop(h);
    }
    if GetForegroundWindow() != h {
        return;
    }
    let pos = cursor();
    with(|d| {
        if d.game.state.busy() {
            return;
        }
        if code == VK_RETURN.0 {
            d.start();
            d.position = pos;
        }
        if (VK_F2.0..=VK_F5.0).contains(&code) {
            d.reset(seed(MODES[(code - VK_F2.0) as usize]));
        }
    });
    redraw(h);
}
unsafe extern "system" fn proc(h: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let dc = BeginPaint(h, &mut ps);
            if !dc.is_invalid() {
                with(|d| paint(dc, &d.game));
            }
            let _ = EndPaint(h, &ps);
        }
        WM_ERASEBKGND => return LRESULT(1),
        WM_KILLFOCUS | WM_CANCELMODE => stop(h),
        WM_KEYDOWN | WM_SYSKEYDOWN
            if (l.0 & (1 << 30)) == 0
                && (w.0 as u16 == VK_ESCAPE.0
                    || w.0 as u16 == VK_RETURN.0
                    || w.0 as u16 == VK_F9.0
                    || (VK_F2.0..=VK_F5.0).contains(&(w.0 as u16))) =>
        {
            control(h, w.0 as u16);
        }
        WM_MOUSEWHEEL => {
            if (w.0 >> 16) as i16 != -120 || GetMessageExtraInfo().0 as usize != TAG {
                stop(h);
            } else {
                with(|d| {
                    if d.game.state.busy()
                        && d.waiting == Some(Await::Wheel)
                        && d.game.page + 1 < STEPS
                    {
                        d.waiting = None;
                        d.game.wheels += 1;
                        d.game.page += 1;
                        d.defer();
                    }
                });
                redraw(h);
            }
        }
        WM_LBUTTONUP => {
            let x = l.0 as i16 as i32;
            let y = (l.0 >> 16) as i16 as i32;
            if GetMessageExtraInfo().0 as usize == TAG {
                with(|d| {
                    if d.game.state.busy() && d.waiting == Some(Await::Click) {
                        d.game.received(x as usize, y as usize);
                        d.halt(d.game.state);
                    }
                });
                redraw(h);
            } else if hit(quit(), x, y) {
                control(h, VK_ESCAPE.0);
            } else if with(|d| d.game.state.busy()) == Some(true) {
                stop(h);
            } else if hit(primary(), x, y) {
                control(h, VK_RETURN.0);
            } else if let Some(i) = (0..4).find(|i| hit(choice(*i), x, y)) {
                control(h, VK_F2.0 + i as u16);
            }
        }
        WM_TIMER if w.0 == 1 => {
            #[cfg(test)]
            if tests::advance(h) {
                return LRESULT(0);
            }
            tick(h);
        }
        WM_DESTROY => {
            let _ = KillTimer(Some(h), 1);
            PostQuitMessage(0);
        }
        _ => return DefWindowProcW(h, msg, w, l),
    }
    LRESULT(0)
}
unsafe fn session(rapid: bool) -> bool {
    let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    let Ok(instance) = GetModuleHandleW(None) else {
        return false;
    };
    let class = WNDCLASSW {
        hInstance: instance.into(),
        lpszClassName: w!("ShiroVisualTrail"),
        lpfnWndProc: Some(proc),
        hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
        ..Default::default()
    };
    if RegisterClassW(&class) == 0 {
        return false;
    }
    let x = ((GetSystemMetrics(SM_CXSCREEN) - W as i32) / 2).max(0);
    let y = ((GetSystemMetrics(SM_CYSCREEN) - H as i32) / 2).max(0);
    let Ok(h) = CreateWindowExW(
        Default::default(),
        class.lpszClassName,
        w!("Shiro   /   Зрительная память"),
        WS_POPUP,
        x,
        y,
        W as i32,
        H as i32,
        None,
        None,
        Some(class.hInstance),
        None,
    ) else {
        return false;
    };
    TASK.with(|c| {
        c.replace(Some(Driver {
            own: h,
            game: Game::new(seed(Kind::Find)),
            example: None,
            due: Instant::now(),
            waiting: None,
            rapid,
            position: None,
            invalidated: false,
        }))
    });
    let _ = ShowWindow(h, SW_SHOWNORMAL);
    let _ = SetForegroundWindow(h);
    redraw(h);
    if SetTimer(Some(h), 1, 20, None) == 0 {
        let _ = DestroyWindow(h);
        return false;
    }
    let mut msg = MSG::default();
    while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
        let _ = TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    TASK.with(|c| c.replace(None));
    let _ = UnregisterClassW(class.lpszClassName, Some(class.hInstance));
    true
}
pub fn run() {
    unsafe {
        session(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::{fs, path::PathBuf};
    struct Batch {
        index: usize,
        t0: Instant,
        began: bool,
        results: Vec<Value>,
        frames: Vec<Value>,
        evidence: Vec<(PathBuf, Vec<u8>)>,
        next: Instant,
    }
    const CASES: [Kind; 14] = [
        Kind::Find,
        Kind::Stale,
        Kind::Missing,
        Kind::Twins,
        Kind::Find,
        Kind::Stale,
        Kind::Missing,
        Kind::Twins,
        Kind::Find,
        Kind::Find,
        Kind::Find,
        Kind::Stale,
        Kind::Find,
        Kind::Find,
    ];
    thread_local! {static LOG:RefCell<Option<Batch>>=const {RefCell::new(None)};}
    pub(super) fn record(frame: &[u8], stage: &str) {
        LOG.with_borrow_mut(|c|{
            let Some(b)=c else{return};
            let Some((page,checks,latency,wheels,clicks,mark))=with(|s| {
                let g=&s.game;
                (g.page+1,g.checks,g.time_us,g.wheels,g.clicks,g.mark)
            }) else{return};
            let file=(b.index<4).then(||format!("view-{:02}-{:03}-{stage}.png",b.index,b.frames.len()));
            if let Some(path)=&file{b.evidence.push((PathBuf::from("staging/trail").join(path),frame.to_vec()));}
            b.frames.push(json!({"run":b.index,"time_us":b.t0.elapsed().as_micros() as u64,
                "stage":stage,"page":page,"checks":checks,"latency_us":latency,"wheels":wheels,"clicks":clicks,"mark":mark,"image":file}));
        });
    }
    pub(super) unsafe fn advance(h: HWND) -> bool {
        let Some((index, began, expired, ready)) = LOG.with_borrow(|c| {
            c.as_ref().map(|b| {
                (
                    b.index,
                    b.began,
                    b.t0.elapsed().as_secs() > 40,
                    Instant::now() >= b.next,
                )
            })
        }) else {
            return false;
        };
        if expired || index >= CASES.len() {
            let _ = DestroyWindow(h);
            return true;
        }
        if !ready {
            return true;
        }
        if !began {
            if GetForegroundWindow() != h {
                let _ = SetForegroundWindow(h);
                return true;
            }
            with(|d| {
                d.reset(Puzzle {
                    kind: CASES[index],
                    seed: 40281 + index as u32 * 317,
                })
            });
            control(h, VK_RETURN.0);
            LOG.with_borrow_mut(|c| {
                if let Some(b) = c {
                    b.began = true;
                }
            });
            return true;
        }
        let Some((busy, wheels)) = with(|d| (d.game.state.busy(), d.game.wheels)) else {
            return true;
        };
        if busy && wheels == 2 && index >= 12 {
            if index == 12 {
                let _ = SetCursorPos(30, 30);
            } else {
                SendMessageW(h, WM_KILLFOCUS, None, None);
            }
        }
        if busy {
            return false;
        }
        if let Some(rgb) = snapshot(h) {
            record(&rgb, "result");
        }
        let Some(result) = with(|d| {
            let g = &d.game;
            let expect = match g.puzzle.kind {
                _ if index >= 12 => (State::Stopped, 0, 2),
                Kind::Find | Kind::Stale => (State::Found, 1, g.puzzle.page()),
                Kind::Missing => (State::Absent, 0, STEPS - 1),
                Kind::Twins => (State::Uncertain, 0, g.puzzle.page()),
            };
            let ok = expect == (g.state, g.clicks, g.wheels as usize)
                && d.invalidated == (g.puzzle.kind == Kind::Stale)
                && g.wheels as usize == g.page;
            json!({"ok":ok,"kind":format!("{:?}",g.puzzle.kind),"seed":g.puzzle.seed,"state":format!("{:?}",g.state),
                "wheels":g.wheels,"clicks":g.clicks,"checks":g.checks,"invalidated":d.invalidated,"mark":g.mark})
        }) else {
            return true;
        };
        LOG.with_borrow_mut(|c| {
            if let Some(b) = c {
                b.results.push(result);
                b.index += 1;
                b.began = false;
                b.next = Instant::now() + Duration::from_millis(60);
            }
        });
        true
    }
    #[test]
    #[ignore = "Moves the pointer in a dedicated interactive Windows session"]
    fn visual_route_in_own_popup() {
        fs::create_dir_all("staging/trail").unwrap();
        LOG.with(|c| {
            c.replace(Some(Batch {
                index: 0,
                t0: Instant::now(),
                began: false,
                results: Vec::new(),
                frames: Vec::new(),
                evidence: Vec::new(),
                next: Instant::now() + Duration::from_millis(350),
            }))
        });
        assert!(unsafe { session(true) });
        let b = LOG.with(|c| c.take()).unwrap();
        for (p, rgb) in b.evidence {
            image::save_buffer(p, &rgb, W as u32, H as u32, image::ColorType::Rgb8).unwrap();
        }
        fs::write(
            "staging/trail/trace.json",
            serde_json::to_vec_pretty(&json!({"runs":b.results,"frames":b.frames})).unwrap(),
        )
        .unwrap();
        println!("{}", json!(b.results));
        assert_eq!(b.results.len(), CASES.len());
        assert!(b.results.iter().all(|r| r["ok"] == true));
    }
}
