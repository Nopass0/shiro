//! Only run on a dedicated Windows test desktop. Test windows belong to
//! child processes built here and all visible records are invented. The
//! application performs its own OCR, approval checks and SendInput calls.
use super::*;
use crate::desktop;
use egui::{vec2, CentralPanel, Pos2, RawInput, Rect};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Child, Command},
};
use windows::{
    core::w,
    Win32::{
        Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM},
        Graphics::Gdi::*,
        System::LibraryLoader::GetModuleHandleW,
        UI::{HiDpi::*, WindowsAndMessaging::*},
    },
};

const READ_CHOICE: u32 = WM_APP + 331;
const SHOW_CASE: u32 = WM_APP + 332;
const TITLES: [&str; 3] = ["Папка проектов", "Сводная таблица", "Черновики"];
const SUBS: [&str; 3] = ["Документы", "Квартальный отчёт", "Проверка тем писем"];
const NAMES: [&str; 6] = [
    "Atlas 42",
    "Atlas 43",
    "Atlas 142",
    "Atlas 421",
    "Atlas 24",
    "Atlas 47",
];

fn tile(page: usize, i: usize) -> RECT {
    if page == 1 {
        let top = 104 + i as i32 * 44;
        return RECT {
            left: 24,
            top,
            right: 666,
            bottom: top + 42,
        };
    }
    if page == 2 {
        let left = 20 + (i as i32 % 3) * 220;
        let top = 110 + (i as i32 / 3) * 128;
        return RECT {
            left,
            top,
            right: left + 210,
            bottom: top + 117,
        };
    }
    let x = 24 + (i as i32 % 2) * 330;
    let y = 111 + (i as i32 / 2) * 88;
    RECT {
        left: x,
        top: y,
        right: x + 312,
        bottom: y + 72,
    }
}
fn record(page: usize, i: usize) -> &'static str {
    NAMES[(i + 5 + 2 * page) % NAMES.len()]
}
unsafe fn fill(dc: HDC, area: RECT, color: u32) {
    let brush = CreateSolidBrush(COLORREF(color));
    FillRect(dc, &area, brush);
    let _ = DeleteObject(brush.into());
}
unsafe fn label(
    dc: HDC,
    mut area: RECT,
    s: &str,
    color: u32,
    height: i32,
    align: DRAW_TEXT_FORMAT,
) {
    let font = CreateFontW(
        -height,
        0,
        0,
        0,
        500,
        0,
        0,
        0,
        DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY,
        0,
        w!("Arial"),
    );
    let old = SelectObject(dc, font.into());
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, COLORREF(color));
    DrawTextW(
        dc,
        &mut s.encode_utf16().collect::<Vec<_>>(),
        &mut area,
        DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | align,
    );
    let _ = SelectObject(dc, old);
    let _ = DeleteObject(font.into());
}
unsafe fn render(h: HWND, dc: HDC) {
    let info = GetWindowLongPtrW(h, GWLP_USERDATA) as usize;
    let page = info % 4;
    if page >= TITLES.len() {
        return;
    }
    let selected = (info >> 4) & 15;
    let mode = (info >> 2) & 3;
    let mut area = RECT::default();
    let _ = GetClientRect(h, &mut area);
    fill(dc, area, 0xf9f6f2);
    fill(dc, RECT { bottom: 88, ..area }, 0x412419);
    fill(
        dc,
        RECT {
            top: 88,
            bottom: 92,
            ..area
        },
        0x9cb335,
    );
    label(
        dc,
        RECT {
            left: 24,
            bottom: 52,
            ..area
        },
        TITLES[page],
        0xffffff,
        28,
        DT_LEFT,
    );
    label(
        dc,
        RECT {
            left: 24,
            top: 44,
            bottom: 78,
            ..area
        },
        SUBS[page],
        0xe4d6c5,
        18,
        DT_LEFT,
    );
    label(
        dc,
        RECT {
            right: 660,
            bottom: 86,
            ..area
        },
        &format!("0{}   /   03", page + 1),
        0xe7e695,
        21,
        DT_RIGHT,
    );
    for i in 0..6 {
        let rect = tile(page, i);
        let active = selected == i + 1;
        fill(dc, rect, if active { 0x776312 } else { 0xe9ded3 });
        fill(
            dc,
            RECT {
                left: rect.left + 1,
                top: rect.top + 1,
                right: rect.right - 1,
                bottom: rect.bottom - 1,
            },
            if active { 0x776312 } else { 0xffffff },
        );
        let normal = record(page, i);
        let shown = match mode {
            1 if normal == NAMES[0] => "Atlas 420",
            2 if normal == NAMES[1] => NAMES[0],
            _ => normal,
        };
        let colour = if active { 0xffffff } else { 0x412419 };
        if page == 1 {
            let amount = [1920, 920, 1450, 3050, 3140, 2400][i];
            label(dc, RECT { left: 48, ..rect }, shown, colour, 24, DT_LEFT);
            label(
                dc,
                RECT { right: 620, ..rect },
                &format!("{} шт.", amount),
                colour,
                19,
                DT_RIGHT,
            );
        } else if page == 2 {
            label(
                dc,
                RECT {
                    bottom: rect.top + 48,
                    ..rect
                },
                "Черновик",
                colour,
                16,
                DT_CENTER,
            );
            label(
                dc,
                RECT {
                    top: rect.top + 29,
                    ..rect
                },
                shown,
                colour,
                25,
                DT_CENTER,
            );
        } else {
            label(dc, rect, shown, colour, 27, DT_CENTER);
        }
    }
    let description = if selected > 0 {
        "Строка выбрана"
    } else {
        "Выберите строку"
    };
    label(
        dc,
        RECT {
            left: 24,
            top: 368,
            bottom: 424,
            ..area
        },
        description,
        0x726049,
        19,
        DT_LEFT,
    );
}
unsafe extern "system" fn proc(h: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let dc = BeginPaint(h, &mut ps);
            render(h, dc);
            let _ = EndPaint(h, &ps);
        }
        WM_PRINT | WM_PRINTCLIENT => render(h, HDC(w.0 as _)),
        WM_LBUTTONUP => {
            let x = l.0 as i16 as i32;
            let y = (l.0 >> 16) as i16 as i32;
            let info = GetWindowLongPtrW(h, GWLP_USERDATA) as usize;
            let hit = (0..6)
                .find(|i| {
                    let t = tile(info & 3, *i);
                    t.left <= x && x < t.right && t.top <= y && y < t.bottom
                })
                .map_or(0, |i| i + 1);
            let next = (info & 15) | (hit << 4) | (((info >> 8) + 1) << 8);
            SetWindowLongPtrW(h, GWLP_USERDATA, next as isize);
            let _ = InvalidateRect(Some(h), None, false);
            let _ = UpdateWindow(h);
        }
        SHOW_CASE if w.0 <= 2 => {
            let info = GetWindowLongPtrW(h, GWLP_USERDATA) as usize;
            SetWindowLongPtrW(h, GWLP_USERDATA, ((info & !12) | (w.0 << 2)) as isize);
            let _ = InvalidateRect(Some(h), None, false);
            let _ = UpdateWindow(h);
        }
        READ_CHOICE => return LRESULT(GetWindowLongPtrW(h, GWLP_USERDATA)),
        WM_TIMER | WM_DESTROY => PostQuitMessage(0),
        _ => return DefWindowProcW(h, msg, w, l),
    }
    LRESULT(0)
}

#[test]
#[ignore = "internal child of the dedicated three-window test"]
fn route_form() {
    let Ok(raw) = env::var("SHIRO_TRANSFER_CHILD") else {
        return;
    };
    let index = raw.parse::<usize>().unwrap();
    assert!(index < TITLES.len());
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let wc = WNDCLASSW {
            lpfnWndProc: Some(proc),
            hInstance: GetModuleHandleW(None).unwrap().into(),
            lpszClassName: w!("ShiroTransferTest"),
            ..Default::default()
        };
        assert_ne!(RegisterClassW(&wc), 0);
        let h = CreateWindowExW(
            Default::default(),
            wc.lpszClassName,
            w!(""),
            WS_POPUP,
            48 + index as i32 * 20,
            50,
            690,
            430,
            None,
            None,
            Some(wc.hInstance),
            None,
        )
        .unwrap();
        SetWindowLongPtrW(h, GWLP_USERDATA, index as isize);
        let _ = ShowWindow(h, SW_SHOWNORMAL);
        let _ = SetForegroundWindow(h);
        let _ = UpdateWindow(h);
        SetWindowTextW(h, w!("Shiro route test")).unwrap();
        assert_ne!(SetTimer(Some(h), 1, 50000, None), 0);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            let _ = DispatchMessageW(&msg);
        }
    }
}

struct Owned(Child);
impl Drop for Owned {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Owned {
    fn start(page: usize) -> (Self, Target) {
        let child = Self(
            Command::new(env::current_exe().unwrap())
                .args([
                    "--exact",
                    "watch::transfer_windows::route_form",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env("SHIRO_TRANSFER_CHILD", page.to_string())
                .spawn()
                .unwrap(),
        );
        Self::wait(child, "Shiro route test", "ShiroTransferTest")
    }
    fn wait(child: Self, title: &str, class: &str) -> (Self, Target) {
        let until = Instant::now() + Duration::from_secs(6);
        loop {
            let h = unsafe { GetForegroundWindow() };
            let mut pid = 0;
            unsafe {
                GetWindowThreadProcessId(h, Some(&mut pid));
            }
            if pid == child.0.id() {
                if let Ok(t) = desktop::foreground() {
                    if t.pid == pid && t.title == title && t.class == class {
                        return (child, t);
                    }
                }
            }
            assert!(
                Instant::now() < until,
                "owned form did not reach foreground"
            );
            std::thread::sleep(Duration::from_millis(12));
        }
    }
    fn select_case(&self, t: &Target, page: usize, mode: usize) {
        assert_eq!(self.selection(t) >> 8, 0);
        unsafe {
            assert_ne!(
                SendMessageTimeoutW(
                    HWND(t.handle as _),
                    SHOW_CASE,
                    WPARAM(mode),
                    LPARAM(0),
                    SMTO_ABORTIFHUNG | SMTO_BLOCK,
                    300,
                    None
                )
                .0,
                0
            );
        }
        assert_eq!(self.selection(t), page | (mode << 2));
    }
    fn selection(&self, t: &Target) -> usize {
        self.read(t, READ_CHOICE, 0)
    }
    fn read(&self, t: &Target, msg: u32, index: usize) -> usize {
        assert_eq!(self.0.id(), t.pid);
        assert_eq!(desktop::foreground().unwrap(), *t);
        let mut result = 0;
        unsafe {
            assert_ne!(
                SendMessageTimeoutW(
                    HWND(t.handle as _),
                    msg,
                    WPARAM(index),
                    LPARAM(0),
                    SMTO_ABORTIFHUNG | SMTO_BLOCK,
                    300,
                    Some(&mut result)
                )
                .0,
                0
            );
        }
        result
    }
}

fn draw_preview(ctx: &Context, feed: &mut Watch, win: &Target, worker: &Worker) {
    let _ = ctx.run(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(922., 800.))),
            ..Default::default()
        },
        |ctx| {
            CentralPanel::default().show(ctx, |ui| feed.ui(ui, Some(win), true, Some(worker)));
        },
    );
}
fn pump(ctx: &Context, feed: &mut Watch, win: &Target, worker: &Worker) {
    while let Ok(v) = worker.rx.try_recv() {
        assert!(v["event"] != "exit", "local worker exited");
        if Watch::tagged(&v) {
            feed.receive(&v, Some(worker));
        }
    }
    feed.tick(ctx, Some(worker), Some(win));
}

fn run_step(ctx: &Context, feed: &mut Watch, worker: &Worker, page: usize, out: &Path) -> Value {
    let (owner, win) = Owned::start(page);
    assert_eq!(owner.selection(&win), page);
    if page > 0 {
        assert!(feed.awaiting_selection(&win));
        feed.reselect(Some(worker));
        feed.selected_after_f8(&win);
    }
    assert!(!feed.active() && !feed.permit);
    if page > 0 {
        owner.select_case(&win, page, 1);
    }
    feed.permit = true;
    feed.begin(win.clone(), ctx);
    let stream = feed.stream;
    let mut refusals = 0;
    if page > 0 {
        for mode in 1..=2 {
            let started = Instant::now();
            loop {
                pump(ctx, feed, &win, worker);
                let s = feed
                    .session
                    .as_ref()
                    .expect("preview disappeared during negative check");
                if let Some(proof) = &s.evidence {
                    assert!(
                        !matches!(proof.answer, Answer::Found(_)),
                        "offered a missing or duplicate label"
                    );
                    assert!(s.confirmation(Instant::now()).is_none());
                    let latest = s.latest.as_ref().unwrap().clone();
                    draw_preview(ctx, feed, &win, worker);
                    feed.approve(Instant::now(), Some(worker));
                    assert!(feed.session.as_ref().unwrap().clicked.is_none());
                    assert_eq!(owner.selection(&win), page | (mode << 2));
                    latest
                        .rgb
                        .save(out.join(format!("page-{}-refusal-{mode}.png", page + 1)))
                        .unwrap();
                    refusals += 1;
                    break;
                }
                assert!(
                    started.elapsed() < Duration::from_secs(20),
                    "negative case timeout"
                );
                std::thread::sleep(Duration::from_millis(15));
            }
            owner.select_case(&win, page, if mode == 1 { 2 } else { 0 });
            let changed = watch_capture(&win, &Halt::default()).unwrap();
            let wait = Instant::now();
            while feed
                .session
                .as_ref()
                .unwrap()
                .latest
                .as_ref()
                .is_none_or(|x| !changed.unchanged_client(x))
            {
                pump(ctx, feed, &win, worker);
                assert!(wait.elapsed() < Duration::from_secs(3));
                std::thread::sleep(Duration::from_millis(15));
            }
        }
    }
    let started = Instant::now();
    let (bounds, score, ocr) = loop {
        pump(ctx, feed, &win, worker);
        let s = feed.session.as_ref().expect("preview lost the test window");
        assert_eq!(s.goal, NAMES[0]);
        assert_eq!(s.transfer, page > 0);
        assert_eq!(s.win.pid, owner.0.id());
        if let Some(proof) = &s.evidence {
            let Answer::Found(ref hit) = proof.answer else {
                proof
                    .image
                    .rgb
                    .save(out.join(format!("rejected-{}.png", page + 1)))
                    .unwrap();
                if let Answer::Blocked(note) = proof.answer {
                    eprintln!("Gate: {note}");
                }
                panic!("no unique suggestion on page {page}");
            };
            let result = (hit.bounds, hit.score, proof.ocr_ms);
            draw_preview(ctx, feed, &win, worker);
            if feed
                .session
                .as_ref()
                .unwrap()
                .confirmation(Instant::now())
                .is_some()
            {
                break result;
            }
        }
        assert!(
            started.elapsed() < Duration::from_secs(25),
            "timeout looking for a row"
        );
        std::thread::sleep(Duration::from_millis(16));
    };
    let observed = started.elapsed();
    assert_eq!(stream, feed.stream);
    assert_eq!(owner.selection(&win), page);
    let before = feed
        .session
        .as_ref()
        .unwrap()
        .latest
        .as_ref()
        .unwrap()
        .clone();
    // The same entry point as F10. This test itself does not inject hotkeys.
    let press = Instant::now();
    feed.approve(press, Some(worker));
    assert!(feed.session.as_ref().unwrap().clicked.is_some());
    while feed.active() {
        pump(ctx, feed, &win, worker);
        assert!(
            press.elapsed() < Duration::from_secs(8),
            "action did not complete"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let confirmed = press.elapsed();
    assert_eq!(
        feed.route.as_ref().unwrap().done(),
        page + 1,
        "no verified change"
    );
    assert!(!feed.permit);
    let choice = owner.selection(&win);
    assert_eq!(choice >> 8, 1, "expected exactly one WM_LBUTTONUP");
    let slot = ((choice >> 4) & 15)
        .checked_sub(1)
        .expect("missed all rows");
    assert_eq!(record(page, slot), NAMES[0]);
    let after = watch_capture(&win, &Halt::default()).unwrap();
    assert_eq!(owner.selection(&win), choice);
    before
        .rgb
        .save(out.join(format!("page-{}-before.png", page + 1)))
        .unwrap();
    after
        .rgb
        .save(out.join(format!("page-{}-after.png", page + 1)))
        .unwrap();
    if page < 2 {
        assert!(feed.take_detach().is_some());
    }
    let result = json!({
        "page":page+1,"slot":slot+1,"score":score,"bbox":bounds,"refused":refusals,
        "ocr_ms":ocr,"preview_ms":observed.as_millis() as u64,
        "press_to_verified_ms":confirmed.as_millis() as u64,"clicks":choice>>8,
    });
    eprintln!("transfer {result}");
    result
}

fn lab() -> (Context, Worker, PathBuf, PathBuf) {
    assert_eq!(env::var("SHIRO_TRANSFER_LAB").as_deref(), Ok("1"));
    let root = env::var_os("SHIRO_TRANSFER_PACKAGE")
        .map(PathBuf::from)
        .unwrap_or_else(|| env::current_dir().unwrap());
    assert!(root.is_absolute());
    let base = if root.join("runtime/python.exe").is_file() {
        root.join("base")
    } else {
        assert!(root.join(".venv/Scripts/python.exe").is_file());
        root.join(".local/models")
    };
    for file in ["det.onnx", "rec.onnx", "dict.txt"] {
        assert!(
            base.join(file).is_file(),
            "prepare OCR with python -m scripts.get_vision"
        );
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let name = format!("ShiroRoute-{}-{stamp}", std::process::id());
    let private = env::temp_dir().join(&name);
    fs::create_dir(&private).unwrap();
    let stage = env::var("SHIRO_TRANSFER_STAGE").as_deref() == Ok("1");
    let out = if stage {
        let staging = env::current_dir().unwrap().join("staging");
        fs::create_dir_all(&staging).unwrap();
        staging.join("transfer")
    } else {
        private.join("transfer")
    };
    fs::create_dir_all(&out).unwrap();
    // All caller state remains out of the artifact folder.
    env::set_var("LOCALAPPDATA", private.join("throwaway"));
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let ctx = Context::default();
    crate::theme::setup(&ctx);
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    let until = Instant::now() + Duration::from_secs(45);
    loop {
        let ev = worker.rx.recv_timeout(Duration::from_secs(45)).unwrap();
        if ev["event"] == "ready" {
            break;
        }
        assert!(ev["event"] != "exit" && Instant::now() < until);
    }
    if stage {
        eprintln!("Synthetic report in staging/transfer");
    } else {
        eprintln!("Synthetic report in %TEMP%\\{name}\\transfer");
    }
    (ctx, worker, out, private)
}

#[test]
#[ignore = "uses real clicks in dedicated child windows on a disposable Windows desktop"]
fn route_three_windows_win32() {
    let (ctx, worker, out, _) = lab();
    let mut feed = Watch::default();
    feed.open = true;
    let route = feed.route.get_or_insert_default();
    route.text = "Atlas 43 | Atlas 42".into();
    route.append_transfer(0).unwrap();
    route.append_transfer(0).unwrap();
    route.plan().unwrap();
    assert!(route.select(0, 1));
    let pages: Vec<_> = (0..3)
        .map(|page| run_step(&ctx, &mut feed, &worker, page, &out))
        .collect();
    assert!(feed.route.as_ref().unwrap().complete());
    feed.close(Some(&worker));
    assert!(feed.route.is_none() && !feed.permit);
    drop(worker);
    let report = json!({"synthetic":true,"pages":pages});
    fs::write(
        out.join("route.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}

#[path = "table_windows.rs"]
mod table_windows;

#[path = "guide_windows.rs"]
mod guide_windows;
