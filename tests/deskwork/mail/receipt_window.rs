//! Реальное отдельное окно GDI в своём втором процессе. Его положение,
//! шрифт и координаты итогов не передаются обработчику Широ. Ввод в него
//! не разрешается, события пользователя адресованы рабочей панели стенда.
use super::*;
use crate::desktop;
use std::{env, process::Child};
use windows::{
    core::w,
    Win32::{
        Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM},
        Graphics::Gdi::*,
        System::LibraryLoader::GetModuleHandleW,
        UI::{HiDpi::*, WindowsAndMessaging::*},
    },
};

const PROGRAM: &str = "deskwork::sheet::mail::receipt::live::posted";
const TITLE: &str = "Учебная касса";
const CLASS: &str = "ShiroIsolatedReceipt";

unsafe fn block(dc: HDC, area: RECT, color: u32) {
    let brush = CreateSolidBrush(COLORREF(color));
    FillRect(dc, &area, brush);
    let _ = DeleteObject(brush.into());
}

unsafe fn print(dc: HDC, txt: &str, mut rect: RECT, amount: bool, height: i32, highlight: bool) {
    let face = CreateFontW(
        -height,
        0,
        0,
        0,
        if highlight { 600 } else { 400 },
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
    let previous = SelectObject(dc, face.into());
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, COLORREF(if highlight { 0x584710 } else { 0x423522 }));
    DrawTextW(
        dc,
        &mut txt.encode_utf16().collect::<Vec<_>>(),
        &mut rect,
        DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | if amount { DT_RIGHT } else { DT_LEFT },
    );
    let _ = SelectObject(dc, previous);
    let _ = DeleteObject(face.into());
}

unsafe fn paint(h: HWND, dc: HDC) {
    let mut rect = RECT::default();
    if GetClientRect(h, &mut rect).is_err() {
        return;
    }
    block(dc, rect, 0xfffbf4);
    if env::var("SHIRO_OFFICE_GRID").as_deref() == Ok("1") {
        let seed = GetWindowLongPtrW(h, GWLP_USERDATA) as usize;
        paint_grid(dc, rect, seed);
        return;
    }
    let margin = 44;
    let band = |top, bottom| RECT {
        left: margin,
        right: rect.right - margin,
        top,
        bottom,
    };
    print(
        dc,
        "Касса выдачи · 11 апреля",
        band(19, 77),
        false,
        31,
        true,
    );
    print(dc, "Учебные данные", band(19, 77), true, 20, false);
    block(dc, band(84, 86), 0xe1d4bd);
    let offset = (GetWindowLongPtrW(h, GWLP_USERDATA) as usize) % 3;
    let mut lines = [
        ("Доход за утро", "700,50 ₽"),
        ("Поставка", "50,00 ₽"),
        ("Подытог", "750,51 ₽"),
        ("Итого", "750,50 ₽"),
        ("Итого без НДС", "625,42 ₽"),
        ("Расходы", "12,75 ₽"),
        ("Возврат", "900,00 ₽"),
    ];
    lines.swap(3, 2 + offset);
    for (i, (label, amount)) in lines.iter().enumerate() {
        let top = 104 + i as i32 * 57;
        let highlight = *label == "Итого";
        if highlight {
            block(
                dc,
                RECT {
                    left: 21,
                    top,
                    right: rect.right - 21,
                    bottom: top + 51,
                },
                0xefefe2,
            );
        }
        let size = if highlight { 31 } else { 23 };
        print(dc, label, band(top, top + 51), false, size, highlight);
        print(dc, amount, band(top, top + 51), true, size, highlight);
    }
    block(dc, band(517, 519), 0xe1d4bd);
    print(
        dc,
        "Валюта отчёта · рубли",
        band(531, 573),
        false,
        19,
        false,
    );
}

unsafe fn paint_grid(dc: HDC, rect: RECT, seed: usize) {
    let row = |top, bottom| RECT {
        left: 25,
        right: rect.right - 25,
        top,
        bottom,
    };
    print(dc, "Журнал выдачи", row(20, 78), false, 31, true);
    print(dc, "Учебные данные", row(20, 78), true, 21, false);
    block(dc, row(88, 140), 0xe3f3e1);
    let mut cells = [
        ["Заявка", "Итого", "Аванс", "Отдел"],
        ["803291", "750,51 ₽", "750,50 ₽", "Первый"],
        ["003297", "750,49 ₽", "70,50 ₽", "Второй"],
        ["003291", "750,50 ₽", "750,51 ₽", "Первый"],
        ["003921", "750,50 ₽", "750,50 ₽", "Запад"],
        ["303291", "751,50 ₽", "750,50 ₽", "Восток"],
        ["003299", "750,51 ₽", "720,51 ₽", "Второй"],
        ["803298", "700,56 ₽", "710,52 ₽", "Первый"],
    ];
    cells[1..].rotate_left(seed % 7);
    let mut columns = [0, 1, 2, 3];
    columns.rotate_left(seed % 4);
    let span = (rect.right - 46) / 4;
    for (i, values) in cells.iter().enumerate() {
        let y = 88 + i as i32 * 58;
        for (j, &index) in columns.iter().enumerate() {
            let x = 23 + span * j as i32;
            let amount = index == 1 || index == 2;
            let dest = RECT {
                left: x + 17,
                top: y,
                right: x + span - 19,
                bottom: y + 52,
            };
            print(dc, values[index], dest, amount, 25, false);
        }
        block(dc, row(y + 55, y + 56), 0xe1d4bd);
    }
}

unsafe extern "system" fn procedure(h: HWND, id: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match id {
        WM_PAINT => {
            let mut p = PAINTSTRUCT::default();
            let dc = BeginPaint(h, &mut p);
            paint(h, dc);
            let _ = EndPaint(h, &p);
        }
        WM_PRINT | WM_PRINTCLIENT => paint(h, HDC(w.0 as _)),
        WM_TIMER | WM_DESTROY => PostQuitMessage(0),
        _ => return DefWindowProcW(h, id, w, l),
    }
    LRESULT(0)
}

#[test]
#[ignore = "Только дочерний процесс изолированного теста"]
fn posted() {
    if env::var("SHIRO_RECEIPT_CHILD").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(env::var("SHIRO_OFFICE_RECEIPT").as_deref(), Ok("1"));
    let seed = env::var("SHIRO_RECEIPT_SEED")
        .unwrap()
        .parse::<u32>()
        .unwrap();
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let wc = WNDCLASSW {
            lpfnWndProc: Some(procedure),
            hInstance: GetModuleHandleW(None).unwrap().into(),
            lpszClassName: w!("ShiroIsolatedReceipt"),
            ..Default::default()
        };
        assert_ne!(RegisterClassW(&wc), 0);
        let hwnd = CreateWindowExW(
            Default::default(),
            wc.lpszClassName,
            w!(""),
            WS_POPUP,
            35,
            31,
            790 + (seed % 67) as i32,
            588,
            None,
            None,
            Some(wc.hInstance),
            None,
        )
        .unwrap();
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, seed as isize);
        let _ = ShowWindow(hwnd, SW_SHOWNORMAL);
        let _ = SetForegroundWindow(hwnd);
        let _ = UpdateWindow(hwnd);
        SetWindowTextW(hwnd, w!("Учебная касса")).unwrap();
        assert_ne!(SetTimer(Some(hwnd), 1, 45000, None), 0);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            let _ = DispatchMessageW(&msg);
        }
    }
}

struct ChildWindow(Child);
impl Drop for ChildWindow {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn test(lab: &mut Lab) {
    let child = ChildWindow(
        Command::new(env::current_exe().unwrap())
            .args(["--exact", PROGRAM, "--ignored", "--test-threads=1"])
            .env("SHIRO_RECEIPT_CHILD", "1")
            .spawn()
            .unwrap(),
    );
    let start = Instant::now();
    let t = loop {
        let hwnd = unsafe { GetForegroundWindow() };
        let mut pid = 0;
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
        }
        if pid == child.0.id() {
            if let Ok(t) = desktop::foreground() {
                if t.pid == pid
                    && t.class == CLASS
                    && t.title == TITLE
                    && t.handle == hwnd.0 as usize
                {
                    break t;
                }
            }
        }
        assert!(
            start.elapsed() < Duration::from_secs(8),
            "Нет выделенного учебного окна"
        );
        thread::sleep(Duration::from_millis(15));
    };
    assert_eq!(desktop::foreground().unwrap(), t);
    // Запускаем тот же обработчик, что и горячая клавиша F8.
    lab.app.attach();
    assert_eq!(lab.app.state.target.as_ref(), Some(&t));
    assert!(lab.app.page == Page::Deskwork);
    lab.log("attach", json!({"via":"F8 handler","owned":true}));
    lab.view("attached");
    // Эта запись нужна только для демонстрации. Клиент независимо
    // фотографирует окно ещё раз после отдельного подтверждения.
    let frame = desktop::watch_capture(&t, &Halt::default()).expect("Кадр GDI");
    let before = frame.rgb;
    let (w, h) = before.dimensions();
    let sink = fs::File::create_new(lab.scene.join("window.png")).unwrap();
    PngEncoder::new(sink)
        .write_image(before.as_raw(), w, h, ExtendedColorType::Rgb8)
        .unwrap();
    assert_eq!(desktop::foreground().unwrap(), t);
    lab.click("Получить кадр окна");
    check(lab, "window", Some(75050), true);
    let after = desktop::watch_capture(&t, &Halt::default()).unwrap();
    assert_eq!(before.as_raw(), after.rgb.as_raw());
    lab.log(
        "independent",
        json!({"application":"Win32 GDI","frame":"window.png","unchanged":true}),
    );
}
