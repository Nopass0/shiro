//! Explicit, process-isolated Win32 test. The child owns its standard dialog
//! and list. No input, shell folder, desktop DC, network access or user files.

use super::*;
use std::process::Child;
use windows::Win32::{
    Foundation::HINSTANCE,
    System::LibraryLoader::GetModuleHandleW,
    UI::Controls::{
        InitCommonControlsEx, ICC_LISTVIEW_CLASSES, INITCOMMONCONTROLSEX, LVCF_TEXT, LVCF_WIDTH,
        LVCOLUMNW, LVIF_TEXT, LVITEMW, LVM_DELETEALLITEMS, LVM_INSERTCOLUMNW, LVM_INSERTITEMW,
        LVS_LIST, LVS_REPORT, WC_LISTVIEWW,
    },
};

const CHANGE: u32 = WM_APP + 110;
const LIST_ID: i32 = 407;

unsafe fn contents(dialog: HWND, filled: bool) {
    let Ok(list) = GetDlgItem(Some(dialog), LIST_ID) else {
        return;
    };
    let _ = SendMessageW(list, LVM_DELETEALLITEMS, None, None);
    if filled {
        for i in 0..5 {
            let mut text: Vec<_> = format!("Example row {:03}.txt", i * 13)
                .encode_utf16()
                .chain([0])
                .collect();
            let item = LVITEMW {
                mask: LVIF_TEXT,
                iItem: i,
                pszText: PWSTR(text.as_mut_ptr()),
                ..Default::default()
            };
            let _ = SendMessageW(
                list,
                LVM_INSERTITEMW,
                None,
                Some(LPARAM((&item as *const LVITEMW) as isize)),
            );
        }
    }
    let _ = RedrawWindow(
        Some(list),
        None,
        None,
        RDW_INVALIDATE | RDW_UPDATENOW | RDW_ERASE | RDW_ALLCHILDREN,
    );
    let _ = GdiFlush();
}

unsafe extern "system" fn procedure(dialog: HWND, message: u32, w: WPARAM, _: LPARAM) -> isize {
    match message {
        CHANGE => {
            let _ = KillTimer(Some(dialog), 2);
            contents(dialog, false);
            if w.0 == 1 {
                SetTimer(Some(dialog), 2, 200, None);
            }
            1
        }
        WM_TIMER if w.0 == 2 => {
            let _ = KillTimer(Some(dialog), 2);
            contents(dialog, true);
            1
        }
        WM_TIMER if w.0 == 1 => {
            PostQuitMessage(0);
            1
        }
        _ => 0,
    }
}

#[repr(C, align(4))]
struct Template {
    dialog: DLGTEMPLATE,
    // No menu, predefined dialog class, blank title, no extra font data.
    unused: [u16; 3],
}

#[test]
#[ignore = "used internally by the win32 list readiness probe"]
fn owned_delayed_dialog() {
    if std::env::var_os("SHIRO_OWN_LIST_TEST").is_none() {
        return;
    }
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        assert!(InitCommonControlsEx(&INITCOMMONCONTROLSEX {
            dwSize: size_of::<INITCOMMONCONTROLSEX>() as u32,
            dwICC: ICC_LISTVIEW_CLASSES,
        })
        .as_bool());
        let instance: HINSTANCE = GetModuleHandleW(None).unwrap().into();
        let template = Template {
            dialog: DLGTEMPLATE {
                style: (WS_POPUP | WS_CAPTION | WS_SYSMENU).0,
                x: 12,
                y: 12,
                cx: 280,
                cy: 160,
                ..Default::default()
            },
            unused: [0; 3],
        };
        let dialog = CreateDialogIndirectParamW(
            Some(instance),
            &template.dialog,
            None,
            Some(procedure),
            LPARAM::default(),
        )
        .unwrap();
        let details = std::env::var("SHIRO_OWN_LIST_TEST").as_deref() == Ok("details");
        let list = CreateWindowExW(
            Default::default(),
            WC_LISTVIEWW,
            w!(""),
            WS_CHILD | WS_VISIBLE | WINDOW_STYLE(if details { LVS_REPORT } else { LVS_LIST }),
            12,
            14,
            320,
            150,
            Some(dialog),
            Some(HMENU(LIST_ID as usize as *mut _)),
            Some(instance),
            None,
        )
        .unwrap();
        if details {
            for (i, label) in ["Document name", "Size"].iter().enumerate() {
                let mut text: Vec<_> = label.encode_utf16().chain([0]).collect();
                let column = LVCOLUMNW {
                    mask: LVCF_TEXT | LVCF_WIDTH,
                    cx: if i == 0 { 200 } else { 80 },
                    pszText: PWSTR(text.as_mut_ptr()),
                    ..Default::default()
                };
                assert_eq!(
                    SendMessageW(
                        list,
                        LVM_INSERTCOLUMNW,
                        Some(WPARAM(i)),
                        Some(LPARAM((&column as *const LVCOLUMNW) as isize)),
                    )
                    .0,
                    i as isize
                );
            }
        }
        contents(dialog, false);
        let _ = ShowWindow(dialog, SW_SHOWNORMAL);
        let _ = SetForegroundWindow(dialog);
        let _ = UpdateWindow(dialog);
        // Foreground may be assigned before ShowWindow returns on Windows.
        // Signal readiness only after showing the child and painting its list.
        SetWindowTextW(dialog, w!("Shiro synthetic list")).unwrap();
        assert_ne!(SetTimer(Some(dialog), 1, 18000, None), 0);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            let _ = DispatchMessageW(&msg);
        }
        let _ = DestroyWindow(dialog);
    }
}

struct Fixture(Child);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn owned_window(child: &Fixture) -> Target {
    let until = Instant::now() + Duration::from_secs(5);
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        loop {
            let h = GetForegroundWindow();
            let mut pid = 0;
            GetWindowThreadProcessId(h, Some(&mut pid));
            if pid == child.0.id()
                && class(h) == "#32770"
                && IsWindowVisible(h).as_bool()
                && !IsIconic(h).as_bool()
                && GetDlgItem(Some(h), LIST_ID).is_ok_and(|list| IsWindowVisible(list).as_bool())
            {
                if let Ok(target) = get(h) {
                    if target.pid == child.0.id()
                        && target.title == "Shiro synthetic list"
                        && h == GetForegroundWindow()
                    {
                        return target;
                    }
                }
            }
            assert!(
                Instant::now() < until,
                "fixture not visible, ready and in foreground after 5 seconds"
            );
            std::thread::sleep(Duration::from_millis(15));
        }
    }
}

fn reset_list(target: &Target, delayed: bool) {
    unchanged(target).unwrap();
    unsafe {
        assert!(
            SendMessageTimeoutW(
                hwnd(target),
                CHANGE,
                WPARAM(usize::from(delayed)),
                LPARAM::default(),
                SMTO_ABORTIFHUNG | SMTO_BLOCK,
                500,
                None
            )
            .0 != 0
        );
    }
}

#[test]
#[ignore = "requires a dedicated Windows desktop, only uses windows of its own test process"]
fn preview_list_readiness_win32() {
    preview_own_list(false);
}

#[test]
#[ignore = "requires a dedicated Windows desktop, only uses windows of its own test process"]
fn preview_list_readiness_win32_details() {
    preview_own_list(true);
}

fn preview_own_list(details: bool) {
    let child = Fixture(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "desktop::native::stream::paint_windows::owned_delayed_dialog",
                "--test-threads=1",
            ])
            .env(
                "SHIRO_OWN_LIST_TEST",
                if details { "details" } else { "rows" },
            )
            .spawn()
            .unwrap(),
    );
    let win = owned_window(&child);
    let halt = Halt::default();
    // Only the pristine full-row report list is eligible for a second
    // check. Do not send any input or selection message in this test.
    unsafe {
        use windows::Win32::UI::Controls::{
            LVM_SETEXTENDEDLISTVIEWSTYLE, LVS_EX_CHECKBOXES, LVS_EX_FULLROWSELECT,
            LVS_EX_ONECLICKACTIVATE, LVS_EX_TRACKSELECT,
        };
        let list = GetDlgItem(Some(hwnd(&win)), LIST_ID).unwrap();
        let mut owner = 0;
        GetWindowThreadProcessId(list, Some(&mut owner));
        assert_eq!(owner, child.0.id());
        let selectable = LVS_EX_FULLROWSELECT;
        for style in [
            selectable,
            selectable | LVS_EX_ONECLICKACTIVATE,
            selectable | LVS_EX_CHECKBOXES,
            selectable | LVS_EX_TRACKSELECT,
            0,
        ] {
            SendMessageW(
                list,
                LVM_SETEXTENDEDLISTVIEWSTYLE,
                Some(WPARAM(0)),
                Some(LPARAM(style as isize)),
            );
            assert_eq!(ordinary_list(&win, list), details && style == selectable);
        }
    }
    if details {
        unsafe {
            let list = GetDlgItem(Some(hwnd(&win)), LIST_ID).unwrap();
            let header =
                FindWindowExW(Some(list), None, w!("SysHeader32"), PCWSTR::null()).unwrap();
            assert!(IsWindowVisible(header).as_bool());
        }
    }
    reset_list(&win, false);
    let blank = watch_capture(&win, &halt).unwrap();
    assert!(blank.paint_pending, "blank list was reported as visible");
    reset_list(&win, true);
    let start = Instant::now();
    let fresh = inspect_pixels(&win, &halt, blank.rgb).unwrap();
    let loaded = start.elapsed();
    assert!(!waiting_for_list(&win, &fresh));
    assert!(!watch_capture(&win, &halt).unwrap().paint_pending);

    reset_list(&win, false);
    let empty = watch_capture(&win, &halt).unwrap();
    assert!(empty.paint_pending);
    let retry = empty.rgb.clone();
    let start = Instant::now();
    let error = inspect_pixels(&win, &halt, empty.rgb)
        .err()
        .expect("empty list accepted");
    let timeout = start.elapsed();
    assert!(error.contains("Список пуст"));
    assert!(timeout >= crate::watch::frame::PAINT_BUDGET && timeout < Duration::from_secs(4));

    let f9 = halt.clone();
    let interrupted = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        let stamp = Instant::now();
        f9.interrupt();
        stamp
    });
    let status = inspect_pixels(&win, &halt, retry);
    let cancelled = interrupted.join().unwrap().elapsed();
    assert!(status
        .err()
        .expect("interrupt ignored")
        .contains("остановлено"));
    assert!(cancelled < Duration::from_millis(350));
    eprintln!(
        "list details={details} ready_ms={} blank_refused_ms={} interrupt_ms={}",
        loaded.as_millis(),
        timeout.as_millis(),
        cancelled.as_millis()
    );
}
