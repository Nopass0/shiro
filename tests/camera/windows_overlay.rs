//! Explicit opt-in only. Verifies our own GDI cells in an isolated session,
//! with a synthetic feed and no media device.
use super::*;

#[test]
#[ignore = "Temporarily shows four markers on the primary monitor of an isolated test desktop"]
fn win32_marker_popup() {
    assert_eq!(std::env::var("SHIRO_MARKER_LAB").as_deref(), Ok("1"));
    let monitor = monitors().into_iter().find(|v| v.primary).unwrap();
    let owner = unsafe {
        let h = CreateWindowExW(
            WS_EX_TOOLWINDOW,
            w!("STATIC"),
            w!("Shiro · Marker test"),
            WS_POPUP | WS_VISIBLE,
            30,
            30,
            310,
            80,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let _ = SetForegroundWindow(h);
        Popup(h)
    };
    let ctx = egui::Context::default();
    let feed = Arc::new(Feed {
        halt: Default::default(),
        want: AtomicBool::new(true),
        latest: std::sync::Mutex::new(None),
        repaint: ctx,
    });
    let producer = feed.clone();
    let code = monitor.pattern;
    let observer = std::thread::spawn(move || {
        let started = Instant::now();
        let h = loop {
            if let Ok(h) = unsafe { FindWindowW(CLASS, None) } {
                break h;
            }
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "marker window missing"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let mut pid = 0;
        unsafe {
            GetWindowThreadProcessId(h, Some(&mut pid));
        }
        assert_eq!(pid, std::process::id());
        std::thread::sleep(Duration::from_millis(400));
        unsafe {
            let dc = GetDC(Some(h));
            let mut mismatches = 0;
            code.cells(|x, y, n, white| {
                mismatches += usize::from(
                    GetPixel(dc, x + n / 2, y + n / 2).0 != if white { 0x00ffffff } else { 0 },
                );
            });
            let _ = ReleaseDC(Some(h), dc);
            assert_eq!(mismatches, 0);
        }
        std::thread::sleep(Duration::from_millis(790));
        producer.publish(crate::camera::tests::pattern(80, 60));
    });
    let measured = sample(monitor, &feed, &AtomicBool::new(false));
    observer.join().unwrap();
    let (pattern, shot) = measured.unwrap();
    assert_eq!(pattern, code);
    assert_eq!((shot.w, shot.h), (80, 60));
    assert!(unsafe { FindWindowW(CLASS, None) }.is_err());
    assert_eq!(unsafe { GetForegroundWindow() }, owner.0);
    println!("GDI {:?}, 144 cells, popup closed", pattern.size);
    // A cancelled session can neither display nor reuse a captured frame.
    feed.halt.interrupt();
    assert!(sample(monitor, &feed, &AtomicBool::new(false)).is_err());
    assert!(unsafe { FindWindowW(CLASS, None) }.is_err());
}
