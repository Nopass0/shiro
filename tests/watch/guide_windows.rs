//! Exercise the full selected-window pipeline, not a test-only rendering
//! path. Keep the owned window's PrintWindow and the actual alpha layer.
//! Composite those for evidence, without screenshotting a shared desktop.
use super::*;

fn shown() -> bool {
    unsafe {
        FindWindowW(w!("ShiroInkV1"), None).ok().is_some_and(|h| {
            let mut pid = 0;
            GetWindowThreadProcessId(h, Some(&mut pid));
            pid == std::process::id() && IsWindowVisible(h).as_bool()
        })
    }
}

fn composited(img: &image::RgbImage) -> (image::RgbImage, usize) {
    let mut rgb = img.clone();
    let layer = crate::ink::fixture::LAYER.lock().unwrap().take().unwrap();
    let [l, t, r, b] = layer.rect;
    assert!(l >= 0 && t >= 0 && r <= rgb.width() as i32 && b <= rgb.height() as i32);
    assert_eq!(layer.argb.len(), ((r - l) * (b - t)) as usize);
    let mut altered = 0;
    for (i, v) in layer.argb.iter().copied().enumerate() {
        let alpha = v >> 24;
        if alpha == 0 {
            continue;
        }
        let x = l + i as i32 % (r - l);
        let y = t + i as i32 / (r - l);
        let p = rgb.get_pixel_mut(x as u32, y as u32);
        for (k, shift) in [16, 8, 0].into_iter().enumerate() {
            let fg = (v >> shift) & 255;
            p.0[k] = (fg + ((255 - alpha) * u32::from(p.0[k]) + 127) / 255).min(255) as u8;
        }
        altered += 1;
    }
    (rgb, altered)
}
#[test]
#[ignore = "dedicated disposable Windows desktop with OCR and the owned fixture"]
fn stream_guide_win32() {
    let (ctx, worker, out, _) = lab();
    let mut feed = Watch::default();
    let (owner, win) = Owned::start(0);
    let start = Instant::now();
    feed.open = true;
    feed.permit = true;
    feed.query = "Atlas 42".into();
    feed.auto_say = true;
    feed.begin(win.clone(), &ctx);
    let mut info = Vec::new();
    let mut line = None;
    let mut last_query = 0;
    for (name, phrase) in [("arrow", "покажи стрелкой"), ("zoom", "покажи крупнее")]
    {
        let begin = Instant::now();
        let (src, bounds, ocr, query) = loop {
            pump(&ctx, &mut feed, &win, &worker);
            draw_preview(&ctx, &mut feed, &win, &worker);
            let s = feed.session.as_ref().expect("stream closed");
            if let Some(p) = s.evidence.as_ref() {
                if p.shown.is_some() && p.returned.elapsed() < VALID {
                    assert!(p.answer.bounds().is_some());
                    break (
                        s.latest.as_ref().unwrap().clone(),
                        p.answer.bounds().unwrap(),
                        p.ocr_ms,
                        s.queries,
                    );
                }
            }
            assert!(begin.elapsed() < Duration::from_secs(20), "OCR timed out");
            std::thread::sleep(Duration::from_millis(12));
        };
        assert!(query > last_query);
        last_query = query;
        let preview = start.elapsed().as_millis();
        if line.is_none() {
            line = Some(feed.take_guide_line().unwrap());
        }
        assert_eq!(feed.take_guide_line(), None);
        assert_eq!(owner.selection(&win), 0);
        assert!(!shown());
        let called = Instant::now();
        assert!(feed.guide_phrase(phrase));
        // A stray approval after requesting a magnifier cannot be queued.
        let s = feed.session.as_ref().unwrap();
        assert!(s.guide.showing && s.evidence.is_none() && s.latest.is_none());
        feed.approve(Instant::now(), Some(&worker));
        loop {
            pump(&ctx, &mut feed, &win, &worker);
            let s = feed.session.as_ref().expect("guide closed");
            assert!(s.clicked.is_none() && s.evidence.is_none());
            if s.capture.is_none() && s.guide.showing && shown() {
                break;
            }
            assert!(called.elapsed() < Duration::from_secs(2), "missing overlay");
            std::thread::sleep(Duration::from_millis(6));
        }
        let delay = called.elapsed().as_millis();
        assert_eq!(unsafe { GetForegroundWindow() }, HWND(win.handle as _));
        let (display, pixels) = composited(&src.rgb);
        assert!(pixels > 180);
        let [l, t, r, b] = bounds;
        let w = src.rgb.width() as f32;
        let h = src.rgb.height() as f32;
        // The overlay must not cover the characters it points to.
        for y in (t * h).round() as u32..(b * h).round() as u32 {
            for x in (l * w).round() as u32..(r * w).round() as u32 {
                assert_eq!(display.get_pixel(x, y), src.rgb.get_pixel(x, y));
            }
        }
        if name == "zoom" {
            assert!(pixels > 14_500);
            // The nearby hard negative must stay readable as well.
            for y in (0.528 * h) as u32..(0.58 * h) as u32 {
                for x in (0.646 * w) as u32..(0.834 * w) as u32 {
                    assert_eq!(display.get_pixel(x, y), src.rgb.get_pixel(x, y));
                }
            }
        }
        src.rgb
            .save(out.join(format!("guide-{name}-before.png")))
            .unwrap();
        display.save(out.join(format!("guide-{name}.png"))).unwrap();
        assert_eq!(owner.selection(&win), 0);
        info.push(
            json!({"kind":name,"command":phrase,"preview_ms":preview,"guide_delay_ms":delay,
            "alpha_pixels":pixels,"bounds":bounds,"ocr_ms":ocr,"queries":query,"clicks":0}),
        );
        if name == "zoom" {
            feed.emergency().interrupt();
            feed.tick(&ctx, Some(&worker), Some(&win));
            assert!(!feed.active());
            let stopped = Instant::now();
            while shown() {
                assert!(stopped.elapsed() < Duration::from_millis(700));
                std::thread::sleep(Duration::from_millis(8));
            }
        }
    }
    assert!(!shown());
    assert_eq!(owner.selection(&win), 0);
    drop(worker);
    let r = json!({"fixture":true,"frames":info,"direction":line.unwrap(),"emergency_stop":true,
        "method":"Private PrintWindow of owned child composed with real UpdateLayeredWindow premultiplied pixels."});
    fs::write(
        out.join("guide.json"),
        serde_json::to_vec_pretty(&r).unwrap(),
    )
    .unwrap();
}
