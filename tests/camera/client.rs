// Synthetic pixels and egui events only. No test enumerates a real camera.
#[path = "captions.rs"]
mod captions;

use super::*;
use crate::{
    pages::layout_tests::{click, draw, fixture, text_rect},
    theme::rgb,
    Page,
};
use egui::{vec2, Shape};
use frame::Layout;

pub(super) const QUAD: Quad = [[0.12, 0.12], [0.86, 0.22], [0.92, 0.83], [0.15, 0.93]];

pub(super) fn pattern(w: usize, h: usize) -> Image {
    let mut rgb = vec![128; w * h * 3];
    rgb[..3].copy_from_slice(&[239, 31, 21]);
    Image {
        w,
        h,
        rgb,
        at: Instant::now(),
    }
}

pub(super) fn fake(cam: &mut Camera, ctx: &Context, image: Image) -> Arc<Feed> {
    cam.halt.renew();
    let feed = Arc::new(Feed {
        halt: cam.halt.clone(),
        want: AtomicBool::new(true),
        latest: Mutex::new(None),
        repaint: ctx.clone(),
    });
    let stop = feed.halt.clone();
    let thread = std::thread::spawn(move || {
        while !stop.stopped() {
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(vec![])
    });
    cam.thread = Some(Job {
        thread,
        feed: feed.clone(),
        streaming: true,
        connecting: Some(Instant::now()),
    });
    cam.devices = vec![Device {
        label: "Камера макета длинное название ".repeat(3),
        ..Default::default()
    }];
    feed.publish(image);
    cam.poll();
    feed
}

fn answer(seq: u64) -> Value {
    json!({"event":"camera","seq":seq,"text":"Экран","ocr":"Видимый текст",
        "quad":QUAD,"objects":[{"label":"Заголовок","confidence":0.91,"bbox":[0.13,0.18,0.34,0.24]}],
        "ms":81.7,"error":null})
}

#[test]
fn rgb32_orientation_pitch_and_rotation() {
    for reverse in [false, true] {
        let mut bytes = vec![0xD0; 7 + 32];
        for (y, pixels) in [[1u8, 2, 3], [4, 5, 6]].into_iter().enumerate() {
            let offset = 7 + 16 * if reverse { 1 - y } else { y };
            for (x, n) in pixels.into_iter().enumerate() {
                bytes[offset + 4 * x..offset + 4 * x + 4].copy_from_slice(&[n + 20, n + 10, n, 55]);
            }
        }
        for (degrees, expected) in [
            (0, [1, 2, 3, 4, 5, 6]),
            (90, [4, 1, 5, 2, 6, 3]),
            (180, [6, 5, 4, 3, 2, 1]),
            (270, [3, 6, 2, 5, 1, 4]),
        ] {
            let info = Layout {
                w: 3,
                h: 2,
                stride: if reverse { -16 } else { 16 },
                degrees,
            };
            let first = 7 + info.first().unwrap();
            let dst = unsafe { info.unpack(bytes.as_ptr(), bytes.len(), first) }.unwrap();
            assert_eq!(
                (dst.w, dst.h),
                if degrees % 180 == 0 { (3, 2) } else { (2, 3) }
            );
            let rgb: Vec<u8> = expected
                .into_iter()
                .flat_map(|n| [n, n + 10, n + 20])
                .collect();
            assert_eq!(dst.rgb, rgb);
        }
    }
}

#[test]
fn malformed_pitches_rotations_and_truncation_fail_before_copy() {
    let src = [0u8; 24];
    let info = Layout {
        w: 3,
        h: 2,
        stride: 12,
        degrees: 0,
    };
    for (spec, bytes, offset) in [
        (info, 23, 0),
        (info, 24, 1),
        (info, 24, usize::MAX),
        (Layout { stride: 11, ..info }, 24, 0),
        (
            Layout {
                stride: -12,
                ..info
            },
            24,
            0,
        ),
        (
            Layout {
                stride: i32::MIN,
                ..info
            },
            24,
            0,
        ),
        (
            Layout {
                degrees: 45,
                ..info
            },
            24,
            0,
        ),
        (Layout { h: 0, ..info }, 24, 0),
        (
            Layout {
                w: usize::MAX,
                ..info
            },
            24,
            0,
        ),
    ] {
        assert!(unsafe { spec.unpack(src.as_ptr(), bytes, offset) }.is_none());
    }
    assert!(unsafe { info.unpack(std::ptr::null(), 24, 0) }.is_none());
    assert!(Size::Full.accepts(1920, 1080) && Size::Full.accepts(1080, 1920));
    assert!(Size::Hd.accepts(720, 1280) && !Size::Hd.accepts(1280, 721));
    assert!(!Size::Full.accepts(1081, 1920) && !Size::Full.accepts(0, 480));
}

#[test]
fn one_slot_one_request_exact_wire_pixels_and_cancel() {
    let mut cam = Camera::default();
    let feed = fake(&mut cam, &Context::default(), pattern(32, 24));
    assert!(!cam.shot.repeat);
    assert!(cam.request(true).is_none());
    assert!(cam.request(false).is_none()); // Worker requires both sides >= 32.
    for w in 640..648 {
        feed.publish(pattern(w, 64));
    }
    cam.poll();
    assert_eq!(cam.shot.live.as_ref().unwrap().w, 647);
    cam.shot.select();
    cam.shot.pts = QUAD.to_vec();
    cam.shot.target = "Глава 5".into();
    let p = cam.request(false).unwrap();
    assert!(p.get("id").is_none());
    assert_eq!(p["seq"], 1);
    assert_eq!(p["quad"], json!(QUAD));
    assert_eq!(p["repeat"], false);
    assert_eq!(p["target"], "Глава 5");
    assert_eq!(
        STANDARD.decode(p["rgb"].as_str().unwrap()).unwrap(),
        pattern(647, 64).rgb
    );
    assert!(cam.request(false).is_none());
    cam.receive(&answer(2));
    assert!(cam.shot.pending.is_some() && cam.shot.scene.is_none());
    let mut wrong = answer(1);
    wrong["id"] = json!(99);
    cam.receive(&wrong);
    assert!(cam.shot.scene.is_none());
    cam.receive(&answer(1));
    assert_eq!(cam.shot.scene.as_ref().unwrap().ms, Some(82));
    assert!(cam.shot.due.is_none());
    cam.shot.repeat = true;
    assert!(cam.request(true).is_none());
    feed.publish(pattern(840, 120));
    cam.poll();
    assert_eq!(cam.shot.displayed().unwrap().w, 647);
    assert_eq!(cam.request(true).unwrap()["width"], 840);
    let cancel = cam.stop().unwrap();
    assert_eq!(cancel, json!({"cmd":"camera","op":"cancel","seq":2}));
    cam.receive(&answer(2));
    feed.publish(pattern(520, 480));
    assert!(feed.latest.lock().unwrap().is_none());
    assert!(
        cam.shot.scene.is_none() && cam.shot.target.is_empty() && cam.shot.displayed().is_none()
    );
    assert!(!cam.shot.repeat && cam.shot.pts.is_empty() && cam.shot.texture.is_none());
}

#[test]
fn full_hd_fits_worker_readline_limit() {
    let mut cam = Camera::default();
    fake(&mut cam, &Context::default(), pattern(1080, 1920));
    cam.shot.target = "Ш".repeat(220);
    let p = cam.request(false).unwrap();
    assert!(p["quad"].is_null());
    assert_eq!(p["target"].as_str().unwrap().chars().count(), 128);
    assert_eq!(p["rgb"].as_str().unwrap().len(), 8_294_400);
    assert!(serde_json::to_vec(&p).unwrap().len() + 1 < 13_000_001);
}

#[test]
fn no_selected_device_never_starts() {
    let mut c = Camera::default();
    c.start(&Context::default(), false);
    assert!(c.thread.is_none() && !c.active());
    assert!(c.request(false).is_none());
    assert!(c.stop().is_none());
}

#[cfg(not(windows))]
#[test]
fn disabled_backend_returns_a_notice() {
    let mut c = Camera::default();
    c.start(&Context::default(), true);
    let deadline = Instant::now() + Duration::from_secs(2);
    while c.thread.is_some() && Instant::now() < deadline {
        std::thread::yield_now();
        c.poll();
    }
    assert!(c.thread.is_none() && !c.active());
    assert!(c.note.contains("Windows"));
}

#[test]
fn shape_and_observation_validation() {
    assert!(valid_quad(&QUAD));
    for q in [
        [QUAD[0], QUAD[2], QUAD[1], QUAD[3]],
        [QUAD[1], QUAD[2], QUAD[3], QUAD[0]],
        [QUAD[0], QUAD[1], QUAD[2], QUAD[0]],
        [[0., 0.], [1.1, 0.], [1., 1.], [0., 1.]],
        [[0., 0.], [1., f32::NAN], [1., 1.], [0., 1.]],
    ] {
        assert!(!valid_quad(&q));
    }
    let mut v = answer(4);
    v["objects"][0]["bbox"] = json!([0.4, 0.5, 0.2, 1.2]);
    v["objects"][0]["confidence"] = json!(12);
    v["quad"] = json!([[1., 0.], [0., 0.]]);
    v["text"] = json!("Тест\u{202e}\u{0002}");
    let s = Scene::read(&v);
    assert!(s.quad.is_none() && s.marks[0].bbox.is_none() && s.marks[0].confidence.is_none());
    assert_eq!(s.description, "Тест");
}

#[test]
fn timeout_worker_error_and_failed_send_disable_repeat() {
    let mut cam = Camera::default();
    fake(&mut cam, &Context::default(), pattern(64, 48));
    cam.shot.repeat = true;
    cam.request(true).unwrap();
    cam.shot.pending = Some(Instant::now() - TTL);
    assert_eq!(cam.poll().unwrap()["op"], "cancel");
    cam.receive(&answer(1));
    assert!(!cam.shot.repeat && cam.shot.scene.is_none());
    cam.shot.repeat = true;
    cam.request(false).unwrap();
    cam.receive(&json!({"event":"camera","seq":2,"error":"Сбой"}));
    assert_eq!(cam.note, "Сбой");
    assert!(!cam.shot.repeat && cam.shot.pending.is_none());
    cam.shot.repeat = true;
    let p = cam.request(false);
    cam.issue(None, p);
    assert!(!cam.shot.repeat && cam.shot.pending.is_none());
}

#[test]
fn narrow_camera_controls_and_frozen_click_coordinates() {
    for (size, (w, h)) in [
        (vec2(886., 644.), (640, 360)),
        (vec2(892., 832.), (360, 640)),
        (vec2(1100., 780.), (641, 481)),
    ] {
        let (ctx, mut app) = fixture(Page::Camera);
        let out = draw(&ctx, &mut app, size, vec![]);
        for label in [
            "Найти камеры",
            "Включить камеру",
            "Стоп        F9",
            "Камера выключена",
        ] {
            text_rect(&out, label);
        }
        assert!(app.camera.thread.is_none() && !app.state.mic);
        let feed = fake(&mut app.camera, &ctx, pattern(w, h));
        let out = draw(&ctx, &mut app, size, vec![]);
        for label in [
            "●  Камера включена",
            "Выключить    F9",
            "Указать углы",
            "По меткам",
            "Рассмотреть",
            "Повтор",
            "5 с",
        ] {
            text_rect(&out, label);
        }
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Указать углы").center(),
        );
        assert!(app.camera.shot.marking && !feed.wanted());
        let out = draw(&ctx, &mut app, size, vec![]);
        let preview = out
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                Shape::Rect(bg) if bg.fill == rgb(7, 12, 22) => Some(bg.rect),
                _ => None,
            })
            .unwrap();
        let frame = view::fit(preview.shrink(3.), app.camera.shot.displayed().unwrap());
        if !frame.contains(preview.left_center()) {
            click(&ctx, &mut app, size, preview.left_center());
            assert!(app.camera.shot.pts.is_empty());
        }
        for p in QUAD {
            let pos = frame.min + frame.size() * vec2(p[0], p[1]);
            click(&ctx, &mut app, size, pos);
        }
        let got = app.camera.shot.quad().unwrap();
        for (a, b) in QUAD.iter().flatten().zip(got.iter().flatten()) {
            assert!((a - b).abs() < 0.002);
        }
        let out = draw(&ctx, &mut app, size, vec![]);
        for label in ["Назад", "Авто", "К эфиру", "Область выбрана", "Рассмотреть"]
        {
            text_rect(&out, label);
        }
        assert!(app.state.lines.is_empty() && !app.state.pending);
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Выключить    F9").center(),
        );
        assert!(!app.camera.active() && feed.stopped() && app.camera.shot.texture.is_none());
    }
}

#[test]
fn f9_minimize_and_navigation_purge_pending_scene() {
    for cause in 0..3 {
        let (ctx, mut app) = fixture(Page::Camera);
        let feed = fake(&mut app.camera, &ctx, pattern(320, 240));
        app.camera.shot.repeat = true;
        app.camera.shot.target = "Тест".into();
        app.camera.request(true).unwrap();
        match cause {
            0 => {
                app.camera.emergency().interrupt();
                app.state.halt.interrupt();
                app.tick();
            }
            1 => app.camera.tick(None, true),
            _ => app.navigate(Page::Chat),
        }
        app.camera.receive(&answer(1));
        assert!(feed.stopped() && !app.camera.active() && app.camera.shot.scene.is_none());
        assert!(app.camera.shot.target.is_empty() && app.camera.shot.displayed().is_none());
    }
}

#[test]
fn voice_can_visit_the_page_but_cannot_request_access() {
    let (ctx, mut app) = fixture(Page::Chat);
    app.ask("Широ, включи камеру!", false);
    assert!(app.page == Page::Camera);
    assert!(app.camera.thread.is_none() && app.camera.devices.is_empty());
    assert!(app.state.lines.is_empty() && !app.state.mic && !app.state.system);
    let feed = fake(&mut app.camera, &ctx, pattern(80, 60));
    app.ask("Широ, выключи камеру.", false);
    assert!(feed.stopped() && !app.camera.active());
}

#[test]
fn timeout_and_interrupt_revoke_prior_session() {
    let mut c = Camera::default();
    let feed = fake(&mut c, &Context::default(), pattern(40, 32));
    c.thread.as_mut().unwrap().connecting = Some(Instant::now() - CONNECT);
    c.shot.live = None;
    c.poll();
    assert!(feed.stopped() && !c.active() && c.note.contains("ответила"));
    let mut c = Camera::default();
    let feed = fake(&mut c, &Context::default(), pattern(40, 32));
    let request = c.request(false).unwrap();
    c.emergency().interrupt();
    c.receive(&answer(request["seq"].as_u64().unwrap()));
    c.poll();
    assert!(feed.stopped() && c.shot.scene.is_none() && c.shot.still.is_none());
}

#[test]
fn repeat_is_scheduled_only_after_the_previous_reply() {
    let ctx = Context::default();
    crate::theme::setup(&ctx);
    let mut c = Camera::default();
    let feed = fake(&mut c, &ctx, pattern(80, 60));
    c.shot.repeat = true;
    c.period = 0;
    let packet = c.request(true).unwrap();
    assert!(c.shot.due.is_none() && c.request(true).is_none());
    let start = Instant::now();
    c.receive(&answer(packet["seq"].as_u64().unwrap()));
    assert!(c.shot.due.unwrap() >= start + Duration::from_secs(3));
    feed.publish(pattern(80, 60));
    c.poll();
    let draw = |cam: &mut Camera, focused: bool| {
        let mut op = None;
        let input = egui::RawInput {
            focused,
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                op = cam.ui(ui, true);
            });
        });
        op
    };
    assert!(draw(&mut c, true).is_none());
    c.shot.due = Some(Instant::now());
    assert_eq!(draw(&mut c, true).unwrap()["op"], "inspect");
    assert_eq!(draw(&mut c, false).unwrap()["op"], "cancel");
    assert!(!c.shot.repeat && c.shot.pending.is_none());
}

#[cfg(not(windows))]
#[test]
#[ignore = "Needs the local CPU models, Pillow, OpenCV, and a fresh temporary profile. No camera hardware."]
fn camera_live_ipc() {
    use std::{env, path::PathBuf, process::Command, thread};
    let profile = PathBuf::from(env::var_os("LOCALAPPDATA").expect("throwaway profile"));
    assert!(profile.starts_with(env::temp_dir()) && !profile.exists());
    let chart = Command::new(".venv/bin/python")
        .arg("tests/camera/chart.py")
        .output()
        .unwrap();
    assert!(chart.status.success() && chart.stdout.len() == 1920 * 1080 * 3);
    let size = vec2(892., 832.);
    let (ctx, mut app) = fixture(Page::Camera);
    app.state.ready = false;
    app.state.id = 61;
    app.worker =
        Some(Worker::open(&env::current_dir().unwrap(), false, None, ctx.clone()).unwrap());
    let wait = |app: &mut crate::App, ready: fn(&crate::App) -> bool| {
        let started = Instant::now();
        loop {
            let out = draw(&ctx, app, size, vec![]);
            assert!(app.state.warning.is_empty(), "{}", app.state.warning);
            assert!(app.camera.note.is_empty(), "{}", app.camera.note);
            if ready(app) {
                return out;
            }
            assert!(started.elapsed() < Duration::from_secs(30));
            thread::sleep(Duration::from_millis(20));
        }
    };
    wait(&mut app, |app| app.state.ready);
    fake(
        &mut app.camera,
        &ctx,
        Image {
            at: Instant::now(),
            w: 1920,
            h: 1080,
            rgb: chart.stdout,
        },
    );
    app.camera.shot.target = "Каталог".into();
    for manual in [false, true] {
        if manual {
            app.camera.shot.select();
            app.camera.shot.pts = QUAD.to_vec();
        }
        let out = draw(&ctx, &mut app, size, vec![]);
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Рассмотреть").center(),
        );
        assert!(app.camera.shot.pending.is_some());
        let out = wait(&mut app, |app| {
            app.camera.shot.scene.is_some() && app.camera.shot.pending.is_none()
        });
        text_rect(&out, "На кадре");
        let scene = app.camera.shot.scene.as_ref().unwrap();
        assert!(scene.ocr.contains("Каталог") && scene.quad.is_some());
        if manual {
            assert!(scene.ocr.contains("Учебный экран"));
        }
        let hit = scene
            .marks
            .iter()
            .find(|m| m.label.contains("Каталог"))
            .unwrap();
        let [left, top, right, bottom] = hit.bbox.unwrap();
        assert!(left < 0.28 && right > 0.28 && top < 0.38 && bottom > 0.38);
        println!(
            "manual={manual}, {} OCR fragments, {} ms, confidence {:.4}",
            scene.ocr.lines().count(),
            scene.ms.unwrap(),
            hit.confidence.unwrap()
        );
        assert_eq!(app.state.id, 61);
        assert!(
            !app.state.pending && !app.state.busy && !app.state.mic && app.state.lines.is_empty()
        );
        app.camera.shot.scene = None;
    }
    let packet = app.camera.request(false);
    app.camera.issue(app.worker.as_ref(), packet);
    app.camera.emergency().interrupt();
    app.state.halt.interrupt();
    app.tick();
    assert!(app.camera.shot.displayed().is_none() && app.camera.shot.pending.is_none());
}

#[test]
fn window_preparation_does_not_interrupt_camera_work() {
    let mut camera = Camera::default();
    assert!(camera.idle_for_window());
    camera.shot.pending = Some(Instant::now());
    assert!(!camera.idle_for_window());
    camera.shot.pending = None;
    fake(&mut camera, &Context::default(), pattern(64, 48));
    assert!(!camera.idle_for_window());
    camera.stop();
}

#[test]
fn whole_frame_requires_a_label_and_cannot_repeat_or_reuse_corners() {
    let mut c = Camera::default();
    let feed = fake(&mut c, &Context::default(), pattern(96, 56));
    c.shot.whole_frame = true;
    for invalid in ["", "П.", "  .  ", "..+ %", &"я".repeat(49)] {
        c.shot.target = invalid.into();
        assert!(c.request(false).is_none());
    }
    c.shot.target = "Сводка 215".into();
    c.shot.repeat = true;
    assert!(c.request(false).is_none());
    assert!(c.request(true).is_none());
    c.shot.repeat = false;
    c.shot.pts = QUAD.to_vec();
    assert!(c.request(false).is_none());
    c.shot.pts.clear();
    let packet = c.request(false).unwrap();
    assert_eq!(packet["whole_frame"], true);
    assert_eq!(packet["target"], "Сводка 215");
    assert_eq!(packet["repeat"], false);
    assert!(packet["quad"].is_null() && packet.get("monitor").is_none());
    assert!(c.request(false).is_none());
    c.stop();
    assert!(feed.stopped());
    c.receive(&answer(packet["seq"].as_u64().unwrap()));
    assert!(c.shot.scene.is_none() && c.shot.target.is_empty() && !c.shot.whole_frame);
}

#[test]
fn whole_frame_toggle_clears_stale_marks_and_keeps_default_inspection() {
    let size = vec2(886., 644.);
    let (ctx, mut app) = fixture(Page::Camera);
    fake(&mut app.camera, &ctx, pattern(640, 360));
    app.camera.shot.scene = Some(Scene::read(&answer(1)));
    let out = draw(&ctx, &mut app, size, vec![]);
    click(
        &ctx,
        &mut app,
        size,
        text_rect(&out, "По всему кадру").center(),
    );
    assert!(app.camera.shot.whole_frame && app.camera.shot.scene.is_none());
    let out = draw(&ctx, &mut app, size, vec![]);
    click(&ctx, &mut app, size, text_rect(&out, "Повтор").center());
    assert!(!app.camera.shot.repeat);
    let out = draw(&ctx, &mut app, size, vec![]);
    click(
        &ctx,
        &mut app,
        size,
        text_rect(&out, "По всему кадру").center(),
    );
    assert!(!app.camera.shot.whole_frame);
    app.camera.shot.select();
    app.camera.shot.pts = QUAD.to_vec();
    let packet = app.camera.request(false).unwrap();
    assert_eq!(packet["quad"], json!(QUAD));
    assert!(packet.get("whole_frame").is_none());
    assert!(app.state.lines.is_empty() && !app.state.pending);
}
