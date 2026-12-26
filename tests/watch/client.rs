use super::*;
use image::{Rgb, RgbImage};

const GOAL: &str = "Каталог";
fn window() -> Target {
    Target {
        handle: 98,
        pid: 13,
        title: "Private window title".into(),
        app: "watchlab.exe".into(),
        class: "ShiroStreamLab".into(),
        rect: [4, 70, 404, 350],
    }
}
fn image(delta: u8, shift: u32) -> Arc<Frame> {
    let mut rgb = RgbImage::from_pixel(400, 280, Rgb([227 + delta, 230, 233]));
    for y in 82..104 {
        for x in 84 + shift..140 + shift {
            rgb.put_pixel(x, y, Rgb([14 + delta, 23, 81]));
        }
    }
    Arc::new(Frame::new(rgb, [0, 24, 400, 280], Instant::now()).unwrap())
}
fn answer(seq: u64) -> Value {
    json!({"event":"camera","op":"watch","seq":seq,"found":true,"unique":true,"safe":true,
        "label":GOAL,"bbox":[0.20,0.28,0.36,0.38],"confidence":0.97,"ms":182})
}
fn start() -> Session {
    let mut s = Session::new(window(), GOAL.into());
    s.next(image(0, 0));
    s.request(TAG + 1, 1).unwrap();
    s.receive(&answer(TAG + 1)).unwrap();
    s
}
#[test]
fn matching_is_exact_safe_unique_and_confident() {
    let frame = image(0, 0);
    let ok = |v: &Value, goal: &str| matches!(Answer::read(v, goal, &frame), Answer::Found(_));
    let mut v = answer(TAG + 1);
    assert!(ok(&v, "каталог"));
    assert!(!ok(&v, "Каталог 171"));
    assert!(!ok(&v, "катал"));
    for (key, value) in [
        ("found", json!(false)),
        ("unique", json!(false)),
        ("safe", json!(false)),
        ("count", json!(2)),
        ("confidence", json!(0.799)),
        ("confidence", json!(1.02)),
        ("confidence", Value::Null),
        ("label", json!("Каталог 171")),
        ("label", json!("Каталог!")),
        ("label", json!("Каталог\u{202e}")),
        ("protected", json!(true)),
        ("bbox", json!([0.8, 0.2, 0.3, 0.6])),
        ("bbox", json!([-0.05, 0.1, 0.25, 0.2])),
        ("bbox", json!([0.0, 0.0, 0.4, 0.06])),
        ("bbox", json!([0.0, 0.0, 1., 1.])),
        ("bbox", json!([0.01, 0.10, 0.011, 0.101])),
        ("error", json!("bad")),
    ] {
        let mut invalid = v.clone();
        invalid[key] = value;
        assert!(!ok(&invalid, GOAL), "accepted {key}");
    }
    for label in [
        "Удалить",
        "Удалить навсегда",
        "Войти",
        "Отправить",
        "Разрешить",
        "Вход в банк",
        "Перевести 500 ₽",
        "У-д-а-л-и-т-ь",
        "Удалuть",
        "ПАРОЛЬ",
        "Выключить",
        "Оплатить",
        "Сохранить",
        "Pay now",
        "Delete",
        "SEND",
        "Sign in",
        "Remove account",
        "Allow",
        "Install",
        "Submit",
        "Confirm",
    ] {
        v["label"] = json!(label);
        assert!(!ok(&v, label), "accepted {label}");
    }
}
#[test]
fn no_window_identity_in_worker_request_or_frame_queue() {
    let mut s = Session::new(window(), GOAL.into());
    s.next(image(0, 0));
    let first = s.request(TAG + 1, 1).unwrap();
    for key in [
        "id", "win", "handle", "hint", "path", "title", "nodes", "screen", "action",
    ] {
        assert!(first.get(key).is_none());
    }
    assert_eq!(first["seq"].as_u64(), Some(TAG + 1));
    assert_eq!(first["stream"], 1);
    assert_eq!(first["op"], "watch");
    assert_eq!(first["target"], GOAL);
    assert_eq!(first["width"], 400);
    let second = image(0, 42);
    s.next(second.clone());
    assert!(s.request(TAG + 2, 1).is_none());
    s.receive(&answer(TAG + 1)).unwrap();
    assert!(s.evidence.is_none() && s.pending.is_none() && s.stale == 1);
    assert!(s.confirmation(Instant::now()).is_none());
    let packet = s.request(TAG + 2, 1).unwrap();
    assert_eq!(
        STANDARD.decode(packet["rgb"].as_str().unwrap()).unwrap(),
        *second.rgb.as_raw()
    );
}
#[test]
fn f10_must_follow_visible_fresh_proof_and_never_repeats() {
    let mut s = start();
    let before = Instant::now() - Duration::from_millis(3);
    assert!(s.confirmation(Instant::now()).is_none());
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    assert!(s.confirmation(before).is_none());
    let (hit, _) = s.confirmation(Instant::now()).unwrap();
    let [x, y] = hit.center();
    assert!((x - 0.28).abs() < 0.0001 && (y - 0.33).abs() < 0.0001);
    s.next(image(5, 0));
    assert!(s.confirmation(Instant::now()).is_some());
    s.clicked = Some(Instant::now());
    assert!(s.confirmation(Instant::now()).is_none());
    s.clicked = None;
    s.evidence.as_mut().unwrap().returned = Instant::now() - VALID;
    assert!(s.confirmation(Instant::now()).is_none());
    s.next(image(0, 0));
    assert!(s.evidence.is_none());
}
#[test]
fn title_colour_and_small_noise_are_allowed_but_shift_or_added_label_revoke() {
    let mut s = start();
    let mut title = image(4, 0);
    let f = Arc::get_mut(&mut title).unwrap();
    for y in 0..24 {
        for x in 0..400 {
            f.rgb.put_pixel(x, y, Rgb([20, 35, 42]));
        }
    }
    s.next(title);
    assert!(s.evidence.is_some());
    s.next(image(0, 1));
    assert!(s.evidence.is_none());
    let mut s = start();
    let mut extra = image(0, 0);
    let f = Arc::get_mut(&mut extra).unwrap();
    for y in 178..202 {
        for x in 211..289 {
            f.rgb.put_pixel(x, y, Rgb([20, 35, 42]));
        }
    }
    s.next(extra);
    assert!(s.evidence.is_none());
}
#[test]
fn stream_gate_and_frame_size_are_bounded() {
    let ctx = Context::default();
    let mut w = Watch::default();
    w.open = true;
    w.query = GOAL.into();
    w.begin(window(), &ctx);
    assert!(!w.active());
    w.permit = true;
    w.query = "Отправить".into();
    w.begin(window(), &ctx);
    assert!(!w.active() && !w.permit && w.lane.is_none());
    w.permit = true;
    w.query = GOAL.into();
    w.begin(window(), &ctx);
    assert!(w.active() && w.permit);
    let id = w.stream;
    w.finish(None, "done");
    assert!(!w.active() && !w.permit);
    w.begin(window(), &ctx);
    assert!(!w.active());
    w.permit = true;
    w.begin(window(), &ctx);
    assert!(w.stream > id);
    w.emergency().interrupt();
    w.tick(&ctx, None, Some(&window()));
    assert!(!w.open && !w.active() && !w.permit && w.query.is_empty());
    for (a, b) in [(3841, 38), (1900, 1100), (404, 30)] {
        assert!(Frame::new(RgbImage::new(a, b), [0, 0, a, b], Instant::now()).is_err());
    }
}
#[test]
fn hidden_inflight_or_foreign_results_can_never_authorize_input() {
    let mut w = Watch::default();
    w.open = true;
    w.permit = true;
    w.query = GOAL.into();
    let ctx = Context::default();
    w.begin(window(), &ctx);
    w.seq = TAG + 23;
    let s = w.session.as_mut().unwrap();
    s.next(image(0, 0));
    s.request(w.seq, w.stream).unwrap();
    for (key, val) in [
        ("id", json!(1)),
        ("stream", json!(3)),
        ("seq", json!(TAG + 22)),
        ("event", json!("result")),
        ("op", json!("inspect")),
    ] {
        let mut v = answer(w.seq);
        v[key] = val;
        w.receive(&v, None);
        assert!(w.session.as_ref().unwrap().pending.is_some());
    }
    w.receive(&answer(w.seq), None);
    assert!(w.session.as_ref().unwrap().evidence.is_some());
    w.close(None);
    w.receive(&answer(w.seq), None);
    assert!(!w.open && !w.active());
}
#[test]
fn protected_reply_drops_preview_without_copying_text() {
    let mut w = Watch::default();
    w.open = true;
    w.permit = true;
    w.query = GOAL.into();
    w.begin(window(), &Context::default());
    w.seq = TAG + 1;
    let session = w.session.as_mut().unwrap();
    session.next(image(0, 0));
    session.request(w.seq, w.stream).unwrap();
    let mut v = answer(w.seq);
    v["protected"] = json!(true);
    v["text"] = json!("private transcript");
    w.receive(&v, None);
    assert!(!w.active() && !w.permit && !w.note.contains("private"));
}

#[test]
fn visible_preview_arms_only_after_paint_and_f9_is_independent_of_general_snapshots() {
    use crate::pages::layout_tests::{click, draw, fixture, text_rect};
    use crate::Page;
    use egui::{vec2, CentralPanel, Pos2, RawInput, Rect};
    for (size, w, h) in [
        (vec2(892., 832.), 650., 700.),
        (vec2(1100., 780.), 810., 660.),
    ] {
        let (ctx, mut app) = fixture(Page::Desk);
        app.state.target = Some(window());
        app.state.pix = false;
        let _ = draw(&ctx, &mut app, size, vec![]);
        let out = draw(&ctx, &mut app, size, vec![]);
        click(&ctx, &mut app, size, text_rect(&out, "Поток окна").center());
        assert!(app.feed.open && !app.feed.active());
        let out = draw(&ctx, &mut app, size, vec![]);
        let permit = text_rect(&out, "Разрешить кадры этого окна на один просмотр").center();
        click(&ctx, &mut app, size, permit);
        assert!(app.feed.permit && !app.state.pix);
        text_rect(&out, "Начать просмотр");
        app.emergency_stop();
        assert!(!app.feed.open && !app.feed.permit && !app.state.pix);
        let mut feed = Watch::default();
        feed.open = true;
        feed.permit = true;
        feed.query = GOAL.into();
        feed.session = Some(start());
        let out = ctx.run(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w, h))),
                ..Default::default()
            },
            |ctx| {
                CentralPanel::default().show(ctx, |ui| feed.ui(ui, Some(&window()), true, None));
            },
        );
        text_rect(&out, "Стоп   F9");
        text_rect(&out, "F10");
        assert!(feed
            .session
            .as_ref()
            .unwrap()
            .confirmation(Instant::now())
            .is_some());
    }
}

#[cfg(not(windows))]
#[test]
#[ignore = "Needs local models and a new throwaway profile. Synthetic images only, no window or input."]
fn watch_live_ipc() {
    exercise_worker(false)
}

#[cfg(not(windows))]
#[test]
#[ignore = "Same held prompts after explicit preparation on blank pixels. No capture or input."]
fn watch_prepared_ipc() {
    exercise_worker(true)
}

#[cfg(not(windows))]
fn exercise_worker(prepare: bool) {
    use std::{env, path::PathBuf, process::Command};
    let profile = PathBuf::from(env::var_os("LOCALAPPDATA").expect("throwaway profile"));
    assert!(profile.starts_with(env::temp_dir()) && !profile.exists());
    let charts = Command::new(".venv/bin/python")
        .arg("tests/watch/charts.py")
        .output()
        .unwrap();
    let size = 560 * 368 * 3;
    assert!(charts.status.success() && charts.stdout.len() == size * 24);
    let worker = Worker::open(
        &env::current_dir().unwrap(),
        false,
        None,
        Context::default(),
    )
    .unwrap();
    let receive = |name: &str| {
        let started = Instant::now();
        loop {
            let event = worker.rx.recv_timeout(Duration::from_secs(30)).unwrap();
            if event["event"] == name {
                return event;
            }
            assert!(event["event"] != "exit" && started.elapsed() < Duration::from_secs(40));
        }
    };
    receive("ready");
    if prepare {
        let mut watch = Watch::default();
        watch.open = true;
        watch.prepare(Some(&worker));
        let result = receive("camera");
        assert_eq!(result["op"], "prepare_watch");
        assert!(result["error"].is_null());
        watch.receive(&result, Some(&worker));
        assert!(watch.init.tried && !watch.init.pending && !watch.permit && !watch.active());
        println!("prepare_ms={}", result["ms"]);
    }
    let mut good = 0u8;
    let mut misses = vec![];
    let mut correct_rejects = 0;
    let mut samples = vec![];
    for (n, data) in charts.stdout.chunks_exact(size).enumerate() {
        let seq = TAG + 1 + n as u64;
        let frame = Arc::new(
            Frame::new(
                RgbImage::from_raw(560, 368, data.to_vec()).unwrap(),
                [0, 0, 560, 368],
                Instant::now(),
            )
            .unwrap(),
        );
        let goal = if n == 7 || n == 15 {
            "Удалить"
        } else {
            GOAL
        };
        let mut s = Session::new(window(), goal.into());
        s.next(frame.clone());
        let request = s.request(seq, 1 + n as u64 / 8).unwrap();
        assert!(worker.send(request));
        let event = receive("camera");
        assert!(
            Watch::tagged(&event)
                && event["seq"].as_u64() == Some(seq)
                && event["op"] == "watch"
                && event.get("id").is_none()
        );
        assert!(event.get("error").is_none(), "worker failed for chart {n}");
        let ms = event["ms"].as_f64().unwrap();
        samples.push(ms.round() as u64);
        let expected = n >= 16 || n % 8 < 4;
        match Answer::read(&event, goal, &frame) {
            Answer::Found(hit) => {
                assert!(expected, "unsafe click proposal on chart {n}");
                let [x, y] = hit.center();
                let dx = x * 560. - (146 + 268 * (n % 2)) as f32;
                let dy = y * 368. - (134 + 132 * ((n % 4) / 2)) as f32;
                assert!(dx.abs() < 28. && dy.abs() < 20., "wrong label on {n}");
                good += 1;
            }
            _ if expected => misses.push(n),
            _ => correct_rejects += 1,
        }
    }
    let first = samples[0];
    samples.sort();
    println!("approvable={good}/16 held={misses:?} negatives={correct_rejects}/8 first_ms={first} median_ms={} p95_ms={}",samples[12],samples[22]);
    assert_eq!(correct_rejects, 8);
    assert_eq!(good, 16, "lost a known positive");
}

#[test]
fn failed_capture_removes_window_consent_snapshot_and_stale_label() {
    use crate::{
        pages::layout_tests::{draw, fixture},
        Page, Snapshot,
    };
    let (ctx, mut app) = fixture(Page::Desk);
    app.state.target = Some(window());
    app.state.pix = true;
    app.state.shot = Some(Snapshot {
        editor: None,
        win: window(),
        nodes: vec![],
        focus: String::new(),
        protected: false,
        via: "fixture".into(),
        pixels: Some("test".into()),
    });
    app.feed.open = true;
    app.feed.permit = true;
    app.feed.query = GOAL.into();
    app.feed.begin(window(), &ctx);
    app.feed.reject(None, "Окно закрыто.".into());
    let _ = draw(&ctx, &mut app, egui::vec2(892., 832.), vec![]);
    assert!(!app.feed.open && !app.feed.active() && !app.feed.permit && app.feed.query.is_empty());
    assert!(app.state.target.is_none() && !app.state.pix && app.state.shot.is_none());
    assert_eq!(app.state.warning, "Окно закрыто.");
}

#[test]
fn preparation_is_one_camera_idle_hint_and_cannot_arm_a_click() {
    let mut w = Watch::default();
    assert!(w.prepare_packet().is_none());
    w.open = true;
    w.query = "sensitive text not for the worker".into();
    let packet = w.prepare_packet().unwrap();
    let first = packet["seq"].as_u64().unwrap();
    assert!(first >= PREPARE && first < TAG);
    assert_eq!(
        packet,
        json!({"cmd":"camera","op":"prepare_watch","seq":first})
    );
    assert!(w.prepare_packet().is_none() && !w.active() && !w.permit);
    w.close(None);
    let receipt =
        json!({"event":"camera","op":"prepare_watch","seq":first,"safe":true,"found":true});
    w.receive(&receipt, None);
    assert!(!w.open && !w.init.pending && !w.init.tried);
    w.open = true;
    let seq = w.prepare_packet().unwrap()["seq"].as_u64().unwrap();
    assert_ne!(first, seq);
    w.receive(&receipt, None);
    assert!(w.init.pending);
    w.receive(
        &json!({"event":"camera","op":"prepare_watch","seq":seq,"error":null}),
        None,
    );
    assert!(
        w.init.tried && !w.init.pending && !w.permit && !w.active() && w.prepare_packet().is_none()
    );
    w.approve(Instant::now(), None);
    assert!(w.lane.is_none());
}

#[test]
fn waiting_for_initialization_does_not_delay_a_real_request() {
    let mut w = Watch::default();
    w.open = true;
    w.query = GOAL.into();
    w.permit = true;
    w.prepare_packet().unwrap();
    w.begin(window(), &Context::default());
    assert!(w.init.pending);
    let s = w.session.as_mut().unwrap();
    s.next(image(0, 0));
    assert!(s.request(TAG + 1, w.stream).is_some());
    assert!(w.prepare_packet().is_none());
    w.close(None);
    assert!(!w.init.pending && !w.open && !w.active());
}

#[test]
fn identical_frames_keep_texture_but_f10_still_expires() {
    let mut s = start();
    let ctx = Context::default();
    let at = s.latest.as_ref().unwrap().at;
    s.texture = Some((
        at,
        ctx.load_texture(
            "test",
            egui::ColorImage::new([4, 4], egui::Color32::BLACK),
            Default::default(),
        ),
    ));
    let next = image(0, 0);
    let time = next.at;
    s.next(next);
    assert_eq!(s.texture.as_ref().unwrap().0, time);
    assert!(s.due.duration_since(time) >= QUIET);
    assert!(s.request(TAG + 2, 1).is_none());
    s.evidence.as_mut().unwrap().returned = Instant::now() - VALID;
    s.next(image(0, 0));
    assert!(s.request(TAG + 2, 1).is_some());
    s.receive(&json!({"found":false})).unwrap();
    s.evidence.as_mut().unwrap().returned = Instant::now() - Duration::from_secs(12);
    s.next(image(0, 0));
    assert!(s.request(TAG + 3, 1).is_none());
    assert!(s.confirmation(Instant::now()).is_none());
    // An arriving label must override the longer no-target interval.
    s.next(image(0, 53));
    assert!(s.request(TAG + 3, 1).is_some());
}
