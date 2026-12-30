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
fn one_changed_digit_outside_the_hit_revokes_even_an_inflight_result() {
    let read = |png: &[u8]| {
        let rgb = image::load_from_memory(png).unwrap().to_rgb8();
        Arc::new(Frame::new(rgb, [0, 0, 520, 330], Instant::now()).unwrap())
    };
    // Only the second row changes, from Отчёт 54525 to Отчёт 54523.
    let first = read(include_bytes!("../../data/window-row/unique-number.png"));
    let later = read(include_bytes!("../../data/window-row/duplicate-number.png"));
    let goal = "Отчёт 54523";
    let mut v = answer(TAG + 1);
    v["label"] = json!(goal);
    v["bbox"] = json!([71. / 520., 52. / 330., 172. / 520., 70. / 330.]);
    let start = || {
        let mut w = window();
        w.rect = [4, 70, 524, 400];
        let mut s = Session::new(w, goal.into());
        s.next(first.clone());
        s.request(TAG + 1, 1).unwrap();
        s
    };
    let mut s = start();
    s.receive(&v).unwrap();
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    let (hit, proof) = s.confirmation(Instant::now()).unwrap();
    assert!(proof.matches_hit(&first, &hit));
    assert!(!proof.matches_hit(&later, &hit));
    s.next(later.clone());
    assert!(s.evidence.is_none() && s.confirmation(Instant::now()).is_none());
    // A change and immediate restoration before a reply must cause a new read.
    let mut s = start();
    s.next(later);
    s.next(first.clone());
    s.receive(&v).unwrap();
    assert!(s.evidence.is_none() && s.stale == 1);
    assert!(s.request(TAG + 2, 1).is_some());
}
#[test]
fn every_channel_is_checked_against_the_original_even_after_gradual_drift() {
    for channel in 0..3 {
        let mut s = start();
        for delta in [8, 17, 18] {
            let mut changed = image(0, 0);
            let rgb = &mut Arc::get_mut(&mut changed).unwrap().rgb;
            rgb.get_pixel_mut(399, 279).0[channel] -= delta;
            s.next(changed);
            assert_eq!(s.evidence.is_some(), delta <= 17);
        }
    }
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
    // Drive both sides of the single-digit regression through the real
    // local OCR worker too. This test never sends native input.
    let goal = "Отчёт 54523";
    let mut s = Session::new(window(), goal.into());
    let unique = include_bytes!("../../data/window-row/unique-number.png").as_slice();
    let duplicate = include_bytes!("../../data/window-row/duplicate-number.png").as_slice();
    for (i, png) in [unique, duplicate, unique].into_iter().enumerate() {
        let rgb = image::load_from_memory(png).unwrap().to_rgb8();
        s.next(Arc::new(
            Frame::new(rgb, [0, 0, 520, 330], Instant::now()).unwrap(),
        ));
        assert!(s.evidence.is_none());
        let seq = TAG + 50 + i as u64;
        assert!(worker.send(s.request(seq, 10).unwrap()));
        let event = receive("camera");
        assert_eq!(event["seq"], seq);
        assert_eq!(event["safe"], i != 1);
        s.receive(&event).unwrap();
        let proof = s.evidence.as_ref().unwrap();
        assert_eq!(matches!(proof.answer, Answer::Found(_)), i != 1);
    }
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
        field_checked: false,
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

fn routed() -> Watch {
    let mut w = Watch::default();
    let mut route = route::Route::default();
    route.text = "Каталог\nИмя | Name".into();
    route.plan().unwrap();
    assert!(route.select(1, 1));
    w.route = Some(route);
    w.open = true;
    w.permit = true;
    w.begin(window(), &Context::default());
    assert_eq!(w.session.as_ref().unwrap().goal, GOAL);
    w
}

#[test]
fn route_requires_new_evidence_after_each_separate_keypress() {
    let mut w = routed();
    let old = w.stream;
    w.session = Some(start());
    w.session.as_mut().unwrap().clicked = Some(Instant::now());
    w.after_click(None, Receipt::Step(route::Change::Stable));
    assert!(w.active() && w.permit && w.stream > old);
    let s = w.session.as_ref().unwrap();
    assert_eq!(s.goal, "Name");
    assert!(s.latest.is_none() && s.evidence.is_none() && s.pending.is_none());
    assert!(s.confirmation(Instant::now()).is_none());
    w.approve(Instant::now(), None);
    assert!(w.session.as_ref().unwrap().clicked.is_none());
    let mut stale = answer(w.seq);
    stale["stream"] = json!(old);
    w.receive(&stale, None);
    assert!(w.session.as_ref().unwrap().evidence.is_none());
    w.session.as_mut().unwrap().clicked = Some(Instant::now());
    w.after_click(None, Receipt::Step(route::Change::Stable));
    assert!(w.open && !w.active() && !w.permit && w.route.as_ref().unwrap().complete());
    w.permit = true;
    w.begin(window(), &Context::default());
    assert!(!w.active() && !w.permit);
}

#[test]
fn f8_retains_the_list_but_revokes_every_capture_and_click_permission() {
    let mut w = routed();
    let mut next = window();
    next.handle += 1;
    w.session = Some(start());
    w.reselect(None);
    assert!(w.open && !w.active() && !w.permit && w.route.is_some());
    w.begin(next.clone(), &Context::default());
    assert!(!w.active());
    w.permit = true;
    w.begin(next.clone(), &Context::default());
    assert!(w.active());
    w.session.as_mut().unwrap().clicked = Some(Instant::now());
    w.reselect(None);
    assert!(w.route.as_ref().unwrap().needs_review);
    w.permit = true;
    w.begin(next.clone(), &Context::default());
    assert!(!w.active() && !w.permit);
    w.route.as_mut().unwrap().review(false);
    w.permit = true;
    w.begin(next.clone(), &Context::default());
    assert!(w.active());
    w.emergency().interrupt();
    w.tick(&Context::default(), None, Some(&next));
    assert!(!w.open && !w.active() && w.route.is_none());
}

#[test]
fn a_rejected_preflight_and_a_lost_post_click_frame_are_distinct() {
    for cause in [
        route::Change::Unclear,
        route::Change::Detached,
        route::Change::Stable,
    ] {
        let mut w = routed();
        w.session.as_mut().unwrap().clicked = Some(Instant::now());
        if cause == route::Change::Stable {
            // Simulate a hover race rejected during validation, before input.
            w.reject(None, frame::CHANGED.into());
        } else {
            w.after_click(None, Receipt::Step(cause));
        }
        assert!(!w.active() && !w.permit);
        let r = w.route.as_ref().unwrap();
        assert_eq!(r.done(), 0);
        assert_eq!(r.needs_review, cause != route::Change::Stable);
        assert_eq!(w.take_detach().is_some(), cause != route::Change::Unclear);
    }
}

#[test]
fn route_editor_is_reachable_without_granting_frame_access() {
    use crate::pages::layout_tests::{click, draw, fixture, text_rect};
    use crate::Page;
    for (x, y) in [(892., 832.), (1100., 780.)] {
        let size = egui::vec2(x, y);
        let (ctx, mut app) = fixture(Page::Desk);
        app.state.target = Some(window());
        app.state.pix = false;
        app.feed.open = true;
        let _ = draw(&ctx, &mut app, size, vec![]);
        let out = draw(&ctx, &mut app, size, vec![]);
        click(&ctx, &mut app, size, text_rect(&out, "Маршрут").center());
        assert!(app.feed.route.is_some() && !app.feed.permit);
        app.feed.route.as_mut().unwrap().text = "Имя | Name\nСписок".into();
        let out = draw(&ctx, &mut app, size, vec![]);
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Проверить список").center(),
        );
        let out = draw(&ctx, &mut app, size, vec![]);
        text_rect(&out, "Начать просмотр");
        text_rect(
            &out,
            "Разрешить кадры этого окна до конца маршрута или остановки",
        );
        assert!(!app.feed.active() && !app.feed.permit);
        app.feed.permit = true;
        click(&ctx, &mut app, size, text_rect(&out, "Name").center());
        assert_eq!(app.feed.route.as_ref().unwrap().goal(), Some("Name"));
        assert!(!app.feed.active() && !app.feed.permit && !app.state.pix);
        app.emergency_stop();
        assert!(app.feed.route.is_none() && !app.feed.open);
    }
}

#[test]
fn changed_pixels_discard_keypress_and_all_previous_evidence() {
    let mut s = start();
    let old = Instant::now();
    s.clicked = Some(old);
    s.evidence.as_mut().unwrap().shown = Some(old);
    let fresh = image(0, 42);
    s.recheck(fresh.clone());
    assert!(s.rechecked && s.clicked.is_none() && s.pending.is_none());
    assert_eq!(s.goal, GOAL);
    assert!(s.evidence.is_none() && s.texture.is_none());
    assert!(Arc::ptr_eq(s.latest.as_ref().unwrap(), &fresh));
    assert!(s.confirmation(old).is_none());
    assert!(s.request(TAG + 2, 2).is_some());
    let mut answer = answer(TAG + 2);
    answer["bbox"] = json!([0.305, 0.28, 0.465, 0.38]);
    s.receive(&answer).unwrap();
    assert!(s.confirmation(old).is_none());
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    assert!(s.confirmation(old).is_none());
    assert!(s.confirmation(Instant::now()).is_some());
}

#[test]
fn a_preflight_repaint_keeps_the_view_and_requires_new_evidence_and_f10() {
    let mut s = start();
    let mut stream = 34;
    let old_press = Instant::now();
    s.clicked = Some(old_press);
    s.after_veto(&mut stream, image(0, 16)).unwrap();
    assert!(s.rechecked && stream == 35);
    assert!(s.clicked.is_none() && s.evidence.is_none() && s.texture.is_none());
    assert_eq!(s.win, window());
    assert_eq!(s.goal, GOAL);
    let packet = s.request(TAG + 2, stream).unwrap();
    assert_eq!(packet["stream"], 35);
    let mut w = Watch::default();
    w.open = true;
    w.permit = true;
    w.stream = stream;
    w.session = Some(s);
    w.seq = TAG + 2;
    let mut reply = answer(w.seq);
    reply["stream"] = json!(34);
    w.receive(&reply, None);
    assert!(w.session.as_ref().unwrap().pending.is_some());
    reply["stream"] = json!(35);
    reply["bbox"] = json!([0.24, 0.28, 0.40, 0.38]);
    w.receive(&reply, None);
    let s = w.session.as_mut().unwrap();
    assert!(s.confirmation(Instant::now()).is_none());
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    assert!(s.confirmation(old_press).is_none());
    assert!(s.confirmation(Instant::now()).is_some());
    w.emergency().interrupt();
    w.tick(&Context::default(), None, Some(&window()));
    assert!(!w.active() && !w.permit);
}

#[test]
fn veto_without_matching_window_geometry_or_attempt_is_never_reusable() {
    let mut stream = 3;
    let mut s = start();
    assert!(s.after_veto(&mut stream, image(0, 24)).is_err());
    for mode in 0..4 {
        let mut s = start();
        s.clicked = Some(Instant::now());
        let mut next = image(0, 23);
        let frame = Arc::get_mut(&mut next).unwrap();
        match mode {
            0 => frame.client[1] += 2,
            1 => frame.rgb = RgbImage::new(420, 280),
            2 => frame.at -= FRESH,
            _ => s.hint = true,
        }
        assert!(s.after_veto(&mut stream, next).is_err());
        assert!(!s.rechecked && stream == 3);
    }
}

#[test]
fn manual_open_never_accepts_f10_even_on_an_exact_high_confidence_hit() {
    for goal in ["Open", "Открыть"] {
        let mut w = routed();
        let mut s = Session::new(window(), goal.into());
        s.next(image(0, 0));
        s.request(TAG + 1, 1).unwrap();
        let mut v = answer(TAG + 1);
        v["label"] = json!(goal);
        s.receive(&v).unwrap();
        let e = s.evidence.as_mut().unwrap();
        assert!(matches!(e.answer, Answer::Found(_)));
        e.shown = Some(Instant::now());
        assert!(s.manual() && s.confirmation(Instant::now()).is_none());
        w.session = Some(s);
        w.approve(Instant::now(), None);
        assert!(w.session.as_ref().unwrap().clicked.is_none());
        assert!(w.note.contains("вручную"));
    }
}

#[test]
fn a_manual_step_a_recheck_and_f8_cannot_grant_practice_open() {
    let dialog = Target {
        app: "notepad.exe".into(),
        class: "#32770".into(),
        title: "Open".into(),
        ..window()
    };
    let mut w = routed();
    let r = w.route.as_mut().unwrap();
    r.text = "PLAN.TXT\nOpen".into();
    r.plan().unwrap();
    r.receipt(route::Change::Unclear);
    r.review(true);
    w.reselect(None);
    w.permit = true;
    w.begin(dialog.clone(), &Context::default());
    let s = w.session.as_mut().unwrap();
    assert!(s.manual());
    s.selected = practice::Selection::new(&dialog, "PLAN.TXT");
    assert!(!s.manual());
    s.recheck(image(0, 0));
    assert!(s.manual());
    s.selected = practice::Selection::new(&dialog, "PLAN.TXT");
    w.reselect(None);
    w.permit = true;
    w.begin(dialog.clone(), &Context::default());
    assert!(w.session.as_ref().unwrap().manual());
    let s = w.session.as_mut().unwrap();
    s.selected = practice::Selection::new(&dialog, "PLAN.TXT");
    s.clicked = Some(Instant::now());
    w.reject(None, practice::MANUAL_OPEN.into());
    let r = w.route.as_ref().unwrap();
    assert_eq!(r.done(), 1);
    assert!(!r.needs_review);
}

#[test]
fn an_open_dialog_disappearing_or_repainting_never_proves_the_file_opened() {
    for response in [
        route::Change::Detached,
        route::Change::Stable,
        route::Change::Unclear,
    ] {
        let dialog = Target {
            app: "notepad.exe".into(),
            class: "#32770".into(),
            title: "Открытие файла".into(),
            ..window()
        };
        let mut w = routed();
        let r = w.route.as_mut().unwrap();
        r.text = "PLAN.TXT\nОткрыть".into();
        r.plan().unwrap();
        r.receipt(route::Change::Stable);
        let mut s = Session::new(dialog.clone(), "Открыть".into());
        s.selected = practice::Selection::new(&dialog, "PLAN.TXT");
        assert!(s.selected.is_some());
        s.clicked = Some(Instant::now());
        w.session = Some(s);
        w.after_click(None, Receipt::Step(response));
        assert!(w.open && !w.active() && !w.permit);
        assert!(w.note.contains("Проверь"));
        assert_eq!(w.take_detach(), Some(String::new()));
        let r = w.route.as_mut().unwrap();
        assert!(r.needs_review && !r.complete() && r.done() == 1);
        r.review(true);
        assert!(r.complete());
    }
}

#[test]
fn semantic_result_is_visible_but_never_authorizes_f10() {
    let mut s = Session::new(window(), "поле ввода".into());
    s.hint = true;
    s.next(image(0, 0));
    let p = s.request(TAG + 8, 5).unwrap();
    assert_eq!(p["hint"], true);
    let v = json!({"hint":true,"found":true,"safe":false,"unique":false,"protected":false,
            "source":"field","bbox":[0.2,0.28,0.36,0.38],"confidence":0.97});
    s.receive(&v).unwrap();
    assert!(s.manual());
    let proof = s.evidence.as_mut().unwrap();
    assert!(matches!(proof.answer, Answer::Hint(_, "Поле", _)));
    proof.shown = Some(Instant::now());
    assert!(s.confirmation(Instant::now()).is_none());
    let mut invalid = answer(TAG + 8);
    invalid["hint"] = json!(true);
    assert!(!matches!(
        Answer::read(&invalid, GOAL, &image(0, 0)),
        Answer::Found(_)
    ));
    s.recheck(image(0, 0));
    assert!(s.hint);
    s.request(TAG + 9, 5).unwrap();
    s.receive(&invalid).unwrap();
    assert!(s.evidence.as_ref().unwrap().answer.bounds().is_none());
    assert!(s.confirmation(Instant::now()).is_none());
    for (k, bad) in [
        ("source", json!("unknown")),
        ("confidence", json!(1.01)),
        ("bbox", json!([-0.1, 0., 0.4, 0.3])),
        ("unique", json!(true)),
        ("protected", json!(true)),
        ("safe", json!(true)),
    ] {
        let mut badhint = v.clone();
        badhint[k] = bad;
        assert!(Answer::hint(&badhint, &image(0, 0)).bounds().is_none());
    }
}

#[test]
fn control_hints_drop_after_frame_change_focus_loss_or_window_switch() {
    for (source, caption) in [
        ("control-field", "Поле ввода"),
        ("control-arrow", "Стрелка"),
        ("control-select", "Стрелка списка"),
        ("control-check", "Флажок"),
        ("control-radio", "Переключатель"),
    ] {
        for cause in ["frame", "focus", "window"] {
            let ctx = Context::default();
            let mut watch = Watch::default();
            watch.open = true;
            watch.permit = true;
            watch.hint = true;
            watch.query = "Поле «Город»".into();
            watch.begin(window(), &ctx);
            let s = watch.session.as_mut().unwrap();
            s.next(image(0, 0));
            let reply = json!({
                "hint":true,"found":true,"safe":false,"unique":false,"protected":false,
                "source":source,"bbox":[0.20,0.28,0.36,0.38],"confidence":0.99
            });
            s.request(TAG + 1, watch.stream).unwrap();
            s.receive(&reply).unwrap();
            let proof = s.evidence.as_mut().unwrap();
            assert!(matches!(proof.answer, Answer::Hint(_, label, _) if label == caption));
            proof.shown = Some(Instant::now());
            assert!(s.confirmation(Instant::now()).is_none());
            assert!(!matches!(
                Answer::read(&reply, GOAL, &image(0, 0)),
                Answer::Found(_)
            ));
            let mut disguised = answer(TAG + 1);
            disguised["source"] = json!(source);
            assert!(matches!(
                Answer::read(&disguised, GOAL, &image(0, 0)),
                Answer::Blocked(_)
            ));
            if cause == "frame" {
                s.next(image(0, 52));
                assert!(s.evidence.is_none());
                s.request(TAG + 2, watch.stream).unwrap();
                s.next(image(0, 0));
                s.receive(&reply).unwrap();
                assert!(s.evidence.is_none() && s.stale == 1);
                assert!(s.confirmation(Instant::now()).is_none());
                continue;
            }
            if cause == "focus" {
                // The native lane reports an unavailable foreground window.
                watch.reject(None, "Окно потеряло фокус.".into());
            } else {
                let mut alternate = window();
                alternate.handle += 1;
                watch.tick(&ctx, None, Some(&alternate));
            }
            assert!(!watch.active() && !watch.permit && !watch.open);
            assert!(!watch.hint && watch.query.is_empty());
        }
    }
}

#[test]
fn f9_is_reserved_only_while_work_is_in_progress_and_discards_queued_confirmation() {
    use crate::{pages::layout_tests::fixture, Page};
    use std::sync::{atomic::Ordering::Acquire, mpsc};
    let (ctx, mut app) = fixture(Page::Desk);
    app.state.target = Some(window());
    app.feed.open = true;
    app.feed.query = GOAL.into();
    app.refresh_stop_key();
    assert!(!app.state.need_stop_key.load(Acquire));
    app.feed.permit = true;
    app.feed.begin(window(), &ctx);
    app.refresh_stop_key();
    assert!(app.state.need_stop_key.load(Acquire));
    let (tx, rx) = mpsc::channel();
    app.shortcuts = rx;
    tx.send((2, Instant::now())).unwrap();
    app.state.halt.interrupt();
    app.tick();
    app.refresh_stop_key();
    assert!(app.shortcuts.try_recv().is_err());
    assert!(!app.state.need_stop_key.load(Acquire));
    assert!(!app.feed.active() && !app.feed.permit && app.feed.query.is_empty());
    app.state.emitting = true;
    app.refresh_stop_key();
    assert!(app.state.need_stop_key.load(Acquire));
    app.emergency_stop();
    app.refresh_stop_key();
    assert!(!app.state.need_stop_key.load(Acquire));
}

#[test]
fn list_contrast_rejects_empty_fill_and_one_rule() {
    let mut rgb = RgbImage::from_pixel(210, 150, Rgb([244, 244, 244]));
    let area = [20, 20, 190, 110];
    assert!(!frame::list_ink(&rgb, area));
    for x in 22..185 {
        rgb.put_pixel(x, 20, Rgb([0, 0, 0]));
        rgb.put_pixel(x, 60, Rgb([18, 18, 18]));
        rgb.put_pixel(x, 126, Rgb([0, 0, 0]));
    }
    assert!(!frame::list_ink(&rgb, area));
    for x in (41..101).step_by(5) {
        for y in 40..49 {
            rgb.put_pixel(x, y, Rgb([25, 25, 25]));
        }
    }
    assert!(frame::list_ink(&rgb, area));
    assert!(!frame::list_ink(&rgb, [0, 0, 99999, 300]));
    assert!(!frame::list_ink(&rgb, [200, 130, 80, 90]));
    assert!(!frame::list_ink(&rgb, [120, 20, 200, 100]));
}

fn unpainted() -> Arc<Frame> {
    let mut frame = image(0, 0);
    Arc::get_mut(&mut frame).unwrap().paint_pending = true;
    frame
}

#[test]
fn preview_ignores_empty_lists_without_blocking_recovery_or_exact_mode() {
    let mut s = Session::new(window(), GOAL.into());
    s.hint = true;
    s.next(unpainted());
    assert!(s.waiting_for_paint());
    assert!(s.request(TAG, 20).is_none());
    assert_eq!(s.queries, 0);
    s.next(image(0, 0));
    assert!(!s.waiting_for_paint());
    assert!(s.request(TAG + 1, 20).is_some());
    s.next(unpainted());
    s.receive(
        &json!({"hint":true,"found":true,"safe":false,"unique":false,"protected":false,
                      "source":"control-check","bbox":[0.20,0.28,0.36,0.38],"confidence":0.99}),
    )
    .unwrap();
    assert!(s.evidence.is_none() && s.stale == 1);
    s.painting = Some(Instant::now() - frame::PAINT_BUDGET);
    s.next(unpainted());
    assert!(!s.waiting_for_paint());
    assert!(s.due >= s.latest.as_ref().unwrap().at + QUIET);
    assert!(s.request(TAG + 2, 20).is_none());
    assert!(s.evidence.is_none());
    s.next(image(0, 0));
    assert!(s.request(TAG + 3, 20).is_some());
    let mut exact = Session::new(window(), GOAL.into());
    exact.next(unpainted());
    assert!(exact.request(TAG, 22).is_some());
}

#[test]
fn preview_never_reuses_a_late_answer_after_an_empty_frame() {
    let mut s = Session::new(window(), GOAL.into());
    s.hint = true;
    s.next(image(0, 0));
    assert!(s.request(TAG, 20).is_some());
    s.next(unpainted());
    s.next(image(0, 0));
    assert!(!s.waiting_for_paint());
    s.receive(
        &json!({"hint":true,"found":true,"safe":false,"unique":false,"protected":false,
        "source":"control-check","bbox":[0.20,0.28,0.36,0.38],"confidence":0.99}),
    )
    .unwrap();
    assert!(s.evidence.is_none() && s.stale == 1);
    assert!(s.request(TAG + 1, 20).is_some());
}

#[test]
fn transferring_a_caption_never_carries_a_grant_pixels_or_an_old_answer() {
    let ctx = Context::default();
    let mut w = routed();
    let r = w.route.as_mut().unwrap();
    r.text = "Сведения | Каталог\n@1\n@1".into();
    r.plan().unwrap();
    assert!(r.select(0, 1));
    let old_stream = w.stream;
    w.session = Some(start());
    w.session.as_mut().unwrap().clicked = Some(Instant::now());
    w.after_click(None, Receipt::Step(route::Change::Stable));
    assert!(w.open && !w.active() && !w.permit && w.halt.stopped());
    assert!(w.take_detach().is_some());
    let mut next = window();
    next.handle += 12;
    next.title = "Другая форма".into();
    // A stale target or a simulated button without a fresh F8 is insufficient.
    w.permit = true;
    w.begin(next.clone(), &ctx);
    assert!(!w.active() && !w.permit);
    w.reselect(None);
    w.selected_after_f8(&next);
    assert!(w.awaiting_selection(&window()));
    let mut moved = next.clone();
    moved.rect[0] += 1;
    assert!(w.awaiting_selection(&moved));
    w.permit = true;
    w.begin(next.clone(), &ctx);
    assert!(w.chosen_for_step.is_none());
    assert!(w.active() && w.permit && w.stream > old_stream);
    let s = w.session.as_mut().unwrap();
    assert_eq!(s.goal, GOAL);
    assert!(s.selected.is_none() && s.evidence.is_none() && s.latest.is_none() && !s.hint);
    assert!(s.confirmation(Instant::now()).is_none());
    let seq = TAG + 42;
    w.seq = seq;
    s.next(image(0, 17));
    let fresh = s.request(seq, w.stream).unwrap();
    assert_eq!(fresh["target"], GOAL);
    assert!(!fresh.to_string().contains("Сведения"));
    let mut old = answer(seq);
    old["stream"] = json!(old_stream);
    w.receive(&old, None);
    assert!(w.session.as_ref().unwrap().evidence.is_none());
    w.approve(Instant::now(), None);
    assert!(w.session.as_ref().unwrap().clicked.is_none());
    w.session.as_mut().unwrap().clicked = Some(Instant::now());
    w.after_click(None, Receipt::Step(route::Change::Stable));
    assert!(!w.active() && !w.permit && w.take_detach().is_some());
    assert!(w.awaiting_selection(&next));
    w.reselect(None);
    w.selected_after_f8(&next);
    w.close(None);
    assert!(w.route.is_none() && w.chosen_for_step.is_none() && !w.open);
}

#[test]
fn transfer_button_and_explicit_start_are_reachable_in_the_route_ui() {
    use crate::pages::layout_tests::{click, draw, fixture, text_rect};
    use crate::Page;
    let size = egui::vec2(892., 832.);
    let (ctx, mut app) = fixture(Page::Desk);
    app.state.target = Some(window());
    app.feed.open = true;
    let r = app.feed.route.get_or_insert_with(route::Route::default);
    r.text = "Atlas | Gold".into();
    draw(&ctx, &mut app, size, vec![]);
    let out = draw(&ctx, &mut app, size, vec![]);
    click(&ctx, &mut app, size, text_rect(&out, "Из шага 1").center());
    let r = app.feed.route.as_mut().unwrap();
    assert_eq!(r.text, "Atlas | Gold\n@1");
    r.plan().unwrap();
    assert!(r.select(0, 1));
    r.receipt(route::Change::Stable);
    let out = draw(&ctx, &mut app, size, vec![]);
    text_rect(&out, "В другом окне найти «Gold» из шага 1");
    text_rect(&out, "Нажми F8 в нужном окне. Предыдущий доступ завершён.");
    assert!(!app.feed.permit && !app.feed.active());
    app.feed.reselect(None);
    app.feed.selected_after_f8(&window());
    let out = draw(&ctx, &mut app, size, vec![]);
    text_rect(&out, "Разрешить кадры и найти подпись");
    assert!(!app.feed.permit && !app.feed.active());
    app.emergency_stop();
    assert!(app.feed.route.is_none() && app.feed.chosen_for_step.is_none());
}

#[test]
fn transferred_label_requires_fresh_client_pixels_even_after_a_transient_duplicate() {
    let mut s = Session::new(window(), GOAL.to_owned());
    s.transfer = true;
    s.next(unpainted());
    assert!(s.request(TAG, 20).is_none());
    s.next(image(0, 0));
    assert!(s.request(TAG + 1, 20).is_some());
    let mut changed = image(0, 0);
    Arc::get_mut(&mut changed)
        .unwrap()
        .rgb
        .put_pixel(311, 170, Rgb([0, 0, 0]));
    s.next(changed.clone());
    s.next(image(0, 0));
    s.receive(&answer(TAG + 1)).unwrap();
    assert!(s.evidence.is_none() && s.stale == 1);
    assert!(s.request(TAG + 2, 20).is_some());
    s.receive(&answer(TAG + 2)).unwrap();
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    assert!(s.confirmation(Instant::now()).unwrap().0.transferred);
    let mut title = image(0, 0);
    Arc::get_mut(&mut title)
        .unwrap()
        .rgb
        .put_pixel(91, 1, Rgb([0, 0, 0]));
    s.next(title);
    assert!(s.confirmation(Instant::now()).is_some());
    s.next(changed);
    assert!(s.confirmation(Instant::now()).is_none());
    assert!(s.evidence.is_none());
    s.recheck(unpainted());
    assert!(s.transfer && s.request(TAG + 3, 20).is_none());
}

#[test]
fn guide_requires_recent_visible_pixels_and_is_cancelled_on_revocation() {
    let mut feed = Watch::default();
    feed.open = true;
    feed.permit = true;
    feed.auto_say = true;
    feed.session = Some(start());
    assert_eq!(feed.take_guide_line(), None);
    assert!(!feed.guide_phrase("покажи стрелкой и нажми"));
    let s = feed.session.as_mut().unwrap();
    let p = s.evidence.as_ref().unwrap().returned;
    s.guide.visible = Some(p);
    assert_eq!(feed.take_guide_line(), Some("Посмотри вверху слева."));
    assert_eq!(feed.take_guide_line(), None);
    assert!(feed.guide_phrase("где цель"));
    assert_eq!(feed.take_guide_line(), Some("Посмотри вверху слева."));
    assert!(feed.guide_phrase("где цель"));
    let s = feed.session.as_mut().unwrap();
    s.latest = Some(image(1, 0));
    assert_eq!(feed.take_guide_line(), None);
    let s = feed.session.as_mut().unwrap();
    s.latest = Some(image(0, 0));
    assert!(feed.guide_phrase("где цель"));
    feed.emergency().interrupt();
    assert_eq!(feed.take_guide_line(), None);
    assert!(!feed.guide_phrase("приблизь"));
}
#[test]
fn queued_guide_disarms_both_a_just_visible_hit_and_stale_f10() {
    let mut s = start();
    let p = s.evidence.as_mut().unwrap();
    s.guide.visible = Some(p.returned);
    p.shown = Some(Instant::now());
    let pressed = Instant::now();
    assert!(s.confirmation(pressed).is_some());
    let mut feed = Watch::default();
    feed.open = true;
    feed.permit = true;
    feed.session = Some(s);
    feed.lane = Some(Lane::new(|| {}));
    assert!(feed.guide_phrase("приблизь"));
    let s = feed.session.as_mut().unwrap();
    assert!(s.guide.showing);
    assert!(s.confirmation(pressed).is_none());
    assert!(s.confirmation(Instant::now()).is_none());
    assert!(s.request(TAG + 2, 1).is_none());
    assert!(s.latest.is_none() && s.evidence.is_none() && s.guide.visible.is_none());
    feed.close(None);
    assert!(!feed.active());
}

#[test]
fn barge_in_interrupts_location_without_losing_approved_pixels() {
    let (_, mut app) = crate::pages::layout_tests::fixture(crate::Page::Desk);
    app.feed = Watch::default();
    app.feed.open = true;
    app.feed.permit = true;
    app.feed.stream = 9;
    app.feed.session = Some(start());
    let s = app.feed.session.as_mut().unwrap();
    s.guide.visible = Some(s.evidence.as_ref().unwrap().returned);
    app.state.mic = true;
    app.sound.set_input(7);
    app.state.token = 12;
    app.state.emitting = true;
    app.state.guide_voice = Some((12, 9));
    for (event, body) in [("voicing", ""), ("partial", "где"), ("heard", "Где цель?")] {
        app.audio_event(json!({"event":event,"text":body,"id":114,"generation":7}));
    }
    assert_eq!(app.feed.guide_stream(), Some(9));
    assert!(!app.state.emitting);
    assert_eq!(app.state.guide_voice, None);
    assert_eq!(app.feed.take_guide_line(), Some("Посмотри вверху слева."));
    assert_eq!(app.state.token, 13);
    assert!(app.state.lines.is_empty());
    assert!(app.feed.session.as_ref().unwrap().clicked.is_none());
    // No audio from an old stream should continue under another window.
    app.state.guide_voice = Some((13, 9));
    app.state.emitting = true;
    app.feed.emergency().interrupt();
    app.tick_guide();
    assert!(!app.state.emitting);
    assert_eq!(app.state.token, 14);
}
