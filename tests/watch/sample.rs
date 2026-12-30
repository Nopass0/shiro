use super::*;
use image::{Rgb, RgbImage};

fn target() -> Target {
    Target {
        handle: 41,
        pid: 82,
        title: "Тренировка".into(),
        app: "demo.exe".into(),
        class: "Sample".into(),
        rect: [10, 10, 430, 310],
    }
}

fn photo(slots: &[u32]) -> Arc<Frame> {
    let mut img = RgbImage::from_pixel(420, 300, Rgb([243, 245, 249]));
    for &x in slots {
        for j in 0..28 {
            for i in 0..28 {
                let stem = i < 4 || j > 23;
                let cross = (8..12).contains(&j) && i < 18;
                if stem || cross || (i > 20 && j < 8) {
                    img.put_pixel(x + i, 100 + j, Rgb([35, 58, 88]));
                }
            }
        }
    }
    Arc::new(Frame::new(img, [0, 18, 420, 300], Instant::now()).unwrap())
}

fn activate() -> Watch {
    let mut view = Watch::default();
    view.open = true;
    view.hint = true;
    view.by_sample = true;
    view.permit = true;
    view.begin(target(), &Context::default());
    let s = view.session.as_mut().unwrap();
    assert!(s.manual());
    let img = photo(&[88]);
    s.next(img.clone());
    assert!(s.request(TAG + 18, 1).is_none());
    assert!(s.sample.as_mut().unwrap().learn(&img, [82, 94, 122, 134]));
    assert!(s.request(TAG + 19, 1).is_none());
    view
}

#[test]
fn sample_frame_has_no_ocr_packet_or_input_path() {
    let mut view = activate();
    let s = view.session.as_mut().unwrap();
    let next = photo(&[294]);
    let job = s.sample_job().unwrap();
    let result = job.run(&next).unwrap();
    assert_eq!(result.decision, Decision::Precise([288, 94, 328, 134]));
    s.next(next.clone());
    s.apply_sample(result);
    let proof = s.evidence.as_mut().unwrap();
    let Answer::Hint([l, t, r, b], _, _) = proof.answer else {
        panic!("expected hint");
    };
    assert!((l * 420. - 288.).abs() < 0.01 && (t * 300. - 94.).abs() < 0.01);
    assert!((r * 420. - 328.).abs() < 0.01 && (b * 300. - 134.).abs() < 0.01);
    proof.shown = Some(Instant::now());
    assert!(s.sample_job().unwrap().run(&next).is_none());
    assert!(s.confirmation(Instant::now()).is_none());
    view.approve(Instant::now(), None);
    assert!(view.session.as_ref().unwrap().clicked.is_none());
    view.close(None);
    assert!(view.session.is_none() && !view.permit && !view.by_sample);
}

#[test]
fn duplicate_and_late_answer_revoke_every_hint() {
    let mut view = activate();
    let s = view.session.as_mut().unwrap();
    let next = photo(&[200, 300]);
    let job = s.sample_job().unwrap();
    let result = job.run(&next).unwrap();
    assert_eq!(result.decision, Decision::Ambiguous);
    s.next(next.clone());
    s.apply_sample(result);
    assert!(s.evidence.as_ref().unwrap().answer.bounds().is_none());
    let later = job.run(&photo(&[200])).unwrap();
    s.clear_sample();
    s.apply_sample(later);
    assert!(s.sample_job().is_none() && s.evidence.is_none());
    assert!(!s.sample.as_mut().unwrap().learn(&next, [1, 14, 37, 68]));
    assert!(!s.sample.as_mut().unwrap().learn(&next, [105, 99, 151, 141]));
    assert!(!s.sample.as_mut().unwrap().learn(&next, [100, 88, 370, 188]));
    assert!(!s
        .sample
        .as_mut()
        .unwrap()
        .learn(&next, [200, 108, 203, 125]));
    assert!(s.sample.as_mut().unwrap().learn(&next, [194, 94, 234, 134]));
    s.apply_sample(job.run(&next).unwrap());
    assert!(s.evidence.is_none());
    let mut stale = photo(&[200]);
    Arc::get_mut(&mut stale).unwrap().at = Instant::now() - FRESH - Duration::from_millis(10);
    assert!(!s
        .sample
        .as_mut()
        .unwrap()
        .learn(&stale, [194, 94, 234, 134]));
    assert!(s.sample_job().is_none());
}

#[test]
fn sample_revoked_for_changed_window_and_disallows_route() {
    let ctx = Context::default();
    let mut view = activate();
    let mut different = target();
    different.pid += 1;
    view.tick(&ctx, None, Some(&different));
    assert!(!view.active() && !view.permit);
    for kind in 0..4 {
        let mut view = Watch::default();
        view.open = true;
        view.hint = kind != 0;
        view.by_sample = true;
        view.permit = true;
        let mut win = target();
        if kind == 1 {
            view.form = Some(FormRole::Row);
        }
        if kind == 2 {
            view.route = Some(route::Route::default());
        }
        if kind == 3 {
            win.title = "Windows Security".into();
        }
        view.begin(win, &ctx);
        assert!(!view.active() && !view.permit);
    }
}

#[test]
fn sample_rect_drag_from_egui_preview_and_escape() {
    use egui::{CentralPanel, Event, Modifiers, PointerButton, RawInput, Sense};
    let ctx = Context::default();
    let image = photo(&[88]);
    let mut state = Demonstration::default();
    let mut bounds = Rect::NOTHING;
    let draw = |state: &mut Demonstration, events: Vec<Event>, view: &Arc<Frame>| {
        let mut frame = Rect::NOTHING;
        let _ = ctx.run(
            RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(800., 600.))),
                events,
                ..Default::default()
            },
            |ctx| {
                CentralPanel::default().show(ctx, |ui| {
                    let (outer, response) = ui.allocate_exact_size(vec2(520., 300.), Sense::drag());
                    frame = Rect::from_center_size(outer.center(), vec2(420., 300.));
                    state.drag(&response, frame, view);
                });
            },
        );
        frame
    };
    for _ in 0..2 {
        bounds = draw(&mut state, vec![], &image);
    }
    let origin = bounds.min + vec2(82., 94.);
    let end = bounds.min + vec2(122., 134.);
    let press = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    draw(
        &mut state,
        vec![Event::PointerMoved(origin), press(origin, true)],
        &image,
    );
    draw(&mut state, vec![Event::PointerMoved(end)], &image);
    draw(&mut state, vec![press(end, false)], &image);
    assert!(state.learned());
    draw(
        &mut state,
        vec![Event::PointerMoved(end), press(end, true)],
        &image,
    );
    draw(&mut state, vec![Event::PointerMoved(origin)], &image);
    draw(
        &mut state,
        vec![Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }],
        &image,
    );
    draw(&mut state, vec![press(origin, false)], &image);
    assert!(!state.learned());
}
