//! Form-only hints are not candidates for an exact-label click.
use super::*;
use image::{Rgb, RgbImage};
use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn selected() -> Target {
    Target {
        handle: 128,
        pid: 1188,
        title: "Тестовый документ".into(),
        app: "paper.exe".into(),
        class: "ShiroPaper".into(),
        rect: [0, 0, 960, 540],
    }
}
fn start(role: FormRole, label: &str) -> Watch {
    let mut app = Watch::default();
    app.open = true;
    app.permit = true;
    app.query = label.into();
    app.hint = true;
    app.form = Some(role);
    app.begin(selected(), &Context::default());
    app
}
fn pixels(rgb: RgbImage) -> Arc<Frame> {
    let (w, h) = rgb.dimensions();
    Arc::new(Frame::new(rgb, [0, 0, w, h], Instant::now()).unwrap())
}
fn sample() -> Arc<Frame> {
    pixels(RgbImage::from_pixel(400, 240, Rgb([200, 210, 220])))
}
fn answer(source: &str) -> Value {
    json!({"hint":true, "found":true, "safe":false, "protected":false, "unique":false,
           "source":source, "label":"1 482,00", "bbox":[0.4,0.48,0.6,0.54], "confidence":0.998})
}

#[test]
fn visible_amount_is_only_a_preview() {
    for good in [
        "1 482,00",
        "1\u{00a0}482.00 ₽",
        "1\u{202f}000\u{202f}221,10",
        "72,01",
        "-80.00 $",
        "+12.20",
        "1234.23€",
    ] {
        assert!(FormRole::Amount.valid(good), "{good}");
        assert!(frame::forbidden(good));
        let mut app = start(FormRole::Amount, good);
        let s = app.session.as_mut().unwrap();
        assert!(s.manual() && s.hint && !s.transfer);
        s.next(sample());
        let request = s.request(TAG + 1, app.stream).unwrap();
        assert_eq!(request["target"], format!("На форме сумма «{good}»"));
        assert_eq!(request["hint"], true);
        let mut result = answer("paper-amount");
        result["label"] = json!(good);
        s.receive(&result).unwrap();
        assert!(matches!(
            s.evidence.as_ref().unwrap().answer,
            Answer::Hint(_, "Сумма", _)
        ));
        assert!(s.confirmation(Instant::now()).is_none());
        app.approve(Instant::now(), None);
        assert!(app.session.as_ref().unwrap().clicked.is_none());
        assert!(app.note.contains("F10 отключён"));
        app.reselect(None);
        assert!(
            !app.active() && !app.hint && app.form.is_none() && !app.permit && app.query.is_empty()
        );
    }
    for bad in [
        "12",
        "12.0",
        "1.003",
        "1 2,34",
        "3 00 000,45",
        "05.04.2025",
        "$1.00",
        "1,20\n",
        "1.22/2",
        "Оплатить 1,00",
        "1.22 «3»",
        "abc",
        "1,23.45",
    ] {
        assert!(!FormRole::Amount.valid(bad), "{bad}");
    }
    for bad in [
        "Удалить",
        "Отправить",
        "Sign in",
        "Пароль",
        "Путь\\x",
        "«Опасно»",
    ] {
        let app = start(FormRole::Button, bad);
        assert!(!app.active() && !app.permit && app.lane.is_none(), "{bad}");
    }
}

#[test]
fn wrong_role_label_or_stale_form_never_reuses_a_hint() {
    for change in ["role", "label", "pixel", "return", "reauthorize"] {
        let mut app = start(FormRole::Amount, "1 482,00");
        let s = app.session.as_mut().unwrap();
        s.next(sample());
        s.request(TAG + 2, app.stream).unwrap();
        let mut event = answer("paper-amount");
        match change {
            "role" => event["source"] = json!("paper-text"),
            "label" => event["label"] = json!("482,00"),
            "return" | "pixel" => {
                let mut altered = sample();
                Arc::get_mut(&mut altered)
                    .unwrap()
                    .rgb
                    .put_pixel(23, 29, Rgb([201, 210, 220]));
                s.next(altered);
                if change == "return" {
                    s.next(sample());
                }
            }
            _ => {}
        }
        s.receive(&event).unwrap();
        if change == "reauthorize" {
            assert!(s.evidence.as_ref().unwrap().answer.bounds().is_some());
            let mut other = selected();
            other.handle += 1;
            app.tick(&Context::default(), None, Some(&other));
            assert!(!app.active() && !app.permit && app.form.is_none());
        } else {
            assert!(s
                .evidence
                .as_ref()
                .and_then(|p| p.answer.bounds())
                .is_none());
            assert!(s.confirmation(Instant::now()).is_none());
        }
    }
}

#[test]
fn paper_sources_cannot_supply_exact_clicks() {
    for source in [
        "paper-edit",
        "paper-select",
        "paper-check-on",
        "paper-check-off",
        "paper-radio-on",
        "paper-radio-off",
        "paper-text",
        "paper-button",
        "paper-amount",
        "paper-future",
        "list-row",
    ] {
        let mut result = answer(source);
        result["hint"] = json!(false);
        result["safe"] = json!(true);
        result["unique"] = json!(true);
        result["label"] = json!("Уточнить");
        assert!(matches!(
            Answer::read(&result, "Уточнить", &sample()),
            Answer::Blocked(_)
        ));
    }
    let mut app = Watch::default();
    app.open = true;
    app.query = "1 482,00".into();
    app.permit = true;
    app.form = Some(FormRole::Amount);
    app.begin(selected(), &Context::default());
    assert!(!app.active());
}

#[test]
#[ignore = "Development .venv + local models, a generated RGB frame only, no capture or input"]
fn paper_preview_ipc() {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = env::temp_dir().join(format!("Shiro-Form-{}-{now}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let result = Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "watch::form_tests::paper_worker_child",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("LOCALAPPDATA", root.join("profile"))
        .env("SHIRO_FORM_TEST", &root)
        .status();
    let complete = root.join("complete").is_file();
    fs::remove_dir_all(root).unwrap();
    assert!(result.unwrap().success() && complete);
}

#[test]
#[ignore = "Only through paper_preview_ipc using a fresh profile"]
fn paper_worker_child() {
    let Some(folder) = env::var_os("SHIRO_FORM_TEST") else {
        return;
    };
    let dir = PathBuf::from(folder);
    let path = dir.join("profile");
    assert!(dir
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("Shiro-Form-"));
    assert!(
        dir.is_dir()
            && !path.exists()
            && PathBuf::from(env::var_os("LOCALAPPDATA").unwrap()) == path
    );
    let worker = Worker::open(
        &env::current_dir().unwrap(),
        false,
        None,
        Context::default(),
    )
    .unwrap();
    let reply = |group: &str| {
        let start = Instant::now();
        loop {
            let e = worker.rx.recv_timeout(Duration::from_secs(30)).unwrap();
            assert!(
                e["event"] != "exit"
                    && e["event"] != "error"
                    && start.elapsed() < Duration::from_secs(45)
            );
            if e["event"] == group {
                return e;
            }
        }
    };
    reply("ready");
    let data = image::load_from_memory(include_bytes!("../../data/window-paper/dev0.png"))
        .unwrap()
        .to_rgb8();
    let list = image::load_from_memory(include_bytes!("../../data/window-row/case-06-start.png"))
        .unwrap()
        .to_rgb8();
    let dense = image::load_from_memory(include_bytes!("../../data/window-row/delivery.png"))
        .unwrap()
        .to_rgb8();
    let editor =
        image::load_from_memory(include_bytes!("../../data/window-row/wordpad-fresh-2.png"))
            .unwrap()
            .to_rgb8();
    let cases = [
        (
            FormRole::Row,
            "Резерв 54527",
            Some(("Строка списка", 70, 110)),
        ),
        (FormRole::Row, "Резерв 54528", None),
        (FormRole::Amount, "1 482,00", Some(("Сумма", 332, 257))),
        (FormRole::Amount, "482,00", None),
        (FormRole::Edit, "Редактор", Some(("Поле ввода", 764, 225))),
        (
            FormRole::Select,
            "Версия",
            Some(("Стрелка списка", 931, 127)),
        ),
        (
            FormRole::Check,
            "Показать смету",
            Some(("Флажок установлен", 407, 303)),
        ),
        (
            FormRole::Check,
            "Оставить пометки",
            Some(("Флажок снят", 407, 347)),
        ),
        (FormRole::Radio, "Буклет", Some(("Не выбрано", 677, 302))),
        (FormRole::Radio, "Плакат", Some(("Выбрано", 677, 346))),
        (FormRole::Button, "К эскизу", Some(("Кнопка", 530, 428))),
        (FormRole::Text, "Дело 837-Б", Some(("Надпись", 79, 224))),
        (FormRole::Text, "Локальная копия", None),
    ];
    let folders =
        image::load_from_memory(include_bytes!("../../data/window-row/folder-ru.png"))
            .unwrap()
            .to_rgb8();
    let dense_cases = [
        (
            &dense,
            FormRole::Row,
            "Резерв 54528",
            Some(("Строка списка", 64, 307)),
        ),
        (&dense, FormRole::Row, "Резерв 54999", None),
        (
            &editor,
            FormRole::Row,
            "Invoice 67056",
            Some(("Строка списка", 54, 606)),
        ),
        (&editor, FormRole::Row, "Invoice 67057", None),
        (
            &folders,
            FormRole::Row,
            "Расчет 80969 | 1518",
            Some(("Строка списка", 31, 362)),
        ),
        (&folders, FormRole::Row, "Расчет 80969 | 1519", None),
        (&folders, FormRole::Row, "Расчёт 80969 | 1518", None),
    ];
    let ordinary = cases.into_iter().map(|(role, goal, site)| {
        let raster = if role == FormRole::Row { &list } else { &data };
        (raster, role, goal, site)
    });
    for (i, (raster, role, goal, site)) in ordinary.chain(dense_cases).enumerate() {
        let mut app = start(role, goal);
        app.seq = TAG + i as u64 + 1;
        app.stream = 100 + i as u64;
        let s = app.session.as_mut().unwrap();
        s.next(pixels(raster.clone()));
        let request = s.request(app.seq, app.stream).unwrap();
        if std::ptr::eq(raster, &editor) {
            assert!(request.get("runs").is_some());
        }
        let start = Instant::now();
        assert!(worker.send(request));
        let e = reply("camera");
        assert_eq!(e["seq"], app.seq);
        assert!(
            e["safe"] == false
                && e["hint"] == true
                && e.get("action").is_none()
                && e.get("error").is_none()
        );
        app.receive(&e, Some(&worker));
        let s = app.session.as_mut().unwrap();
        let proof = s.evidence.as_mut().unwrap();
        match (&proof.answer, site) {
            (Answer::Hint(bounds, caption, _), Some((required, x, y))) => {
                assert_eq!(*caption, required);
                let [l, t, r, b] = proof.image.region(*bounds).unwrap();
                assert!(l <= x && x < r && t <= y && y < b, "{i} [{l},{t},{r},{b}]");
            }
            (Answer::Absent, None) => {}
            _ => panic!("case {i} returned the wrong evidence"),
        }
        eprintln!(
            "case={} worker_ms={} reply_ms={}",
            i + 1,
            proof.ocr_ms,
            start.elapsed().as_millis()
        );
        assert!(s.confirmation(Instant::now()).is_none());
    }
    // Capture is supplied by a fixed synthetic fixture. No input is sent.
    let raster = image::load_from_memory(include_bytes!("../../data/window-row/compare-ru.png"))
        .unwrap()
        .to_rgb8();
    let mut app = start(FormRole::Compare, RECORD);
    app.stream = 200;
    for choose in [false, true] {
        app.seq = TAG + 82 + choose as u64;
        let s = app.session.as_mut().unwrap();
        s.next(pixels(raster.clone()));
        let packet = s.request(app.seq, app.stream).unwrap();
        assert_eq!(packet["choose_row"] == true, choose);
        assert!(worker.send(packet));
        let answer = reply("camera");
        assert_eq!(answer["seq"], app.seq);
        assert_eq!(answer["safe"], choose);
        assert!(answer.get("action").is_none());
        app.receive(&answer, Some(&worker));
        let s = app.session.as_mut().unwrap();
        s.next(pixels(raster.clone()));
        let proof = s.evidence.as_mut().unwrap();
        assert!(proof.fields.is_some());
        eprintln!("comparison choose={choose} worker_ms={}", proof.ocr_ms);
        proof.shown = Some(Instant::now());
        assert_eq!(s.confirmation(Instant::now()).is_some(), choose);
        if !choose {
            s.choose_row(&mut app.stream);
        }
    }
    drop(worker);
    fs::write(dir.join("complete"), b"ok").unwrap();
}

#[test]
fn form_selector_is_reachable_and_never_reuses_access() {
    use crate::pages::layout_tests::{click, draw, fixture, text_rect};
    use crate::Page;
    let size = egui::vec2(892., 832.);
    let (ctx, mut app) = fixture(Page::Desk);
    app.state.target = Some(selected());
    app.feed.open = true;
    draw(&ctx, &mut app, size, vec![]);
    let out = draw(&ctx, &mut app, size, vec![]);
    app.feed.permit = true;
    click(&ctx, &mut app, size, text_rect(&out, "На форме").center());
    assert_eq!(app.feed.form, Some(FormRole::Amount));
    assert!(app.feed.hint && !app.feed.permit);
    for role in FormRole::ALL {
        let out = draw(&ctx, &mut app, size, vec![]);
        if app.feed.form != Some(role) {
            app.feed.permit = true;
            click(&ctx, &mut app, size, text_rect(&out, role.item()).center());
        }
        let out = draw(&ctx, &mut app, size, vec![]);
        assert_eq!(app.feed.form, Some(role));
        assert!(app.feed.hint && !app.feed.permit);
        text_rect(&out, role.example());
    }
    let out = draw(&ctx, &mut app, size, vec![]);
    app.feed.permit = true;
    click(
        &ctx,
        &mut app,
        size,
        text_rect(&out, "Точная надпись").center(),
    );
    assert!(!app.feed.hint && !app.feed.permit && app.feed.form.is_none());
    app.feed.form = Some(FormRole::Button);
    app.feed.query = "Каталог".into();
    app.feed.permit = true;
    app.feed.begin(selected(), &ctx);
    assert!(!app.feed.active() && !app.feed.permit);
}

#[test]
fn only_monochrome_row_previews_may_omit_the_other_channels() {
    let mono = RgbImage::from_fn(173, 123, |x, y| Rgb([(x + 5 * y) as u8; 3]));
    let request = |frame, role: Option<FormRole>| {
        let mut s = Session::new(selected(), "Резерв 54528".into());
        s.hint = role.is_some();
        s.form = role;
        s.next(pixels(frame));
        s.request(TAG + 1, 1).unwrap()
    };
    let row = Some(FormRole::Row);
    let packet = request(mono.clone(), row);
    assert!(packet.get("rgb").is_none());
    let gray = STANDARD.decode(packet["gray"].as_str().unwrap()).unwrap();
    let decoded: Vec<_> = gray.iter().flat_map(|&v| [v; 3]).collect();
    assert_eq!(decoded, *mono.as_raw());
    for role in [None, Some(FormRole::Text), row] {
        let mut frame = mono.clone();
        if role == row {
            frame.get_pixel_mut(172, 122)[2] ^= 1;
        }
        let packet = request(frame.clone(), role);
        assert!(packet.get("gray").is_none());
        let decoded = STANDARD.decode(packet["rgb"].as_str().unwrap()).unwrap();
        assert_eq!(decoded, *frame.as_raw());
    }
}

#[test]
fn row_preview_matches_only_a_fresh_word_and_number() {
    for label in [
        "Заявка 17781",
        "Report 008",
        "Резерв 123456789",
        "Расчет 80969 | 1518",
        "Расчёт 80969 | 001518",
        "Record 44497 | 7412",
    ] {
        assert!(FormRole::Row.valid(label));
        let mut app = start(FormRole::Row, label);
        let s = app.session.as_mut().unwrap();
        s.next(sample());
        let packet = s.request(TAG + 123, app.stream).unwrap();
        assert_eq!(packet["target"], format!("На форме строка «{label}»"));
        assert_eq!(packet["hint"], true);
        let mut result = answer("list-row");
        result["label"] = json!(label);
        s.receive(&result).unwrap();
        assert!(matches!(
            s.evidence.as_ref().unwrap().answer,
            Answer::Hint(_, "Строка списка", _)
        ));
        assert!(s.confirmation(Instant::now()).is_none());
        let mut altered = sample();
        Arc::get_mut(&mut altered)
            .unwrap()
            .rgb
            .put_pixel(1, 1, Rgb([0; 3]));
        s.next(altered);
        assert!(s.evidence.is_none());
        assert!(s.confirmation(Instant::now()).is_none());
        s.request(TAG + 124, app.stream).unwrap();
        let mut wrong = result.clone();
        wrong["source"] = json!("paper-text");
        s.receive(&wrong).unwrap();
        assert!(matches!(
            s.evidence.as_ref().unwrap().answer,
            Answer::Absent
        ));
        app.approve(Instant::now(), None);
        assert!(app.session.as_ref().unwrap().clicked.is_none());
        app.reselect(None);
        assert!(!app.active() && !app.hint && !app.permit);
    }
    for bad in [
        "З 123",
        "Резерв 12",
        "Резерв 1234567890",
        "Заявка  123",
        "Документ №123",
        "Билет １２３",
        "Вход 123",
        "Pезерв 123",
        "Продать 777.txt",
        "Ёлка 100",
        "Запрос 4 502",
        "Отправить 555",
        "Book_2 334",
        "Book +234",
        "Book 234 | 1",
        "Book 234 | 123456789",
        "Расчет 80969|1518",
        "Расчет 80969 | 1518 | 1519",
        "Расчет 80969 | 1518.00",
        "Расчет 80969 | １2",
        "Pасчет 80969 | 1518",
        "КБ 80969 | 1518",
        "Заявка 809698999 | 1518",
        "Вход 80969 | 1518",
        "Отправить 80969 | 1518",
    ] {
        assert!(!FormRole::Row.valid(bad), "{bad}");
    }
}

#[test]
fn lossless_runs_only_for_hints_within_budget() {
    let mut rgb = RgbImage::from_pixel(257, 256, Rgb([250, 251, 252]));
    rgb.put_pixel(254, 0, Rgb([250, 251, 253]));
    rgb.put_pixel(256, 255, Rgb([11, 3, 29]));
    for (hint, transfer) in [(false, false), (false, true), (true, true), (true, false)] {
        let mut s = Session::new(selected(), "Выдели строку".into());
        s.hint = hint;
        s.transfer = transfer;
        s.next(pixels(rgb.clone()));
        let packet = s.request(TAG + 1, 1).unwrap();
        assert!(packet.get("gray").is_none());
        if hint && !transfer {
            assert!(packet.get("rgb").is_none());
            let runs = STANDARD.decode(packet["runs"].as_str().unwrap()).unwrap();
            assert!(runs.len() <= rgb.as_raw().len() / 3);
            assert_eq!(&runs[..8], &[254, 250, 251, 252, 1, 250, 251, 253]);
            let mut decoded = vec![];
            for record in runs.chunks_exact(4) {
                assert_ne!(record[0], 0);
                for _ in 0..record[0] {
                    decoded.extend_from_slice(&record[1..]);
                }
            }
            assert_eq!(decoded, *rgb.as_raw());
        } else {
            assert!(packet.get("runs").is_none());
            assert_eq!(
                STANDARD.decode(packet["rgb"].as_str().unwrap()).unwrap(),
                *rgb.as_raw()
            );
        }
    }
    assert!(runs::encode(&[]).is_none());
    assert!(runs::encode(&[1; 40]).is_none());
    // The early sample sees only equal neighbours. The full scan must
    // still reject a noisy image that would exceed the transport budget.
    let aliased = RgbImage::from_fn(257, 256, |x, _| Rgb([x.saturating_sub(1) as u8, 5, 7]));
    assert!(runs::encode(aliased.as_raw()).is_none());
}

const RECORD: &str = "Пакет 69341 | 13.08.2027 | 36 466,69";

fn comparison_reply(choose: bool) -> Value {
    let mut v = answer("paper-compare");
    v["label"] = json!(RECORD);
    v["bbox"] = json!([0.08, 0.4, 0.25, 0.48]);
    v["fields"] = json!([[0.32, 0.4, 0.48, 0.48], [0.52, 0.4, 0.72, 0.48]]);
    if choose {
        v["reference"] = json!(RECORD);
        v["label"] = json!("Пакет 69341");
        v["source"] = json!("verified-row");
        v["hint"] = json!(false);
        v["safe"] = json!(true);
        v["unique"] = json!(true);
    }
    v
}

fn preview() -> Watch {
    let mut app = start(FormRole::Compare, RECORD);
    let s = app.session.as_mut().unwrap();
    s.next(sample());
    let p = s.request(TAG + 1, app.stream).unwrap();
    assert!(p.get("choose_row").is_none() && p["hint"] == true);
    s.receive(&comparison_reply(false)).unwrap();
    assert!(!s.can_choose_row());
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    assert!(s.can_choose_row() && s.manual());
    assert!(s.confirmation(Instant::now()).is_none());
    app
}

#[test]
fn compare_rechecks_the_same_visible_fields_before_one_f10() {
    let mut app = preview();
    let s = app.session.as_mut().unwrap();
    let old = app.stream;
    s.choose_row(&mut app.stream);
    assert_ne!(old, app.stream);
    assert!(s.latest.is_none() && s.evidence.is_none());
    assert!(s.request(TAG + 2, app.stream).is_none());
    let early = Instant::now();
    s.next(sample());
    let p = s.request(TAG + 2, app.stream).unwrap();
    assert!(p["choose_row"] == true && p["rgb"].is_string() && p.get("runs").is_none());
    let chosen = comparison_reply(true);
    s.receive(&chosen).unwrap();
    assert!(s.confirmation(Instant::now()).is_none());
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    assert!(s.confirmation(early).is_none());
    let (hit, proof) = s.confirmation(Instant::now()).unwrap();
    assert_eq!(hit.label, "Пакет 69341");
    assert!(hit.compared.is_some() && !hit.transferred);
    assert!(matches!(
        Answer::read(&chosen, &hit.label, &proof),
        Answer::Blocked(_)
    ));
    s.clicked = Some(Instant::now());
    assert!(s.confirmation(Instant::now()).is_none());
    s.after_veto(&mut app.stream, sample()).unwrap();
    assert!(s.manual() && s.review.is_none() && s.evidence.is_none());
    assert!(s
        .request(TAG + 3, app.stream)
        .unwrap()
        .get("choose_row")
        .is_none());
}

#[test]
fn compare_disarms_on_transient_changes_interruption_or_different_proof() {
    for step in 0..3 {
        let mut app = preview();
        let s = app.session.as_mut().unwrap();
        s.choose_row(&mut app.stream);
        if step > 0 {
            s.next(sample());
            s.request(TAG + 2, app.stream).unwrap();
        }
        if step > 1 {
            s.receive(&comparison_reply(true)).unwrap();
        }
        let mut changed = sample();
        Arc::get_mut(&mut changed)
            .unwrap()
            .rgb
            .put_pixel(3, 3, Rgb([201, 210, 220]));
        s.next(changed);
        s.next(sample());
        if step == 1 {
            s.receive(&comparison_reply(true)).unwrap();
            assert_eq!(s.stale, 1);
        }
        assert!(s.manual() && s.review.is_none() && s.evidence.is_none());
        assert!(s.confirmation(Instant::now()).is_none());
    }
    for (key, bad) in [
        ("source", json!("paper-compare")),
        ("unique", json!(false)),
        ("label", json!("Пакет 69342")),
        ("reference", json!(RECORD.replace("66,69", "66,70"))),
        ("confidence", json!(0.899)),
        (
            "fields",
            json!([[0.32, 0.5, 0.48, 0.58], [0.52, 0.4, 0.72, 0.48]]),
        ),
        (
            "fields",
            json!([[0.02, 0.4, 0.25, 0.48], [0.52, 0.4, 0.72, 0.48]]),
        ),
        (
            "fields",
            json!([[0.33, 0.4, 0.48, 0.48], [0.52, 0.4, 0.72, 0.48]]),
        ),
        ("fields", Value::Null),
    ] {
        let mut app = preview();
        let s = app.session.as_mut().unwrap();
        s.choose_row(&mut app.stream);
        s.next(sample());
        s.request(TAG + 2, app.stream).unwrap();
        let mut changed = comparison_reply(true);
        changed[key] = bad;
        s.receive(&changed).unwrap();
        s.evidence.as_mut().unwrap().shown = Some(Instant::now());
        assert!(s.confirmation(Instant::now()).is_none(), "{key}");
    }
}

#[test]
fn f8_keeps_only_typed_record_and_rejects_bad_inputs() {
    for date in ["29.02.2000", "2024-02-29"] {
        assert!(FormRole::Compare.valid(&RECORD.replace("13.08.2027", date)));
    }
    for date in [
        "29.02.2100",
        "2023-02-29",
        "31.06.2024",
        "1.1.2027",
        "13/08/2027",
    ] {
        assert!(!FormRole::Compare.valid(&RECORD.replace("13.08.2027", date)));
    }
    for bad in [
        RECORD.replace(" | ", "|"),
        RECORD.replace("Пакет", "Удалить"),
        RECORD.replace("36 466,69", "36466"),
        format!("{RECORD} | 10,00"),
    ] {
        assert!(!FormRole::Compare.valid(&bad));
    }
    let mut app = preview();
    let s = app.session.as_mut().unwrap();
    s.choose_row(&mut app.stream);
    let old_stream = app.stream;
    app.reselect(None);
    assert!(!app.permit && !app.active() && app.open && app.query == RECORD);
    assert!(app.halt.stopped() && app.form == Some(FormRole::Compare));
    app.permit = true;
    let mut next = selected();
    next.pid += 1;
    app.begin(next, &Context::default());
    assert_ne!(app.stream, old_stream);
    let s = app.session.as_ref().unwrap();
    assert!(s.manual() && s.latest.is_none() && s.evidence.is_none() && s.review.is_none());
    app.reject(None, "закрытые данные".into());
    assert!(!app.open && app.query.is_empty() && !app.permit);
}

#[test]
fn selection_receipt_requires_grant_and_clears_the_tuple_on_uncertainty() {
    for case in [
        "ok",
        "replaced",
        "halt",
        "not_clicked",
        "missing_review",
        "permit_revoked",
    ] {
        let mut app = preview();
        let s = app.session.as_mut().unwrap();
        if case != "missing_review" {
            s.choose_row(&mut app.stream);
        }
        if case != "not_clicked" {
            s.clicked = Some(Instant::now());
        }
        if case == "halt" {
            app.halt.stop();
        }
        if case == "permit_revoked" {
            app.permit = false;
        }
        app.after_click(None, Receipt::Selection(case != "replaced"));
        assert!(!app.permit && !app.active() && app.halt.stopped());
        if case == "ok" {
            assert!(app.note.contains("выделенную строку"));
            assert!(app.open && app.detached.is_none() && app.query == RECORD);
        } else {
            assert!(app.query.is_empty() && app.form.is_none() && !app.open);
            assert!(app.take_detach().unwrap().contains("вручную"));
            app.reselect(None);
            assert!(!app.open && !app.permit && app.query.is_empty());
        }
    }
}

#[test]
fn selection_receipt_needs_three_preserved_fields_and_two_stable_frames() {
    let mut app = preview();
    let s = app.session.as_mut().unwrap();
    s.choose_row(&mut app.stream);
    s.next(sample());
    s.request(TAG + 2, app.stream).unwrap();
    s.receive(&comparison_reply(true)).unwrap();
    s.evidence.as_mut().unwrap().shown = Some(Instant::now());
    let (hit, _) = s.confirmation(Instant::now()).unwrap();
    let paper = [255; 3];
    let marked = [0, 120, 215];
    let row = |active: bool| {
        let mut img = RgbImage::from_pixel(400, 240, Rgb(paper));
        for y in 92..120 {
            for x in 10..330 {
                let ink = y >= 98 && y <= 111 && x % 6 == 0;
                let pixel = match (ink, active) {
                    (true, false) => [0; 3],
                    (false, true) => marked,
                    _ => paper,
                };
                img.put_pixel(x, y, Rgb(pixel));
            }
        }
        pixels(img)
    };
    let old = row(false);
    let selected = row(true);
    let visible = |a: &Frame, b: &Frame| selection::visible(&old, a, b, &hit, paper, marked);
    assert!(visible(&selected, &selected));
    assert!(selection::visible(
        &old,
        &selected,
        &selected,
        &hit,
        paper,
        [0, 120, 212]
    ));
    assert!(!selection::visible(
        &old,
        &selected,
        &selected,
        &hit,
        paper,
        [110, 120, 212]
    ));
    assert!(!visible(&old, &old));
    assert!(!visible(&old, &selected));
    for x in [42, 138, 222] {
        for (at, color) in [(x, marked), (x + 1, [255; 3]), (x, [0; 3])] {
            let mut changed = row(true);
            Arc::get_mut(&mut changed)
                .unwrap()
                .rgb
                .put_pixel(at, 101, Rgb(color));
            assert!(!visible(&selected, &changed));
            assert!(!visible(&changed, &changed));
        }
    }
    let with_focus = |x, phase| {
        let mut focused = row(true);
        let image = &mut Arc::get_mut(&mut focused).unwrap().rgb;
        for y in 96..116 {
            image.put_pixel(
                x,
                y,
                Rgb(if y % 2 == phase {
                    marked
                } else {
                    marked.map(|v| !v)
                }),
            );
        }
        focused
    };
    for (x, phase) in [(32, 0), (128, 1), (287, 0)] {
        let mut focused = with_focus(x, phase);
        assert!(visible(&focused, &focused));
        assert!(!visible(&selected, &focused));
        Arc::get_mut(&mut focused)
            .unwrap()
            .rgb
            .put_pixel(x, 101, Rgb(paper));
        assert!(!visible(&focused, &focused));
    }
    for x in [33, 54, 57, 131] {
        let focused = with_focus(x, 0);
        assert!(!visible(&focused, &focused));
    }
    for x in [32, 33] {
        let focused = with_focus(32, 0);
        let mut original = row(false);
        Arc::get_mut(&mut original)
            .unwrap()
            .rgb
            .put_pixel(x, 100, Rgb([0; 3]));
        assert!(!selection::visible(
            &original, &focused, &focused, &hit, paper, marked
        ));
    }
    let mut foreign = row(true);
    Arc::get_mut(&mut foreign).unwrap().client[0] += 1;
    assert!(!visible(&foreign, &foreign));
    let mut pending = row(true);
    Arc::get_mut(&mut pending).unwrap().paint_pending = true;
    assert!(!visible(&pending, &pending));
    let mut not_a_comparison = hit.clone();
    not_a_comparison.compared = None;
    assert!(!selection::visible(
        &old,
        &selected,
        &selected,
        &not_a_comparison,
        paper,
        marked
    ));
}
