use super::*;
use serde_json::{json, Value};

fn line(v: &Value) -> Vec<u8> {
    format!("{v}\n").into_bytes()
}

fn frame(w: u32, h: u32) -> String {
    let image = image::DynamicImage::new_rgb8(w, h);
    let mut bytes = std::io::Cursor::new(Vec::new());
    image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
    STANDARD.encode(bytes.into_inner())
}

#[test]
fn folder_labels_are_opaque_and_cannot_direct_the_shell() {
    for s in [
        "..",
        "office-web-abcde/gh",
        "office-web-:abcdefg",
        "D:/private",
        "office-web-123456789",
        "office-web-ABCDabcd",
        "office-web-a..b1234",
        "",
    ] {
        assert!(!valid_folder(s), "{s}");
    }
    let v = json!({"event":"begin","n":0,"folder":"office-web-a23a_678"});
    assert!(matches!(parse(&line(&v), 0, false), Some(Event::Begin(_))));
    assert!(parse(&line(&v), 1, false).is_none());
    let bad = json!({"event":"begin","n":0,"folder":"office-web-a23a_678","url":"https://not-used.invalid"});
    assert!(parse(&line(&bad), 0, false).is_none());
    assert!(parse(&vec![b'x'; 910_000], 0, false).is_none());
}

#[test]
fn one_valid_image_per_step() {
    let v = json!({"event":"action","n":1,"kind":"click","xy":[60,33],"preview":frame(544,340)});
    let b = line(&v);
    assert!(matches!(
        parse(&b, 1, false),
        Some(Event::Screen(Screen {
            n: 1,
            xy: Some([60, 33]),
            ..
        }))
    ));
    assert!(parse(&b, 0, false).is_none());
    assert!(parse(&b, 2, false).is_none());
    for (k, x) in [
        ("xy", json!([1280, 800])),
        ("xy", Value::Null),
        ("kind", json!("run")),
        ("kind", json!("type")),
        ("cmd", json!("paste")),
        ("preview", json!("not PNG")),
        ("preview", json!(frame(550, 340))),
        ("n", json!(0)),
        ("n", json!(101)),
    ] {
        let mut changed = v.clone();
        changed[k] = x;
        assert!(parse(&line(&changed), 1, false).is_none(), "{k}");
    }
}

#[test]
fn success_requires_all_checks_download_and_receipts() {
    let v = json!({"event":"finish","ok":true,"steps":48,"total":10,"checked":10,"corrected":1,
              "download":true,"download_sha256":"a".repeat(64),"reviewed":true,"injected":true});
    assert!(matches!(
        parse(&line(&v), 49, true),
        Some(Event::Finish { ok: true, .. })
    ));
    assert!(parse(&line(&v), 48, true).is_none());
    assert!(parse(&line(&v), 49, false).is_none());
    for (k, x) in [
        ("download", json!(false)),
        ("download_sha256", json!("c".repeat(63))),
        ("download_sha256", json!("g".repeat(64))),
        ("download_sha256", Value::Null),
        ("reviewed", json!(false)),
        ("injected", json!(false)),
        ("checked", json!(9)),
        ("total", json!(11)),
        ("steps", json!(1)),
        ("corrected", json!(0)),
    ] {
        let mut changed = v.clone();
        changed[k] = x;
        assert!(parse(&line(&changed), 49, true).is_none(), "{k}");
    }
}

#[test]
fn edge_layout_fits_compact_client_without_starting_browser() {
    use crate::pages::layout_tests::{draw, fixture, text_rect};
    use crate::Page;
    for size in [vec2(892., 832.), vec2(1100., 780.)] {
        let (ctx, mut app) = fixture(Page::Deskwork);
        app.work.edge.expanded = true;
        app.work.loaded = true;
        app.work.edge.frame = Some(ctx.load_texture(
            "screen",
            ColorImage::new(FRAME, Color32::WHITE),
            TextureOptions::LINEAR,
        ));
        app.work.edge.status =
            "Все 10 проверок пройдены. Опечатка исправлена. Черновик сохранён без отправки.".into();
        app.work.edge.steps = 48;
        app.work.edge.done = true;
        let out = draw(&ctx, &mut app, size, vec![]);
        for label in [
            TITLE,
            "Запустить в Edge",
            "Проверить опечатку",
            "Сохранить кадры",
            "Быстрый темп",
            "К заданиям",
            "Шаг 48",
            "Готово",
        ] {
            let rect = text_rect(&out, label);
            assert!(
                rect.right() < size.x - 16. && rect.bottom() < size.y - 16.,
                "{label}: {rect:?}, {size:?}"
            );
        }
        assert!(!app.work.in_progress())
    }
}

#[test]
#[ignore = "runs a dedicated visible browser on generated data, requires the CPU runtime"]
fn edge_desktop_full_and_cancel() {
    let root = std::env::current_dir().unwrap();
    assert_eq!(std::env::var("SHIRO_EDGE_LAB").as_deref(), Ok("1"));
    let transfer = std::env::var("SHIRO_ENVELOPE_LAB").as_deref() == Ok("1");
    let guided = std::env::var("SHIRO_ENVELOPE_GUIDED").as_deref() == Ok("1");
    let rapid = std::env::var("SHIRO_EDGE_RAPID").as_deref() == Ok("1");
    let rehearsal = std::env::var("SHIRO_OFFICE_APP").as_deref() == Ok("1");
    assert!(!guided || transfer);
    assert!(!rehearsal || (transfer && !guided));
    let ctx = Context::default();
    for abort in [true, false] {
        let mut session = Practice::default();
        session.record = transfer;
        session.rapid = rapid;
        session.guided = guided;
        session.automatic = rehearsal;
        session.target = Goal::REVIEW;
        session.expanded = true;
        if let Ok(seed) = std::env::var("SHIRO_ENVELOPE_SEED") {
            session.seed = seed.parse().unwrap();
        }
        let halt = Halt::default();
        session.attach(&root, &halt);
        assert!(session.available());
        session.begin(&ctx);
        assert!(session.active());
        let t = Instant::now();
        let mut revoke = 0;
        let mut proposed = Vec::new();
        let mut times = Vec::new();
        while session.active() {
            session.poll(&ctx);
            assert!(t.elapsed() < Duration::from_secs(150), "{}", session.status);
            if session.steps != 0 && session.steps as usize > proposed.len() {
                assert_eq!(session.steps as usize, proposed.len() + 1);
                proposed.push(session.label.to_owned());
                times.push(t.elapsed().as_millis() as u64);
                if abort && session.label == "Ввод текста" && revoke == 0 {
                    revoke = session.steps;
                    halt.interrupt();
                }
            }
            thread::sleep(Duration::from_millis(9));
        }
        eprintln!(
            "practice abort={abort} steps={} elapsed={:?} {}",
            session.steps,
            t.elapsed(),
            session.status
        );
        let path = session.folder.as_ref().unwrap();
        let result: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("Проверка.json")).unwrap()).unwrap();
        if result["ok"] != !abort || (abort && (revoke == 0 || session.steps != revoke)) {
            eprintln!(
                "edge abort={abort} stage={} failure={} policy={} actions={} captures={} startup_ms={} load_events={} requests={} observations={}",
                result["failure_stage"], result["failure"], result["policy_stop"],
                result["actions"], result["capture_ms"].as_array().map_or(0,Vec::len),
                result["startup_ms"], result["load_events"], result["requests_before_stop"], result["observed"]
            );
            // В диагностике только снимки и решение из этой сессии теста.
            let out = root
                .join(if cfg!(windows) { "staging" } else { "runs" })
                .join(if rehearsal {
                    "office-app"
                } else if std::env::var("SHIRO_OFFICE_DECIDE_LAB").as_deref() == Ok("1") {
                    "office-decision"
                } else {
                    "office-envelope"
                });
            let shots = out.join("Кадры");
            std::fs::create_dir_all(out.parent().unwrap()).unwrap();
            std::fs::create_dir(&out).unwrap();
            std::fs::create_dir(&shots).unwrap();
            std::fs::copy(path.join("Проверка.json"), out.join("Проверка.json")).unwrap();
            for i in 0..=result["frames_saved"].as_u64().unwrap_or(0).min(101) {
                let name = if i == 0 {
                    "actions.jsonl".into()
                } else {
                    format!("{i:04}.png")
                };
                let source = path.join("Кадры").join(&name);
                if std::fs::symlink_metadata(&source)
                    .is_ok_and(|m| m.is_file() && crate::local::ordinary(&m) && m.len() < 4 << 20)
                {
                    std::fs::copy(source, shots.join(&name)).unwrap();
                }
            }
        }
        assert_eq!(result["ok"], !abort);
        assert_eq!(result["rapid"], rapid);
        assert_eq!(result["delay_ms"], if rapid { 50 } else { 320 });
        assert_eq!(session.done, !abort);
        assert!(proposed.contains(&"Щелчок".to_string()));
        let issued: u64 = result["actions"]
            .as_object()
            .unwrap()
            .values()
            .map(|n| n.as_u64().unwrap())
            .sum();
        assert_eq!(issued, session.steps as u64 - u64::from(abort));
        for key in ["gate_ms", "dispatch_ms"] {
            assert_eq!(result[key].as_array().unwrap().len() as u64, issued);
        }
        let captures = session.steps as usize + usize::from(!abort);
        for key in ["capture_ms", "elapsed_ms"] {
            assert_eq!(result[key].as_array().unwrap().len(), captures);
        }
        if abort {
            assert!(session.download().is_none());
            assert!(session.follow_up(true).is_none());
            assert!(revoke > 0);
            assert_eq!(revoke, session.steps);
            assert!(result["actions"]["type"].is_null());
            assert_eq!(session.status, STOPPED);
        } else {
            assert_eq!(result["download_verified"], true);
            assert_eq!(result["observed"]["correction"], 1);
            assert!(session.steps > 35);
            let file = session.download().unwrap();
            assert_eq!(file.digest, result["download_sha256"]);
            assert_eq!(file.path, path.join("Загруженный черновик.eml"));
            if transfer {
                // Клиент-стенд использует отдельный контекст egui. В нём
                // нельзя повторно использовать текстуру предыдущего экрана.
                session.frame = None;
                session.expanded = true;
                super::super::sheet::run_envelope(
                    session,
                    file,
                    times,
                    t.elapsed().as_millis() as u64,
                    guided,
                );
            }
        }
    }
}

#[test]
fn guided_followup_is_opt_in_and_consumed_before_access() {
    let Some(root) = result_root() else {
        panic!("Нужна локальная папка упражнения")
    };
    let fresh = || Practice {
        done: true,
        expanded: true,
        continue_once: true,
        folder: Some(root.join("office-web-7s91zz40")),
        digest: Some("1".repeat(64)),
        ..Practice::default()
    };
    let mut stopped = fresh();
    stopped.stop();
    assert!(stopped.follow_up(true).is_none());
    let mut unavailable = fresh();
    assert!(unavailable.follow_up(false).is_none());
    assert!(unavailable.follow_up(true).is_none());
    let mut no_permission = fresh();
    no_permission.continue_once = false;
    assert!(no_permission.follow_up(true).is_none());
    let mut cancelled = fresh();
    cancelled.halt.interrupt();
    assert!(cancelled.follow_up(true).is_none());
    let mut valid = fresh();
    assert!(valid.follow_up(true).is_some());
    assert!(!valid.expanded && valid.follow_up(true).is_none());
    let mut auto = fresh();
    auto.once = Some(Goal::BOOK);
    assert_eq!(auto.follow_up(true).unwrap().1, Some(Goal::BOOK));
    assert!(auto.once.is_none() && auto.follow_up(true).is_none());
    let mut revoke = fresh();
    revoke.once = Some(Goal::AMOUNT);
    assert!(revoke.follow_up(false).is_none() && revoke.once.is_none());
    assert!(revoke.follow_up(true).is_none());
    let mut cancel = fresh();
    cancel.once = Some(Goal::REVIEW);
    cancel.automatic = true;
    cancel.stop();
    assert!(!cancel.automatic && cancel.once.is_none() && cancel.follow_up(true).is_none());
}

#[test]
fn automatic_practice_is_visible_opt_in_and_single_use_in_compact_window() {
    use crate::pages::layout_tests::{click, draw, fixture, text_rect};
    use crate::Page;
    // Для проверки раскладки достаточно пустых файлов в отдельном каталоге.
    // Даже ошибочное нажатие не запускает браузер и модель.
    struct Package(PathBuf);
    impl Drop for Package {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let root = std::env::temp_dir().join(format!("shiro-pretend-office-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let _package = Package(root.clone());
    for name in [
        "runtime/python.exe",
        "integrations/office/desktop.py",
        "integrations/office/decide.py",
        "integrations/office/totals.py",
        "models/office_decide.npz",
    ] {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, []).unwrap();
    }
    let agreement = "Разрешить Ши́ро самостоятельно сохранить учебные результаты";
    let guided = "После загрузки открыть сводку и проверить заказы, объём и сумму по снимку";
    for size in [vec2(892., 832.), vec2(1100., 780.)] {
        let (ctx, mut app) = fixture(Page::Deskwork);
        app.root = root.clone();
        app.work.edge.expanded = true;
        app.work.loaded = true;
        // Пути runtime подключаются при обновлении после первой отрисовки.
        let _ = draw(&ctx, &mut app, size, vec![]);
        let first = draw(&ctx, &mut app, size, vec![]);
        assert!(!app.work.edge.automatic && !app.work.edge.guided);
        click(&ctx, &mut app, size, text_rect(&first, agreement).center());
        assert!(app.work.edge.automatic && !app.work.edge.guided);
        let visible = draw(&ctx, &mut app, size, vec![]);
        for label in [
            agreement,
            Goal::REVIEW.name().as_str(),
            Goal::INSPECT,
            Goal::MAIL,
            "Запустить в Edge",
            "Заказы",
            "Объём",
            "Сумма, ₽",
        ] {
            let r = text_rect(&visible, label);
            assert!(
                r.right() < size.x - 16. && r.bottom() < size.y - 16.,
                "{r:?}"
            );
        }
        // При попытке снять единственную отметку остаётся допустимая цель.
        for label in ["Сумма, ₽", "Заказы", Goal::INSPECT, Goal::MAIL] {
            let out = draw(&ctx, &mut app, size, vec![]);
            click(&ctx, &mut app, size, text_rect(&out, label).center());
        }
        assert_eq!(
            app.work.edge.selected_goal().unwrap().tokens(),
            (1, false, false)
        );
        let choice = draw(&ctx, &mut app, size, vec![]);
        text_rect(&choice, "Только заказы · только книга");
        click(&ctx, &mut app, size, text_rect(&choice, guided).center());
        assert!(!app.work.edge.automatic && app.work.edge.guided);
        let changed = draw(&ctx, &mut app, size, vec![]);
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&changed, agreement).center(),
        );
        assert!(app.work.edge.automatic && !app.work.edge.guided);
        let confirmed = draw(&ctx, &mut app, size, vec![]);
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&confirmed, "К заданиям").center(),
        );
        assert!(!app.work.edge.expanded && !app.work.edge.automatic && !app.work.in_progress());
    }
}
