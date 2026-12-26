// An in-memory protocol peer and disposable test roots. No shell launches.
use super::*;
use crate::{
    pages::layout_tests::{draw, fixture, text_rect},
    Page,
};
use egui::{vec2, Context};
use std::{
    fs,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Tree(PathBuf);
impl Tree {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("shiro-work-{}-{n}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("Учебный отчёт")).unwrap();
        Self(root)
    }
    fn session(&self) -> PathBuf {
        self.0.join("Учебный отчёт")
    }
    fn state(&self, revision: u64) -> Value {
        json!({
            "ok":true,"scenario":"marina","title":"Стоянка в гавани",
            "task":"Сверь стоимость стоянки по договору и подготовь черновик письма.",
            "status":"active","revision":revision,"steps":revision,"app":"sheet",
            "progress":0.4,"message":"Задание открыто","path":self.session(),
            "files":[{"path":"База/Операции.csv","kind":"csv","role":"input","name":"Операции.csv","size":382}],
            "candidates":[
                {"id":"files.scan","title":"Открыть папку задания","description":"Проверить состав.","app":"files","kind":"read"},
                {"id":"mail.inbox","title":"Проверить письма","description":"Посмотреть условия.","app":"mail","kind":"read"}],
            "suggest":{"candidate":"files.scan","confidence":0.84,"reason":"Нужно сверить документы."}
        })
    }
    fn setup(&self) -> Deskwork {
        let mut d = Deskwork::default();
        let q = d.tick(true).unwrap();
        assert_eq!(q["op"], "scenarios");
        d.receive(&json!({"event":"deskwork","seq":q["seq"],"scenarios":[{"id":"marina","title":"Стоянка в гавани","domain":"Туризм","description":"Проверь тариф."}]}));
        assert!(!d.scenarios.is_empty());
        d.chosen = Some(self.0.clone());
        d
    }
    fn start(&self) -> Deskwork {
        let mut d = self.setup();
        let q = d.create(true).unwrap();
        assert_eq!(q["scenario"], "marina");
        assert_eq!(q["rows"], 240);
        assert_eq!(q["root"], json!(self.0));
        assert!(q.get("id").is_none());
        response(&mut d, &q, self.state(0));
        assert!(d.fresh && d.can_series());
        d
    }
}
impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir(self.session());
        let _ = fs::remove_dir(&self.0);
    }
}
fn response(d: &mut Deskwork, request: &Value, s: Value) {
    d.receive(&json!({"event":"deskwork","seq":request["seq"],"session":s}))
}

#[test]
fn series_requires_confirmation_and_receipt_for_every_revision() {
    let root = Tree::new();
    let mut d = root.start();
    assert!(d.start_series().is_none());
    d.confirm = true;
    d.delay = 2;
    let mut req = d.start_series().unwrap();
    for step in 1..=64 {
        assert_eq!(req["revision"], step - 1);
        assert_eq!(req["candidate"], "files.scan");
        assert!(req.get("id").is_none());
        assert!(d.step().is_none() && d.tick(true).is_none());
        let before = Instant::now();
        response(&mut d, &req, root.state(step));
        assert!(d.tick(true).is_none());
        if step < 64 {
            let series = d.series.as_mut().unwrap();
            assert_eq!(series.done as u64, step);
            assert!(series.after >= before + Duration::from_secs(2));
            series.after = Instant::now();
            assert!(d.tick(false).is_none());
            req = d.tick(true).unwrap();
        }
    }
    assert!(d.series.is_none() && d.pending.is_none());
    assert!(d.notice.contains("64"));
    assert_eq!(d.delay, 2);
}

#[test]
fn stop_replaces_inflight_sequence_without_replaying_the_old_step() {
    let root = Tree::new();
    let mut d = root.start();
    d.confirm = true;
    let step = d.start_series().unwrap();
    let stop = d.stop().unwrap();
    assert_eq!(stop["op"], "cancel");
    assert!(step["seq"].as_u64() < stop["seq"].as_u64());
    assert!(d.series.is_none() && !d.fresh && d.stop().is_none());
    response(&mut d, &step, root.state(1));
    assert_eq!(d.pending.as_ref().unwrap().op, "cancel");
    let mut paused = root.state(1);
    paused["status"] = json!("paused");
    paused["candidates"] = json!([]);
    response(&mut d, &stop, paused);
    assert!(d.fresh && d.step().is_none() && d.tick(true).is_none());
    let req = d.simple("resume").unwrap();
    response(&mut d, &req, root.state(2));
    assert!(d.series.is_none() && d.can_series());
}

#[test]
fn ambiguity_errors_and_unchanged_revision_stop_the_series() {
    for variant in 0..9 {
        let root = Tree::new();
        let mut d = root.start();
        d.confirm = true;
        let req = d.start_series().unwrap();
        let mut s = root.state(1);
        match variant {
            0 => s["suggest"] = Value::Null,
            1 => s["suggest"]["confidence"] = json!(0.64999),
            2 => s["suggest"]["candidate"] = json!("absent"),
            3 => s["revision"] = json!(0),
            4 => s["ok"] = json!(false),
            5 => s["candidates"][1]["id"] = json!("files.scan"),
            6 => s["path"] = json!(root.0),
            7 => s["files"][0]["path"] = json!("../file"),
            _ => s["scenario"] = json!("archive"),
        }
        response(&mut d, &req, s);
        assert!(
            d.series.is_none() && !d.can_series() && d.tick(true).is_none(),
            "{variant}"
        );
        if variant < 3 {
            assert!(d.fresh && d.selected.is_empty());
            d.selected = "mail.inbox".into();
            assert_eq!(d.step().unwrap()["candidate"], "mail.inbox");
        } else {
            assert!(!d.fresh && d.step().is_none());
        }
    }
    let root = Tree::new();
    let mut d = root.start();
    d.confirm = true;
    let req = d.start_series().unwrap();
    d.receive(&json!({"event":"deskwork","seq":req["seq"],"error":"Файл изменён"}));
    assert!(d.series.is_none() && !d.fresh && d.pending.is_none());
}

#[test]
fn done_requests_exactly_one_check_and_permits_no_step() {
    let root = Tree::new();
    let mut d = root.start();
    let req = d.step().unwrap();
    let mut s = root.state(1);
    s["status"] = json!("done");
    s["progress"] = json!(1.);
    s["candidates"] = json!([]);
    response(&mut d, &req, s);
    let check = d.tick(true).unwrap();
    assert_eq!(check["op"], "check");
    assert!(d.step().is_none());
    d.receive(&json!({"event":"deskwork","seq":check["seq"],
        "check":{"ok":true,"score":0.5,"checks":[{"title":"Строки","ok":false,"detail":"Не хватает строки"}]}}));
    assert_eq!(d.check.as_ref().unwrap().score, 0.5);
    assert!(d.tab == Tab::Check && d.tick(true).is_none());
}

#[test]
fn only_a_chosen_folder_and_listed_files_can_be_requested() {
    let root = Tree::new();
    let mut d = root.setup();
    d.chosen = None;
    assert!(d.create(true).is_none() && d.create(false).is_none());
    d.chosen = Some(root.session());
    let req = d.create(false).unwrap();
    response(&mut d, &req, root.state(6));
    assert!(d.read("https://example.org".into()).is_none());
    assert!(d.read("../escape.html".into()).is_none());
    let req = d.read("База/Операции.csv".into()).unwrap();
    d.receive(&json!({"event":"deskwork","seq":req["seq"],"preview":{
        "title":"Таблица","ok":true,"text":"Синтетические данные", "rows":[["Регион","Сумма"],["А","20"]],
        "links":[{"title":"Посторонний путь","path":"../escape.html"}]}}));
    assert!(d.preview.as_ref().unwrap().open_path.is_none() && d.tab == Tab::Files);
    assert!(d
        .read(d.preview.as_ref().unwrap().links[0].path.clone())
        .is_none());
    let req = d.simple("close").unwrap();
    d.receive(&json!({"event":"deskwork","seq":req["seq"]}));
    assert!(
        d.session.is_none()
            && d.history.is_empty()
            && d.preview.is_none()
            && root.session().is_dir()
    );
}

#[test]
fn compact_layout_preserves_choices_status_and_stop() {
    let root = Tree::new();
    for size in [vec2(886., 644.), vec2(892., 832.), vec2(1100., 780.)] {
        let (ctx, mut app) = fixture(Page::Deskwork);
        app.work = root.setup();
        let out = draw(&ctx, &mut app, size, vec![]);
        for label in [
            "Выбрать папку",
            "Открыть сеанс",
            "Создать сеанс",
            "Строк",
            "Номер варианта",
        ] {
            text_rect(&out, label);
        }
        app.work = root.start();
        let out = draw(&ctx, &mut app, size, vec![]);
        for label in [
            "Выполнить шаг",
            "Серия…",
            "Пауза",
            "Проверить",
            "Шаги",
            "Файлы",
            "Ход",
            "Проверка",
            "Папка",
            "Закрыть",
            "Открыть папку задания",
        ] {
            text_rect(&out, label);
        }
        app.work.confirm = true;
        let out = draw(&ctx, &mut app, size, vec![]);
        text_rect(&out, "Запустить серию");
        app.work.start_series().unwrap();
        let out = draw(&ctx, &mut app, size, vec![]);
        text_rect(&out, "Остановить    F9");
        app.state.halt.interrupt();
        app.tick();
        assert!(app.work.series.is_none() && !app.work.fresh);
        assert!(!app.state.pending && !app.state.mic);
    }
}

#[test]
fn keyboard_and_replies_without_pending_buttons_cannot_start_a_session() {
    let mut d = Deskwork::default();
    assert!(d.tick(false).is_none());
    d.receive(&json!({"event":"deskwork","seq":0,"session":{"path":"unselected"}}));
    assert!(d.session.is_none() && d.chosen.is_none());
    let ctx = Context::default();
    crate::theme::setup(&ctx);
    let _ = ctx.run(egui::RawInput::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| assert!(d.ui(ui, false).is_none()));
    });
    assert!(d.pending.is_none() && d.picker.is_none());
}

#[cfg(not(windows))]
#[test]
#[ignore = "Requires local worker, desk.npz and a fresh disposable LOCALAPPDATA"]
fn deskwork_live_ipc() {
    use crate::pages::layout_tests::click;
    use std::{env, thread};
    let profile = PathBuf::from(env::var_os("LOCALAPPDATA").expect("throwaway profile"));
    assert!(profile.starts_with(env::temp_dir()) && !profile.exists());
    let tree = Tree::new();
    let size = vec2(892., 832.);
    let (ctx, mut app) = fixture(Page::Deskwork);
    app.state.ready = false;
    app.state.id = 61;
    app.worker =
        Some(Worker::open(&env::current_dir().unwrap(), false, None, ctx.clone()).unwrap());
    let wait = |app: &mut crate::App, ready: fn(&Deskwork) -> bool| {
        let started = Instant::now();
        loop {
            let out = draw(&ctx, app, size, vec![]);
            assert!(app.state.warning.is_empty(), "{}", app.state.warning);
            assert!(app.work.notice.is_empty(), "{}", app.work.notice);
            if app.work.pending.is_none() && ready(&app.work) {
                return out;
            }
            assert!(started.elapsed() < Duration::from_secs(45));
            thread::sleep(Duration::from_millis(20));
        }
    };
    let press = |app: &mut crate::App, key: &str| {
        let out = draw(&ctx, app, size, vec![]);
        click(&ctx, app, size, text_rect(&out, key).center());
    };
    wait(&mut app, |d| !d.scenarios.is_empty());
    app.work.scenario = app
        .work
        .scenarios
        .iter()
        .position(|s| s.id == "books")
        .unwrap();
    app.work.chosen = Some(tree.0.clone());
    app.work.rows = 240;
    app.work.seed = 1;
    press(&mut app, "Создать сеанс");
    wait(&mut app, |d| d.session.is_some());
    let s = app.work.session.as_ref().unwrap();
    assert_eq!(s.scenario, "books");
    let base = s.path.clone();
    assert_eq!(base.parent(), Some(tree.0.as_path()));
    let preview = |app: &mut crate::App| {
        let names: Vec<_> = app
            .work
            .session
            .as_ref()
            .unwrap()
            .files
            .iter()
            .map(|f| f.path.clone())
            .collect();
        let mut tables = 0;
        let mut sites = 0;
        for name in &names {
            let packet = app.work.read(name.clone()).unwrap();
            app.work.issue(app.worker.as_ref(), Some(packet));
            wait(app, |d| d.preview.is_some());
            let p = app.work.preview.as_ref().unwrap();
            assert_eq!(p.relative, *name);
            tables += usize::from(!p.rows.is_empty());
            if let Some(path) = &p.open_path {
                assert_eq!(*path, base.join(name));
                assert_eq!(p.sha256.as_ref().unwrap().len(), 64);
                sites += 1;
            }
        }
        println!(
            "{} previews, {tables} tables, {sites} local HTML",
            names.len()
        );
        assert!(tables > 0 && sites > 0);
        app.work.tab = Tab::Steps;
    };
    preview(&mut app);
    press(&mut app, "Серия…");
    press(&mut app, "Запустить серию");
    assert!(app.work.series.is_some());
    // Emergency stop during the first step. The cancelled reply is superseded
    // by a fresh, paused receipt even if the step raced with cancellation.
    app.state.halt.interrupt();
    app.tick();
    wait(&mut app, |d| d.fresh && d.series.is_none());
    assert_eq!(app.work.session.as_ref().unwrap().status, "paused");
    press(&mut app, "Продолжить");
    wait(&mut app, |d| d.can_series());
    press(&mut app, "Серия…");
    press(&mut app, "Запустить серию");
    assert!(app.work.series.is_some());
    wait(&mut app, |d| d.check.is_some());
    let s = app.work.session.as_ref().unwrap();
    let check = app.work.check.as_ref().unwrap();
    println!(
        "{} steps, {} checks, score {}",
        s.steps,
        check.checks.len(),
        check.score
    );
    assert_eq!(s.status, "done");
    assert!(s.steps >= 29 && s.steps <= 64);
    assert_eq!(check.checks.len(), 15);
    assert!(check.ok && check.score == 1. && check.checks.iter().all(|v| v.ok));
    preview(&mut app);
    assert!(!app.state.busy && !app.state.pending && !app.state.mic && app.state.lines.is_empty());
    let close = app.work.simple("close");
    app.work.issue(app.worker.as_ref(), close);
    wait(&mut app, |d| d.session.is_none());
    app.work.chosen = Some(base.clone());
    press(&mut app, "Открыть сеанс");
    wait(&mut app, |d| d.check.is_some());
    assert_eq!(app.work.session.as_ref().unwrap().path, base);
    assert_eq!(app.work.check.as_ref().unwrap().score, 1.);
    // Only the test-owned new, verified direct child under the temp tree.
    drop(app);
    assert!(local::directory(&base) && base.parent() == Some(tree.0.as_path()));
    fs::remove_dir_all(base).unwrap();
}
