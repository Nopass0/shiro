use super::super::tests::{root, Fixture};
use super::*;
use std::fs;

#[test]
fn currency_values() {
    assert_eq!(model::money(Some(-1_234_520)), "−12 345,20");
    assert_eq!(model::money(Some(0)), "0,00");
    assert_eq!(model::money(None), "—");
}

fn load(path: &Path) -> Pick {
    let halt = Halt::default();
    let file = Snapshot::load(path.to_path_buf(), &halt).unwrap().0;
    model::load(&root(), file, Layout::default(), &halt, &halt, &mut vec![]).unwrap()
}

#[test]
#[ignore = "У изолированного подпроцесса должен быть доступ к локальному Python."]
fn two_sources_support_missing_units_after_approval() {
    let dir = Fixture::new();
    let a = dir.first();
    let b = a.with_file_name("Другая.csv");
    fs::write(&b, "Код;Сумма\nA01;1 252,12\nА02;35,88\nИтого;1 288,00\n").unwrap();
    let mut left = load(&a);
    let right = load(&b);
    left.chosen = [Some(0), Some(1)];
    assert_eq!(right.chosen, [Some(0), Some(1)]);
    let halt = Halt::default();
    assert!(model::compare(&root(), [left.clone(), right.clone()], false, &halt, &halt).is_err());
    let preview = model::compare(&root(), [left, right], true, &halt, &halt).unwrap();
    assert_eq!(preview.data.counts, [1, 1, 0, 0, 0, 0, 0]);
    assert_eq!(
        preview.data.totals,
        [Some(130000), Some(128800), Some(-1200)]
    );
    assert_eq!(preview.data.review, 2);
    assert!(preview.data.unit_confirmed);
    assert!(!preview.destination.output().exists());
    let mut saved = preview.save(&halt, &halt).unwrap();
    assert!(saved.book.path().exists());
    assert!(saved.draft.is_some());
    saved.preview = true;
    let posted = saved.write(&halt, &halt).unwrap();
    assert!(posted.message.unwrap().exists());
}

#[test]
#[ignore = "Нужны локальный Python и стандартная библиотека."]
fn drag_two_then_replace_and_refuse_stale_results() {
    use crate::{
        pages::layout_tests::{click, draw, fixture, text_rect},
        Page,
    };
    use egui::{vec2, DroppedFile, Pos2, RawInput, Rect};
    let dir = Fixture::new();
    let a = dir.first();
    let b = a.with_file_name("Вторая.csv");
    let c = a.with_file_name("Третья.csv");
    fs::write(&a, "Код;Сумма ₽\n0001;12\n0002;15\n").unwrap();
    fs::write(&b, "Код;Сумма ₽\n0002;12\n0001;15\n").unwrap();
    fs::write(&c, "Код;Сумма ₽\n0001;12\n0002;15\n").unwrap();
    let (ctx, mut app) = fixture(Page::Deskwork);
    app.root = root();
    let size = vec2(950., 770.);
    let drop_files = |app: &mut crate::App, files: &[PathBuf]| {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            dropped_files: files
                .iter()
                .map(|path| DroppedFile {
                    path: Some(path.clone()),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            eframe::App::update(app, ctx, &mut eframe::Frame::_new_kittest())
        });
    };
    let settle = |app: &mut crate::App| {
        let start = Instant::now();
        loop {
            let _ = draw(&ctx, app, size, vec![]);
            if !app.work.sheet.active() {
                return draw(&ctx, app, size, vec![]);
            }
            assert!(start.elapsed() < Duration::from_secs(30));
            thread::sleep(Duration::from_millis(10));
        }
    };
    let arm = |app: &mut crate::App| {
        let view = settle(app);
        let point = text_rect(&view, "Сравнить строки").center();
        click(&ctx, app, size, point);
    };
    let _ = settle(&mut app);
    drop_files(&mut app, &[a.clone(), b.clone()]);
    arm(&mut app);
    let _ = settle(&mut app);
    let view = app.work.sheet.pair.preview.as_ref().unwrap();
    assert_eq!(view.data.review, 2);
    assert_eq!(view.data.totals[2], Some(0));
    let dest = view.destination.output();
    assert!(!dest.exists());
    drop_files(&mut app, std::slice::from_ref(&c));
    assert!(app.work.sheet.pair.preview.is_none());
    arm(&mut app);
    drop_files(&mut app, &[a.clone(), c.clone()]);
    let _ = settle(&mut app);
    assert!(app.work.sheet.pair.preview.is_none());
    arm(&mut app);
    let out = settle(&mut app);
    assert_eq!(app.work.sheet.pair.preview.as_ref().unwrap().data.review, 0);
    let point = text_rect(&out, "Сохранить сопоставление").center();
    fs::write(&c, "Код;Сумма ₽\n0001;12\n0002;12\n").unwrap();
    click(&ctx, &mut app, size, point);
    let _ = settle(&mut app);
    assert!(app.work.sheet.pair.saved.is_none());
    assert!(!app.work.sheet.pair.message.is_empty());
    assert!(!dest.exists());
    assert_eq!(
        fs::read_to_string(&a).unwrap(),
        "Код;Сумма ₽\n0001;12\n0002;15\n"
    );
    drop_files(&mut app, &[a, b, c]);
    let _ = settle(&mut app);
    assert!(app.work.sheet.pair.preview.is_none());
    assert_eq!(app.work.sheet.pair.message, BAD_DROP);
}

#[test]
#[ignore = "Нужен подпроцесс для проверки отмены."]
fn global_stop_during_read_cancels_the_pair() {
    let dir = Fixture::new();
    let ctx = Context::default();
    let global = Halt::default();
    let mut panel = Panel::default();
    panel.poll(&ctx, &root(), &global);
    panel.open();
    panel.start(&ctx, Task::Copies(vec![(0, dir.first())]));
    global.stop();
    let start = Instant::now();
    while panel.active() {
        panel.poll(&ctx, &root(), &global);
        assert!(start.elapsed() < Duration::from_secs(30));
        thread::sleep(Duration::from_millis(5));
    }
    assert!(!panel.expanded);
    assert!(panel.slots.iter().all(Option::is_none));
    assert!(panel.preview.is_none());
    assert!(panel.saved.is_none());
}
