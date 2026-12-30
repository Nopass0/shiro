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
    assert!(model::compare(
        &root(),
        [left.clone(), right.clone()],
        false,
        None,
        &halt,
        &halt
    )
    .is_err());
    let preview = model::compare(&root(), [left, right], true, None, &halt, &halt).unwrap();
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

#[test]
fn sheet_pair_condition_strict_speech_and_keyboard_leave_ambiguous_requests_inactive() {
    use condition::Test::*;
    for (command, test, draft, limit, unit) in [
        (
            "В черновик только разницы свыше ста рублей.",
            AbsGt,
            true,
            Some(10_000),
            "₽",
        ),
        (
            "Сравни две таблицы. В письмо только дубли.",
            Duplicates,
            true,
            None,
            "",
        ),
        ("Покажи, чего нет во втором файле", Left, false, None, ""),
        (
            "Сверь файлы и покажи только во второй",
            Right,
            false,
            None,
            "",
        ),
        ("В письмо пары без числа", Missing, true, None, ""),
        ("Только строки без ключа", Unkeyed, false, None, ""),
        (
            "Сравни файлы, разница по модулю не меньше 1 250,02€",
            AbsGe,
            false,
            Some(125_002),
            "€",
        ),
        (
            "Подготовь письмо, если есть расхождение больше двух тысяч ста десяти рублей",
            AbsGt,
            true,
            Some(211_000),
            "₽",
        ),
        (
            "Выбери рост свыше двадцати двух килограммов",
            RiseGt,
            false,
            Some(2_200),
            "кг",
        ),
        (
            "Снижение больше шестисот восьмидесяти семи часов",
            DropGt,
            false,
            Some(68_700),
            "ч",
        ),
    ] {
        assert_eq!(
            Query::parse(command).unwrap(),
            Some(Query {
                test,
                draft,
                cutoff: limit,
                unit: unit.into()
            }),
            "{command}"
        )
    }
    assert_eq!(Query::parse("").unwrap(), None);
    for command in [
        "В письмо",
        "Покажи, что в первой",
        "Разницы больше ста",
        "Не показывай дубли",
        "В письмо разница больше ста пятидесяти ста рублей",
        "Покажи рост свыше восьми девяти рублей",
        "Разницы свыше ста 2 рублей",
        "Разницы больше 5,00 ₽ или 2 евро",
        "Снижение больше -30 ₽",
        "Рост больше +10 EUR",
        "Отправь письмо в отдел",
        "Покажи только дубли и нет в первой",
        "Разницы от 0 ₽",
        "Разницы от 12,5 шт",
        "В письмо разницы свыше тысячи и пятидесяти рублей",
        "Разницы больше 1,000 $",
    ] {
        assert!(
            Query::parse(command).is_err(),
            "Недопустимая команда принята — {command}"
        )
    }
    assert!(Query::parse(&format!("В письмо {}дубли", " ".repeat(180))).is_err());
}

#[test]
#[ignore = "Тест с двумя временными локальными копиями и подменой в процессе."]
fn sheet_pair_condition_compares_each_difference_even_if_totals_match() {
    let dir = Fixture::new();
    let a = dir.first();
    let b = a.with_file_name("Проверить.csv");
    fs::write(
        &a,
        "Код;Сумма ₽\nK01;10\nK02;200\nK03;40\nK04;170\nK05;30\n",
    )
    .unwrap();
    fs::write(
        &b,
        "Код;Сумма ₽\nK05;30\nK02;99,99\nK04;70\nK01;110,01\nK03;140\n",
    )
    .unwrap();
    let picks = [load(&a), load(&b)];
    let halt = Halt::default();
    for (line, n) in [
        ("В письмо только дубли", 0),
        ("Покажи разницы от 100 ₽", 4),
        ("Рост больше 100 ₽", 1),
        ("Снижение больше 100 ₽", 1),
        ("В черновик только разницы свыше ста рублей", 2),
    ] {
        let query = Query::parse(line).unwrap().unwrap();
        let mut preview = model::compare(
            &root(),
            picks.clone(),
            false,
            Some(query.clone()),
            &halt,
            &halt,
        )
        .unwrap();
        assert_eq!(preview.data.review, 4);
        assert_eq!(preview.data.totals[2], Some(0));
        assert_eq!(preview.data.subset.as_ref().unwrap().count, n);
        assert_eq!(preview.data.sample.len(), n);
        assert!(!preview.destination.output().exists());
        preview.data.subset.as_mut().unwrap().count = n + 1;
        assert!(!preview
            .data
            .subset
            .as_ref()
            .unwrap()
            .validate(&query, &preview.data));
        preview.data.subset.as_mut().unwrap().count = n;
        if n > 0 {
            let backup = std::mem::replace(&mut preview.data.sample[0][6], "123,77".into());
            assert!(!preview
                .data
                .subset
                .as_ref()
                .unwrap()
                .validate(&query, &preview.data));
            preview.data.sample[0][6] = backup;
        }
        if query.draft && n > 0 {
            let saved = preview.save(&halt, &halt).unwrap();
            assert!(saved.draft.is_some() && saved.preview);
            assert!(saved.message.is_none());
            let destination = saved.book.destination().unwrap().to_owned();
            fs::write(&b, "Другая версия").unwrap();
            assert!(saved.write(&halt, &halt).is_err());
            assert!(!destination.exists());
        }
    }
}

#[test]
#[ignore = "Только эмуляция событий и две временные копии."]
fn sheet_pair_condition_discards_cancelled_stale_overlapping_or_reordered_voice() {
    let dir = Fixture::new();
    let a = dir.first();
    let b = a.with_file_name("Проверить.csv");
    for p in [&a, &b] {
        fs::write(p, "Код;Сумма ₽\nA01;10\nA02;12\n").unwrap();
    }
    let picks = [load(&a), load(&b)];
    let ctx = Context::default();
    let idle = Halt::default();
    let mut panel = Panel::default();
    panel.poll(&ctx, &root(), &idle);
    panel.open();
    panel.slots = picks.clone().map(|p| {
        Some(Slot {
            source: p.source.clone(),
            layout: p.layout,
            tabs: p.view.tabs.clone(),
            loaded: Ok(p),
        })
    });
    let say = "В письмо только дубли";
    let arm = |panel: &mut Panel| {
        panel.audio(Some(3), true);
        panel.voice.arm(&picks[0], &picks[1]);
        assert!(panel.awaiting());
    };
    for i in 0..8 {
        arm(&mut panel);
        if i != 0 {
            assert!(panel.start_voice(7, 3));
        }
        match i {
            1 => panel.cancel_voice(),
            2 => panel.audio(Some(4), true),
            3 => assert!(panel.start_voice(8, 3)),
            4 => panel.slots[0]
                .as_mut()
                .unwrap()
                .loaded
                .as_mut()
                .unwrap()
                .chosen
                .swap(0, 1),
            5 => panel.changed_columns(),
            _ => (),
        }
        panel.finish_voice(
            if i == 6 { 8 } else { 7 },
            3,
            if i == 7 {
                "Отправь письмо"
            } else {
                say
            },
        );
        assert!(
            !panel.awaiting()
                && panel.request.is_empty()
                && panel.preview.is_none()
                && panel.saved.is_none()
        );
        if i == 4 {
            panel.slots[0]
                .as_mut()
                .unwrap()
                .loaded
                .as_mut()
                .unwrap()
                .chosen
                .swap(0, 1);
        }
    }
    arm(&mut panel);
    assert!(panel.start_voice(9, 3));
    panel.finish_voice(9, 3, say);
    assert_eq!(panel.request, say);
    panel.changed_columns();
    assert_eq!(panel.request, say);
    panel.clear();
    assert!(panel.request.is_empty() && !panel.awaiting());
}
