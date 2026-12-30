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
        ("Рост больше двух метров", RiseGt, false, Some(200), "м"),
        (
            "В письмо рост больше 3,25 см",
            RiseGt,
            true,
            Some(325),
            "см",
        ),
        (
            "Снижение свыше пяти километров",
            DropGt,
            false,
            Some(500),
            "км",
        ),
        ("Рост свыше семи минут", RiseGt, false, Some(700), "мин"),
        ("Разницы от 7 дней", AbsGe, false, Some(700), "дн"),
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

#[test]
#[ignore = "Настоящий локальный обработчик должен получить учебные файлы."]
fn sheet_pair_choice_in_memory_is_explicit_private_and_revocable() {
    let dir = Fixture::new();
    let a = dir.first();
    let b = a.with_file_name("Филиал.csv");
    let c = a.with_file_name("План.csv");
    let d = a.with_file_name("Факт.csv");
    fs::write(
        &a,
        "Заказ;Выручка магазина ₽;Выручка склада ₽\nA;250;300\nB;450;275\n",
    )
    .unwrap();
    fs::write(
        &b,
        "Заказ отдела;Получено всего ₽;Оплата поставщика ₽\nB;450;274\nA;250;301\n",
    )
    .unwrap();
    fs::write(
        &c,
        "Выручка склада руб.;Выручка магазина руб.;Заказ\n710;1040;D\n805;1170;C\n",
    )
    .unwrap();
    fs::write(
        &d,
        "Оплата поставщика руб.;Заказ отдела;Получено всего руб.\n804;C;1170\n715;D;1040\n",
    )
    .unwrap();
    let originals = [&a, &b, &c, &d].map(|name| fs::read(name).unwrap());
    let halt = Halt::default();
    let ctx = Context::default();
    let mut panel = Panel::default();
    panel.poll(&ctx, &root(), &halt);
    panel.open();
    let settle = |panel: &mut Panel| {
        let before = Instant::now();
        while panel.active() {
            panel.poll(&ctx, &root(), &halt);
            assert!(before.elapsed() < Duration::from_secs(45));
            thread::sleep(Duration::from_millis(10));
        }
    };
    let drop_pair = |panel: &mut Panel, a: &Path, b: &Path| {
        panel.load_drop(
            &ctx,
            &[a, b].map(|name| egui::DroppedFile {
                path: Some(name.to_owned()),
                ..Default::default()
            }),
        );
        settle(panel);
        assert!(panel.preview.is_none());
    };
    let get = |panel: &Panel| {
        panel
            .slots
            .each_ref()
            .map(|s| s.as_ref().unwrap().loaded.as_ref().unwrap().clone())
    };
    drop_pair(&mut panel, &a, &b);
    assert!(!panel.example.present());
    for slot in &mut panel.slots {
        slot.as_mut().unwrap().loaded.as_mut().unwrap().chosen = [Some(0), Some(2)];
    }
    panel.learn();
    assert!(!panel.example.present());
    panel.start(&ctx, Task::Compare(Box::new(get(&panel)), false, None));
    settle(&mut panel);
    assert_eq!(
        panel.preview.as_ref().unwrap().data.totals,
        [Some(57500), Some(57500), Some(0)]
    );
    assert!(!panel.example.present());
    panel.learn();
    assert!(panel.example.present());
    assert!(panel.example.proposal().is_none());
    drop_pair(&mut panel, &c, &d);
    assert_eq!(panel.example.proposal(), Some([[2, 0], [1, 0]]));
    assert!(!panel.example.applied());
    let before = get(&panel).map(|pick| pick.chosen);
    assert!(before.iter().any(|p| p[1].is_none()));
    panel.request = "В письмо только дубли".into();
    panel.accept_example();
    assert_eq!(panel.request, "В письмо только дубли");
    assert!(panel.example.applied());
    assert_eq!(
        get(&panel).map(|p| p.fields()),
        [Some([2, 0]), Some([1, 0])]
    );
    assert!(
        !panel.active() && !panel.confirmed && panel.preview.is_none() && panel.saved.is_none()
    );
    // Точно тот же фильтр, который виден на форме, должен уйти в расчёт.
    let query = Query::parse(&panel.request).unwrap();
    panel.start(&ctx, Task::Compare(Box::new(get(&panel)), false, query));
    settle(&mut panel);
    assert_eq!(
        panel.preview.as_ref().unwrap().data.totals,
        [Some(151500), Some(151900), Some(400)]
    );
    panel.forget();
    assert!(panel.preview.is_none());
    assert!(!panel.example.present());
    assert_eq!(get(&panel).map(|p| p.chosen), before);
    assert_eq!(
        [&a, &b, &c, &d].map(|name| fs::read(name).unwrap()),
        originals
    );
    assert!(!a.parent().unwrap().join("Сверка Shiro").exists());
}

#[test]
fn sheet_pair_choice_memory_refuses_conflicts_units_and_missing_roles() {
    use memory::{Columns, Memory};
    let headers = |cols: [&str; 4]| cols.map(str::to_owned);
    let units = |v: [&str; 4]| v.map(|u| Some(u.to_owned()));
    let first = headers([
        "Код заказа",
        "История",
        "Платёж магазина ₽",
        "Платёж отдела ₽",
    ]);
    let u = units(["", "", "₽", "₽"]);
    let example = [Columns {
        headers: &first,
        units: &u,
    }; 2];
    let mapping = [[0, 2], [0, 2]];
    let model = Memory::train(example, mapping).unwrap();
    assert_eq!(model.predict(example), Some(mapping));
    assert!(Memory::train(example, [[0, 0], [0, 1]]).is_none());
    assert!(Memory::train(example, [[0, 2], [0, 4]]).is_none());
    for [title, alt, measure] in [
        ["Платёж магазина ₽", "Платёж магазина (₽)", "₽"],
        ["Не платёж магазина ₽", "Платёж отдела ₽", "₽"],
        ["Платёж магазина 2025 ₽", "Платёж отдела ₽", "₽"],
        ["Платёж магазина €", "Платёж отдела €", "€"],
        ["Платёж магазина", "Платёж отдела", ""],
        ["Платёж магазина без НДС ₽", "Платёж отдела ₽", "₽"],
        ["Платёж магазина за день ₽", "Платёж отдела ₽", "₽"],
    ] {
        let other = headers(["Код заказа", "История", title, alt]);
        let units = units(["", "", measure, measure]);
        let query = Columns {
            headers: &other,
            units: &units,
        };
        assert_eq!(model.predict([example[0], query]), None, "{title}");
        assert_eq!(model.predict([query, example[1]]), None, "{title}");
    }
    let mut missing = u.to_vec();
    missing[2] = None;
    assert_eq!(
        model.predict([
            example[0],
            Columns {
                headers: &first,
                units: &missing
            }
        ]),
        None
    );
    let mut invalid = first.to_vec();
    invalid.pop();
    assert_eq!(
        model.predict([
            example[0],
            Columns {
                headers: &invalid,
                units: &u
            }
        ]),
        None
    );
    assert_eq!(model.predict(example), Some(mapping));
}

#[test]
fn sheet_pair_choice_changing_user_target_retrains_without_crossing_slot_order() {
    use memory::{Columns, Memory};
    let a = ["Номер заказа", "Выручка магазина ₽", "Стоимость товара ₽"].map(str::to_owned);
    let b = ["№ заявки", "Сумма поступления ₽", "Тариф ₽"].map(str::to_owned);
    let u = ["", "₽", "₽"].map(|s| Some(s.to_owned()));
    let left = Columns {
        headers: &a,
        units: &u,
    };
    let right = Columns {
        headers: &b,
        units: &u,
    };
    let old = [left, right];
    let new = [[0, 1], [0, 1]];
    let pick = [[0, 2], [0, 2]];
    for choice in [new, pick] {
        let model = Memory::train(old, choice).unwrap();
        assert_eq!(model.predict(old), Some(choice));
        assert_eq!(memory::stems_only(old, choice, old), Some(choice));
        assert_eq!(memory::cosine_only(old, choice, old), Some(choice));
        assert_eq!(model.predict([right, left]), None);
    }
}
#[test]
#[ignore = "Локальный Python читает только временные копии этой проверки."]
fn sheet_pair_choice_forgets_rejected_and_reset_runs() {
    let dir = Fixture::new();
    let a = dir.first();
    let b = a.with_file_name("Приёмка.csv");
    let ctx = Context::default();
    let halt = Halt::default();
    let mut panel = Panel::default();
    panel.poll(&ctx, &root(), &halt);
    panel.open();
    fs::write(&a, "Заказ;Начислено ₽\nA;155\nB;306\n").unwrap();
    fs::write(&b, "Заявка;Оплата ₽\nB;300\nA;155\n").unwrap();
    let values = [a.clone(), b.clone()].map(|p| {
        let source = Snapshot::load(p, &halt).unwrap().0;
        Some(Slot::read(
            &root(),
            source,
            Layout::default(),
            vec![],
            &halt,
            &halt,
        ))
    });
    panel.slots = values;
    for slot in &mut panel.slots {
        slot.as_mut().unwrap().loaded.as_mut().unwrap().chosen = [Some(0), Some(1)];
    }
    let pair = panel
        .slots
        .each_ref()
        .map(|s| s.as_ref().unwrap().loaded.as_ref().unwrap().clone());
    panel.preview = Some(Box::new(
        model::compare(&root(), pair, false, None, &halt, &halt).unwrap(),
    ));
    panel.learn();
    assert!(panel.example.present());
    panel.reset();
    panel.propose();
    assert_eq!(panel.example.proposal(), Some([[0, 1], [0, 1]]));
    panel.load_drop(&ctx, &[egui::DroppedFile::default()]);
    assert!(panel.example.proposal().is_none());
    assert!(!panel.example.applied());
    assert!(panel.example.present());
    assert!(panel.slots[0].is_none());
    panel.accept_example();
    assert!(panel.example.proposal().is_none() && !panel.example.applied());
    assert!(panel.preview.is_none());
    halt.stop();
    panel.poll(&ctx, &root(), &halt);
    assert!(!panel.expanded && !panel.example.present());
}

#[test]
fn sheet_pair_choice_invalid_or_ambiguous_units_do_not_train() {
    use memory::{Columns, Memory};
    let headers = ["Заказ", "Итог", "Количество"].map(str::to_owned);
    let implicit = [Some(String::new()), Some(String::new()), Some("₽".into())];
    let valid = [Some(String::new()), Some("₽".into()), Some("₽".into())];
    let example = Columns {
        headers: &headers,
        units: &implicit,
    };
    let other = Columns {
        headers: &headers,
        units: &valid,
    };
    let target = [[0, 1], [0, 1]];
    assert!(Memory::train([example, other], target).is_none());
    assert!(Memory::train([other, example], target).is_none());
    let ambiguous = ["Заказ", "Итого ₽", "Итого руб."].map(str::to_owned);
    let other = Columns {
        headers: &ambiguous,
        units: &valid,
    };
    assert!(Memory::train([other, other], target).is_none());
    let empty: Vec<Option<String>> = vec![];
    let invalid = Columns {
        headers: &headers,
        units: &empty,
    };
    assert!(Memory::train([invalid, invalid], target).is_none());
}

#[test]
fn sheet_pair_choice_explicit_unit_and_synonyms_can_move_but_require_all_four_roles() {
    use memory::{Columns, Memory};
    let x = ["Код заказа", "Цена ₽", "Сумма заказа ₽"].map(str::to_owned);
    let y = ["Номер заявки", "Тариф ₽", "Поступило ₽"].map(str::to_owned);
    let units = ["", "₽", "₽"].map(|s| Some(s.to_owned()));
    let pair = [&x, &y].map(|names| Columns {
        headers: names,
        units: &units,
    });
    let m = [[0, 2], [0, 2]];
    let model = Memory::train(pair, m).unwrap();
    let x1 = ["Итого по заказу ₽", "Заказ", "Стоимость единицы ₽"].map(str::to_owned);
    let y1 = ["Получено ₽", "Заявка", "Цена ₽"].map(str::to_owned);
    let u = ["₽", "", "₽"].map(|s| Some(s.to_owned()));
    let new = [&x1, &y1].map(|names| Columns {
        headers: names,
        units: &u,
    });
    assert_eq!(model.predict(new), Some([[1, 0], [1, 0]]));
    assert!(memory::stems_only(pair, m, new).is_none());
    let near = ["Поступило ₽", "Заявка", "Получено ₽"].map(str::to_owned);
    let fresh = Columns {
        headers: &near,
        units: &u,
    };
    // При одинаковом точном названии и новом синониме вывод требует проверки.
    let near2 = ["Получили на счёт ₽", "Заявка", "Получено ₽"].map(str::to_owned);
    let fresh2 = Columns {
        headers: &near2,
        units: &u,
    };
    assert!(model.predict([new[0], fresh2]).is_none());
    assert!(model.predict([new[0], fresh]).is_none());
}

#[test]
fn office_profiles_dont_cross_roles_or_approve_different_units() {
    use memory::{Columns, Memory, Profiles, Transfer};
    let titles = ["Заказ", "Выручка ₽", "Цена ₽"].map(str::to_owned);
    let other = ["Касса", "Сдано в банк ₽", "Цена ₽"].map(str::to_owned);
    let units = ["", "₽", "₽"].map(|v| Some(v.to_owned()));
    let source = Columns {
        headers: &titles,
        units: &units,
    };
    let alternate = Columns {
        headers: &other,
        units: &units,
    };
    let choice = [[0, 1]; 2];
    let examples = [source; 2];
    let mut list = Profiles::one(Memory::train(examples, choice).unwrap());
    assert_eq!(list.count(), 1);
    assert_eq!(list.inspect(examples), Transfer::Ready(choice));
    assert!(!list.add(examples, [[0, 2]; 2]));
    assert_eq!(list.count(), 1);
    let bad_units = ["", "€", "₽"].map(|v| Some(v.to_owned()));
    let bad = Columns {
        headers: &titles,
        units: &bad_units,
    };
    assert_eq!(list.inspect([source, bad]), Transfer::Uncertain(8));
    assert!(!list.add([alternate, bad], choice));
    assert_eq!(list.count(), 1);
    assert!(list.add([alternate; 2], choice));
    assert_eq!(list.count(), 2);
    assert_eq!(list.inspect(examples), Transfer::Ready(choice));
    assert_eq!(list.inspect([alternate; 2]), Transfer::Ready(choice));
    assert!(list.inspect([alternate, source]).mapping().is_none());
    assert_eq!(
        list.inspect([alternate, source]).after_confirmation(),
        Some(choice)
    );
    assert_eq!(
        list.inspect([source, alternate]).after_confirmation(),
        Some(choice)
    );
    assert!(list
        .inspect([alternate, bad])
        .after_confirmation()
        .is_none());
    assert!(list.inspect([alternate, bad]).mapping().is_none());
    assert!(!list.add([alternate; 2], choice));

    let both = ["Заказ", "Выручка ₽", "Касса", "Сдано в банк ₽", "Цена ₽"].map(str::to_owned);
    let measured = ["", "₽", "", "₽", "₽"].map(|s| Some(s.to_owned()));
    let combined = Columns {
        headers: &both,
        units: &measured,
    };
    assert_eq!(list.inspect([combined; 2]), Transfer::Conflict);
    assert!(list.inspect([combined; 2]).after_confirmation().is_none());
    assert_eq!(list.inspect([source, combined]), Transfer::Conflict);
    let combined = ["Заказ", "Сдано в банк ₽", "Цена ₽"].map(str::to_owned);
    let split = Columns {
        headers: &combined,
        units: &units,
    };
    assert!(list.inspect([split; 2]).after_confirmation().is_none());
}

#[test]
fn office_old_account_header_is_not_a_volume_field() {
    use memory::{Columns, Memory};
    let h = ["Заказ", "Л. счёт", "Итого л"].map(str::to_owned);
    let u = ["", "л", "л"].map(|v| Some(v.to_owned()));
    let pair = [Columns {
        headers: &h,
        units: &u,
    }; 2];
    assert!(Memory::train(pair, [[0, 1]; 2]).is_none());
    assert!(Memory::train(pair, [[1, 2]; 2]).is_some());
}

#[test]
#[ignore = "Чтение и сверка только временных копий локальным Python."]
fn office_profiles_session_adopts_second_only_after_review() {
    let fixture = Fixture::new();
    let source = fixture.first();
    let next = source.with_file_name("Расходы.csv");
    let files = [source, next];
    let ctx = Context::default();
    let halt = Halt::default();
    let mut panel = Panel::default();
    panel.poll(&ctx, &root(), &halt);
    panel.open();
    let refresh = |view: &mut Panel, labels: [&str; 2]| {
        view.reset();
        for ((slot, path), label) in view.slots.iter_mut().zip(files.iter()).zip(labels) {
            let csv = format!("{label};Цена ₽\nA;150;10\nB;300;20\n");
            fs::write(path, csv).unwrap();
            let source = Snapshot::load(path.to_owned(), &halt).unwrap().0;
            *slot = Some(Slot::read(
                &root(),
                source,
                Layout::default(),
                vec![],
                &halt,
                &halt,
            ));
        }
        view.propose();
    };
    let preview = |view: &mut Panel| {
        view.changed_columns();
        for slot in &mut view.slots {
            slot.as_mut().unwrap().loaded.as_mut().unwrap().chosen = [Some(0), Some(1)];
        }
        let selected = view
            .slots
            .each_ref()
            .map(|s| s.as_ref().unwrap().loaded.as_ref().unwrap().clone());
        view.preview = Some(Box::new(
            model::compare(&root(), selected, false, None, &halt, &halt).unwrap(),
        ));
    };
    refresh(&mut panel, ["Заказ;Выручка ₽"; 2]);
    preview(&mut panel);
    panel.learn();
    refresh(&mut panel, ["Касса;Сдано в банк ₽"; 2]);
    assert!(panel.example.may_extend());
    panel.learn_example(true);
    assert_eq!(panel.example.count(), 1);
    assert!(panel.example.proposal().is_none());
    preview(&mut panel);
    assert_eq!(panel.example.count(), 1);
    assert!(panel.example.may_extend());
    panel.learn_example(true);
    assert_eq!(panel.example.count(), 2);
    assert!(!panel.example.may_extend());
    for label in ["Заказ;Выручка ₽", "Касса;Сдано в банк ₽"] {
        refresh(&mut panel, [label; 2]);
        assert_eq!(panel.example.proposal(), Some([[0, 1]; 2]));
        assert!(panel.example.mixed().is_none());
        panel.apply_example(true);
        assert!(!panel.example.applied());
        assert!(panel.saved.is_none() && panel.preview.is_none());
    }
    refresh(&mut panel, ["Заказ;Выручка ₽", "Касса;Сдано в банк ₽"]);
    assert_eq!(panel.example.mixed(), Some([[0, 1]; 2]));
    assert!(panel.example.proposal().is_none());
    for s in &mut panel.slots {
        s.as_mut().unwrap().loaded.as_mut().unwrap().chosen = [Some(0), Some(1)];
    }
    let defaults = panel
        .slots
        .each_ref()
        .map(|s| s.as_ref().unwrap().loaded.as_ref().unwrap().clone());
    panel.start(&ctx, Task::Compare(Box::new(defaults), false, None));
    assert!(!panel.active() && panel.preview.is_none());
    panel.accept_example();
    assert!(!panel.example.applied());
    panel.apply_example(true);
    assert!(panel.preview.is_none() && panel.saved.is_none());
    assert!(panel.example.applied());
    panel.forget();
    assert!(!panel.example.applied() && !panel.example.present());
    assert!(!files[0].parent().unwrap().join("Сверка Shiro").exists());
}

#[path = "intent.rs"]
mod named;

#[test]
#[ignore = "Для проверок рабочих копий нужен локальный Python"]
fn check_pair_review_preserves_sheet_and_csv_requires_fresh_matching_copy() {
    let dir = Fixture::new();
    let first = dir.first();
    let other = first.with_file_name("Касса.csv");
    let raw = "Заказ;Сумма ₽\nA01;1252,12\nА02;47,88\nИтого;1300\n";
    fs::write(&other, raw).unwrap();
    let halt = Halt::default();
    let layout = Layout {
        tab: 0,
        csv: Csv {
            legacy: false,
            separator: CsvDelimiter::Semicolon,
        },
    };
    let mut panel = Panel::default();
    panel.open();
    let picks = [&first, &other].map(|file| {
        let (snap, _) = Snapshot::load(file.clone(), &halt).unwrap();
        let mut selected = Slot::read(&root(), snap, layout, vec![], &halt, &halt);
        selected.loaded.as_mut().unwrap().chosen = [Some(0), Some(1)];
        selected
    });
    let sheets = picks
        .each_ref()
        .map(|slot| slot.loaded.as_ref().unwrap().clone());
    let preview = model::compare(&root(), sheets, true, None, &halt, &halt).unwrap();
    assert_eq!(
        preview.discrepancies(),
        [
            Some(model::Discrepancy {
                prior: Some(129900),
                total: Some(130000)
            }),
            None
        ]
    );
    panel.slots = picks.map(Some);
    panel.preview = Some(Box::new(preview));
    panel.review = Some(review::Request::Confirm(0));
    assert!(panel.take_confirmed().is_none());
    panel.review = Some(review::Request::Approved(1));
    assert!(panel.take_confirmed().is_none());
    panel.review = Some(review::Request::Approved(0));
    let (source, tab, csv) = panel.take_confirmed().unwrap();
    assert!(panel.take_confirmed().is_none());
    assert_eq!(source.path(), first);
    assert_eq!(tab, 0);
    assert!(csv == layout.csv);
    let check = |src| perform(&root(), Action::ReviewCopy(src, tab), csv, &halt, &halt);
    let Outcome::Ready(view) = check(source.clone()).unwrap() else {
        panic!()
    };
    assert!(view.selected.is_empty() && view.source.direct_mode() == Some(true));
    assert!(!view.source.output().exists());
    let saved = panel.preview.take().unwrap().save(&halt, &halt).unwrap();
    assert!(saved.discrepancies[0].is_some() && saved.discrepancies[1].is_none());
    panel.saved = Some(Box::new(saved));
    panel.review = Some(review::Request::Approved(0));
    let taken = panel.take_confirmed().unwrap();
    assert_eq!(taken.0.path(), first);
    assert!(!view.source.output().exists());
    let changed = fs::read_to_string(&first)
        .unwrap()
        .replace("1 299", "1 313");
    fs::write(&first, &changed).unwrap();
    assert!(check(taken.0).is_err());
    assert_eq!(fs::read_to_string(&first).unwrap(), changed);
    assert_eq!(fs::read_to_string(&other).unwrap(), raw);
    assert!(!view.source.output().exists());
    panel.review = Some(review::Request::Approved(0));
    panel.reset();
    assert!(panel.take_confirmed().is_none());
}
