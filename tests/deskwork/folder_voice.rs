//! Проверяем распознавание границ команды и права на одно высказывание.
use super::*;
use crate::{deskwork::sheet::tests::Fixture, pages::layout_tests::fixture, App, Page};
use std::sync::atomic::Ordering;

const GEN: u64 = 27;
const ASK: &str = "выбери таблицу первый и сверь сумму";

#[test]
fn folder_voice_names_are_unique_even_after_casefold() {
    for (command, names, index, fields) in [
        (
            "Выбери таблицу СМЕНА и сверь возвраты",
            ["Смена.eml", "Смена.csv", "Смена 2.csv"],
            1,
            "Сверь возвраты",
        ),
        (
            "выбери письмо отчет проверь возвраты и выручку",
            ["Отчёт.EML", "Отчёт.xlsx", "Отчет новый.eml"],
            0,
            "Сверь возвраты и выручку",
        ),
        (
            "выбери таблицу план 45 пересчитай расход",
            ["План 54.xlsx", "План 45.eml", "План 45.XLSX"],
            2,
            "Сверь расход",
        ),
    ] {
        assert_eq!(
            suggestion(command, names.into_iter()),
            Ok((index, fields.into()))
        );
    }
    for names in [
        ["первый.csv", "ПЕРВЫЙ.xlsx"],
        ["Первый.eml", "Второй.xlsx"],
        ["Первый 1.csv", "Первый-2.csv"],
        ["Первый .csv", "Первый.csv.txt"],
        ["Первый.xlsx.eml", "Первый.csv.bat"],
        ["Первый.csv", "Первый и.xlsx"],
    ] {
        assert_eq!(suggestion(ASK, names.into_iter()), Err(AMBIGUOUS));
    }
    assert_eq!(
        suggestion(
            "выбери письмо отчет сверь сумму",
            ["Отчет.eml", "Отчёт.eml"].into_iter()
        ),
        Err(AMBIGUOUS)
    );
}

#[test]
fn folder_voice_rejects_side_effects_paths_and_unknown_fields() {
    for text in [
        "выбери первый сверь сумму",
        "выбери таблицу первый и сверь выружку",
        "выбери таблицу первый и сверь сумму и",
        "выбери таблицу первый и сверь сумму и сумму",
        "выбери таблицу первый и сверь сумму или возвраты",
        "выбери таблицу первый и сверь сумму а возвраты нет",
        "выбери таблицу первый и сверь сумму затем подготовь письмо",
        "выбери таблицу первый и сверь сумму и отправь его",
        "выбери таблицу первый и сверь сумму и замени файл",
        "выбери таблицу первый и сверь сумму удали исходник",
        "выбери таблицу ..\\первый сверь сумму",
        "выбери таблицу \\сервер\\первый сверь сумму",
        "выбери таблицу C:/первый сверь сумму",
        "выбери таблицу первый.csv сверь сумму",
        "выбери таблицу первый сверь сумму?",
        "выбери таблицу первый сверь сумму\nили доставку",
        "выбери таблицу пе\u{202e}рвый сверь сумму",
        "выбери таблицу первый и сверь",
        "почему нужно выбрать таблицу первый",
        "стоп",
        "",
    ] {
        assert!(
            suggestion(text, ["первый.csv"].into_iter()).is_err(),
            "{text}"
        );
    }
}

fn armed() -> (App, Fixture) {
    let (_, mut app) = fixture(Page::Deskwork);
    let dir = Fixture::new();
    let root = dir.first().parent().unwrap().to_owned();
    let catalog = Catalog::list(root, &Halt::default(), &Halt::default()).unwrap();
    app.state.mic = true;
    app.state.input_ready = true;
    app.sound.generation.store(GEN, Ordering::Release);
    app.work.sheet.expanded = true;
    app.work.sheet.folder.show(catalog);
    app.work.folder_audio(Some(GEN), true);
    app.work.sheet.folder.dictation.armed = Some(Instant::now());
    (app, dir)
}

fn packet(app: &mut App, id: u64, kind: &str, body: &str) {
    app.audio_event(json!({"event":kind,"text":body,"id":id,"generation":GEN}));
}

#[test]
fn folder_voice_only_suggests_the_item_without_reading() {
    let (mut app, dir) = armed();
    assert!(app.work.in_progress());
    packet(&mut app, 1, "voicing", "");
    packet(&mut app, 1, "partial", ASK);
    assert!(!app.state.partial.contains("первый"));
    assert!(app.work.sheet.folder.selected.is_none());
    // Даже пропавший после перечисления файл не мешает показать старое
    // имя. Весь ввод ещё ограничен данными из памяти списка.
    std::fs::remove_file(dir.first()).unwrap();
    packet(&mut app, 1, "heard", ASK);
    assert!(!app.work.in_progress());
    let sheet = &app.work.sheet;
    assert!(sheet.preview.is_none() && sheet.job.is_none() && sheet.saved.is_none());
    assert_eq!(sheet.folder.filter, "Первый.csv");
    assert_eq!(sheet.folder.query, "Сверь сумму");
    assert_eq!(sheet.folder.dictation.notice, REVIEW);
    let index = sheet.folder.selected.unwrap();
    let entry = sheet.folder.catalog.as_ref().unwrap().items[index].clone();
    assert!(entry.open(&Halt::default()).is_err());
    assert!(app.state.current.is_empty() && app.state.lines.is_empty());
    assert!(app.work.proposed().is_none());
}

#[test]
fn folder_voice_is_private_after_late_cancel_or_navigation() {
    for which in 0..8 {
        let (mut app, _dir) = armed();
        packet(&mut app, 1, "voicing", "");
        match which {
            0 => app.work.sheet.disarm_title(),
            1 => app.work.sheet.folder.clear(),
            2 => app.work.folder_audio(None, true),
            3 => app.navigate(Page::Chat),
            4 => app.work.sheet.folder.dictation.armed = Some(Instant::now() - LIFETIME),
            5 => app.work.sheet.global.interrupt(),
            6 => app.work.sheet.folder.query = "старое".into(),
            _ => app.work.folder_audio(Some(GEN + 1), true),
        }
        packet(&mut app, 1, "partial", ASK);
        packet(&mut app, 1, "heard", ASK);
        assert!(app.work.sheet.folder.selected.is_none());
        assert!(!app.work.in_progress());
        assert!(
            app.state.current.is_empty() && app.state.lines.is_empty(),
            "{which}"
        );
        assert!(!app.state.partial.contains("первый"));
        assert!(app.work.sheet.job.is_none() && app.work.sheet.retry.is_none());
    }
}

#[test]
fn folder_voice_does_not_merge_or_replay_commands() {
    for event in ["voicing", "incomplete", "ended"] {
        let (mut app, _dir) = armed();
        packet(&mut app, 1, "voicing", "");
        packet(&mut app, if event == "voicing" { 2 } else { 1 }, event, "");
        assert!(!app.work.in_progress());
        packet(&mut app, 1, "heard", ASK);
        if event == "voicing" {
            packet(&mut app, 2, "heard", ASK);
        }
        assert!(app.work.sheet.folder.selected.is_none());
        assert!(app.state.current.is_empty() && app.state.lines.is_empty());
    }
}

#[test]
fn folder_voice_does_not_hijack_the_following_question() {
    let (mut app, _dir) = armed();
    packet(&mut app, 1, "voicing", "");
    packet(
        &mut app,
        1,
        "heard",
        "выбери таблицу неизвестная сверь сумму",
    );
    assert_eq!(app.work.sheet.folder.dictation.notice, AMBIGUOUS);
    assert!(app.state.current.is_empty() && app.state.lines.is_empty());
    packet(&mut app, 2, "voicing", "");
    packet(&mut app, 2, "heard", "сколько времени");
    assert_eq!(app.state.current, "сколько времени");
    assert!(app.work.sheet.folder.selected.is_none());
}

#[test]
fn folder_voice_clears_suggested_fields_on_file_change() {
    let (mut app, _dir) = armed();
    packet(&mut app, 1, "voicing", "");
    packet(&mut app, 1, "heard", ASK);
    let panel = &mut app.work.sheet.folder;
    assert_eq!(panel.query, "Сверь сумму");
    panel.dictation.changed_source(&mut panel.query);
    assert!(panel.query.is_empty());
}

#[test]
fn folder_voice_short_form_is_scoped_by_type_title_and_fields() {
    let list = ["Восток.csv", "Восток.eml", "Весна.xlsx", "Мир.eml"];
    for (phrase, file, filter) in [
        ("Таблица Восток проверь доход", 0, "Сверь доход"),
        ("Письмо Восток пересчитай доход", 1, "Сверь доход"),
        (
            "Таблица Весна сверь доход и расход",
            2,
            "Сверь доход и расход",
        ),
        ("письмо мир проверь заказы", 3, "Сверь заказы"),
    ] {
        assert_eq!(parse::classify(phrase, list.into_iter(), false), Err(AGAIN));
        assert_eq!(
            suggestion(phrase, list.into_iter()),
            Ok((file, filter.into()))
        );
        assert_eq!(
            parse::classify(phrase, list.into_iter(), true),
            Ok((file, filter.into()))
        );
    }
    for phrase in [
        "Таблица Восток",
        "Письмо Восток и",
        "Таблицу Восток проверь доход",
        "Таблица Восток не проверь доход",
        "Таблица Востоков проверь доход",
        "таблица весна проверь расходы и отправь письмо",
        "письмо мир проверь заказы условно",
        "письмо мир проверь заказы и",
        "письмо мир свесь заказы",
        "таблица мир проверь заказы",
        "письмо весна проверь доход",
        "открой письмо мир проверь заказы",
        "выбили письмо мир проверь заказы",
        "таблица весна проверь доход и доход",
    ] {
        assert!(
            parse::classify(phrase, list.into_iter(), true).is_err(),
            "{phrase}"
        );
    }
    assert!(parse::classify(
        "Таблица Восток проверь доход",
        ["Восток.csv", "Восток.xlsx"].into_iter(),
        true,
    )
    .is_err());
}

#[test]
fn folder_voice_recognizes_preview_but_no_storage_or_send() {
    let names = ["Восток.csv", "Восток.eml", "Отчёт.xlsx"];
    let expected = "Сверь доход. При разнице покажи черновик";
    for task in [
        "письмо восток проверь доход при разнице покажи черновик",
        "выбери письмо восток и сверь доход если есть расхождения подготовь черновик",
        "письмо восток пересчитай доход если итоги расходятся покажи черновик",
    ] {
        assert_eq!(
            suggestion(task, names.into_iter()),
            Ok((1, expected.into()))
        );
        assert_eq!(
            parse::optional_preview(expected),
            Ok(Some((vec!["доход".into()], Requested::Letter)))
        );
    }
    for clause in [
        "при разнице покажи",
        "при разнице покажи черновик и напиши",
        "если нет расхождений подготовь черновик",
        "если есть расхождения отправь письмо",
        "если есть расхождения сохрани черновик",
        "при разнице покажи черновик без проверки",
        "и без разницы покажи черновик",
    ] {
        assert!(suggestion(
            &format!("письмо восток проверь доход {clause}"),
            names.into_iter()
        )
        .is_err());
    }
    let (mut app, _dir) = armed();
    packet(&mut app, 1, "voicing", "");
    packet(
        &mut app,
        1,
        "heard",
        "таблица первый проверь доход при разнице покажи черновик",
    );
    let folder = &app.work.sheet.folder;
    assert_eq!(folder.query, expected);
    assert!(
        app.work.sheet.preview.is_none()
            && app.work.sheet.saved.is_none()
            && app.work.sheet.job.is_none()
    );
    assert_eq!(
        app.work.sheet.title_review(),
        Some(json!(["Первый.csv", expected]))
    );
}

#[test]
fn folder_voice_word_is_only_an_explicit_preview() {
    let names = ["Весна.csv", "Весна.eml", "Весна новая.eml"];
    let expected = "Сверь расходы. При разнице покажи отчёт";
    let prompt = "письмо весна проверь расходы при разнице покажи отчет";
    assert_eq!(
        suggestion(prompt, names.into_iter()),
        Ok((1, expected.into()))
    );
    assert_eq!(
        parse::optional_preview(expected),
        Ok(Some((vec!["расходы".into()], Requested::Word)))
    );
    for ending in [
        "не показывай отчёт",
        "покажи отчёт и открой в браузере",
        "покажи отчёт и черновик",
        "отправь отчёт",
        "сохрани отчет",
        "покажи отчеты",
    ] {
        assert!(suggestion(
            &format!("письмо весна проверь расходы при разнице {ending}"),
            names.into_iter()
        )
        .is_err());
    }
    let (mut app, _dir) = armed();
    packet(&mut app, 1, "voicing", "");
    packet(
        &mut app,
        1,
        "heard",
        "таблица первый проверь расходы при разнице покажи отчет",
    );
    assert_eq!(
        app.work.sheet.title_review(),
        Some(json!(["Первый.csv", expected]))
    );
    let sheet = &app.work.sheet;
    assert!(sheet.preview.is_none() && sheet.saved.is_none() && sheet.job.is_none());
}

const UNCLEAR: &str = "таблица первый свель сумму и возвраты";

fn ask_fix(app: &mut App) {
    packet(app, 1, "voicing", "");
    packet(app, 1, "heard", UNCLEAR);
    let sheet = &app.work.sheet;
    assert!(sheet.folder.dictation.offer.is_some());
    assert!(sheet.preview.is_none() && sheet.job.is_none());
    assert!(
        sheet.folder.selected.is_none()
            && sheet.folder.query.is_empty()
            && sheet.folder.filter.is_empty()
    );
    assert!(app.state.current.is_empty() && app.state.lines.is_empty());
    assert_eq!(
        sheet.title_review(),
        Some(
            json!({"name":"Первый.csv","query":"Сверь сумму и возвраты","heard":"свель","proposed":"сверь","confirmed":false})
        )
    );
}

fn accept_fix(panel: &mut Panel) {
    let catalog = panel.catalog.as_ref().unwrap();
    panel.dictation.accept(
        catalog,
        &mut panel.filter,
        &mut panel.query,
        &mut panel.selected,
    );
}

#[test]
fn folder_voice_proposed_edit_never_opens_and_requires_an_extra_click() {
    let (mut app, dir) = armed();
    std::fs::remove_file(dir.first()).unwrap();
    ask_fix(&mut app);
    let sheet = &mut app.work.sheet;
    accept_fix(&mut sheet.folder);
    assert_eq!(
        sheet.title_review(),
        Some(json!(["Первый.csv", "Сверь сумму и возвраты"]))
    );
    assert!(sheet.preview.is_none() && sheet.job.is_none() && sheet.saved.is_none());
    assert!(sheet.folder.dictation.offer.is_none());
    let item = &sheet.folder.catalog.as_ref().unwrap().items[sheet.folder.selected.unwrap()];
    assert!(item.clone().open(&Halt::default()).is_err());
    sheet
        .folder
        .dictation
        .changed_source(&mut sheet.folder.query);
    assert!(sheet.folder.query.is_empty());
}

#[test]
fn folder_voice_pending_edit_lifetime_is_local_and_not_reusable() {
    for mode in 0..9 {
        let (mut app, _dir) = armed();
        ask_fix(&mut app);
        match mode {
            0 => app.work.sheet.disarm_title(),
            1 => app.work.folder_audio(None, true),
            2 => app.work.folder_audio(Some(GEN + 1), true),
            3 => {
                app.work
                    .sheet
                    .folder
                    .dictation
                    .offer
                    .as_mut()
                    .unwrap()
                    .created -= LIFETIME
            }
            4 => app.work.sheet.folder.filter = "Смена".into(),
            5 => app.work.sheet.folder.query = "Моя команда".into(),
            6 => app.work.sheet.folder.dictation.offer.as_mut().unwrap().name = "Чужое.csv".into(),
            7 => packet(&mut app, 2, "voicing", ""),
            _ => app.work.sheet.folder.dictation.reset(),
        }
        let sheet = &mut app.work.sheet;
        accept_fix(&mut sheet.folder);
        assert!(sheet.folder.dictation.offer.is_none());
        assert!(sheet.folder.selected.is_none() && sheet.job.is_none() && sheet.preview.is_none());
        if mode == 5 {
            assert_eq!(sheet.folder.query, "Моя команда");
        }
    }
}

#[test]
fn folder_voice_no_repair_for_filename_extra_action_unclear_unit_or_negation() {
    let folder = ["Склад.csv", "Склад.eml", "Склад копия.csv"];
    for q in [
        "письмо склад не свель сумму",
        "письмо склад свель сумму дополнительно",
        "таблица склад свель сумму в валюте",
        "таблица склад свель сумму и отправь письмо",
        "таблица склад свель сумму потом сохрани отчет",
        "письмо склат свель сумму",
        "таблица склат сверь сумму",
        "таблица склад и свель выружку",
        "таблица склад свель сумму при разнице отправь черновик",
        "таблица склад свель недоходы",
        "таблица склад свель итоги и",
        "таблица склад проверь проход",
        "таблица склад пересчитала доход",
        "выброси таблицу склад и сверь сумму",
        "письмо склад проверь налоги",
        "таблица склад свель сумму при разнице покажи отчет и черновик",
        "таблица склад свель сумму вместо расходов",
    ] {
        assert!(parse::suggestion(q, folder.into_iter()).is_err(), "{q}");
        assert!(rank::propose(q, &folder).is_none(), "{q}");
    }
    let query = "таблица склад свель сумму";
    assert!(rank::propose(query, &["Склад.csv", "Склад.xlsx"]).is_none());
    assert!(rank::propose(query, &["Склад.eml"]).is_none());
    assert!(rank::propose(query, &vec!["Склад.csv"; 65]).is_none());
    let c = rank::propose(query, &folder).unwrap();
    assert_eq!(
        (c.index, c.suggested, c.heard.as_str()),
        (0, "сверь", "свель")
    );
    let c = rank::propose(
        "письмо склад проверь выружку при разнице покажи отчет",
        &folder,
    )
    .unwrap();
    assert_eq!(
        (c.index, c.suggested, c.query.as_str()),
        (1, "выручку", "Сверь выручку. При разнице покажи отчёт")
    );
}
