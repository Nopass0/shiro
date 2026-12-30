use super::*;
use crate::{
    pages::layout_tests::{click, draw, fixture, text_rect},
    Page,
};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    sync::atomic::AtomicU64,
    time::{Duration, Instant},
};
struct Fixture(PathBuf);
impl Fixture {
    fn new(text: impl AsRef<[u8]>) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "shiro-reader-{}-{}.txt",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let mut f = File::create_new(&path).unwrap();
        f.write_all(text.as_ref()).unwrap();
        drop(f);
        Self(path)
    }
    fn file(&self) -> File {
        File::open(&self.0).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn make(data: &Fixture) -> Index {
    Index::build(&mut data.file(), &|| false, &|_, _| {}).unwrap()
}

#[test]
fn exact_yo_digits_whitespace_punctuation_line_and_anchor() {
    let data=Fixture::new("\u{feff}Склад 174: отчётная запись.\r\n\nСклад 1740 — отчёт\r\nСкЛа́Д №174, отчёт сегодня.\r\nСклад 174\nотчёт пришёл");
    let mut index = make(&data);
    assert_eq!(index.lines, 6);
    for _ in 0..2 {
        let mut file = data.file();
        let res = index
            .search(&mut file, "«Склад 174 отчет»", &|| false)
            .unwrap();
        assert!(res.quoted);
        assert_eq!(res.count, 1);
        let p = &res.quotes[0];
        assert_eq!(p.line, 4);
        assert_eq!(
            p.offset,
            "\u{feff}Склад 174: отчётная запись.\r\n\nСклад 1740 — отчёт\r\n".len() as u64
        );
        assert_eq!(&p.text[p.focus.0..p.focus.1], "СкЛа́Д №174, отчёт");
        assert_eq!(
            index
                .search(&mut file, "Склад 173", &|| false)
                .unwrap()
                .count,
            0
        );
        index.release_cache();
    }
}

#[test]
fn top_rows_are_in_source_order_when_more_than_48_exact_hits() {
    let text = (0..75)
        .map(|i| format!("{} Ключ Ключ {}\n", "лист ".repeat(77 - i), i))
        .collect::<String>();
    let d = Fixture::new(text);
    let idx = make(&d);
    assert!(idx.pages() > 1);
    let r = idx
        .search(&mut d.file(), "\"ключ ключ\"", &|| false)
        .unwrap();
    assert_eq!(r.count, 75);
    assert_eq!(
        r.quotes.iter().map(|p| p.line).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
}

#[test]
fn release_cache_and_skip_do_not_change_neural_or_exact_results() {
    let mut text = String::new();
    for i in 1..1120 {
        text.push_str(&format!("В ящике {} лежат вещи. Сумма {}.\n", i, i % 93));
        if i == 844 {
            text.push_str("Семь маяков, пять лодок. Номер 10042.\n");
        }
        if i % 127 == 36 {
            text.push_str("Пять лодок, семь маяков.\n");
        }
    }
    let d = Fixture::new(text);
    let mut idx = make(&d);
    assert!(idx.cached());
    let queries = [
        "«семь маяков»",
        "маяк",
        "Сколько лодок?",
        "номер 10042",
        "количество в ящике",
        "СУММА 10",
        "«в ящике 10»",
        "«в»",
        "чужой",
        "7 19",
    ];
    let map = |r: index::Results| {
        (
            r.count,
            r.quotes
                .into_iter()
                .map(|p| (p.text, p.line, p.offset, p.focus))
                .collect::<Vec<_>>(),
        )
    };
    let mut file = d.file();
    let controls = queries
        .iter()
        .map(|q| map(idx.query(&mut file, q, &|| false, false).unwrap()))
        .collect::<Vec<_>>();
    for _ in 0..2 {
        for (q, expected) in queries.iter().zip(&controls) {
            assert_eq!(
                &map(idx.search(&mut file, q, &|| false).unwrap()),
                expected,
                "{q}"
            );
        }
        idx.release_cache();
    }
    assert!(!idx.cached());
    assert!(
        idx.search(&mut file, "«номер 10042»", &|| false)
            .unwrap()
            .read
            < idx.size / 2
    );
}

#[test]
fn late_changes_invalid_bytes_directions_and_unbounded_lines_are_rejected() {
    for raw in [
        vec![0u8; 90],
        vec![255, 254],
        vec![b' '; 65537],
        "блок\u{202e}321".as_bytes().to_vec(),
        vec![],
    ] {
        let d = Fixture::new(raw);
        assert!(Index::build(&mut d.file(), &|| false, &|_, _| {}).is_err());
    }
    let d = Fixture::new("Лист 44");
    let idx = make(&d);
    fs::write(&d.0, "Уже другой текст").unwrap();
    assert!(idx.search(&mut d.file(), "44", &|| false).is_err());
}

#[test]
fn no_intermediate_rows_on_interrupt_and_no_truncated_question() {
    let d = Fixture::new("слово ".repeat(65) + "\n");
    let idx = make(&d);
    assert!(Index::build(&mut d.file(), &|| true, &|_, _| {}).is_err());
    for bad in [
        " ".into(),
        "*".into(),
        "ab ".repeat(3000),
        (0..25).map(|i| format!("q{i} ")).collect(),
    ] {
        assert!(idx.search(&mut d.file(), &bad, &|| false).is_err());
    }
    let seen = std::cell::Cell::new(0);
    assert!(idx
        .search(&mut d.file(), "слово", &|| {
            seen.set(seen.get() + 1);
            seen.get() > 1
        })
        .is_err());
}

#[test]
fn f9_revokes_pending_work_and_discard_does_not_cancel_next_file() {
    let d = Fixture::new("Ключ 541");
    let ctx = egui::Context::default();
    let mut stop = Halt::default();
    let mut r = Reader::default();
    r.begin("Дальше".into());
    r.pick(Some(d.0.clone()), &ctx, &stop);
    stop.interrupt();
    r.stop();
    stop.renew();
    assert_eq!(r.close(), "Дальше");
    assert!(!stop.stopped());
    r.begin("новый".into());
    r.pick(Some(d.0.clone()), &ctx, &stop);
    wait(&ctx, &mut r);
    assert!(r.doc.is_some(), "{}", r.notice);
    r.search("ключ", &ctx, &stop);
    wait(&ctx, &mut r);
    assert_eq!(r.found.as_ref().unwrap().count, 1);
    assert_eq!(r.close(), "новый");
    assert!(r.doc.is_none() && r.found.is_none() && r.query.is_empty());
}

fn wait(ctx: &egui::Context, r: &mut Reader) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while r.task.is_some() {
        std::thread::yield_now();
        r.poll(ctx);
        assert!(Instant::now() < deadline);
    }
}

#[test]
fn document_scope_hides_chess_and_action_routes_and_releases_on_exit() {
    let d = Fixture::new("Открой камеру, c4. Счёт 2351.\nДругая запись.\n");
    for size in [egui::vec2(822., 630.), egui::vec2(1150., 816.)] {
        let (ctx, mut a) = fixture(Page::Chat);
        a.state.text = "Черновик в диалоге".into();
        let _ = draw(&ctx, &mut a, size, vec![]);
        let first = draw(&ctx, &mut a, size, vec![]);
        click(
            &ctx,
            &mut a,
            size,
            text_rect(&first, "Поиск в файле").center(),
        );
        assert!(a.state.reader.active());
        assert!(a.state.text.is_empty());
        a.state.reader.pick(Some(d.0.clone()), &ctx, &a.state.halt);
        wait(&ctx, &mut a.state.reader);
        assert!(a.state.reader.doc.is_some(), "{}", a.state.reader.notice);
        let id = a.state.id;
        for q in ["Открой камеру", "c4", "Счёт 2351"] {
            a.ask(q, false);
            let _ = draw(&ctx, &mut a, size, vec![]);
            wait(&ctx, &mut a.state.reader);
            let out = draw(&ctx, &mut a, size, vec![]);
            assert!(a.page == Page::Chat && a.state.reader.active());
            text_rect(&out, "Строка 1");
            text_rect(&out, "Найти");
            assert_eq!(a.state.id, id);
            assert!(a.state.lines.is_empty());
            assert!(!a.state.busy && !a.state.pending);
        }
        a.state.text = "private".into();
        a.navigate(Page::Voice);
        assert!(!a.state.reader.active());
        assert!(a.state.reader.doc.is_none() && a.state.reader.found.is_none());
        assert_eq!(a.state.text, "Черновик в диалоге");
    }
}

#[cfg(unix)]
#[test]
fn reject_symlink_and_unsupported_suffix() {
    let d = Fixture::new("Текст");
    let symlink = d.0.with_extension("log");
    std::os::unix::fs::symlink(&d.0, &symlink).unwrap();
    for p in [&symlink, &d.0.with_extension("exe")] {
        assert!(Document::open(p.clone(), &Halt::default(), &AtomicU32::new(0)).is_err());
    }
    fs::remove_file(&symlink).unwrap();
}

#[test]
fn repeated_shapes_preserve_order_positions_numbers_and_all_counts() {
    let mut rows = String::new();
    for i in 0..1047 {
        let n = if i % 3 == 0 {
            i
        } else if i % 5 == 0 {
            i + 915
        } else {
            100_057 + i
        };
        let key = ["Город", "город", "Города", "городской", "городу", "горы"][i % 6];
        let tail = if i % 7 == 0 { "окно" } else { "дупло" };
        let space = if i % 11 == 0 { "      " } else { " " };
        rows.push_str(&format!("{n} {key} {space}{tail} {i}.\r\n"));
        if i % 13 == 0 {
            rows.push_str("\n");
        }
    }
    let d = Fixture::new(rows);
    let mut file = d.file();
    let mut idx = make(&d);
    assert!((6..100).contains(&idx.groups()));
    let full = |r: index::Results| {
        (
            r.count,
            r.quotes
                .into_iter()
                .map(|p| (p.line, p.offset, p.text, p.focus, p.strong, p.sentence))
                .collect::<Vec<_>>(),
        )
    };
    let queries = [
        "Город",
        "города",
        "горы",
        "окно",
        "дупло город",
        "Городской",
        "В каком году город получит окно?",
        "Сколько городов?",
        "окно 100064",
        "«город окно»",
        "«100061 Городу»",
        "зонт",
    ];
    for pass in 0..2 {
        for q in queries {
            let a = idx.search(&mut file, q, &|| false).unwrap();
            if pass == 0 && q == "окно" {
                assert_eq!(a.count, 150);
                assert!(a.read < 512);
            }
            let ref_out = idx.query(&mut file, q, &|| false, false).unwrap();
            assert_eq!(full(a), full(ref_out), "{q}");
        }
        idx.release_cache();
        assert_eq!(idx.groups(), 0);
    }
}
#[test]
fn no_pattern_fallback_can_lose_a_late_outlier() {
    // More distinct patterns than the dictionary accepts.
    let text: String = (0..8500u32)
        .map(|i| format!("Позиция{}: {}.\n", i, char::from_u32(0x4e00 + i).unwrap()))
        .collect();
    let d = Fixture::new(text + "Отдельная память. Будет окно.\n");
    let mut idx = make(&d);
    assert_eq!(idx.groups(), 0);
    idx.release_cache();
    let a = idx.search(&mut d.file(), "окно", &|| false).unwrap();
    assert_eq!(a.count, 1);
    assert_eq!(a.quotes[0].line, 8501);
}

#[test]
fn literal_is_bound_to_exact_unicode_offsets_and_revocable() {
    let source = "📄 Цена 41 ₽. Итоговая сумма 41 ₽.";
    let answer = "41 ₽";
    let offset = source.rfind(answer).unwrap();
    let chars = source[..offset].chars().count() as u64;
    let mut r = Reader::default();
    r.begin("".into());
    r.found = Some(Results {
        quotes: vec![index::Passage {
            text: source.to_string(),
            line: 1,
            offset: 0,
            focus: (0, source.len()),
            value: None,
            sentence: true,
            strong: true,
            left: false,
            right: false,
        }],
        ..Default::default()
    });
    for (position, raw) in [
        (None, answer),
        (Some(chars + 1), answer),
        (Some(chars), "42 ₽"),
        (Some(u64::MAX), answer),
    ] {
        r.pending = Some((0, true));
        r.receive_at(raw, false, position);
        assert!(r.literal.is_none() && !r.notice.is_empty());
    }
    r.pending = Some((0, true));
    r.receive_at(answer, false, Some(chars));
    assert_eq!(r.literal, Some((0, offset, offset + answer.len())));
    r.reset();
    r.receive_at(answer, false, Some(chars));
    assert!(r.literal.is_none());
    r.pending = Some((1, true));
    r.stop();
    r.receive_at(answer, false, Some(chars));
    assert!(r.literal.is_none());
}

#[path = "live.rs"]
mod live;

#[test]
fn single_voice_grant_expires_on_playback_change_or_stop() {
    let source = "Проект «Сокол». Бюджет 84 300 рублей.";
    let ctx = egui::Context::default();
    let mut r = Reader::default();
    let halt = Halt::default();
    let d = Fixture::new(source);
    r.audio_fixture(d.0.clone(), &ctx, &halt);
    let q = "Какой бюджет проекта Сокол?";
    r.search(q, &ctx, &halt);
    wait(&ctx, &mut r);
    let offset = source.split_once("84").unwrap().0.chars().count() as u64;
    let answer = |r: &mut Reader| {
        r.pending = Some((0, true));
        r.receive_at("84 300 рублей", false, Some(offset));
        r.reply_once()
    };
    assert_eq!(answer(&mut r), None);
    r.hands_free = true;
    assert!(!r.auto_check());
    r.ask_aloud = true;
    assert!(r.auto_check());
    assert!(!r.auto_check());
    assert_eq!(answer(&mut r).as_deref(), Some("84 300 рублей"));
    assert!(answer(&mut r).is_none());
    for mode in 0..3 {
        r.ask_aloud = true;
        assert!(r.auto_check());
        match mode {
            0 => r.stop(),
            1 => r.mute_file(),
            _ => r.disarm(),
        }
        assert!(answer(&mut r).is_none());
        r.hands_free = true;
    }
    let found = r.found.as_mut().unwrap();
    found.count = 2;
    r.ask_aloud = true;
    assert!(!r.auto_check());
    assert!(answer(&mut r).is_none());
    r.found.as_mut().unwrap().count = 1;
    r.ask_aloud = true;
    assert!(r.auto_check());
    r.close();
    assert!(!r.hands_free);
    assert!(answer(&mut r).is_none());
}

#[cfg(unix)]
#[test]
fn replacement_after_answer_request_revokes_voice() {
    let ctx = egui::Context::default();
    let mut r = Reader::default();
    let halt = Halt::default();
    let d = Fixture::new("Бюджет 123 руб.");
    r.audio_fixture(d.0.clone(), &ctx, &halt);
    r.hands_free = true;
    r.search("Какой бюджет?", &ctx, &halt);
    wait(&ctx, &mut r);
    r.ask_aloud = true;
    assert!(r.auto_check());
    r.pending = Some((0, true));
    fs::write(&d.0, "Бюджет отозван.").unwrap();
    r.receive_at("123", false, Some(7));
    assert!(r.reply_once().is_none());
}

#[test]
fn spoken_confirmation_matches_one_file_and_one_question() {
    let ctx = egui::Context::default();
    let mut r = Reader::default();
    let halt = Halt::default();
    let d = Fixture::new("Проект «След». Бюджет 120 рублей. Проект «След 2». Бюджет 190 рублей.");
    r.audio_fixture(d.0.clone(), &ctx, &halt);
    r.hands_free = true;
    let raw = serde_json::json!(["След", "След 2"]);
    let opts = raw.as_array();
    r.search("какой бюджет проекта слет", &ctx, &halt);
    wait(&ctx, &mut r);
    r.requested = Some(0);
    r.offer_choices(opts);
    assert!(!r.choosing());
    r.ask_aloud = true;
    assert!(r.auto_check());
    r.offer_choices(serde_json::json!(["След", "Иной"]).as_array());
    assert!(!r.choosing());
    r.offer_choices(opts);
    assert!(r.choosing());
    assert!(r.reply_once().unwrap().contains("второй"));
    assert!(r.reply_once().is_none());
    for q in [
        "да",
        "нет",
        "не второй",
        "первый или второй",
        "расходы на второй проект",
        "два",
        "1",
    ] {
        assert_eq!(r.ordinal(q), None);
    }
    assert_eq!(r.ordinal("второй вариант"), Some(1));
    assert!(r.choose(1));
    r.stop();
    assert!(!r.choosing() && r.chosen.is_none());
    r.ask_aloud = true;
    assert!(r.auto_check());
    r.offer_choices(opts);
    r.choose_until = Some(std::time::Instant::now());
    assert!(!r.choose(1));
    assert!(r.ordinal("второй").is_none());
    r.close();
    assert!(!r.hands_free);
}

#[test]
fn selecting_a_different_file_discards_the_queued_utterance() {
    let ctx = egui::Context::default();
    let halt = Halt::default();
    let d = Fixture::new("Участок 19");
    let next = Fixture::new("Участок 20");
    let mut r = Reader::default();
    r.audio_fixture(d.0.clone(), &ctx, &halt);
    r.hands_free = true;
    r.queued = Some(("Где участок 19?".into(), true));
    r.receive_scores(Some(&"x".repeat(2000)));
    assert!(r.file_scores.is_some());
    r.pick(Some(next.0.clone()), &ctx, &halt);
    wait(&ctx, &mut r);
    assert!(r.doc.is_some());
    assert!(r.queued.is_none() && r.file_scores.is_none() && !r.hands_free);
    assert!(r.query.is_empty() && r.found.is_none());
    assert!(r.reply_once().is_none());
}

#[test]
fn uncertain_narrative_remains_visible_and_does_not_play() {
    let ctx = egui::Context::default();
    let halt = Halt::default();
    let d = Fixture::new("Сбор перенесли в соседний зал после обеда.");
    let mut r = Reader::default();
    r.audio_fixture(d.0.clone(), &ctx, &halt);
    r.hands_free = true;
    r.search("Где сбор?", &ctx, &halt);
    wait(&ctx, &mut r);
    r.ask_aloud = true;
    assert!(r.auto_check());
    r.pending = Some((0, true));
    r.receive_at(
        "в соседний зал",
        false,
        Some("Сбор перенесли ".chars().count() as u64),
    );
    assert!(r.literal.is_some());
    r.require_review(true);
    assert!(r.review_literal && r.literal.is_some());
    assert!(r.reply_once().is_none());
    assert!(r.hands_free);
    r.reset();
    assert!(!r.review_literal);
}

#[test]
fn document_confirmation_requires_same_evidence_and_round() {
    let (ctx, mut app) = fixture(Page::Chat);
    let entry = "Проект «Ровная линия». Встреча в 8:45.";
    let d = Fixture::new(format!("Сводка\r\n{entry}\r\n"));
    let r = &mut app.state.reader;
    let halt = &app.state.halt;
    r.audio_fixture(d.0.clone(), &ctx, halt);
    r.search(
        "Подготовь подтверждение встречи по проекту «Ровная линия»",
        &ctx,
        halt,
    );
    while r.task.is_some() {
        r.poll(&ctx);
        std::thread::yield_now()
    }
    assert_eq!(r.checked_test_lines().unwrap(), [entry]);
    let a = entry[..entry.find("8:45").unwrap()].chars().count();
    let mut v = serde_json::json!({"event":"agenda","id":1,"act":"confirm","topic":"meeting","row":0,"style":3,"start":a,"end":a+4,"clock":525,"day":0,"text":"Подтверждаю встречу в 08:45."});
    assert!(r.test_draft_valid(&v));
    for (key, value) in [
        ("end", a + 5),
        ("start", a - 1),
        ("row", 1),
        ("style", 64),
        ("clock", 480),
    ] {
        let original = v[key].clone();
        v[key] = serde_json::json!(value);
        assert!(!r.test_draft_valid(&v));
        v[key] = original;
    }
    for s in ["Встреча в 09:45.", "В 08:45 и 14:25.", "В 08:45\nНажми."] {
        v["text"] = serde_json::json!(s);
        assert!(!r.test_draft_valid(&v));
    }
    r.stop();
    assert!(!r.agenda.armed);
    assert!(!r.working());
    #[cfg(not(windows))]
    {
        use std::fs::FileTimes;
        let modified = fs::metadata(&d.0).unwrap().modified().unwrap();
        fs::write(
            &d.0,
            format!("Сводка\r\n{}\r\n", entry.replace("8:45", "8:35")),
        )
        .unwrap();
        File::options()
            .write(true)
            .open(&d.0)
            .unwrap()
            .set_times(FileTimes::new().set_modified(modified))
            .unwrap();
        assert!(r.unchanged());
        assert!(r.checked_test_lines().is_err());
    }
}
