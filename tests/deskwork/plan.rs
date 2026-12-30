use super::*;
use crate::{
    pages::layout_tests::{draw, fixture, text_rect},
    Page,
};

fn answer(seq: u64) -> Value {
    json!({"event":"deskwork","seq":seq,"office_plan":{
        "seed":576983278,"project":7,"sender":2,"group":1,"fields":5,"inspect":true,
        "mail":true,"document":true,"condition":{"field":4,"relation":"gt","value":100000},
        "score":0.997
    }})
}

#[test]
fn final_transcript_can_only_propose_a_plan() {
    use std::sync::atomic::Ordering;
    let (_ctx, mut app) = fixture(Page::Deskwork);
    app.state.mic = true;
    app.sound.generation.store(2, Ordering::Release);
    app.audio_event(json!({"generation":2,"event":"voicing","id":10}));
    app.audio_event(json!({"generation":2,"event":"partial","id":10,"text":EXAMPLE}));
    app.audio_event(json!({"generation":1,"event":"heard","id":10,"text":EXAMPLE}));
    assert!(!app.work.outline.open);
    app.audio_event(json!({"generation":2,"event":"heard","id":10,"text":EXAMPLE}));
    assert!(app.work.outline.open);
    assert!(app.work.tick(false).is_none());
    let msg = app.work.tick(true).unwrap();
    assert_eq!(
        msg,
        json!({"cmd":"deskwork","seq":1,"op":"office_plan","text":EXAMPLE,"seed":576983278})
    );
    app.work.receive(&answer(1));
    assert!(app.work.outline.plan.is_some());
    assert!(app.work.tick(true).is_none() && !app.work.in_progress());
    app.ask("Учебная почта, сверь объём", false);
    assert_eq!(app.work.outline.input, EXAMPLE);
    assert_eq!(app.state.warning, LOCKED);
    app.ask("стоп", false);
    assert!(!app.work.outline.open);
    assert!(app.work.outline.input.is_empty() && app.work.outline.plan.is_none());
    app.audio_event(json!({"generation":2,"event":"heard","id":10,"text":EXAMPLE}));
    assert!(!app.work.outline.open);
}

#[test]
fn request_does_not_replace_a_sheet_or_capture_chat() {
    let (_ctx, mut app) = fixture(Page::Deskwork);
    app.work.sheet.expanded = true;
    app.ask(EXAMPLE, false);
    assert!(!app.work.outline.open && app.work.sheet.expanded);
    app.work.sheet.expanded = false;
    app.work.edge.expanded = true;
    app.ask(EXAMPLE, false);
    assert!(!app.work.outline.open && app.work.edge.expanded);
    app.work.edge.expanded = false;
    for body in [
        "Как открыть учебную почту?",
        "Что такое сводка?",
        "Учебная почта, что это?",
        "Какая сегодня погода?",
    ] {
        app.ask(body, false);
        assert_eq!(app.state.current, body);
        assert!(!app.work.outline.open);
    }
    app.page = Page::Chat;
    app.ask(EXAMPLE, false);
    assert!(!app.work.outline.open);
}

#[test]
fn after_cancel_or_newer_job_old_proposal_is_discarded() {
    let mut w = Deskwork::default();
    assert!(w.offer(EXAMPLE));
    let first = w.tick(true).unwrap();
    assert!(!w.offer("Учебная почта, выпиши заказы"));
    assert_eq!(first["seq"], 1);
    w.stop();
    w.receive(&answer(1));
    assert!(w.outline.plan.is_none() && !w.outline.open);
    assert!(w.offer(EXAMPLE));
    let second = w.tick(true).unwrap();
    assert_eq!(second["seq"], 2);
    w.receive(&answer(1));
    assert!(w.outline.plan.is_none() && w.pending.is_some());
    w.receive(&answer(2));
    assert!(w.outline.plan.is_some() && w.pending.is_none());
    assert!(!w.in_progress());
}

#[test]
fn refuse_any_malformed_proposal_or_foreign_path() {
    for (field, value) in [
        ("fields", json!(0)),
        ("fields", json!(8)),
        ("fields", json!(1)),
        ("seed", json!(579983278)),
        ("seed", json!(2147483648u64)),
        ("score", json!(0.919)),
        ("score", json!(1.001)),
        ("project", json!(8)),
        ("sender", json!(4)),
        ("group", json!(0)),
        ("document", json!(1)),
        ("mail", json!(false)),
        ("path", json!("external")),
        (
            "condition",
            json!({"field":4,"relation":"gt","value":1000000000}),
        ),
        ("condition", json!({"field":4,"relation":"ge","value":-1})),
        (
            "condition",
            json!({"field":4,"relation":"gt","value":1,"op":"send"}),
        ),
        ("condition", json!({"field":5,"relation":"eq","value":1})),
    ] {
        let mut w = Deskwork::default();
        assert!(w.offer(EXAMPLE));
        w.tick(true).unwrap();
        let mut result = answer(1);
        result["office_plan"][field] = value;
        w.receive(&result);
        assert_eq!(w.notice, BAD, "{field}");
        assert!(w.outline.plan.is_none() && !w.in_progress());
    }
}

#[test]
fn compare_exact_totals_including_equal_boundary() {
    use Relation::*;
    for (i, field) in [1, 2, 4].into_iter().enumerate() {
        for (relation, expect) in [
            (Gt, [false, false, true]),
            (Ge, [false, true, true]),
            (Eq, [false, true, false]),
            (Lt, [true, false, false]),
            (Le, [true, true, false]),
        ] {
            let c = Condition {
                field,
                relation,
                value: 1000,
            };
            for (n, expected) in (999..=1001).zip(expect) {
                let mut totals = [0; 3];
                totals[i] = n;
                let (yes, why) = c.evaluate(totals);
                assert_eq!(yes, expected);
                assert!(why.contains("1 000"));
            }
        }
    }
}

#[test]
fn proposal_fits_small_client_screen_before_execution() {
    for size in [egui::vec2(892., 832.), egui::vec2(1100., 780.)] {
        let (ctx, mut app) = fixture(Page::Deskwork);
        app.ask(EXAMPLE, false);
        app.work.tick(true).unwrap();
        app.work.receive(&answer(1));
        let out = draw(&ctx, &mut app, size, vec![]);
        for label in [
            "К заданиям",
            "Проверь план перед запуском",
            "Выполнить в учебной папке",
            "Изменить задание",
        ] {
            let rect = text_rect(&out, label);
            assert!(
                rect.right() < size.x - 14. && rect.bottom() < size.y - 10.,
                "{label}: {rect:?}"
            );
        }
        assert!(!app.work.in_progress());
    }
}

fn say(app: &mut crate::App, n: u64, text: &str) {
    use std::sync::atomic::Ordering;
    app.state.mic = true;
    app.sound.generation.store(2, Ordering::Release);
    app.audio_event(json!({"generation":2,"event":"voicing","id":n}));
    app.audio_event(json!({"generation":2,"event":"heard","id":n,"text":text}));
}

#[test]
fn two_adjacent_voice_turns_renew_proposal_and_older_response_cannot_win() {
    let (_ctx, mut app) = fixture(Page::Deskwork);
    let first = "учебная почта проверь сумму по районам";
    let extra = "подготовь записку и черновик если сумма больше семисот тысяч";
    say(&mut app, 2, first);
    let msg = app.work.tick(true).unwrap();
    assert_eq!(msg["text"], first);
    say(&mut app, 3, extra);
    let second = app.work.tick(true).unwrap();
    assert_eq!(second["text"], format!("{first} {extra}"));
    assert_eq!(second["seq"], 2);
    app.work.receive(&answer(1));
    assert!(app.work.pending.is_some() && app.work.proposed().is_none());
    app.work.receive(&answer(2));
    assert!(app.work.proposed().is_some());
    say(&mut app, 4, "не пиши ответ");
    assert!(app.work.proposed().is_none());
    let third = app.work.tick(true).unwrap();
    assert_eq!(third["text"], format!("{first} {extra} не пиши ответ"));
    assert_eq!(third["seq"], 3);
}

#[test]
fn late_typed_or_foreign_followup_does_not_change_the_proposal() {
    for scenario in 0..8 {
        let (_ctx, mut app) = fixture(Page::Deskwork);
        let first = "учебная почта учитывай заказы";
        say(&mut app, 1, first);
        app.work.tick(true).unwrap();
        app.work.receive(&answer(1));
        match scenario {
            0 => app.ask("подготовь записку", false),
            1 => say(&mut app, 2, "а сколько сейчас времени"),
            2 => say(&mut app, 3, "подготовь записку"),
            3 => {
                app.work.outline.dictation.as_mut().unwrap().end -= Duration::from_secs(2);
                say(&mut app, 2, "подготовь записку");
            }
            4 => {
                app.work.finish_dictation();
                say(&mut app, 2, "включи сумму");
            }
            5 => say(&mut app, 2, "и сколько было заказов"),
            6 => say(&mut app, 2, "и как готовить записку"),
            _ => say(&mut app, 2, "учебная почта сверь сумму"),
        }
        assert_eq!(app.work.outline.input, first);
        assert!(
            app.work.proposed().is_some() && !app.work.in_progress(),
            "{scenario}"
        );
    }
}

#[test]
fn test_transcript_window_does_not_outlive_an_incomplete_turn() {
    for i in 0..8 {
        let (_ctx, mut app) = fixture(Page::Deskwork);
        say(&mut app, 8, "учебная почта проверь заказы");
        app.work.tick(true).unwrap();
        if i % 2 == 0 {
            app.work.receive(&answer(1));
            assert!(app.work.proposed().is_some());
        }
        app.audio_event(json!({"generation":2,"event":"voicing","id":9}));
        if i < 2 {
            app.audio_event(json!({"generation":2,"event":"incomplete","id":9}));
        } else if i >= 6 {
            app.state.generation = 2;
            app.sound.overflow.store(true, std::sync::atomic::Ordering::Release);
            app.tick();
        } else if i >= 4 {
            app.audio_event(json!({"generation":2,"event":"overrun","id":9}));
            app.audio_event(json!({"generation":2,"event":"heard","id":9,"text":"включи сумму"}));
        } else {
            app.work
                .outline
                .dictation
                .as_mut()
                .unwrap()
                .next
                .as_mut()
                .unwrap()
                .1 -= Duration::from_secs(26);
            app.work.expire_dictation();
        }
        app.work.receive(&answer(1));
        assert!(app.work.outline.dictation.is_none());
        assert!(app.work.proposed().is_none() && app.work.pending.is_none());
        assert!(app.work.notice.contains("Продолжение"));
        say(&mut app, 10, "подготовь записку");
        assert_eq!(app.work.outline.input, "учебная почта проверь заказы");
    }
}

#[test]
fn followup_requiring_external_send_invalidate_previous_pending_plan() {
    for followup in ["отправь письмо", "вышли", "перешли его", "разошли клиентам"]
    {
        let (_ctx, mut app) = fixture(Page::Deskwork);
        say(&mut app, 1, "учебная почта проверь заказы");
        app.work.tick(true).unwrap();
        app.work.receive(&answer(1));
        say(&mut app, 2, followup);
        assert!(app.work.proposed().is_none());
        let pending = app.work.tick(true).unwrap();
        assert_eq!(pending["seq"], 2);
        assert!(app.work.outline.input.ends_with(followup));
    }
}

#[test]
fn replay_duplex_events_at_observed_pauses_preserves_requested_words() {
    let trace: Value =
        serde_json::from_str(include_str!("../../reports/office-request-turns-dev.json")).unwrap();
    for item in trace["samples"].as_array().unwrap() {
        let (_ctx, mut app) = fixture(Page::Deskwork);
        let mut previous = None;
        let mut said = vec![];
        for e in item["events"].as_array().unwrap() {
            let offset = e["offset_ms"].as_u64().unwrap();
            if e["event"] == "voicing" {
                if let Some(t) = previous {
                    app.work.outline.dictation.as_mut().unwrap().end -=
                        Duration::from_millis(offset - t);
                }
            }
            let mut event = e.clone();
            event["generation"] = json!(2);
            app.state.mic = true;
            app.sound
                .generation
                .store(2, std::sync::atomic::Ordering::Release);
            app.audio_event(event);
            if e["event"] == "heard" {
                previous = Some(offset);
                said.push(e["text"].as_str().unwrap());
                let msg = app.work.tick(true).unwrap();
                assert_eq!(msg["text"], said.join(" "));
                assert_eq!(msg["op"], "office_plan");
                assert!(app.work.rehearsal.is_none() && !app.work.edge.active());
            }
        }
    }
}

#[test]
fn reordered_heard_can_only_join_an_addressed_pair_before_any_execution() {
    use std::sync::atomic::Ordering;
    for case in 0..9 {
        let (_ctx, mut app) = fixture(Page::Deskwork);
        let first = "учебная почта проверь сумму по районам";
        let extra = "подготовь записку и черновик если сумма больше семисот тысяч";
        if case == 8 {
            app.ask("учебная почта сверь заказы", false);
            app.work.tick(true).unwrap();
            app.work.receive(&answer(1));
        }
        app.state.mic = true;
        app.sound.generation.store(3, Ordering::Release);
        app.audio_event(json!({"generation":3,"event":"voicing","id":3}));
        if case != 1 {
            app.audio_event(json!({"generation":3,"event":"partial","id":3,"text":first}));
        }
        let generation = if case == 2 { 4 } else { 3 };
        app.sound.generation.store(generation, Ordering::Release);
        let next = if case == 3 { 5 } else { 4 };
        app.audio_event(json!({"generation":generation,"event":"voicing","id":next}));
        if case == 4 {
            app.work.outline.voice.as_mut().unwrap().start -= Duration::from_secs(2);
        }
        let previous = if case == 5 {
            "открой камеру"
        } else {
            first
        };
        app.audio_event(json!({"generation":generation,"event":"heard","id":3,"text":previous}));
        assert_eq!(app.state.listening_turn, next);
        assert_eq!(app.work.outline.open, case == 8);
        if case == 6 {
            app.work.finish_dictation();
        }
        let text = if case == 7 {
            "сколько сейчас времени"
        } else {
            extra
        };
        app.audio_event(json!({"generation":generation,"event":"heard","id":next,"text":text}));
        if case == 0 {
            assert_eq!(app.work.outline.input, format!("{first} {extra}"));
            let msg = app.work.tick(true).unwrap();
            assert_eq!(msg["op"], "office_plan");
        } else if case == 8 {
            assert_eq!(app.work.outline.input, "учебная почта сверь заказы");
            assert!(app.work.proposed().is_some());
        } else {
            assert!(!app.work.outline.open, "{case}");
        }
        assert!(!app.work.edge.active());
        assert!(matches!(app.page, Page::Deskwork));
    }
}

#[test]
fn omitted_objects_force_reparse_and_supersede_old_answer() {
    for extra in [
        "никаких черновиков",
        "никакой справки",
        "никаких записок и сводок",
        "объем и сумму пропусти",
        "заявки и объем исключите",
        "сводку не открывай",
        "ответ не нужен",
    ] {
        let (_ctx, mut app) = fixture(Page::Deskwork);
        let start = "учебная почта проверь заказы";
        say(&mut app, 1, start);
        app.work.tick(true).unwrap();
        app.work.receive(&answer(1));
        say(&mut app, 2, extra);
        assert!(app.work.proposed().is_none(), "{extra}");
        let msg = app.work.tick(true).expect("Повторный разбор");
        assert_eq!(msg["text"], format!("{start} {extra}"));
        app.work.receive(&answer(1));
        assert!(app.work.proposed().is_none() && app.work.pending.is_some());
        let question =
            "Не удалось разобрать все части задания. Что нужно проверить или подготовить?";
        app.work
            .receive(&json!({"event":"deskwork","seq":2,"error":question}));
        assert_eq!(app.work.notice, question);
        assert!(!app.work.in_progress() && app.work.proposed().is_none());
        assert!(app.work.tick(true).is_none());
    }
}

#[test]
fn unclear_followup_within_dictation_invalidates_pending_or_arrived_plan() {
    for accepted in [false, true] {
        for extra in [
            "покажи осчет",
            "напиши заявление",
            "открой картинку",
            "затем свит слово",
        ] {
            let (_ctx, mut app) = fixture(Page::Deskwork);
            let start = "учебная почта проверь сумму";
            say(&mut app, 1, start);
            app.work.tick(true).unwrap();
            if accepted {
                app.work.receive(&answer(1));
            }
            say(&mut app, 2, extra);
            assert!(app.work.notice.contains("Уточни"), "{extra}");
            app.work.receive(&answer(1));
            assert_eq!(app.work.outline.input, start);
            assert!(app.work.proposed().is_none());
            assert!(app.work.tick(true).is_none() && !app.work.in_progress());
            assert!(app.work.pending.is_none());
        }
    }
}

#[test]
fn ordinary_question_is_not_an_office_command() {
    for text in [
        "покажи как это сделать",
        "покажи сколько сейчас времени",
        "как подготовить записку",
        "почему заказы пропусти",
    ] {
        assert!(!continuation(text));
        assert!(!direct_followup(text));
    }
}
