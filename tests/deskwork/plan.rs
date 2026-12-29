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
