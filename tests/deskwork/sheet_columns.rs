use super::*;
use crate::{
    deskwork::sheet::tests::{mock, Fixture},
    pages::layout_tests::{fixture, text_rect},
    App, Page,
};
use egui::vec2;
use std::sync::atomic::Ordering;

const GEN: u64 = 16;
const ASK: &str = "Проверь сумму и возвраты";

fn fresh() -> (Context, App, Fixture) {
    let (ctx, mut app) = fixture(Page::Deskwork);
    let dir = Fixture::new();
    app.state.mic = true;
    app.state.input_ready = true;
    app.sound.generation.store(GEN, Ordering::Release);
    app.work.sheet.expanded = true;
    app.work.sheet.preview = Some(mock(&dir));
    app.work.folder_audio(Some(GEN), true);
    (ctx, app, dir)
}

fn packet(app: &mut App, turn: u64, kind: &str, body: &str) {
    app.audio_event(json!({"event":kind, "id":turn, "generation":GEN, "text":body}));
}

#[test]
fn sheet_columns_voice_names_are_grounded_and_ambiguous_or_partial_fail() {
    let dir = Fixture::new();
    let mut v = mock(&dir).view;
    for prompt in [
        ASK,
        "сравни возвраты и сумму",
        "сверь возвраты и сумма",
        "отметь столбцы сумма и возвраты",
        "возвраты и сумма",
    ] {
        let (_, ids) = parse(prompt, &v).unwrap();
        assert_eq!(ids, Some(vec![1, 2]));
    }
    for prompt in [
        "",
        "не выбирай сумму",
        "итоги в рублях два самых больших",
        "возвраты или сумма",
        "сверь сумму и выручку",
        "Сверь сумму без возвратов",
        "пересчитай возвраты и возвраты",
        "возвраты и",
        "перешли сумму",
        "оплати сумму",
        "Сумма, возвраты",
        "проверь сумму и отправь",
        "Заказ",
        "сверь сумму\u{202E}",
    ] {
        assert!(parse(prompt, &v).is_none(), "{prompt}");
    }
    for (i, label) in ["Печать бирок, ₽", "Прокат, ₽"].into_iter().enumerate()
    {
        v.columns[i].name = label.to_owned();
        v.headers[i + 1] = label.to_owned();
    }
    assert_eq!(
        parse("проверь печать бирок и прокат", &v).unwrap().1,
        Some(vec![1, 2])
    );
    for query in [
        "Сравни столбцы прокат и печать бирок",
        "отметь печать бирок и прокат",
        "пересчитай прокат и печать бирок",
    ] {
        assert_eq!(parse(query, &v).unwrap().1, Some(vec![1, 2]));
    }
    assert!(parse("сравни прокат и доставку", &v).is_none());
    v.headers[0] = "Печать бирок, €".into();
    assert!(parse("проверь печать бирок и прокат", &v).is_none());
    v.columns[1].bad = 1;
    assert!(parse("Пересчитай прокат", &v).is_none());
}

#[test]
fn sheet_columns_spoken_units_require_a_decisive_boundary() {
    let dir = Fixture::new();
    let mut v = mock(&dir).view;
    for (i, c) in v.columns.iter_mut().enumerate() {
        c.name.push_str(", ₽");
        v.headers[i + 1] = c.name.clone();
        c.amount_unit = "₽".into();
    }
    for phrase in [
        "итоги в рублях два самых больших",
        "проверь итоги в рублях два наибольших",
        "отметь две самые большие суммы в рублях",
        "два самых больших итога в рублях",
    ] {
        let q = parse(phrase, &v).unwrap_or_else(|| panic!("{phrase}"));
        assert_eq!(q, ("Итоги ₽ наибольшие 2".into(), None));
    }
    assert_eq!(
        parse("выбери одну самую маленькую сумму в рублях", &v)
            .unwrap()
            .0,
        "Итоги ₽ наименьшие 1"
    );
    for phrase in [
        "итоги в евро два наибольших",
        "итоги в рублях три самых больших",
        "итоги в рублях 1 или 2 наибольших",
        "суммы в рублях два самых больших и сохрани",
        "итоги в рублях 0 наименьших",
    ] {
        assert!(parse(phrase, &v).is_none(), "{phrase}");
    }
    v.columns[1].total = v.columns[0].total.clone();
    assert!(parse("итоги в рублях один самый большой", &v).is_none());
    v.headers.push("Пусто, ₽".into());
    assert!(parse("итоги в рублях два самых больших", &v).is_none());
}

#[test]
fn sheet_columns_click_then_speech_proposes_only_text_and_no_partial_history() {
    // Вместо рабочего аудиопроцесса передаём его готовность вручную.
    // Полный путь Worker проверяет отдельный потоковый тест Windows.
    fn draw(
        ctx: &Context,
        app: &mut App,
        size: egui::Vec2,
        events: Vec<Event>,
    ) -> egui::FullOutput {
        ctx.run(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, size)),
                events,
                ..Default::default()
            },
            |ctx| {
                egui::SidePanel::left("sidebar")
                    .exact_width(196.)
                    .show(ctx, |_| {});
                egui::CentralPanel::default().show(ctx, |ui| {
                    app.work.folder_audio(Some(GEN), true);
                    app.work.sheet.ui(ui, true);
                });
            },
        )
    }
    fn click(ctx: &Context, app: &mut App, size: egui::Vec2, pos: egui::Pos2) {
        for pressed in [true, false] {
            let _ = draw(
                ctx,
                app,
                size,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            );
        }
    }
    for size in [vec2(886., 644.), vec2(892., 832.), vec2(1150., 850.)] {
        let (ctx, mut app, _dir) = fresh();
        let out = draw(&ctx, &mut app, size, vec![]);
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Назвать столбцы").center(),
        );
        assert!(app.work.in_progress());
        packet(&mut app, 1, "voicing", "");
        app.audio_event(json!({"event":"keyword","word":"вперед","code":7,
            "id":1,"generation":GEN,"confidence":0.99}));
        assert_eq!(app.state.partial, "Слушаю…");
        packet(&mut app, 1, "partial", "Проверь сумму");
        assert_eq!(app.state.partial, "Слушаю…");
        packet(&mut app, 1, "heard", ASK);
        let out = draw(&ctx, &mut app, size, vec![]);
        text_rect(&out, "Сверь сумму и возвраты");
        text_rect(&out, "Выбрать по окну");
        let sheet = &app.work.sheet;
        assert_eq!(
            sheet.columns_review(),
            Some(json!({"query":"Сверь сумму и возвраты","confirmed":false}))
        );
        assert!(sheet.vision.voice.matches(&[1, 2]) && !sheet.vision.voice.matches(&[1]));
        assert!(
            !app.work.in_progress()
                && sheet.vision.request.is_none()
                && sheet.vision.worker.is_none()
        );
        assert!(
            app.state.lines.is_empty()
                && app.state.current.is_empty()
                && app.work.proposed().is_none()
        );
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Выбрать по окну").center(),
        );
        for _ in 0..2 {
            let waiting = draw(&ctx, &mut app, size, vec![]);
            assert_eq!(text_rect(&out, "Возвраты"), text_rect(&waiting, "Возвраты"));
            assert!(app.work.sheet.vision.request.is_some());
            assert!(app.work.sheet.preview.as_ref().unwrap().selected.is_empty());
        }
        app.work.sheet.vision.cancel();
        let out = draw(&ctx, &mut app, size, vec![]);
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Очистить фразу").center(),
        );
        assert!(app.work.sheet.vision.query.is_empty());
        assert!(app.work.sheet.columns_review().is_none());
    }
}

#[test]
fn sheet_columns_rejects_late_turn_on_changed_source_edits_or_expiry() {
    for change in 0..12 {
        let (_, mut app, _dir) = fresh();
        let other = Fixture::new();
        let sheet = &mut app.work.sheet;
        sheet.vision.voice.arm(sheet.preview.as_ref().unwrap());
        packet(&mut app, 1, "voicing", "");
        let s = &mut app.work.sheet;
        match change {
            0 => s.vision.voice.waiting.as_mut().unwrap().since = Instant::now() - LIFETIME,
            1 => s.preview.as_mut().unwrap().view.sheet = 1,
            2 => s.preview.as_mut().unwrap().csv.legacy = true,
            3 => s.preview.as_mut().unwrap().selected.push(2),
            4 => s.vision.query = "Моя правка".to_owned(),
            5 => s.global.interrupt(),
            6 => s.preview = Some(mock(&other)),
            7 => s.disarm_title(),
            8 => s.folder_audio(Some(GEN + 1), true),
            9 => s.stop(),
            10 => s.vision.manual(),
            _ => app.navigate(Page::Chat),
        }
        packet(&mut app, 1, "heard", ASK);
        assert!(app.work.sheet.columns_review().is_none(), "{change}");
        assert_eq!(
            app.work.sheet.vision.query,
            if change == 4 {
                "Моя правка"
            } else {
                ""
            }
        );
        assert!(
            app.state.lines.is_empty()
                && app.state.current.is_empty()
                && app.work.proposed().is_none()
        );
    }
}

#[test]
fn sheet_columns_overrun_revokes_current_turn_and_preserves_the_next_dictation() {
    for legacy in [false, true] {
        let (_, mut app, _dir) = fresh();
        let s = &mut app.work.sheet;
        s.vision.voice.arm(s.preview.as_ref().unwrap());
        packet(&mut app, 11, "voicing", "");
        packet(&mut app, 11, "partial", ASK);
        if legacy {
            app.audio_event(json!({"event":"overrun","part":"listening"}));
        } else {
            packet(&mut app, 11, "overrun", "");
        }
        assert_eq!(app.state.closed_turn, 11);
        assert!(!app.work.in_progress() && app.state.partial.is_empty());
        let s = &mut app.work.sheet;
        s.vision.voice.arm(s.preview.as_ref().unwrap());
        packet(&mut app, 12, "voicing", "");
        packet(&mut app, 11, "overrun", "");
        app.audio_event(json!({"event":"overrun","id":12,"generation":GEN-1}));
        packet(&mut app, 11, "heard", ASK);
        assert!(app.work.in_progress() && app.work.sheet.columns_review().is_none());
        packet(&mut app, 12, "heard", ASK);
        assert_eq!(
            app.work.sheet.columns_review(),
            Some(json!({"query":"Сверь сумму и возвраты","confirmed":false}))
        );
        assert!(app.state.lines.is_empty() && app.state.current.is_empty());
        assert!(app.work.sheet.preview.as_ref().unwrap().selected.is_empty());
    }
}

#[test]
fn sheet_columns_buffer_gap_invalidates_queued_turn_before_or_after_voice_start() {
    for begun in [false, true] {
        let (_, mut app, _dir) = fresh();
        app.state.generation = GEN;
        let s = &mut app.work.sheet;
        s.vision.voice.arm(s.preview.as_ref().unwrap());
        if begun {
            packet(&mut app, 21, "voicing", "");
        }
        app.sound.overflow.store(true, Ordering::Release);
        app.tick();
        assert!(!app.work.in_progress());
        assert_eq!(app.state.generation, GEN + 1);
        // Без дочернего процесса в фикстуре имитируем успешное включение.
        app.state.mic = true;
        app.state.input_ready = true;
        app.sound.generation.store(GEN + 1, Ordering::Release);
        app.work.folder_audio(Some(GEN + 1), true);
        for kind in ["voicing", "partial", "heard"] {
            packet(&mut app, 21, kind, ASK);
        }
        assert!(app.state.lines.is_empty() && app.state.current.is_empty());
        assert!(app.state.partial.is_empty() && app.work.sheet.vision.query.is_empty());
        assert!(app.work.sheet.columns_review().is_none() && app.work.proposed().is_none());
        assert!(app.work.sheet.preview.as_ref().unwrap().selected.is_empty());
    }
}

#[test]
fn sheet_columns_turn_cancellation_is_private_and_idle_does_not_consume_chat() {
    let (_, mut app, _dir) = fresh();
    let s = &mut app.work.sheet;
    assert!(!s.start_title(1, GEN));
    s.folder_audio(None, true);
    s.vision.voice.arm(s.preview.as_ref().unwrap());
    assert!(!s.awaiting_title());
    s.folder_audio(Some(GEN), false);
    s.vision.voice.arm(s.preview.as_ref().unwrap());
    assert!(!s.awaiting_title());
    s.folder_audio(Some(GEN), true);
    s.vision.voice.arm(s.preview.as_ref().unwrap());
    assert!(s.start_title(2, GEN));
    assert!(s.start_title(3, GEN));
    assert!(!s.awaiting_title());
    s.finish_title(3, GEN, ASK, &json!(null));
    assert!(s.columns_review().is_none());
    s.vision.voice.arm(s.preview.as_ref().unwrap());
    assert!(s.start_title(4, GEN));
    s.finish_title(4, GEN, "Проверь обеды и возвраты", &json!(null));
    assert_eq!(s.columns_review(), Some(serde_json::Value::Null));
    assert!(s.preview.as_ref().unwrap().selected.is_empty() && s.vision.query.is_empty());
}
