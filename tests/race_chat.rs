use super::*;
use crate::pages::layout_tests::{draw, fixture};

fn race() -> (egui::Context, App) {
    let (ctx, mut a) = fixture(Page::Islands);
    a.state.mic = true;
    a.state.generation = 7;
    a.sound.set_input(7);
    a.voxel.test_race_options(2, true);
    a.ask("Ши́ро, запусти слалом", false);
    assert_ne!(a.isolated_run(), 0);
    (ctx, a)
}

fn event(a: &mut App, kind: &str, id: u64, text: &str, vote: Option<u64>) {
    let session = a.isolated_run();
    a.audio_event(json!({"event":kind,"id":id,"generation":7,"race":session,
                         "text":text,"race_vote":vote}));
}

#[test]
fn playing_and_listening_are_independent_until_an_explicit_stop() {
    let (_, mut a) = race();
    let epoch = a.isolated_run();
    let token = a.state.token;
    a.state.emitting = true;
    event(&mut a, "voicing", 3, "", None);
    assert!(a.state.emitting);
    event(&mut a, "partial", 3, "чередуй", Some(7));
    assert!(!a.state.emitting);
    assert!(a.state.token > token);
    assert_eq!(a.voxel.race_context().unwrap()[4], 0);
    event(&mut a, "heard", 3, "чередуй цвета", Some(7));
    assert_eq!(a.isolated_run(), epoch);
    assert_eq!(a.voxel.race_context().unwrap()[4], 1);
    event(&mut a, "voicing", 4, "", None);
    event(&mut a, "heard", 4, "тереды", Some(8));
    assert_eq!(a.voxel.race_context().unwrap()[4], 0);
    event(&mut a, "voicing", 5, "", None);
    event(&mut a, "stop", 5, "Стой", None);
    assert!(!a.voxel.active());
    assert_eq!(a.isolated_run(), 0);
    event(&mut a, "heard", 5, "продолжай", None);
    assert!(!a.voxel.active());
}

#[test]
fn stale_or_uncertain_votes_never_retarget_the_active_race() {
    let (_, mut a) = race();
    let epoch = a.isolated_run();
    event(&mut a, "voicing", 7, "", None);
    event(&mut a, "voicing", 8, "", None);
    event(&mut a, "partial", 8, "какой", None);
    event(&mut a, "heard", 7, "чередуй цвета", Some(7));
    event(&mut a, "ended", 7, "", None);
    assert_eq!(a.state.partial, "какой");
    event(&mut a, "heard", 8, "чередуй цвета", Some(9));
    assert!(a.state.race_chat.caption.contains("Повторишь"));
    event(&mut a, "heard", 8, "чередуй цвета", Some(7));
    assert_eq!(a.voxel.race_context().unwrap()[4], 0);
    event(&mut a, "voicing", 9, "", None);
    a.voxel.command("заново");
    assert_ne!(a.isolated_run(), epoch);
    a.audio_event(json!({"event":"heard","id":9,"generation":7,"race":epoch,
                         "text":"чередуй цвета","race_vote":7}));
    assert_eq!(a.voxel.race_context().unwrap()[4], 0);
    event(&mut a, "voicing", 10, "", None);
    a.audio_event(json!({"event":"heard","id":10,"generation":7,"race":epoch,
                         "text":"чередуй цвета","race_vote":7}));
    assert_eq!(a.voxel.race_context().unwrap()[4], 0);
    event(&mut a, "voicing", 11, "", None);
    event(&mut a, "heard", 11, "не меняй цвет", Some(7));
    assert!(!a.voxel.active());
    assert!(!a.state.pending);
}

#[test]
fn parent_job_is_interrupted_only_for_a_live_comment() {
    let (_, mut a) = race();
    let old_id = a.state.id;
    a.state.busy = true;
    a.state.race_chat.comment = Some(old_id);
    event(&mut a, "voicing", 11, "", None);
    event(&mut a, "partial", 11, "сколько", None);
    assert!(a.voxel.active());
    assert!(a.state.id > old_id);
    a.message(json!({"event":"answer","id":old_id,"route":"chess", "text":"old answer"}));
    assert!(a.page == Page::Islands);
    event(&mut a, "heard", 11, "сколько осталось", None);
    assert!(a.state.race_chat.caption.contains("шесть"));
    assert!(a.voxel.active());
    a.state.busy = true;
    event(&mut a, "voicing", 12, "", None);
    event(&mut a, "partial", 12, "сколько", None);
    assert!(!a.voxel.active());
}

#[test]
fn a_comment_cannot_route_to_a_desktop_or_another_game() {
    let (_, mut a) = race();
    a.state.busy = true;
    a.state.race_chat.comment = Some(a.state.id);
    a.message(
        json!({"event":"answer","id":a.state.id,"route":"action","status":"confirm",
                     "action":{"op":1,"label":"desktop"},"text":"untrusted"}),
    );
    assert!(a.voxel.active());
    assert!(!a.state.busy && !a.state.pending && a.page == Page::Islands);
    assert!(a.state.result.is_null());
}

#[test]
fn input_caption_lives_only_on_the_game_page() {
    let (ctx, mut a) = race();
    event(&mut a, "voicing", 9, "", None);
    event(&mut a, "partial", 9, "тестовая фраза", None);
    for _ in 0..2 {
        let _ = draw(&ctx, &mut a, egui::vec2(1120., 850.), vec![]);
    }
    let out = draw(&ctx, &mut a, egui::vec2(1120., 850.), vec![]);
    assert!(out.shapes.iter().any(|shape| match &shape.shape {
        egui::Shape::Text(t) => t.galley.text().contains("тестовая фраза"),
        _ => false,
    }));
    assert!(a.voxel.test_race_stats()[1] <= a.voxel.test_race_stats()[0]);
    a.navigate(Page::Chat);
    assert!(!a.voxel.active());
    assert!(a.state.race_chat.caption.is_empty());
    event(&mut a, "heard", 9, "запусти слалом", Some(5));
    assert!(!a.voxel.active() && a.page == Page::Chat);
}

#[test]
fn unscored_transcripts_do_not_inherit_typed_permissions() {
    let (_, mut a) = race();
    for (id, phrase) in [
        "чередуй",
        "Широ, пожалуйста, чередуй цвета.",
        "дальше бирюзовые ворота",
        "смени цвет",
    ]
    .into_iter()
    .enumerate()
    {
        let id = 42 + id as u64;
        event(&mut a, "voicing", id, "", None);
        event(&mut a, "heard", id, phrase, None);
        assert!(a.state.race_chat.caption.contains("Повторишь"));
        assert_eq!(a.voxel.race_context().unwrap()[4], 0);
    }
    a.ask("Широ, пожалуйста, чередуй цвета.", false);
    assert_eq!(a.voxel.race_context().unwrap()[4], 1);
}

#[test]
fn final_question_survives_a_natural_finish_but_commands_do_not() {
    for (body, vote, ok) in [
        ("сколько осталось", None, true),
        ("сколько пэшков", Some(2), true),
        ("сначала", None, false),
        ("чередуй цвета", Some(7), false),
        ("сколько осталось", Some(9), false),
        ("открой камеру", None, false),
    ] {
        let (_, mut a) = race();
        let epoch = a.isolated_run();
        event(&mut a, "voicing", 44, "", None);
        a.voxel.finish_race_for_test();
        a.sync_race();
        let n = a.state.lines.len();
        a.audio_event(json!({"event":"heard", "id":44, "generation":7,
            "text":body, "race":epoch, "race_vote":vote}));
        assert_eq!(a.state.lines.len(), n + if ok { 2 } else { 0 }, "{body}");
        assert!(!a.voxel.active() && a.page == Page::Islands);
        assert_eq!(a.voxel.race_assessment(), Some("success"));
        if ok {
            let s = &a.state.race_chat.caption;
            assert!(s.contains("финиш") || s.contains("Прыжков"));
        }
    }
}

#[test]
fn late_read_cannot_survive_a_pause_a_restart_or_f9() {
    for action in 0..3 {
        let (_, mut a) = race();
        let epoch = a.isolated_run();
        event(&mut a, "voicing", 8, "", None);
        match action {
            0 => {
                a.voxel.command("пауза");
            }
            1 => {
                a.voxel.command("заново");
                a.voxel.finish_race_for_test();
            }
            _ => {
                a.voxel.finish_race_for_test();
                a.emergency_stop();
            }
        }
        let n = a.state.lines.len();
        a.audio_event(json!({"event":"heard", "id":8, "generation":7,
            "text":"сколько осталось", "race":epoch}));
        assert_eq!(a.state.lines.len(), n);
    }
}
