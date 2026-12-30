use super::*;
use crate::voxel::{
    RaceInput::{Speech, Typed},
    Voxel,
};
use std::{thread, time::Duration};

fn at_beacons() -> Voxel {
    let mut v = Voxel::default();
    v.choose_beacons();
    v
}

#[test]
fn explicit_start_and_generation_guard() {
    let mut v = at_beacons();
    let guard = Arc::new(AtomicU64::default());
    v.set_race_guard(&guard);
    for q in ["теперь желтый плюс", "беги", "начать серию", "какая цель"]
    {
        v.command(q);
        assert_eq!(v.active_race(), 0);
    }
    assert!(v.race_context().is_none());
    v.test_beacon_run(Rate::Mixed);
    let epoch = v.active_race();
    assert_eq!(epoch & SCOPE, SCOPE);
    assert!(v.active() && v.race_context().is_none());
    guard.fetch_add(1, Relaxed);
    assert_eq!(v.active_race(), 0);
    assert!(!v.active());
    assert!(v
        .answer_while_running("теперь желтый плюс", Speech(Some(103)))
        .is_none());
    v.choose_beacons().update();
    assert_eq!(v.race_assessment(), Some("paused"));
    assert!(v.race_recap(epoch, "сколько осталось", None).is_none());
    v.test_beacon_run(Rate::Half);
    assert!(v.active_race() != 0 && v.active_race() != epoch);
    v.set_race_guard(&Arc::new(AtomicU64::default()));
    assert_eq!(v.active_race(), 0);
}

#[test]
fn text_can_never_replace_a_missing_speech_vote() {
    let mut v = at_beacons();
    v.test_beacon_run(Rate::Half);
    for (s, event) in [
        ("теперь желтый плюс", Speech(None)),
        ("теперь желтый плюс", Speech(Some(4))),
        ("не выбирай желтый плюс", Speech(Some(103))),
        ("прекрати не надо", Speech(Some(103))),
        ("теперь не желтый плюс", Typed),
        ("сначала открой почту", Typed),
    ] {
        assert!(v.answer_while_running(s, event).is_some());
        assert!(v.choose_beacons().pending.is_none());
    }
    v.command("теперь желтый плюс");
    assert!(v.choose_beacons().pending.is_none());
    v.answer_while_running("типерь жотый плюс", Speech(Some(103)))
        .unwrap();
    assert_eq!(v.choose_beacons().pending, Some((1, 3)));
    v.answer_while_running("дальше алый плюс", Typed).unwrap();
    assert_eq!(v.choose_beacons().pending, Some((2, 5)));
    v.answer_while_running("паза", Speech(Some(111))).unwrap();
    assert_eq!(v.active_race(), 0);
    assert_eq!(v.choose_beacons().view.action, Action::default());
}

#[test]
fn verify_pulses_without_ui_and_one_fresh_frame_for_a_switch() {
    let mut v = at_beacons();
    v.test_beacon_run(Rate::Slow);
    v.answer_while_running("теперь бирюзовое кольцо", Typed)
        .unwrap();
    // No drawing here. The controller advances independently of the UI.
    let start = Instant::now();
    let mut rows = vec![];
    while start.elapsed() < Duration::from_secs(5) && rows.len() < 6 {
        thread::sleep(Duration::from_millis(20));
        rows.extend(v.test_beacon_samples());
    }
    assert!(rows.len() >= 6);
    let confirmed = rows.iter().find(|(_, s, _)| s.revision == 1).unwrap().1;
    assert!(confirmed.fresh);
    assert_eq!(confirmed.applied, Some((confirmed.tick, 0)));
    assert!(rows
        .iter()
        .all(|(_, s, _)| s.fresh || s.action == Action::default()));
    assert!(v.choose_beacons().pending.is_none());
    v.select_race();
    assert_eq!(v.active_race(), 0);
    v.select_bridge(true);
    assert!(v.bridge && !v.race && !v.show_beacons);
    let a = v.choose_beacons();
    assert!(a.lane.is_none() && a.view.action == Action::default());
}

#[test]
fn final_generation_only_allows_counter_reads() {
    let mut v = at_beacons();
    let a = v.choose_beacons();
    a.view.state = State::Done;
    a.epoch = SCOPE + 47;
    a.view.jumps = 14;
    a.view.hits = GOALS;
    assert!(v
        .race_recap(SCOPE + 46, "сколько осталось", Some(109))
        .is_none());
    assert!(v
        .race_recap(SCOPE + 47, "сколько осталось", Some(101))
        .is_none());
    assert!(v
        .race_recap(SCOPE + 47, "сколько прыжков", None)
        .unwrap()
        .contains("14"));
    assert!(v
        .race_recap(SCOPE + 47, "дальше желтый плюс", Some(103))
        .is_none());
    assert_eq!(v.race_assessment(), Some("success"));
    assert_eq!(v.active_race(), 0);
}

#[test]
fn views_adapt_to_small_windows() {
    use crate::pages::layout_tests::{draw, fixture};
    use crate::Page;
    for (w, h) in [(816., 560.), (960., 650.), (1184., 838.)] {
        let (ctx, mut app) = fixture(Page::Islands);
        app.voxel.choose_beacons();
        let size = egui::vec2(w, h);
        let first = draw(&ctx, &mut app, size, vec![]);
        assert!(!first.shapes.is_empty());
        let id = app.voxel.choose_beacons().texture.as_ref().unwrap().id();
        assert!(first.textures_delta.set.iter().any(|(tex, _)| *tex == id));
        let next = draw(&ctx, &mut app, size, vec![]);
        assert!(!next.textures_delta.set.iter().any(|(tex, _)| *tex == id));
    }
}
