use super::super::{slalom::brain::BYTES, Voxel};
use super::*;

#[test]
fn model_file_must_match_abi() {
    assert_eq!(MODEL.len(), BYTES);
    assert!(Head::read(MODEL).is_some());
    assert!(Head::read(&MODEL[..BYTES - 1]).is_none());
    let mut b = MODEL.to_vec();
    b[20..24].copy_from_slice(&4u32.to_le_bytes());
    assert!(Head::read(&b).is_none());
    b.copy_from_slice(MODEL);
    b[24..28].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Head::read(&b).is_none());
}

#[test]
fn explicit_start_only_and_switching_pauses_previous_game() {
    for s in [
        "что такое слалом",
        "расскажи как пройти слалом",
        "запомни текст пройди трассу",
        "не запусти слалом",
        "запусти слалом стоп",
        "включи ворота",
        "можно пройти трассу",
    ] {
        assert!(!Voxel::slalom_request(s), "{s}");
    }
    let mut v = Voxel::default();
    assert!(v
        .command("Широ, запусти слалом, пройди янтарные ворота")
        .contains("янтарные"));
    assert!(v.active());
    assert!(v.command("как успехи").contains("ворот"));
    assert!(v.active());
    v.command("пауза");
    assert!(!v.active());
    v.command("почему пройди трассу");
    assert!(!v.active());
    v.command("продолжай");
    assert!(v.active());
    v.command("построй мост");
    assert!(!v.track.as_ref().unwrap().active);
    assert!(v.bridge);
    v.command("запусти слалом");
    assert!(!v.crossing.as_ref().unwrap().running);
    assert!(v.race);
    v.command("вернись к полету");
    assert!(!v.race && !v.bridge);
    assert!(!v.track.as_ref().unwrap().active);
}

#[test]
fn release_all_manual_keys_on_pause() {
    let mut a = Arena::new(777100);
    a.begin(false);
    a.keys.fill(true);
    a.jump = true;
    a.mouse = [17., -12.];
    let d = a.manual();
    assert_eq!(d.mask, 16);
    assert_eq!([d.yaw, d.pitch], [14., -9.]);
    a.keys = [true, false, true, false, false, true, false, false];
    a.jump = true;
    a.mouse = [4., 2.];
    a.step();
    assert_eq!(a.latest.mask, 53);
    let t = a.course.ticks;
    a.pause();
    a.step();
    assert_eq!(t, a.course.ticks);
    assert!(!a.keys.iter().any(|&k| k));
    assert_eq!(a.manual().mask, 0);
    assert_eq!(a.latest.mask, 0);
    assert_eq!(a.latest.yaw, 0.);
    assert!(!a.jump);
    assert_eq!(a.mouse, [0., 0.]);
}

#[test]
fn target_changes_output_for_identical_pixels_and_reset_repeats_decision() {
    let mut a = Arena::new(777100);
    let initial = a.frame.rgb.clone();
    a.begin(true);
    a.step();
    let d0 = a.latest;
    let logits = a.driver.out;
    a.restart(777100, 1);
    assert_eq!(initial, a.frame.rgb);
    a.begin(true);
    a.step();
    assert!((a.latest.yaw - d0.yaw).abs() > 1.);
    a.restart(777100, 0);
    a.begin(true);
    a.step();
    assert_eq!(a.driver.out, logits);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "full software-rendered courses, run in release"
)]
fn complete_both_held_out_colours() {
    let mut a = Arena::new(777100);
    for goal in 0..2 {
        a.restart(777100, goal);
        a.begin(true);
        for _ in 0..=super::super::slalom::track::LIMIT {
            if !a.active {
                break;
            }
            a.step();
            assert_ne!(a.latest.mask & 12, 12);
            assert!(a.latest.yaw.abs() <= 14. && a.latest.pitch.abs() <= 9.);
        }
        assert_eq!(a.course.state, State::Complete);
        assert_eq!(a.brief(), [6, 3, 0, 0]);
        assert_eq!(a.course.gusts, 6);
        assert_eq!(a.together, 3);
        assert!(a.event.take().unwrap().contains("Финиш"));
    }
}

#[test]
fn pending_inputs_are_ordered_and_never_survive_pause() {
    assert_eq!(LAG_MODEL.len(), BYTES);
    assert_ne!(LAG_MODEL, MODEL);
    for delay in [1, 2] {
        for enabled in [false, true] {
            let mut a = Arena::new(796918);
            a.delay = delay;
            a.compensate = enabled;
            a.begin(true);
            a.step();
            let queued = a.pending.planned(delay)[delay - 1];
            assert_eq!(queued.mask & 1, 1);
            for _ in 1..delay {
                assert_eq!(a.latest.mask, 0);
                a.step();
            }
            assert_eq!(a.latest.mask, 0);
            a.step();
            assert_eq!(a.latest.mask, queued.mask);
            assert_eq!(a.latest.yaw, queued.yaw);
            a.pause();
            assert!(a
                .pending
                .planned(delay)
                .iter()
                .all(|d| d.mask == 0 && d.yaw == 0.0 && d.pitch == 0.0));
            a.begin(true);
            a.step();
            assert_eq!(a.latest.mask, 0);
            a.begin(false);
            a.keys[0] = true;
            a.step();
            assert_eq!(a.latest.mask, 33);
        }
    }
}

#[test]
#[ignore = "closed-loop pixel replay, including rendering"]
fn complete_lagged_course_and_reproduce_baseline_miss() {
    let mut a = Arena::new(796918);
    a.delay = 2;
    for enabled in [false, true] {
        a.compensate = enabled;
        a.restart(796918, 1);
        a.begin(true);
        while a.active {
            a.step();
        }
        if enabled {
            assert_eq!(a.course.state, State::Complete);
            assert_eq!(a.course.faults, 0);
            assert_eq!(a.course.bars, 3);
        } else {
            assert_eq!(a.course.state, State::Edge);
        }
    }
}

fn paint_tick(a: &mut Arena, ctx: &egui::Context, now: Instant, focused: bool) {
    let _ = ctx.run(
        egui::RawInput {
            focused,
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| a.update_at(ui, now));
        },
    );
}

#[test]
fn auto_drive_preserves_pending_commands_across_repaints() {
    let ctx = egui::Context::default();
    let start = Instant::now();
    for delay in [1, 2] {
        let mut a = Arena::new(777100);
        a.delay = delay;
        a.begin(true);
        // Two redraws per physics tick, alternating active/inactive window.
        // An autopilot must not discard its pending commands at either redraw.
        for frame in 0..=2 * (delay + 1) {
            paint_tick(
                &mut a,
                &ctx,
                start + Duration::from_millis(26 * frame as u64),
                frame % 2 == 0,
            );
            assert_eq!(a.course.ticks as usize, frame / 2);
            if frame / 2 <= delay {
                assert_eq!(a.latest.mask, 0);
            }
        }
        assert_eq!(a.latest.mask & 1, 1, "no forward input after {delay} ticks");
        a.pause();
        assert!(a
            .pending
            .planned(delay)
            .iter()
            .all(|d| d.mask == 0 && d.yaw == 0.));
    }
}

#[test]
#[ignore = "four full courses driven through the egui update path"]
fn repaint_lagged_courses() {
    let ctx = egui::Context::default();
    let start = Instant::now();
    for delay in [1, 2] {
        for goal in 0..2 {
            let mut a = Arena::new(777100);
            a.delay = delay;
            a.restart(777100, goal);
            a.begin(true);
            let mut ms = 0u64;
            for delta in [13, 8, 51, 17, 10, 36, 71, 4]
                .into_iter()
                .cycle()
                .take(1200)
            {
                paint_tick(&mut a, &ctx, start + Duration::from_millis(ms), true);
                ms += delta;
                if !a.active {
                    break;
                }
            }
            assert_eq!(
                a.course.state,
                State::Complete,
                "goal {goal}, delay {delay}"
            );
            assert_eq!(a.course.done, 6);
            assert_eq!(a.course.bars, 3);
        }
    }
}
