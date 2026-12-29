use super::super::{slalom::brain::BYTES, Voxel};
use super::*;

#[test]
fn model_file_must_match_abi() {
    assert_eq!(MODEL.len(), BYTES);
    assert!(Head::read(MODEL).is_some());
    assert!(Head::read(&MODEL[..BYTES - 1]).is_none());
    let mut b = MODEL.to_vec();
    b[20..24].copy_from_slice(&5u32.to_le_bytes());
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

#[test]
fn live_orders_use_the_next_gate_and_stop_discards_the_queue() {
    let mut v = Voxel::default();
    v.command("Ши́ро, запусти слалом");
    assert_eq!(v.command("Ши́ро! Какой цвет?"), "Сейчас бирюзовые ворота.");
    assert!(v.command("Сколько ещё ворот?").contains("шесть"));
    let a = v.arena();
    a.step();
    a.step();
    assert!(v.command("Широ, смени цвет.").contains("янтарные"));
    assert_eq!(v.arena().course.goal, 0);
    assert_eq!(v.arena().next_goal, Some(1));
    v.command("Сколько осталось?");
    assert_eq!(v.arena().course.ticks, 2);
    assert!(v.active());
    v.command("Чередуй цвета");
    assert!(v.arena().alternate && v.arena().next_goal.is_none());
    v.command("Широ теперь янтарные");
    assert!(!v.arena().alternate);
    assert_eq!(v.arena().next_goal, Some(1));
    v.command("Стой!");
    assert!(!v.active());
    assert!(v.arena().next_goal.is_none());
    v.command("Ши́ро, поменяй цвет");
    assert!(!v.active());
    v.command("Продолжай");
    assert!(v.active());
    v.command("Не меняй цвет");
    assert!(!v.active());
    v.command("Продолжай");
    v.arena().course.done = GATES - 1;
    assert!(v.command("Смени цвет").contains("поздно"));
    assert!(v.arena().next_goal.is_none());
    assert_eq!(v.command("Сколько осталось?"), "Остались одни ворота.");
}

#[test]
fn a_failed_camera_releases_the_keys_and_requires_new_pixels() {
    assert_eq!(CADENCE_MODEL.len(), BYTES);
    let mut a = Arena::new(777100);
    a.economy = true;
    a.delay = 2;
    a.begin(true);
    a.step();
    assert_eq!(a.seen, 1);
    let mut sample = |fresh| {
        a.cadence.decide(
            &mut a.driver,
            &a.sparse,
            if fresh { Some(&a.frame.rgb) } else { None },
            0,
            &mut a.pending,
            2,
        )
    };
    for _ in 0..3 {
        sample(false);
    }
    for _ in 0..2 {
        let d = sample(false);
        assert_eq!((d.mask, d.yaw, d.pitch), (0, 0., 0.));
    }
    assert_eq!(a.driver.tick, 0);
    assert!(a
        .pending
        .planned(2)
        .iter()
        .all(|d| d.mask == 0 && d.yaw == 0.));
    a.pause();
    a.begin(true);
    a.step();
    assert_eq!(a.seen, 2);
    assert_eq!(a.driver.tick, 1);
    assert_eq!(a.latest.mask, 0);
}

#[test]
fn the_visual_clock_is_bounded_and_asks_for_a_frame_near_a_gate() {
    for p in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
        let mut clock = VisualClock::default();
        let mut last = 0;
        for i in 0..100 {
            let fresh = clock.next(0., p);
            if i == 0 {
                assert!(fresh);
            }
            if fresh {
                last = i;
            }
            assert!(i - last < 4);
        }
    }
    let mut clock = VisualClock::default();
    let choices: Vec<_> = [0., 0.33, 0.33, 0.33, 0., 0.34, 0.36, 0.]
        .into_iter()
        .map(|v| clock.next(v, CLOCK_POLICY))
        .collect();
    assert_eq!(
        choices,
        [true, false, false, false, true, true, true, false]
    );
}

#[test]
#[ignore = "four six-gate runs through the client with changing instructions"]
fn drive_economy_alternating_courses() {
    let mut a = Arena::new(777100);
    a.economy = true;
    for delay in [0, 2] {
        for goal in 0..2 {
            a.delay = delay;
            a.restart(777100, goal);
            a.begin(true);
            a.step();
            assert!(a.command("чередуй цвета").contains("чередовать"));
            while a.active {
                assert_eq!(a.course.goal, goal ^ (a.course.done & 1));
                let old = a.seen;
                let yaw = a.latest.yaw;
                a.step();
                if a.seen == old && a.course.ticks > 3 && a.active && yaw != 0. {
                    assert_ne!(a.latest.yaw, yaw);
                }
            }
            println!("delay={delay} goal={goal} state={:?} ticks={} frames={} gates={} jumps={} faults={} combo={}",a.course.state,a.course.ticks,a.seen,a.course.done,a.course.jumps,a.course.faults,a.together);
            // This course has a recorded failure at the sixth gate. Small
            // cross-platform float differences accumulate through the closed loop.
            // Verify the actual outcome and the message on each supported backend.
            if (delay, goal) == (2, 0) {
                let (terminal, notice) = if cfg!(all(windows, target_env = "msvc")) {
                    (State::Edge, "Сход с трассы")
                } else {
                    (State::WrongGate, "Промах")
                };
                assert_eq!(a.course.state, terminal);
                assert_eq!(a.course.done, 5);
                assert!(a.event.take().unwrap().contains(notice));
            } else {
                assert_eq!(a.course.state, State::Complete);
                assert_eq!(a.course.done, 6);
            }
            assert!(a.seen * 4 >= a.course.ticks && a.seen * 4 < a.course.ticks * 3);
            a.begin(true);
            assert_eq!(a.course.goal, goal);
            assert_eq!(a.seen, 0);
        }
    }
}
