use super::super::{
    render::{Frame, H, W},
    scene::{Input, DT, START, V},
    Voxel,
};
use super::{
    draw,
    world::{Level, Runner, CLIFF, EYE},
    Builder, Challenge, Guard, Kind, Response,
};

fn pose(r: &mut Runner, point: V, distance: f32) {
    r.camera.eye = V::new(point.x, EYE, point.z - distance);
    let (yaw, pitch) = r.camera.face(point);
    r.camera.yaw += yaw;
    r.camera.pitch += pitch;
    r.speed = V::default();
    r.cooldown = 0.;
}
fn use_now(level: &Level, r: &mut Runner) -> Response {
    r.advance(
        level,
        Input {
            select: true,
            ..Input::default()
        },
        DT,
    )
}

#[test]
fn commands_and_mode_switch_keep_each_run_and_freeze_inactive_mode() {
    for good in [
        "Широ, собери ресурсы и поставь мост к цели!",
        "Собери простой мост к маяку",
        "Сделай мостик",
        "Построй длинный мост",
        "проложи переправу",
    ] {
        assert!(Voxel::bridge_request(good), "{good}");
    }
    for bad in [
        "Не строй мост",
        "Как построить мост?",
        "Расскажи про мост",
        "Стоп, построй мост",
        "Сделай заметку про мосты",
        "Сделай заметку про мост",
        "Напиши сообщение «построй мост»",
        "Пролетим над островами",
        "Построй окно",
        "Собери мостовую",
    ] {
        assert!(!Voxel::bridge_request(bad), "{bad}");
    }
    let mut game = Voxel::default();
    game.command("дай управление");
    game.flight().step();
    let previous = game.flight().run.time;
    let answer = game.command("Собери ресурсы и поставь простой мост к цели");
    assert!(answer.contains("мост") && game.active() && !game.flight().running);
    game.challenge().step();
    let t = game.challenge().run.elapsed;
    let score = game.command("какой счёт");
    assert!(score.contains("Секций моста") && game.active());
    game.command("пауза");
    game.challenge().step();
    assert_eq!(t, game.challenge().run.elapsed);
    assert!(game.take_event().is_none() && !game.active());
    game.command("продолжи");
    assert!(game.active());
    game.command("не строй мост");
    assert!(!game.active());
    game.command("вернись к полёту");
    assert!(game.active() && !game.challenge().running);
    assert_eq!(game.flight().run.time, previous);
    game.command("построй длинный мост");
    assert!(game.challenge().long && game.challenge().level.bundles.len() > 5);
    game.command("построй простой мост без обучения");
    assert!(!game.challenge().long && !game.challenge().learn);
    game.stop();
    assert_eq!(game.brief(), [0; 4]);
    game.command("запусти световые острова");
    assert!(!game.bridge && game.active());
}

#[test]
fn proximity_alignment_inventory_and_landing_all_matter() {
    let level = Level::new(START, false);
    let mut r = Runner::new(&level);
    let joint = level.joint(0).unwrap();
    pose(&mut r, joint, 1.75);
    assert_eq!(use_now(&level, &mut r), Response::Miss);
    let wood = level.bundles[0];
    pose(&mut r, wood, 2.63);
    assert_eq!(use_now(&level, &mut r), Response::Miss);
    pose(&mut r, wood, 1.59);
    r.camera.yaw += 0.45;
    assert_eq!(use_now(&level, &mut r), Response::Miss);
    pose(&mut r, wood, 1.59);
    assert_eq!(use_now(&level, &mut r), Response::Collected);
    assert_eq!(use_now(&level, &mut r), Response::None);
    pose(&mut r, wood, 1.59);
    assert_eq!(use_now(&level, &mut r), Response::Miss);
    pose(&mut r, joint, 1.8);
    assert_eq!(use_now(&level, &mut r), Response::Extended);
    assert_eq!((r.points(), r.in_bag(), r.built), (2, 0, 1));
    let on = V::new(level.lane, EYE, CLIFF + level.span * 0.8);
    assert!(level.supported(on, 1) && !level.supported(on, 0));
    pose(&mut r, level.beacon, 2.4);
    assert_eq!(use_now(&level, &mut r), Response::Miss);
    r.collected = (1 << level.bundles.len()) - 1;
    r.built = level.bundles.len();
    assert!(level.joint(r.built).is_none());
    pose(&mut r, level.beacon, 2.4);
    assert_eq!(use_now(&level, &mut r), Response::Lit);
    assert_eq!(r.points() as usize, 2 * r.built + 1);
}

#[test]
fn unsupported_motion_falls_and_returns_with_progress_intact() {
    let level = Level::new(START, true);
    let mut r = Runner::new(&level);
    r.collected = 3;
    r.built = 1;
    r.camera.eye = V::new(
        level.lane + level.half_width - 0.001,
        EYE,
        CLIFF + level.span * 0.5,
    );
    r.camera.yaw = 0.;
    let action = Input {
        slide: 1.,
        ..Input::default()
    };
    assert_eq!(r.advance(&level, action, DT), Response::Fall);
    let y = r.camera.eye.y;
    assert_eq!(use_now(&level, &mut r), Response::None);
    assert!(r.falling && r.camera.eye.y < y);
    let mut restored = false;
    for _ in 0..65 {
        if use_now(&level, &mut r) == Response::Returned {
            restored = true;
            break;
        }
    }
    assert!(restored && !r.falling && level.supported(r.camera.eye, r.built));
    assert_eq!((r.in_bag(), r.points(), r.falls, r.attempts), (1, 3, 1, 0));
}

#[test]
fn unavailable_rgb_is_inert_and_resets_a_pending_selection() {
    let mut c = Challenge::new(START);
    pose(&mut c.run, c.level.bundles[0], 1.6);
    c.redraw();
    let mut a = Builder::default();
    let mut b = Builder::default();
    let first = a.decide(&c.frame.rgb, DT);
    assert!(!first.select && a.target.is_some());
    // Changing every hidden variable under a fixed image must not matter.
    c.run = Runner::new(&Level::new(0x8ff335d8, true));
    c.level = Level::new(0xab55e01c, false);
    c.run.collected = 3;
    c.run.built = 1;
    let second = b.decide(&c.frame.rgb, DT);
    assert_eq!(
        (first.turn, first.tilt, first.ahead),
        (second.turn, second.tilt, second.ahead)
    );
    let flat = vec![131; W * H * 3];
    for rgb in [&flat[..], &[], &flat[..122]] {
        let x = a.decide(rgb, DT);
        assert_eq!(
            (x.select, x.ahead, x.turn, x.slide, x.tilt),
            (false, 0., 0., 0., 0.)
        );
        assert!(a.target.is_none());
    }
    assert!(!a.decide(&c.frame.rgb, DT).select);
    assert!(a.decide(&c.frame.rgb, DT).select);
    a.feedback(Response::Fall, true);
    assert!(!a.decide(&c.frame.rgb, DT).select && a.target.is_none());
    a.feedback(Response::Returned, true);
    assert!(!a.decide(&c.frame.rgb, DT).select && a.target.is_some());
}

#[test]
fn a_new_visible_joint_after_using_last_board_requests_more_material() {
    let level = Level::new(START, false);
    let mut r = Runner::new(&level);
    let mut builder = Builder::default();
    let mut frame = Frame::new();
    builder.feedback(Response::Collected, false);
    builder.feedback(Response::Extended, false);
    assert_eq!(builder.goal, Kind::Beacon);
    r.collected = 1;
    r.built = 1;
    pose(&mut r, level.joint(1).unwrap(), 3.);
    draw::render(&mut frame, &level, &r);
    let command = builder.decide(&frame.rgb, DT);
    assert_eq!(builder.goal, Kind::Bundle);
    assert_eq!(command.ahead, 0.);
    assert_eq!(builder.examples, 0);
}

#[test]
fn online_update_needs_feedback_and_can_be_disabled_or_forgotten() {
    let mut c = Challenge::new(START);
    pose(&mut c.run, c.level.bundles[0], 1.71);
    c.redraw();
    let b = &mut c.pilot;
    assert!(!b.decide(&c.frame.rgb, DT).select);
    assert!(b.decide(&c.frame.rgb, DT).select);
    let before = b.target.unwrap().ready;
    assert_eq!(b.examples, 0);
    b.feedback(Response::Miss, true);
    assert_eq!(b.examples, 1);
    b.decide(&c.frame.rgb, DT);
    assert!(b.target.unwrap().ready < before);
    b.feedback(Response::Miss, true);
    assert_eq!(b.examples, 1);
    c.command("сбрось опыт", false);
    assert_eq!(c.pilot.examples, 0);
    c.pilot.decide(&c.frame.rgb, DT);
    assert_eq!(c.pilot.target.unwrap().ready, before);
    c.command("отключи обучение", false);
    c.start(true);
    for _ in 0..16 {
        c.step();
        if c.run.points() > 0 {
            break;
        }
    }
    assert_eq!((c.pilot.examples, c.run.points()), (0, 1));
    c.command("включи обучение", false);
    c.command("дай управление", false);
    assert!(!c.auto && c.learn);
    c.command("поворот вправо", false);
    let yaw = c.run.camera.yaw;
    c.step();
    assert_ne!(yaw, c.run.camera.yaw);
    c.command("пауза", false);
    assert!(c.impulse.is_none());
}

#[test]
fn inability_to_make_progress_pauses_and_releases_controls() {
    let mut g = Guard::default();
    for _ in 0..659 {
        assert!(!g.stop(Response::None));
    }
    assert!(g.stop(Response::None));
    assert!(!g.stop(Response::Collected));
    for _ in 0..4 {
        assert!(!g.stop(Response::Miss));
    }
    assert!(g.stop(Response::Fall));
    let mut c = Challenge::new(START);
    c.start(true);
    c.guard.idle = 659;
    c.frame.rgb.fill(0);
    c.step();
    assert!(!c.running && c.event.take().unwrap().contains("паузу"));
    c.start(true);
    c.step();
    assert!(c.running);
}

#[test]
fn bridge_ui_uploads_the_game_canvas_and_tessellates_at_two_widths() {
    let ctx = egui::Context::default();
    let mut game = Voxel::default();
    game.command("построй мост");
    for (w, h) in [(910., 720.), (410., 592.)] {
        game.challenge().step();
        game.challenge().last = None;
        let out = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(w, h),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    assert!(game.ui(ui).is_none());
                });
            },
        );
        assert!(out
            .textures_delta
            .set
            .iter()
            .any(|(_, d)| d.image.size() == [W, H]));
        assert!(!ctx.tessellate(out.shapes, out.pixels_per_point).is_empty());
    }
}

#[test]
#[cfg(not(debug_assertions))]
fn command_to_beacon_in_the_ui_loop_with_lost_views_and_a_fall() {
    for long in [false, true] {
        let mut game = Voxel::default();
        game.command(if long {
            "собери ресурсы и построй длинный мост к цели"
        } else {
            "поставь простой мост"
        });
        let mut pushed = false;
        let mut messages = vec![];
        for tick in 0..1800 {
            let c = game.challenge();
            if c.run.built == 1 && long && !pushed {
                // A mechanical perturbation in the test environment. No
                // indication of camera position is sent to the controller.
                c.run.camera.eye =
                    V::new(c.level.lane + c.level.half_width + 0.5, EYE, CLIFF + 0.44);
                c.redraw();
                pushed = true;
            }
            if tick % 11 == 0 {
                c.frame.rgb.fill(0);
            }
            c.step();
            if let Some(message) = game.take_event() {
                messages.push(message);
                assert!(game.take_event().is_none());
            }
            if !game.active() {
                break;
            }
        }
        let c = game.challenge();
        assert!(c.run.lit, "{}", c.status());
        assert_eq!(c.run.in_bag(), 0);
        assert_eq!(c.run.built, c.level.bundles.len());
        assert!(c.run.camera.eye.z >= c.level.end());
        assert_eq!(c.pilot.examples, c.run.attempts);
        if long {
            assert!(pushed && c.run.falls >= 1);
        }
        assert!(messages.last().unwrap().contains("Маяк зажжён"));
        assert_eq!(game.brief()[3], 0);
    }
}

#[test]
#[ignore = "CPU benchmark including egui draw lists and texture updates"]
fn bridge_ui_report() {
    use std::time::Instant;
    let mut results = vec![];
    for long in [false, true] {
        let ctx = egui::Context::default();
        let mut game = Voxel::default();
        game.command(if long {
            "построй длинный мост"
        } else {
            "построй простой мост"
        });
        let mut samples = vec![];
        for i in 0..1800 {
            let start = Instant::now();
            game.challenge().step();
            game.challenge().last = None;
            let out = ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(840., 660.),
                    )),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        game.ui(ui);
                    });
                },
            );
            assert!(out
                .textures_delta
                .set
                .iter()
                .any(|(_, d)| d.image.size() == [W, H]));
            std::hint::black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
            if i >= 10 {
                samples.push(start.elapsed().as_nanos() as u64);
            }
            if !game.active() {
                break;
            }
        }
        assert!(game.challenge().run.lit);
        samples.sort_unstable();
        let q = |p: usize| samples[samples.len() * p / 100] as f64 / 1_000_000.;
        let row = serde_json::json!({
            "long":long,"seed":START,"size":[840,660],"frames":samples.len(),"warmup":10,
            "p50_ms":q(50),"p95_ms":q(95),"p99_ms":q(99),
            "over_33ms":samples.iter().filter(|&&n|n>33_333_333).count(),
            "scope":"CPU step, RGB controller, egui texture update and tessellation. No OS window or GPU."
        });
        eprintln!("{row}");
        results.push(row);
    }
    if let Some(path) = std::env::var_os("BRIDGE_UI_REPORT") {
        std::fs::write(path, serde_json::to_string_pretty(&results).unwrap() + "\n").unwrap();
    }
}
