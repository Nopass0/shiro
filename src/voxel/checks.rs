use super::*;
use scene::{ALT, V};

fn approach(f: &mut Flight, distance: f32) {
    let target = f.run.lamp(&f.world, f.run.points);
    f.run.camera.eye = V::new(target.x, ALT, target.z - distance);
    let (yaw, pitch) = f.run.camera.face(target);
    f.run.camera.yaw += yaw;
    f.run.camera.pitch += pitch;
    f.run.speed = V::default();
    f.run.cooldown = 0.;
    f.frame.render(&f.world, &f.run);
}

#[test]
fn idle_page_is_lazy_and_stopping_halts_physics() {
    let mut game = Voxel::default();
    game.stop();
    assert!(!game.active() && game.flight.is_none());
    assert_eq!(game.brief(), [0; 4]);
    assert!(game.command("Широ, какой счёт?").contains("не начался"));
    assert!(game.flight.is_none());
    let message = game.command("Широ, запусти световые острова!");
    assert!(message.contains("изображению"));
    assert_eq!(game.brief(), [0, 0, 0, 1]);
    game.flight().step();
    assert!(game.flight().run.time > 0.);
    game.stop();
    let position = game.flight().run.camera.eye;
    let t = game.flight().run.time;
    game.flight().step();
    assert_eq!(game.flight().run.camera.eye, position);
    assert_eq!(game.flight().run.time, t);
    assert!(!game.active() && game.take_event().is_none());
    game.command("продолжи");
    assert!(game.active());
    game.command("не запускай");
    assert!(!game.active());
    game.command("продолжи");
    game.command("стоп, какой счёт?");
    assert!(!game.active());
}

#[test]
fn impossible_select_never_counts_as_a_point() {
    let mut f = Flight::new(START);
    f.command("зажги фонарь");
    f.step();
    assert_eq!((f.run.attempts, f.run.points, f.run.errors), (1, 0, 1));
    assert!(f.event.take().unwrap().contains("мимо"));
    f.command("зажги фонарь");
    f.step();
    assert_eq!(f.run.attempts, 1);
    approach(&mut f, 3.25);
    f.run.camera.yaw += 0.5;
    assert!(!f.run.can_select(&f.world));
    f.command("зажги");
    f.step();
    assert_eq!((f.run.attempts, f.run.points, f.run.errors), (2, 0, 2));
    approach(&mut f, 3.25);
    f.command("зажги");
    f.step();
    assert_eq!((f.run.attempts, f.run.points, f.run.errors), (3, 1, 0));
}

#[test]
fn manual_flight_respects_commands_and_one_event_per_lamp() {
    let mut game = Voxel::default();
    game.command("дай управление");
    let initial = game.flight().run.camera.eye;
    game.command("вперёд");
    for _ in 0..3 {
        game.flight().step();
    }
    assert!(game.flight().run.camera.eye.z > initial.z);
    for n in 1..=LAMPS {
        approach(game.flight(), 3.);
        let state = game.flight();
        assert!(state.run.can_select(&state.world));
        game.command("зажги");
        game.flight().step();
        assert_eq!(game.brief(), [n as u32, n as u32, 0, u32::from(n < LAMPS)]);
        assert!(game.take_event().is_some());
        assert!(game.take_event().is_none());
    }
    assert_eq!(game.flight().pilot.examples, 0);
    assert!(game.status().contains("освещены"));
    game.command("заново");
    assert_eq!(game.brief(), [0, 0, 0, 1]);
    assert_eq!(game.flight().world.seed, START);
    game.command("другой мир");
    assert_ne!(game.flight().world.seed, START);
}

#[test]
fn command_clamps_and_tower_collision() {
    let world = World::new(START);
    let mut run = Run::new(&world);
    let lamp = world.lights[0];
    run.camera.eye = V::new(lamp.x, ALT, lamp.z - 2.1);
    run.camera.yaw = 0.;
    let mut collided = false;
    for _ in 0..40 {
        collided |= run.advance(
            &world,
            Input {
                ahead: 100.,
                tilt: 10.,
                ..Input::default()
            },
            DT,
        ) == Outcome::Stuck;
        assert!((run.camera.eye - lamp).xz() >= 1.819);
        assert!(run.camera.pitch <= 0.77);
    }
    assert!(collided);
    for _ in 0..250 {
        run.advance(
            &world,
            Input {
                ahead: -1.,
                ..Input::default()
            },
            DT,
        );
        assert!(run.camera.eye.xz() <= 27.001);
    }
}

#[test]
fn only_pixels_control_the_direction() {
    let f = Flight::new(START);
    let mut p = Pilot::default();
    let action = p.decide(&f.frame.rgb, DT);
    assert!(action.turn > 0.55 && action.ahead > 0.3);
    assert!(!action.select);
    let mut mirrored = f.frame.rgb.clone();
    for row in mirrored.chunks_exact_mut(3 * W) {
        for i in 0..W / 2 {
            for c in 0..3 {
                row.swap(i * 3 + c, (W - 1 - i) * 3 + c);
            }
        }
    }
    let mut q = Pilot::default();
    let other = q.decide(&mirrored, DT);
    assert!(other.turn < -0.55 && other.ahead > 0.3);
    assert!((action.turn + other.turn).abs() < 0.2);
    let first = p.prediction.unwrap();
    let second = q.prediction.unwrap();
    assert!(first.probability > 0.9 && second.probability > 0.9);
    let mut replacement = Flight::new(9187);
    replacement.world.lights.reverse();
    replacement.run.camera.pitch = -0.73;
    replacement.frame.rgb.clone_from(&f.frame.rgb);
    let again = replacement.pilot.decide(&replacement.frame.rgb, DT);
    assert_eq!(action.turn, again.turn);
    assert_eq!(action.tilt, again.tilt);
    assert_eq!(action.ahead, again.ahead);
    assert_eq!(action.select, again.select);
}

#[test]
fn blank_or_truncated_input_cannot_trigger_activation() {
    let mut f = Flight::new(START);
    approach(&mut f, 3.3);
    let mut p = Pilot::default();
    let _ = p.decide(&f.frame.rgb, DT);
    let zero = vec![0u8; W * H * 3];
    for frame in [&zero[..], &[], &zero[..100]] {
        let input = p.decide(frame, DT);
        assert_eq!(
            (input.ahead, input.turn, input.tilt, input.select),
            (0., 0., 0., false)
        );
        assert!(p.prediction.is_none());
    }
    assert!(!p.decide(&f.frame.rgb, DT).select);
    assert!(p.decide(&f.frame.rgb, DT).select);
}

#[test]
fn feedback_is_bounded_opt_out_and_can_be_forgotten() {
    let mut f = Flight::new(START);
    f.command("выключи обучение");
    assert!(!f.learn);
    f.command("играй сама");
    approach(&mut f, 3.15);
    for _ in 0..5 {
        f.step();
        if f.run.points != 0 {
            break;
        }
    }
    assert_eq!(f.run.points, 1);
    assert_eq!(f.pilot.examples, 0);
    f.command("включи обучение");
    f.command("заново");
    approach(&mut f, 3.15);
    for _ in 0..5 {
        f.step();
        if f.run.points != 0 {
            break;
        }
    }
    assert_eq!(f.pilot.examples, 1);
    f.command("сбрось опыт");
    assert_eq!(f.pilot.examples, 0);
    assert_eq!(f.run.points, 1);
}

#[test]
fn learning_update_waits_for_the_result() {
    let mut flight = Flight::new(START);
    approach(&mut flight, 3.85);
    let mut pilot = Pilot::default();
    pilot.decide(&flight.frame.rgb, DT);
    assert_eq!(pilot.examples, 0);
    assert!(pilot.decide(&flight.frame.rgb, DT).select);
    let initial = pilot.prediction.unwrap().activate;
    assert_eq!(pilot.examples, 0);
    pilot.feedback(Outcome::Miss, true);
    assert_eq!(pilot.examples, 1);
    pilot.decide(&flight.frame.rgb, DT);
    assert!(pilot.prediction.unwrap().activate < initial);
    pilot.feedback(Outcome::Miss, true);
    assert_eq!(pilot.examples, 1);
}

#[test]
fn projection_and_render_change_with_camera() {
    let mut f = Flight::new(START);
    let eye = f.run.camera.eye;
    let front = f.run.camera.axes()[2];
    let v = render::View::new(f.run.camera);
    assert!(v.project(eye - front).is_none());
    let mid = v.project(eye + front * 3.).unwrap();
    assert!((mid.x - W as f32 * 0.5).abs() < 0.001);
    assert!((mid.y - H as f32 * 0.5).abs() < 0.001);
    let original = f.frame.rgb.clone();
    f.frame.render(&f.world, &f.run);
    assert_eq!(f.frame.rgb, original);
    f.run.camera.yaw += 0.5;
    f.frame.render(&f.world, &f.run);
    assert!(
        original
            .iter()
            .zip(&f.frame.rgb)
            .filter(|(a, b)| a != b)
            .count()
            > W * H
    );
}

#[test]
fn headless_egui_page_draws_and_uploads_its_own_texture() {
    let ctx = egui::Context::default();
    let mut game = Voxel::default();
    for (width, height) in [(810., 655.), (415., 585.)] {
        game.command("дай управление");
        game.flight().step();
        let out = ctx.run(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(width, height))),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    assert!(game.ui(ui).is_none());
                });
            },
        );
        assert!(out.shapes.len() > 10);
        assert!(out
            .textures_delta
            .set
            .iter()
            .any(|(_, delta)| delta.image.size() == [W, H]));
        assert!(!ctx.tessellate(out.shapes, out.pixels_per_point).is_empty());
    }
}

#[test]
#[cfg(not(debug_assertions))]
fn full_rgb_flight_with_missing_frames() {
    let mut f = Flight::new(28791);
    f.command("играй сама");
    for step in 0..1200 {
        if step % 11 == 0 {
            f.frame.rgb.fill(0);
        }
        f.step();
        if f.run.finished() {
            break;
        }
    }
    assert!(f.run.finished());
    assert_eq!(f.run.attempts, LAMPS as u32);
    assert_eq!(f.pilot.examples, LAMPS as u32);
    assert!(!f.running);
}

#[test]
fn camera_at_pitch_limit_is_levelled_from_rgb() {
    let mut f = Flight::new(19_132_082);
    for pitch in [-0.77f32, 0.77] {
        f.command("дай управление");
        f.run.camera.pitch = pitch;
        f.frame.render(&f.world, &f.run);
        f.command("играй сама");
        f.step();
        let estimate = f.pilot.inclination.unwrap();
        assert!((estimate - pitch).abs() < 0.09);
        assert!(f.run.camera.pitch.abs() < pitch.abs());
        assert_eq!(f.run.attempts, 0);
    }
}

#[test]
fn negative_commands_do_not_trigger_activation_or_reset() {
    let mut f = Flight::new(START);
    f.command("не зажги фонарь");
    assert!(!f.running && !f.select);
    f.pilot.examples = 3;
    f.command("не сбрось опыт");
    assert_eq!(f.pilot.examples, 3);
    f.command("не учись");
    assert!(!f.learn);
    f.command("не играй сама");
    assert!(!f.running);
}

#[test]
fn manual_keyboard_and_loss_of_focus() {
    let ctx = egui::Context::default();
    let mut f = Flight::new(START);
    f.command("дай управление");
    let keyboard = |state: &mut Flight, key: Option<Key>, focused: bool| {
        let mut raw = egui::RawInput {
            focused,
            ..Default::default()
        };
        if let Some(key) = key {
            raw.events.push(egui::Event::Key {
                key,
                physical_key: Some(key),
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            });
        }
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| state.keyboard(ui));
        });
    };
    keyboard(&mut f, Some(Key::W), true);
    assert!(f.manual().ahead > 0.);
    keyboard(&mut f, None, false);
    assert_eq!(f.manual().ahead, 0.);
    keyboard(&mut f, Some(Key::Space), true);
    assert!(f.manual().select);
    assert!(!f.manual().select);
    f.command("вперед");
    f.command("зажги");
    keyboard(&mut f, None, false);
    assert!(!f.select && f.impulse.is_none());
    f.command("играй сама");
    keyboard(&mut f, Some(Key::Space), true);
    assert!(!f.select);
}

#[test]
#[ignore = "release CPU frame, egui draw lists and texture updates without a GPU"]
fn voxel_ui_report() {
    let ctx = egui::Context::default();
    let mut flight = Flight::new(START);
    flight.command("играй сама");
    let mut samples = Vec::new();
    for i in 0..250 {
        let start = Instant::now();
        flight.step();
        flight.last = None;
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(840., 660.))),
            ..Default::default()
        };
        let out = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                flight.page(ui);
            });
        });
        assert!(out
            .textures_delta
            .set
            .iter()
            .any(|(_, t)| t.image.size() == [W, H]));
        std::hint::black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
        if i >= 10 {
            samples.push(start.elapsed().as_nanos() as u64);
        }
    }
    samples.sort_unstable();
    let ms = |pct: usize| (samples[(samples.len() - 1) * pct / 100] as f64 / 1000.).round() / 1000.;
    let report = serde_json::json!({
        "frames":samples.len(),"warmup":10,"size":[840,660],
        "scope":"CPU frame, model, egui texture update and tessellation, no window or GPU",
        "p50_ms":ms(50),"p95_ms":ms(95),"p99_ms":ms(99),
        "over_33ms":samples.iter().filter(|&&v|v>33_333_333).count()
    });
    println!("VOXEL_UI {report}");
}
