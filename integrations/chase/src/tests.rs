use crate::calibrate;
use crate::draw::disc;
use crate::policy::*;
use crate::scene::*;
use crate::sight::Sight;
use crate::trial::*;

fn nets() -> (Sight, Motor) {
    (
        Sight::decode(
            include_bytes!("../../../models/motion/chase_watch.bin"),
            b"CSE1",
        ),
        Motor::decode(
            include_bytes!("../../../models/motion/chase_motor.bin"),
            b"CSM1",
        ),
    )
}
fn icon(rgb: &mut [u8; N], id: u8, x: f32) {
    disc(
        rgb,
        Spot {
            x,
            y: 53.,
            id,
            paint: PALETTE[(id / 2) as usize],
            depth: 4.,
            radius: 17.,
        },
    )
}
#[test]
fn one_rgb_two_commands_change_both_axis_and_identity() {
    let (eyes, motor) = nets();
    let mut rgb = [104; N];
    for id in 0..6 {
        rgb.fill(104);
        icon(&mut rgb, id, 35.);
        icon(&mut rgb, id ^ 1, 156.);
        for (wanted, sign) in [(id, -1.), (id ^ 1, 1.)] {
            let mut pilot = Pilot::new();
            let step = pilot.choose(1, wanted, &rgb, &eyes, Drive::Chase, Some(&motor));
            assert_eq!(step.track.expect("unambiguous target").id, wanted);
            assert!(step.action.yaw * sign > 10.);
            assert_eq!(step.action.keys & TAG, 0);
        }
    }
}
#[test]
fn duplicate_or_absent_targets_never_trigger_action() {
    let (eyes, motor) = nets();
    for id in 0..6 {
        for other in [id, id ^ 1] {
            let mut rgb = [104; N];
            icon(&mut rgb, other, 35.);
            icon(&mut rgb, other, 156.);
            let mut pilot = Pilot::new();
            for t in 1..20 {
                let step = pilot.choose(t, id, &rgb, &eyes, Drive::Steady, Some(&motor));
                pilot.apply(step.action);
                assert!(step.track.is_none());
                assert_eq!(step.action.keys, 0);
            }
        }
    }
}
#[test]
fn command_is_independent_of_map_and_privileged_geometry() {
    let (eyes, motor) = nets();
    let mut a = World::new(16001, false);
    let mut b = World::new(16001, false);
    let (mut c, mut d) = (Pilot::new(), Pilot::new());
    let mut rgb = [0; N];
    for t in 1..=35 {
        let id = if t <= 12 { 2 } else { 3 };
        a.frame(&mut rgb, None);
        b.x += 3.;
        b.step += 10;
        b.focus = 55.;
        let u = c.choose(t, id, &rgb, &eyes, Drive::Steady, Some(&motor));
        let v = d.choose(t, id, &rgb, &eyes, Drive::Steady, Some(&motor));
        assert_eq!(u.action, v.action);
        a.advance(u.action);
        b.advance(v.action);
        c.apply(u.action);
        d.apply(v.action);
    }
}
#[test]
fn every_attempt_uses_a_same_colour_pair_then_a_same_sign_pair() {
    for seed in 16001..16037 {
        let tasks = route(seed);
        assert_eq!(tasks[0] ^ 1, tasks[1]);
        assert_eq!(tasks[1] % 2, tasks[2] % 2);
        let mut all = tasks;
        all.sort_unstable();
        assert_eq!(all, [0, 1, 2, 3, 4, 5]);
    }
}
#[test]
fn frozen_and_black_frames_terminate_at_fourth_tick_without_keys() {
    let (eyes, motor) = nets();
    for rate in RATES {
        for black in [false, true] {
            let mut a = Arena::new(16010, false, rate);
            for _ in 1..15 {
                a.step(&eyes, Drive::Steady, Some(&motor));
            }
            let stamp = a.stamp;
            if black {
                a.silent = true;
            } else {
                a.freeze();
            }
            while a.state == State::Active {
                let e = a.step(&eyes, Drive::Steady, Some(&motor));
                assert!(!e.fresh);
                assert_eq!(e.read.action, Action::default());
            }
            assert_eq!(a.state, State::Interrupted);
            assert_eq!(a.w.step, stamp + 4);
            let t = a.w.step;
            assert_eq!(
                a.step(&eyes, Drive::Steady, Some(&motor)).read.action,
                Action::default()
            );
            assert_eq!(a.w.step, t);
        }
    }
}
#[test]
fn repeated_callbacks_drop_and_immediate_switch() {
    let (eyes, motor) = nets();
    let mut a = Arena::new(16003, false, Rate::Mixed);
    let mut b = Arena::new(16003, false, Rate::Drop);
    let mut switched = false;
    let mut saw = false;
    while a.state == State::Active {
        if !switched && a.last.read.action.keys & FWD != 0 {
            switched = true;
            a.issue(a.next ^ 1);
            b.issue(b.next ^ 1);
        }
        let e = a.step(&eyes, Drive::Steady, Some(&motor));
        let f = b.step(&eyes, Drive::Steady, Some(&motor));
        assert_eq!(e.read.action, f.read.action);
        assert_eq!(e.fresh, f.fresh);
        if !e.fresh {
            assert!(e.callback);
            assert!(!f.callback);
            assert_eq!(e.read.action, Action::default());
        }
        if e.fresh && switched && e.read.track.is_some() {
            assert_eq!(e.goal, e.read.track.unwrap().id);
            saw = true;
        }
    }
    assert!(switched && saw);
    assert_eq!(a.score.wrong, 0);
    assert!(a.score.simultaneous > 0);
    assert_eq!(a.state, State::Done);
    assert_eq!(b.state, a.state);
}
#[test]
fn invalid_pair_cannot_calibrate() {
    let a = [0; N];
    let b = [127; N];
    assert!(!calibrate::fit(&a, &b, 20.).valid());
    assert!(!calibrate::fit(&b, &b, 20.).valid());
}
#[test]
fn two_frame_calibration_uses_the_image_response() {
    let mut a = [0; N];
    let mut b = [0; N];
    for multiplier in [0.63, 1., 1.52] {
        let mut w = World::new(16001, false);
        w.gain = multiplier;
        w.frame(&mut a, None);
        w.advance(Action {
            yaw: 20.,
            ..Action::default()
        });
        w.frame(&mut b, None);
        let r = calibrate::fit(&a, &b, 20.);
        assert!(r.valid());
        assert!((r.gain - multiplier).abs() < 0.16);
        assert!((r.focal - w.focus).abs() < 13.);
        assert!((r.elevation - w.pitch).abs() < 4.);
    }
}
#[test]
fn live_checks_block_invalid_press_and_missing_colour() {
    let mut w = World::new(16004, false);
    let goal = 0;
    let orb = w.orb(goal, 0.);
    w.x = orb.x;
    w.z = orb.z - 2.5;
    w.yaw = 0.;
    w.pitch = 0.;
    w.up = orb.y - EYE;
    let mut rgb = [0; N];
    let p = w.frame(&mut rgb, None);
    let mut e = Event {
        goal,
        ..Event::default()
    };
    e.read.action.keys = TAG;
    e.score(&w, &p, false);
    assert!(!e.hit && e.wrong);
    e.read.track = Some(Track {
        x: p[0].x,
        y: p[0].y,
        r: p[0].radius,
        ..Track::default()
    });
    e.score(&w, &p, false);
    assert!(e.hit && !e.wrong);
    e.score(&w, &p, true);
    assert!(!e.hit && e.wrong);
    w.up = 0.;
    e.score(&w, &p, false);
    assert!(!e.hit);
}
#[test]
#[should_panic]
fn truncated_weights_fail_closed() {
    Motor::decode(b"CSM1", b"CSM1");
}
