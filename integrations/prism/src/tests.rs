use super::trial::*;
#[test]
fn locked_first_start() {
    let mut t = Trial::new(Config::default(), Mode::Learn);
    while !t.stopped {
        t.step(false);
    }
    assert_eq!(
        (t.finish, t.gates, t.world.leaps, t.world.joint),
        (144, 3, 11, 10)
    );
}

use crate::brain::Action;
use crate::control::Eye;
use crate::world::{FRAME, FWD, JUMP, LEFT, RUN};

#[test]
fn empty_invalid_or_repeated_pixels_do_not_drive() {
    let mut eye = Eye::new();
    let m = Mode::Learn;
    assert_eq!(eye.see(&[0; 11], 1, m), None);
    assert_eq!(eye.see(&[255; FRAME], 1, m), None);
    let frame = Trial::new(Config::default(), m).camera;
    assert!(eye.see(&frame, 1, m).is_some());
    assert_eq!(eye.see(&frame, 1, m), None);
    for t in 2..5 {
        assert_eq!(eye.see(&frame, t, m), Some(Action::default()));
    }
    assert_eq!(eye.see(&frame, 5, m), None);
    assert_eq!(eye.see(&frame, 6, m), None);
}

#[test]
fn real_multi_key_step_then_user_cancel() {
    let mut t = Trial::new(Config::example(0), Mode::Learn);
    for _ in 0..61 {
        t.step(false);
    }
    assert_eq!(t.action.keys, FWD | LEFT | JUMP | RUN);
    assert!(t.action.yaw > 1.);
    let pose = (t.world.x, t.world.z, t.yaw);
    t.cancel();
    for _ in 0..30 {
        t.step(false);
    }
    assert_eq!(t.action, Action::default());
    assert_eq!((t.world.x, t.world.z, t.yaw), pose);
    assert!(!t.walking && t.stopped);
}

#[test]
fn stable_regression_and_interruption() {
    for mode in [Mode::Pace, Mode::Learn] {
        let mut miss = Trial::new(Config::example(1), mode);
        while !miss.stopped {
            miss.step(false);
        }
        assert_eq!(
            (miss.finish, miss.gates),
            if mode == Mode::Pace { (150, 3) } else { (0, 2) }
        );
        let mut t = Trial::new(Config::example(2), mode);
        while !t.stopped {
            t.step(false);
            if t.tick >= 57 {
                assert_eq!(t.action, Action::default());
            }
            if t.tick >= 60 {
                assert!(!t.walking);
            }
            if t.tick >= 67 {
                assert!(t.submitted);
            }
        }
        assert_eq!((t.tick, t.stop), (76, 60));
    }
}

#[test]
fn manual_freeze_trips_the_fourth_repeat_at_any_shutter_rate() {
    for rate in [Rate::Full, Rate::Half, Rate::Quarter, Rate::Mixed] {
        let mut t = Trial::new(
            Config {
                rate,
                ..Config::default()
            },
            Mode::Learn,
        );
        t.step(false);
        while !t.stopped {
            t.step(true);
            assert_eq!(t.action, Action::default());
        }
        assert_eq!(t.stop, 5);
    }
}

// FNV-1a checksum of discrete state, step by step, reproduced from the
// independently generated JVM / prismarine-physics traces by bench.prism.native.
#[test]
fn compare_all_reference_commands_and_contacts() {
    let mut steps = 0;
    let mut tasks = 0;
    let mut checksum = 14695981039346656037u64;
    for i in 0..32 {
        for (phase, rolling) in [false, true, i % 2 == 0].into_iter().enumerate() {
            for (shutter, rate) in [
                Rate::Full,
                Rate::Half,
                Rate::Mixed,
                Rate::Quarter,
                Rate::Fault,
            ]
            .into_iter()
            .enumerate()
            {
                if (phase == 2) != (rate == Rate::Fault) {
                    continue;
                }
                for (index, mode) in [Mode::Pace, Mode::Learn, Mode::Press]
                    .into_iter()
                    .enumerate()
                {
                    if mode == Mode::Press && rate != Rate::Quarter {
                        continue;
                    }
                    tasks += 1;
                    let mut t = Trial::new(
                        Config {
                            seed: 1_536_931 + i,
                            rolling,
                            rate,
                        },
                        mode,
                    );
                    while !t.stopped {
                        t.step(false);
                        steps += 1;
                        let w = &t.world;
                        for v in [
                            i as u8,
                            rolling as u8,
                            shutter as u8,
                            index as u8,
                            t.tick as u8,
                            t.submitted as u8,
                            t.walking as u8,
                            t.action.keys,
                            t.body.support as u8,
                            w.contact as u8,
                            t.gates as u8,
                            w.leaps as u8,
                            w.joint as u8,
                            w.blocked as u8,
                        ] {
                            checksum = (checksum ^ u64::from(v)).wrapping_mul(1099511628211);
                        }
                    }
                }
            }
        }
    }
    assert_eq!((tasks, steps), (640, 79_852));
    assert_eq!(checksum, 0x4bb5eb96ae5a53e0);
}
