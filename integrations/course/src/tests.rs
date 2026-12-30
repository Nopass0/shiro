use crate::brain::{Action, Brain};
use crate::trial::{Config, Driver, Fault, Rate, Status, Trial, TICKS};
use crate::world::{FRAME, FWD, JUMP, RUN};

fn execute(cfg: Config) -> Trial {
    let mut r = Trial::new(cfg);
    while r.status == Status::Running {
        r.step();
        assert!(r.tick <= TICKS);
        assert!(r.action.yaw.abs() <= 14. && r.action.pitch.abs() <= 9.);
        if !r.changed {
            assert_eq!(r.action, Action::default());
        }
    }
    r
}
#[test]
fn full_speed_can_turn_and_jump_while_running() {
    let mut t = Trial::new(Config::default());
    assert_eq!(t.world.map.seed, 48332);
    for _ in 0..51 {
        t.step();
    }
    assert_eq!(t.action.keys & (FWD | RUN | JUMP), FWD | RUN | JUMP);
    assert!(t.action.yaw < -0.75);
    while t.status == Status::Running {
        t.step();
    }
    assert_eq!(
        (
            t.status,
            t.finish,
            t.world.hits,
            t.world.gate,
            t.world.leaps
        ),
        (Status::Finished, 87, 0, 3, 3)
    );
    let stop = t.tick;
    t.step();
    assert_eq!(t.tick, stop);
}
#[test]
fn same_policy_differs_from_pace_at_mixed_refresh() {
    let cfg = Config {
        mode: Driver::Pace,
        rate: Rate::Mixed,
        ..Config::default()
    };
    let before = execute(Config {
        mode: Driver::Gates,
        ..cfg
    });
    let after = execute(cfg);
    let dropped = execute(Config {
        rate: Rate::Drop,
        ..cfg
    });
    assert_eq!(
        (before.status, before.tick, before.world.hits),
        (Status::Timeout, 160, 0)
    );
    assert_eq!(
        (after.status, after.finish, after.world.hits),
        (Status::Finished, 156, 1)
    );
    assert_eq!(dropped.finish, after.finish);
    assert_eq!(dropped.world.z, after.world.z);
    assert!(after.equal > 60 && dropped.dropped_count > 60);
    assert_eq!(
        (
            before.equal_actions,
            after.equal_actions,
            dropped.equal_actions
        ),
        (0, 0, 0)
    );
}
#[test]
fn quarter_rate_does_not_hold_previous_input() {
    let t = execute(Config {
        rate: Rate::Quarter,
        ..Config::default()
    });
    assert!(t.actions <= 40);
    assert!(t.equal > 110);
    assert_eq!(
        (t.status, t.world.gate, t.equal_actions),
        (Status::Timeout, 2, 0)
    );
    let regular = execute(Config {
        rate: Rate::Half,
        ..Config::default()
    });
    assert!(regular.actions <= 80 && regular.actions > 64);
    assert!(regular.equal_actions == 0 && regular.equal > 60);
}
#[test]
fn ordinary_and_wide_view_reproduce_their_own_frames() {
    let a = Trial::new(Config::default());
    let b = Trial::new(Config::default());
    let c = Trial::new(Config {
        seed: 91948,
        ..Config::default()
    });
    assert_eq!(a.picture, b.picture);
    assert!(a.picture != c.picture);
    assert!(a.world.map.focus != c.world.map.focus);
    assert_eq!(a.picture.len(), FRAME);
}
#[test]
fn actuator_stays_off_after_interruption() {
    for fault in [
        Fault::Frozen,
        Fault::Clock,
        Fault::Focus,
        Fault::Mouse,
        Fault::Blank,
    ] {
        let r = execute(Config {
            fault,
            rolling: true,
            ..Config::default()
        });
        assert_eq!(r.stop, if fault == Fault::Frozen { 60 } else { 57 });
        assert_eq!(
            (r.status, r.after, r.post, r.equal_actions),
            (Status::Interrupted, 0, 0, 0)
        );
        assert_eq!(r.action, Action::default());
    }
}
#[test]
fn frozen_and_manual_cancel_are_sticky() {
    let mut r = Trial::new(Config::default());
    for _ in 0..56 {
        r.step();
    }
    r.freeze();
    assert!(r.frozen());
    for _ in 0..4 {
        r.step();
        assert_eq!(r.action, Action::default());
    }
    assert_eq!((r.stop, r.status), (60, Status::Interrupted));
    r.cancel();
    r.step();
    assert_eq!((r.tick, r.status), (60, Status::Cancelled));
    assert_eq!(r.action, Action::default());
}
#[test]
fn malformed_frames_and_invalid_time_have_no_action() {
    let mut b = Brain::new();
    assert_eq!(b.tick(&[], 1, Driver::Pace), None);
    assert_eq!(b.tick(&vec![255; FRAME], 1, Driver::Pace), None);
    let img = Trial::new(Config::default()).picture;
    let first = b.tick(&img, 1, Driver::Pace).unwrap();
    assert!(first.keys & FWD != 0);
    assert_eq!(b.tick(&img, 1, Driver::Pace), None);
    assert_eq!(b.tick(&img, 7, Driver::Pace), None);
    b.reset();
    assert_eq!(b.tick(&img, 1, Driver::Pace), Some(first));
    for t in 2..=4 {
        assert_eq!(b.tick(&img, t, Driver::Pace), Some(Action::default()));
    }
    assert_eq!(b.tick(&img, 5, Driver::Pace), None);
}
#[test]
fn timer_control_has_no_yaw_and_honors_freeze() {
    let mut r = Trial::new(Config {
        mode: Driver::Periodic,
        ..Config::default()
    });
    for _ in 0..36 {
        r.step();
        assert_eq!(r.action.yaw, 0.);
    }
    assert!(r.jumps > 0);
    r.freeze();
    r.step();
    assert_eq!(r.status, Status::Interrupted);
    assert_eq!(r.action, Action::default());
}

#[test]
fn second_network_only_handles_recent_sparsity() {
    let cfg = Config::default();
    assert_eq!(cfg.mode, Driver::Stride);
    let full = execute(cfg);
    assert_eq!(full.refinements, 0);
    for rate in [Rate::Mixed, Rate::Drop, Rate::Half, Rate::Quarter] {
        let t = execute(Config { rate, ..cfg });
        assert!(t.refinements > 0 && t.refinements < t.actions);
        assert_eq!(t.equal_actions, 0);
        match rate {
            Rate::Mixed | Rate::Drop => {
                assert_eq!((t.finish, t.world.hits, t.actions), (133, 0, 69))
            }
            Rate::Half => assert_eq!((t.finish, t.world.hits, t.actions), (136, 0, 68)),
            Rate::Quarter => assert_eq!((t.finish, t.world.gate, t.actions), (0, 2, 40)),
            _ => unreachable!(),
        }
        let prior = execute(Config {
            mode: Driver::Pace,
            rate,
            ..cfg
        });
        assert_eq!(prior.refinements, 0);
    }
}

#[test]
fn missing_frames_during_sparse_drive_cannot_extend_input() {
    for rate in [Rate::Mixed, Rate::Half, Rate::Quarter] {
        let mut t = Trial::new(Config {
            rate,
            ..Config::default()
        });
        for _ in 0..45 {
            t.step();
        }
        assert!(t.refinements > 0);
        let done = t.refinements;
        t.freeze();
        for _ in 0..6 {
            t.step();
            assert_eq!(t.action, Action::default());
            assert_eq!(t.refinements, done);
        }
        assert_eq!(t.status, Status::Interrupted);
        assert!(t.stop <= 49);
    }
}
