//! Present one improvement, one regression and one disconnect on fixed courses.
//! Scenarios are only selected by the UI, outside the control boundary.
use crate::steer::Policy;
use crate::trial::{Config, Mode, Rate, Trial};
use crate::world::{FWD, JUMP, RIGHT, RUN};
use std::io;

pub fn example(stage: usize) -> Config {
    let (seed, rate) = match stage {
        0 => (3_571_784, Rate::Quarter),
        1 => (3_571_799, Rate::Quarter),
        _ => (3_571_784, Rate::Fault),
    };
    Config {
        seed,
        rate,
        rolling: false,
    }
}
pub fn pair(cfg: Config, comparison: Mode) -> [Trial; 2] {
    let mut left = Trial::new(cfg, Mode::Learn);
    let mut right = Trial::new(cfg, Mode::Learn);
    left.controller.policy = if comparison == Mode::Pace {
        Policy::Original
    } else {
        Policy::Straight
    };
    right.controller.policy = Policy::Coast;
    [left, right]
}
pub fn first(baseline: Mode) -> &'static str {
    if baseline == Mode::Pace {
        "01   Призма 1.0"
    } else {
        "01   Все A/D сняты при 5 Гц"
    }
}
pub fn second() -> &'static str {
    "02   Выбор бокового шага"
}

pub fn matches(stage: usize, left: &Trial, right: &Trial) -> bool {
    match stage {
        0 => {
            left.finish == 0
                && left.gates == 2
                && right.finish == 153
                && right.gates == 3
                && right.world.joint == 10
                && right.controller.lateral.vetoes == 14
                && right.controller.lateral.proposals == 21
        }
        1 => left.finish == 154 && right.finish == 0 && right.gates == 2,
        2 => [left, right].iter().all(|t| {
            t.stop == 60
                && t.tick == 76
                && !t.walking
                && t.action.keys == 0
                && t.controller.lateral.vetoes == 0
        }),
        _ => false,
    }
}
pub fn check_suppressed(pair: &[Trial; 2]) -> io::Result<()> {
    let left = &pair[0];
    let right = &pair[1];
    if left.tick == 9
        && left.action.keys == FWD | RUN | RIGHT | JUMP
        && right.action.keys == FWD | RUN | JUMP
        && left.action.yaw == right.action.yaw
        && left.camera == right.camera
        && right.controller.lateral.vetoes == 1
    {
        return Ok(());
    }
    Err(io::Error::other("First lateral veto mismatch"))
}
pub fn check_jump(pair: &[Trial; 2]) -> io::Result<()> {
    let right = &pair[1];
    if right.tick == 33
        && right.action.keys == FWD | RUN | RIGHT | JUMP
        && right.action.yaw >= 0.75
        && !right.body.support
    {
        return Ok(());
    }
    Err(io::Error::other("Simultaneous key and turn mismatch"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn check_three_routes() {
        for stage in 0..3 {
            let mut lanes = pair(example(stage), Mode::Pace);
            while lanes.iter().any(|m| !m.stopped) {
                for m in &mut lanes {
                    m.step(false);
                }
                if stage == 0 && lanes[1].tick == 9 {
                    check_suppressed(&lanes).unwrap();
                }
                if stage == 0 && lanes[1].tick == 33 {
                    check_jump(&lanes).unwrap();
                }
            }
            assert!(matches(stage, &lanes[0], &lanes[1]));
        }
    }
    #[test]
    fn change_comparison() {
        let mut lanes = pair(example(0), Mode::Press);
        while lanes.iter().any(|m| !m.stopped) {
            for m in &mut lanes {
                m.step(false);
            }
        }
        assert!(matches(0, &lanes[0], &lanes[1]));
        let left = &lanes[0].controller.lateral;
        assert_eq!((left.proposals, left.vetoes), (20, 20));
    }
}
