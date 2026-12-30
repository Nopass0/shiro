//! Guard in the window loop. It runs every simulated tick, including ticks
//! where a camera callback does not arrive. Does not extrapolate user input.
use crate::trial::{Status, Trial};

#[derive(Default)]
pub struct Deadline {
    last_change: u16,
}

impl Deadline {
    pub fn advance(&mut self, run: &mut Trial) {
        if run.status != Status::Running {
            return;
        }
        run.step();
        if run.changed {
            self.last_change = run.tick;
        } else if run.status == Status::Running && run.tick.saturating_sub(self.last_change) >= 4 {
            // An absent callback can leave Brain::tick uncalled for this
            // deadline. The original actuator still resets its own state.
            run.cancel();
            run.status = Status::Interrupted;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trial::{Config, Exercise, Loss, Rate};

    fn run(rate: Rate) -> Trial {
        let mut r = Trial::new(Config {
            rate,
            ..Config::default()
        });
        r.configure(Exercise {
            loss: Loss::After,
            gate: 0,
            verify: true,
        });
        r
    }

    #[test]
    fn pending_retry_aborts_on_fourth_tick_even_without_callback() {
        let mut r = run(Rate::Drop);
        let mut clock = Deadline::default();
        for _ in 1..=40 {
            clock.advance(&mut r);
        }
        assert_eq!(r.evidence.monitor.alarm, 39);
        assert_eq!(r.evidence.monitor.backing, 1);
        assert!(r.changed);
        r.freeze();
        for i in 41..=44 {
            clock.advance(&mut r);
            assert_eq!(r.tick, i);
            assert_eq!(r.action, Default::default());
            assert_eq!(r.evidence.monitor.retry, 0);
            assert_eq!(r.status == Status::Running, i < 44);
        }
        assert!(r.dropped);
        assert_eq!((r.stop, r.status), (44, Status::Interrupted));
        for _ in 0..8 {
            clock.advance(&mut r);
        }
        assert_eq!(r.tick, 44);
    }

    #[test]
    fn no_takeover_when_frame_arrives_just_in_time() {
        let mut r = run(Rate::Quarter);
        let mut clock = Deadline::default();
        for t in 1..160 {
            clock.advance(&mut r);
            assert_eq!(r.status, Status::Running);
            assert_eq!(r.changed, (t - 1) % 4 == 0);
        }
    }

    #[test]
    fn no_retained_command_and_reset_discards_expiry() {
        for rate in [
            Rate::Full,
            Rate::Half,
            Rate::Drop,
            Rate::Mixed,
            Rate::Quarter,
        ] {
            let mut r = run(rate);
            let mut clock = Deadline::default();
            for _ in 1..=33 {
                clock.advance(&mut r);
            }
            let limit = clock.last_change + 4;
            r.freeze();
            while r.status == Status::Running {
                clock.advance(&mut r);
                assert_eq!(r.action, Default::default());
            }
            assert_eq!(r.stop, limit);
            let mut next = run(rate);
            clock.advance(&mut next);
            assert_eq!(clock.last_change, 1);
            assert_eq!(next.stop, 0);
        }
    }
}
