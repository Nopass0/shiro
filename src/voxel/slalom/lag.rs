//! Delay compensation for the local simulator. Uses past requests and
//! visible model predictions only. No positions, teacher or future pixels.
use super::super::motion::Decision;

/// Fixed and known actuator delay, in physics ticks. At most two pending
/// commands, independent of episode length. The queue is never serialized.
#[derive(Clone, Default)]
pub struct Pending {
    buffer: [Decision; 2],
}

impl Pending {
    pub fn planned(&self, delay: usize) -> &[Decision] {
        &self.buffer[..delay]
    }
    pub fn push(&mut self, action: Decision, delay: usize) -> Decision {
        assert!(delay <= 2);
        if delay == 0 {
            return action;
        }
        let backlog = &mut self.buffer[..delay];
        let now = backlog[0];
        backlog.rotate_left(1);
        backlog[delay - 1] = action;
        now
    }
}
