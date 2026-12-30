//! Sealed base proposal followed by a veto over lateral movement only.
#[path = "control.rs"]
mod original;
use crate::brain::Action;
use crate::steer::{Policy, Steering};
use crate::trial::Mode;
pub struct Eye {
    base: original::Eye,
    pub policy: Policy,
    pub lateral: Steering,
}
impl Eye {
    pub fn new() -> Self {
        Self {
            base: original::Eye::new(),
            policy: Policy::Original,
            lateral: Steering::new(include_bytes!("../../../models/motion/coast.bin"))
                .expect("embedded coast"),
        }
    }
    pub fn see(&mut self, rgb: &[u8], tick: u16, mode: Mode) -> Option<Action> {
        let a = self.base.see(rgb, tick, mode)?;
        if mode != Mode::Learn || a == Action::default() {
            return Some(a);
        }
        let next = self.lateral.refine(rgb, tick, a, self.policy);
        #[cfg(prism_bench)]
        if self.policy == Policy::Joint {
            return Some(next);
        }
        {
            use crate::world::{LEFT, RIGHT};
            assert_eq!(next.pitch, a.pitch);
            assert_eq!(next.yaw, a.yaw);
            assert_eq!(next.keys & !(LEFT | RIGHT), a.keys & !(LEFT | RIGHT));
            assert_eq!(next.keys & !a.keys, 0);
        }
        Some(next)
    }
}
