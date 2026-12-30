//! Low-rate retry adapter. Each live run has its own observation state.
//! Reuses the frozen RGB controller and its normal lateral filter verbatim.
#[path = "control.rs"]
mod base;
use crate::{
    brain::Action,
    lesson::{Plan, Trace, FIRST},
    steer::{Policy, Steering},
    trial::Mode,
    world::{JUMP, LEFT, RIGHT},
};

pub struct Eye {
    original: base::Eye,
    pub policy: Policy,
    pub lateral: Steering,
    pub plan: Plan,
    pub history: Trace,
    pub postponed: u16,
    pub skipped: u16,
    last: u16,
    gaps: u16,
    first: u16,
}
impl Eye {
    pub fn new() -> Self {
        Self {
            original: base::Eye::new(),
            policy: Policy::Original,
            lateral: Steering::new(include_bytes!("../../../models/motion/coast.bin")).unwrap(),
            plan: Plan::Normal,
            history: Trace::default(),
            postponed: 0,
            skipped: 0,
            first: 0,
            last: 0,
            gaps: 0,
        }
    }
    pub fn see(&mut self, rgb: &[u8], tick: u16, mode: Mode) -> Option<Action> {
        let a = self.original.see(rgb, tick, mode)?;
        if mode != Mode::Learn || a.keys == 0 {
            return Some(a);
        }
        let count = self.lateral.proposals;
        let mut b = self.lateral.refine(rgb, tick, a, self.policy);
        if self.policy != Policy::Coast {
            return Some(b);
        }
        let gap = tick - self.last;
        self.last = tick;
        self.gaps = if gap == 4 { self.gaps + 1 } else { 0 };
        if self.plan == Plan::Normal {
            self.history.add(rgb, tick, a, b);
            return Some(b);
        }
        if self.gaps >= 2 && tick >= FIRST {
            if self.first == 0 && tick <= FIRST + 4 {
                self.first = tick
            }
            if self.first != 0 {
                if let Some((delay, side)) = self.plan.timing() {
                    if tick < self.first + 4 * delay && b.keys & JUMP != 0 {
                        b.keys &= !JUMP;
                        self.postponed += 1;
                    }
                    if tick >= side
                        && self.lateral.proposals > count
                        && b.keys & (LEFT | RIGHT) != 0
                    {
                        b.keys &= !(LEFT | RIGHT);
                        self.skipped += 1;
                    }
                }
            }
        }
        assert_eq!(a.keys & b.keys, b.keys);
        assert_eq!((a.yaw, a.pitch), (b.yaw, b.pitch));
        Some(b)
    }
}
