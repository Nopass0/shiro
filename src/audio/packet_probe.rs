//! Tests only. No extra timestamp, mutex or scheduling change in release builds.
use std::{
    sync::{
        atomic::{AtomicBool, AtomicI32, Ordering::Relaxed},
        Mutex,
    },
    time::Instant,
};

#[derive(Default)]
pub(super) struct Trace {
    pub(super) enabled: AtomicBool,
    pub(super) priority: AtomicI32,
    pub(super) rows: Mutex<Vec<[u64; 3]>>,
}

impl Trace {
    pub(super) fn stamp(&self, desktop: bool) -> Option<Instant> {
        (!desktop && self.enabled.load(Relaxed)).then(Instant::now)
    }

    pub(super) fn begin(&self) {
        #[cfg(windows)]
        if self.enabled.load(Relaxed) {
            use windows::Win32::System::Threading::{
                GetCurrentThread, GetThreadPriority, SetThreadPriority,
                THREAD_PRIORITY_ABOVE_NORMAL,
            };
            // The pseudo-handle belongs exclusively to this short packet
            // forwarder thread. No application or process priority changes.
            unsafe {
                let current = GetCurrentThread();
                if matches!(
                    std::env::var("SHIRO_BEACON_PROBE").as_deref(),
                    Ok("priority" | "both")
                ) {
                    let _ = SetThreadPriority(current, THREAD_PRIORITY_ABOVE_NORMAL);
                }
                self.priority.store(GetThreadPriority(current), Relaxed);
            }
        }
    }

    pub(super) fn save(&self, sequence: u64, queued: Instant, received: Instant) {
        let delay = received.duration_since(queued).as_micros() as u64;
        let spent = received.elapsed().as_micros() as u64;
        let mut rows = self.rows.lock().unwrap();
        if rows.len() < 600 {
            rows.push([sequence, delay, spent]);
        }
    }
}
