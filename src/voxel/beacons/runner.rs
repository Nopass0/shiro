//! Fixed-step scheduler. No egui, audio, disk I/O, input injection or OS
//! polling on the motor thread. One command slot and one picture suffice.
use shiro_chase::{
    relay::{Config, Series, Status},
    scene::N,
    trial::State,
};
use std::{
    sync::{
        atomic::{
            AtomicBool, AtomicU64,
            Ordering::{Acquire, Release},
        },
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const STEP: Duration = Duration::from_millis(50);
const LATE: Duration = Duration::from_millis(350);

// Windows's unparkable timeout used to add 13–14 ms of p95 interval
// deviation here. Sleep has no spin loop. Dropping the runner never joins
// it, and the stop generation is checked before computing or publishing.
#[cfg(windows)]
fn use_sleep() -> bool {
    #[cfg(test)]
    if std::env::var("SHIRO_LAB_PLAYBACK").as_deref() == Ok("1") {
        return !matches!(
            std::env::var("SHIRO_BEACON_PROBE").as_deref(),
            Ok("plain" | "priority")
        );
    }
    true
}

struct Exchange {
    order: Option<(u64, u8)>,
    last: Status,
    rgb: Vec<u8>,
    timeout: bool,
    #[cfg(test)]
    samples: Vec<(Instant, Status, f64)>,
}

pub(super) struct Runner {
    serial: u64,
    generation: u64,
    mailbox: Arc<Mutex<Exchange>>,
    cancel: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.cancel.store(true, Release);
        self.handle.thread().unpark();
    }
}

impl Runner {
    pub fn launch(cfg: Config, stop: Arc<AtomicU64>) -> Option<Self> {
        let generation = stop.load(Acquire);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut game = Series::new(cfg);
        let mailbox = Arc::new(Mutex::new(Exchange {
            order: None,
            last: game.status(),
            rgb: game.pixels().to_vec(),
            timeout: false,
            #[cfg(test)]
            samples: Vec::new(),
        }));
        let shared = mailbox.clone();
        let quitting = cancel.clone();
        let handle = thread::Builder::new()
            .name("shiro-beacons".into())
            .spawn(move || {
                #[cfg(windows)]
                let sleep = use_sleep();
                let cancelled = || quitting.load(Acquire) || stop.load(Acquire) != generation;
                let (sight, motor) = shiro_chase::weights();
                let mut due = Instant::now();
                loop {
                    if cancelled() {
                        return;
                    }
                    let now = Instant::now();
                    if now < due {
                        // No command or step is carried over across a stop.
                        #[cfg(windows)]
                        if sleep {
                            thread::sleep(due - now);
                            continue;
                        }
                        thread::park_timeout(due - now);
                        continue;
                    }
                    if now.duration_since(due) > LATE {
                        shared.lock().unwrap().timeout = true;
                        return;
                    }
                    let order = shared.lock().unwrap().order.take();
                    if let Some((id, target)) = order {
                        game.request(id, target);
                    }
                    if cancelled() {
                        return;
                    }
                    let state = game.tick(&sight, &motor);
                    let ready = Instant::now();
                    let mut slot = shared.lock().unwrap();
                    if cancelled() {
                        return;
                    }
                    if ready.duration_since(now) > LATE {
                        slot.timeout = true;
                        return;
                    }
                    slot.last = state;
                    if state.fresh {
                        slot.rgb.copy_from_slice(game.pixels());
                    }
                    #[cfg(test)]
                    slot.samples.push((
                        ready,
                        state,
                        ready.duration_since(now).as_secs_f64() * 1e6,
                    ));
                    drop(slot);
                    if state.state != State::Active {
                        return;
                    }
                    // Never play a backlog of key pulses after a stall.
                    due += STEP;
                    if due <= ready {
                        due = ready + STEP;
                    }
                }
            })
            .ok()?;
        Some(Self {
            serial: 0,
            generation,
            mailbox,
            cancel,
            handle,
        })
    }

    pub fn current(&self, guard: &AtomicU64) -> bool {
        !self.cancel.load(Acquire) && self.generation == guard.load(Acquire)
    }

    pub fn order(&mut self, guard: &AtomicU64, goal: u8) -> Option<u64> {
        if goal as usize >= shiro_chase::scene::K || !self.current(guard) {
            return None;
        }
        let mut slot = self.mailbox.lock().ok()?;
        if slot.last.state != State::Active
            || slot.timeout
            || self.handle.is_finished()
            || !self.current(guard)
        {
            return None;
        }
        self.serial += 1;
        slot.order = Some((self.serial, goal));
        Some(self.serial)
    }

    pub fn read(&self, prev: u32, rgb: &mut Vec<u8>) -> Option<Status> {
        let mut slot = self.mailbox.lock().ok()?;
        if slot.timeout || (slot.last.state == State::Active && self.handle.is_finished()) {
            return None;
        }
        if slot.last.frame != prev {
            debug_assert_eq!(rgb.len(), N);
            std::mem::swap(rgb, &mut slot.rgb);
        }
        Some(slot.last)
    }

    #[cfg(test)]
    pub fn drain(&self, dest: &mut Vec<(Instant, Status, f64)>) {
        if let Ok(mut state) = self.mailbox.lock() {
            dest.append(&mut state.samples);
        }
    }
}
