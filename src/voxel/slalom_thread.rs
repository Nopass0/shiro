//! 20 Hz controller for our private race. No desktop handles, input or sound.
//! A stalled painter misses pictures, not control ticks. The UI never waits
//! for inference. A new race always gets a new mailbox and cancellation token.
use super::{Arena, Decision, Driver, Track};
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

const PERIOD: Duration = Duration::from_millis(50);
type Target = (u64, Option<usize>, bool);

struct Snapshot {
    target: Target,
    course: Track,
    driver: Driver,
    latest: Decision,
    estimate: Option<f32>,
    jump_note: Option<(u32, u8)>,
    seen: u32,
    together: u32,
    turns: u32,
    latency: f32,
    peak: f32,
    flash_until: u32,
    cue_until: u32,
}

#[derive(Default)]
struct Exchange {
    order: Option<Target>,
    last: Option<Box<Snapshot>>,
    pixels: Vec<u8>,
    dirty: bool,
    event: Option<String>,
    #[cfg(test)]
    samples: Vec<[f32; 4]>,
    #[cfg(test)]
    optical: Vec<[f32; 12]>,
}

pub(super) struct Lane {
    mailbox: Arc<Mutex<Exchange>>,
    cancel: Arc<AtomicBool>,
    revision: u64,
    generation: u64,
    handle: JoinHandle<()>,
}

impl Drop for Lane {
    fn drop(&mut self) {
        self.cancel.store(true, Release);
        self.handle.thread().unpark();
    }
}

impl Arena {
    pub(in crate::voxel) fn set_guard(&mut self, guard: &Arc<AtomicU64>) {
        if !Arc::ptr_eq(guard, &self.guard) {
            if self.lane.is_some() {
                self.pause();
            }
            self.guard = guard.clone();
        }
    }

    // Cloned once on launch. The egui texture, window and thread handle stay
    // with the owner. The immutable panorama is shared via Arc.
    fn worker_copy(&self) -> Box<Self> {
        Box::new(Self {
            lane: None,
            parallel: false,
            guard: self.guard.clone(),
            active: self.active,
            epoch: self.epoch,
            event: None,
            course: self.course.clone(),
            hard: self.hard,
            wind: self.wind,
            auto: true,
            network: self.network.clone(),
            delayed: self.delayed.clone(),
            sparse: self.sparse.clone(),
            economy: self.economy,
            optics: self.optics,
            calibration: self.calibration.clone(),
            estimate: self.estimate,
            jump_timer: self.jump_timer.clone(),
            jump_note: self.jump_note,
            cadence: self.cadence.clone(),
            clock: self.clock.clone(),
            seen: self.seen,
            first: self.first,
            alternate: self.alternate,
            next_goal: self.next_goal,
            pending: self.pending.clone(),
            delay: self.delay,
            compensate: self.compensate,
            driver: self.driver.clone(),
            frame: self.frame.clone(),
            dirty: false,
            texture: None,
            prev: None,
            rest: 0.,
            keys: [false; 8],
            jump: false,
            mouse: [0.; 2],
            latest: self.latest,
            together: self.together,
            turns: self.turns,
            latency: self.latency,
            peak: self.peak,
            flash_until: self.flash_until,
            cue_until: self.cue_until,
            began: self.began,
            #[cfg(test)]
            last_tick: self.last_tick,
            #[cfg(test)]
            clock_samples: self.clock_samples.as_ref().map(|_| Vec::with_capacity(1)),
            #[cfg(test)]
            optical_samples: self.optical_samples.as_ref().map(|_| Vec::with_capacity(1)),
        })
    }

    fn snapshot(&self, revision: u64) -> Box<Snapshot> {
        Box::new(Snapshot {
            target: (revision, self.next_goal, self.alternate),
            course: self.course.clone(),
            driver: self.driver.clone(),
            latest: self.latest,
            estimate: self.estimate,
            jump_note: self.jump_note,
            seen: self.seen,
            together: self.together,
            turns: self.turns,
            latency: self.latency,
            peak: self.peak,
            flash_until: self.flash_until,
            cue_until: self.cue_until,
        })
    }

    fn publish(&mut self, exchange: &Mutex<Exchange>, revision: u64) {
        let state = self.snapshot(revision);
        let mut mail = exchange.lock().unwrap_or_else(|e| e.into_inner());
        mail.last = Some(state);
        if self.dirty {
            mail.pixels.copy_from_slice(&self.frame.rgb);
            mail.dirty = true;
            self.dirty = false;
        }
        if self.event.is_some() {
            mail.event = self.event.take();
        }
        #[cfg(test)]
        if let Some(tape) = &mut self.clock_samples {
            mail.samples.append(tape);
        }
        #[cfg(test)]
        if let Some(tape) = &mut self.optical_samples {
            mail.optical.append(tape);
        }
    }

    pub(super) fn send_goal(&mut self) {
        let Some(lane) = self.lane.as_mut() else {
            return;
        };
        lane.revision = lane.revision.wrapping_add(1);
        let mut mail = lane.mailbox.lock().unwrap_or_else(|e| e.into_inner());
        mail.order = Some((lane.revision, self.next_goal, self.alternate));
    }

    pub(in crate::voxel) fn receive(&mut self) {
        let Some(lane) = self.lane.as_ref() else {
            return;
        };
        let ended = lane.handle.is_finished() || lane.generation != self.guard.load(Acquire);
        let mut mail = lane.mailbox.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = mail.last.take() {
            self.course = p.course;
            self.driver = p.driver;
            self.latest = p.latest;
            self.estimate = p.estimate;
            self.jump_note = p.jump_note;
            self.seen = p.seen;
            self.together = p.together;
            self.turns = p.turns;
            self.latency = p.latency;
            self.peak = p.peak;
            self.flash_until = p.flash_until;
            self.cue_until = p.cue_until;
            // Ignore acknowledgements that predate the latest UI command.
            if lane.revision == p.target.0 {
                self.next_goal = p.target.1;
                self.alternate = p.target.2;
            }
            if mail.dirty {
                std::mem::swap(&mut self.frame.rgb, &mut mail.pixels);
                self.dirty = true;
                mail.dirty = false;
            }
            if mail.event.is_some() {
                self.event = mail.event.take();
            }
            #[cfg(test)]
            if let Some(all) = &mut self.clock_samples {
                all.append(&mut mail.samples);
            }
            #[cfg(test)]
            if let Some(all) = &mut self.optical_samples {
                all.append(&mut mail.optical);
            }
        }
        drop(mail);
        if ended || self.course.state != super::State::Running {
            self.lane = None;
            self.active = false;
            self.prev = None;
            self.rest = 0.;
            self.reset_inputs();
            self.flash_until = 0;
            if self.course.state == super::State::Running {
                self.event = None;
            }
        }
    }

    pub(super) fn halt_worker(&mut self) {
        if let Some(lane) = self.lane.as_ref() {
            lane.cancel.store(true, Release);
            self.receive();
            self.lane = None;
        }
    }
}

impl Lane {
    pub(super) fn start(owner: &Arena) -> Option<Self> {
        let generation = owner.guard.load(Acquire);
        let mailbox = Arc::new(Mutex::new(Exchange {
            pixels: vec![0; owner.frame.rgb.len()],
            ..Default::default()
        }));
        let cancel = Arc::new(AtomicBool::new(false));
        let (token, data) = (cancel.clone(), mailbox.clone());
        let mut a = owner.worker_copy();
        let handle = thread::Builder::new()
            .name("shiro-slalom".into())
            .spawn(move || {
                let mut due = Instant::now() + PERIOD;
                let mut revision = 0;
                while a.active && !token.load(Acquire) && generation == a.guard.load(Acquire) {
                    let now = Instant::now();
                    if now < due {
                        thread::park_timeout(due - now);
                        continue;
                    }
                    if let Some((n, goal, alternate)) =
                        data.lock().unwrap_or_else(|e| e.into_inner()).order.take()
                    {
                        revision = n;
                        a.next_goal = goal;
                        a.alternate = alternate;
                    }
                    a.step();
                    if token.load(Acquire) || generation != a.guard.load(Acquire) {
                        break;
                    }
                    a.publish(&data, revision);
                    // Don't replay an unbounded backlog after suspension.
                    due += PERIOD;
                    if due <= Instant::now() {
                        due = Instant::now() + PERIOD;
                    }
                }
            })
            .ok()?;
        Some(Self {
            mailbox,
            cancel,
            revision: 0,
            generation,
            handle,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_lane(a: &Arena) -> Lane {
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let handle = thread::spawn(move || {
            while !stop.load(Acquire) {
                thread::park();
            }
        });
        Lane {
            mailbox: Arc::new(Mutex::new(Exchange {
                pixels: vec![0; a.frame.rgb.len()],
                ..Default::default()
            })),
            revision: 0,
            generation: a.guard.load(Acquire),
            handle,
            cancel,
        }
    }

    #[test]
    fn collapse_frames_keep_unacknowledged_order_and_last_event() {
        let mut a = Arena::new(777100);
        a.begin(true);
        a.clock_samples = Some(vec![]);
        let mut worker = a.worker_copy();
        a.lane = Some(fake_lane(&a));
        let channel = a.lane.as_ref().unwrap().mailbox.clone();
        worker.step();
        worker.frame.rgb[33] = 234;
        worker.event = Some("Половина".into());
        worker.publish(&channel, 0);
        a.queue_goal(1);
        a.queue_goal(0);
        {
            let mut msg = channel.lock().unwrap();
            assert_eq!(msg.order.take(), Some((2, Some(0), false)));
        }
        worker.step();
        worker.dirty = false;
        worker.publish(&channel, 0);
        a.receive();
        // A cached-picture step cannot lose the previous dirty frame.
        assert_eq!(a.frame.rgb[33], 234);
        assert_eq!(a.event.take().as_deref(), Some("Половина"));
        assert_eq!(a.clock_samples.as_ref().unwrap().len(), 2);
        assert_eq!(a.course.ticks, 2);
        assert_eq!(a.next_goal, Some(0));
        worker.publish(&channel, 2);
        a.receive();
        assert_eq!(a.next_goal, None);
        assert!(a.event.is_none());
        a.pause();
        assert!(a.lane.is_none());
        assert_eq!(a.latest, Decision::default());
        worker.step();
        worker.publish(&channel, 2);
        a.receive();
        assert_eq!(a.course.ticks, 2);
    }

    #[test]
    fn calibration_survives_publication_without_sharing_mutable_history() {
        let mut a = Arena::new(1371911);
        a.economy = true;
        a.delay = 2;
        a.optics.adapt = true;
        a.optics.retime = true;
        a.begin(true);
        a.step();
        let mut w = a.worker_copy();
        assert!(w.optics.adapt && w.calibration.is_some());
        assert!(w.optics.retime && w.jump_timer.is_some());
        w.step();
        assert_ne!(a.context(), w.context());
        let captured = w.estimate;
        assert!(captured.is_some());
        a.estimate = None;
        a.lane = Some(fake_lane(&a));
        let channel = a.lane.as_ref().unwrap().mailbox.clone();
        w.jump_note = Some((1, 4));
        w.publish(&channel, 0);
        a.receive();
        assert_eq!(a.estimate, captured);
        assert_eq!(a.jump_note, w.jump_note);
        assert_eq!(a.context(), w.context());
        assert_eq!(a.latest, w.latest);
        a.pause();
        assert!(a.calibration.is_none() && a.lane.is_none());
        assert!(a.jump_timer.is_none() && a.jump_note.is_none());
        assert!(w.jump_timer.is_some() && w.calibration.is_some());
        a.begin(true);
        assert_eq!(a.estimate, None);
    }

    #[test]
    fn threaded_controls_match_for_all_input_delays() {
        let mut a = Arena::new(777100);
        for economy in [false, true] {
            for delay in 0..=2 {
                a.restart(777100, delay & 1);
                a.test_options(delay, economy);
                a.begin(true);
                a.step();
                let mut w = a.worker_copy();
                for _ in 0..3 {
                    a.step();
                    w.step();
                    assert_eq!(a.latest, w.latest);
                    assert_eq!(a.context(), w.context());
                    assert_eq!(a.driver.out, w.driver.out);
                    assert_eq!(a.frame.rgb, w.frame.rgb);
                }
            }
        }
    }

    #[test]
    fn guard_revokes_motion_while_ui_is_idle() {
        let mut a = Arena::new(777100);
        a.begin(true);
        a.economy = true;
        a.clock_samples = Some(vec![]);
        a.lane = Some(Lane::start(&a).unwrap());
        let lane = a.lane.as_ref().unwrap();
        let until = Instant::now() + Duration::from_secs(8);
        loop {
            let n = lane.mailbox.lock().unwrap().samples.len();
            if n >= 3 {
                break;
            }
            assert!(Instant::now() < until, "no independent progress");
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(a.course.ticks, 0);
        a.guard.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        while !lane.handle.is_finished() {
            assert!(Instant::now() < until, "stop generation was ignored");
            thread::sleep(Duration::from_millis(10));
        }
        a.receive();
        assert!(!a.active);
        assert!(a.course.ticks >= 3);
        assert_eq!(a.course.ticks as usize, a.clock_samples.unwrap().len());
        assert_eq!(a.latest, Decision::default());
        assert!(a.lane.is_none());
    }
}
