//! The synthesiser, input monitor and output callback run independently.
//! One output stream consumes a bounded PCM ring. The microphone consumes
//! a second, lossy ring for echo estimation. Desktop capture reads only
//! the activity flag. Writers of speech (IPC, presets, UI cancel) serialize
//! with each other, never with either real-time callback.
use super::*;
use std::sync::atomic::{AtomicI16, Ordering::Relaxed};

const META: u32 = 16;
const MASK: u64 = (1 << META) - 1;
pub(super) const ECHO_WINDOW: usize = 4 * BLOCK;
const ECHO: usize = ECHO_WINDOW * 2;

#[derive(Default)]
pub(super) struct Writer {
    token: u64,
}

pub(super) struct Playback {
    writer: Mutex<Writer>,
    cells: Box<[AtomicI16]>,
    // The sample index, reserve in samples and rate are committed together.
    // The 48-bit sample counter lasts for over 371 years at 24 kHz.
    end: AtomicU64,
    lead_at: AtomicU64,
    // Only the output callback advances read. A cancel moves the lower bound
    // instead of writing to read, even if output is busy with the old turn.
    read: AtomicU64,
    cutoff: AtomicU64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    pub first: u64,
    pub last: u64,
    pub hold: usize,
    pub hz: usize,
}

impl Span {
    pub fn len(&self) -> usize {
        self.last.saturating_sub(self.first) as usize
    }
}

fn cells(n: usize) -> Box<[AtomicI16]> {
    (0..n).map(|_| AtomicI16::new(0)).collect()
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            writer: Mutex::default(),
            cells: cells(MAX_AUDIO),
            end: AtomicU64::new(0),
            lead_at: AtomicU64::new(0),
            read: AtomicU64::new(0),
            cutoff: AtomicU64::new(0),
        }
    }
}

impl Playback {
    pub fn reset(&self, token: u64) {
        let mut w = self.writer.lock().unwrap();
        let end = self.end.load(Acquire) >> META;
        self.cutoff.store(end, Release);
        w.token = token;
    }

    pub fn finish(&self, token: u64) {
        let w = self.writer.lock().unwrap();
        if w.token == token {
            self.end.fetch_and(!MASK | 1, AcqRel);
        }
    }

    pub fn span(&self) -> Span {
        // A new turn publishes its cutoff before its first end. Sampling
        // end first prevents a mix of old start and newly published end.
        let end = self.end.load(Acquire);
        let first = self.cutoff.load(Acquire).max(self.read.load(Acquire));
        let last = end >> META;
        Span {
            first,
            last,
            hz: if end & 1 != 0 { 24_000 } else { RATE },
            hold: if last <= first || first != self.lead_at.load(Relaxed) {
                0
            } else {
                ((end & MASK) >> 1) as usize
            },
        }
    }

    pub fn write(
        &self,
        token: u64,
        hz: usize,
        wait_ms: usize,
        data: impl ExactSizeIterator<Item = i16>,
    ) -> bool {
        let w = self.writer.lock().unwrap();
        if w.token != token || data.len() == 0 {
            return true;
        }
        let s = self.span();
        if !matches!(hz, RATE | 24_000)
            || (s.len() > 0 && s.hz != hz)
            || data.len() > (hz * 90).saturating_sub(s.len())
        {
            return false;
        }
        let hold = if s.len() == 0 {
            self.lead_at.store(s.last, Relaxed);
            wait_ms.min(MAX_RESERVE_MS) * hz / 1000
        } else {
            s.hold.saturating_sub(data.len())
        };
        let end = s.last + data.len() as u64;
        let start = s.last as usize % self.cells.len();
        let (a, b) = self.cells.split_at(start);
        for (cell, value) in b.iter().chain(a).zip(data) {
            cell.store(value, Relaxed);
        }
        self.end.store(
            (end << META) | ((hold as u64) << 1) | u64::from(hz == 24_000),
            Release,
        );
        true
    }

    #[inline]
    pub fn at(&self, index: u64) -> i16 {
        self.cells[index as usize % MAX_AUDIO].load(Relaxed)
    }

    pub fn commit(&self, first: u64, next: u64) -> bool {
        self.read.store(next, Release);
        self.cutoff.load(Acquire) <= first
    }
}

#[derive(Default)]
pub(super) struct Reference {
    cursor: AtomicU64,
    read: AtomicU64,
    pcm: EchoCells,
    pub active: AtomicBool,
}
struct EchoCells(Box<[AtomicI16]>);
impl Default for EchoCells {
    fn default() -> Self {
        Self(cells(ECHO))
    }
}
impl Reference {
    pub fn publish(&self, reference: &mut VecDeque<i16>, active: bool) {
        let mut pos = self.cursor.load(Relaxed);
        for x in reference.drain(..) {
            self.pcm.0[pos as usize % ECHO].store(x, Relaxed);
            pos += 1;
        }
        self.active.store(active, Release);
        self.cursor.store(pos, Release);
    }

    pub fn take(&self, bytes: &mut [i16; BLOCK]) -> bool {
        let last = self.cursor.load(Acquire);
        // A 50 ms output burst publishes 800 source samples. The mic consumes
        // 512 at a time. A correct clock can therefore have 1311 samples
        // pending. Allow 128 ms, bound drift, and keep a second window so
        // the next playback callback cannot overwrite unread samples.
        let first = self
            .read
            .load(Relaxed)
            .max(last.saturating_sub(ECHO_WINDOW as u64));
        let count = (last.saturating_sub(first) as usize).min(BLOCK);
        for (i, x) in bytes.iter_mut().take(count).enumerate() {
            *x = self.pcm.0[(first as usize + i) % ECHO].load(Relaxed);
        }
        bytes[count..].fill(0);
        self.read.store(first + count as u64, Relaxed);
        if self.cursor.load(Acquire).saturating_sub(first) > ECHO as u64 {
            bytes.fill(0);
        }
        self.active.load(Acquire) || bytes.iter().any(|&x| x != 0)
    }
}
