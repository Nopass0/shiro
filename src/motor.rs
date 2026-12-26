//! Drag timing for verified ShiroBlocks gestures only. No system input.
//! The caller supplies the commanded duration and a verified outcome. Omit
//! feedback on cancellation, an unobserved result or an incorrect placement.
use std::{
    fs::{self, File, OpenOptions},
    io::{self, ErrorKind, Read, Seek, Write},
    path::{Path, PathBuf},
};

const KINDS: [&str; 4] = ["mosaic", "cards", "jigsaw", "puzzle"];
const FAST: u8 = 76;
const NORMAL: u8 = 188;
const LIMIT: u8 = 200;
const MARGIN: f32 = 18.;
const NAME: &str = "motor-v1.bin";

fn features(kind: &str, distance: f32) -> Option<(usize, f32)> {
    // Reject non-finite values and paths beyond the maximum 1700 px window.
    if !(0.0..=2405.).contains(&distance) {
        return None;
    }
    Some((
        KINDS.iter().position(|&s| s == kind)?,
        ((distance - 200.) / 600.).clamp(0., 1.),
    ))
}

// Logistic success model per exercise. Intercept and non-negative distance
// coefficient in eighths of a millisecond. The safety bound is independent
// of both learned coefficients, so successes cannot erase a confirmed slip.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Timing {
    center: u16,
    slope: u8,
    floor: u8,
}
const COLD: Timing = Timing {
    center: 58 * 8,
    slope: 0,
    floor: FAST,
};

impl Timing {
    fn threshold(self, x: f32) -> f32 {
        (self.center as f32 + x * self.slope as f32) / 8.
    }

    fn learn(&mut self, x: f32, ms: u8, ok: bool) {
        let first = self.floor == FAST;
        // Already at the quickest allowed setting.
        if ok && first {
            return;
        }
        let probability = 1. / (1. + ((self.threshold(x) - ms as f32) / 8.).exp());
        let error = probability - f32::from(ok);
        if !ok {
            self.floor = self.floor.max(ms.saturating_add(10).clamp(175, LIMIT));
        }
        // Online cross-entropy gradient. A first confirmed slip has extra
        // weight: a board permits just one retry. Subsequent steps are small.
        let rate = if first { 124.5 } else { 2. };
        let bias = self.center as f32 / 8. + rate * error;
        self.center =
            (8. * bias.clamp(self.floor as f32 - MARGIN, LIMIT as f32 - MARGIN)).round() as u16;
        self.slope = (self.slope as f32 + 32. * x * error).round().clamp(0., 96.) as u8;
    }
}

type Profile = [Timing; 4];
const EMPTY: Profile = [COLD; 4];

pub struct Motor {
    timing: Profile,
    path: Option<PathBuf>,
    enabled: bool,
    issue: bool,
    // Session diagnostics, deliberately outside the 40-byte profile.
    verified: [u32; 2],
    last_ms: Option<u64>,
}

impl Motor {
    pub fn new(base: Option<PathBuf>) -> Self {
        let path = base.filter(|p| local(p)).map(|p| p.join(NAME));
        let mut memory = Self {
            timing: EMPTY,
            path,
            enabled: false,
            issue: false,
            verified: [0; 2],
            last_ms: None,
        };
        if let Some(p) = &memory.path {
            match load(p) {
                Ok(timing) => {
                    memory.timing = timing;
                    memory.enabled = true;
                }
                Err(e) => memory.issue = e.kind() != ErrorKind::NotFound,
            }
        }
        memory
    }

    pub fn counts(&self) -> [u32; 2] {
        self.verified
    }

    pub fn last_ms(&self) -> Option<u64> {
        self.last_ms
    }

    pub fn storage_issue(&self) -> bool {
        self.issue
    }

    fn clear_session(&mut self) {
        self.verified = [0; 2];
        self.last_ms = None;
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn summary(&self) -> String {
        let state = if self.issue {
            "Файл памяти недоступен. Изменения действуют только в этом сеансе."
        } else if self.enabled {
            "Запоминаю скорость переносов на этом компьютере."
        } else {
            "Подстраиваю скорость только на время сеанса."
        };
        let n = self.timing.iter().filter(|t| t.floor > FAST).count();
        if n == 0 {
            state.into()
        } else {
            format!("{state} Ограничений скорости — {n}.")
        }
    }

    pub fn enable(&mut self, enabled: bool) {
        if enabled && self.enabled {
            return;
        }
        if !enabled {
            self.clear_session();
        }
        let Some(p) = &self.path else {
            self.issue = enabled;
            if !enabled {
                self.timing = EMPTY;
            }
            return;
        };
        if enabled {
            // Do not save any adjustments made before consent.
            self.issue = store(p, None, EMPTY).is_err();
            self.enabled = !self.issue;
            if self.enabled {
                self.timing = EMPTY;
                self.clear_session();
            }
        } else {
            self.enabled = false;
            self.timing = EMPTY;
            self.issue = remove(p).is_err();
        }
    }

    pub fn reset(&mut self) {
        self.clear_session();
        let old = std::mem::replace(&mut self.timing, EMPTY);
        self.save(old);
    }

    pub fn predict(&self, kind: &str, distance: f32, quick: bool) -> u64 {
        let Some((i, x)) = features(kind, distance) else {
            return NORMAL as u64;
        };
        let timing = self.timing[i];
        let min = timing.floor.max(if quick { FAST } else { NORMAL });
        (timing.threshold(x) + MARGIN)
            .round()
            .clamp(min as f32, LIMIT as f32) as u64
    }

    pub fn feedback(&mut self, kind: &str, distance: f32, ms: u64, accepted: bool) {
        let Some((i, x)) = features(kind, distance) else {
            return;
        };
        if !(FAST as u64..=LIMIT as u64).contains(&ms) {
            return;
        }
        self.last_ms = Some(ms);
        let count = &mut self.verified[usize::from(!accepted)];
        *count = count.saturating_add(1);
        let old = self.timing;
        self.timing[i].learn(x, ms as u8, accepted);
        self.save(old);
    }

    fn save(&mut self, old: Profile) {
        if !self.enabled || self.timing == old {
            return;
        }
        if let Some(p) = &self.path {
            self.issue = store(p, Some(old), self.timing).is_err();
            self.enabled = !self.issue;
        }
    }
}

// A valid file is the opt-in marker. Fixed size, no strings, paths or samples.
// The inverted copy catches torn writes and single-bit damage, not tampering.
fn encode(profile: Profile) -> [u8; 40] {
    let mut b = [0; 40];
    b[..4].copy_from_slice(b"SMT1");
    for (v, row) in profile.iter().zip(b[4..20].chunks_exact_mut(4)) {
        let [lo, hi] = v.center.to_le_bytes();
        row.copy_from_slice(&[lo, hi, v.slope, v.floor]);
    }
    for i in 0..20 {
        b[20 + i] = !b[i];
    }
    b
}

fn decode(b: [u8; 40]) -> Option<Profile> {
    if &b[..4] != b"SMT1" || (0..20).any(|i| b[20 + i] != !b[i]) {
        return None;
    }
    let mut profile = EMPTY;
    for (v, row) in profile.iter_mut().zip(b[4..20].chunks_exact(4)) {
        *v = Timing {
            center: u16::from_le_bytes([row[0], row[1]]),
            slope: row[2],
            floor: row[3],
        };
        if *v != COLD
            && (!(175..=LIMIT).contains(&v.floor)
                || !(8 * (v.floor as u16 - 18)..=8 * 182).contains(&v.center)
                || v.slope > 96)
        {
            return None;
        }
    }
    Some(profile)
}

fn local(base: &Path) -> bool {
    use std::path::Component;
    if !base.is_absolute() || base.components().any(|c| matches!(c, Component::ParentDir)) {
        return false;
    }
    #[cfg(windows)]
    {
        use std::path::Prefix;
        let Some(Component::Prefix(prefix)) = base.components().next() else {
            return false;
        };
        let (Prefix::Disk(letter) | Prefix::VerbatimDisk(letter)) = prefix.kind() else {
            return false;
        };
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDriveTypeW(root: *const u16) -> u32;
        }
        let root = [letter as u16, 58, 92, 0];
        // SAFETY: a NUL-terminated drive root that lives through the call.
        if !matches!(unsafe { GetDriveTypeW(root.as_ptr()) }, 2 | 3 | 6) {
            return false;
        }
    }
    for dir in base.ancestors().collect::<Vec<_>>().into_iter().rev() {
        if !dir.is_absolute() {
            continue;
        }
        match fs::symlink_metadata(dir) {
            Ok(m) if m.is_dir() && !link(&m) => (),
            Err(e) if e.kind() == ErrorKind::NotFound => break,
            _ => return false,
        }
    }
    true
}

fn link(m: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        m.file_attributes() & 0x441400 != 0 // reparse, offline or cloud recall
    }
    #[cfg(not(windows))]
    {
        m.is_symlink()
    }
}

fn regular(p: &Path) -> io::Result<()> {
    let m = fs::symlink_metadata(p)?;
    if m.is_file() && !link(&m) {
        Ok(())
    } else {
        Err(ErrorKind::InvalidData.into())
    }
}

fn load(p: &Path) -> io::Result<Profile> {
    regular(p)?;
    let mut f = File::open(p)?;
    if f.metadata()?.len() != 40 {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut b = [0; 40];
    f.read_exact(&mut b)?;
    decode(b).ok_or_else(|| ErrorKind::InvalidData.into())
}

fn remove(p: &Path) -> io::Result<()> {
    if !p.parent().is_some_and(local) {
        return Err(ErrorKind::InvalidInput.into());
    }
    match regular(p) {
        Ok(()) => fs::remove_file(p),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn store(p: &Path, prev: Option<Profile>, next: Profile) -> io::Result<()> {
    let dir = p.parent().ok_or(ErrorKind::InvalidInput)?;
    if !local(dir) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut open = OpenOptions::new();
    open.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        open.share_mode(0);
    }
    let mut f = if let Some(expected) = prev {
        // Never recreate a deleted profile or overwrite a newer adjustment.
        regular(p)?;
        let mut existing = open.open(p)?;
        let mut b = [0; 40];
        existing.read_exact(&mut b)?;
        if existing.metadata()?.len() != 40 || b != encode(expected) {
            return Err(ErrorKind::InvalidData.into());
        }
        existing.rewind()?;
        existing
    } else {
        fs::create_dir_all(dir)?;
        open.create_new(true).open(p)?
    };
    f.write_all(&encode(next))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct Dir(PathBuf);
    impl Dir {
        fn new() -> Self {
            static ID: AtomicU32 = AtomicU32::new(0);
            let n = ID.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!("Широ-мотор-{}-{n}", std::process::id()));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn open(&self) -> Motor {
            Motor::new(Some(self.0.clone()))
        }
        fn file(&self) -> PathBuf {
            self.0.join(NAME)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_file(self.file());
            let _ = fs::remove_dir(&self.0);
        }
    }

    #[test]
    fn timing_learns_across_distances_only_for_the_matching_exercise() {
        for kind in KINDS {
            let mut m = Motor::new(None);
            assert_eq!(m.predict(kind, 620., true), 76);
            assert_eq!(m.predict(kind, 620., false), 188);
            m.feedback(kind, 790., 76, false);
            let first = m.predict(kind, 790., true);
            assert!(first > m.predict(kind, 180., true));
            for k in KINDS.into_iter().filter(|&s| s != kind) {
                assert_eq!(m.predict(k, 790., true), 76);
            }
            for i in 0..256 {
                let d = (i * 183 % 2405) as f32;
                let ms = m.predict(kind, d, true);
                assert!((175..=200).contains(&ms));
                m.feedback(kind, d, ms, true);
            }
            for d in [0., 1., 150., 335., 600., 840., 1700., 2405.] {
                assert!((175..first).contains(&m.predict(kind, d, true)));
                assert!(m.predict(kind, d, false) >= 188);
            }
            m.feedback(kind, 720., 188, false);
            assert!((198..=200).contains(&m.predict(kind, 208., true)));
            m.reset();
            assert_eq!(m.predict(kind, 270., true), 76);
        }
    }

    #[test]
    fn rejects_invalid_requests_and_keeps_bounds() {
        let mut m = Motor::new(None);
        m.enable(true);
        assert!(!m.enabled() && m.summary().contains("недоступен"));
        for px in [f32::NAN, f32::INFINITY, -1., 2406.] {
            m.feedback("cards", px, 76, false);
            assert_eq!(m.predict("cards", px, true), 188);
        }
        for ms in [0, 75, 201, u64::MAX] {
            m.feedback("jigsaw", 590., ms, false);
        }
        for name in ["", "auto", "CARDS", "other.exe"] {
            m.feedback(name, 580., 76, false);
            assert_eq!(m.predict(name, 580., true), 188);
        }
        assert_eq!(m.timing, EMPTY);
        assert_eq!(m.counts(), [0, 0]);
        assert!(m.last_ms().is_none());
        for i in 0..4096 {
            m.feedback("cards", (i % 2300) as f32, 76 + (i % 125), i % 19 != 0);
            let ms = m.predict("cards", 600., true);
            assert!((175..=200).contains(&ms));
            assert_eq!(decode(encode(m.timing)), Some(m.timing));
        }
    }

    #[test]
    fn opt_in_starts_clean_and_reset_preserves_consent() {
        let dir = Dir::new();
        let mut m = dir.open();
        m.feedback("cards", 600., 76, false);
        assert!(m.predict("cards", 620., true) >= 175);
        assert!(!m.enabled() && !dir.file().exists());
        assert_eq!(dir.open().timing, EMPTY);
        m.enable(true);
        assert!(m.enabled() && m.timing == EMPTY);
        assert_eq!(m.counts(), [0, 0]);
        assert!(m.last_ms().is_none() && !m.storage_issue());
        assert_eq!(fs::metadata(dir.file()).unwrap().len(), 40);
        m.feedback("puzzle", 809., 76, false);
        m.enable(true);
        assert!(dir.open().predict("puzzle", 154., true) >= 175);
        assert_eq!(m.last_ms(), Some(76));
        assert_eq!(m.counts(), [0, 1]);
        assert!(dir.open().last_ms().is_none());
        assert_eq!(dir.open().counts(), [0, 0]);
        assert!(std::process::Command::new(std::env::current_exe().unwrap())
            .args(["motor_read_only_probe", "--test-threads=1"])
            .env("SHIRO_MOTOR_PROBE", &dir.0)
            .status()
            .unwrap()
            .success());
        m.reset();
        assert!(dir.open().enabled());
        assert_eq!(dir.open().timing, EMPTY);
        m.enable(false);
        assert!(!dir.file().exists() && !m.enabled());
        m.feedback("mosaic", 450., 76, false);
        assert!(!dir.file().exists());
    }

    #[test]
    fn motor_read_only_probe() {
        if let Some(path) = std::env::var_os("SHIRO_MOTOR_PROBE") {
            let m = Motor::new(Some(path.into()));
            assert!(m.enabled());
            assert!(m.predict("puzzle", 180., true) >= 175);
            assert_eq!(m.predict("cards", 180., true), 76);
        }
    }

    #[test]
    fn stale_instance_cannot_restore_or_overwrite_a_profile() {
        let dir = Dir::new();
        let mut m = dir.open();
        m.enable(true);
        let mut stale = dir.open();
        m.feedback("mosaic", 780., 76, false);
        stale.feedback("jigsaw", 600., 76, false);
        assert!(!stale.enabled());
        assert_eq!(dir.open().timing, m.timing);
        let mut stale = dir.open();
        m.enable(false);
        stale.feedback("cards", 350., 76, false);
        assert!(!dir.file().exists() && !stale.enabled());
    }

    #[test]
    fn invalid_files_are_bounded_and_ignored() {
        let dir = Dir::new();
        let b = encode(EMPTY);
        for bit in 0..320 {
            let mut damaged = b;
            damaged[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(decode(damaged), None);
        }
        let mut invalid = EMPTY;
        invalid[1].floor = 201;
        assert_eq!(decode(encode(invalid)), None);
        for invalid in [vec![], b[..39].to_vec(), vec![0; 40], vec![0; 4096]] {
            fs::write(dir.file(), &invalid).unwrap();
            let mut m = dir.open();
            assert!(!m.enabled());
            m.feedback("puzzle", 270., 76, false);
            assert_eq!(fs::read(dir.file()).unwrap(), invalid);
        }
    }

    #[test]
    fn refuses_linked_or_nonlocal_profiles() {
        let mut m = Motor::new(Some(PathBuf::from("relative")));
        m.enable(true);
        assert!(!m.enabled());
        #[cfg(windows)]
        assert!(!local(Path::new(r"\\host\share\profile")));
        #[cfg(unix)]
        {
            let dir = Dir::new();
            let other = Dir::new();
            fs::write(other.file(), encode(EMPTY)).unwrap();
            std::os::unix::fs::symlink(other.file(), dir.file()).unwrap();
            let mut m = dir.open();
            m.enable(true);
            assert!(!m.enabled());
            m.enable(false);
            assert_eq!(fs::read(other.file()).unwrap(), encode(EMPTY));
        }
    }

    // Rounded pixel lengths only, from six complete 4x4 Win32 GDI traces.
    // No screenshots or raw positions. Replay uses the commanded duration,
    // independent of Wine/Windows scheduling jitter.
    const PATHS: [(&str, [u16; 16]); 6] = [
        (
            "cards",
            [
                530, 530, 595, 428, 338, 449, 527, 645, 529, 428, 595, 530, 412, 466, 585, 527,
            ],
        ),
        (
            "puzzle",
            [
                552, 636, 458, 824, 365, 405, 758, 637, 518, 507, 283, 523, 469, 640, 686, 429,
            ],
        ),
        (
            "jigsaw",
            [
                177, 402, 543, 708, 592, 284, 458, 592, 552, 664, 405, 640, 664, 638, 523, 664,
            ],
        ),
        (
            "jigsaw",
            [
                401, 572, 589, 776, 521, 685, 401, 572, 441, 334, 690, 589, 453, 395, 513, 612,
            ],
        ),
        (
            "jigsaw",
            [
                453, 619, 752, 515, 543, 397, 571, 571, 398, 542, 697, 515, 397, 431, 618, 510,
            ],
        ),
        (
            "jigsaw",
            [
                578, 618, 459, 816, 542, 407, 594, 578, 524, 689, 524, 555, 284, 555, 479, 509,
            ],
        ),
    ];

    #[test]
    fn replay_with_one_retry_per_board() {
        for threshold in [0u64, 155, 185] {
            for rule in ["retry", "latch188", "latch175", "learn"] {
                let (mut placed, mut missed, mut total) = (0, 0, 0);
                for (kind, distances) in PATHS {
                    let mut m = Motor::new(None);
                    let mut retried = false;
                    'board: for px in distances {
                        let d = px as f32;
                        let mut again = false;
                        loop {
                            let ms = match rule {
                                "learn" => m.predict(kind, d, true),
                                "latch175" if retried => 175,
                                "latch188" if retried => 188,
                                _ if again => 188,
                                _ => 76,
                            };
                            let ok = ms >= threshold;
                            total += ms;
                            if rule == "learn" {
                                m.feedback(kind, d, ms, ok);
                            }
                            if ok {
                                placed += 1;
                                break;
                            }
                            missed += 1;
                            if retried {
                                break 'board;
                            }
                            retried = true;
                            again = true;
                        }
                    }
                }
                println!("threshold={threshold} policy={rule} placed={placed} misses={missed} commanded_ms={total}");
                if threshold == 0 {
                    assert_eq!((placed, missed, total), (96, 0, 7296));
                }
                if threshold >= 155 && rule == "learn" {
                    assert_eq!((placed, missed), (96, 6));
                    assert!(total < 6 * 76 + 96 * 188);
                }
            }
        }
    }

    #[test]
    fn repeated_sessions_keep_a_margin_even_with_delays() {
        let mut total = 0;
        let mut timings = Vec::new();
        for (kind, distances) in PATHS {
            let dir = Dir::new();
            let mut initial = dir.open();
            initial.enable(true);
            let mut misses = 0;
            for turn in 0..8 {
                let mut m = dir.open();
                assert!(m.enabled());
                for (index, px) in distances.into_iter().enumerate() {
                    let distance = px as f32;
                    let now = std::time::Instant::now();
                    let mut ms = m.predict(kind, distance, true);
                    let lag = (index * 17 + turn * 3) % 21;
                    if ms - (lag as u64) < 155 {
                        total += ms;
                        m.feedback(kind, distance, ms, false);
                        misses += 1;
                        ms = m.predict(kind, distance, true);
                    }
                    assert!(ms - (lag as u64) >= 155);
                    total += ms;
                    m.feedback(kind, distance, ms, true);
                    timings.push(now.elapsed().as_nanos());
                }
            }
            assert_eq!(misses, 1);
            assert_eq!(dir.open().predict(kind, 100., true), 175);
        }
        timings.sort_unstable();
        let ns = |pct: usize| timings[(timings.len() - 1) * pct / 100];
        println!("8 sessions per profile, placed={} misses=6 commanded_ms={total} predict_feedback_ns p50={} p95={} p99={}",timings.len(),ns(50),ns(95),ns(99));
    }
}
