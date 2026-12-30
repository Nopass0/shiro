//! The optional paired experiment uses only synthetic microphone input
//! and two allowed CPUs. The affinity is restored on normal exit or unwind.
use super::*;

pub(super) struct Machine {
    #[cfg(windows)]
    previous: usize,
}

impl Machine {
    pub(super) fn restrict() -> Option<Self> {
        let probe = std::env::var("SHIRO_BEACON_PROBE").ok()?;
        assert!(matches!(
            probe.as_str(),
            "plain" | "priority" | "both" | "clock"
        ));
        assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
        #[cfg(windows)]
        {
            use windows::Win32::System::Threading::{
                GetCurrentProcess, GetProcessAffinityMask, SetProcessAffinityMask,
            };
            unsafe {
                let this = GetCurrentProcess();
                let (mut previous, mut system) = (0, 0);
                GetProcessAffinityMask(this, &mut previous, &mut system).unwrap();
                let mut selects = (0..usize::BITS)
                    .map(|i| 1usize << i)
                    .filter(|&b| b & previous & system != 0);
                let mask = selects.next().unwrap() | selects.next().unwrap();
                SetProcessAffinityMask(this, mask).unwrap();
                Some(Self { previous })
            }
        }
        #[cfg(not(windows))]
        {
            panic!("Windows only")
        }
    }
}

#[cfg(windows)]
impl Drop for Machine {
    fn drop(&mut self) {
        use windows::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
        unsafe {
            let _ = SetProcessAffinityMask(GetCurrentProcess(), self.previous);
        }
    }
}

/// Produce one bounded stream of integer work, for half of each 20 ms
/// window. There is never a retry or an attempt to replay delayed work.
pub(super) fn load(origin: Instant, length: Duration) -> thread::JoinHandle<(u64, u64)> {
    thread::spawn(move || {
        let stop = origin + length.min(Duration::from_secs(18));
        let mut at = origin;
        let period = Duration::from_millis(20);
        let (mut x, mut blocks, mut windows) = (1234567u64, 0u64, 0u64);
        while at < stop {
            thread::sleep(at.saturating_duration_since(Instant::now()));
            let end = (at + period / 2).min(stop);
            if Instant::now() < end {
                windows += 1;
            }
            while Instant::now() < end {
                for _ in 0..512 {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    x ^= x.rotate_left(11);
                }
                std::hint::black_box(x);
                blocks += 1;
            }
            at += period;
        }
        (blocks, windows)
    })
}
