//! Exercise the exact production policy on the numerical microphone replays.
#[path = "../src/audio/contact.rs"]
mod contact;
#[path = "../src/audio/onset.rs"]
mod onset;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn trace(
    packets: usize,
    a: *const [i16; 512],
    b: *const [i16; 512],
    scores: *mut f32,
    fired: *mut u8,
    pending: u64,
) {
    let mut tracker = onset::Tracker::default();
    let mut quiet = contact::Backoff::default();
    for i in 0..packets {
        let (mic, play) = unsafe { (&*a.add(i), &*b.add(i)) };
        let z = contact::score(tracker.push(mic, play));
        let level = quiet.push(
            1,
            i as u64 + 1,
            (i as u64).saturating_sub(pending),
            mic,
            play,
            true,
        );
        unsafe {
            *scores.add(i) = z;
            *fired.add(i) = u8::from(level);
        }
    }
}
