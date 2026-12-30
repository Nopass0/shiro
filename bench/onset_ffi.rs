//! Trusted arrays from the offline simulator. This FFI is never in the application.
#[path = "../src/audio/onset.rs"]
mod onset;
#[unsafe(no_mangle)]
pub unsafe extern "C" fn extract(
    packets: usize,
    a: *const [i16; 512],
    b: *const [i16; 512],
    out: *mut [f32; onset::WIDTH],
) {
    let mut tracker = onset::Tracker::default();
    for i in 0..packets {
        let history = tracker.push(unsafe { &*a.add(i) }, unsafe { &*b.add(i) });
        unsafe {
            *out.add(i) = history[onset::INPUT - onset::WIDTH..].try_into().unwrap();
        }
    }
}
