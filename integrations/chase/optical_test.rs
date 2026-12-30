use crate::calibrate;
use crate::scene::*;
pub fn evaluate(first: u32, count: u32) {
    let mut a = [0; N];
    let mut b = [0; N];
    println!("seed,hard,shift,gain,step,true_f,guess_f,true_pitch,guess_pitch,guess_g,error,n,us");
    for seed in first..first + count {
        for hard in [false, true] {
            for shift in [false, true] {
                for gain in [0.63, 1., 1.52] {
                    let mut w = World::new(seed, hard);
                    w.vary(shift, gain, false);
                    let t = 1 + seed % 4;
                    w.frame(&mut a, None);
                    w.advance(Action {
                        yaw: 20.,
                        ..Action::default()
                    });
                    for _ in 1..t {
                        w.advance(Action::default());
                    }
                    w.frame(&mut b, None);
                    let now = std::time::Instant::now();
                    let eye = calibrate::fit(&a, &b, 20.);
                    println!(
                        "{seed},{},{},{gain},{t},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{:.2}",
                        u8::from(hard),
                        u8::from(shift),
                        w.focus,
                        eye.focal,
                        w.pitch,
                        eye.elevation,
                        eye.gain,
                        eye.error,
                        eye.samples,
                        now.elapsed().as_secs_f64() * 1e6
                    );
                }
            }
        }
    }
}
