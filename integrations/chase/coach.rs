//! Privileged teacher, compiled only into the data collector, never in the player.
use crate::emit;
use crate::policy::*;
use crate::scene::*;
use crate::sight::Sight;
use crate::trial::*;
use std::io;

fn goal_angles(w: &World, id: u8, dt: u32, a: Action) -> Relative {
    let mut future = w.clone();
    future.advance(a);
    for _ in 1..dt {
        future.advance(Action::default());
    }
    future.relative(future.orb(id, 0.))
}
fn teacher(w: &World, id: u8, read: Read) -> Action {
    let r = w.relative(w.orb(id, 0.));
    let dt = read.gap.clamp(1, 4);
    let prev = read.airborne;
    let jump = prev >= 11 && w.up == 0. && r.metres < 3.74 && r.metres > 1.35 && r.yaw.abs() < 19.;
    let tag = w.up >= 0.44 && r.inside();
    let mut best = f32::MAX;
    let mut action = Action::default();
    for k in [
        0,
        FWD,
        BACK,
        FWD | RUN,
        LEFT,
        RIGHT,
        FWD | LEFT,
        FWD | RIGHT,
        BACK | LEFT,
        BACK | RIGHT,
    ] {
        let keys = k | (if jump { JUMP } else { 0 }) | (if tag { TAG } else { 0 });
        let mut a = Action {
            keys,
            yaw: r.yaw.clamp(-21., 21.),
            pitch: r.pitch.clamp(-9., 9.),
        };
        let later = goal_angles(w, id, dt, a);
        a.yaw = (a.yaw + later.yaw).clamp(-21., 21.);
        a.pitch = (a.pitch + later.pitch).clamp(-9., 9.);
        let q = goal_angles(w, id, dt + 1, a);
        let close = (q.metres - 2.21).abs();
        let delta = wrap(a.yaw + q.yaw - r.yaw).abs();
        let cost = close
            + delta * 0.016
            + q.yaw.abs() * 0.008
            + f32::from(k & (LEFT | RIGHT) != 0) * 0.036
            + f32::from(k != 0) * 0.011
            + f32::from(k & RUN != 0) * 0.035;
        if cost < best {
            best = cost;
            action = a;
        }
    }
    action
}
pub fn collect(sight: &Sight, first: u32, count: u32, n: u32, motor: Option<&Motor>) {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut rgb = [0; N];
    for seed in first..first + count {
        let mut rng = Random(seed as u64 + 81179);
        let mut w = World::new(seed, motor.is_some());
        if motor.is_some() {
            let gain = [1., 0.76, 1.35, 1.19, 0.88][(seed as usize / 7) % 5];
            w.vary(seed % 3 != 0, gain, seed % 4 == 0);
        }

        let mut pilot = Pilot::new();
        let queue = route(seed);
        let mut id = queue[0];
        let mut pos = 0;
        let mut change = if seed % 3 == 0 { 29 } else { 68 };
        let rate = RATES[seed as usize % 5];
        let drive = if motor.is_some() {
            Drive::Steady
        } else {
            Drive::Reflex
        };
        for t in 1..=n {
            let mut a = Action::default();
            if t == change {
                pos = (pos + 1) % K;
                id = queue[pos];
                change = t + 39 + rng.next() % 55;
            }
            if rate.fresh(seed, t) {
                w.frame(&mut rgb, None);
                let read = pilot.choose(t, id, &rgb, sight, drive, motor);
                a = read.action;
                if let Some(m) = read.track {
                    let mut teacher_view = w.clone();
                    teacher_view.gain = 1.;
                    teacher_view.ramp = false;
                    let best = teacher(&teacher_view, id, read);
                    if m.id == id {
                        emit(
                            &mut out,
                            &[seed as f32, t as f32, id as f32, rate as u32 as f32],
                        );
                        emit(&mut out, &read.x);
                        emit(&mut out, &[best.yaw / 21., best.pitch / 9.]);
                        emit(&mut out, &BITS.map(|flag| f32::from(best.keys & flag != 0)));
                    }
                    if motor.is_none() && rng.next() % 10 >= 3 {
                        a = best;
                    }
                    if rng.next() % 13 == 0 {
                        a.yaw = (a.yaw + rng.between(-13., 13.)).clamp(-21., 21.);
                        a.pitch = (a.pitch + rng.between(-7., 7.)).clamp(-9., 9.);
                    }
                    if (a.keys & TAG != 0) && change > t + 2 && rng.next() % 3 == 0 {
                        change = t + 1;
                    }
                }
                pilot.apply(a);
            }
            w.advance(a);
        }
    }
}
