//! Supervision and diagnostics only. Never used for a live pilot decision.
use super::slalom::track::{Track, RUN};
use super::{
    motion::Decision,
    scene::{wrap, Rng},
};

pub fn target(t: &Track) -> [f32; 9] {
    let g = t.route[t.done];
    let at = t.cam.eye;
    let d = g.z - at.z;
    let dx = g.x[t.goal] - at.x;
    let v = t.speed;
    let theta = dx.atan2(d);
    let diff = wrap(theta - t.cam.yaw);
    // Aim into the residual cross-track velocity, then damp yaw near passage.
    let tail =
        (dx * theta.cos() - d * theta.sin()) - 0.047 * (v.x * theta.cos() - v.z * theta.sin());
    let guide = wrap(diff + (tail / d.max(1.7)).clamp(-0.13, 0.13));
    let gain = 0.35 * (d / 2.6).clamp(0.05, 1.);
    let yaw = (guide.to_degrees() * gain / t.scale).clamp(-13., 13.);
    let pitch = ((t.cam.pitch + 0.157) * 0.32 / t.scale)
        .to_degrees()
        .clamp(-5., 5.);
    let range = dx.hypot(d);
    let closing = (v.x * theta.sin() + v.z * theta.cos()).clamp(3.3, RUN);
    let high = g.hurdle[t.goal] > 0.;
    let jump = high && t.grounded() && range < closing * 0.335 + 0.05;
    let fast = diff.abs() < 0.92;
    let step = diff.abs() < 1.45;
    let side = if d > 4.0 && diff.abs() > 0.54 {
        diff.signum()
    } else {
        0.
    };
    [
        step as u8 as f32,
        fast as u8 as f32,
        side,
        jump as u8 as f32,
        yaw,
        pitch,
        guide.clamp(-1.3, 1.3),
        (1. / range.max(0.7)).min(1.),
        high as u8 as f32,
    ]
}

pub fn decision(label: [f32; 9]) -> Decision {
    let mut mask = if label[0] > 0.5 { 1 } else { 0 };
    if mask > 0 && label[1] > 0.5 {
        mask |= 32;
    }
    if label[2] > 0.5 {
        mask |= 8;
    }
    if label[2] < -0.5 {
        mask |= 4;
    }
    if label[3] > 0.5 {
        mask |= 16;
    }
    Decision {
        mask,
        yaw: label[4],
        pitch: label[5],
    }
}

pub fn disturb(a: &mut Decision, r: &mut Rng, level: f32) {
    a.yaw += level * r.range(-2.8, 2.8);
    a.pitch += level * r.range(-0.65, 0.65);
    if r.pick(34) == 0 {
        a.yaw += level * r.range(-10., 10.);
        a.pitch += level * r.range(-3., 3.);
    }
    if r.pick(52) == 0 && level > 0. {
        a.mask ^= 32;
    }
}
