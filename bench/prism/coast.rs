//! Closed-loop evaluation. Source state is never sent into either layer.
#![allow(dead_code)]
#[path = "../../integrations/prism/src/body.rs"]
mod body;
#[path = "../../integrations/course/src/brain.rs"]
mod brain;
#[path = "../../integrations/prism/src/coast.rs"]
mod control;
#[path = "../../integrations/prism/src/render.rs"]
mod render;
#[path = "../../integrations/prism/src/steer.rs"]
mod steer;
#[path = "../../integrations/prism/src/trial.rs"]
mod trial;
#[path = "../../integrations/course/src/world.rs"]
mod world;
use brain::Action;
use std::io::{self, BufRead, BufWriter, Write};
use std::time::Instant;
use steer::Policy;
use trial::{Config, Mode, Rate, Trial};

fn main() -> io::Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(out,"seed,start,rate,method,ticks,finish,gates,distance,hits,blocked,leaps,together,proposed,skipped,side,angle,stop,stale,late,us,peak,trajectory")?;
    for line in io::stdin().lock().lines() {
        let row = line?;
        let mut args = row.split_whitespace();
        let seed: u32 = args.next().unwrap().parse().unwrap();
        let rolling = args.next().unwrap() == "1";
        let schedule = args.next().unwrap();
        let rate = match schedule {
            "20" => Rate::Full,
            "10" => Rate::Half,
            "5" | "cut" | "esc" => Rate::Quarter,
            "mixed" => Rate::Mixed,
            "fault" => Rate::Fault,
            _ => panic!(),
        };
        let method = args.next().unwrap();
        let policy = match method {
            "original" => Policy::Original,
            "straight" => Policy::Straight,
            "coast" => Policy::Coast,
            #[cfg(prism_bench)]
            "joint" => Policy::Joint,
            _ => panic!(),
        };
        assert!(args.next().is_none());
        let mut m = Trial::new(
            Config {
                seed,
                rolling,
                rate,
            },
            Mode::Learn,
        );
        m.controller.policy = policy;
        let mut angle = 0.;
        let (mut side, mut late, mut stale) = (0, 0, 0);
        let mut trajectory = 0u64;
        let mut sum = 0u64;
        let mut peak = 0u64;
        while !m.stopped {
            let begin = Instant::now();
            m.step(schedule == "cut" && m.tick >= 48);
            let took = begin.elapsed().as_nanos() as u64;
            sum += took;
            peak = peak.max(took);
            let a = m.action;
            let t = m.tick;
            angle += f64::from(a.yaw.abs());
            side += u16::from(a.keys & (world::LEFT | world::RIGHT) != 0);
            if !m.changed || !m.walking {
                stale += 1;
                late += u16::from(a != Action::default());
            }
            // Discrete transcript checksum for comparisons within this run.
            // These values go only to the reporter.
            for word in [
                a.keys as u64,
                a.yaw.to_bits() as u64,
                a.pitch.to_bits() as u64,
                m.world.x.to_bits(),
                m.world.y.to_bits(),
                m.world.z.to_bits(),
            ] {
                trajectory = trajectory.rotate_left(11).wrapping_mul(6364136223846793005) ^ word;
            }
            if schedule == "esc" && t == 49 {
                m.cancel();
                for _ in 0..25 {
                    m.step(false);
                    assert!(
                        m.stopped && !m.walking && m.action == Action::default() && m.tick == t
                    );
                }
            }
        }
        let w = &m.world;
        let eye = &m.controller.lateral;
        let progress = (w.z / w.map.finish).clamp(0., 1.);
        writeln!(out,"{seed},{},{schedule},{method},{},{},{},{progress:.8},{},{},{},{},{},{},{side},{angle:.4},{},{stale},{late},{:.3},{:.3},{trajectory:016x}",
            u8::from(rolling),m.tick,m.finish,m.gates,w.hits,w.blocked,w.leaps,w.joint,
            eye.proposals,eye.vetoes,m.stop,sum as f64/1000.,peak as f64/1000.)?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{FRAME, FWD, JUMP, LEFT, RIGHT, RUN};

    fn sample() -> Trial {
        Trial::new(
            Config {
                seed: 941281,
                rolling: false,
                rate: Rate::Quarter,
            },
            Mode::Learn,
        )
    }

    #[test]
    fn reject_invalid_weights() {
        let buf = include_bytes!("../../models/motion/coast.bin");
        assert!(steer::Steering::new(&buf[..buf.len() - 1]).is_none());
        let mut x = buf.to_vec();
        x[4..8].copy_from_slice(&f32::NAN.to_be_bytes());
        assert!(steer::Steering::new(&x).is_none());
        x[4..8].copy_from_slice(&1f32.to_be_bytes());
        x[0] = 0;
        assert!(steer::Steering::new(&x).is_none());
    }
    #[test]
    fn only_a_side_bit_can_disappear() {
        let mut m = sample();
        let a = Action {
            keys: FWD | RUN | RIGHT | JUMP,
            yaw: 4.,
            pitch: -1.,
        };
        // One four-tick interval alone is insufficient. A non-eligible frame
        // in between breaks the streak again.
        for t in [1, 5, 6, 10, 14, 18, 19, 23, 27, 31] {
            let got = m
                .controller
                .lateral
                .refine(&m.camera, t, a, Policy::Straight);
            assert_eq!(
                got.keys,
                if t == 18 || t == 31 {
                    a.keys & !RIGHT
                } else {
                    a.keys
                }
            );
            assert_eq!((got.yaw, got.pitch), (a.yaw, a.pitch));
        }
        assert_eq!(m.controller.lateral.proposals, 2);
        assert_eq!(m.controller.lateral.vetoes, 2);
    }
    #[test]
    fn first_duplicate_and_fourth_missed_refresh() {
        let mut m = sample();
        m.controller.policy = Policy::Coast;
        assert!(m.controller.see(&[0; FRAME], 1, Mode::Learn).is_none());
        assert!(m.controller.see(&m.camera, 1, Mode::Learn).is_some());
        for t in 2..5 {
            assert_eq!(
                m.controller.see(&m.camera, t, Mode::Learn),
                Some(Action::default())
            );
        }
        assert_eq!(m.controller.see(&m.camera, 5, Mode::Learn), None);
        assert_eq!(m.controller.lateral.proposals, 0);
        assert_eq!(m.controller.lateral.vetoes, 0);
    }
    #[test]
    fn coercion_cannot_add_keys_or_silence_a_turn() {
        let mut m = sample();
        let mut state = 65537u32;
        for i in 0..40u16 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let keys = [0, RIGHT, LEFT][state as usize % 3] | JUMP | FWD | RUN;
            let a = Action {
                keys,
                yaw: (state % 1900) as f32 * 0.01 - 9.5,
                pitch: -0.7,
            };
            let z = m
                .controller
                .lateral
                .refine(&m.camera, 1 + i * 4, a, Policy::Coast);
            assert!(z.keys == a.keys || z.keys == a.keys & !(LEFT | RIGHT));
            assert_eq!((z.yaw, z.pitch), (a.yaw, a.pitch));
        }
        assert!(m.controller.lateral.proposals > 3);
    }
    #[test]
    fn cancel_after_a_real_accepted_leap() {
        let mut m = sample();
        m.controller.policy = Policy::Coast;
        for _ in 0..49 {
            m.step(false);
        }
        assert!(m.world.leaps > 0 && m.controller.lateral.proposals > 0);
        m.cancel();
        let pos = (m.world.x, m.world.y, m.world.z, m.tick);
        for _ in 0..32 {
            m.step(false);
            assert_eq!((m.world.x, m.world.y, m.world.z, m.tick), pos);
            assert_eq!(m.action, Action::default());
        }
    }
}
