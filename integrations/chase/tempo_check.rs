//! Compact closed-loop replay of the optional pace control using only our renderer.
#![allow(dead_code)]
#[path = "src/calibrate.rs"]
mod calibrate;
#[path = "src/draw.rs"]
mod draw;
#[path = "src/policy.rs"]
mod driver;
#[path = "src/tempo.rs"]
mod policy;
#[path = "src/scene.rs"]
mod scene;
#[path = "src/sight.rs"]
mod sight;
#[path = "src/trial.rs"]
mod trial;
use policy::{Drive, Motor};
use scene::{Action, FWD, RUN};
use sight::Sight;
use std::io::{self, BufRead, Write};
use trial::{Arena, Rate, State};

fn main() {
    let eyes = Sight::decode(
        include_bytes!("../../models/motion/chase_watch.bin"),
        b"CSE1",
    );
    let net = Motor::decode(
        include_bytes!("../../models/motion/chase_motor.bin"),
        b"CSM1",
    );
    let mut out = io::BufWriter::new(io::stdout().lock());
    for l in io::stdin().lock().lines() {
        let l = l.unwrap();
        let v: Vec<&str> = l.split_whitespace().collect();
        assert_eq!(v.len(), 6);
        let seed = v[0].parse::<u32>().unwrap();
        let rate = match v[1] {
            "20" => Rate::Full,
            "10" => Rate::Half,
            "5" => Rate::Slow,
            "mixed" => Rate::Mixed,
            "drop" => Rate::Drop,
            _ => panic!("rate"),
        };
        let pref = if v[2] == "off" {
            None
        } else {
            Some(v[2].parse::<f32>().unwrap())
        };
        let burst = v[3].parse::<f32>().unwrap();
        let hard = v[4] == "hard";
        assert!(hard || v[4] == "easy");
        let mut a = Arena::new(seed, hard, rate);
        if hard {
            let gain = [1.29, 0.72, 1.41, 0.83][seed as usize % 4];
            a.w.vary(true, gain, seed % 3 == 0);
        }
        match v[5] {
            "route" | "switch" | "freeze" => (),
            "hidden" => a.hide = true,
            "black" => a.silent = true,
            _ => panic!("scenario"),
        }
        a.pilot.pace.begin(pref, burst);
        let mut times = Vec::with_capacity(300);
        let mut stale = 0;
        let mut extra = 0;
        let mut hash = 0x94a8176fu32;
        let mut overlap = 0;
        let mut freeze_stamp = 0;
        let mut redirected = false;
        while a.state == State::Active {
            if v[5] == "freeze" && a.w.step == 20 {
                freeze_stamp = a.stamp;
                a.freeze();
            }
            if v[5] == "switch" && a.w.step == 12 {
                redirected = true;
                a.issue(a.next ^ 1);
            }
            let e = a.step(&eyes, Drive::Steady, Some(&net));
            let cmd = e.read.action;
            assert!(cmd.bounded());
            if !e.fresh {
                stale += u32::from(cmd != Action::default());
            } else {
                times.push((e.us * 1000.) as u64);
            }
            if cmd.keys & RUN != 0 && cmd.keys & FWD == 0 {
                extra += 1;
            }
            if cmd.mixed() && cmd.keys & RUN != 0 {
                overlap += 1;
            }
            for n in [
                cmd.keys as u32,
                cmd.yaw.to_bits(),
                cmd.pitch.to_bits(),
                u32::from(e.hit),
            ] {
                hash = hash.wrapping_mul(31).wrapping_add(n);
            }
        }
        times.sort_unstable();
        let p = |n: usize| {
            if times.is_empty() {
                0
            } else {
                times[(times.len() - 1) * n / 100]
            }
        };
        let s = a.score;
        let pace = a.pilot.pace;
        assert_eq!(pace.tally.ticks, s.found);
        assert_eq!(pace.tally.run + pace.modified, pace.proposed);
        assert!(s.stale == 0 && stale == 0 && extra == 0);
        let row = [
            seed,
            u32::from(a.state == State::Done),
            a.w.step,
            s.good_tags,
            s.tags,
            s.wrong,
            s.false_choice,
            s.stale,
            s.springs,
            s.simultaneous,
            overlap,
            s.found,
            s.missing,
            pace.tally.forward,
            pace.proposed,
            pace.tally.run,
            pace.modified,
            pace.starts,
            u32::from(a.state == State::Interrupted),
            u32::from(redirected),
            freeze_stamp,
            s.old,
            hash,
            p(50) as u32,
            p(95) as u32,
            p(100) as u32,
        ];
        writeln!(out, "{}", row.map(|u| u.to_string()).join(",")).unwrap();
    }
}
