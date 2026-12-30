//! Research binary. The public Win32 program has no input stream.
#![allow(dead_code)]
#[path = "src/body.rs"]
mod body;
#[path = "../course/src/brain.rs"]
mod brain;
#[path = "src/control.rs"]
mod control;
#[path = "src/render.rs"]
mod render;
#[path = "src/trial.rs"]
mod trial;
#[path = "../course/src/world.rs"]
mod world;
use std::io::{self, BufRead, Write};
use trial::{Config, Mode, Rate, Trial};
fn main() -> io::Result<()> {
    let dump = std::env::args()
        .nth(1)
        .map(std::fs::File::create)
        .transpose()?;
    let mut frames = dump.map(io::BufWriter::new);
    let mut log = io::BufWriter::new(io::stdout().lock());
    writeln!(log,"seed,start,stream,policy,tick,scheduled,active,keys,pitch,yaw,dp,dy,x,y,z,ground,collision,gates,leaps,mixed_leaps,blocked,valid")?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut data = line.split_whitespace();
        let seed: u32 = data.next().unwrap().parse().unwrap();
        let rolling = data.next().unwrap() == "1";
        let rate = match data.next().unwrap() {
            "20" => Rate::Full,
            "10" => Rate::Half,
            "5" => Rate::Quarter,
            "mixed" => Rate::Mixed,
            "frozen" => Rate::Fault,
            _ => continue,
        };
        let mode = match data.next().unwrap() {
            "pace" => Mode::Pace,
            "learn" => Mode::Learn,
            "press" => Mode::Press,
            _ => continue,
        };
        let mut t = Trial::new(
            Config {
                seed,
                rolling,
                rate,
            },
            mode,
        );
        let label = line.replace(' ', ",");
        while !t.stopped {
            let (pitch, yaw) = (t.pitch, t.yaw);
            t.step(false);
            if let Some(raw) = &mut frames {
                raw.write_all(&t.camera)?;
            }
            let a = t.action;
            let w = &t.world;
            writeln!(
                log,
                "{label},{},{},{},{},{pitch},{yaw},{},{},{},{},{},{},{},{},{},{},{},{}",
                t.tick,
                t.submitted as u8,
                t.walking as u8,
                a.keys,
                a.pitch,
                a.yaw,
                w.x,
                w.y,
                w.z,
                t.body.support as u8,
                w.contact as u8,
                t.gates,
                w.leaps,
                w.joint,
                w.blocked,
                t.tick
            )?;
        }
    }
    Ok(())
}
