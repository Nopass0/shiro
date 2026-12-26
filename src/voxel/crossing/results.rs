//! Paired native trials on independent procedural maps. The controller API
//! receives exactly the same arguments as in egui. Never infer from HUD data.
use super::super::{
    pilot::Pilot,
    render::Frame,
    scene::{Outcome, Rng, DT},
};
use super::{
    control::{Builder, Rules},
    draw,
    world::{Level, Runner},
    Guard, Response,
};
use serde_json::{json, Value};
use std::{collections::HashSet, time::Instant};

#[derive(Default)]
struct Timings {
    decision: Vec<u64>,
    full: Vec<u64>,
}

impl Timings {
    fn quantiles(&mut self) -> Value {
        let mut result = json!({"frames":self.full.len()});
        for (key, samples) in [("decision", &mut self.decision), ("step", &mut self.full)] {
            samples.sort_unstable();
            for p in [50, 95, 99] {
                result[format!("{key}_p{p}_us")] =
                    json!(samples[p * samples.len() / 100] as f64 / 1000.);
            }
        }
        result
    }
}

fn trial(
    frame: &mut Frame,
    seed: u32,
    long: bool,
    method: &str,
    trace: bool,
    durations: &mut Timings,
) -> Value {
    assert!(matches!(
        method,
        "flight" | "rules" | "geometry" | "frozen" | "learn" | "stress"
    ));
    let level = Level::new(seed, long);
    let mut sim = Runner::new(&level);
    let mut pilot = Builder::default();
    let mut old = Pilot::default();
    let mut guard = Guard::default();
    pilot.rules = match method {
        "rules" => Some(Rules::Color),
        "geometry" => Some(Rules::Geometry),
        _ => None,
    };
    let mut prev = pilot.goal;
    let mut dropped = 0;
    let mut altered = vec![0; frame.rgb.len()];
    let mut frames = 0;
    let mut stop = "time";
    draw::render(frame, &level, &sim);
    for step in 0..1800 {
        // Deterministic loss of every eleventh observation plus 5% exposure
        // changes in the additional robustness evaluation. No controller
        // receives a signal revealing the kind of disturbance.
        let rgb: &[u8] = if method != "stress" {
            &frame.rgb[..]
        } else if step % 11 == 0 {
            dropped += 1;
            &[]
        } else {
            let factor = if step / 30 % 2 == 0 { 95 } else { 105 };
            for (dst, &src) in altered.iter_mut().zip(&frame.rgb) {
                *dst = ((u16::from(src) * factor + 50) / 100).min(255) as u8;
            }
            &altered
        };
        let start = Instant::now();
        let action = if method == "flight" {
            old.decide(rgb, DT)
        } else {
            pilot.decide(rgb, DT)
        };
        let decision = start.elapsed();
        if rgb.is_empty() {
            assert!(!action.select && action.ahead == 0. && action.turn == 0.);
        }
        let event = sim.advance(&level, action, DT);
        if trace && (step % 15 == 0 || prev != pilot.goal || event != Response::None) {
            let c = sim.camera;
            eprintln!(
                "{step:4} {}+{} x{:+.1} z{:+.1} yaw{:+.2} p{:+.2} {:?} {event:?} {:?}",
                sim.in_bag(),
                sim.built,
                c.eye.x,
                c.eye.z,
                c.yaw,
                c.pitch,
                pilot.goal,
                pilot
                    .target
                    .map(|t| (t.probability, t.yaw, t.pitch, t.range, t.advance, t.ready))
            );
            prev = pilot.goal;
        }
        if method == "flight" {
            let feedback = match event {
                Response::Collected | Response::Extended => Outcome::Success,
                Response::Lit => Outcome::Finished,
                Response::Miss => Outcome::Miss,
                Response::Fall => Outcome::Stuck,
                _ => Outcome::None,
            };
            old.feedback(feedback, true);
        } else {
            pilot.feedback(event, matches!(method, "learn" | "stress"));
        }
        let paused = guard.stop(event);
        draw::render(frame, &level, &sim);
        let full = start.elapsed();
        durations.decision.push(decision.as_nanos() as u64);
        durations.full.push(full.as_nanos() as u64);
        frames += 1;
        if sim.lit {
            stop = "won";
            break;
        }
        if paused {
            stop = if guard.errors >= 5 {
                "attempts"
            } else {
                "idle"
            };
            break;
        }
    }
    json!({
        "seed":seed,"long":long,"method":method,"stop":stop,"points":sim.points(),
        "segments":level.bundles.len(),"gathered":sim.collected.count_ones(),"built":sim.built,
        "frames":frames,"dropped":dropped,"misses":sim.misses,"falls":sim.falls,
        "updates":if method=="flight"{old.examples}else{pilot.examples}
    })
}

fn summary(method: &str, long: bool, rows: &[Value], times: &mut Timings) -> Value {
    let selected = rows
        .iter()
        .filter(|r| r["method"] == method && r["long"] == long)
        .collect::<Vec<_>>();
    let sum = |field: &str| {
        selected
            .iter()
            .map(|r| r[field].as_u64().unwrap())
            .sum::<u64>()
    };
    let mut wins = selected
        .iter()
        .filter(|r| r["stop"] == "won")
        .map(|r| r["frames"].as_u64().unwrap())
        .collect::<Vec<_>>();
    wins.sort_unstable();
    let mut stats = times.quantiles();
    stats["method"] = json!(method);
    stats["long"] = json!(long);
    stats["levels"] = json!(selected.len());
    stats["wins"] = json!(wins.len());
    if !wins.is_empty() {
        stats["median_win_s"] = json!((wins[wins.len() / 2] as f64 / 30. * 100.).round() / 100.);
    }
    for field in [
        "points", "gathered", "built", "segments", "dropped", "misses", "falls", "updates",
    ] {
        stats[field] = json!(sum(field));
    }
    stats
}

#[test]
#[ignore = "Sustained controller trials. Run with one test thread."]
fn bridge_trials() {
    let count = std::env::var("BRIDGE_TRIALS")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(12usize);
    let seed = std::env::var("BRIDGE_SEED")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(0xc9af_8175u32);
    assert!((1..=128).contains(&count));
    let method_list = std::env::var("BRIDGE_METHODS")
        .unwrap_or_else(|_| "flight,rules,frozen,learn,stress".into());
    let methods = method_list.split(',').collect::<Vec<_>>();
    let trace = std::env::var_os("BRIDGE_TRACE").is_some();
    let mut seen = HashSet::new();
    if let Some(dir) = std::env::var_os("BRIDGE_EXAMPLES") {
        let path = std::path::PathBuf::from(dir).join("seeds.txt");
        for line in std::fs::read_to_string(path).unwrap().lines() {
            assert!(seen.insert(line.parse::<u32>().unwrap()));
        }
    }
    let excluded = seen.len();
    let mut rng = Rng(seed);
    let mut frame = Frame::new();
    let mut rows = vec![];
    let mut times = (0..2 * methods.len())
        .map(|_| Timings::default())
        .collect::<Vec<_>>();
    for n in 0..count {
        let next = if n == 0 { seed } else { rng.bits() };
        assert!(seen.insert(next), "level overlap {next}");
        for long in [false, true] {
            // Rotate execution order across maps to balance CPU contention.
            for offset in 0..methods.len() {
                let k = (offset + n) % methods.len();
                let row = trial(
                    &mut frame,
                    next,
                    long,
                    methods[k],
                    trace,
                    &mut times[k * 2 + usize::from(long)],
                );
                eprintln!("{row}");
                rows.push(row);
            }
        }
    }
    let mut summaries = vec![];
    for (k, &method) in methods.iter().enumerate() {
        for long in [false, true] {
            let stats = summary(method, long, &rows, &mut times[k * 2 + usize::from(long)]);
            eprintln!("{stats}");
            summaries.push(stats);
        }
    }
    if let Some(path) = std::env::var_os("BRIDGE_REPORT") {
        let report = json!({"seed":seed,"excluded_levels":excluded,"hz":30,"threads":1,
            "arch":std::env::consts::ARCH,"os":std::env::consts::OS,
            "max_ticks":1800,"idle_ticks":660,"consecutive_errors":5,"timing_with_trace":trace,
            "summary":summaries,"trials":rows});
        std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    }
}
