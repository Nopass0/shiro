//! Standalone measurements on entire closed-loop flights and held-out views.
//! No OS input, external content or telemetry is required.
use super::pilot::{predict, Pilot};
use super::render::{Frame, F, H, W};
use super::scene::{Input, Outcome, Rng, Run, World, DT, LAMPS};
use super::vision::{Region, Sensor, INPUT};
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Colour,
    Frozen,
    Adaptive,
    Drop,
}

#[derive(Default)]
struct Scores {
    frames: u32,
    missing: u32,
    points: u32,
    attempts: u32,
    finished: u32,
    recoveries: u32,
    flight_seconds: f32,
    render: Vec<u64>,
    decision: Vec<u64>,
    step: Vec<u64>,
    cases: Vec<Value>,
}
fn latency(ns: &mut [u64]) -> Value {
    ns.sort_unstable();
    let ms = |pct: usize| (ns[(ns.len() - 1) * pct / 100] as f64 / 1000.).round() / 1000.;
    json!({"p50":ms(50),"p95":ms(95),"p99":ms(99),"over_33ms":ns.iter().filter(|&&n|n>33_333_333).count()})
}
impl Scores {
    fn report(&mut self) -> Value {
        json!({
            "trials":self.cases.len(),"finished":self.finished,"points":self.points,
            "attempts":self.attempts,"misses":self.attempts-self.points,"blocked":self.recoveries,
            "frames":self.frames,"missing_frames":self.missing,
            "mean_elapsed_simulation_s":(self.flight_seconds/self.cases.len() as f32*100.).round()/100.,
            "render_ms":latency(&mut self.render),"decision_ms":latency(&mut self.decision),
            "complete_step_ms":latency(&mut self.step),"cases":self.cases
        })
    }
}

fn colour(sensor: &mut Sensor, rgb: &[u8]) -> Input {
    // Reference controller: same warm-colour regions, no network. Estimate
    // bearing by pinhole projection, range by the apparent height in pixels.
    let mut action = Input::default();
    let Some(region) = sensor
        .scan(rgb)
        .iter()
        .max_by_key(|a| a.width() * a.height())
    else {
        return Input {
            turn: 2.06,
            ..Input::default()
        };
    };
    let (x, y) = region.center();
    let yaw = ((x - W as f32 * 0.5) / F).atan();
    let pitch = ((H as f32 * 0.5 - y) / F).atan();
    let range = 1.1 * F / region.height() as f32;
    action.turn = (yaw * 5.1).clamp(-2.65, 2.65);
    action.tilt = (pitch * 5.1).clamp(-1.76, 1.76);
    action.ahead = ((range - 3.05) / 3.4).clamp(0., 1.) * (1. - yaw.abs() * 1.2).clamp(0.18, 1.);
    action.select = yaw.hypot(pitch) < 0.075 && range <= 4.22;
    action
}

fn trial(seed: u32, mode: Mode, frame: &mut Frame, scores: &mut Scores) {
    let world = World::new(seed);
    let mut state = Run::new(&world);
    let mut jitter = Rng(seed ^ 0xae97_23b8);
    state.camera.yaw += jitter.range(-1.3, 1.3);
    state.camera.pitch += jitter.range(-0.22, 0.22);
    let mut pilot = Pilot::default();
    let mut baseline = Sensor::default();
    let mut drops = 0;
    for step in 0..(30 * 42) {
        let tic = Instant::now();
        frame.render(&world, &state);
        scores.render.push(tic.elapsed().as_nanos() as u64);
        let missing = mode == Mode::Drop && step % 11 == 1;
        if missing {
            frame.rgb.fill(0);
            drops += 1;
        }
        let clock = Instant::now();
        let action = if mode == Mode::Colour {
            colour(&mut baseline, &frame.rgb)
        } else {
            pilot.decide(&frame.rgb, DT)
        };
        scores.decision.push(clock.elapsed().as_nanos() as u64);
        if missing {
            assert!(!action.select && action.turn == 0. && action.ahead == 0. && action.tilt == 0.);
        }
        let outcome = state.advance(&world, action, DT);
        if outcome == Outcome::Stuck {
            scores.recoveries += 1;
        }
        if mode != Mode::Colour {
            pilot.feedback(outcome, mode != Mode::Frozen);
        }
        scores.step.push(tic.elapsed().as_nanos() as u64);
        scores.frames += 1;
        if state.finished() {
            break;
        }
    }
    scores.missing += drops;
    scores.points += state.points as u32;
    scores.attempts += state.attempts;
    scores.finished += u32::from(state.finished());
    scores.flight_seconds += state.time;
    if mode == Mode::Frozen {
        assert_eq!(pilot.examples, 0);
    }
    scores.cases.push(json!({
        "seed":seed,"time_s":(state.time*100.).round()/100.,"points":state.points,
        "attempts":state.attempts,"updates":pilot.examples,"changes":pilot.changes
    }));
}

#[test]
#[ignore = "full RGB flight benchmark; use --release --ignored --nocapture"]
fn voxel_report() {
    let count: usize = std::env::var("SHIRO_VOXEL_TRIALS")
        .unwrap_or_else(|_| "16".into())
        .parse()
        .unwrap();
    assert!((1..=100).contains(&count));
    let mut frame = Frame::new();
    let mut modes = [Mode::Adaptive, Mode::Frozen, Mode::Drop, Mode::Colour];
    let mut totals: [Scores; 4] = std::array::from_fn(|_| Scores::default());
    let mut seeds = Rng(88_275_940);
    for i in 0..count {
        let seed = seeds.bits();
        for mode in modes {
            let index = mode as usize;
            trial(seed, mode, &mut frame, &mut totals[index]);
            let last = totals[index].cases.last().unwrap();
            eprintln!("{}/{} {mode:?} {last}", i + 1, count);
        }
        modes.rotate_left(1);
    }
    let report = json!({
        "platform":std::env::consts::OS,"arch":std::env::consts::ARCH,"threads":1,
        "width":W,"height":H,"simulation_hz":30,"limit_s":42,"lamps_per_trial":LAMPS,
        "scope":"CPU render and RGB closed loop, headless, no UI or audio. Random initial bearing and elevation.",
        "largest_warm_region":totals[Mode::Colour as usize].report(),
        "pretrained":totals[Mode::Frozen as usize].report(),
        "pretrained_with_feedback":totals[Mode::Adaptive as usize].report(),
        "feedback_drop_every_11th_frame":totals[Mode::Drop as usize].report(),
    });
    println!("VOXEL_REPORT {report}");
}

#[test]
#[ignore = "cross-check exported weights on a held-out split of the generated views"]
fn voxel_native_evaluation() {
    let Some(path) = std::env::var_os("SHIRO_VOXEL_REPLAY") else {
        return;
    };
    let raw = std::fs::read(path).unwrap();
    let count: usize = std::env::var("SHIRO_VOXEL_WORLDS")
        .unwrap_or_else(|_| "360".into())
        .parse()
        .unwrap();
    let mut positives = 0;
    let mut proposals = 0;
    let mut misses = 0;
    let mut wrong = 0;
    let mut attempted = 0;
    let mut false_activations = 0;
    let mut missed_activations = 0;
    let mut yaw = 0.;
    let mut pitch = 0.;
    let mut speed = 0.;
    for bytes in raw.chunks_exact((INPUT + 8) * 4) {
        let value = |k: usize| f32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap());
        if (value(INPUT + 7) as usize) < count * 9 / 10 {
            continue;
        }
        let data = std::array::from_fn(value);
        let pred = predict(&data, Region::default(), &[0.; 9]);
        let expected = value(INPUT) > 0.5;
        let seen = pred.probability > 0.85;
        let selected = seen && pred.activate > 0.68;
        let ready = value(INPUT + 4) > 0.5;
        proposals += 1;
        misses += i32::from(!seen && expected);
        wrong += i32::from(seen && !expected);
        attempted += i32::from(selected);
        false_activations += i32::from(selected && !ready);
        missed_activations += i32::from(!selected && ready);
        if expected {
            yaw += (pred.yaw - value(INPUT + 1)).abs().to_degrees();
            pitch += (pred.pitch - value(INPUT + 2)).abs().to_degrees();
            speed += (pred.ahead - value(INPUT + 3)).abs();
            positives += 1;
        }
    }
    let result = json!({
        "candidates":proposals,"lantern_candidates":positives,
        "detection_false_positives":wrong,"detection_missed":misses,
        "yaw_mae_deg":yaw/positives as f32,"pitch_mae_deg":pitch/positives as f32,
        "speed_mae_clamped":speed/positives as f32,"activation_attempts":attempted,
        "activation_false_positives":false_activations,"activation_missed":missed_activations,
    });
    println!("VOXEL_NATIVE {result}");
}

#[test]
#[ignore = "native horizon model validation on independent views"]
fn voxel_horizon_evaluation() {
    use super::pilot::inclination;
    use super::vision::PROFILE;
    let Some(path) = std::env::var_os("SHIRO_VOXEL_HORIZON_REPLAY") else {
        return;
    };
    let raw = std::fs::read(path).unwrap();
    assert_eq!(raw.len(), 360 * 36 * (PROFILE + 2) * 4);
    let mut err = Vec::new();
    let mut high = 0;
    let mut reversed = 0;
    for bytes in raw.chunks_exact((PROFILE + 2) * 4) {
        let value = |k: usize| f32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().unwrap());
        if value(PROFILE + 1) < 324. {
            continue;
        }
        let pitch = inclination(&std::array::from_fn(value));
        let target = value(PROFILE);
        if target.abs() > 0.65 {
            high += 1;
            reversed += i32::from(pitch * target <= 0.);
        }
        err.push((pitch - target).abs().to_degrees());
    }
    assert_eq!(err.len(), 36 * 36);
    err.sort_unstable_by(f32::total_cmp);
    let report = json!({"views":err.len(),"mae_deg":err.iter().sum::<f32>()/err.len()as f32,"p95_deg":err[(err.len()-1)*95/100],"extreme":high,"extreme_sign_errors":reversed});
    println!("VOXEL_HORIZON {report}");
}

#[test]
#[ignore = "autopilot after manual control with the camera at the pitch limit"]
fn voxel_handoff() {
    use super::scene::START;
    let mut frame = Frame::new();
    let mut cases = Vec::new();
    let mut wins = 0;
    for i in 0..24 {
        let seed = if i == 0 {
            START
        } else {
            9_851_041 + i * 843_731
        };
        let world = World::new(seed);
        let mut state = Run::new(&world);
        let start = if i % 2 == 0 { 0.77 } else { -0.77 };
        state.camera.pitch = start;
        state.camera.yaw += i as f32 * 0.42;
        let mut pilot = Pilot::default();
        for _ in 0..450 {
            frame.render(&world, &state);
            let action = pilot.decide(&frame.rgb, DT);
            let result = state.advance(&world, action, DT);
            pilot.feedback(result, true);
            if state.points != 0 {
                wins += 1;
                break;
            }
        }
        cases.push(json!({"seed":seed,"pitch_deg":start.to_degrees(),"time_s":state.time,"points":state.points,"attempts":state.attempts}));
    }
    let report = json!({"trials":cases.len(),"limit_s":15,"found":wins,"cases":cases});
    println!("VOXEL_HANDOFF {report}");
}
