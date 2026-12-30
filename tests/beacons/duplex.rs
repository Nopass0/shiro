//! Local synthetic speaker -> native recorder -> private Python ASR -> Rust
//! exercise -> local synthesis -> actual 8 ms software playout callbacks.
//! No desktop capture, physical microphone, audio device or OS input.
use super::*;
use shiro_chase::{
    scene::{Action, FWD},
    trial::Rate,
};
#[path = "scheduling.rs"]
mod scheduling;

fn audible_at(samples: &[[i16; 2]], at: usize) -> bool {
    // A 16 ms window centred on the tick, with exactly the callback's
    // threshold in the left (reply) channel. Never count near-end audio.
    let pos = at * 48;
    let lo = pos.saturating_sub(384).min(samples.len());
    let hi = (pos + 384).min(samples.len());
    samples[lo..hi]
        .iter()
        .filter(|s| s[0].unsigned_abs() > 262)
        .count()
        >= 8
}

#[test]
#[ignore = "needs local voice weights, synthetic microphone and CPU callback lab"]
fn beacon_voice_live() {
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    let machine = scheduling::Machine::restrict();
    let root = std::env::var_os("SHIRO_AUDIO_LAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let folder = std::env::var_os("SHIRO_BEACON_INPUTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new("runs/beacon-audio").to_path_buf());
    let case = std::env::var("SHIRO_BEACON_CASE").unwrap_or_else(|_| "mixed".into());
    let rate = match case.as_str() {
        "mixed" => Rate::Mixed,
        "slow" => Rate::Slow,
        _ => panic!("unsupported scenario"),
    };
    let dest = folder.join(&case);
    let record = std::env::var("SHIRO_BEACON_IMAGES").as_deref() == Ok("1");
    let near = microphone(&folder, &case);
    let total_ms = near.len() / 16;
    let (ctx, mut app) = fixture(Page::Islands);
    let sound = app.sound.clone();
    if machine.is_some() {
        sound.packet_trace.rows.lock().unwrap().reserve(600);
        sound.packet_trace.enabled.store(true, Release);
    }
    let t0 = Instant::now();
    let engine = Worker::open(&root, true, Some(sound.hook()), ctx.clone()).unwrap();
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    assert!(engine.send(json!({"cmd":"warm"})));
    let speaker = wait_for(&engine, "speaker");
    assert_eq!(speaker["rate"], 24000);
    if machine.is_some() {
        assert_eq!(speaker["processor_limit"], 2);
    }
    setup(&engine, &sound, 1);
    let ready = wait_for(&worker, "ready");
    let cold = ms(t0.elapsed());
    app.root = root;
    app.state.mood = ready["mood"].clone();
    app.state.generation = 1;
    app.state.token = 1;
    app.state.mic = true;
    app.state.input_ready = true;
    app.state.talk = true;
    app.state.lab_playout = true;
    app.state.practice_speak = true;
    let sender = engine.sender.clone();
    app.engine = Some(engine);
    app.worker = Some(worker);
    assert!(app.post(json!({"cmd":"inputs","mic":true,"system":false})));
    let mut frames = vec![];
    let viewport = egui::vec2(W as f32, H as f32);
    for _ in 0..2 {
        let f = draw(&ctx, &mut app, viewport, vec![]);
        if record {
            frames.push((0, f));
        }
    }
    let origin = Instant::now() + Duration::from_millis(36);
    let load = machine
        .as_ref()
        .map(|_| scheduling::load(origin, Duration::from_millis(total_ms as u64)));
    let io = thread::spawn(move || stream(sound, sender, near, origin, 0.19, None));
    let mut peak = Duration::ZERO;
    realtime(0, origin, &mut peak);
    app.voxel.set_race_guard(&app.sound.simulation_stop);
    app.voxel.test_beacon_run(rate);
    app.sync_race();
    let scope = app.isolated_run();
    assert_ne!(scope, 0);
    let mut timeline = vec![];
    let mut observed = vec![];
    let mut warning = vec![];
    let mut heard = 0;
    let mut next = 0;
    let mut halted = None;
    let mut cancelled = None;
    let generation = app.sound.simulation_stop.load(Acquire);
    while origin.elapsed() < Duration::from_millis(total_ms as u64) {
        let t = origin.elapsed().as_millis() as usize;
        if app.sound.simulation_stop.load(Acquire) != generation && cancelled.is_none() {
            cancelled = Some(t);
        }
        if t < next {
            thread::sleep(Duration::from_millis((next - t).min(4) as u64));
            continue;
        }
        let paint = Instant::now();
        let output = draw(&ctx, &mut app, viewport, vec![]);
        let render = ms(paint.elapsed());
        if record {
            frames.push((t, output));
        }
        let end = origin.elapsed().as_millis() as usize;
        let current = app.voxel.active_race();
        if halted.is_none() && current == 0 {
            halted = Some(end);
        }
        if heard < app.state.race_chat.heard.len() {
            for (raw, vote) in &app.state.race_chat.heard[heard..] {
                observed.push(json!([t, end, raw, vote]));
            }
            heard = app.state.race_chat.heard.len();
        }
        if !app.state.warning.is_empty() && warning.last() != Some(&app.state.warning) {
            warning.push(app.state.warning.clone());
        }
        timeline.push(json!([
            t,
            render,
            app.voxel.brief(),
            app.voxel.race_assessment(),
            app.state.partial,
            app.state.emitting,
            app.sound.held(),
            app.sound.queued()
        ]));
        next = (t / 50 + 1) * 50;
    }
    let (mix, callbacks) = io.join().unwrap();
    let applied_load = load.map(|l| l.join().unwrap());
    app.tick();
    let trace = app.voxel.test_beacon_samples();
    let mut voice_move = 0;
    let mut voice_jump = 0;
    let mut stale = 0;
    let mut later = 0;
    let mut rows = vec![];
    for &(time, s, wall) in &trace {
        let t = ms(time.saturating_duration_since(origin));
        let playing = audible_at(&mix, t.round() as usize);
        let action = s.action;
        let together = action.keys & FWD != 0 && action.yaw.abs() >= 0.6;
        voice_move += usize::from(playing && together);
        voice_jump += usize::from(playing && action.mixed());
        stale += usize::from(!s.fresh && action != Action::default());
        later +=
            usize::from(halted.is_some_and(|h| t > h as f64 + 1.) && action != Action::default());
        rows.push(json!([
            t,
            s.tick,
            s.round,
            s.goal,
            s.fresh,
            s.revision,
            s.applied,
            action.keys,
            action.yaw,
            action.pitch,
            playing,
            s.hits,
            s.jumps,
            s.mistakes,
            s.changes,
            s.decision_us,
            wall
        ]));
    }
    let summary = json!({"voice_forward_turn":voice_move,"voice_takeoff_turn":voice_jump,
        "early_stop_count":app.state.race_chat.early_stop_count,
        "stale_action":stale,"post_stop":later,"ticks":trace.len(),"halted_ms":halted,
        "lost_capture":app.sound.lost_capture.load(Acquire),
        "lost_transport":app.sound.lost_transport.load(Acquire),
        "lost_output":app.sound.lost_output.load(Acquire),
        "cancel_seen_ms":cancelled,"last":app.voxel.brief(),"worked":app.voxel.race_assessment()});
    let data = json!({"scenario":case,"cold_ms":cold,"speaker":speaker,"length_ms":total_ms,
        "audio":callbacks,"summary":summary,"heard":observed,"warning":warning,
        "probe":std::env::var("SHIRO_BEACON_PROBE").ok(),
        "load":applied_load,
        "packet_priority":app.sound.packet_trace.priority.load(Acquire),
        "packet_delay_us":&*app.sound.packet_trace.rows.lock().unwrap(),
        "columns":["ready_ms","tick","round","goal","fresh","revision","applied","keys","yaw",
          "pitch","reply_audio","hits","jumps","mistakes","goal_changes","last_choice_us","cycle_us"],
        "motion":rows,"screen":timeline,
        "messages":app.state.lines.iter().map(|l|(&l.body,l.user)).collect::<Vec<_>>()});
    fs::create_dir_all(&dest).unwrap();
    fs::write(dest.join("result.json"), serde_json::to_vec(&data).unwrap()).unwrap();
    save_recording(&dest, &mix);
    println!("{} {} {} {}", case, summary, data["heard"], data["warning"]);
    if record {
        screenshots(&ctx, frames, &dest);
    }
    if machine.is_some() {
        assert!(data["packet_delay_us"].as_array().unwrap().len() > 200);
        let raised = matches!(data["probe"].as_str(), Some("priority" | "both"));
        assert_eq!(data["packet_priority"], i32::from(raised));
    }
    assert_eq!((stale, later), (0, 0));
    assert!(halted.is_some() && cancelled.is_some() && app.voxel.active_race() == 0);
    assert!(voice_move > 0 && trace.iter().any(|r| r.1.action.mixed()));
    assert!(trace.iter().any(|r| r.1.hits > 0 && r.1.changes > 0));
    assert!(warning.is_empty());
    let ids: Vec<_> = observed.iter().filter_map(|r| r[3].as_u64()).collect();
    if rate == Rate::Slow {
        assert_eq!(ids, vec![104, 110]);
    } else {
        assert_eq!(ids, vec![108, 103, 109, 104]);
    }
}

#[test]
fn early_stop_is_bound_to_an_open_turn_and_to_one_simulation() {
    let (_ctx, mut app) = fixture(Page::Islands);
    app.state.generation = 17;
    app.sound.set_input(17);
    app.state.mic = true;
    app.voxel.set_race_guard(&app.sound.simulation_stop);
    app.voxel.test_beacon_run(Rate::Slow);
    let race = app.isolated_run();
    assert_ne!(race & (1 << 52), 0);
    app.state.race_chat.session_sent = race;
    let msg = json!({"event":"race_brake","generation":17,"id":7,"race":race});
    let guard = app.sound.simulation_stop.load(Acquire);
    app.audio_event(msg.clone());
    app.audio_event(json!({"event":"voicing","generation":17,"id":7}));
    assert_eq!(app.state.race_chat.listening_session, race);
    for (field, value) in [("generation", 16), ("id", 6), ("id", 8), ("race", 4), ("race",race+1)] {
        let mut other = msg.clone();
        other[field] = value.into();
        app.audio_event(other);
        let mut omitted = msg.clone();
        omitted[field] = Value::Null;
        app.audio_event(omitted);
    }
    app.state.pending = true;
    app.audio_event(msg.clone());
    app.state.pending = false;
    app.state.mic = false;
    app.audio_event(msg.clone());
    app.state.mic = true;
    app.state.closed_turn = 7;
    app.audio_event(msg.clone());
    app.state.closed_turn = 6;
    app.state.race_chat.session_sent = 0;
    app.audio_event(msg.clone());
    app.state.race_chat.session_sent = race;
    assert_eq!(app.sound.simulation_stop.load(Acquire), guard);
    app.audio_event(msg.clone());
    assert_eq!(app.voxel.active_race(), 0);
    app.audio_event(msg);
    assert_eq!(app.sound.simulation_stop.load(Acquire), guard+1);
    assert_eq!(app.state.race_chat.early_stop_count, 1);
    assert_eq!(app.state.listening_turn, 7);
    assert_eq!(app.state.closed_turn, 6);
    assert!(!app.state.halt.stopped());
}
