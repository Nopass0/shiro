//! Smoke test for simultaneous simulation, local synthesis and recognition.
//! Neither OS input injection nor physical microphone or speaker access.
use super::*;
use crate::pages::layout_tests::{draw, fixture};
use crate::Page;
use image::{
    codecs::png::{CompressionType, FilterType, PngEncoder},
    ExtendedColorType, ImageEncoder,
};
use std::path::PathBuf;

const W: usize = 1184;
const H: usize = 838;
#[path = "../tests/agenda/live.rs"]
mod agenda;
#[path = "../tests/beacons/duplex.rs"]
mod beacons;
#[path = "../tests/deskwork/mail/paint.rs"]
mod paint;

fn microphone(folder: &Path, case: &str) -> Vec<i16> {
    let b = fs::read(folder.join(format!("{case}.pcm"))).unwrap();
    assert!(b.len() <= 16000 * 2 * 18 && b.len() % (128 * 2) == 0);
    b.chunks_exact(2)
        .map(|v| i16::from_le_bytes([v[0], v[1]]))
        .collect()
}

// Like the device, this thread never calls a network or the UI.
fn stream(
    s: Arc<Sound>,
    sender: Sender,
    near: Vec<i16>,
    clock: Instant,
    echo_gain: f32,
    followup: Option<Vec<i16>>,
) -> (Vec<[i16; 2]>, Value) {
    let mut rec = Recorder::new(48000, false, s.clone(), packets(&s, sender));
    let mut out = [0f32; TICK];
    let mut mix = Vec::with_capacity(near.len() * 3);
    let mut player = Player::open();
    let mut random = 1936021u32;
    let mut history = [0f32; 8192];
    let mut held_at = vec![];
    let mut hold = false;
    let mut peak = Duration::ZERO;
    let mut start = vec![];
    let mut dips = vec![];
    let mut reduced = false;
    let mut trigger = None;
    let mut last = None;
    let mut late = 0;
    let mut tardy = Vec::with_capacity(near.len() / 128);
    let mut cost = Vec::with_capacity(near.len() / 128);
    for tick in 0..near.len() / 128 {
        realtime(tick, clock, &mut peak);
        let start_tick = Instant::now();
        let behind = start_tick.saturating_duration_since(clock + STEP * tick as u32);
        tardy.push(ms(behind));
        if behind > STEP {
            late += 1;
        }
        let muted = s.held();
        if hold != muted {
            hold = muted;
            held_at.push((tick * 8, muted));
        }
        player.render(&s, &mut out, 1, 48000, muted, |x| x);
        if (player.level < 0.95) != reduced {
            reduced = !reduced;
            dips.push((tick * 8, reduced));
        }
        if out.iter().any(|&v| v.abs() > 0.008) {
            if last.is_none_or(|t| tick - t >= 20) {
                start.push(tick * 8);
            }
            last = Some(tick);
        }
        // The second *input* follows the client's first audible playback.
        // Never reveal its transcript, or even its time, to either worker.
        if followup.is_some() && trigger.is_none() && (!start.is_empty() || tick >= 1875) {
            trigger = Some(tick + 48);
        }
        let start_at = trigger.map(|n| n * 128).unwrap_or(usize::MAX);
        for (i, &v) in out.iter().enumerate() {
            let t = tick * TICK + i;
            let read = |n| history[(t + 8192 - n) % 8192];
            let echo = echo_gain * (read(3120) + 0.29 * read(3432) - 0.125 * read(4416));
            let at = t / 3;
            let x = if at < start_at {
                near[at]
            } else {
                followup
                    .as_deref()
                    .and_then(|q| q.get(at - start_at))
                    .copied()
                    .unwrap_or_default()
            };
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((random >> 16) as i32 - 32768) as f32 * 2.6e-8;
            history[t % 8192] = v;
            rec.push(echo + noise + x as f32 / 32768.);
            mix.push([(v.clamp(-1., 1.) * 32767.) as i16, x]);
        }
        cost.push(ms(start_tick.elapsed()));
    }
    (
        mix,
        json!({"callback_late_ms":tardy,"callback_cost_ms":cost,"late_callbacks":late,"peak_late_ms":ms(peak),"held":held_at,
                "active_audio_ms":start,"last_audio_ms":last.map(|t|(t+1)*8),
                "dips":dips,"native_hints":s.native_hints.load(Acquire),"max_backlog":s.transport_trace.load(Acquire),
                "echo_coefficient":echo_gain,"second_packet_ms":trigger.map(|n|n*8)}),
    )
}

fn save_recording(dst: &Path, channels: &[[i16; 2]]) {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 48000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut out = hound::WavWriter::create(dst.join("session.wav"), spec).unwrap();
    for pair in channels {
        for &x in pair {
            out.write_sample(x).unwrap();
        }
    }
    out.finalize().unwrap();
}

fn screenshots(ctx: &egui::Context, frames: Vec<(usize, egui::FullOutput)>, dst: &Path) {
    let mut r = paint::Raster::default();
    let mut next = 0;
    for (i, (t, f)) in frames.into_iter().enumerate() {
        r.update(&f.textures_delta);
        if t >= next || i == 0 {
            let img = r.paint(ctx, &f);
            let rgb: Vec<u8> = img
                .pixels
                .iter()
                .flat_map(|p| [p.r(), p.g(), p.b()])
                .collect();
            let file = fs::File::create(dst.join(format!("f{t:06}.png"))).unwrap();
            PngEncoder::new_with_quality(file, CompressionType::Fast, FilterType::Sub)
                .write_image(&rgb, W as u32, H as u32, ExtendedColorType::Rgb8)
                .unwrap();
            next = t + 39;
        }
        r.finish(&f.textures_delta);
    }
}

#[test]
#[ignore = "requires the local voice, independent speaker and device callback lab"]
fn race_voice_live() {
    let root = std::env::var_os("SHIRO_AUDIO_LAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let case = std::env::var("SHIRO_RACE_CASE").unwrap_or_else(|_| "race".into());
    assert!(matches!(
        case.as_str(),
        "race" | "stop" | "talk" | "ears" | "thought" | "plan" | "sum" | "name" | "story" | "turn"
    ));
    let dest = std::env::var_os("SHIRO_RACE_OUTPUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new("runs/race-audio").join(&case));
    let record = std::env::var("SHIRO_RACE_IMAGES").as_deref() == Ok("1");
    let gain = std::env::var("SHIRO_RACE_ECHO")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.19);
    assert!((0.0..=0.8).contains(&gain));
    let near = microphone(Path::new("runs/race-audio"), &case);
    let total_ms = near.len() / 16;
    let (ctx, mut app) = fixture(Page::Islands);
    let sound = app.sound.clone();
    let t_init = Instant::now();
    let engine = Worker::open(&root, true, Some(sound.hook()), ctx.clone()).unwrap();
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    assert!(engine.send(json!({"cmd":"warm"})));
    let speaker = wait_for(&engine, "speaker");
    assert_eq!(speaker["rate"], 24000);
    setup(&engine, &sound, 1);
    let ready = wait_for(&worker, "ready");
    let cold = ms(t_init.elapsed());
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
    let optics = std::env::var("SHIRO_RACE_OPTICS").ok();
    let delay = std::env::var("SHIRO_RACE_LAG")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    assert!(delay <= 2);
    app.voxel.test_race_options(delay, true);
    let adapt = std::env::var("SHIRO_RACE_ADAPT").as_deref() == Ok("1");
    if let Some(mode) = &optics {
        app.voxel.test_optics(mode, adapt);
    }
    let threaded = std::env::var("SHIRO_RACE_THREAD").as_deref() != Ok("0");
    let pause_ms = std::env::var("SHIRO_RACE_FREEZE_MS")
        .ok()
        .and_then(|x| x.parse::<u64>().ok())
        .unwrap_or(0)
        .min(1500);
    let mut freeze = vec![];
    app.voxel.test_race_thread(threaded);
    app.voxel.test_race_sampler(true);
    let mut frames = vec![];
    let viewport = egui::vec2(W as f32, H as f32);
    for _ in 0..2 {
        let f = draw(&ctx, &mut app, viewport, vec![]);
        if record {
            frames.push((0, f));
        }
    }
    let origin = Instant::now() + Duration::from_millis(30);
    let io = thread::spawn(move || stream(sound, sender, near, origin, gain, None));
    let mut peak = Duration::ZERO;
    realtime(0, origin, &mut peak);
    app.ask("Ши́ро, запусти слалом", false);
    let mut timeline = vec![];
    let mut captions = vec![];
    let mut warning = vec![];
    let mut ambient = vec![];
    let mut events = vec![];
    let mut seen_turns = 0;
    let mut t_prev = 0;
    let mut next = 0;
    let mut prev = String::new();
    let mut largest = 0;
    while origin.elapsed() < Duration::from_millis(total_ms as u64 + 20) {
        let t = origin.elapsed().as_millis() as usize;
        if pause_ms > 0 && freeze.len() < 3 && t >= [2020, 5100, 8830][freeze.len()] {
            thread::sleep(Duration::from_millis(pause_ms));
            freeze.push([t, origin.elapsed().as_millis() as usize]);
            continue;
        }
        if t >= next {
            let repaint = Instant::now();
            let f = draw(&ctx, &mut app, viewport, vec![]);
            let draw_ms = ms(repaint.elapsed());
            if record {
                frames.push((t, f));
            }
            let info = app.voxel.test_race_stats();
            let summary = app.voxel.brief();
            let stage = app.voxel.race_assessment();
            let c = app.voxel.race_context();
            let caption = if !app.state.partial.is_empty() {
                format!("Ты   ·   {}", app.state.partial)
            } else if app.state.race_chat.comment == Some(app.state.id)
                && !app.state.status.is_empty()
            {
                format!("Ши́ро   ·   {}", app.state.status)
            } else {
                app.state.race_chat.caption.clone()
            };
            if prev != caption {
                captions.push(json!([t, caption]));
                prev = caption;
            }
            if seen_turns < app.state.race_chat.heard.len() {
                for (word, vote) in &app.state.race_chat.heard[seen_turns..] {
                    events.push(json!([t, word, vote, info[0]]));
                }
                seen_turns = app.state.race_chat.heard.len();
            }
            if !app.state.warning.is_empty() && warning.last() != Some(&app.state.warning) {
                warning.push(app.state.warning.clone());
            }
            if let Some(label) = app.state.events.front() {
                if ambient.last() != Some(label) {
                    ambient.push(label.clone());
                }
            }
            let turn = &app.state.mood["expression"];
            timeline.push(json!({"ms":t,"draw_ms":draw_ms,"stats":info,"state":stage,"race":c,"summary":summary,
                "held":app.sound.held(),"queued":app.sound.queued(),"token":app.state.token,
                "turn":app.state.listening_turn,"activity":turn["intent"],"style":turn["delivery"],"tone":turn["tone"],"speaking":app.state.emitting}));
            largest = largest.max(t - t_prev);
            t_prev = t;
            next = ((t / 25) + 1) * 25;
        } else {
            thread::sleep(Duration::from_millis((next - t).min(4) as u64));
        }
    }
    let (mix, callbacks) = io.join().unwrap();
    app.tick();
    let samples = app.voxel.test_race_sampler(false).unwrap();
    assert_eq!(samples.len(), app.voxel.test_race_stats()[0] as usize);
    let mut report = json!({"scenario":case,"cold_ms":cold,"moves":samples,"parallel":threaded,"stalls_ms":freeze,"length_ms":total_ms,"speaker":speaker,"max_ui_gap_ms":largest,
        "frames":timeline,"labels":captions,"heard":events,"warning":warning,
        "audio":callbacks,"scores":app.voxel.test_race_stats(),"last":app.voxel.brief(),
        "events":ambient,"messages":app.state.lines.iter().map(|l|(&l.body,l.user)).collect::<Vec<_>>()});
    if let Some(mode) = &optics {
        let rows = app.voxel.test_optical_record().unwrap();
        let together = rows
            .windows(2)
            .filter(|pair| {
                let r = pair[1];
                r[5] > pair[0][5] && (r[6] as u8) & 33 == 33 && r[7].abs() >= 1.
            })
            .count();
        report["optics"] = json!({
            "mode":mode,"delay_ms":delay*50,"adapt":adapt,
            "run_turn_takeoff":together,
            "columns":["tick","sensitivity","estimate","goal","gates","jumps","mask","yaw","pitch","gusts","knocks","faults"],
            "rows":rows
        });
    }
    fs::create_dir_all(&dest).unwrap();
    save_recording(&dest, &mix);
    fs::write(
        dest.join("result.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    for k in [
        "scores",
        "last",
        "heard",
        "warning",
        "events",
        "messages",
        "max_ui_gap_ms",
    ] {
        println!("{case} {k} {}", report[k]);
    }
    println!("{case} held {}", report["audio"]["held"]);
    if record {
        screenshots(&ctx, frames, &dest);
    }
    assert!(warning.is_empty(), "{warning:?}");
    assert!(!app.state.busy && !app.state.pending && !app.sound.held());
    assert!(mix.iter().any(|v| v[0].unsigned_abs() > 2500));
    assert!(!events.is_empty());
    assert!(!callbacks["held"].as_array().unwrap().is_empty());
    assert!(app.voxel.test_race_stats()[2] > 10);
    if optics.is_some() {
        let rows = report["optics"]["rows"].as_array().unwrap();
        assert_eq!(rows.len(), samples.len());
        assert!(rows.windows(2).any(|w| w[0][1] != w[1][1]));
        if adapt {
            assert!(rows.iter().any(|row| row[2].as_f64().unwrap() != 1.));
        }
    }
    if case == "stop" {
        assert!(!app.voxel.active() && app.voxel.brief()[0] < 6);
        assert_eq!(app.voxel.test_race_stats()[4], 0);
    }
}

/// Two real client workers, a timed microphone signal, and the regular chat tab.
/// Capture textures on the UI thread and encode images *after* playout.
#[test]
#[ignore = "requires voice, hearing, GGUF, and benchmark/near-end fixtures"]
fn conversation_live() {
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    let root = std::env::var_os("SHIRO_AUDIO_LAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let case = std::env::var("SHIRO_MIC_DEMO").unwrap();
    let guide = matches!(
        case.as_str(),
        "cliphelp"
            | "freezehelp"
            | "inboxhelp"
            | "lockhelp"
            | "deskhelp"
            | "movehelp"
            | "folderhelp"
    );
    let facts = matches!(case.as_str(), "recalltime" | "recallmove" | "recallpet");
    let conversation = matches!(case.as_str(), "voiceart" | "voicepitch" | "voicework");
    assert!(guide || facts || conversation || matches!(case.as_str(), "caption" | "interrupt"));
    let dest = std::env::var_os("SHIRO_CHAT_OUTPUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new("runs/race-audio").join(&case));
    fs::create_dir_all(&dest).unwrap();
    let mic = std::env::var_os("SHIRO_CHAT_MIC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("runs/race-audio"));
    let mut near = microphone(&mic, &case);
    let followup = if case == "interrupt" || facts || conversation {
        let metadata: Value =
            serde_json::from_slice(&fs::read(mic.join(format!("{case}.json"))).unwrap()).unwrap();
        let time = metadata["items"][1]["t_ms"].as_u64().unwrap() as usize;
        assert!((5200..=11000).contains(&time) && time * 16 < near.len());
        let samples = near.split_off(time * 16);
        near.resize(16 * 22000, 0);
        Some(samples)
    } else {
        // Long spoken operators must finish before we close the real worker.
        if matches!(
            case.as_str(),
            "inboxhelp" | "cliphelp" | "freezehelp" | "movehelp" | "folderhelp"
        ) {
            near.resize(16 * 24000, 0);
        }
        None
    };
    let total_ms = near.len() / 16;
    let (ctx, mut app) = fixture(Page::Chat);
    let sound = app.sound.clone();
    let t_init = Instant::now();
    let engine = Worker::open(&root, true, Some(sound.hook()), ctx.clone()).unwrap();
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    assert!(engine.send(json!({"cmd":"warm"})));
    let speaker = wait_for(&engine, "speaker");
    assert_eq!(speaker["rate"], 24000);
    setup(&engine, &sound, 1);
    let ready = wait_for(&worker, "ready");
    let cold = ms(t_init.elapsed());
    if facts {
        // Do not send any user utterance, hint or transcript to either worker.
        assert_eq!(ready["persistent"], false);
        assert!(worker.send(json!({"cmd":"archive","enabled":true,"id":0})));
        let accepted = wait_for(&worker, "answer");
        assert_eq!(accepted["status"], "done");
        app.state.episode_mic = true;
    }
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
    assert!(app.send_audio(json!({"cmd":"support","generation":1,"chat":true})));

    let viewport = egui::vec2(W as f32, H as f32);
    let mut frames = vec![];
    for _ in 0..2 {
        frames.push((0, draw(&ctx, &mut app, viewport, vec![])));
    }
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(5) {
        app.tick();
        thread::sleep(Duration::from_millis(16));
    }
    assert!(app.state.lines.is_empty());
    let origin = Instant::now() + Duration::from_millis(30);
    let io = thread::spawn(move || stream(sound, sender, near, origin, 0.09, followup));
    let mut next = 100;
    let mut log = vec![];
    let mut seen = Value::Null;
    let mut answered = 0;
    let mut requests = 0;
    let mut results = Vec::new();
    let mut peak = Duration::ZERO;
    realtime(0, origin, &mut peak);
    while origin.elapsed().as_millis() < total_ms as u128 {
        app.tick();
        let t = origin.elapsed().as_millis() as usize;
        let st = &app.state;
        let state = json!({"partial":st.partial,"busy":st.busy,"status":st.status,
            "spoken":st.spoken,"warning":st.warning,"prefill":st.prefill_turn,
            "lines":st.lines.len(),"token":st.token});
        if seen != state {
            log.push(json!({"ms":t,"state":state}));
            seen = state;
        }
        let users = st.lines.iter().filter(|line| line.user).count();
        requests = requests.max(users);
        if st.lines.len() - users > answered {
            answered = st.lines.len() - users;
            results.push(json!({"ms":t,"stats":st.result["stats"],"route":st.result["route"],
                "status":st.result["status"],"source":st.result["source"],"evidence":st.result["evidence"],
                "voice_text":st.result["voice_text"],"op":st.result["episode_op"],"from":st.result["episode_id"],
                "detail":st.result["episode_detail"],"text":st.result["text"],"model_ms":st.result["ms"],
                "topic":st.result["dialogue_topic"],"transition":st.result["dialogue_move"],
                "plan":st.result["dialogue_tokens"],
                "style":st.mood["style"],"rate":st.mood["rate"],"expression":st.mood["expression"]}));
        }
        assert_ne!(st.result["status"], "confirm");
        if t >= next {
            frames.push((t, draw(&ctx, &mut app, viewport, vec![])));
            next = t + 240;
        }
        thread::sleep(Duration::from_millis(4));
    }
    let (mix, callbacks) = io.join().unwrap();
    save_recording(&dest, &mix);
    let lines = app
        .state
        .lines
        .iter()
        .map(|line| json!({"user":line.user,"text":line.body,"info":line.info}))
        .collect::<Vec<_>>();
    let lost = json!({"capture":app.sound.lost_capture.load(Acquire),
                      "transport":app.sound.lost_transport.load(Acquire),
                      "output":app.sound.lost_output.load(Acquire)});
    let data = json!({"case":case,"total_ms":total_ms,"events":log,"cold_ms":cold,"warmup_ms":5000,
                     "callbacks":callbacks,"answers":results,"lines":lines,"lost":lost,
                     "warning":app.state.warning});
    fs::write(dest.join("result.json"), serde_json::to_vec(&data).unwrap()).unwrap();
    println!("{} {}", data["lines"], data["answers"]);
    let warning = app.state.warning.clone();
    drop(app);
    if std::env::var("SHIRO_CHAT_IMAGES").as_deref() != Ok("0") {
        screenshots(&ctx, frames, &dest);
    }
    assert!(warning.is_empty(), "{warning}");
    assert_eq!(lost, json!({"capture":0,"transport":0,"output":0}));
    if guide {
        let key = match case.as_str() {
            "lockhelp" => "help.lock",
            "deskhelp" => "help.switchdesk",
            "cliphelp" => "help.history",
            "freezehelp" => "help.freeze",
            "movehelp" => "help.move",
            "folderhelp" => "help.properties",
            _ => "help.mailattach",
        };
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["source"], "guide");
        assert_eq!(results[0]["route"], "chat");
        assert_eq!(results[0]["evidence"], key);
        if matches!(
            case.as_str(),
            "inboxhelp" | "cliphelp" | "lockhelp" | "deskhelp" | "movehelp" | "folderhelp"
        ) {
            assert!(results[0]["voice_text"].is_string());
        }
    }
    if facts {
        assert_eq!(requests, 3);
        assert_eq!(results.len(), 3);
        for entry in &results {
            assert_eq!(entry["source"], "episode");
            assert_eq!(entry["status"], "done");
            assert_eq!(entry["route"], "chat");
        }
        assert_eq!(results[2]["op"], "read");
        let (id, word) = match case.as_str() {
            "recalltime" => (2, "восемь"),
            "recallmove" => (2, "шесть"),
            _ => (1, "барсик"),
        };
        assert_eq!(results[2]["from"], id);
        assert!(results[2]["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains(word));
        assert!(callbacks["held"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v[1] == true));
    }
    if conversation {
        let (topic, transitions) = match case.as_str() {
            "voiceart" => ("drawing", ["open", "easier", "other"]),
            "voicepitch" => ("speech", ["open", "doubt", "why"]),
            _ => ("work", ["open", "listen", "thanks"]),
        };
        assert_eq!(requests, 3);
        assert_eq!(results.len(), 3);
        for (entry, goal) in results.iter().zip(transitions) {
            assert_eq!(entry["route"], "chat");
            assert_eq!(entry["status"], "done");
            assert_eq!(entry["source"], "dialogue");
            assert_eq!(entry["topic"], topic);
            assert_eq!(entry["transition"], goal);
            assert_eq!(entry["plan"].as_array().unwrap().len(), 5);
        }
        assert!(callbacks["held"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v[1] == true));
    }
    assert!(requests >= if case == "interrupt" { 2 } else { 1 });
    assert!(answered >= 1);
    assert!(callbacks["last_audio_ms"].is_number());
}

#[test]
#[ignore = "file + recorded test speech, microphone echo and the local Shiro mixer"]
fn document_duplex_live() {
    use crate::pages::layout_tests::text_rect;
    use egui::{Event, Modifiers, PointerButton};
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    let root = std::env::var_os("SHIRO_AUDIO_LAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let dest =
        PathBuf::from(std::env::var_os("SHIRO_READ_SPEECH").expect("test output path required"));
    fs::create_dir_all(&dest).unwrap();
    // Local file access intentionally rejects a relative directory on Windows.
    let file = std::env::current_dir()
        .unwrap()
        .join(&dest)
        .join("Сводка.txt");
    fs::write(&file,"Проект «Сокол». Бюджет 84 300 рублей. Потрачено 52 410 рублей. Проект «Сокол 2». Бюджет 84 390 рублей.\nОбед в 13:30.\n").unwrap();
    let dir = std::env::var_os("SHIRO_READ_MIC")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new("runs/race-audio").to_owned());
    let clarify = std::env::var("SHIRO_READ_CLARIFY").as_deref() == Ok("1");
    let scenario = if clarify { "clarifydoc" } else { "document" };
    let mut near = microphone(&dir, scenario);
    let card: Value =
        serde_json::from_slice(&fs::read(dir.join(format!("{scenario}.json"))).unwrap()).unwrap();
    let time = card["items"][1]["t_ms"].as_u64().unwrap() as usize;
    assert!((5200..=11000).contains(&time) && time * 16 < near.len());
    let followup = near.split_off(time * 16);
    near.resize(16 * 15600, 0);
    let (ctx, mut app) = fixture(Page::Chat);
    let sound = app.sound.clone();
    let init = Instant::now();
    let engine = Worker::open(&root, true, Some(sound.hook()), ctx.clone()).unwrap();
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    assert!(engine.send(json!({"cmd":"warm"})));
    assert_eq!(wait_for(&engine, "speaker")["rate"], 24000);
    setup(&engine, &sound, 1);
    let ready = wait_for(&worker, "ready");
    let cold = ms(init.elapsed());
    app.root = root;
    app.state.mood = ready["mood"].clone();
    app.state.ready = true;
    app.state.generation = 1;
    app.state.token = 1;
    app.state.mic = true;
    app.state.input_ready = true;
    app.state.talk = true;
    app.state.lab_playout = true;
    let sender = engine.sender.clone();
    app.engine = Some(engine);
    app.worker = Some(worker);
    assert!(app.post(json!({"cmd":"inputs","mic":true,"system":false})));
    assert!(app.send_audio(json!({"cmd":"support","generation":1,"chat":true})));
    let size = egui::vec2(W as f32, H as f32);
    app.state.reader.audio_fixture(file, &ctx, &app.state.halt);
    let mut frames = vec![];
    for _ in 0..3 {
        frames.push((0, draw(&ctx, &mut app, size, vec![])));
    }
    let pos = text_rect(
        &frames.last().unwrap().1,
        "Отвечать вслух на вопросы с микрофона",
    )
    .center();
    for pressed in [true, false] {
        frames.push((
            0,
            draw(
                &ctx,
                &mut app,
                size,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            ),
        ));
    }
    assert_eq!(app.state.reader.test_log()["enabled"], true);
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(3) {
        app.tick();
        thread::sleep(Duration::from_millis(8));
    }
    let origin = Instant::now() + Duration::from_millis(30);
    let io = thread::spawn(move || stream(sound, sender, near, origin, 0.09, Some(followup)));
    let mut next = 0;
    let mut peak = Duration::ZERO;
    let mut seen = Value::Null;
    let mut log = Vec::new();
    let mut quotes = Vec::new();
    realtime(0, origin, &mut peak);
    while origin.elapsed().as_millis() < 15600 {
        let t = origin.elapsed().as_millis() as usize;
        if t >= next || app.state.reader.working() {
            frames.push((t, draw(&ctx, &mut app, size, vec![])));
            next = t + 150;
        } else {
            app.tick();
        }
        let st = &app.state;
        let read = st.reader.test_log();
        let state = json!({"reader":read,"partial":st.partial,"busy":st.busy,"warning":st.warning,
            "emitting":st.emitting,"token":st.token,"events":st.race_chat.heard.len()});
        if state != seen {
            if let Some(q) = read["quote"].as_str() {
                if quotes.last().is_none_or(|p: &String| p != q) {
                    quotes.push(q.to_owned());
                }
            }
            log.push(json!({"ms":t,"state":state}));
            seen = state;
        }
        assert!(st.lines.is_empty() && st.target.is_none() && st.result["status"] != "confirm");
        thread::sleep(Duration::from_millis(5));
    }
    let (mix, callbacks) = io.join().unwrap();
    save_recording(&dest, &mix);
    let data = json!({"case":scenario,"cold_ms":cold,"total_ms":15600,"callbacks":callbacks,"events":log,
        "heard":app.state.race_chat.heard,"quotes":quotes,"speaker":card["speaker"]});
    fs::write(dest.join("result.json"), serde_json::to_vec(&data).unwrap()).unwrap();
    println!(
        "{} {} {}",
        data["heard"], data["quotes"], callbacks["active_audio_ms"]
    );
    let warning = app.state.warning.clone();
    app.close_reader();
    assert_eq!(app.state.reader.test_log()["enabled"], false);
    drop(app);
    screenshots(&ctx, frames, &dest);
    assert!(warning.is_empty(), "{warning}");
    if clarify {
        assert_eq!(quotes, ["84 390 рублей"]);
        assert!(log.iter().any(|v| v["state"]["reader"]["choices"]
            .as_array()
            .is_some_and(|l| l.len() == 2)));
    } else {
        assert_eq!(quotes, ["84 300 рублей", "52 410 рублей"]);
    }
    assert!(callbacks["second_packet_ms"]
        .as_u64()
        .is_some_and(|v| v < 10000));
    assert!(
        callbacks["last_audio_ms"].as_u64().unwrap()
            > callbacks["second_packet_ms"].as_u64().unwrap() + 2450
    );
}
