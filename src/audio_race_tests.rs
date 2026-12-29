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
        if out.iter().any(|&v| v.abs() > 0.008) {
            if last.is_none_or(|t| tick - t >= 20) {
                start.push(tick * 8);
            }
            last = Some(tick);
        }
        for (i, &v) in out.iter().enumerate() {
            let t = tick * TICK + i;
            let read = |n| history[(t + 8192 - n) % 8192];
            let echo = echo_gain * (read(3120) + 0.29 * read(3432) - 0.125 * read(4416));
            let x = near[t / 3];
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
                "echo_coefficient":echo_gain}),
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
    app.voxel.test_race_options(0, true);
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
    let io = thread::spawn(move || stream(sound, sender, near, origin, gain));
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
    let report = json!({"scenario":case,"cold_ms":cold,"moves":samples,"parallel":threaded,"stalls_ms":freeze,"length_ms":total_ms,"speaker":speaker,"max_ui_gap_ms":largest,
        "frames":timeline,"labels":captions,"heard":events,"warning":warning,
        "audio":callbacks,"scores":app.voxel.test_race_stats(),"last":app.voxel.brief(),
        "events":ambient,"messages":app.state.lines.iter().map(|l|(&l.body,l.user)).collect::<Vec<_>>()});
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
    if case == "stop" {
        assert!(!app.voxel.active() && app.voxel.brief()[0] < 6);
        assert_eq!(app.voxel.test_race_stats()[4], 0);
    }
}
