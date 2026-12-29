//! Real Rust queues, real offline worker and 48 kHz rendering. Input is a
//! selected public test recording in memory. No microphone or desktop input.
use super::*;
use crate::bridge::Worker;
use std::{
    fs,
    time::{Duration, Instant},
};

const STEP: Duration = Duration::from_millis(8);
const TICK: usize = 384;
const NEAR_AT: usize = 100;
const TOTAL_TICKS: usize = 340;

fn samples(path: &Path) -> Vec<i16> {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() % 2 == 0 && bytes.len() <= 441_000);
    bytes
        .chunks_exact(2)
        .map(|s| i16::from_le_bytes([s[0], s[1]]))
        .collect()
}

fn wait_for(w: &Worker, name: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(45);
    loop {
        let msg =
            w.rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
        assert!(
            !matches!(msg["event"].as_str(), Some("exit" | "error" | "overrun")),
            "{msg}"
        );
        if msg["event"] == name {
            return msg;
        }
    }
}

fn ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1e6).round() / 1e3
}

fn realtime(tick: usize, t0: Instant, peak: &mut Duration) {
    let deadline = t0 + STEP * tick as u32;
    let now = Instant::now();
    if now < deadline {
        thread::sleep(deadline - now);
    }
    *peak = (*peak).max(Instant::now().saturating_duration_since(deadline));
}

fn setup(w: &Worker, s: &Arc<Sound>, token: u64) {
    s.set_input(token);
    s.reset(token);
    // No active stream when setup is called. Drain previous echo history.
    for _ in 0..4 {
        s.reference.take(&mut [0; BLOCK]);
    }
    s.reference.active.store(false, Release);
    assert!(w.send(json!({"cmd":"cancel","token":token})));
    assert!(w.send(json!({"cmd":"setup","generation":token})));
    assert_eq!(wait_for(w, "ready")["generation"], token);
}

fn run_turn(
    w: &Worker,
    s: &Arc<Sound>,
    token: u64,
    case: Option<&Value>,
    dir: &Path,
    device_ms: usize,
) -> Value {
    assert!(matches!(device_ms, 8 | 50));
    setup(w, s, token);
    let x = if let Some(c) = case {
        assert_eq!(c["rate"], 16000);
        samples(&dir.join(format!("{}.pcm", c["id"].as_str().unwrap())))
    } else {
        vec![0; RATE]
    };
    assert_eq!(x.len(), RATE);
    let peak = x.iter().map(|v| v.unsigned_abs()).max().unwrap().max(1) as f32;
    let t_request = Instant::now();
    assert!(w.send(json!({"cmd":"speak","token":token,
        "text":"Проверяю таблицу с оплатами. Здесь три строки. Сначала я пересчитаю итог, а потом сравню две версии отчёта. Моргнула зелёная лампочка, значит, файл уже сохранился."})));
    while s.queued() == 0 {
        if let Ok(message) = w.rx.try_recv() {
            assert!(
                !matches!(
                    message["event"].as_str(),
                    Some("error" | "exit" | "overrun")
                ),
                "{message}"
            );
        }
        assert!(t_request.elapsed() < Duration::from_secs(12));
        thread::sleep(Duration::from_millis(1));
    }
    let mut rec = Recorder::new(48000, false, s.clone(), packets(s, w.sender.clone()));
    let t0 = Instant::now();
    let mut peak_late = Duration::ZERO;
    let mut out = vec![0.; device_ms * 48];
    let mut save = Vec::with_capacity(TICK * TOTAL_TICKS);
    let mut cursor = out.len();
    let mut history = vec![0f32; 15360];
    let mut mute = None;
    let mut mute_audio = None;
    let mut overlap = false;
    let mut heard = None;
    let mut word_at = None;
    let mut hint = None;
    let mut hint_at = None;
    let mut prevoice = None;
    let mut prevoice_callback = None;
    let mut stop = None;
    let mut first_sample = None;
    let mut partial = None;
    let mut gaps = 0;
    let mut player = Player::open();
    let mut intact = 0;
    let mut seed = 1177u32;
    let mut near_origin = None;
    let start_ms = case
        .and_then(|c| c["onset_ms"].as_f64())
        .unwrap_or_default();
    // Capture the bridge notification on its actual receiving thread through
    // Sound::held. Poll the UI queue separately, just as the application does.
    for tick in 0..TOTAL_TICKS {
        realtime(tick, t0, &mut peak_late);
        if tick == NEAR_AT {
            near_origin = Some(Instant::now());
        }
        let held = s.held();
        if held && mute.is_none() {
            mute = Some(Instant::now());
        }
        for j in 0..TICK {
            let pos = tick * TICK + j;
            if cursor == out.len() {
                cursor = 0;
                let at = Instant::now();
                if !held && s.queued() == 0 && first_sample.is_some() {
                    gaps += 1;
                }
                player.render(s, &mut out, 1, 48000, held, |v| v);
                if player.dip != 0 {
                    prevoice_callback.get_or_insert(at);
                }
                intact += 1;
                if held {
                    assert!(out.iter().all(|x| *x == 0.));
                    mute_audio.get_or_insert(at);
                }
            }
            let v = out[cursor];
            cursor += 1;
            // Log only our synthesised reply, no copied test input. This
            // preserves actual device boundaries in the callback trace.
            save.push((v * 32768.).round() as i16);
            if v.abs() > 0.001 && first_sample.is_none() {
                first_sample = Some(Instant::now());
            }
            let read = |delay: usize| history[(pos + history.len() - delay) % history.len()];
            // 65 ms direct, 71.5 and 92 ms reflected paths at device rate.
            let echo = 0.43 * read(3120) + 0.132 * read(3432) - 0.069 * read(4416);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((seed >> 16) as i32 - 32768) as f32 * 2.6e-8;
            let near = pos
                .checked_sub(TICK * NEAR_AT)
                .and_then(|n| x.get(n / 3))
                .copied()
                .unwrap_or_default() as f32
                * 0.47
                / peak;
            let k = pos % history.len();
            history[k] = v;
            rec.push(echo + near + noise);
        }
        while let Ok(msg) = w.rx.try_recv() {
            if msg.get("generation").is_some_and(|n| *n != token) {
                continue;
            }
            let at = Instant::now();
            match msg["event"].as_str() {
                Some("error" | "exit" | "overrun") => panic!("{msg}"),
                Some("prevoice") => {
                    prevoice.get_or_insert(at);
                }
                Some("voicing") => {
                    overlap |= msg["overlap"] == true;
                    mute.get_or_insert(at);
                }
                Some("keyword") => {
                    hint.get_or_insert_with(|| msg["word"].clone());
                    hint_at.get_or_insert(at);
                }
                Some("partial") => {
                    partial.get_or_insert(at);
                }
                Some("stop") => {
                    stop.get_or_insert(at);
                    heard = Some("стой".to_owned());
                    word_at.get_or_insert(at);
                }
                Some("heard") if stop.is_none() => {
                    heard = Some(
                        msg["text"]
                            .as_str()
                            .unwrap()
                            .trim()
                            .to_lowercase()
                            .replace('ё', "е"),
                    );
                    word_at.get_or_insert(at);
                }
                _ => (),
            }
        }
    }
    // A hold remains in force during the trial. The next turn explicitly
    // cancels this generation. There is never a path to action execution.
    assert!(w.send(json!({"cmd":"flush"})));
    let delta = |t: Option<Instant>| {
        t.map(|a| {
            let base = near_origin.unwrap();
            if a >= base {
                ms(a - base) - start_ms
            } else {
                -ms(base - a) - start_ms
            }
        })
    };
    assert!(!s.overflow.load(Acquire));
    assert_eq!(intact, (TICK * TOTAL_TICKS).div_ceil(device_ms * 48));
    let clip = format!("out-{device_ms}-{:02}.wav", token % 100);
    if std::env::var_os("SHIRO_LAB_PLAYBACK").is_some() {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav = hound::WavWriter::create(dir.join(&clip), spec).unwrap();
        for v in save {
            wav.write_sample(v).unwrap();
        }
        wav.finalize().unwrap();
    }
    let expected = case.and_then(|v| v["word"].as_str()).unwrap_or("");
    json!({
        "id":case.map(|c|c["id"].clone()),"expected":expected,
        "first_ms":ms(first_sample.unwrap()-t_request),
        "device_ms":device_ms,"clip":clip,"near_ms":NEAR_AT*8,"onset_ms":start_ms,
        "held":mute.is_some(),"overlap":overlap,
        "hold_after_onset_ms":delta(mute),"quiet_output_ms":delta(mute_audio),
        "partial_after_onset_ms":delta(partial),"word_after_onset_ms":delta(word_at),
        "recognized":heard,"stop_after_onset_ms":delta(stop),
        "keyword":hint,"keyword_ms":delta(hint_at),
        "prevoice_ms":delta(prevoice),"dip_ms":delta(prevoice_callback),
        "peak_scheduler_lag_ms":ms(peak_late),"starved_callbacks":gaps,"rendered_callbacks":intact
    })
}

fn environmental(w: &Worker, s: &Arc<Sound>, token: u64, case: &Value, dir: &Path) -> Value {
    setup(w, s, token);
    let x = samples(&dir.join(format!("{}.pcm", case["id"].as_str().unwrap())));
    let mut rec = Recorder::new(44100, true, s.clone(), packets(s, w.sender.clone()));
    assert_eq!(case["rate"], 44100);
    let (mut best, mut peak_late) = (None, Duration::ZERO);
    let mut first_hit = None;
    let mut events = 0usize;
    let t0 = Instant::now();
    for tick in 0..650 {
        realtime(tick, t0, &mut peak_late);
        for j in tick * 44100 * 8 / 1000..(tick + 1) * 44100 * 8 / 1000 {
            if let Some(v) = x.get(j) {
                rec.push(*v as f32 / 32768.);
            }
        }
        while let Ok(msg) = w.rx.try_recv() {
            if msg.get("generation").is_some_and(|n| *n != token) {
                continue;
            }
            match msg["event"].as_str() {
                Some("sound") => {
                    assert_eq!(msg["source"], "desktop");
                    events += 1;
                    if case["codes"].as_array().unwrap().contains(&msg["code"]) {
                        first_hit.get_or_insert(ms(t0.elapsed()));
                    }
                    if best.as_ref().is_none_or(|b: &Value| {
                        b["confidence"].as_f64() < msg["confidence"].as_f64()
                    }) {
                        best = Some(msg);
                    }
                }
                Some("voicing" | "stop" | "partial" | "heard" | "error" | "overrun" | "exit") => {
                    panic!("{msg}")
                }
                _ => (),
            }
        }
    }
    assert!(!s.held() && !s.overflow.load(Acquire));
    let best = best.unwrap_or(Value::Null);
    json!({"id":case["id"],"name":case["name"],"events":events,"first_match_ms":first_hit,
       "strongest_code":best["code"],"strongest":best["label"],
       "correct":case["codes"].as_array().unwrap().contains(&best["code"]),
       "peak_scheduler_lag_ms":ms(peak_late)})
}

#[test]
#[ignore = "offline local models and selected public voice and scene fixtures required"]
fn voice_session_in_realtime() {
    let root = std::env::var_os("SHIRO_AUDIO_LAB_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let dir = std::env::current_dir().unwrap().join("runs/listening");
    let cases: Vec<Value> =
        serde_json::from_slice(&fs::read(dir.join("cases.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), 16);
    let s = Sound::new();
    let t0 = Instant::now();
    let w = Worker::open(&root, true, Some(s.hook()), egui::Context::default()).unwrap();
    assert!(w.send(json!({"cmd":"warm"})));
    let voice = wait_for(&w, "speaker");
    assert_eq!(voice["rate"], 24000);
    let mut rows = vec![run_turn(&w, &s, 1, None, &dir, 8)];
    let mut scenes = vec![];
    for (i, case) in cases.iter().enumerate() {
        assert_eq!(case["id"], format!("{i:02}"));
        let token = 2 + i as u64;
        let row = match case["kind"].as_str() {
            Some("voice") => {
                let res = run_turn(&w, &s, token, Some(case), &dir, 8);
                rows.push(res.clone());
                res
            }
            Some("scene") => {
                let res = environmental(&w, &s, token, case, &dir);
                scenes.push(res.clone());
                res
            }
            _ => panic!("fixture type"),
        };
        println!("{row}");
    }
    let mut long = vec![run_turn(&w, &s, 101, None, &dir, 50)];
    for (i, case) in cases.iter().take(10).enumerate() {
        long.push(run_turn(&w, &s, 102 + i as u64, Some(case), &dir, 50));
    }
    let report = json!({"worker":voice,"seconds":ms(t0.elapsed())/1000.0,"turns":rows,"device50":long,"scenes":scenes});
    fs::write(
        dir.join("result.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    assert_eq!(rows.len(), 11);
    assert_eq!(scenes.len(), 6);
    assert!(rows.iter().skip(1).any(|r| r["held"] == true));
    assert!(scenes.iter().any(|r| r["events"].as_u64().unwrap_or(0) > 0));
}

#[path = "audio_race_tests.rs"]
mod race;
