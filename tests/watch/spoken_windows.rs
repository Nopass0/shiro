//! Real offline microphone path with public audio at 16 kHz. The only
//! target is a new test process, the only input to OCR its window pixels.
use super::*;
use crate::pages::layout_tests::{draw, fixture, text_rect};
use crate::{desktop, App, Page};
use egui::{pos2, vec2, Event, PointerButton};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::mpsc,
    thread::sleep,
};
use windows::Win32::UI::HiDpi::{
    SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};

#[path = "../../src/deskwork/sheet/autoplay/paint.rs"]
mod paint;

struct Board(Child);

impl Drop for Board {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn board(dir: &Path) -> (Board, Target) {
    let _ = fs::remove_file(dir.join("judge.txt"));
    let mut window = Board(
        Command::new(dir.join("PublicBoard.exe").canonicalize().unwrap())
            .current_dir(dir)
            .spawn()
            .unwrap(),
    );
    for _ in 0..200 {
        if let Ok(t) = desktop::foreground() {
            if t.pid == window.0.id()
                && t.class.starts_with("WindowsForms")
                && t.app.eq_ignore_ascii_case("PublicBoard.exe")
                && t.title == "Макет • Рабочее пространство"
                && dir.join("judge.txt").is_file()
            {
                sleep(Duration::from_millis(210));
                return (window, t);
            }
        }
        assert!(window.0.try_wait().unwrap().is_none());
        sleep(Duration::from_millis(45));
    }
    panic!("test window");
}

const W: usize = 1100;
const H: usize = 1050;
struct Lab {
    app: App,
    ctx: Context,
    dir: PathBuf,
    raster: paint::Raster,
    hook: mpsc::Receiver<(Instant, Value)>,
}

impl Lab {
    fn start(dir: PathBuf, root: &Path) -> Self {
        let (ctx, mut app) = fixture(Page::Desk);
        app.root = root.to_owned();
        app.state.pix = false;
        app.state.ready = false;
        app.state.talk = false;
        app.state.drawings = false;
        let (tx, rx) = mpsc::channel();
        let hook: crate::bridge::Hook = Arc::new(move |v| {
            if matches!(
                v["event"].as_str(),
                Some("pointed" | "heard" | "partial" | "stop" | "voicing")
            ) || v["op"] == "watch"
            {
                let _ = tx.send((Instant::now(), v.clone()));
            }
            false
        });
        app.worker = Some(Worker::open(root, false, Some(hook.clone()), ctx.clone()).unwrap());
        let start = Instant::now();
        while !app.state.ready {
            app.tick();
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "{}",
                app.state.warning
            );
            sleep(Duration::from_millis(10));
        }
        let audio = Worker::open(root, true, Some(hook), ctx.clone()).unwrap();
        assert!(audio.send(json!({"cmd":"setup","chat":false,"generation":77})));
        loop {
            let ev = audio.rx.recv_timeout(Duration::from_secs(80)).expect("mic");
            assert!(
                !matches!(ev["event"].as_str(), Some("error" | "exit")),
                "{ev}"
            );
            if ev["event"] == "ready" {
                assert_eq!(ev["generation"], 77);
                break;
            }
        }
        app.engine = Some(audio);
        app.state.generation = 77;
        app.state.input_ready = true;
        app.state.mic = true;
        app.sound.set_input(77);
        Lab {
            app,
            ctx,
            dir,
            hook: rx,
            raster: Default::default(),
        }
    }

    fn frame(&mut self, name: &str, events: Vec<Event>) -> egui::FullOutput {
        let out = draw(&self.ctx, &mut self.app, vec2(W as f32, H as f32), events);
        self.raster.update(&out.textures_delta);
        if !name.is_empty() {
            let image = self.raster.paint(&self.ctx, &out);
            let mut img = image::RgbImage::new(W as u32, H as u32);
            for (pixel, p) in img.pixels_mut().zip(image.pixels) {
                *pixel = image::Rgb([p.r(), p.g(), p.b()]);
            }
            img.save(self.dir.join(format!("screen-{name}.png")))
                .unwrap();
        }
        self.raster.finish(&out.textures_delta);
        out
    }
    fn touch(&mut self, label: &str) {
        let out = self.frame("", vec![]);
        let pos = text_rect(&out, label).center();
        let button = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        self.frame("", vec![Event::PointerMoved(pos), button(true)]);
        self.frame("", vec![button(false)]);
        self.frame("", vec![Event::PointerMoved(pos2(30., 30.))]);
    }
    fn attach(&mut self, target: Target) {
        self.app.state.target = Some(target);
        self.app.feed.open = true;
        for _ in 0..4 {
            self.frame("", vec![]);
        }
        self.touch("Голосом");
        self.touch("Разрешить кадры этого окна на один просмотр");
        self.frame("setup", vec![]);
        self.touch("Начать голосовой поиск");
        let start = Instant::now();
        loop {
            self.frame("", vec![]);
            let w = &self.app.feed;
            assert!(
                w.spoken_stream().is_some(),
                "{} {}",
                w.note,
                self.app.state.warning
            );
            if !w.init.pending && w.session.as_ref().unwrap().latest.is_some() {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(25));
            sleep(Duration::from_millis(15));
        }
        assert!(self.app.state.pointer_bridge.is_some());
        let s = self.app.feed.session.as_ref().unwrap();
        assert!(s.manual() && s.queries == 0);
        let image = s.latest.as_ref().unwrap();
        image.rgb.save(self.dir.join("window.png")).unwrap();
        self.frame("ready", vec![]);
    }
    fn play(&mut self, n: usize, row: &Value) -> Value {
        let bytes = fs::read(self.dir.join(format!("audio-{n}.pcm"))).unwrap();
        assert_eq!(bytes.len() % 1024, 0);
        assert!(self.hook.try_recv().is_err());
        let before = self.app.feed.session.as_ref().unwrap().queries;
        let start = Instant::now();
        let mut pointed = None;
        let mut heard = String::new();
        let mut first_box = None;
        let mut voice = false;
        let end_ms = (8192 + row["samples"].as_u64().unwrap()) as f64 / 16.;
        let mut blocks = 0;
        let count = bytes.len() / 1024;
        let mut max_late = 0;
        let mut seq = None;
        let mut stamp = None;
        let mut ack = false;
        let mut last_cmd = None;
        let mut last_ms = None;
        loop {
            let due = Duration::from_millis(32 * blocks as u64);
            if blocks < count && start.elapsed() >= due {
                max_late = max_late.max(start.elapsed().saturating_sub(due).as_millis());
                let slice = &bytes[1024 * blocks..1024 * (blocks + 1)];
                blocks += 1;
                assert!(self.app.engine.as_ref().unwrap().send(json!({
                    "cmd":"frame","generation":77,"sequence":blocks,"source":"mic","pcm":STANDARD.encode(slice)
                })));
            }
            self.frame("", vec![]);
            while let Ok((time, ev)) = self.hook.try_recv() {
                let ms = time.duration_since(start).as_secs_f64() * 1e3 - end_ms;
                match ev["event"].as_str() {
                    Some("voicing") => {
                        assert!(!voice);
                        voice = true;
                    }
                    Some("pointed") => {
                        assert!(pointed.is_none() && voice);
                        pointed = Some(ms);
                        heard = ev["raw"].as_str().unwrap_or_default().into();
                        ack = ev["data"].is_string();
                    }
                    Some("camera") => {
                        assert_eq!(ev["op"], "watch");
                        assert_eq!(ev["hint"], true);
                        assert_eq!(ev["source"], "spoken-label");
                        assert_eq!(ev["safe"], false);
                        assert_eq!(ev["unique"], false);
                        assert!(seq.is_none());
                        seq = ev["seq"].as_u64();
                        stamp = Some(ms);
                        last_ms = ev["ms"].as_f64();
                    }
                    _ => panic!("private speech escaped {:?}", ev["event"]),
                }
            }
            let s = self.app.feed.session.as_ref().expect("live session");
            assert!(s.manual() && s.clicked.is_none() && s.queries <= before + 1);
            if ack
                && first_box.is_none()
                && pointed.is_some()
                && s.evidence.is_some()
                && stamp.is_some()
            {
                first_box = Some(start.elapsed().as_secs_f64() * 1e3 - end_ms);
            }
            if blocks == count {
                if last_cmd.is_none() {
                    assert!(self
                        .app
                        .engine
                        .as_ref()
                        .unwrap()
                        .send(json!({"cmd":"flush"})));
                    last_cmd = Some(Instant::now());
                }
                if last_cmd.unwrap().elapsed() > Duration::from_millis(155)
                    && pointed.is_some()
                    && (!ack || first_box.is_some())
                {
                    break;
                }
                assert!(last_cmd.unwrap().elapsed()<Duration::from_secs(6),
                    "missing spoken response, n={n}, voice={voice}, event={pointed:?}, read={ack}, result={stamp:?}, current={}",self.app.state.warning);
            }
            sleep(Duration::from_millis(4));
        }
        let s = self.app.feed.session.as_ref().unwrap();
        assert_eq!(s.queries, before + u32::from(ack));
        let img = s.latest.as_ref().unwrap();
        let bounds = s.evidence.as_ref().and_then(|p| p.answer.bounds());
        let client = img.client;
        let (width, height) = img.rgb.dimensions();
        let mut selected = -1;
        let judge = fs::read_to_string(self.dir.join("judge.txt")).unwrap();
        assert_eq!(judge.lines().next(), Some("0"));
        if let Some([x, y, r, b]) = bounds {
            selected = -2;
            let cx = (x + r) * 0.5 * width as f32 - client[0] as f32;
            let cy = (y + b) * 0.5 * height as f32 - client[1] as f32;
            for (j, line) in judge.lines().skip(1).enumerate() {
                let rect: Vec<f32> = line
                    .split_whitespace()
                    .map(|p| p.parse().unwrap())
                    .collect();
                if cx > rect[0] && cx < rect[2] && cy > rect[1] && cy < rect[3] {
                    selected = j as i64;
                }
            }
        }
        self.frame(&format!("{n:02}"), vec![]);
        let goal = row["gold"].as_i64().unwrap();
        let status = if goal == selected {
            "correct"
        } else if selected == -1 {
            "miss"
        } else {
            "wrong"
        };
        println!(
            "window {n} => {status}, expected {goal}, got {selected}, after WAV {first_box:?}"
        );
        json!({"n":n,"status":status,"expected":goal,"chosen":selected,"box":bounds,
               "heard":heard,"mic_to_asr":pointed,"mic_to_reply":stamp,"mic_to_ui":first_box,
               "window_ms":last_ms,"max_feed_lag_ms":max_late,"blocks":count,"client":client})
    }
}

#[test]
#[ignore = "controlled WinForms caption task with public microphone fixtures"]
fn capture_native_captions() {
    assert_eq!(std::env::var("SHIRO_TEST_BOARD").as_deref(), Ok("yes"));
    assert!(std::env::var_os("SHIRO_LAB_PLAYBACK").is_some());
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let folder = PathBuf::from(std::env::var_os("SHIRO_POINT_LAB").expect("fixture folder"));
    let lines: Vec<Value> =
        serde_json::from_slice(&fs::read(folder.join("script.json")).unwrap()).unwrap();
    let mut lab = Lab::start(folder.clone(), Path::new("."));
    let (_child, target) = board(&folder);
    lab.attach(target.clone());
    let size = lab.app.state.lines.len();
    let mut trace = Vec::new();
    for (n, row) in lines.iter().enumerate() {
        assert_eq!(desktop::foreground().unwrap(), target);
        trace.push(lab.play(n, row));
        fs::write(
            folder.join("trace.json"),
            serde_json::to_vec_pretty(&trace).unwrap(),
        )
        .unwrap();
        lab.app
            .feed
            .approve(Instant::now(), lab.app.worker.as_ref());
        assert!(lab.app.feed.session.as_ref().unwrap().clicked.is_none());
        assert_eq!(lab.app.state.lines.len(), size);
    }
    assert_eq!(trace.len(), 12);
    lab.app.feed.close(lab.app.worker.as_ref());
    lab.frame("", vec![]);
    assert!(lab.app.state.pointer_bridge.is_none());
    assert_eq!(
        fs::read_to_string(folder.join("judge.txt"))
            .unwrap()
            .lines()
            .next(),
        Some("0")
    );
    assert!(trace.iter().all(|r| r["status"] != "wrong"));
    assert!(
        trace
            .iter()
            .filter(|r| r["expected"].as_i64().unwrap() >= 0 && r["status"] == "correct")
            .count()
            >= 4
    );
}
