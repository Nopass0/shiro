use super::*;
use crate::pages::layout_tests::{draw, fixture, text_rect};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::fs;

use std::thread::sleep;

const W: usize = 1100;
const H: usize = 928;
const SIZE: Vec2 = vec2(W as f32, H as f32);
#[path = "../../src/deskwork/sheet/autoplay/paint.rs"]
mod paint;

struct Panel {
    ctx: Context,
    app: App,
    raster: paint::Raster,
    folder: PathBuf,
}
impl Panel {
    fn render(&mut self, events: Vec<Event>) -> FullOutput {
        let out = draw(&self.ctx, &mut self.app, SIZE, events);
        self.raster.update(&out.textures_delta);
        out
    }
    fn frame(&mut self, key: &str) -> FullOutput {
        let out = self.render(vec![]);
        self.save(&out, key);
        self.raster.finish(&out.textures_delta);
        out
    }
    fn save(&self, out: &FullOutput, key: &str) {
        if !key.is_empty() {
            let img = self.raster.paint(&self.ctx, out);
            let pixels: Vec<u8> = img
                .pixels
                .iter()
                .flat_map(|p| [p.r(), p.g(), p.b()])
                .collect();
            image::RgbImage::from_raw(W as u32, H as u32, pixels)
                .unwrap()
                .save(self.folder.join(format!("ear-{key}.png")))
                .unwrap();
        }
    }
    fn touch(&mut self, label: &str) {
        let out = self.frame("");
        let pos = text_rect(&out, label).center();
        let btn = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        self.render(vec![Event::PointerMoved(pos), btn(true)]);
        self.render(vec![btn(false)]);
        self.frame("");
    }
    fn play(&mut self, name: &str, tag: &str) -> Vec<Value> {
        let raw = fs::read(self.folder.join(format!("{name}.pcm"))).unwrap();
        let mut trace = Vec::new();
        let start = Instant::now();
        let sender = self.app.engine.as_ref().unwrap().sender.clone();
        let feeder = std::thread::spawn(move || {
            let mut lag = Duration::ZERO;
            for (i, chunk) in raw.chunks_exact(1024).enumerate() {
                let due = Duration::from_millis(i as u64 * 32);
                sleep(due.saturating_sub(start.elapsed()));
                lag = lag.max(start.elapsed().saturating_sub(due));
                assert!(sender.send(json!({"cmd":"frame","generation":72,"source":"desktop","pcm":STANDARD.encode(chunk)})),"audio queue saturated at block {i}");
            }
            lag
        });
        let mut frozen = None;
        while !feeder.is_finished() {
            self.drain(start, &mut trace);
            if frozen.is_none() && !tag.is_empty() && self.app.state.familiar.count >= 32 {
                // Rasterizing an unoptimized 1 MP egui frame may take seconds.
                // Render the captured layout only when the audio is complete.
                frozen = Some(self.render(vec![]));
            }
            sleep(Duration::from_millis(2));
        }
        trace.push(json!({"max_input_lag_us":feeder.join().unwrap().as_micros() as u64}));
        let limit = Instant::now() + Duration::from_secs(6);
        while Instant::now() < limit {
            self.drain(start, &mut trace);
            if name == "other" && start.elapsed() > Duration::from_millis(3100)
                || name != "other" && !self.app.state.familiar.active()
            {
                break;
            }
            sleep(Duration::from_millis(3));
        }
        if let Some(out) = frozen {
            self.save(&out, tag);
            self.raster.finish(&out.textures_delta);
        }
        trace
    }

    fn drain(&mut self, start: Instant, trace: &mut Vec<Value>) {
        while let Ok(obj) = self.app.engine.as_ref().unwrap().rx.try_recv() {
            assert!(
                !matches!(string(&obj["event"]), "overrun" | "exit" | "error"),
                "{obj}"
            );
            if obj["event"] == "familiar" {
                trace.push(json!({"ms": start.elapsed().as_millis() as u64,"kind":obj["kind"],"frames":obj["frames"]}));
            }
            self.app.audio_event(obj);
        }
    }
}

#[test]
fn live_notification_once() {
    let (_, mut app) = fixture(Page::Notes);
    app.state.input_ready = true;
    app.state.system = true;
    app.sound.set_input(77);
    app.state.familiar.saved[1] = true;
    app.state.familiar.slot = 1;
    app.state.familiar.desktop = true;
    let mut e = app.state.familiar.command("listen", 77).unwrap();
    e["saved"] = json!([false, true, false]);
    e["event"] = json!("familiar");
    e["kind"] = json!("match");
    for (k, v) in [
        ("generation", json!(76)),
        ("slot", json!(0)),
        ("nonce", json!(0)),
        ("source", json!("mic")),
        ("saved", json!([true])),
    ] {
        let mut stale = e.clone();
        stale[k] = v;
        app.audio_event(stale);
        assert!(app.state.events.is_empty());
        assert!(app.state.familiar.active());
    }
    app.audio_event(e.clone());
    assert_eq!(app.state.events.len(), 1);
    app.audio_event(e.clone());
    assert_eq!(app.state.events.len(), 1);
    assert_eq!(app.state.familiar.headline(), Some("Сигнал найден"));
    let armed = app.state.familiar.command("listen", 77).unwrap();
    e["nonce"] = armed["nonce"].clone();
    app.stop();
    app.audio_event(e);
    assert!(!app.state.familiar.active());
    assert_eq!(app.state.events.len(), 1);
    assert!(!app.state.pending);
}

#[test]
fn slots_work_in_narrow_memory_panel() {
    for size in [vec2(925., 824.), SIZE] {
        let (ctx, mut app) = fixture(Page::Notes);
        app.state.familiar.open = true;
        app.state.system = true;
        app.state.input_ready = true;
        for _ in 0..3 {
            draw(&ctx, &mut app, size, vec![]);
        }
        let out = draw(&ctx, &mut app, size, vec![]);
        for name in ["Знакомый звук", "С компьютера", "Запомнить сигнал"]
        {
            text_rect(&out, name);
        }
        app.state.familiar.saved[0] = true;
        let out = draw(&ctx, &mut app, size, vec![]);
        text_rect(&out, "Ждать сигнал");
        text_rect(&out, "Забыть образец");
    }
}

#[test]
#[ignore = "requires local Windows audio model files and the explicit impact fixtures"]
fn private_signal_via_audio_worker() {
    assert!(std::env::var_os("SHIRO_LAB_PLAYBACK").is_some());
    let root = PathBuf::from(std::env::var_os("SHIRO_SLOT_ENGINE").unwrap_or_else(|| ".".into()));
    let folder = PathBuf::from(std::env::var_os("SHIRO_SIGNAL_LAB").unwrap());
    let (ctx, mut app) = fixture(Page::Notes);
    app.root = root.clone();
    app.state.talk = false;
    app.state.pix = false;
    app.state.drawings = false;
    app.state.ready = false;
    app.worker = Some(Worker::open(&root, false, None, ctx.clone()).unwrap());
    let limit = Instant::now() + Duration::from_secs(60);
    while !app.state.ready || !app.state.notes["skills"].is_array() {
        app.tick();
        assert!(Instant::now() < limit, "{}", app.state.warning);
        sleep(Duration::from_millis(4));
    }
    assert_eq!(app.state.notes["skills"], json!([]));
    let audio = Worker::open(&root, true, None, ctx.clone()).unwrap();
    assert!(audio.send(json!({"cmd":"setup","chat":false,"generation":72})));
    loop {
        let event = audio.rx.recv_timeout(Duration::from_secs(80)).unwrap();
        assert!(
            !matches!(string(&event["event"]), "error" | "exit"),
            "{event}"
        );
        if event["event"] == "ready" {
            assert_eq!(event["generation"], 72);
            break;
        }
    }
    app.engine = Some(audio);
    app.state.generation = 72;
    app.state.input_ready = true;
    app.state.system = true;
    app.sound.set_input(72);
    let mut lab = Panel {
        ctx,
        app,
        raster: Default::default(),
        folder,
    };
    for _ in 0..3 {
        lab.frame("");
    }
    lab.touch("Образцы");
    lab.frame("00");
    lab.touch("Запомнить сигнал");
    let receipt = lab.play("signal", "01");
    assert!(
        lab.app.state.familiar.saved[0],
        "{receipt:?}, {}, {}",
        lab.app.state.familiar.note, lab.app.state.warning
    );
    lab.frame("02");
    lab.touch("Ждать сигнал");
    let control = lab.play("other", "");
    assert!(lab.app.state.familiar.active(), "{control:?}");
    assert!(lab.app.state.familiar.recent.is_none());
    lab.frame("03");
    let response = lab.play("replay", "");
    assert_eq!(
        response.iter().filter(|v| v["kind"] == "match").count(),
        1,
        "{response:?}"
    );
    assert!(!lab.app.state.familiar.active() && lab.app.state.familiar.recent.is_some());
    lab.frame("04");
    lab.touch("Забыть образец");
    let mut erased = Vec::new();
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) && lab.app.state.familiar.active() {
        sleep(Duration::from_millis(5));
        lab.drain(start, &mut erased);
    }
    assert!(!lab.app.state.familiar.saved.iter().any(|x| *x));
    assert!(!lab.app.state.pending && !lab.app.state.busy);
    lab.frame("05");
    assert!(
        lab.app.state.warning.is_empty(),
        "{}",
        lab.app.state.warning
    );
    let info = json!({"enrollment":receipt,"other":control,"replay":response,"erase":erased});
    println!("signal {info}");
    fs::write(
        lab.folder.join("result.json"),
        serde_json::to_string_pretty(&info).unwrap(),
    )
    .unwrap();
}

#[test]
fn switching_input_does_not_drop_a_commit_or_revive_old_alerts() {
    let mut ear = Familiar::default();
    let mut original = ear.command("record", 42).unwrap();
    original["kind"] = json!("stored");
    original["saved"] = json!([true, false, false]);
    let n = ear.reconfigure(45);
    let mut snap = json!({"kind":"snapshot","generation":45,"nonce":n,"saved":[true,false,false]});
    assert!(!ear.accept(&original));
    assert!(!ear.saved[0] && !ear.active());
    assert!(!ear.accept(&snap));
    assert!(ear.saved[0] && !ear.active() && ear.recent.is_none());
    assert!(ear.command("record", 45).is_none());
    snap["saved"] = json!([false, false, false]);
    assert!(!ear.accept(&snap));
    assert!(ear.saved[0]);
    let mut wait = ear.command("listen", 45).unwrap();
    wait["kind"] = json!("match");
    wait["saved"] = original["saved"].clone();
    let mut stop = ear.command("stop", 45).unwrap();
    assert!(!ear.active() && !ear.accept(&wait));
    assert!(ear.recent.is_none());
    stop["kind"] = json!("idle");
    stop["saved"] = json!([true, false, true]);
    assert!(!ear.accept(&stop));
    assert!(ear.saved[2]);
    let n = ear.reconfigure(0);
    let wrong = json!({"kind":"snapshot","generation":1,"nonce":n,"saved":[false,false,false]});
    assert!(!ear.accept(&wrong));
    assert!(ear.saved[2]);
    let newer = ear.command("forget", 0).unwrap();
    let stale = json!({"kind":"snapshot","generation":0,"nonce":n,"saved":[false,false,false]});
    assert!(!ear.accept(&stale));
    assert!(ear.active() && ear.saved[2]);
    let mut erased = newer;
    erased["kind"] = json!("idle");
    erased["saved"] = json!([false, false, true]);
    assert!(!ear.accept(&erased));
    assert_eq!(ear.saved, [false, false, true]);
}

#[test]
fn late_record_sees_occupied_slot() {
    let mut ear = Familiar::default();
    let mut r = ear.command("record", 77).unwrap();
    r["kind"] = json!("occupied");
    r["saved"] = json!([true, false, false]);
    assert!(!ear.accept(&r));
    assert!(ear.saved[0] && !ear.active() && ear.recent.is_none());
}
