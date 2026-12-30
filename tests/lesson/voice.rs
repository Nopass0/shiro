//! Test the shipped dictation receiver in the real Notes panel with public PCM.
//! No input device or speaker, no user profile. The optional Windows target
//! is a new process with the bundled form. Assertions precede every approval.
use super::*;
use crate::pages::layout_tests::{draw, fixture, text_rect};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::fs;
use std::path::Path;
use std::thread::sleep;

const W: usize = 1100;
const H: usize = 1160;
const SIZE: Vec2 = vec2(W as f32, H as f32);
#[path = "../../src/deskwork/sheet/autoplay/paint.rs"]
mod paint;

struct Editor {
    ctx: Context,
    app: App,
    raster: paint::Raster,
    folder: PathBuf,
}
impl Editor {
    fn render(&mut self, events: Vec<Event>) -> FullOutput {
        let out = draw(&self.ctx, &mut self.app, SIZE, events);
        self.raster.update(&out.textures_delta);
        out
    }
    fn frame(&mut self, key: &str) -> FullOutput {
        let out = self.render(vec![]);
        if !key.is_empty() {
            let img = self.raster.paint(&self.ctx, &out);
            let pixels: Vec<u8> = img
                .pixels
                .iter()
                .flat_map(|p| [p.r(), p.g(), p.b()])
                .collect();
            image::RgbImage::from_raw(W as u32, H as u32, pixels)
                .unwrap()
                .save(self.folder.join(format!("notes-{key}.png")))
                .unwrap();
        }
        self.raster.finish(&out.textures_delta);
        out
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
    fn pump(&mut self, cond: impl Fn(&App) -> bool) {
        let start = Instant::now();
        while !cond(&self.app) {
            self.app.tick();
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "no reply: {}, {}, {:?}",
                self.app.state.warning,
                self.app.state.status,
                self.app.state.result
            );
            sleep(Duration::from_millis(3));
        }
    }

    fn start(root: &Path, folder: &Path) -> Self {
        let (ctx, mut app) = fixture(Page::Notes);
        app.root = root.to_owned();
        app.state.ready = false;
        app.state.talk = false;
        app.state.pix = false;
        app.state.drawings = false;
        app.worker = Some(Worker::open(root, false, None, ctx.clone()).unwrap());
        let mut lab = Self {
            app,
            ctx,
            folder: folder.to_owned(),
            raster: Default::default(),
        };
        lab.pump(|a| a.state.ready && a.state.notes["skills"].is_array());
        assert_eq!(lab.app.state.notes["skills"], json!([]));
        let mut demo = Lessons::default();
        let mut name = String::new();
        demo.examples(&mut name);
        lab.app.command(
            json!({"cmd":"lesson_template","left":lines(&demo.first),"right":lines(&demo.second)}),
        );
        lab.pump(|a| !a.state.busy);
        let template = lab.app.state.result["lesson_template"].clone();
        assert_eq!(
            template.as_array().map(Vec::len),
            Some(3),
            "{:?}",
            lab.app.state.result
        );
        lab.app
            .command(json!({"cmd":"teach","name":"Карточка участника","steps":template}));
        lab.pump(|a| {
            !a.state.busy
                && a.state.notes["skills"]
                    .as_array()
                    .is_some_and(|r| r.len() == 1)
        });
        let expected: Value =
            serde_json::from_slice(&fs::read(folder.join("editor.json")).unwrap()).unwrap();
        assert_eq!(lab.app.state.notes["skills"], expected["skills"]);
        let audio = Worker::open(root, true, None, lab.ctx.clone()).unwrap();
        assert!(audio.send(json!({"cmd":"setup","chat":false,"generation":77})));
        loop {
            let ev = audio
                .rx
                .recv_timeout(Duration::from_secs(80))
                .expect("speaker ready");
            assert!(!matches!(string(&ev["event"]), "exit" | "error"), "{ev}");
            if ev["event"] == "ready" {
                assert_eq!(ev["generation"], 77);
                break;
            }
        }
        lab.app.engine = Some(audio);
        lab.app.state.generation = 77;
        lab.app.state.input_ready = true;
        lab.app.state.mic = true;
        lab.app.sound.set_input(77);
        for _ in 0..3 {
            lab.frame("");
        }
        lab.touch("Заполнить");
        assert!(lab.app.state.lessons.form.is_some());
        // Bring a tall editor into view on systems with different font rasterizers.
        for _ in 0..3 {
            lab.render(vec![
                Event::PointerMoved(pos2(640., 810.)),
                Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: vec2(0., -420.),
                    modifiers: Default::default(),
                },
            ]);
        }
        for _ in 0..6 {
            lab.frame("");
        }
        lab.frame("start");
        lab
    }

    fn record(&mut self, n: usize) -> Value {
        let clip = fs::read(self.folder.join(format!("input-{n}.pcm"))).unwrap();
        assert!(clip.len() % 1024 == 0 && (30..=200).contains(&(clip.len() / 1024)));
        self.touch(match n {
            0 | 1 => "Продиктовать поля",
            2 => "Назвать имя",
            3 => "Назвать город",
            _ => unreachable!(),
        });
        let pending = &self.app.state.lessons.form.as_ref().unwrap().speech.pending;
        assert!(pending.is_some());
        self.frame(&format!("listen-{n}"));
        let mut voiced = false;
        let mut answer = None;
        let mut at = None;
        let mut seqs = Vec::new();
        let start = Instant::now();
        let mut feed = |obj: Value, app: &mut App| {
            let kind = string(&obj["event"]).to_owned();
            assert!(
                !matches!(
                    &*kind,
                    "stop"
                        | "ended"
                        | "error"
                        | "overrun"
                        | "incomplete"
                        | "heard"
                        | "partial"
                        | "exit"
                ),
                "{obj}"
            );
            if kind == "mic_progress" {
                seqs.push(obj["id"].as_u64().unwrap());
                return;
            }
            if kind == "voicing" {
                assert!(!voiced);
                voiced = true;
            }
            if kind == "dictated" {
                assert!(answer.is_none() && voiced);
                at = Some(start.elapsed().as_micros());
                answer = Some(obj.clone());
            }
            app.audio_event(obj);
        };
        for (k, chunk) in clip.chunks_exact(1024).enumerate() {
            let due = Duration::from_millis(k as u64 * 32);
            sleep(due.saturating_sub(start.elapsed()));
            let worker = self.app.engine.as_ref().unwrap();
            assert!(worker.send(json!({"cmd":"frame","generation":77,"source":"mic","sequence":k+1,"pcm":STANDARD.encode(chunk)})));
            while let Ok(obj) = self.app.engine.as_ref().unwrap().rx.try_recv() {
                feed(obj, &mut self.app);
            }
        }
        assert!(self
            .app
            .engine
            .as_ref()
            .unwrap()
            .send(json!({"cmd":"flush"})));
        let limit = Instant::now() + Duration::from_millis(1100);
        while let Ok(obj) = self
            .app
            .engine
            .as_ref()
            .unwrap()
            .rx
            .recv_timeout(Duration::from_millis(170))
        {
            feed(obj, &mut self.app);
            if Instant::now() > limit {
                break;
            }
        }
        drop(feed);
        assert!(
            seqs.len() == clip.len() / 2048
                && seqs
                    .iter()
                    .enumerate()
                    .all(|(i, &id)| id == (i as u64 + 1) * 2)
        );
        let event = answer.expect("missing private dictation");
        let f = self.app.state.lessons.form.as_ref().unwrap();
        assert!(f.speech.pending.is_none());
        assert!(!self.app.state.busy && !self.app.state.pending);
        if n == 0 {
            assert!(
                f.values.iter().all(String::is_empty) && f.submit(false).is_none(),
                "{event}"
            );
        } else if n == 2 {
            assert_eq!(event["single"], true);
            assert_eq!(f.values, ["Антон", ""]);
            assert!(f.speech.review && f.submit(false).is_none());
        } else {
            if n == 3 {
                assert_eq!(event["single"], true);
            }
            assert_eq!(f.values, ["Антон", "Барнаул"]);
            assert!(f.speech.review);
        }
        self.frame(&format!("heard-{n}"));
        json!({"trial":n,"reply":event,"decision_us":at,"blocks":clip.len()/1024})
    }
}

#[cfg(windows)]
fn native(lab: &mut Editor) -> Vec<Value> {
    use crate::{desktop, lesson_windows};
    use windows::Win32::UI::HiDpi::{
        SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
    };
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    assert_eq!(
        std::env::var("SHIRO_TEST_PARTICIPANT").as_deref(),
        Ok("yes")
    );
    let (_child, target) = lesson_windows::attach(&lab.folder, 1);
    lab.app.state.target = Some(target.clone());
    lab.touch("Показать шаг");
    assert!(lab.app.page == Page::Chat);
    let mut result = Vec::new();
    let labels = ["Имя", "Город", "Подпись"];
    let values = ["Антон", "Барнаул", "Антон, Барнаул"];
    for i in 0..=6 {
        lab.pump(|a| !a.state.busy && !a.state.pending);
        let state = &lab.app.state;
        let r = &state.result;
        assert_eq!(desktop::foreground().as_ref(), Ok(&target));
        assert!(
            !state.demo && state.warning.is_empty(),
            "{} {r}",
            state.warning
        );
        if i == 6 {
            assert_eq!(r["status"], "done", "{r}");
            assert!(r.get("action").is_none() && state.shot.is_none());
            let after = desktop::inspect(target.clone(), false, desktop::Halt::default()).unwrap();
            lesson_windows::check_frame(&lab.folder, 1, i, &after);
            break;
        }
        let shot = state.shot.as_ref().unwrap();
        lesson_windows::check_frame(&lab.folder, 1, i, shot);
        assert_eq!(shot.field_checked, i % 2 == 0 && i > 0);
        assert_eq!(r["status"], "confirm", "{r}");
        let proposal = &r["action"];
        assert_eq!(proposal["label"], labels[i / 2]);
        if i % 2 == 0 {
            assert_eq!(proposal["proof"], "uia");
            assert_eq!(proposal["op"], desktop::CLICK);
            let point = &proposal["point"];
            let x = point[0].as_f64().unwrap() as f32;
            let y = point[1].as_f64().unwrap() as f32;
            assert!(shot.nodes.iter().any(|p| p.label == labels[i / 2]
                && p.role == "entry"
                && p.bounds[0] < x
                && x < p.bounds[2]
                && p.bounds[1] < y
                && y < p.bounds[3]));
        } else {
            assert_eq!(proposal["op"], desktop::TYPE);
            assert_eq!(proposal["proof"], "lesson-edit");
            assert_eq!(proposal["arg"], values[i / 2]);
        }
        let mut row = json!({"step":i,"plan":r["plan"],"source":r["source"],"action":proposal});
        let then = Instant::now();
        lab.app.approve();
        assert!(lab.app.state.busy || lab.app.state.pending);
        lab.pump(|a| !a.state.busy && !a.state.pending);
        row["input_receipt_us"] = json!(then.elapsed().as_micros());
        result.push(row);
        fs::write(
            lab.folder.join("steps.json"),
            serde_json::to_vec_pretty(&result).unwrap(),
        )
        .unwrap();
    }
    assert_eq!(
        lesson_windows::judge(&lab.folder, 1),
        "3|Антон|Барнаул|Антон, Барнаул"
    );
    result
}

#[test]
#[ignore = "plays public audio through a disposable local profile and uses real input only on the isolated Windows runner"]
fn two_dictations() {
    assert!(std::env::var_os("SHIRO_LAB_PLAYBACK").is_some());
    let folder = PathBuf::from(std::env::var_os("SHIRO_SLOT_LAB").unwrap());
    let root = PathBuf::from(std::env::var_os("SHIRO_SLOT_ENGINE").unwrap_or_else(|| ".".into()));
    let mut lab = Editor::start(&root, &folder);
    let before = lab.app.state.lines.len();
    let rejected = lab.record(0);
    let accepted = lab.record(1);
    lab.touch("Очистить диктовку");
    let name = lab.record(2);
    let city = lab.record(3);
    fs::write(
        folder.join("single.json"),
        serde_json::to_vec_pretty(&[name, city]).unwrap(),
    )
    .unwrap();
    assert_eq!(lab.app.state.lines.len(), before);
    fs::write(
        folder.join("voice.json"),
        serde_json::to_vec_pretty(&[rejected, accepted]).unwrap(),
    )
    .unwrap();
    #[cfg(windows)]
    {
        let result = native(&mut lab);
        assert_eq!(result.len(), 6);
    }
    #[cfg(not(windows))]
    {
        let command = lab
            .app
            .state
            .lessons
            .form
            .as_ref()
            .unwrap()
            .submit(false)
            .unwrap();
        assert_eq!(command["values"], json!(["Антон", "Барнаул"]));
    }
}
