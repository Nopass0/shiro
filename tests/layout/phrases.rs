//! Render the actual conversation UI and drive the text entry and clipboard.
use super::*;
use crate::bridge::Worker;
use crate::pages::layout_tests::{draw, fixture, text_rect};
use egui::{Event, Modifiers, OutputCommand, PointerButton};
use std::fs;
use std::thread::sleep;

#[path = "../../src/deskwork/sheet/autoplay/paint.rs"]
mod paint;

const W: usize = 900;
const H: usize = 800;

struct Lab {
    app: App,
    ctx: Context,
    raster: paint::Raster,
    out: PathBuf,
    trace: Vec<Value>,
}
impl Lab {
    fn render(&mut self, events: Vec<Event>, shot: &str) -> FullOutput {
        let r = draw(&self.ctx, &mut self.app, vec2(W as f32, H as f32), events);
        self.raster.update(&r.textures_delta);
        if !shot.is_empty() {
            let i = self.raster.paint(&self.ctx, &r);
            let rgb = i
                .pixels
                .iter()
                .flat_map(|p| [p.r(), p.g(), p.b()])
                .collect::<Vec<_>>();
            image::RgbImage::from_raw(W as u32, H as u32, rgb)
                .unwrap()
                .save(self.out.join(format!("{shot}.png")))
                .unwrap();
        }
        self.raster.finish(&r.textures_delta);
        r
    }
    fn idle(&mut self) {
        for _ in 0..4 {
            self.render(vec![], "");
        }
    }
    fn click(&mut self, pos: Pos2) -> FullOutput {
        let down = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::default(),
        };
        self.render(vec![Event::PointerMoved(pos)], "");
        self.render(vec![down(true)], "");
        self.render(vec![down(false)], "")
    }
    fn say(&mut self, q: &str, want: &str) {
        self.idle();
        let i = self.trace.len();
        let frame = self.render(vec![], "");
        let button = text_rect(&frame, "Отправить").center();
        let field = pos2(button.x - 190., button.y);
        self.click(field);
        self.render(vec![Event::Text(q.into())], "");
        assert_eq!(self.app.state.text, q);
        self.render(vec![], &format!("{i:02}-input"));
        let begin = Instant::now();
        self.click(button);
        let limit = begin + Duration::from_secs(15);
        loop {
            self.app.tick();
            if !self.app.state.busy {
                break;
            }
            assert!(Instant::now() < limit, "timeout {}", self.app.state.warning);
            sleep(Duration::from_millis(2));
        }
        let elapsed = begin.elapsed().as_micros() as f64 / 1000.;
        assert_eq!(
            self.app.state.result["route"], "wording",
            "{:?}",
            self.app.state.result
        );
        assert_eq!(self.app.state.result["text"], want);
        assert_eq!(self.app.state.result["is_draft"], true);
        assert!(self.app.state.result.get("action").is_none());
        self.render(vec![Event::PointerMoved(pos2(4., 4.))], "");
        self.idle();
        let visible = self.render(vec![], &format!("{i:02}-answer"));
        text_rect(&visible, want);
        let copy = text_rect(&visible, "Скопировать текст").center();
        let after = self.click(copy);
        let commands = after
            .platform_output
            .commands
            .iter()
            .filter_map(|what| {
                if let OutputCommand::CopyText(text) = what {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(commands, [want]);
        // Only use the OS clipboard on a disposable, dedicated Actions runner.
        // The ordinary ignored test never reads or changes a developer's clipboard.
        #[cfg(windows)]
        if std::env::var("GITHUB_ACTIONS").as_deref() == Ok("true")
            && std::env::var("SHIRO_CLIPBOARD_CI").as_deref() == Ok("1")
        {
            let mut clipboard = egui_winit::clipboard::Clipboard::new(None);
            clipboard.set_text(commands[0].to_owned());
            let mut independent_reader = egui_winit::clipboard::Clipboard::new(None);
            assert!(
                independent_reader.get().as_deref() == Some(want),
                "clipboard mismatch"
            );
        }
        self.trace.push(json!({"request":q,"text":want,"copy_matches":true,"worker_ms":self.app.state.result["ms"],
            "roundtrip_ms":elapsed,"field":[field.x,field.y],"send":[button.x,button.y],"copy":[copy.x,copy.y]}));
        fs::write(
            self.out.join("trace.json"),
            serde_json::to_vec_pretty(&self.trace).unwrap(),
        )
        .unwrap();
    }
}
#[test]
#[ignore = "uses the local Windows runtime with a disposable test profile"]
fn full_conversation_and_copy() {
    assert!(std::env::var_os("SHIRO_LAB_PLAYBACK").is_some());
    let root = PathBuf::from(std::env::var_os("SHIRO_SLOT_ENGINE").unwrap_or_else(|| ".".into()));
    let out = PathBuf::from(std::env::var_os("SHIRO_PHRASE_UI").unwrap());
    fs::create_dir_all(&out).unwrap();
    let (ctx, mut app) = fixture(Page::Chat);
    app.root = root.clone();
    app.state.talk = false;
    app.state.pix = false;
    app.state.drawings = false;
    app.state.ready = false;
    app.worker = Some(Worker::open(&root, false, None, ctx.clone()).unwrap());
    let until = Instant::now() + Duration::from_secs(60);
    while !app.state.ready {
        app.tick();
        assert!(Instant::now() < until, "{}", app.state.warning);
        sleep(Duration::from_millis(4));
    }
    let mut lab = Lab {
        app,
        ctx,
        raster: Default::default(),
        out,
        trace: vec![],
    };
    lab.idle();
    lab.render(vec![], "start");
    lab.say(
        "Помоги ответить коллеге, я опоздаю на 15 минут",
        "Здравствуйте! Я задержусь на 15 минут.",
    );
    lab.say(
        "Хотя нет, не пятнадцать, а десять",
        "Здравствуйте! Я задержусь на 10 минут.",
    );
    lab.say("Давай на ты и покороче", "Опоздаю на 10 минут.");
    lab.say("Только добавь извинение", "Прости. Опоздаю на 10 минут.");
    lab.say(
        "Составь сообщение о том, что встречу перенесли на пятницу на двенадцать",
        "Здравствуйте! Сообщаю, что встреча перенесена на пятницу в 12:00.",
    );
    lab.say(
        "Не в пятницу, а в четверг",
        "Здравствуйте! Сообщаю, что встреча перенесена на четверг в 12:00.",
    );
    lab.say(
        "И не в двенадцать, а в восемь",
        "Здравствуйте! Сообщаю, что встреча перенесена на четверг в 08:00.",
    );
    lab.say(
        "В конце уточни, удобно ли",
        "Здравствуйте! Сообщаю, что встреча перенесена на четверг в 08:00. Вам удобно?",
    );
    lab.say(
        "Сделай это в одну строчку покороче",
        "Встреча перенесена на четверг в 08:00. Вам удобно?",
    );
}
