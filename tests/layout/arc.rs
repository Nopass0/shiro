use super::*;
use crate::{
    bridge::Worker,
    pages::layout_tests::{draw, fixture, text_rect},
    App, Page,
};
use egui::{Context, Event, FullOutput, Modifiers, PointerButton, Pos2};
use std::{
    fs,
    path::PathBuf,
    thread::sleep,
    time::{Duration, Instant},
};

#[path = "../../src/deskwork/sheet/autoplay/paint.rs"]
mod paint;

const W: usize = 1120;
const H: usize = 910;
struct Example {
    app: App,
    ctx: Context,
    raster: paint::Raster,
    dir: PathBuf,
    states: Vec<Value>,
    coordinates: Vec<Value>,
}
impl Example {
    fn frame(&mut self, events: Vec<Event>, label: &str) -> FullOutput {
        let out = draw(&self.ctx, &mut self.app, vec2(W as f32, H as f32), events);
        self.raster.update(&out.textures_delta);
        if !label.is_empty() {
            let img = self.raster.paint(&self.ctx, &out);
            let pixels: Vec<u8> = img
                .pixels
                .iter()
                .flat_map(|p| [p.r(), p.g(), p.b()])
                .collect();
            image::RgbImage::from_raw(W as u32, H as u32, pixels)
                .unwrap()
                .save(self.dir.join(format!("{label}.png")))
                .unwrap();
        }
        self.raster.finish(&out.textures_delta);
        out
    }
    fn capture(&mut self, name: &str) -> FullOutput {
        self.frame(vec![Event::PointerMoved(Pos2::new(6., 6.))], "");
        self.frame(vec![], name)
    }
    fn click(&mut self, caption: &str) {
        let ui = self.frame(vec![], "");
        let pos = text_rect(&ui, caption).center();
        let press = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::default(),
        };
        self.coordinates
            .push(json!({"text":caption,"x":pos.x,"y":pos.y}));
        self.frame(vec![Event::PointerMoved(pos), press(true)], "");
        self.frame(vec![press(false)], "");
        self.frame(vec![], "");
        self.frame(vec![], "");
    }
    fn one(&mut self, index: usize, question: usize) {
        let name = format!("{index}-{question}");
        self.capture(&format!("{name}-a"));
        assert!(self.app.arc.result.is_none());
        assert!(!self.app.arc.revealed);
        let t = Instant::now();
        self.click("Решить");
        while self.app.arc.pending.is_some() {
            self.app.tick();
            assert!(
                t.elapsed() < Duration::from_secs(8),
                "{}",
                self.app.state.warning
            );
            sleep(Duration::from_millis(2));
        }
        let elapsed = t.elapsed().as_millis() as u64;
        let result = self.app.arc.result.as_ref().unwrap();
        assert!(
            !result.choices.is_empty(),
            "{name} returned no guess after {} checks and {:.1}ms, complete={}",
            result.checked,
            result.ms,
            result.complete
        );
        let guess = &result.choices[0].output;
        let q = &self.app.arc.puzzle.questions[question];
        assert_eq!(q.answer.as_ref().unwrap(), guess);
        assert!(result.complete && result.ranker);
        self.states.push(json!({"name":PRACTICE[index].0,"question":question,"worker_ms":result.ms,"roundtrip_ms":elapsed,"programs":result.checked,"rule":&result.choices[0].rule}));
        assert!(!self.app.arc.revealed);
        self.capture(&format!("{name}-b"));
        self.click("Показать ответ");
        let view = self.capture(&format!("{name}-c"));
        assert!(self.app.arc.revealed);
        text_rect(&view, "Совпало");
    }
}

#[test]
#[ignore = "requires local semantic model files and an explicit ephemeral profile"]
fn rules_from_examples_in_the_client() {
    assert!(std::env::var_os("SHIRO_LAB_PLAYBACK").is_some());
    let root = PathBuf::from(std::env::var_os("SHIRO_SLOT_ENGINE").unwrap_or_else(|| ".".into()));
    let dir = PathBuf::from(std::env::var_os("SHIRO_RULES_LAB").unwrap());
    fs::create_dir_all(&dir).unwrap();
    let (ctx, mut app) = fixture(Page::Arc);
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
    let mut lab = Example {
        app,
        ctx,
        raster: Default::default(),
        dir,
        states: vec![],
        coordinates: vec![],
    };
    lab.capture("start");
    for (n, (caption, _)) in PRACTICE.iter().enumerate() {
        let prev = if n == 0 {
            "Задача 01 из 12"
        } else {
            PRACTICE[n - 1].0
        };
        lab.click(prev);
        lab.frame(vec![], &format!("menu-{n}"));
        lab.click(caption);
        assert_eq!(lab.app.arc.demo, Some(EXAMPLES.len() + n));
        lab.one(n, 0);
        lab.click("Задание 1");
        lab.click("Задание 2");
        assert_eq!(lab.app.arc.question, 1);
        lab.one(n, 1);
    }
    fs::write(
        lab.dir.join("trace.json"),
        serde_json::to_vec_pretty(&json!({"events":lab.coordinates,"results":lab.states})).unwrap(),
    )
    .unwrap();
}
