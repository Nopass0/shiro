//! Exercise the real Rust -> Python bridge in Lite with synthetic local files.
//! The harness controls the app via test pointer events. No OS I/O devices used.
use super::*;
use crate::bridge::Worker;
use egui::{Context, Event, FullOutput, Modifiers, PointerButton};
use serde_json::json;

const W: usize = 980;
const H: usize = 758;
#[path = "../deskwork/sheet/autoplay/paint.rs"]
mod paint;

struct Movie {
    ctx: Context,
    painter: paint::Raster,
    dest: PathBuf,
}

impl Movie {
    fn frame(&mut self, a: &mut crate::App, events: Vec<Event>) -> FullOutput {
        let f = draw(&self.ctx, a, egui::vec2(W as f32, H as f32), events);
        self.painter.update(&f.textures_delta);
        f
    }
    fn release(&mut self, f: &FullOutput) {
        self.painter.finish(&f.textures_delta);
    }
    fn store(&mut self, f: &FullOutput, tag: &str) {
        let image = self.painter.paint(&self.ctx, f);
        let rgb: Vec<_> = image
            .pixels
            .iter()
            .flat_map(|p| [p.r(), p.g(), p.b()])
            .collect();
        image::save_buffer(
            self.dest.join(format!("{tag}.png")),
            &rgb,
            W as u32,
            H as u32,
            image::ColorType::Rgb8,
        )
        .unwrap();
        self.release(f);
    }
    fn click(&mut self, a: &mut crate::App, p: egui::Pos2, name: &str) {
        for pressed in [true, false] {
            let f = self.frame(
                a,
                vec![
                    Event::PointerMoved(p),
                    Event::PointerButton {
                        pos: p,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
            if pressed {
                self.store(&f, name);
            } else {
                self.release(&f);
            }
        }
    }
}

#[test]
#[ignore = "real local model, output path and worker required"]
fn document_live() {
    let root = std::env::var_os("SHIRO_AUDIO_LAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let dest =
        PathBuf::from(std::env::var_os("SHIRO_READ_OUTPUT").expect("test directory required"));
    fs::create_dir_all(&dest).unwrap();
    let (ctx, mut a) = fixture(Page::Chat);
    let mut m = Movie {
        ctx: ctx.clone(),
        painter: Default::default(),
        dest,
    };
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    let now = Instant::now();
    loop {
        let ready = worker
            .rx
            .recv_timeout(Duration::from_secs(50))
            .expect("local worker");
        if ready["event"] == "ready" {
            a.state.mood = ready["mood"].clone();
            break;
        }
        assert_ne!(ready["event"], "error");
        assert!(now.elapsed() < Duration::from_secs(60));
    }
    a.root = root;
    a.worker = Some(worker);
    let f = m.frame(&mut a, vec![]);
    m.release(&f);
    let f = m.frame(&mut a, vec![]);
    let entry = text_rect(&f, "Поиск в файле").center();
    m.release(&f);
    m.click(&mut a, entry, "open");
    let mut report = Vec::new();
    for (tag,q,doc,expected) in [
        ("budget","Какой бюджет проекта «Сокол»?",
         "Проект «Сокол». Бюджет 84 300 рублей. Потрачено 52 410 рублей. Проект «Сокол 2». Бюджет 84 390 рублей.",Some("84 300 рублей")),
        ("spent","Сколько потратили на проект «Сокол»?",
         "Проект «Сокол». Бюджет 84 300 рублей. Потрачено 52 410 рублей. Проект «Сокол 2». Бюджет 84 390 рублей.",Some("52 410 рублей")),
        ("absent","Сколько потратили на проект «Сокол»?",
         "Проект «Сокол». Бюджет 84 300 рублей. Проект «Сокол 2». Потрачено 52 410 рублей.",None),
        ("revoked","Когда начнётся встреча?",
         "Начало встречи в 14:15. Встречу перенесли. Новая дата пока не назначена.",None),
    ] {
        let data=Fixture::new(doc);
        a.state.reader.pick(Some(data.0.clone()),&ctx,&a.state.halt);
        wait(&ctx,&mut a.state.reader);
        assert!(a.state.reader.doc.is_some(),"{}",a.state.reader.notice);
        a.ask(q,false);
        let f=m.frame(&mut a,vec![]);m.release(&f);
        wait(&ctx,&mut a.state.reader);
        for _ in 0..2{
            let f=m.frame(&mut a,vec![]);m.release(&f);
        }
        let f=m.frame(&mut a,vec![]);
        let pos=text_rect(&f,"Найти ответ").center();
        m.store(&f,&format!("{tag}-select"));
        m.click(&mut a,pos,&format!("{tag}-click"));
        let start=Instant::now();
        assert!(a.state.reader.working(),"did not dispatch {tag}, {}",a.state.reader.notice);
        while a.state.reader.working() {
            let f=m.frame(&mut a,vec![]);m.release(&f);
            assert!(start.elapsed()<Duration::from_secs(25));
            if a.state.reader.working(){std::thread::sleep(Duration::from_millis(4));}
        }
        let ms=start.elapsed().as_secs_f64()*1000.;
        let f=m.frame(&mut a,vec![]);m.release(&f);
        let f=m.frame(&mut a,vec![]);
        m.store(&f,&format!("{tag}-result"));
        let result=a.state.reader.literal.map(|(n,i,j)|a.state.reader.found.as_ref().unwrap().quotes[n].text[i..j].to_owned());
        assert!(a.state.lines.is_empty() && !a.state.busy);
        assert_eq!(result.as_deref(),expected,"{tag} {}",a.state.reader.notice);
        assert!(!f.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text()=="Возможный ответ")));
        assert!(a.state.reader.found.as_ref().unwrap().quotes.iter().all(|p|p.value.is_none()));
        if expected.is_none() {
            assert!(a.state.reader.notice.starts_with("Не уверена"),"{}",a.state.reader.notice);
            text_rect(&f,&a.state.reader.notice);
            assert!(!f.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text()=="Слушать ответ")));
        } else {text_rect(&f,"Копировать ответ");}
        report.push(json!({"case":tag,"query":q,"input":doc,"result":result,"notice":a.state.reader.notice,
            "ms_since_test_click":ms,"center":[pos.x,pos.y]}));
    }
    a.close_reader();
    assert!(a.state.reader.literal.is_none() && a.state.reader.doc.is_none());
    fs::write(
        m.dest.join("cases.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}
