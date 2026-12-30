//! Изолированный тест рабочего экрана с вымышленной таблицей. Команды
//! подтверждения в обычном маршруте задаёт драйвер. Отдельная проверка
//! решения по пикселям подаёт выбранную сетью точку в это же окно.
use super::{tests::root, *};
use crate::{
    pages::layout_tests::{fixture, text_rect},
    App, Page,
};
use egui::{
    vec2, DroppedFile, Event, FullOutput, Modifiers, PointerButton, Pos2, RawInput, Rect,
    ViewportCommand, ViewportId,
};
use image::{
    codecs::png::{CompressionType, FilterType, PngEncoder},
    ExtendedColorType, ImageEncoder,
};
use std::{fs, sync::Arc};
#[path = "mail/continuation.rs"]
mod continuation;
#[path = "mail/decision.rs"]
mod decision;
#[path = "mail/envelope.rs"]
mod envelope;
#[path = "mail/folder.rs"]
mod folder_cases;
#[path = "mail/goals.rs"]
mod goals;
#[path = "mail/matched.rs"]
mod matched;
#[path = "mail/outbox.rs"]
mod outbox;
#[path = "mail/paint.rs"]
mod paint;
#[path = "mail/paired.rs"]
mod paired;
#[path = "mail/plan.rs"]
mod plan;
#[path = "mail/preference.rs"]
mod preference;
#[path = "mail/proof.rs"]
mod proof;
#[path = "mail/receipt.rs"]
mod receipt;
#[path = "mail/subset.rs"]
mod subset;
#[path = "mail/transfer.rs"]
mod transfer;
#[cfg(windows)]
#[path = "mail/window.rs"]
mod window;
pub(in crate::deskwork) use envelope::run_envelope;

const W: usize = 1120;
const H: usize = 870;
const COMMAND: &str = "Только расхождения по поставкам, возвратам и выручке";
const NAMES: [&str; 34] = [
    "Филиал",
    "Доставка",
    "Поставки",
    "Фура",
    "Водители",
    "Парк",
    "Склад",
    "Линии",
    "Товар",
    "Пробег",
    "Заявки",
    "Продажи",
    "Остаток",
    "Поставки 2",
    "Услуги",
    "Код 01",
    "Долги",
    "Возвраты",
    "Реклама",
    "Кассы",
    "Бонусы",
    "Код 10",
    "Возвраты 2",
    "Доходы",
    "Траты",
    "Напитки",
    "Обеды",
    "Сборы",
    "План",
    "Скидки",
    "Премии",
    "Платежи",
    "Выручка 2",
    "Выручка, ₽",
];
const SOURCE: &str = "Партии.csv";

fn sample() -> String {
    let mut out = NAMES.join(";") + "\r\n";
    let mut total = [0; NAMES.len()];
    for site in 1..=128 {
        out += &format!("Сектор-{site:03}");
        for (j, sum) in total.iter_mut().enumerate().skip(1) {
            let amount = match j {
                2 => 67 + (site * 7) % 14,
                17 => site % 6,
                33 => 145678 + (site * 1873) % 46000,
                _ => (j * 3 + site * 7) % 33,
            };
            *sum += amount;
            if j == 33 {
                out += &format!(";{},{:02}", amount / 100, amount % 100)
            } else {
                out += &format!(";{amount}")
            }
        }
        out += "\r\n";
    }
    total[2] += 12; // Правимым итогам нужны отклонения обоих знаков.
    total[21] += 29; // Расхождение не должно попасть в письмо без выбора.
    total[33] -= 1874;
    out += "Итого";
    for (j, n) in total.iter().enumerate().skip(1) {
        if j == 33 {
            out += &format!(";{},{:02}", n / 100, n % 100)
        } else {
            out += &format!(";{n}")
        }
    }
    out + "\r\n"
}

struct Lab {
    size: [usize; 2],
    scene: PathBuf,
    ctx: Context,
    app: App,
    raster: paint::Raster,
    #[cfg(windows)]
    window: window::Window,
    out: FullOutput,
    start: Instant,
    events: Vec<serde_json::Value>,
    captures: Vec<Event>,
    pages: usize,
}

impl Lab {
    fn new(scene: PathBuf) -> Self {
        let (ctx, mut app) = fixture(Page::Deskwork);
        app.root = root();
        Self {
            size: [W, H],
            scene,
            ctx,
            app,
            raster: Default::default(),
            #[cfg(windows)]
            window: window::Window::new(),
            out: FullOutput::default(),
            start: Instant::now(),
            events: vec![],
            captures: vec![],
            pages: 0,
        }
    }
    fn log(&mut self, kind: &str, detail: serde_json::Value) {
        let ms = self.start.elapsed().as_millis() as u64;
        self.events
            .push(json!({"ms":ms,"kind":kind,"detail":detail}));
    }
    fn save_frame(&mut self, stage: &str, markers: Vec<egui::UserData>) {
        let image = self.raster.paint(&self.ctx, &self.out);
        #[cfg(windows)]
        let image = self.window.capture(image);
        let image = if self.size == [W, H] {
            image
        } else {
            image.region(
                &Rect::from_min_size(Pos2::ZERO, vec2(self.size[0] as f32, self.size[1] as f32)),
                None,
            )
        };
        let file = format!("{:02}-{stage}.png", self.events.len());
        let online = !markers.is_empty();
        self.log("frame", json!({"file":file,"stage":stage,"capture":online}));
        let bytes: Vec<u8> = image
            .pixels
            .iter()
            .flat_map(|p| [p.r(), p.g(), p.b()])
            .collect();
        let sink = fs::File::create_new(self.scene.join(&file)).unwrap();
        PngEncoder::new_with_quality(sink, CompressionType::Fast, FilterType::Sub)
            .write_image(
                &bytes,
                self.size[0] as u32,
                self.size[1] as u32,
                ExtendedColorType::Rgb8,
            )
            .unwrap();
        if online {
            let image = Arc::new(image);
            for marker in markers {
                self.pages += 1;
                self.captures.push(Event::Screenshot {
                    viewport_id: ViewportId::ROOT,
                    user_data: marker,
                    image: image.clone(),
                });
            }
        }
        eprintln!("{} ms {stage}", self.start.elapsed().as_millis());
    }
    fn tick(&mut self, events: Vec<Event>, drop: Option<PathBuf>, stage: Option<&str>) {
        self.tick_files(events, drop.into_iter().collect(), stage)
    }
    fn tick_files(&mut self, mut events: Vec<Event>, files: Vec<PathBuf>, stage: Option<&str>) {
        self.raster.finish(&self.out.textures_delta);
        events.append(&mut self.captures);
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(
                Pos2::ZERO,
                vec2(self.size[0] as f32, self.size[1] as f32),
            )),
            events,
            dropped_files: files
                .into_iter()
                .map(|p| DroppedFile {
                    path: Some(p),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(1.);
        self.out = self.ctx.run(input, |ctx| {
            eframe::App::update(&mut self.app, ctx, &mut eframe::Frame::_new_kittest())
        });
        self.raster.update(&self.out.textures_delta);
        let markers: Vec<_> = self.out.viewport_output[&ViewportId::ROOT]
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                ViewportCommand::Screenshot(marker) => Some(marker.clone()),
                _ => None,
            })
            .collect();
        if !markers.is_empty() || stage.is_some() {
            self.save_frame(stage.unwrap_or("scan"), markers);
        }
    }
    fn view(&mut self, stage: &str) {
        self.tick(vec![], None, None);
        self.tick(vec![], None, Some(stage));
    }
    fn settle(&mut self, stage: &str) {
        let start = Instant::now();
        loop {
            self.tick(vec![], None, None);
            if !self.app.work.sheet.active() {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(55),
                "Этап {stage} завис"
            );
            thread::sleep(Duration::from_millis(15));
        }
        self.view(stage);
        eprintln!("{} {}", stage, self.app.work.sheet.status);
    }
    // Скрипт внешних подтверждений. Координаты самих флажков ему неизвестны.
    fn click(&mut self, name: &str) {
        let area = text_rect(&self.out, name);
        let pos = Pos2::new(area.center().x.round(), area.center().y.round());
        assert!(
            pos.x > 0. && pos.x < self.size[0] as f32 && pos.y > 0. && pos.y < self.size[1] as f32
        );
        self.log("driver", json!({"label":name,"x":pos.x,"y":pos.y}));
        self.press(pos);
    }
    fn press(&mut self, pos: Pos2) {
        for pressed in [true, false] {
            #[cfg(windows)]
            self.window.button(pos, pressed);
            self.tick(
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
                None,
                None,
            );
        }
    }
    fn run(&mut self) {
        self.view("start");
        text_rect(&self.out, "Сверить таблицу");
        self.log("drop", json!(SOURCE));
        self.tick(vec![], Some(self.scene.join(SOURCE)), None);
        self.settle("separator");
        assert!(self.app.work.sheet.retry.is_some());
        self.click("Авто");
        self.view("options");
        self.click("Точка с запятой");
        self.settle("loaded");
        text_rect(&self.out, "Предложить");
        self.click("Сверь заказы и сумму без объёма");
        self.log("prompt", json!(COMMAND));
        self.tick(vec![Event::Text(COMMAND.into())], None, None);
        self.view("prompt");
        self.click("Выбрать по окну");
        self.settle("selected");
        let task = self.app.work.sheet.preview.as_ref().unwrap();
        assert_eq!(task.selected, vec![2, 17, 33]);
        assert!(task.only_differences && task.diff_count() == 2);
        assert!(self.pages >= 4 && self.pages % 2 == 0);
        let book = task.source.output();
        assert!(!book.exists());
        self.click("Следующий");
        self.view("middle");
        text_rect(&self.out, "2 из 3 · Возвраты");
        self.click("Следующий");
        self.view("last");
        text_rect(&self.out, "3 из 3 · Выручка, ₽");
        self.click("К сохранению");
        self.view("verify");
        self.click("Сохранить новый XLSX");
        self.settle("saved");
        let report = self.app.work.sheet.saved.as_ref().unwrap();
        assert_eq!(report.book.path(), book);
        let mail = report.book.destination().unwrap().to_owned();
        assert!(book.is_file() && !mail.exists());
        self.click("Подготовить письмо");
        self.view("draft");
        let report = self.app.work.sheet.saved.as_ref().unwrap();
        assert!(report.only_differences && !report.details);
        assert!(report.letter.body.contains("Поставки") && report.letter.body.contains("Выручка"));
        assert!(
            !report.letter.body.contains("Возвраты") && !report.letter.body.contains("Сектор-")
        );
        self.click("Сохранить черновик EML");
        self.settle("finished");
        text_rect(&self.out, "Книга и черновик проверены");
        assert_eq!(self.app.work.sheet.written, Some((book, mail)));
        assert_eq!(
            fs::read(self.scene.join(SOURCE)).unwrap(),
            sample().as_bytes()
        );
        self.log(
            "checked",
            json!({"selected":[2,17,33],"differences":[2,33],"source_unchanged":true}),
        );
    }
}

impl Drop for Lab {
    fn drop(&mut self) {
        #[cfg(windows)]
        let (transport, captures) = (self.window.transport(), self.window.captures());
        #[cfg(not(windows))]
        let (transport, captures) = ("egui CPU", [0usize; 2]);
        let record = json!({
            "transport":transport,"print_window":captures[0],"wm_printclient":captures[1],
            "render":"egui mesh CPU","width":self.size[0],"height":self.size[1],
            "captures":self.pages,"events":self.events
        });
        let _ = fs::write(
            self.scene.join("route.json"),
            serde_json::to_vec_pretty(&record).unwrap(),
        );
    }
}

#[test]
#[ignore = "Нужны SHIRO_FORM_LAB=1, зависимости OCR и отдельный каталог staging/office-mail."]
fn office_mail_route() {
    if std::env::var("SHIRO_FORM_LAB").as_deref() != Ok("1") {
        return;
    }
    let out = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-mail");
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::create_dir(&out).unwrap();
    fs::write(out.join(SOURCE), sample()).unwrap();
    let mut lab = Lab::new(out);
    lab.run();
}
