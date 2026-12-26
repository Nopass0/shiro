#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
mod audio;
mod bridge;
mod chess;
mod desktop;
mod engine;
mod pages;
mod reflex;
mod studio;
mod theme;

use bridge::Worker;
use desktop::{Halt, Snapshot, Target};
use egui::{self, *};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        atomic::Ordering::Acquire,
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    time::{Duration, Instant},
};
use theme::*;

#[derive(PartialEq, Clone, Copy)]
enum Page {
    Chat,
    Voice,
    Desk,
    Notes,
    Chess,
    Reflex,
}
const PAGES: [(Page, &str); 6] = [
    (Page::Chat, "Разговор"),
    (Page::Voice, "Голос"),
    (Page::Desk, "Действия"),
    (Page::Notes, "Память"),
    (Page::Chess, "Шахматы"),
    (Page::Reflex, "Реакция"),
];

#[derive(Default, Clone)]
struct Line {
    user: bool,
    body: String,
    info: String,
    recording: String,
}
struct Inspected {
    id: u64,
    message: Value,
    result: Result<Option<Snapshot>, String>,
}
#[derive(Default)]
struct State {
    page_cmd: String,
    text: String,
    warning: String,
    partial: String,
    spoken: String,
    current: String,
    id: u64,
    token: u64,
    generation: u64,
    mood: Value,
    result: Value,
    notes: Value,
    ready: bool,
    busy: bool,
    emitting: bool,
    pending: bool,
    mic: bool,
    system: bool,
    talk: bool,
    pix: bool,
    learn: bool,
    gmail: bool,
    demo: bool,
    input_ready: bool,
    mode: usize,
    playing: String,
    lesson: String,
    sequence: String,
    remember: String,
    query: String,
    forget: Option<(String, i64)>,
    target: Option<Target>,
    shot: Option<Snapshot>,
    status: String,
    listening_for: String,
    events: VecDeque<String>,

    halt: Halt,
    lines: VecDeque<Line>,
}
struct App {
    root: PathBuf,
    chess: chess::Chess,
    reflex: reflex::Reflex,
    page: Page,
    state: State,
    worker: Option<Worker>,
    engine: Option<Worker>,
    sound: Arc<audio::Sound>,
    devices: audio::Devices,
    tx: Sender<Inspected>,
    rx: Receiver<Inspected>,
    clock: Instant,
    sample: String,
    tone: f32,
    speed: f32,
    history: VecDeque<f32>,
    shortcuts: Receiver<usize>,
    closing: Arc<std::sync::atomic::AtomicBool>,
    last_meter: Instant,
}
fn string(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}
fn percent(v: &Value) -> f32 {
    v.as_f64().unwrap_or_default() as f32
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::setup(&cc.egui_ctx);
        let root = bridge::root();
        let sound = audio::Sound::new();
        let (tx, rx) = mpsc::channel();
        let (sender, shortcuts) = mpsc::sync_channel(8);
        let closing = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let quit = closing.clone();
        let ctx = cc.egui_ctx.clone();
        std::thread::spawn(move || {
            let mut prev = [false; 3];
            while !quit.load(Acquire) {
                for (i, held) in prev.iter_mut().enumerate() {
                    let key = desktop::down(0x77 + i as i32);
                    if key && !*held {
                        let _ = sender.try_send(i);
                        ctx.request_repaint();
                    }
                    *held = key;
                }
                std::thread::sleep(Duration::from_millis(12));
            }
        });
        let mut state = State {
            talk: true,
            ..State::default()
        };
        let mut page = Page::Chat;
        #[cfg(debug_assertions)]
        for arg in std::env::args().skip(1) {
            if let Some(v) = arg.strip_prefix("--page=") {
                page = match v {
                    "voice" => Page::Voice,
                    "desk" => Page::Desk,
                    "chess" => Page::Chess,
                    "notes" => Page::Notes,
                    "reflex" => Page::Reflex,
                    _ => Page::Chat,
                };
            }
            if let Some(v) = arg.strip_prefix("--probe=") {
                state.page_cmd = v.to_owned();
            }
            if arg == "--quiet" {
                state.talk = false;
            }
        }
        let worker = Worker::open(&root, false, None)
            .map_err(|e| state.warning = e)
            .ok();
        let engine = Worker::open(&root, true, Some(sound.hook()))
            .map_err(|e| state.warning = e)
            .ok();
        Self {
            chess: Default::default(),
            reflex: Default::default(),
            root,
            worker,
            engine,
            state,
            page,
            tx,
            rx,
            sound,
            devices: Default::default(),
            clock: Instant::now(),
            sample: "Давай я сначала расскажу, как это работает, а потом мы вместе всё проверим."
                .into(),
            tone: 0.,
            speed: 1.,
            history: VecDeque::from(vec![0.; 46]),
            last_meter: Instant::now(),
            shortcuts,
            closing,
        }
    }
    fn volume(&self) -> f32 {
        let v = self
            .sound
            .out_level
            .load(Acquire)
            .max(self.sound.mic_level.load(Acquire))
            .max(self.sound.desktop_level.load(Acquire));
        (v as f32 / 32768.).sqrt().min(1.)
    }
    fn navigate(&mut self, page: Page) {
        if self.page == page {
            return;
        }
        if self.page == Page::Reflex {
            self.reflex.stop();
        }
        if self.page == Page::Chess {
            self.chess.stop();
        }
        self.page = page;
        if page == Page::Notes {
            self.notes();
        }
    }
    fn side(&mut self, ctx: &Context) {
        SidePanel::left("nav")
            .exact_width(198.)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(BAR)
                    .inner_margin(Margin::symmetric(16, 18)),
            )
            .show(ctx, |ui| {
                logo(ui);
                ui.add_space(17.);
                for (i, (page, label)) in PAGES.into_iter().enumerate() {
                    if i == 4 {
                        ui.add_space(12.);
                        ui.label(title(" ПРАКТИКА", 10.5, FAINT));
                        ui.add_space(1.);
                    }
                    let (r, res) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 43.), Sense::click());
                    let active = self.page == page;
                    let res = res.on_hover_cursor(CursorIcon::PointingHand);
                    let color = if active {
                        MINT
                    } else if res.hovered() {
                        INK
                    } else {
                        MUTE
                    };
                    if active || res.hovered() {
                        ui.painter()
                            .rect_filled(r, 12., if active { TURQ } else { PANEL });
                    }
                    icon(ui.painter(), r.left_center() + vec2(21., 0.), i, color);
                    ui.painter().text(
                        r.left_center() + vec2(43., 0.),
                        Align2::LEFT_CENTER,
                        label,
                        font(14., active),
                        color,
                    );
                    if res.clicked() {
                        self.navigate(page);
                    }
                }
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    let stop = Button::new(title("Стоп        F9", 14., CORAL))
                        .fill(rgb(54, 37, 52))
                        .corner_radius(11)
                        .stroke(Stroke::NONE);
                    if ui
                        .add_sized([ui.available_width(), 40.], stop)
                        .on_hover_cursor(CursorIcon::PointingHand)
                        .clicked()
                    {
                        self.stop();
                    }
                    ui.add_space(5.);
                    if switch(ui, "Голос Shiro", &mut self.state.talk) && !self.state.talk {
                        self.silence();
                        self.devices.mute();
                    }
                    let a = switch(ui, "Звук Windows", &mut self.state.system);
                    let b = switch(ui, "Микрофон", &mut self.state.mic);
                    if a || b {
                        self.listening();
                    }
                    ui.add_space(2.);
                    ui.separator();
                    ui.add_space(5.);
                    let (r, _) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 25.), Sense::hover());
                    let msg = if self.worker.is_none() {
                        ("Нет связи", CORAL)
                    } else if self.state.ready {
                        ("Локально", MINT)
                    } else {
                        ("Загрузка", AMBER)
                    };
                    ui.painter()
                        .circle_filled(r.left_center() + vec2(6., 0.), 4., msg.1);
                    ui.painter().text(
                        r.left_center() + vec2(20., -1.),
                        Align2::LEFT_CENTER,
                        msg.0,
                        font(13., true),
                        msg.1,
                    );
                });
            });
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.state.halt.stop();
        self.closing
            .store(true, std::sync::atomic::Ordering::Release);
        self.sound.set_input(0);
        self.devices.stop_input();
        self.devices.mute();
    }
}
impl eframe::App for App {
    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        self.tick();
        if self.last_meter.elapsed().as_millis() >= 54 {
            self.last_meter = Instant::now();
            self.history.pop_front();
            self.history.push_back(self.volume());
        }
        let active = self.state.busy
            || self.state.mic
            || self.state.system
            || self.sound.queued() > 0
            || self.state.emitting
            || self.state.pending;
        ctx.request_repaint_after(Duration::from_millis(if active { 25 } else { 88 }));
        self.side(ctx);
        let x = if ctx.available_rect().width() < 840. {
            20
        } else {
            32
        };
        CentralPanel::default()
            .frame(Frame::new().fill(BG).inner_margin(Margin::symmetric(x, 24)))
            .show(ctx, |ui| {
                if !self.state.warning.is_empty() {
                    card(rgb(58, 41, 48), 9).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            if ui.small_button("Закрыть").clicked() {
                                self.state.warning.clear();
                            }
                            ui.label(text(
                                self.state.warning.chars().take(200).collect::<String>(),
                                12.,
                                CORAL,
                            ));
                        });
                    });
                }
                if !matches!(self.page, Page::Chess | Page::Reflex) {
                    let heading = match self.page {
                        Page::Chat => "Разговор",
                        Page::Voice => "Голос Shiro",
                        Page::Notes => "Память",
                        _ => "Действия",
                    };
                    ui.horizontal(|ui| {
                        ui.label(title(heading, 26., INK));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let mood = string(&self.state.mood["mood"]);
                            let listening = self.state.mic || self.state.system;
                            let status = if self.sound.held() {
                                "Слушаю"
                            } else if self.sound.queued() > 0 {
                                "Говорю"
                            } else if self.state.emitting {
                                "Готовлю голос"
                            } else if self.state.busy {
                                "Думаю"
                            } else if listening && self.state.input_ready {
                                "Слушаю"
                            } else if self.state.ready {
                                "На связи"
                            } else {
                                "Запуск"
                            };
                            badge(ui, status, MINT, TURQ);
                            if !mood.is_empty() {
                                badge(ui, mood, LILAC, PLUM);
                            }
                        });
                    });
                    ui.add_space(9.);
                }
                match self.page {
                    Page::Voice => self.studio(ui),
                    Page::Chat => self.chat(ui),
                    Page::Notes => self.memory(ui),
                    Page::Desk => self.desk(ui),
                    Page::Chess | Page::Reflex => {
                        let w = ui.available_width();
                        let h = (ui.available_height() - 65.).max(260.);
                        let y = ui
                            .allocate_ui_with_layout(
                                vec2(w, h),
                                Layout::top_down(Align::Min),
                                |ui| {
                                    if self.page == Page::Chess {
                                        self.chess.ui(ui)
                                    } else {
                                        self.reflex.ui(ui)
                                    }
                                },
                            )
                            .inner;
                        if let Some(answer) = y {
                            self.respond(&answer, "", "");
                        }
                        self.entry(ui);
                    }
                }
            });
    }
}
fn main() -> eframe::Result<()> {
    #[allow(unused_mut)]
    let mut size = [1156., 806.];
    #[cfg(debug_assertions)]
    if std::env::args().any(|x| x == "--compact") {
        size = [892., 832.];
    }
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("Shiro")
            .with_inner_size(size)
            .with_min_inner_size([886., 644.]),
        vsync: true,
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native("Shiro", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
