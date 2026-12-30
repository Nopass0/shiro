#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
mod arc;
mod archive;
mod audio;
mod bridge;
mod camera;
mod chess;
mod contact_files;
mod contacts;
mod cues;
mod desktop;
mod deskwork;
mod engine;
mod familiar;
mod file_copy;
mod initiative;
mod ink;
mod lessons;
mod local;
mod motor;
mod needle;
mod pages;
mod race_chat;
mod reader;
mod reflex;
mod replies;
mod stop_key;
mod studio;
mod theme;
mod voxel;
mod watch;

use bridge::Worker;
use desktop::{Halt, Snapshot, Target};
use egui::{self, *};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        atomic::Ordering::Acquire,
        mpsc::{self, Receiver},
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
    Deskwork,
    Notes,
    People,
    Camera,
    Chess,
    Reflex,
    Arc,
    Islands,
}
const PAGES: [(Page, &str, usize); 11] = [
    (Page::Chat, "Разговор", 0),
    (Page::Voice, "Голос", 1),
    (Page::Desk, "Действия", 2),
    (Page::Deskwork, "Задачи", 10),
    (Page::Notes, "Память", 3),
    (Page::People, "Люди", 4),
    (Page::Camera, "Камера", 9),
    (Page::Chess, "Шахматы", 5),
    (Page::Reflex, "Реакция", 6),
    (Page::Arc, "ARC-AGI", 7),
    (Page::Islands, "Острова", 8),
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
    need_stop_key: Arc<std::sync::atomic::AtomicBool>,
    ideas: initiative::Ideas,
    familiar: familiar::Familiar,
    reader: reader::Reader,
    page_cmd: String,
    text: String,
    warning: String,
    partial: String,
    listening_turn: u64,
    prefill_turn: u64,
    closed_turn: u64,
    race_chat: race_chat::Lane,
    #[cfg(test)]
    lab_playout: bool,
    spoken: String,
    current: String,
    id: u64,
    token: u64,
    guide_voice: Option<(u64, u64)>,
    pointer_bridge: Option<(u64, u64)>,
    pointer_turn: Option<(u64, u64, u64)>,
    generation: u64,
    mood: Value,
    result: Value,
    notes: Value,
    series: Option<desktop::BoardStep>,
    search: Option<needle::Search>,
    progress: Value,
    drawings: bool,
    guided: bool,
    zoom: f32,
    practice_fast: bool,
    practice_speak: bool,
    hint: String,
    ready: bool,
    busy: bool,
    emitting: bool,
    pending: bool,
    mic: bool,
    system: bool,
    talk: bool,
    breaths: bool,
    dry_voice: bool,
    pix: bool,
    learn: bool,
    gmail: bool,
    demo: bool,
    input_ready: bool,
    mode: usize,
    playing: String,
    lessons: lessons::Lessons,
    lesson: String,
    sequence: String,
    remember: String,
    answers: replies::Editor,
    query: String,
    show_archive: bool,
    episode_mic: bool,
    erase_archive: bool,
    erase_episode: Option<i64>,
    pins: bool,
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
    camera: camera::Camera,
    work: deskwork::Deskwork,
    copies: file_copy::Copies,
    letters: file_copy::Letters,
    feed: watch::Watch,
    contacts: contacts::Contacts,
    chess: chess::Chess,
    reflex: reflex::Reflex,
    arc: arc::ArcPage,
    voxel: voxel::Voxel,
    page: Page,
    state: State,
    worker: Option<Worker>,
    engine: Option<Worker>,
    sound: Arc<audio::Sound>,
    devices: audio::Devices,
    desktop: desktop::Lane<Inspected>,
    motor: motor::Motor,
    clock: Instant,
    sample: String,
    voice_mode: String,
    tone: f32,
    speed: f32,
    history: VecDeque<f32>,
    shortcuts: Receiver<(usize, Instant)>,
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
        let repaint = cc.egui_ctx.clone();
        let desktop = desktop::Lane::new(move || repaint.request_repaint());
        let profile = if cfg!(windows) {
            std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .map(|dir| dir.join("Shiro"))
        } else {
            None
        };
        let (sender, shortcuts) = mpsc::sync_channel(8);
        let halt = Halt::default();
        let emergency = halt.clone();
        let simulation_stop = sound.simulation_stop.clone();
        let camera = camera::Camera::default();
        let camera_stop = camera.emergency();
        let copies = file_copy::Copies::default();
        let copy_stop = copies.emergency();
        let letters = file_copy::Letters::default();
        let letter_stop = letters.emergency();
        let feed = watch::Watch::default();
        let feed_stop = feed.emergency();
        let closing = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let quit = closing.clone();
        let need_stop_key = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let arm_key = need_stop_key.clone();
        let ctx = cc.egui_ctx.clone();
        std::thread::spawn(move || {
            let mut prev = [false; 3];
            let mut stop_key = stop_key::Hotkey::default();
            while !quit.load(Acquire) {
                let tapped = stop_key.poll(arm_key.load(Acquire));
                for (i, held) in prev.iter_mut().enumerate() {
                    let key = desktop::down(0x77 + i as i32);
                    if (key && !*held) || (i == 1 && tapped) {
                        if i == 1 {
                            simulation_stop.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                            emergency.interrupt();
                            camera_stop.interrupt();
                            copy_stop.interrupt();
                            letter_stop.interrupt();
                            feed_stop.interrupt();
                        }
                        let _ = sender.try_send((i, Instant::now()));
                        ctx.request_repaint();
                    }
                    *held = key;
                }
                std::thread::sleep(Duration::from_millis(12));
            }
        });
        let mut state = State {
            halt,
            need_stop_key,
            talk: true,
            zoom: 1.7,
            practice_speak: true,
            ..State::default()
        };
        let mut page = Page::Chat;
        let mut slalom = false;

        for arg in std::env::args().skip(1) {
            if let Some(v) = arg.strip_prefix("--page=") {
                slalom = v == "slalom";
                page = match v {
                    "voice" => Page::Voice,
                    "desk" => Page::Desk,
                    "deskwork" => Page::Deskwork,
                    "chess" => Page::Chess,
                    "notes" => Page::Notes,
                    "people" => Page::People,
                    "camera" => Page::Camera,
                    "reflex" => Page::Reflex,
                    "arc" => Page::Arc,
                    "islands" | "slalom" => Page::Islands,
                    _ => Page::Chat,
                };
            }
            #[cfg(debug_assertions)]
            if let Some(v) = arg.strip_prefix("--probe=") {
                state.page_cmd = v.to_owned();
            }
            if arg == "--quiet" {
                state.talk = false;
            }
        }
        let worker = Worker::open(&root, false, None, cc.egui_ctx.clone())
            .map_err(|e| state.warning = e)
            .ok();
        let engine = Worker::open(&root, true, Some(sound.hook()), cc.egui_ctx.clone())
            .map_err(|e| state.warning = e)
            .ok();
        if let Some(audio) = &engine {
            if state.talk {
                audio.send(json!({"cmd":"warm"}));
            }
        }
        Self {
            camera,
            work: Default::default(),
            copies,
            letters,
            feed,
            contacts: Default::default(),
            chess: Default::default(),
            reflex: Default::default(),
            arc: Default::default(),
            voxel: if slalom {
                voxel::Voxel::at_slalom()
            } else {
                Default::default()
            },
            root,
            worker,
            engine,
            state,
            page,
            desktop,
            motor: motor::Motor::new(profile),
            sound,
            devices: Default::default(),
            clock: Instant::now(),
            sample: "Давай я сначала расскажу, как это работает, а потом мы вместе всё проверим."
                .into(),
            voice_mode: "auto".into(),
            tone: 0.,
            speed: 1.,
            history: VecDeque::from(vec![0.; 46]),
            last_meter: Instant::now(),
            shortcuts,
            closing,
        }
    }
    fn refresh_stop_key(&self) {
        let s = &self.state;
        let active = self.state.reader.working()
            || self.feed.active()
            || !self.camera.idle_for_window()
            || self.copies.in_progress()
            || self.letters.in_progress()
            || self.voxel.active()
            || self.work.in_progress()
            || s.busy
            || s.pending
            || s.emitting
            || s.series.is_some()
            || s.search.is_some()
            || self.sound.queued() > 0;
        s.need_stop_key
            .store(active, std::sync::atomic::Ordering::Release);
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
        if self.page == Page::Chat {
            self.drop_spoken();
        }
        if self.state.reader.active() {
            self.close_reader();
        }
        if self.page == Page::Desk {
            self.copies.leave();
            self.letters.stop();
            self.feed.close(self.worker.as_ref());
        }
        if self.page == Page::Notes {
            self.state.answers.reset();
            self.state.lessons.close();
            self.state.notes = Value::Null;
        }
        if self.page == Page::People {
            self.contacts.leave();
        }
        if self.page == Page::Camera {
            self.stop_camera();
        }
        if self.page == Page::Deskwork {
            self.stop_work();
        }
        ink::hide();
        if self.page == Page::Reflex {
            self.reflex.stop();
        }
        if self.page == Page::Chess {
            self.chess.stop();
        }
        if self.page == Page::Arc {
            self.arc.leave();
        }
        if self.page == Page::Islands {
            self.voxel.stop();
            self.leave_race_chat();
        }
        if self.state.series.is_some() || self.state.search.is_some() {
            self.stop();
        }
        self.page = page;
        self.state.pointer_bridge = None;
        if self.state.mic {
            self.send_audio(
                json!({"cmd":"support","generation":self.state.generation,"chat":page==Page::Chat}),
            );
        }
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
                // Leave room for the practice heading as well as status and audio controls.
                let gap = ui.spacing().item_spacing.y;
                let pitch = (ui.available_height() - 265.) / PAGES.len() as f32;
                ui.spacing_mut().item_spacing.y = (pitch - 24.).clamp(1., gap);
                let row_h = (pitch - ui.spacing().item_spacing.y).clamp(23., 43.);
                for (page, label, glyph) in PAGES {
                    if page == Page::Chess {
                        ui.add_space(12.);
                        ui.label(title(" ПРАКТИКА", 10.5, FAINT));
                        ui.add_space(1.);
                    }
                    let (r, res) =
                        ui.allocate_exact_size(vec2(ui.available_width(), row_h), Sense::click());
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
                    icon(ui.painter(), r.left_center() + vec2(21., 0.), glyph, color);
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
                ui.spacing_mut().item_spacing.y = gap;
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
                        self.emergency_stop();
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
        ink::hide();
        self.stop_camera();
        self.stop_work();
        self.copies.leave();
        self.letters.stop();
        self.feed.close(self.worker.as_ref());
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
        // Events from the focused window also work if another application
        // has already reserved the global shortcut.
        if ctx.input(|i| i.key_pressed(Key::F9)) {
            self.state.halt.interrupt();
        }
        self.idea_input(ctx);
        if self.feed.active() && ctx.input(|i| i.viewport().minimized == Some(true)) {
            self.feed.close(self.worker.as_ref());
        }
        self.tick();
        self.copies.poll(ctx);
        self.letters.poll(ctx);
        let stream_window = if self.page == Page::Desk
            && !self.state.demo
            && !self.state.busy
            && !self.state.pending
            && !ctx.input(|i| i.viewport().minimized == Some(true))
        {
            self.state.target.as_ref()
        } else {
            None
        };
        self.feed.tick(ctx, self.worker.as_ref(), stream_window);
        self.tick_spoken_screen();
        self.tick_guide();
        if let Some(reason) = self.feed.take_detach() {
            self.state.target = None;
            self.state.shot = None;
            self.state.pix = false;
            self.state.status.clear();
            // A route can show its own review prompt while detaching.
            if !reason.is_empty() {
                self.state.warning = reason;
            }
        }
        self.camera.tick(
            self.worker.as_ref(),
            self.page != Page::Camera || ctx.input(|i| i.viewport().minimized == Some(true)),
        );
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
        ctx.request_repaint_after(Duration::from_millis(if active {
            32
        } else if !self.state.ready || self.page == Page::Voice {
            120
        } else {
            330
        }));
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
                if !matches!(self.page, Page::Chess | Page::Reflex | Page::Islands) {
                    let heading = match self.page {
                        Page::Chat if self.state.reader.active() => "Документ",
                        Page::Chat => "Разговор",
                        Page::Voice => "Голос Shiro",
                        Page::Notes => "Память",
                        Page::People => "Люди",
                        Page::Camera => "Камера",
                        Page::Deskwork => "Задачи",
                        Page::Arc => "Закономерности",
                        _ => "Действия",
                    };
                    ui.horizontal(|ui| {
                        ui.label(title(heading, 26., INK));
                        if self.page == Page::Chat {
                            self.reader_toggle(ui);
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let mood = string(&self.state.mood["mood"]);
                            let listening = self.state.mic || self.state.system;
                            let status = if let Some(signal) = self.state.familiar.headline() {
                                signal
                            } else if self.sound.held() {
                                "Слушаю"
                            } else if self.sound.queued() > 0 {
                                "Говорю"
                            } else if self.state.emitting {
                                "Готовлю голос"
                            } else if self.state.busy {
                                "Думаю"
                            } else if listening && self.state.input_ready {
                                "Слушаю"
                            } else if self.state.reader.working() {
                                "Читаю"
                            } else if self.worker.is_none() {
                                if self.page == Page::Deskwork {
                                    "Только задачи"
                                } else {
                                    "Без диалога"
                                }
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
                    Page::Camera => self.camera_page(ui),
                    Page::Deskwork => self.work_page(ui),
                    Page::People => {
                        if let Some(req) = self.contacts.ui(ui, self.state.ready) {
                            if !self.post(json!({"cmd":"people","request":req})) {
                                self.contacts.failed();
                            }
                        }
                    }
                    Page::Desk => self.desk(ui),
                    Page::Arc => {
                        if let Some(req) = self.arc.ui(ui, self.state.ready && !self.state.busy) {
                            if req.get("op").and_then(Value::as_str) == Some("cancel") {
                                self.stop();
                            } else if !self
                                .post(json!({"cmd":"arc","id":self.state.id,"request":req}))
                            {
                                self.arc.failed();
                            }
                        }
                    }
                    Page::Chess | Page::Reflex | Page::Islands => {
                        let w = ui.available_width();
                        let h = (ui.available_height() - 65.).max(260.);
                        let y = ui
                            .allocate_ui_with_layout(
                                vec2(w, h),
                                Layout::top_down(Align::Min),
                                |ui| {
                                    if self.page == Page::Chess {
                                        self.chess.ui(ui)
                                    } else if self.page == Page::Islands {
                                        self.island_frame(ui)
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
        self.work_tick(ctx);
        self.sync_race();
        self.idea_tick();
        self.refresh_stop_key();
    }
}
fn main() -> eframe::Result<()> {
    #[cfg(windows)]
    if std::env::args().any(|x| x == "--practice-visual") {
        watch::trail_window::run();
        return Ok(());
    }
    #[allow(unused_mut)]
    let mut size = [1156., 806.];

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

#[cfg(all(test, windows))]
#[path = "../tests/lesson/native.rs"]
mod lesson_windows;
