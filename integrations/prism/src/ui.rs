//! Two side-by-side policies see only pixels from their own private buffers.
#[allow(dead_code)]
#[path = "../../course/src/api.rs"]
mod api;
#[allow(dead_code)]
#[path = "../../course/src/canvas.rs"]
mod canvas;
#[allow(dead_code)]
#[path = "../../course/src/clock.rs"]
mod clock;
use crate::trial::{Config, Mode, Rate, Trial};
use crate::world::{FWD, JUMP, LEFT, RIGHT, RUN};
#[cfg(prism_coast)]
use crate::{
    examples::{self, example, first, pair, second},
    steer::Policy,
};
use api::*;
use canvas::*;
#[cfg(not(prism_coast))]
use legacy::{example, first, pair, second};
use std::cell::RefCell;
use std::io;
use std::ptr::null;
use std::time::{Duration, Instant};
#[cfg(not(prism_coast))]
mod legacy {
    use super::*;
    pub fn example(stage: usize) -> Config {
        Config::example(stage)
    }
    pub fn pair(cfg: Config, base: Mode) -> [Trial; 2] {
        [Trial::new(cfg, base), Trial::new(cfg, Mode::Learn)]
    }
    pub fn first(base: Mode) -> &'static str {
        if base == Mode::Pace {
            "01   Коррекция темпа"
        } else {
            "01   Темп и частый прыжок"
        }
    }
    pub fn second() -> &'static str {
        "02   Обученное руление"
    }
}
#[cfg(prism_lesson)]
use crate::clinic::{self, Clinic};
#[cfg(prism_lesson)]
const TITLE: &str = "Ши́ро  ·  Призма 1.2";
#[cfg(all(prism_coast, not(prism_lesson)))]
const TITLE: &str = "Ши́ро  ·  Призма 1.1";
#[cfg(not(prism_coast))]
const TITLE: &str = "Ши́ро  ·  Призма 1.0";
const WM_PAINT: u32 = 15;
const WM_KEYDOWN: u32 = 256;
const WM_TIMER: u32 = 275;
const WM_MOUSEMOVE: u32 = 512;
const WM_LBUTTONDOWN: u32 = 513;
const WM_LBUTTONUP: u32 = 514;

fn point(rect: Rect, key: isize) -> (i32, i32) {
    let x = key as i16 as i32;
    let y = (key >> 16) as i16 as i32;
    (
        (x - rect.left) * W / (rect.right - rect.left).max(1),
        (y - rect.top) * H / (rect.bottom - rect.top).max(1),
    )
}
fn target(wnd: Handle) -> Rect {
    let mut r = Rect::default();
    unsafe {
        GetClientRect(wnd, &mut r);
    }
    let a = r.right.max(1);
    let b = r.bottom.max(1);
    let k = (a as f64 / W as f64).min(b as f64 / H as f64);
    let (w, h) = ((W as f64 * k) as i32, (H as f64 * k) as i32);
    Rect {
        left: (a - w) / 2,
        top: (b - h) / 2,
        right: (a + w) / 2,
        bottom: (b + h) / 2,
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Command {
    Start,
    Step,
    Stop,
    Freeze,
    Reset,
    Prev,
    Next,
    StartType,
    Example(usize),
    Rate(Rate),
    Compare,
    Speed,
    #[cfg(prism_lesson)]
    Lesson,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Note {
    Ready,
    Play,
    Pause,
    Step,
    Waiting,
    Stopped,
    Done,
    Fault,
    Overload,
}
struct Window {
    cfg: Config,
    pair: [Trial; 2],
    baseline: Mode,
    running: bool,
    due: Instant,
    period: Duration,
    paint: Canvas,
    pressed: Option<Command>,
    over: Option<Command>,
    message: Note,
    freeze: bool,
    probe: Option<usize>,
    scheduler: &'static str,
    late: usize,
    cost: Duration,
    peak: Duration,
    steps: usize,
    arrival: Option<Instant>,
    intervals: Vec<u128>,
    #[cfg(prism_lesson)]
    clinic: Clinic,
    #[cfg(prism_lesson)]
    interrupted: bool,
}
type Button = (i32, i32, i32, i32, Command, &'static str);
fn buttons() -> [Button; 14] {
    use Command::*;
    [
        (22, 82, 120, 40, Prev, "←  Карта"),
        (151, 82, 120, 40, Next, "Карта  →"),
        (280, 82, 145, 40, StartType, "Старт"),
        (448, 82, 87, 40, Rate(crate::trial::Rate::Full), "20 Гц"),
        (543, 82, 87, 40, Rate(crate::trial::Rate::Half), "10 Гц"),
        (638, 82, 87, 40, Rate(crate::trial::Rate::Quarter), "5 Гц"),
        (
            733,
            82,
            122,
            40,
            Rate(crate::trial::Rate::Mixed),
            "Переменно",
        ),
        (
            863,
            82,
            144,
            40,
            Rate(crate::trial::Rate::Fault),
            "Сбой кадра",
        ),
        (1029, 82, 229, 40, Compare, "Поменять сравнение"),
        (22, 699, 196, 49, Start, "Пуск"),
        (227, 699, 139, 49, Step, "Шаг  →"),
        (375, 699, 132, 49, Stop, "Стоп"),
        (516, 699, 177, 49, Reset, "Сначала"),
        (702, 699, 295, 49, Freeze, "Заморозить изображение"),
    ]
}
const SPEED: Button = (1006, 699, 252, 49, Command::Speed, "Темп");
fn all_buttons() -> impl Iterator<Item = Button> {
    let b = buttons().into_iter().chain([SPEED]);
    #[cfg(prism_lesson)]
    let b = b.chain([(1014, 765, 245, 42, Command::Lesson, "F5   Учебный пример")]);
    b
}
impl Window {
    fn new(test: bool, scheduler: &'static str) -> io::Result<Self> {
        let cfg = example(0);
        Ok(Self {
            cfg,
            pair: pair(cfg, Mode::Pace),
            baseline: Mode::Pace,
            running: false,
            due: Instant::now(),
            period: Duration::from_millis(50),
            paint: Canvas::new()?,
            pressed: None,
            over: None,
            message: Note::Ready,
            freeze: false,
            probe: test.then_some(0),
            scheduler,
            late: 0,
            cost: Duration::ZERO,
            peak: Duration::ZERO,
            steps: 0,
            arrival: None,
            intervals: Vec::new(),
            #[cfg(prism_lesson)]
            clinic: Clinic::default(),
            #[cfg(prism_lesson)]
            interrupted: false,
        })
    }
    fn tick(&self) -> u16 {
        self.pair[0].tick.max(self.pair[1].tick)
    }
    fn done(&self) -> bool {
        self.pair.iter().all(|t| t.stopped)
    }
    #[cfg(prism_lesson)]
    fn can_offer(&self) -> bool {
        !self.interrupted
            && !self.clinic.active()
            && self.done()
            && Clinic::can_learn(&self.pair[1])
    }
    fn reset(&mut self) {
        #[cfg(prism_lesson)]
        {
            self.clinic.clear();
            self.interrupted = false;
        }
        self.pair = pair(self.cfg, self.baseline);
        self.running = false;
        self.message = Note::Ready;
        self.freeze = false;
    }
    fn start(&mut self) {
        if self.done() {
            #[cfg(prism_lesson)]
            if let Some(next) = self.clinic.prepare(self.cfg) {
                self.pair = next;
                self.freeze = false;
            } else {
                self.reset();
            }
            #[cfg(not(prism_lesson))]
            self.reset();
        }
        self.due = Instant::now();
        self.message = if self.freeze {
            Note::Waiting
        } else {
            Note::Play
        };
        self.running = true;
        self.arrival = None;
    }
    fn advance(&mut self) {
        if self.done() {
            return;
        }
        let start = Instant::now();
        for trial in &mut self.pair {
            trial.step(self.freeze);
        }
        let dt = start.elapsed();
        self.cost += dt;
        self.peak = self.peak.max(dt);
        self.steps += 1;
        if self.done() {
            #[cfg(prism_lesson)]
            self.clinic.settle(&self.pair);
            self.running = false;
            self.message = if self.cfg.rate == Rate::Fault || self.freeze {
                Note::Fault
            } else {
                Note::Done
            };
        }
    }
    fn hit(&self, x: i32, y: i32) -> Option<Command> {
        all_buttons()
            .find(|&(a, b, w, h, _, _)| (a..a + w).contains(&x) && (b..b + h).contains(&y))
            .map(|v| v.4)
    }
    fn key(&mut self, key: usize) {
        let command = match key {
            0x71..=0x73 => Command::Example(key - 0x71),
            #[cfg(prism_lesson)]
            0x74 => Command::Lesson,
            0x20 => Command::Start,
            0x1b => Command::Stop,
            0x25 => Command::Prev,
            0x27 => Command::Next,
            0x0d => Command::Step,
            0x52 => Command::Reset,
            0x46 => Command::Freeze,
            0x54 => Command::Speed,
            0x31 => Command::Rate(Rate::Full),
            0x32 => Command::Rate(Rate::Half),
            0x33 => Command::Rate(Rate::Quarter),
            0x34 => Command::Rate(Rate::Mixed),
            0x35 => Command::Rate(Rate::Fault),
            _ => return,
        };
        self.command(command);
    }
    fn command(&mut self, cmd: Command) {
        if self.probe.is_some() {
            return;
        }
        match cmd {
            #[cfg(prism_lesson)]
            Command::Lesson => {
                if self.clinic.active() {
                    self.reset();
                } else if self.can_offer() && self.clinic.learn(&self.pair[1]) {
                    // Explicit opt-in at the end of an ordinary failed run.
                    self.start();
                } else if self.tick() == 0 || self.done() {
                    self.lesson_example();
                    self.start();
                }
            }
            Command::Start => {
                if self.running {
                    self.running = false;
                    self.message = Note::Pause;
                } else {
                    self.start();
                }
            }
            Command::Stop => {
                #[cfg(prism_lesson)]
                {
                    self.interrupted = true;
                    self.clinic.interrupt();
                }
                self.running = false;
                self.message = Note::Stopped;
                for lane in &mut self.pair {
                    lane.cancel();
                }
            }
            Command::Step => {
                if self.done() {
                    self.start();
                }
                self.running = false;
                self.message = Note::Step;
                self.advance();
            }
            Command::Freeze => {
                if self.tick() > 0 && !self.done() {
                    self.freeze = !self.freeze;
                    #[cfg(prism_lesson)]
                    if self.freeze {
                        self.interrupted = true;
                        self.clinic.interrupt();
                    }
                    self.message = if self.freeze {
                        Note::Waiting
                    } else if self.running {
                        Note::Play
                    } else {
                        Note::Pause
                    };
                }
            }
            Command::Speed => {
                self.period = Duration::from_millis(match self.period.as_millis() {
                    50 => 100,
                    100 => 200,
                    _ => 50,
                });
                self.arrival = None;
                self.due = Instant::now() + self.period;
            }
            Command::Reset => self.reset(),
            _ => {
                match cmd {
                    Command::Prev => {
                        self.cfg.seed = if self.cfg.seed <= 90000 {
                            9_999_999
                        } else {
                            self.cfg.seed - 1
                        }
                    }
                    Command::Next => {
                        self.cfg.seed = if self.cfg.seed >= 9_999_999 {
                            90000
                        } else {
                            self.cfg.seed + 1
                        }
                    }
                    Command::Example(stage) => {
                        self.baseline = Mode::Pace;
                        self.cfg = example(stage);
                    }
                    Command::Rate(rate) => self.cfg.rate = rate,
                    Command::StartType => self.cfg.rolling = !self.cfg.rolling,
                    Command::Compare => {
                        self.baseline = if self.baseline == Mode::Pace {
                            Mode::Press
                        } else {
                            Mode::Pace
                        }
                    }
                    _ => return,
                }
                self.reset()
            }
        }
    }
    #[cfg(prism_lesson)]
    fn lesson_example(&mut self) {
        self.cfg = clinic::example();
        self.baseline = Mode::Pace;
        self.reset();
        self.pair[0].controller.policy = Policy::Coast;
        self.clinic.begin();
    }
    fn pane(p: &mut Canvas, t: &Trial, x: i32, color: u32, label: &str, elapsed: u16) {
        p.rect(x, 143, 609, 470, PANEL, 16);
        p.text(x + 18, 172, 394, 23, true, color, 0, label);
        let (status, ink) = if t.finish != 0 {
            ("ФИНИШ", MINT)
        } else if !t.walking {
            (
                if t.stop == 160 {
                    "ЛИМИТ"
                } else {
                    "СТОП"
                },
                CORAL,
            )
        } else if t.tick == 0 {
            ("ГОТОВО", MUTED)
        } else if t.world.contact {
            ("КАСАНИЕ", AMBER)
        } else if !t.body.support {
            ("В ВОЗДУХЕ", BLUE)
        } else {
            ("НА ЗЕМЛЕ", MUTED)
        };
        p.text(x + 413, 172, 175, 18, true, ink, 2, status);
        p.image(x + 16, 199, 576, 324, &t.camera, 128, 72);
        let text = if t.finish != 0 {
            format!("Финиш   {:.2} с", f32::from(t.finish) / 20.)
        } else if !t.walking {
            "Ввод выключен".into()
        } else if t.tick == 0 {
            "Вход 128 × 72".into()
        } else if t.changed {
            "Новый кадр".into()
        } else {
            "Повтор кадра".into()
        };
        p.rect(x + 27, 210, 176, 31, DARK, 9);
        p.text(x + 29, 225, 172, 17, true, WHITE, CENTER, &text);
        #[cfg(prism_coast)]
        if t.controller.policy != Policy::Original {
            let filter = &t.controller.lateral;
            if filter.proposals != 0 {
                let count = filter.vetoes;
                #[cfg(prism_lesson)]
                let count = count + t.controller.skipped;
                let info = format!("Снято A/D    {} из {}", count, filter.proposals);
                p.rect(x + 365, 210, 214, 31, DARK, 9);
                p.text(x + 365, 225, 214, 17, true, color, CENTER, &info);
            }
        }
        let current = t.tick == elapsed;
        let bits = if current { t.action.keys } else { 0 };
        let mut bx = x + 16;
        for (bit, name, w) in [
            (FWD, "W", 45),
            (LEFT, "A", 45),
            (RIGHT, "D", 45),
            (JUMP, "Прыжок", 105),
            (RUN, "Бег", 66),
        ] {
            let active = bits & bit != 0;
            p.rect(bx, 537, w, 36, if active { color } else { LITE }, 8);
            p.text(
                bx,
                555,
                w,
                18,
                true,
                if active { DARK } else { MUTED },
                CENTER,
                name,
            );
            bx += w + 6;
        }
        let yaw = if current { t.action.yaw } else { 0. };
        p.text(
            x + 363,
            555,
            223,
            19,
            false,
            WHITE,
            2,
            &format!("Поворот   {yaw:+.1}°"),
        );
        p.text(
            x + 17,
            592,
            330,
            18,
            false,
            WHITE,
            0,
            &format!("Ворота   {} / 3       Прыжки   {}", t.gates, t.world.leaps),
        );
        p.text(
            x + 351,
            592,
            233,
            18,
            false,
            MUTED,
            2,
            &format!("Касания   {}", t.world.hits),
        );
        p.rect(x, 627, 609, 46, PANEL, 13);
        let z = (t.world.z / t.world.map.finish).clamp(0., 1.);
        p.rect(x + 16, 646, 496, 8, LITE, 4);
        if z > 0. {
            p.rect(x + 16, 646, (496. * z) as i32, 8, color, 4);
        }
        for (i, g) in t.world.map.gates.iter().enumerate() {
            let dx = (496. * (g.z + 1.30) / t.world.map.finish).round() as i32;
            p.rect(
                x + 13 + dx,
                642,
                6,
                16,
                if t.gates > i { WHITE } else { MUTED },
                4,
            );
        }
        p.text(
            x + 515,
            650,
            74,
            18,
            true,
            color,
            2,
            &format!("{:.0} %", 100. * z),
        );
    }
    fn render(&mut self) {
        let tick = self.tick();
        #[cfg(prism_lesson)]
        let offer = self.can_offer();
        let left = first(self.baseline);
        #[cfg(prism_lesson)]
        let left = if self.clinic.active() {
            "01   Без урока"
        } else {
            left
        };
        let right = second().to_string();
        #[cfg(prism_lesson)]
        let right = if self.clinic.active() {
            self.clinic.title()
        } else {
            right
        };
        let p = &mut self.paint;
        p.rect(0, 0, W, H, DARK, 0);
        let heading = if cfg!(prism_lesson) {
            "Ши́ро    /    Призма  1.2"
        } else if cfg!(prism_coast) {
            "Ши́ро    /    Призма  1.1"
        } else {
            "Ши́ро    /    Призма"
        };
        p.text(22, 39, 379, 29, true, WHITE, 0, heading);
        p.text(
            411,
            39,
            340,
            21,
            true,
            BLUE,
            CENTER,
            &format!("Карта   {}", self.cfg.seed),
        );
        p.text(
            760,
            39,
            494,
            21,
            false,
            MUTED,
            2,
            &format!(
                "Шаг   {tick}     ·     {:.2} с     /     8,00 с",
                f32::from(tick) / 20.
            ),
        );
        Self::pane(p, &self.pair[0], 22, AMBER, left, tick);
        Self::pane(p, &self.pair[1], 649, MINT, &right, tick);
        for (x, y, w, h, cmd, label) in all_buttons() {
            let selected = matches!(cmd,Command::Rate(v) if v==self.cfg.rate);
            let hovered = self.over == Some(cmd);
            #[cfg(prism_lesson)]
            let selected = selected
                || (cmd == Command::Lesson
                    && !self.clinic.active()
                    && self.pair.iter().all(|t| t.stopped)
                    && Clinic::can_learn(&self.pair[1]));
            let (bg, fg) = if cmd == Command::Start {
                (MINT, DARK)
            } else if selected {
                (BLUE, DARK)
            } else if self.freeze && cmd == Command::Freeze {
                (CORAL, DARK)
            } else if hovered {
                (0x37516d, WHITE)
            } else {
                (LITE, if cmd == Command::Stop { CORAL } else { WHITE })
            };
            let caption = match cmd {
                #[cfg(prism_lesson)]
                Command::Lesson if self.clinic.active() => "F5   Сбросить урок",
                #[cfg(prism_lesson)]
                Command::Lesson if offer => "F5   Разобрать промах",
                #[cfg(prism_lesson)]
                Command::Lesson if tick != 0 && !self.pair.iter().all(|t| t.stopped) => {
                    "Урок после финиша"
                }
                Command::Start if self.running => "Пауза",
                #[cfg(prism_lesson)]
                Command::Start if self.clinic.active() && self.pair.iter().all(|t| t.stopped) => {
                    self.clinic.next_label()
                }
                Command::Start if self.pair.iter().all(|t| t.stopped) => "Повторить",
                Command::Start if tick != 0 => "Продолжить",
                Command::StartType => {
                    if self.cfg.rolling {
                        "С ходу"
                    } else {
                        "С места"
                    }
                }
                Command::Freeze if self.freeze => "Вернуть изображение",
                Command::Speed => match self.period.as_millis() {
                    50 => "Темп показа    ×1",
                    100 => "Темп показа    ×0,5",
                    _ => "Темп показа    ×0,25",
                },
                _ => label,
            };
            p.rect(x, y, w, h, bg, 10);
            p.text(
                x + 2,
                y + h / 2,
                w - 4,
                if y > 650 { 19 } else { 17 },
                true,
                fg,
                CENTER,
                caption,
            );
        }
        let subtitle=match self.message{
            Note::Ready=>"Пробел — старт. Enter — один шаг. F2 — удачный пример, F3 — пропуск ворот, F4 — сбой изображения.",
            Note::Play if self.cfg.rate==Rate::Fault=>"С шага 57 картинка замрёт на полсекунды. При возврате изображения управление останется отключённым.",
            Note::Play=>"Вход модели показан перед действием. Подсветка — команды шага. Пробел — пауза, Enter — один шаг, Esc — стоп.",
            Note::Pause=>"Показ на паузе. Подсвечена последняя команда. Пробел продолжит, Enter сделает один шаг, Esc сбросит управление.",
            Note::Step=>"Один шаг. Подсветка — состояние команд на этом шаге. Нажмите Enter ещё раз или пробел для продолжения.",
            Note::Waiting=>"Кадр заморожен. Следующие шаги пройдут без команд. На четвёртом повторе управление отключится.",
            Note::Stopped=>"Управление отключено. Для нового проезда нажмите пробел. Никакие приложения на компьютере не получают ввод.",
            Note::Done=>"Заезд окончен. Попробуйте другую карту или частоту. Физика работает с шагом 50 мс модельного времени.",
            Note::Fault=>"Управление отключено. Возврат картинки не запускает управление заново. Пробел начинает новый проезд.",
            Note::Overload=>"Большая задержка. Показ на паузе, догоняющих команд нет. Нажмите пробел для продолжения.",
        };
        #[cfg(not(prism_lesson))]
        p.text(22, 784, 1236, 19, false, MUTED, CENTER, subtitle);
        #[cfg(prism_lesson)]
        {
            let text = if self.clinic.active()
                && !matches!(
                    self.message,
                    Note::Overload | Note::Stopped | Note::Waiting | Note::Pause
                ) {
                self.clinic.note()
            } else if matches!(self.message, Note::Ready) {
                "Пробел — старт. Enter — шаг. F2–F4 — примеры. F5 — тренировка после проигрыша."
                    .to_string()
            } else if offer {
                "Справа вышло время. Нажмите F5, чтобы испытать поправку по этой попытке."
                    .to_string()
            } else {
                subtitle.to_string()
            };
            p.text(
                22,
                786,
                974,
                17,
                false,
                if self.clinic.active() { BLUE } else { MUTED },
                CENTER,
                &text,
            );
        }
    }
    fn audit(&mut self, stage: usize) -> io::Result<bool> {
        use std::path::Path;
        let hop = if cfg!(prism_coast) { 33 } else { 61 };
        #[cfg(prism_coast)]
        if stage == 0 && self.tick() == 9 {
            examples::check_suppressed(&self.pair)?;
            self.paint.save(Path::new("prism-suppressed.bmp"))?;
        }
        #[cfg(prism_coast)]
        if stage == 0 && self.tick() == hop {
            examples::check_jump(&self.pair)?;
        }
        if (stage == 0 && self.tick() == hop) || (stage == 2 && self.tick() == 70) {
            self.paint.save(Path::new(if stage == 0 {
                "prism-jump.bmp"
            } else {
                "prism-halt.bmp"
            }))?;
        }
        if !self.done() {
            return Ok(false);
        }
        let pair = &self.pair;
        let ref left = pair[0];
        let ref right = pair[1];
        #[cfg(prism_coast)]
        let ok = examples::matches(stage, left, right);
        #[cfg(not(prism_coast))]
        let ok = match stage {
            0 => {
                left.gates == 1
                    && left.finish == 0
                    && right.gates == 3
                    && right.finish == 144
                    && right.world.joint == 10
            }
            1 => left.finish == 150 && right.gates == 2 && right.finish == 0,
            2 => pair
                .iter()
                .all(|t| t.stop == 60 && t.tick == 76 && !t.walking && t.action.keys == 0),
            _ => false,
        };
        if !ok {
            return Err(io::Error::other("Prism replay mismatch"));
        }
        self.paint.save(Path::new(&format!("prism-{stage}.bmp")))?;
        if stage == 2 {
            use std::io::Write;
            self.intervals.sort_unstable();
            let quantile =
                |percent: usize| self.intervals[(self.intervals.len() - 1) * percent / 100];
            let mut out = std::fs::File::create_new("prism.json")?;
            writeln!(out,"{{\"steps\":{},\"late\":{},\"timer\":\"{}\",\"mean_pair_us\":{},\"max_pair_us\":{},\"p50_interval_us\":{},\"p95_interval_us\":{},\"max_interval_us\":{},\"halt_tick\":60,\"restart_on_return\":false}}",
                self.steps,self.late,self.scheduler,self.cost.as_micros()/self.steps as u128,self.peak.as_micros(),quantile(50),quantile(95),quantile(100))?;
            return Ok(true);
        }
        self.probe = Some(stage + 1);
        self.cfg = example(stage + 1);
        self.reset();
        self.start();
        Ok(false)
    }
    fn pulse(&mut self, wnd: Handle, begin: bool) {
        if begin {
            self.start();
        }
        if !self.running {
            return;
        }
        let now = Instant::now();
        if let Some(last) = self.arrival {
            let dt = now - last;
            if self.probe.is_some() {
                self.intervals.push(dt.as_micros());
            }
            if dt >= self.period + Duration::from_millis(5) {
                self.late += 1;
            }
            if dt >= self.period + Duration::from_millis(180) && self.probe.is_none() {
                self.running = false;
                self.message = Note::Overload;
                self.render();
                unsafe {
                    InvalidateRect(wnd, null(), 0);
                }
                return;
            }
        }
        self.arrival = Some(now);
        self.due += self.period;
        if self.due <= now {
            self.due = now + self.period;
        }
        self.advance();
        self.render();
        if let Some(stage) = self.probe {
            match self.audit(stage) {
                Ok(false) => {}
                state => {
                    unsafe { PostQuitMessage(if state.is_ok() { 0 } else { 2 }) };
                    return;
                }
            }
        }
        unsafe {
            InvalidateRect(wnd, null(), 0);
        }
    }
    fn event(&mut self, wnd: Handle, msg: u32, key: Wparam, param: Lparam) -> Option<isize> {
        match msg {
            2 => unsafe {
                KillTimer(wnd, 1);
                PostQuitMessage(self.probe.is_some() as i32);
                return Some(0);
            },
            20 => return Some(1), // WM_ERASEBKGND, painted in full
            WM_PAINT => unsafe {
                let mut ps: Paint = std::mem::zeroed();
                let dc = BeginPaint(wnd, &mut ps);
                if dc != 0 {
                    let r = target(wnd);
                    if r.left > 0 || r.top > 0 {
                        FillRect(dc, &ps.rect, GetStockObject(4));
                    }
                    self.paint.show(dc, r);
                }
                EndPaint(wnd, &ps);
                return Some(0);
            },
            WM_TIMER if key == 2 && self.probe.is_some() => {
                unsafe {
                    KillTimer(wnd, 2);
                }
                self.pulse(wnd, true);
                return Some(0);
            }

            WM_KEYDOWN => {
                if param & (1 << 30) != 0 {
                    return Some(0);
                }
                self.key(key);
            }
            WM_LBUTTONDOWN => {
                let (x, y) = point(target(wnd), param);
                self.pressed = self.hit(x, y);
                return Some(0);
            }
            WM_LBUTTONUP => {
                let (x, y) = point(target(wnd), param);
                let Some(cmd) = self.pressed.take() else {
                    return Some(0);
                };
                if self.hit(x, y) != Some(cmd) {
                    return Some(0);
                }
                self.command(cmd);
            }
            WM_MOUSEMOVE => {
                let (x, y) = point(target(wnd), param);
                let over = self.hit(x, y);
                unsafe {
                    SetCursor(LoadCursorW(
                        0,
                        if over.is_some() { 32649 } else { 32512 } as *const u16,
                    ));
                }
                if over == self.over {
                    return Some(0);
                }
                self.over = over;
            }
            5 if key != 1 => {
                unsafe {
                    InvalidateRect(wnd, null(), 0);
                }
                return Some(0);
            }
            5 | 8 if self.probe.is_none() => {
                self.running = false;
                self.pressed = None;
                if !self.done() {
                    self.message = Note::Pause;
                }
            }
            _ => return None,
        }
        self.render();
        unsafe {
            InvalidateRect(wnd, null(), 0);
        }
        Some(0)
    }
}
unsafe extern "system" fn dispatch(wnd: Handle, msg: u32, key: Wparam, param: Lparam) -> isize {
    let ptr = GetWindowLongPtrW(wnd, -21) as *const RefCell<Window>;
    if let Some(data) = ptr.as_ref() {
        // Message delivery may be re-entrant. The box is owned by run() throughout.
        if let Ok(mut view) = data.try_borrow_mut() {
            if let Some(value) = view.event(wnd, msg, key, param) {
                return value;
            }
        }
    }
    DefWindowProcW(wnd, msg, key, param)
}

#[cfg(prism_movie)]
fn movie() -> io::Result<()> {
    // Test build only. Emit this program's own 1280x824 BGRA canvas.
    // The end-user build never enables this entry point.
    use std::io::Write;
    let mut window = Window::new(false, "export")?;
    let mut frames = std::io::BufWriter::new(std::io::stdout().lock());
    for stage in 0..3 {
        window.cfg = example(stage);
        window.reset();
        window.start();
        window.render();
        for _ in 0..12 {
            window.paint.emit(&mut frames)?;
        }
        while !window.done() {
            window.advance();
            if stage == 0 && window.tick() == 9 {
                examples::check_suppressed(&window.pair)?;
            }
            if stage == 0 && window.tick() == 33 {
                examples::check_jump(&window.pair)?;
            }
            window.render();
            window.paint.emit(&mut frames)?;
        }
        if !examples::matches(stage, &window.pair[0], &window.pair[1]) {
            return Err(io::Error::other("Replay mismatch"));
        }
        for _ in 0..20 {
            window.paint.emit(&mut frames)?;
        }
    }
    frames.flush()
}
#[cfg(prism_lesson)]
#[path = "clinic_probe.rs"]
mod clinic_probe;
pub fn run() -> io::Result<()> {
    #[cfg(prism_lesson)]
    if std::env::args_os().len() == 2
        && std::env::args_os()
            .nth(1)
            .is_some_and(|arg| arg == "--lesson-test")
    {
        return clinic_probe::replay(None);
    }
    #[cfg(all(prism_lesson, prism_movie))]
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--lesson-movie")
    {
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());
        return clinic_probe::replay(Some(&mut out));
    }

    #[cfg(prism_movie)]
    if std::env::args().nth(1).as_deref() == Some("--movie") {
        return movie();
    }
    let mut args = std::env::args_os().skip(1);
    let test = match args.next() {
        None => false,
        Some(v) if v == "--self-test" => true,
        _ => return Err(io::Error::other("Unknown option")),
    };
    if args.next().is_some() {
        return Err(io::Error::other("Unexpected arguments"));
    }
    let mut timer = clock::Clock::new(false)?;
    unsafe {
        SetProcessDPIAware();
        let instance = GetModuleHandleW(null());
        let class = wide("Shiro.Laboratory.Prism.V1");
        let icon = LoadIconW(instance, 1 as *const u16);
        let spec = Class {
            style: 3,
            callback: dispatch,
            extra: 0,
            bytes: 0,
            instance,
            icon: if icon != 0 {
                icon
            } else {
                LoadIconW(0, 32512 as *const u16)
            },
            cursor: LoadCursorW(0, 32512 as *const u16),
            background: 0,
            menu: null(),
            name: class.as_ptr(),
        };
        if instance == 0 || RegisterClassW(&spec) == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut desk = Rect {
            left: 0,
            top: 0,
            right: 1024,
            bottom: 768,
        };
        SystemParametersInfoW(48, 0, &mut desk, 0);
        let a = desk.right - desk.left;
        let b = desk.bottom - desk.top;
        let width = ((a - 24).max(400)).min((b - 72).max(300) * W / H).min(W);
        let mut rect = Rect {
            left: 0,
            top: 0,
            right: width,
            bottom: width * H / W,
        };
        let style = 0xcf0000;
        AdjustWindowRect(&mut rect, style, 0);
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;
        let data = Box::new(RefCell::new(Window::new(test, timer.name())?));
        data.borrow_mut().render();
        let hwnd = CreateWindowExW(
            0,
            class.as_ptr(),
            wide(TITLE).as_ptr(),
            style,
            desk.left + (a - w) / 2,
            desk.top + (b - h) / 2,
            w,
            h,
            0,
            0,
            instance,
            null(),
        );
        if hwnd == 0 {
            return Err(io::Error::last_os_error());
        }
        let ptr = &*data as *const RefCell<Window> as isize;
        SetWindowLongPtrW(hwnd, -21, ptr);
        if GetWindowLongPtrW(hwnd, -21) != ptr {
            let err = io::Error::last_os_error();
            DestroyWindow(hwnd);
            return Err(err);
        }
        ShowWindow(hwnd, 5);
        UpdateWindow(hwnd);
        if test && SetTimer(hwnd, 2, 140, null()) == 0 {
            let err = io::Error::last_os_error();
            DestroyWindow(hwnd);
            return Err(err);
        }
        let result = timer.serve(hwnd, &data);
        if GetWindowLongPtrW(hwnd, -21) == ptr {
            SetWindowLongPtrW(hwnd, -21, 0);
            DestroyWindow(hwnd);
        }
        result
    }
}
