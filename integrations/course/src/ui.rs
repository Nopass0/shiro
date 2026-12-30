//! One local Win32 window. Render with GDI, copy only the private DIB to the window.
//! There are no screen reads, key injection, networking, external models or threads.
#[path = "api.rs"]
mod api;
#[path = "canvas.rs"]
mod canvas;
use crate::trial::{Config, Driver, Exercise, Loss, Rate, Status, Trial, TICKS};
use crate::world::{BACK, FWD, JUMP, LEFT, RIGHT, RUN};
use api::*;
use canvas::*;
use std::cell::RefCell;
use std::io;
use std::ptr::null;
use std::time::{Duration, Instant};
const TITLE: &str = "Ши́ро  ·  Ворота 3.1";
const TICK: Duration = Duration::from_millis(50);
#[path = "clock.rs"]
mod clock;
const DIB_W: usize = 396;
const DIB_H: usize = 223;
#[path = "diagnostic.rs"]
mod diagnostic;
use diagnostic::Diagnostics;
const WM_PAINT: u32 = 15;
const WM_KEYDOWN: u32 = 256;
const WM_TIMER: u32 = 275;
const WM_MOUSEMOVE: u32 = 512;
const WM_LBUTTONDOWN: u32 = 513;
const WM_LBUTTONUP: u32 = 514;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Command {
    Run,
    Stop,
    Freeze,
    Next,
    Step,
    Number,
    Motion(Driver),
    Stream(Rate),
    Rolling,
    Loss,
    Gate,
    Verify,
}
#[derive(Clone, Copy)]
struct Button {
    at: (i32, i32),
    size: (i32, i32),
    cmd: Command,
    name: &'static str,
}
impl Button {
    fn hit(&self, x: i32, y: i32) -> bool {
        x >= self.at.0
            && y >= self.at.1
            && x < self.at.0 + self.size.0
            && y < self.at.1 + self.size.1
    }
}
fn controls() -> Vec<Button> {
    let b = |x, y, w, h, cmd, name| Button {
        at: (x, y),
        size: (w, h),
        cmd,
        name,
    };
    vec![
        b(731, 24, 125, 42, Command::Number, ""),
        b(867, 24, 156, 42, Command::Next, "Новая карта"),
        b(1034, 24, 219, 42, Command::Rolling, ""),
        b(26, 570, 179, 50, Command::Run, ""),
        b(215, 570, 124, 50, Command::Step, "Шаг"),
        b(349, 570, 184, 50, Command::Freeze, "Стоп-кадр"),
        b(543, 570, 108, 50, Command::Stop, "Сброс"),
        b(
            26,
            680,
            166,
            44,
            Command::Motion(Driver::Stride),
            "Упреждение",
        ),
        b(
            202,
            680,
            139,
            44,
            Command::Motion(Driver::Pace),
            "По частоте",
        ),
        b(
            351,
            680,
            163,
            44,
            Command::Motion(Driver::Gates),
            "Базовая сеть",
        ),
        b(
            524,
            680,
            127,
            44,
            Command::Motion(Driver::Periodic),
            "Таймер",
        ),
        b(683, 680, 80, 44, Command::Stream(Rate::Full), "20"),
        b(773, 680, 80, 44, Command::Stream(Rate::Half), "10"),
        b(863, 680, 80, 44, Command::Stream(Rate::Quarter), "5"),
        b(
            953,
            680,
            141,
            44,
            Command::Stream(Rate::Mixed),
            "Переменная",
        ),
        b(1104, 680, 149, 44, Command::Stream(Rate::Drop), "Пропуски"),
        b(26, 736, 220, 42, Command::Loss, ""),
        b(256, 736, 140, 42, Command::Gate, ""),
        b(406, 736, 245, 42, Command::Verify, ""),
    ]
}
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
fn num(x: f32) -> String {
    format!("{x:.2}").replace('.', ",")
}
fn time(t: u16) -> String {
    num(t as f32 / 20.) + " с"
}

struct Window {
    paint: Canvas,
    trial: Trial,
    deadline: crate::deadline::Deadline,
    buttons: Vec<Button>,
    over: Option<Command>,
    pressed: Option<Command>,
    path: Vec<(f64, f64)>,
    camera: Vec<u8>,
    entry: Option<String>,
    rolling: bool,
    running: bool,
    due: Instant,
    exercise: Exercise,
    last_result: Option<(Config, Exercise, Status, u16, usize)>,
    tests: Option<Diagnostics>,
}

impl Window {
    fn new(test: bool, recovery: bool, scheduler: &'static str) -> io::Result<Self> {
        let mut trial = Trial::new(Config::default());
        if !test {
            // Fresh exercise at startup. A typed card number always reproduces the same map.
            let clock = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            let seed = 20000 + clock.subsec_millis() * 60 + (clock.as_secs() % 60) as u32;
            trial = Trial::new(Config { seed, ..trial.cfg });
        }
        let path = vec![(trial.world.x, trial.world.z)];
        Ok(Self {
            paint: Canvas::new()?,
            trial,
            deadline: Default::default(),
            buttons: controls(),
            over: None,
            pressed: None,
            path,
            camera: vec![0; DIB_W * DIB_H * 3],
            entry: None,
            rolling: false,
            running: false,
            due: Instant::now(),
            exercise: Exercise::default(),
            last_result: None,
            tests: if test {
                Some(Diagnostics::new(scheduler, recovery)?)
            } else {
                None
            },
        })
    }
    fn reset(&mut self, cfg: Config) {
        if self.trial.tick > 0 && self.trial.status != Status::Running {
            self.last_result = Some((
                self.trial.cfg,
                self.trial.exercise,
                self.trial.status,
                self.trial.tick,
                self.trial.world.gate,
            ));
        }
        self.trial.cancel();
        self.trial = Trial::new(cfg);
        self.deadline = Default::default();
        self.trial.configure(self.exercise);
        self.rolling = cfg.rolling;
        self.entry = None;
        self.running = false;
        self.path.clear();
        self.path.push((self.trial.world.x, self.trial.world.z));
    }
    fn tick(&mut self) {
        if self.trial.status != Status::Running {
            self.running = false;
            return;
        }
        self.deadline.advance(&mut self.trial);
        self.path.push((self.trial.world.x, self.trial.world.z));
        if self.trial.status != Status::Running {
            self.running = false;
        }
    }
    fn control(&mut self, c: Command) {
        let mut cfg = self.trial.cfg;
        if c != Command::Number {
            self.entry = None;
        }
        match c {
            Command::Run => {
                if self.trial.status != Status::Running {
                    self.reset(cfg);
                }
                self.running = !self.running;
                if self.running {
                    self.due = Instant::now() + TICK;
                }
            }
            Command::Stop => self.reset(cfg),
            Command::Freeze => {
                if self.trial.status == Status::Running && self.trial.tick > 0 {
                    self.trial.freeze();
                    if !self.running {
                        self.due = Instant::now() + TICK;
                    }
                    self.running = true;
                }
            }
            Command::Step => {
                self.running = false;
                if self.trial.status != Status::Running {
                    self.reset(cfg);
                }
                self.tick();
            }
            Command::Next => {
                cfg.seed = if cfg.seed >= 99999 {
                    20000
                } else {
                    cfg.seed + 1
                };
                self.reset(cfg);
            }
            Command::Number => {
                self.running = false;
                if self.entry.is_none() {
                    self.entry = Some(String::new());
                } else {
                    self.apply_number();
                }
            }
            Command::Rolling => {
                cfg.rolling = !cfg.rolling;
                self.reset(cfg);
            }
            Command::Gate | Command::Loss | Command::Verify => {
                if cfg.mode != Driver::Stride {
                    return;
                }
                let e = &mut self.exercise;
                if c == Command::Loss {
                    e.loss = match e.loss {
                        Loss::Off => Loss::Before,
                        Loss::Before => Loss::After,
                        Loss::After => Loss::Off,
                    };
                } else if c == Command::Gate {
                    e.gate = (e.gate + 1) % 3;
                } else {
                    e.verify = !e.verify;
                }
                self.reset(cfg);
            }
            Command::Motion(m) => {
                if cfg.mode != m {
                    cfg.mode = m;
                    self.reset(cfg);
                }
            }
            Command::Stream(r) => {
                if cfg.rate != r {
                    cfg.rate = r;
                    self.reset(cfg);
                }
            }
        }
    }
    fn apply_number(&mut self) {
        if let Some(s) = self.entry.take() {
            if let Ok(seed @ 1..=99999) = s.parse::<u32>() {
                self.reset(Config {
                    seed,
                    ..self.trial.cfg
                });
            }
        }
    }
    fn key(&mut self, key: usize) {
        if let Some(s) = &mut self.entry {
            match key {
                8 => {
                    s.pop();
                }
                13 => self.apply_number(),
                27 => self.entry = None,
                48..=57 | 96..=105 if s.len() < 5 => s.push((48 + (key % 48)) as u8 as char),
                _ => {}
            }
            return;
        }
        let command = match key {
            32 | 13 => Command::Run,
            27 | 82 => Command::Stop,
            39 => Command::Step,
            70 => Command::Freeze,
            78 => Command::Next,
            77 => Command::Number,
            49 => Command::Stream(Rate::Full),
            50 => Command::Stream(Rate::Half),
            51 => Command::Stream(Rate::Quarter),
            52 => Command::Stream(Rate::Mixed),
            53 => Command::Stream(Rate::Drop),
            65 => Command::Motion(Driver::Pace),
            66 => Command::Motion(Driver::Gates),
            67 => Command::Motion(Driver::Periodic),
            68 => Command::Motion(Driver::Stride),
            88 => Command::Loss,
            71 => Command::Gate,
            86 => Command::Verify,
            _ => return,
        };
        self.control(command);
    }
    fn hit(&self, x: i32, y: i32) -> Option<Command> {
        self.buttons.iter().find(|b| b.hit(x, y)).map(|b| b.cmd)
    }
    fn button(&mut self, b: Button) {
        let r = &self.trial;
        let run = if self.running {
            "Пауза"
        } else if r.status != Status::Running {
            "Ещё раз"
        } else if r.tick == 0 {
            "Старт"
        } else {
            "Продолжить"
        };
        let selected = match b.cmd {
            Command::Run => true,
            Command::Motion(mode) => r.cfg.mode == mode,
            Command::Stream(freq) => r.cfg.rate == freq,
            Command::Number => self.entry.is_some(),
            Command::Freeze => r.frozen(),
            Command::Loss => r.exercise.loss != Loss::Off,
            Command::Verify => r.exercise.verify,
            _ => false,
        };
        let disabled = (b.cmd == Command::Freeze && (r.tick == 0 || r.status != Status::Running))
            || (r.cfg.mode != Driver::Stride
                && matches!(b.cmd, Command::Loss | Command::Gate | Command::Verify));
        let label = match b.cmd {
            Command::Run => run.to_string(),
            Command::Gate => format!("Ворота {}", r.exercise.gate + 1),
            Command::Loss => match r.exercise.loss {
                Loss::Off => "Сбой выключен",
                Loss::Before => "Сбой до фильтра",
                Loss::After => "Сбой после фильтра",
            }
            .to_string(),
            Command::Verify => if r.exercise.verify {
                "Проверка включена"
            } else {
                "Проверка выключена"
            }
            .to_string(),
            Command::Number => self
                .entry
                .as_ref()
                .map_or_else(|| format!("№ {}", r.world.map.seed), |s| format!("{s}|")),
            Command::Rolling => if self.rolling {
                "Старт с разбега"
            } else {
                "Старт с места"
            }
            .to_string(),
            _ => b.name.to_string(),
        };
        let (bg, fg) = if disabled {
            (PANEL, DIM)
        } else if selected {
            (
                if b.cmd == Command::Run {
                    MINT
                } else if matches!(b.cmd, Command::Freeze | Command::Loss) {
                    AMBER
                } else {
                    BLUE
                },
                DARK,
            )
        } else if self.over == Some(b.cmd) {
            (0x32536d, WHITE)
        } else {
            (LITE, WHITE)
        };
        let (x, y) = b.at;
        let (w, h) = b.size;
        self.paint.rect(x, y, w, h, bg, 13);
        self.paint.text(
            x,
            y + h / 2,
            w,
            if b.cmd == Command::Run { 22 } else { 18 },
            true,
            fg,
            CENTER,
            &label,
        );
    }
    fn map(&mut self) {
        let c = &mut self.paint;
        let r = &self.trial;
        c.rect(856, 441, 397, 179, PANEL, 18);
        c.text(879, 471, 200, 17, true, MUTED, 0, "ВИД СВЕРХУ");
        c.text(
            1068,
            471,
            161,
            19,
            true,
            WHITE,
            2,
            &format!("{} из 3 ворот", r.world.gate),
        );
        let plot = |x: f64, z: f64| {
            (
                889 + (z * 14.0).round() as i32,
                553 - (x * 10.7).round() as i32,
            )
        };
        c.rect(877, 494, 355, 107, DARK, 11);
        for (i, g) in r.world.map.gates.iter().enumerate() {
            let (a, m) = plot(g.x + g.half, g.z);
            let (_, n) = plot(g.x - g.half, g.z);
            c.line((a, 500), (a, m), 4, DIM);
            c.line((a, n), (a, 596), 4, DIM);
            c.line(
                (a, m),
                (a, n),
                3,
                if i < r.world.gate { MINT } else { AMBER },
            );
        }
        let (fx, _) = plot(0., r.world.map.finish);
        c.line((fx, 500), (fx, 596), 2, WHITE);
        for pair in self.path.windows(2) {
            c.line(
                plot(pair[0].0, pair[0].1),
                plot(pair[1].0, pair[1].1),
                3,
                BLUE,
            );
        }
        let (x, y) = plot(r.world.x, r.world.z);
        c.rect(x - 5, y - 5, 11, 11, MINT, 11);
    }
    fn render(&mut self) {
        let r = &self.trial;
        let p = &mut self.paint;
        p.rect(0, 0, W, H, DARK, 0);
        p.text(25, 45, 301, 29, true, WHITE, 0, "Ши́ро  /  Ворота 3.1");
        p.text(
            337,
            45,
            380,
            18,
            false,
            MUTED,
            0,
            "3D-практикум  •  Локальные сети",
        );
        r.world.draw(&mut self.camera, DIB_W, DIB_H, r.pitch, r.yaw);
        p.image(26, 88, 806, 455, &self.camera, DIB_W as i32, DIB_H as i32);
        let progress = (r.world.z / r.world.map.finish).clamp(0., 1.);
        p.rect(26, 546, 806, 5, LITE, 0);
        p.rect(26, 546, (806. * progress) as i32, 5, MINT, 0);
        let (state, tone) = match r.status {
            Status::Finished => ("Финиш", MINT),
            Status::Interrupted => ("Остановлена", CORAL),
            Status::Timeout => ("Время вышло", AMBER),
            Status::Cancelled => ("Сброшено", CORAL),
            Status::Running if r.frozen() => ("Стоп-кадр", AMBER),
            Status::Running if self.running => ("В движении", MINT),
            Status::Running if r.tick == 0 => ("Готова", BLUE),
            Status::Running => ("Пауза", AMBER),
        };
        p.rect(41, 103, 180, 37, DARK, 14);
        p.text(41, 121, 180, 19, true, tone, CENTER, state);
        p.rect(660, 103, 157, 37, DARK, 14);
        p.text(
            660,
            121,
            157,
            19,
            true,
            WHITE,
            CENTER,
            &format!("{:.0} % пути", progress * 100.),
        );
        if r.status != Status::Running {
            let detail = match r.status {
                Status::Finished => format!(
                    "Финиш за {}    •    Прыжков — {}    •    Касаний — {}",
                    time(r.tick),
                    r.world.leaps,
                    r.world.hits
                ),
                Status::Interrupted if r.frozen() => {
                    format!("Стоп-кадр. Управление отключено на такте {}.", r.stop)
                }
                Status::Interrupted if r.picture.chunks_exact(3).all(|p| p == &r.picture[..3]) => {
                    "Одноцветный кадр. Ввод отключён.".to_string()
                }
                Status::Interrupted => "Изображение не обновляется. Ввод отключён.".to_string(),
                _ => format!(
                    "Время вышло. Пройдено ворот — {} из 3, касаний — {}.",
                    r.world.gate, r.world.hits
                ),
            };
            p.rect(55, 466, 748, 54, DARK, 15);
            p.text(60, 493, 738, 22, true, tone, CENTER, &detail);
        }
        p.text(
            663,
            595,
            168,
            22,
            true,
            WHITE,
            2,
            &format!("{} / 8 с", num(r.tick as f32 / 20.)),
        );
        p.rect(856, 88, 397, 337, PANEL, 18);
        p.text(879, 118, 195, 18, true, WHITE, 0, "КАДР ДЛЯ МОДЕЛИ");
        p.text(1080, 118, 147, 18, false, MUTED, 2, "128 × 72");
        p.image(878, 146, 192, 108, &r.picture, 128, 72);
        let (status, ink) = if r.cfg.mode == Driver::Periodic {
            ("Таймер", AMBER)
        } else if r.stop != 0 {
            ("Нет ввода", CORAL)
        } else if r.tick == 0 {
            ("Ожидание", MUTED)
        } else if r.dropped {
            ("Пропуск", AMBER)
        } else if !r.changed {
            ("Повтор", AMBER)
        } else {
            ("Новый кадр", MINT)
        };
        p.text(1088, 162, 150, 19, true, ink, 0, status);
        p.text(
            1088,
            199,
            148,
            17,
            false,
            MUTED,
            0,
            &format!("Такт {} / {}", r.tick, TICKS),
        );
        p.text(
            1088,
            237,
            146,
            17,
            false,
            MUTED,
            0,
            &if r.tick > 0 {
                format!("{} мс", num(r.inference_ns as f32 / 1_000_000.))
            } else {
                "Прогноз".into()
            },
        );
        p.text(879, 283, 254, 17, true, MUTED, 0, "ПОСЛЕДНЯЯ КОМАНДА");
        for (x, label, mask, w) in [
            (878, "W", FWD, 40),
            (924, "A", LEFT, 40),
            (970, "S", BACK, 40),
            (1016, "D", RIGHT, 40),
            (1062, "Бег", RUN, 63),
            (1131, "Прыжок", JUMP, 102),
        ] {
            let on = r.action.keys & mask != 0;
            p.rect(x, 302, w, 41, if on { MINT } else { LITE }, 11);
            p.text(
                x,
                322,
                w,
                17,
                true,
                if on { DARK } else { MUTED },
                CENTER,
                label,
            );
        }
        p.text(
            878,
            381,
            176,
            18,
            false,
            WHITE,
            0,
            &format!("Поворот {}°", num(r.action.yaw)),
        );
        p.text(
            1064,
            381,
            165,
            18,
            false,
            WHITE,
            2,
            &format!("Наклон {}°", num(r.action.pitch)),
        );
        p.text(26, 653, 197, 18, true, MUTED, 0, "УПРАВЛЕНИЕ");
        if r.cfg.mode == Driver::Stride && r.actions > 0 {
            let tone = if r.refinements > 0 { MINT } else { MUTED };
            p.text(
                228,
                653,
                423,
                18,
                false,
                tone,
                2,
                &format!("Вторая сеть  ·  {} из {} команд", r.refinements, r.actions),
            );
        }
        p.text(
            683,
            653,
            563,
            18,
            true,
            MUTED,
            0,
            "ОБНОВЛЕНИЕ КАРТИНКИ   /   КАДРОВ В СЕКУНДУ",
        );
        let e = r.evidence;
        let m = e.monitor;
        let active = r.cfg.mode == Driver::Stride;
        let (hint, ink) = if self.entry.is_some() {
            ("Введи карту 1–99999 и нажми Enter.".to_string(), WHITE)
        } else if r.status == Status::Interrupted || r.frozen() {
            (
                "Ввод отключён. Для новой пробы нажми пробел.".to_string(),
                CORAL,
            )
        } else if !active {
            (
                "Проверка прыжка доступна в «Упреждении».".to_string(),
                MUTED,
            )
        } else if r.cfg.rate == Rate::Quarter {
            (
                "При 5 кадрах/с проверка не сработает. Сравни ворота.".to_string(),
                AMBER,
            )
        } else if e.lost > 0 {
            let mut parts = vec![format!("Сбой {}", e.lost)];
            if m.alarm > 0 {
                parts.push(format!("сигнал {}", m.alarm));
            }
            if m.backing > 0 {
                parts.push(format!("назад ×{}", m.backing));
            }
            if e.airborne > 0 {
                parts.push(format!("взлёт {}", e.airborne));
            }
            if e.through > 0 {
                parts.push(format!("цель {}", e.through));
            }
            (
                parts.join("  ·  "),
                if e.through > 0 { MINT } else { AMBER },
            )
        } else if r.exercise.loss != Loss::Off {
            if r.status != Status::Running {
                ("Прыжка у выбранных ворот не было.".to_string(), MUTED)
            } else {
                (
                    format!("Пропадёт один прыжок у ворот №{}.", r.exercise.gate + 1),
                    AMBER,
                )
            }
        } else if r.exercise.verify {
            (
                format!(
                    "Проверено по кадрам — {}. Сигналов — {}.",
                    m.probes,
                    u8::from(m.alarm > 0)
                ),
                MINT,
            )
        } else {
            (
                "Включи сбой и сравни прыжки с проверкой и без.".to_string(),
                WHITE,
            )
        };
        p.text(683, 756, 570, 18, false, ink, 0, &hint);

        if active
            && e.lost > 0
            && r.status == Status::Running
            && !r.frozen()
            && (e.through == 0 || r.tick <= e.through + 7)
        {
            let (msg, tint) = if e.through > 0 {
                ("Ворота пройдены", MINT)
            } else if e.airborne > 0 {
                ("Отрыв от земли", MINT)
            } else if r.action.keys & BACK != 0 {
                ("Шаг назад для разбега", BLUE)
            } else if e.blocked > 0 {
                ("Касание планки", CORAL)
            } else if m.backing > 0 {
                ("Подготовка к прыжку", AMBER)
            } else if m.alarm > 0 {
                ("Сеть заметила сбой", AMBER)
            } else {
                ("Прыжок потерян", CORAL)
            };
            p.rect(247, 103, 385, 37, DARK, 14);
            p.text(247, 121, 385, 19, true, tint, CENTER, msg);
        }
        let footer =
            self.last_result
                .filter(|(cfg, ..)| cfg.seed == r.cfg.seed && cfg.rolling == r.cfg.rolling)
                .map(|(cfg, ex, st, t, g)| {
                    let attempt = match ex.loss {
                        Loss::Off => "без сбоя".to_string(),
                        Loss::Before => format!("сбой до фильтра, №{}", ex.gate + 1),
                        Loss::After => format!("сбой после фильтра, №{}", ex.gate + 1),
                    };
                    format!(
                    "Прошлая проба  ·  {}  ·  {}  ·  {attempt}  ·  {}  ·  {}  ·  ворот — {}  ·  {}",
                    cfg.mode.label(),
                    cfg.rate.label(),
                    if ex.verify { "с проверкой" } else { "без проверки" },
                    if st == Status::Finished {
                        "финиш"
                    } else if st == Status::Timeout {
                        "время вышло"
                    } else {
                        "остановлена"
                    },
                    g,
                    time(t)
                )
                });
        p.text(26,796,1227,17,false,MUTED,0,footer.as_deref().unwrap_or("Пробел — запуск и пауза     •     Стрелка вправо — один такт     •     F — стоп-кадр     •     Esc — сброс     •     M — номер карты"));
        self.map();
        for i in 0..self.buttons.len() {
            self.button(self.buttons[i]);
        }
    }
}

impl Window {
    fn pulse(&mut self, wnd: Handle, begin: bool) {
        let start = Instant::now();
        if !begin {
            if let Some(d) = &mut self.tests {
                d.poll();
            }
            if !self.running || start < self.due {
                if let Some(t) = &self.tests {
                    if t.expired() {
                        self.fail(wnd, io::Error::other("stalled test"));
                    }
                }
                return;
            }
            let late = start.saturating_duration_since(self.due);
            // Never re-issue stale commands to catch up after a suspended laptop.
            if late > Duration::from_millis(350) && self.tests.is_none() {
                self.running = false;
            } else {
                self.tick();
                self.due = if late > TICK {
                    start + TICK
                } else {
                    self.due + TICK
                };
            }
        }
        self.render();
        unsafe {
            InvalidateRect(wnd, null(), 0);
        }
        if let Some(mut diag) = self.tests.take() {
            let step = diag.observe(wnd, self, start, begin);
            match step {
                Ok(true) => unsafe {
                    PostQuitMessage(0);
                },
                Ok(false) => self.tests = Some(diag),
                Err(e) => {
                    self.tests = Some(diag);
                    self.fail(wnd, e);
                }
            }
        }
    }
    fn fail(&mut self, _wnd: Handle, e: io::Error) {
        self.running = false;
        self.trial.cancel();
        if let Some(t) = self.tests.take() {
            t.error(&e);
        }
        unsafe {
            PostQuitMessage(2);
        }
    }
    fn event(&mut self, wnd: Handle, msg: u32, key: Wparam, param: Lparam) -> Option<isize> {
        match msg {
            2 => unsafe {
                KillTimer(wnd, 1);
                PostQuitMessage(self.tests.is_some() as i32);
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
            WM_TIMER if key == 2 && self.tests.is_some() => {
                unsafe {
                    KillTimer(wnd, 2);
                }
                self.pulse(wnd, true);
                return Some(0);
            }
            WM_TIMER if key == 1 => {
                self.pulse(wnd, false);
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
                self.control(cmd);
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
            5 | 8 if self.tests.is_none() => {
                self.running = false;
                self.pressed = None;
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

pub fn run() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let (test, legacy, recovery) = match args.next() {
        None => (false, false, false),
        Some(arg) if arg == "--self-test" => (true, false, false),
        Some(arg) if arg == "--test-classic" => (true, true, false),
        Some(arg) if arg == "--test-recovery" => (true, false, true),
        _ => return Err(io::Error::other("Unknown test option")),
    };
    if args.next().is_some() {
        return Err(io::Error::other("Unexpected arguments"));
    }
    let mut timer = clock::Clock::new(legacy)?;
    unsafe {
        SetProcessDPIAware();
        let instance = GetModuleHandleW(null());
        let class = wide("Shiro.Gates.Course.V31");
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
        let data = Box::new(RefCell::new(Window::new(test, recovery, timer.name())?));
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
        if GetWindowLongPtrW(hwnd, -21) != ptr || (legacy && SetTimer(hwnd, 1, 12, null()) == 0) {
            let err = io::Error::last_os_error();
            DestroyWindow(hwnd);
            return Err(err);
        }
        ShowWindow(hwnd, 5);
        UpdateWindow(hwnd);
        let idle = data.borrow_mut().tests.as_mut().map(|t| t.begin_idle());
        if let Some(Err(e)) = idle {
            DestroyWindow(hwnd);
            return Err(e);
        }
        if test && SetTimer(hwnd, 2, 1500, null()) == 0 {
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
