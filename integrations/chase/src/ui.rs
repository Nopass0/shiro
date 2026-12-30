//! A private Win32 DIB and message loop. The native replay posts only to our HWND.
#[path = "../../course/src/api.rs"]
mod api;
#[path = "../../course/src/canvas.rs"]
mod canvas;
#[path = "../../course/src/clock.rs"]
mod clock;
#[path = "diagnostic.rs"]
mod diagnostic;
#[cfg(feature = "tempo")]
#[path = "practice.rs"]
mod practice;
use crate::policy::{Drive, Motor};
use crate::scene::{self, BACK, FWD, JUMP, LEFT, PALETTE, RIGHT, RUN, TAG};
use crate::sight::Sight;
use crate::trial::{Arena, Rate, State};
use api::*;
use canvas::*;
use diagnostic::Diagnostics;
use std::cell::RefCell;
use std::io;
use std::ptr::null;
use std::time::{Duration, Instant};
const TITLE: &str = "Ши́ро  ·  Маяки";
const TICK: Duration = Duration::from_millis(50);
const WM_PAINT: u32 = 15;
const WM_KEYDOWN: u32 = 256;
const WM_TIMER: u32 = 275;
const WM_MOUSEMOVE: u32 = 512;
const WM_LBUTTONDOWN: u32 = 513;
const WM_LBUTTONUP: u32 = 514;
const FIRST: u32 = 16006;
const INK: u32 = 0x10171e;
const CARD: u32 = 0x1c272f;
const STRIP: u32 = 0x28353d;
const AQUA: u32 = 0xa3f7d2;
const FAINT: u32 = 0xb0c2ce;
const DEEP: u32 = 0x0a1116;
const SAND: u32 = 0xf9d7aa;
const NICKS: [&str; 6] = [
    "Бирюзовое кольцо",
    "Бирюзовый плюс",
    "Жёлтое кольцо",
    "Жёлтый плюс",
    "Алое кольцо",
    "Алый плюс",
];
const LIGHTS: [u32; 3] = [0x67ead8, 0xffc04c, 0xff8493];
fn tint(id: u8) -> u32 {
    LIGHTS[id as usize / 2]
}
fn seconds(t: u32) -> String {
    format!("{:.2} с", t as f32 / 20.).replace('.', ",")
}
fn rate_name(r: Rate) -> &'static str {
    match r {
        Rate::Full => "20 кадров/с",
        Rate::Half => "10 кадров/с",
        Rate::Slow => "5 кадров/с",
        Rate::Mixed => "С повторами",
        Rate::Drop => "С пропусками",
    }
}
fn preset(i: usize) -> &'static str {
    [
        "Стандарт",
        "Быстрый мир",
        "Сбоку",
        "Мышь ×0,63",
        "Мышь ×1,52",
        "Смена скорости",
        "Нет цели",
    ][i]
}
#[derive(Debug, Clone, Copy, PartialEq)]
enum Command {
    Run,
    Step,
    Reset,
    Freeze,
    Speed,
    World,
    Eye,
    Pick(u8),
    Next,
    Seed,
    #[cfg(feature = "tempo")]
    Lesson,
    #[cfg(feature = "tempo")]
    Forget,
}
#[derive(Clone, Copy)]
struct Button {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    cmd: Command,
}
impl Button {
    fn hit(self, x: i32, y: i32) -> bool {
        (self.x..self.x + self.w).contains(&x) && (self.y..self.y + self.h).contains(&y)
    }
}
fn controls() -> Vec<Button> {
    use Command::*;
    let mut boxes = Vec::new();
    let mut add = |cmd, x, y, w, h| boxes.push(Button { x, y, w, h, cmd });
    #[cfg(feature = "tempo")]
    {
        add(Lesson, 837, 644, 226, 37);
        add(Forget, 1073, 644, 159, 37);
    }
    add(Seed, 935, 24, 139, 49);
    add(Next, 1084, 24, 170, 49);
    for i in 0..6 {
        add(
            Pick(i),
            837 + ((i % 2) as i32) * 202,
            160 + (i / 2) as i32 * 62,
            193,
            54,
        );
    }
    for (cmd, x, w) in [
        (Run, 26, 146),
        (Step, 182, 95),
        (Reset, 287, 96),
        (Freeze, 393, 152),
        (Speed, 577, 165),
        (World, 752, 227),
        (Eye, 989, 265),
    ] {
        add(cmd, x, 739, w, 51);
    }
    boxes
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
fn marker(p: &Canvas, x: i32, y: i32, size: i32, id: u8) {
    p.rect(
        x - size,
        y - size,
        size * 2,
        size * 2,
        PALETTE[id as usize / 2],
        size * 2,
    );
    let r = size * 6 / 10;
    if id % 2 == 0 {
        p.rect(x - r, y - r, 2 * r, 2 * r, DEEP, 2 * r);
        let q = (r * 5 / 9).max(2);
        p.rect(x - q, y - q, 2 * q, 2 * q, tint(id), 2 * q)
    } else {
        let q = (r / 4).max(1);
        p.rect(x - q, y - r, 2 * q + 1, 2 * r, DEEP, 1);
        p.rect(x - r, y - q, 2 * r, 2 * q + 1, DEEP, 1);
    }
}
struct Window {
    #[cfg(feature = "tempo")]
    tempo: practice::Practice,
    paint: Canvas,
    arena: Arena,
    eyes: Sight,
    net: Motor,
    drive: Drive,
    buttons: Vec<Button>,
    pressed: Option<Command>,
    over: Option<Command>,
    entry: Option<String>,
    running: bool,
    due: Instant,
    tests: Option<Diagnostics>,
    level: usize,
    activity: Vec<(u32, String, u32)>,
    history: [u8; 32],
    last_time: f64,
    peak: f64,
    notice: Option<(u32, String, u32)>,
    switch_at: u32,
    freeze_at: u32,
}
impl Window {
    fn new(test: bool, scheduler: &'static str) -> io::Result<Self> {
        let mut ui = Self {
            #[cfg(feature = "tempo")]
            tempo: practice::Practice::default(),
            paint: Canvas::new()?,
            arena: Arena::new(FIRST, false, Rate::Mixed),
            eyes: Sight::decode(
                include_bytes!("../../../models/motion/chase_watch.bin"),
                b"CSE1",
            ),
            net: Motor::decode(
                include_bytes!("../../../models/motion/chase_motor.bin"),
                b"CSM1",
            ),
            drive: Drive::Steady,
            buttons: controls(),
            pressed: None,
            over: None,
            entry: None,
            running: false,
            due: Instant::now(),
            tests: if test {
                Some(Diagnostics::new(scheduler)?)
            } else {
                None
            },
            level: 0,
            activity: Vec::new(),
            history: [0; 32],
            last_time: 0.,
            peak: 0.,
            notice: None,
            switch_at: 0,
            freeze_at: 0,
        };
        ui.reset(FIRST, Rate::Mixed);
        Ok(ui)
    }
    fn record(&mut self, name: String, colour: u32) {
        if self.activity.len() == 4 {
            self.activity.remove(0);
        }
        self.activity.push((self.arena.w.step, name, colour));
    }
    fn reset(&mut self, seed: u32, rate: Rate) {
        self.running = false;
        self.entry = None;
        self.pressed = None;
        self.arena = Arena::new(seed, self.level > 0, rate);
        #[cfg(feature = "tempo")]
        self.configure_tempo();
        let a = &mut self.arena;
        match self.level {
            2 => a.w.vary(true, 1., false),
            3 => a.w.vary(false, 0.63, false),
            4 => a.w.vary(false, 1.52, false),
            5 => {
                a.w.vary(true, if seed & 1 == 0 { 1.37 } else { 0.63 }, true)
            }
            6 => a.hide = true,
            _ => (),
        }
        a.w.frame(&mut a.frame, a.hide.then_some(a.next));
        self.history = [0; 32];
        self.last_time = 0.;
        self.peak = 0.;
        self.notice = None;
        self.switch_at = 0;
        self.freeze_at = 0;
        self.activity.clear();
        let id = a.next;
        self.record(
            format!("Ищу {}", NICKS[id as usize].to_lowercase()),
            tint(id),
        );
    }
    fn tick(&mut self) {
        #[cfg(feature = "tempo")]
        if self.tempo.lesson.is_some() {
            self.lesson_tick();
            return;
        }
        if self.arena.state != State::Active {
            return;
        }
        let e = self.arena.step(&self.eyes, self.drive, Some(&self.net));
        let a = e.read.action;
        self.history.rotate_left(1);
        self.history[31] = a.keys;
        if e.fresh {
            self.last_time = e.us / 1000.;
            self.peak = self.peak.max(self.last_time);
        }
        if e.hit {
            self.record(format!("Есть!  {}", NICKS[e.goal as usize]), tint(e.goal));
            self.notice = Some((
                e.moment + 10,
                format!("Перехват  {} / 3", self.arena.score.good_tags),
                AQUA,
            ));
        } else if a.keys & TAG != 0 {
            self.record("Не попала. Пробую снова".into(), CORAL);
        } else if a.mixed() {
            self.record("Вперёд, поворот и прыжок".into(), AQUA);
        }
        if self.arena.state != State::Active {
            self.running = false;
            self.notice = None;
        }
    }
    fn control(&mut self, cmd: Command) {
        use Command::*;
        let seed = self.arena.w.seed;
        let rate = self.arena.rate;
        if self.entry.is_some() && cmd != Seed {
            self.entry = None;
        }
        match cmd {
            #[cfg(feature = "tempo")]
            Lesson => self.begin_lesson(),
            #[cfg(feature = "tempo")]
            Forget => self.clear_lesson(),
            Seed => {
                self.running = false;
                if self.entry.is_some() {
                    self.apply_seed()
                } else {
                    self.entry = Some(String::new())
                }
            }
            Run => {
                if self.arena.state != State::Active {
                    self.reset(seed, rate);
                }
                self.running = !self.running;
                if self.running {
                    self.due = Instant::now() + TICK;
                }
            }
            Step => {
                self.running = false;
                if self.arena.state != State::Active {
                    self.reset(seed, rate);
                }
                self.tick();
            }
            Reset => self.reset(seed, rate),
            Freeze => {
                if self.arena.state == State::Active && !self.arena.frozen && self.arena.w.step > 0
                {
                    self.arena.freeze();
                    self.freeze_at = self.arena.stamp;
                    self.record("Поток остановлен вручную".into(), SAND);
                }
            }
            Speed => {
                let r = match rate {
                    Rate::Mixed => Rate::Drop,
                    Rate::Drop => Rate::Full,
                    Rate::Full => Rate::Half,
                    Rate::Half => Rate::Slow,
                    Rate::Slow => Rate::Mixed,
                };
                self.reset(seed, r);
            }
            World => {
                self.level = (self.level + 1) % 7;
                self.reset(seed, rate);
            }
            Eye => {
                self.drive = if self.drive == Drive::Steady {
                    Drive::Chase
                } else {
                    Drive::Steady
                };
                self.reset(seed, rate);
            }
            Pick(id) => {
                if self.arena.state != State::Active {
                    self.reset(seed, rate);
                }
                if self.arena.frozen || self.arena.next == id {
                    return;
                }
                self.arena.issue(id);
                self.switch_at = self.arena.w.step + 1;
                self.notice = Some((
                    self.arena.w.step + 15,
                    format!("Новая цель  ·  {}", NICKS[id as usize]),
                    tint(id),
                ));
                self.record(
                    format!("Теперь {}", NICKS[id as usize].to_lowercase()),
                    tint(id),
                );
            }
            Next => {
                let next = if seed == 999999 { 1 } else { seed + 1 };
                self.reset(next, rate);
            }
        }
    }
    fn apply_seed(&mut self) {
        if let Some(seed) = self
            .entry
            .take()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|n| *n > 0)
        {
            self.reset(seed, self.arena.rate);
        }
    }
    fn key(&mut self, key: usize) {
        if let Some(s) = self.entry.as_mut() {
            match key {
                0x30..=0x39 | 0x60..=0x69 if s.len() < 6 => {
                    s.push((b'0' + (key as u8 & 15)) as char)
                }
                8 => {
                    s.pop();
                }
                13 => self.apply_seed(),
                27 => self.entry = None,
                _ => (),
            }
            return;
        }
        use Command::*;
        let cmd = match key {
            #[cfg(feature = "tempo")]
            0x54 => Lesson,
            #[cfg(feature = "tempo")]
            0x58 => Forget,
            0x31..=0x36 | 0x61..=0x66 => Pick((key as u8 & 15) - 1),
            0x20 => Run,
            0x27 => Step,
            0x52 => Reset,
            0x46 => Freeze,
            0x43 => Speed,
            0x4d => World,
            0x56 => Eye,
            0x4e => Next,
            0x47 => Seed,
            0x1b => {
                self.running = false;
                return;
            }
            _ => return,
        };
        self.control(cmd);
    }
    fn hit(&self, x: i32, y: i32) -> Option<Command> {
        self.buttons.iter().find(|b| b.hit(x, y)).map(|b| b.cmd)
    }
    fn button(&mut self, b: Button) {
        let Button { x, y, w, h, cmd } = b;
        let hover = Some(cmd) == self.over;
        let fill = if hover { 0x425462 } else { STRIP };
        let p = &mut self.paint;
        let a = &self.arena;
        use Command::*;
        if let Pick(id) = cmd {
            let active = id == a.next;
            p.rect(x, y, w, h, if active { tint(id) } else { fill }, 15);
            if active {
                p.rect(
                    x + 2,
                    y + 2,
                    w - 4,
                    h - 4,
                    if hover { 0x303f48 } else { DEEP },
                    13,
                );
            }
            marker(p, x + 25, y + h / 2, 16, id);
            p.text(
                x + 49,
                y + h / 2,
                113,
                19,
                true,
                if active { tint(id) } else { WHITE },
                0,
                if id % 2 == 0 {
                    "Кольцо"
                } else {
                    "Плюс"
                },
            );
            p.text(
                x + w - 35,
                y + h / 2,
                25,
                17,
                true,
                FAINT,
                CENTER,
                &(id + 1).to_string(),
            );
            return;
        }
        let (label, colour, ink) = match cmd {
            Run => (
                if self.running {
                    "Пауза"
                } else if a.state != State::Active {
                    "Ещё раз"
                } else if a.w.step == 0 {
                    "Начать"
                } else {
                    "Продолжить"
                }
                .to_string(),
                if hover { WHITE } else { AQUA },
                DEEP,
            ),
            Step => ("Шаг".to_string(), fill, WHITE),
            Reset => ("Сброс".to_string(), fill, WHITE),
            Freeze => (
                "Стоп-кадр".to_string(),
                fill,
                if a.w.step == 0 || a.state != State::Active {
                    DIM
                } else {
                    SAND
                },
            ),
            Speed => (rate_name(a.rate).to_string(), fill, WHITE),
            World => (preset(self.level).to_string(), fill, WHITE),
            Eye => (
                if self.drive == Drive::Steady {
                    "Оптика по кадрам"
                } else {
                    "Без калибровки"
                }
                .to_string(),
                fill,
                if self.drive == Drive::Steady {
                    AQUA
                } else {
                    WHITE
                },
            ),
            #[cfg(feature = "tempo")]
            Lesson => (
                if self.tempo.saved.is_some() {
                    "T  ·  Новый показ"
                } else {
                    "T  ·  Показать темп"
                }
                .to_string(),
                fill,
                AQUA,
            ),
            #[cfg(feature = "tempo")]
            Forget => (
                "X  ·  Забыть".to_string(),
                fill,
                if self.tempo.saved.is_some() {
                    WHITE
                } else {
                    DIM
                },
            ),
            Next => ("Новая арена".to_string(), fill, WHITE),
            Seed => (
                self.entry
                    .as_ref()
                    .map_or_else(|| format!("№ {}", a.w.seed), |s| format!("{s}_")),
                fill,
                if self.entry.is_some() { AQUA } else { WHITE },
            ),
            _ => unreachable!(),
        };
        p.rect(x, y, w, h, colour, 14);
        p.text(x, y + h / 2, w, 20, true, ink, CENTER, &label);
    }
    fn render(&mut self) {
        #[cfg(feature = "tempo")]
        if self.tempo.lesson.is_some() {
            self.draw_lesson();
            return;
        }
        let a = &self.arena;
        let e = &a.last;
        let v = e.read.track;
        let step = a.w.step;
        let t = a.next;
        let p = &mut self.paint;
        let active = a.state == State::Active;
        let status = match a.state {
            State::Done => ("Три перехвата", AQUA),
            State::Interrupted => ("Стоп. Нет новых кадров", CORAL),
            State::Expired => ("Время вышло", SAND),
            State::Active if a.frozen => ("Кадр застыл", CORAL),
            State::Active if step == 0 => ("Готова", AQUA),
            State::Active if self.running => ("В движении", AQUA),
            _ => ("Пауза", SAND),
        };
        p.rect(0, 0, W, H, INK, 0);
        p.rect(26, 23, 50, 50, STRIP, 15);
        marker(p, 51, 48, 17, 0);
        p.text(92, 46, 332, 33, true, WHITE, 0, TITLE);
        p.rect(408, 28, 276, 40, CARD, 16);
        p.rect(424, 44, 9, 9, status.1, 9);
        p.text(445, 48, 232, 19, true, status.1, 0, status.0);
        p.text(
            726,
            48,
            195,
            23,
            true,
            WHITE,
            CENTER,
            &format!("{}  /  15 с", seconds(step)),
        );
        // The raw model input is drawn first. All subsequent annotations exist
        // in the presentation surface only. They are never re-read by the pilot.
        p.rect(24, 96, 772, 436, STRIP, 0);
        p.image(
            26,
            98,
            768,
            432,
            &a.frame[..],
            scene::W as i32,
            scene::H as i32,
        );
        let (cx, cy) = (410, 314);
        for (w, ink) in [(4, INK), (2, WHITE)] {
            for s in [-1, 1] {
                p.line((cx + s * 6, cy), (cx + s * 15, cy), w, ink);
                p.line((cx, cy + s * 6), (cx, cy + s * 15), w, ink);
            }
        }
        if let Some(obj) = v.filter(|_| e.goal == t || e.hit) {
            let x = 26 + (obj.x * 4.) as i32;
            let y = 98 + (obj.y * 4.) as i32;
            let r = (obj.r * 4.6).round() as i32 + 4;
            let col = tint(obj.id);
            for sx in [-1, 1] {
                for sy in [-1, 1] {
                    let x = (x + r * sx).clamp(32, 786);
                    let y = (y + r * sy).clamp(104, 522);
                    for (w, c) in [(5, INK), (3, col)] {
                        p.line((x, y), (x - sx * 14, y), w, c);
                        p.line((x, y), (x, y - sy * 14), w, c);
                    }
                }
            }
        }
        p.rect(40, 111, 212, 33, INK, 13);
        let mode = if step == 0 {
            "RGB  192 × 108"
        } else if e.fresh {
            "Свежий кадр"
        } else if !e.callback {
            "Пропуск кадра"
        } else {
            "Повтор кадра"
        };
        p.text(
            40,
            127,
            212,
            17,
            true,
            if step == 0 || e.fresh { WHITE } else { SAND },
            CENTER,
            mode,
        );
        p.rect(642, 111, 138, 33, INK, 13);
        p.text(
            642,
            127,
            138,
            17,
            true,
            WHITE,
            CENTER,
            &format!("Такт  {step:03}"),
        );
        let banner = match a.state {
            State::Interrupted => Some(("Ввод остановлен через 4 такта".to_string(), CORAL)),
            State::Done => Some(("Маршрут пройден".to_string(), AQUA)),
            State::Expired => Some(("Финиша нет".to_string(), SAND)),
            State::Active if a.frozen => Some(("Нет обновления камеры".to_string(), SAND)),
            _ => self
                .notice
                .as_ref()
                .filter(|n| step <= n.0)
                .map(|n| (n.1.clone(), n.2)),
        };
        if let Some((msg, col)) = banner {
            p.rect(157, 469, 506, 43, INK, 17);
            p.text(164, 490, 492, 22, true, col, CENTER, &msg);
        }
        p.rect(816, 96, 438, 436, CARD, 22);
        p.text(837, 129, 380, 24, true, WHITE, 0, "Выбери цель на ходу");
        p.rect(837, 354, 395, 1, STRIP, 0);
        let col = tint(t);
        p.text(837, 385, 360, 24, true, col, 0, NICKS[t as usize]);
        for i in 0..3 {
            let x = 838 + i * 131;
            p.rect(
                x,
                413,
                121,
                8,
                if a.score.good_tags > i as u32 {
                    AQUA
                } else {
                    STRIP
                },
                8,
            );
        }
        p.text(
            837,
            446,
            360,
            19,
            true,
            WHITE,
            0,
            &format!("Перехватов  {} / 3", a.score.good_tags),
        );
        let caption = if step == 0 {
            "Нажми «Начать» или пробел".to_string()
        } else if !active {
            format!(
                "Попыток отметки  {}   ·   промахов  {}",
                a.score.tags,
                a.score.tags - a.score.good_tags
            )
        } else if e.goal != t {
            if e.hit {
                "Получила следующую цель".to_string()
            } else {
                "Жду новый кадр для проверки".to_string()
            }
        } else if !e.fresh {
            "Жду кадр, кнопки отпущены".to_string()
        } else if let Some(v) = v {
            format!("Уверенность сети  {:.1} %", v.confidence * 100.).replace('.', ",")
        } else if step == 1 && self.drive == Drive::Steady {
            "Измеряю отклик камеры".to_string()
        } else if e.read.used_memory {
            "Помню направление. Проверяю".to_string()
        } else {
            "Ищу знак, совпадающий с целью".to_string()
        };
        p.text(837, 479, 390, 18, false, FAINT, 0, &caption);
        let opt = a.pilot.optics;
        let tail = if opt.valid() {
            format!("Оценка чувствительности   ×{:.2}", opt.gain).replace('.', ",")
        } else if self.drive == Drive::Steady {
            "Калибровка по двум кадрам".to_string()
        } else {
            "Базовый угол обзора".to_string()
        };
        p.text(837, 505, 390, 17, false, FAINT, 0, &tail);
        // Virtual input indicators. Historical bars show simultaneous pulses.
        p.rect(26, 552, 768, 143, CARD, 20);
        p.text(45, 578, 330, 19, true, WHITE, 0, "Управление в упражнении");
        let status = if !active {
            "Завершено".to_string()
        } else if step > 0 && e.fresh {
            format!(
                "Поворот {:+.1}°    Наклон {:+.1}°",
                e.read.action.yaw, e.read.action.pitch
            )
            .replace('.', ",")
        } else {
            "Нет команды".to_string()
        };
        p.text(390, 578, 384, 18, false, FAINT, 2, &status);
        let keys = if e.goal == t || e.hit {
            e.read.action.keys
        } else {
            0
        };
        let mut at = 47;
        for (key, label, w) in [
            (FWD, "W", 47),
            (LEFT, "A", 47),
            (BACK, "S", 47),
            (RIGHT, "D", 47),
            (RUN, "Бег", 90),
            (JUMP, "Прыжок", 128),
            (TAG, "Отметить", 126),
        ] {
            let glow = keys & key != 0 && active;
            p.rect(at, 604, w, 40, if glow { AQUA } else { STRIP }, 10);
            p.text(
                at,
                623,
                w,
                18,
                true,
                if glow { DEEP } else { FAINT },
                CENTER,
                label,
            );
            at += w + 9;
        }
        // Show recent button pulses across a one-second span. A narrow
        // tick distinguishes movement, jump and mark without time stretching.
        for (index, &bits) in self.history[12..].iter().enumerate() {
            let x = 659 + index as i32 * 6;
            for (y, bit, ink) in [
                (631, FWD | BACK | LEFT | RIGHT, AQUA),
                (618, JUMP, SAND),
                (605, TAG, CORAL),
            ] {
                p.rect(x, y, 4, 10, if bits & bit != 0 { ink } else { STRIP }, 0);
            }
        }
        let text = if step > 0 {
            format!("Последнее решение  {:.3} мс", self.last_time).replace('.', ",")
        } else {
            "Ввод только в этой сцене".to_string()
        };
        p.text(47, 670, 310, 18, false, FAINT, 0, &text);
        p.text(
            355,
            670,
            422,
            18,
            true,
            AQUA,
            2,
            &format!("Вперёд + поворот + прыжок   ×{}", a.score.simultaneous),
        );
        #[cfg(not(feature = "tempo"))]
        {
            p.rect(816, 552, 438, 143, CARD, 20);
            p.text(837, 575, 360, 18, true, FAINT, 0, "Ход попытки");
            for (i, (when, name, ink)) in self.activity.iter().rev().enumerate() {
                let y = 604 + i as i32 * 24;
                p.text(837, y, 58, 17, false, DIM, 0, &format!("{:03}", when));
                p.text(891, y, 341, 17, i == 0, *ink, 0, name);
            }
        }
        p.text(
            27,
            716,
            370,
            16,
            false,
            FAINT,
            0,
            "Пробел для паузы    ·    Esc для остановки",
        );
        p.text(578, 716, 220, 16, false, FAINT, 0, "Поток кадров");
        p.text(752, 716, 219, 16, false, FAINT, 0, "Условия");
        p.text(989, 716, 264, 16, false, FAINT, 0, "Управление камерой");
        p.text(
            27,
            808,
            735,
            15,
            false,
            DIM,
            0,
            if cfg!(feature = "reel") {
                "Запись симуляции  ·  20 тактов/с  ·  Учебная 3D-сцена  ·  Только виртуальный ввод"
            } else {
                "Своя 3D-сцена  ·  Внешний ввод отключён  ·  Смена условий и режима сбросит попытку"
            },
        );
        if self.peak > 0. {
            p.text(
                800,
                808,
                454,
                15,
                false,
                FAINT,
                2,
                &format!("Пик от начала попытки  {:.3} мс", self.peak).replace('.', ","),
            );
        }
        #[cfg(feature = "tempo")]
        self.lesson_panel();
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
            #[cfg(feature = "tempo")]
            // Diagnostic BMP writes can block for longer than one frame. The
            // fixture uses scripted messages, never the live keyboard state.
            if late > Duration::from_millis(350)
                && self.tempo.lesson.is_some()
                && self.tests.is_none()
            {
                self.leave_lesson("Показ отменён после задержки");
                self.render();
                unsafe {
                    InvalidateRect(wnd, null(), 0);
                }
                return;
            }
            if late > Duration::from_millis(350) && self.tests.is_none() {
                self.running = false;
                self.notice = Some((
                    self.arena.w.step + 1,
                    "Пауза после задержки. Нажми пробел".to_string(),
                    SAND,
                ));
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
        self.arena.state = State::Interrupted;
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
                KillTimer(wnd, 2);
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
            #[cfg(feature = "tempo")]
            WM_KEYDOWN | practice::UP if self.tempo.lesson.is_some() => {
                if msg == WM_KEYDOWN && param & (1 << 30) != 0 {
                    return Some(0);
                }
                self.lesson_key(key, msg == WM_KEYDOWN);
            }
            #[cfg(feature = "tempo")]
            WM_LBUTTONDOWN | WM_LBUTTONUP | WM_MOUSEMOVE if self.tempo.lesson.is_some() => {
                let (x, y) = point(target(wnd), param);
                let active = (1011..1254).contains(&x) && (740..791).contains(&y);
                if msg == WM_LBUTTONDOWN {
                    self.pressed = active.then_some(Command::Lesson);
                } else if msg == WM_LBUTTONUP
                    && self.pressed.take() == Some(Command::Lesson)
                    && active
                {
                    self.leave_lesson("Показ отменён");
                } else if msg == WM_MOUSEMOVE {
                    unsafe {
                        SetCursor(LoadCursorW(
                            0,
                            if active { 32649 } else { 32512 } as *const u16,
                        ));
                    }
                    return Some(0);
                }
            }
            #[cfg(feature = "tempo")]
            5 | 8 if (msg == 8 || key == 1) && self.tempo.lesson.is_some() => {
                self.leave_lesson("Окно неактивно. Показ отменён");
                if self
                    .tests
                    .as_ref()
                    .is_some_and(|d| !d.expected_focus_loss())
                {
                    self.fail(wnd, io::Error::other("Unexpected loss of lesson focus"));
                    return Some(0);
                }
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
                if self.running {
                    self.notice = Some((
                        self.arena.w.step + 1,
                        "Окно было неактивно. Нажми пробел".into(),
                        SAND,
                    ));
                }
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
    let test = match args.next() {
        None => false,
        Some(arg) if arg == "--self-test" => true,
        #[cfg(feature = "tempo")]
        Some(arg) if arg == "--tempo-test" => true,
        #[cfg(all(feature = "tempo", feature = "reel"))]
        Some(arg) if arg == "--tempo-reel" => return diagnostic::tempo::reel(),
        #[cfg(feature = "reel")]
        Some(arg) if arg == "--reel" => return diagnostic::reel(),
        _ => return Err(io::Error::other("Unknown test option")),
    };
    if args.next().is_some() {
        return Err(io::Error::other("Unexpected arguments"));
    }
    let mut timer = clock::Clock::new(false)?;
    unsafe {
        SetProcessDPIAware();
        let instance = GetModuleHandleW(null());
        let class = wide("Shiro.Chase.Arena.V1");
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
