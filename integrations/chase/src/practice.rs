//! Eight-second lesson in the local Chase viewport, with explicit start and discard.
//! WM_KEYDOWN / WM_KEYUP are handled only by this process's practice window.
use super::*;
use crate::policy::{Lesson, LENGTH};
use crate::scene::Action;

pub(super) const UP: u32 = 257;
const TURN_L: u16 = 1 << 8;
const TURN_R: u16 = 1 << 9;

#[derive(Default)]
pub(super) struct Practice {
    pub saved: Option<f32>,
    pub lesson: Option<Lesson>,
    pub held: u16,
    pub first_map: u32,
    pub sample: Action,
}

fn percent(x: f32) -> String {
    format!("{:.0} %", x * 100.)
}
fn bar(p: &Canvas, x: i32, y: i32, w: i32, h: i32, value: f32, color: u32) {
    p.rect(x, y, w, h, STRIP, h);
    let amount = (w as f32 * value.clamp(0., 1.)).round() as i32;
    if amount > 0 {
        p.rect(x, y, amount, h, color, h);
    }
}
fn next(seed: u32) -> u32 {
    if seed >= 999999 {
        1
    } else {
        seed + 1
    }
}

impl Window {
    pub(super) fn configure_tempo(&mut self) {
        let rate = self.arena.rate;
        let fraction = self.tempo.saved.filter(|_| rate != Rate::Slow);
        self.arena
            .pilot
            .pace
            .begin(fraction, if rate == Rate::Full { 1. } else { 0.5 });
    }
    pub(super) fn begin_lesson(&mut self) {
        let seed = self.arena.w.seed;
        self.reset(seed, self.arena.rate);
        self.tempo.lesson = Some(Lesson::default());
        self.tempo.held = 0;
        self.tempo.sample = Action::default();
        self.tempo.first_map = seed;
    }
    pub(super) fn leave_lesson(&mut self, message: &str) {
        self.tempo.lesson = None;
        self.tempo.held = 0;
        self.tempo.sample = Action::default();
        self.reset(self.arena.w.seed, self.arena.rate);
        self.notice = Some((32, message.to_owned(), SAND));
    }
    pub(super) fn clear_lesson(&mut self) {
        if self.tempo.saved.is_some() {
            self.tempo = Practice::default();
            self.leave_lesson("Темп сброшен");
        }
    }
    pub(super) fn lesson_key(&mut self, key: usize, down: bool) {
        let bit = match key {
            0x1b if down => {
                self.leave_lesson("Показ отменён");
                return;
            }
            0x57 => FWD as u16,
            0x41 => LEFT as u16,
            0x44 => RIGHT as u16,
            0x53 => BACK as u16,
            0x20 => JUMP as u16,
            0x10 => RUN as u16,
            0x25 => TURN_L,
            0x27 => TURN_R,
            _ => return,
        };
        if down {
            self.tempo.held |= bit;
            if !self.running && bit == FWD as u16 {
                self.running = true;
                self.due = Instant::now() + TICK;
            }
        } else {
            self.tempo.held &= !bit;
        }
    }
    pub(super) fn lesson_tick(&mut self) {
        let Some(lesson) = self.tempo.lesson.as_mut() else {
            return;
        };
        let held = self.tempo.held;
        let mut keys = held as u8;
        if keys & (FWD | BACK) == FWD | BACK {
            keys &= !(FWD | BACK);
        }
        if keys & (LEFT | RIGHT) == LEFT | RIGHT {
            keys &= !(LEFT | RIGHT);
        }
        if keys & FWD == 0 {
            keys &= !RUN;
        }
        let side = f32::from(held & TURN_R != 0) - f32::from(held & TURN_L != 0);
        let sample = Action {
            keys,
            yaw: side * 5.,
            pitch: 0.,
        };
        lesson.observe(keys);
        self.arena.w.advance(sample);
        self.arena.w.frame(&mut self.arena.frame, None);
        self.tempo.sample = sample;
        if lesson.ticks == LENGTH as u32 {
            let Some(p) = lesson.ready() else {
                self.leave_lesson("Нужно не меньше 1 с движения вперёд");
                return;
            };
            self.tempo.saved = Some(p);
            self.tempo.lesson = None;
            self.tempo.held = 0;
            self.tempo.sample = Action::default();
            self.reset(next(self.tempo.first_map), self.arena.rate);
            self.notice = Some((0, "Новая арена. Нажми «Начать»".into(), AQUA));
        }
    }
    pub(super) fn lesson_panel(&mut self) {
        let p = &mut self.paint;
        let pace = self.arena.pilot.pace;
        let saved = self.tempo.saved;
        p.rect(816, 552, 438, 143, CARD, 20);
        if let Some(shown) = saved {
            let actual = pace.tally.run as f32 / pace.tally.forward.max(1) as f32;
            let text = if pace.tally.forward == 0 {
                "—".to_owned()
            } else {
                percent(actual)
            };
            p.text(
                837,
                575,
                186,
                19,
                true,
                WHITE,
                0,
                &format!("В показе   {}", percent(shown)),
            );
            p.text(
                1035,
                575,
                197,
                19,
                true,
                AQUA,
                0,
                &format!("У Ши́ро   {text}"),
            );
            bar(p, 837, 596, 180, 6, shown, SAND);
            bar(p, 1035, 596, 197, 6, actual, AQUA);
            let note = if self.arena.rate == Rate::Slow {
                "5 кадров/с   ·   урок временно отключён".to_string()
            } else {
                format!(
                    "Бег на {} из {} шагов вперёд",
                    pace.tally.run, pace.tally.forward
                )
            };
            p.text(
                837,
                621,
                395,
                17,
                false,
                if self.arena.rate == Rate::Slow {
                    CORAL
                } else {
                    FAINT
                },
                0,
                &note,
            );
        } else {
            p.text(837, 578, 390, 21, true, WHITE, 0, "Как часто мне бежать?");
            p.text(
                837,
                608,
                390,
                17,
                false,
                FAINT,
                0,
                "Покажи темп с W и Shift за 8 секунд.",
            );
        }
    }
    pub(super) fn draw_lesson(&mut self) {
        let scene = &self.arena;
        let p = &mut self.paint;
        let demo = self.tempo.lesson.unwrap();
        let t = demo.ticks;
        let walked = demo.forward;
        let ran = demo.run;
        let share = ran as f32 / walked.max(1) as f32;
        p.rect(0, 0, W, H, INK, 0);
        p.rect(26, 23, 50, 50, STRIP, 15);
        marker(p, 51, 48, 17, 0);
        p.text(92, 46, 353, 32, true, WHITE, 0, "Ши́ро  ·  Твой темп");
        p.rect(455, 28, 268, 40, CARD, 16);
        let status = if self.running {
            "Слежу за темпом"
        } else {
            "Нажми W для старта"
        };
        p.text(455, 48, 268, 19, true, AQUA, CENTER, status);
        p.text(
            790,
            46,
            462,
            21,
            true,
            FAINT,
            2,
            &format!("Показ  ·  Арена № {}", self.tempo.first_map),
        );
        p.rect(24, 96, 772, 436, STRIP, 0);
        p.image(
            26,
            98,
            768,
            432,
            &scene.frame[..],
            scene::W as i32,
            scene::H as i32,
        );
        p.rect(40, 111, 222, 35, INK, 12);
        let label = if cfg!(feature = "reel") || self.tests.is_some() {
            "Учебный показ"
        } else {
            "Ты управляешь сам"
        };
        p.text(40, 128, 222, 18, true, SAND, CENTER, label);
        let (s, c) = scene.w.yaw.to_radians().sin_cos();
        let edge = |position: f32, dir: f32| position.abs() > 7.3 && position * dir > 0.;
        if edge(scene.w.x, s) || edge(scene.w.z, c) {
            p.rect(144, 470, 532, 41, INK, 12);
            p.text(
                144,
                490,
                532,
                19,
                true,
                SAND,
                CENTER,
                "Край поля. Повернись стрелками влево или вправо",
            );
        }
        p.rect(816, 96, 438, 436, CARD, 22);
        p.text(840, 135, 390, 24, true, WHITE, 0, "Покажи, как ты бегаешь");
        p.text(
            840,
            175,
            380,
            18,
            false,
            FAINT,
            0,
            "Нажми W и двигайся как обычно.",
        );
        p.text(
            840,
            204,
            380,
            18,
            false,
            FAINT,
            0,
            "Для бега удерживай Shift вместе с W.",
        );
        for (i, (key, act)) in [
            ("W A S D", "Движение"),
            ("Shift", "Бег с W"),
            ("←   →", "Поворот"),
            ("Пробел", "Прыжок"),
        ]
        .iter()
        .enumerate()
        {
            let y = 258 + i as i32 * 45;
            p.rect(840, y - 17, 102, 35, STRIP, 10);
            p.text(840, y, 102, 18, true, AQUA, CENTER, key);
            p.text(962, y, 250, 19, true, WHITE, 0, act);
        }
        p.rect(840, 427, 390, 1, STRIP, 0);
        p.text(
            840,
            458,
            386,
            17,
            false,
            FAINT,
            0,
            "Запомню лишь долю шагов с бегом.",
        );
        p.text(
            840,
            487,
            386,
            17,
            false,
            FAINT,
            0,
            "После показа перейду на новую арену.",
        );
        p.rect(26, 552, 768, 143, CARD, 20);
        p.text(47, 579, 354, 19, true, WHITE, 0, "Показ движения");
        p.text(
            445,
            579,
            327,
            19,
            true,
            AQUA,
            2,
            &format!("{}  /  8 с", seconds(t)),
        );
        bar(p, 47, 604, 725, 9, t as f32 / 160., AQUA);
        let mut x = 47;
        for (key, label, w) in [
            (FWD, "W", 57),
            (LEFT, "A", 57),
            (BACK, "S", 57),
            (RIGHT, "D", 57),
            (RUN, "Shift", 106),
            (JUMP, "Пробел", 122),
        ] {
            let used = self.tempo.sample.keys & key != 0;
            p.rect(x, 631, w, 43, if used { AQUA } else { STRIP }, 11);
            p.text(
                x,
                652,
                w,
                19,
                true,
                if used { INK } else { FAINT },
                CENTER,
                label,
            );
            x += 9 + w;
        }
        let turn = match self.tempo.sample.yaw {
            v if v < 0. => "Поворот влево",
            v if v > 0. => "Поворот вправо",
            _ => "Прямо",
        };
        p.text(x, 652, 765 - x, 18, true, WHITE, 2, turn);
        p.rect(816, 552, 438, 143, CARD, 20);
        p.text(840, 580, 260, 19, true, WHITE, 0, "Доля бега");
        p.text(
            1110,
            580,
            119,
            20,
            true,
            SAND,
            2,
            &if walked == 0 {
                "—".into()
            } else {
                percent(share)
            },
        );
        bar(p, 840, 607, 390, 9, share, SAND);
        p.text(
            840,
            651,
            390,
            19,
            false,
            FAINT,
            0,
            &format!("Бег на {ran} из {walked} шагов вперёд"),
        );
        let note = if walked < 20 {
            "Удерживай W не меньше секунды."
        } else {
            "Двигайся до конца показа. Темп ещё можно менять."
        };
        p.text(26, 752, 700, 20, true, AQUA, 0, note);
        p.text(
            26,
            789,
            800,
            17,
            false,
            FAINT,
            0,
            "Только в этом окне. При потере фокуса показ отменится.",
        );
        p.rect(1011, 740, 243, 51, STRIP, 14);
        p.text(1011, 765, 243, 20, true, WHITE, CENTER, "Esc   ·   Отмена");
    }
}
