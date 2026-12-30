//! In-app sensitivity and speed exercises. There is no OS mouse input or output here.
use super::super::scene::Rng;
use super::{Arena, RichText, Ui, MINT, MUTED};

#[derive(Clone, Copy, Default, PartialEq)]
enum Change {
    #[default]
    Steady,
    Half,
    Double,
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct Settings {
    change: Change,
    pub(super) adapt: bool,
    sprint_loss: u32,
    pub(super) retime: bool,
}

fn onset(seed: u32) -> u32 {
    52 + Rng(seed.wrapping_mul(97513) ^ 0xb513776c).pick(25)
}

fn loss_window(seed: u32) -> (u32, u32, u32) {
    let mut rng = Rng(seed ^ 0x3a4b_0f71);
    let start = 30 + rng.pick(48);
    let end = start + 51 + rng.pick(56);
    (start, end, rng.pick(3))
}

impl Settings {
    pub(super) fn drops_sprint(self, seed: u32, tick: u32) -> bool {
        if self.sprint_loss == 0 {
            return false;
        }
        let (start, end, phase) = loss_window(seed);
        (start..end).contains(&tick) && (tick + phase) % 3 < self.sprint_loss
    }
    pub(super) fn factor(self, seed: u32, tick: u32) -> f32 {
        if self.change == Change::Steady || tick < onset(seed) {
            return 1.;
        }
        match self.change {
            Change::Double => 2.,
            _ => 0.5,
        }
    }
}

impl Arena {
    #[cfg(test)]
    pub(in crate::voxel) fn set_optical_trial(&mut self, factor: &str, adapt: bool) {
        assert!(self.economy && !self.active);
        let change = match factor {
            "half" => Change::Half,
            "double" => Change::Double,
            _ => panic!("unknown test sensitivity"),
        };
        self.optics = Settings {
            change,
            adapt,
            ..Default::default()
        };
        self.optical_samples = Some(Vec::with_capacity(480));
    }
    pub(super) fn optical_controls(&mut self, ui: &mut Ui) {
        let mut settings = self.optics;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Чувствительность").size(13.).color(MUTED))
              .on_hover_text("В начале забега изменятся повороты по обеим осям. Только внутри слалома. Изменение настройки перезапустит трассу.");
            for (value, text) in [(Change::Steady, "Постоянная"), (Change::Half, "×0,5"), (Change::Double, "×2")] {
                ui.selectable_value(&mut settings.change, value, text);
            }
            ui.checkbox(&mut settings.adapt, "Поправка по кадрам")
                .on_hover_text("Ши́ро сравнит смещение контуров с предыдущим движением мыши. Прогони ту же трассу с поправкой и без неё.");
            let tick = self.course.ticks;
            if settings.change != Change::Steady && tick > onset(self.course.seed) {
                let factor = settings.factor(self.course.seed, tick - 1);
                let mut status = format!("Сейчас ×{factor:.1}");
                if settings.adapt && (self.active || self.course.state != super::State::Running) {
                    if let Some(est) = self.estimate {
                        // Display only. Both values are relative to the original sensitivity.
                        status.push_str(&format!(" · оценка ×{:.2}", est / self.course.scale));
                    }
                }
                ui.label(RichText::new(status.replace('.', ",")).size(13.).color(MINT))
                    .on_hover_text("Множители относительно начала забега. При паузе настройка по кадрам сбрасывается.");
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Сбой бега").size(13.).color(MUTED))
                .on_hover_text("В середине трассы модель продолжает нажимать бег. Среда пропускает часть этих команд. Например, ⅓ означает один пропуск из трёх. Смена настройки перезапустит забег.");
            for (n, title) in ["Нет", "1/3", "2/3", "Полный"].iter().enumerate() {
                ui.selectable_value(&mut settings.sprint_loss, n as u32, *title);
            }
            ui.checkbox(&mut settings.retime, "Подстроить прыжок")
                .on_hover_text("Ши́ро оценит по кадрам время до ворот и отложит запрос прыжка до 400 мс. Фактическую скорость она не получает.");
            if settings.sprint_loss != 0 && self.course.ticks > 0 {
                let (start, end, _) = loss_window(self.course.seed);
                let label = match self.course.ticks-1 {
                    i if i >= end => "Бег восстановлен",
                    i if i >= start && settings.sprint_loss == 3 => "Только шаг",
                    i if i >= start => "Бег с перебоями",
                    _ => "Бег доступен",
                };
                ui.label(RichText::new(label).size(13.).color(MINT));
            }
            if let Some((at, wait)) = self.jump_note {
                if self.course.ticks.saturating_sub(at) <= 24 && wait != 0 {
                    let ms = u32::from(wait)*50;
                    ui.label(RichText::new(format!("Прыжок +{ms} мс")).size(13.).color(MINT));
                }
            }
        });
        if settings != self.optics {
            self.restart(self.course.seed, self.first);
            self.optics = settings;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::slalom::track::State;

    fn trial(seed: u32, half: bool, adapt: bool) -> Arena {
        let mut a = Arena::new(seed);
        a.economy = true;
        a.delay = 2;
        a.alternate = true;
        a.optics = Settings {
            change: if half { Change::Half } else { Change::Double },
            adapt,
            ..Default::default()
        };
        a.begin(true);
        a
    }

    #[test]
    fn no_drift_before_switch_or_in_manual_mode() {
        let seed = 1371911;
        assert_eq!(onset(seed), 56);
        assert_eq!(Settings::default().factor(seed, 200), 1.);
        let mut a = trial(seed, true, false);
        let mut b = trial(seed, false, false);
        let initial = a.course.scale;
        for _ in 0..onset(seed) {
            a.step();
            b.step();
            assert_eq!(a.latest, b.latest);
            assert_eq!(a.course.cam.yaw, b.course.cam.yaw);
        }
        a.step();
        b.step();
        assert_eq!(a.latest, b.latest);
        let turn = a.latest.yaw.to_radians() * initial;
        assert!(turn.abs() > 1e-4);
        // Subtract the two paths so even an independent gust cancels.
        assert!((b.course.cam.yaw - a.course.cam.yaw - turn * 1.5).abs() < 1e-5);
        assert_eq!(a.course.scale, initial);
        assert!(a.calibration.is_none() && b.calibration.is_none());
        a.optics.adapt = true;
        a.begin(false);
        a.mouse = [2., 0.];
        let yaw = a.course.cam.yaw;
        a.step();
        assert!(
            (a.course.cam.yaw - yaw - 2f32.to_radians() * initial).abs() < 1e-5,
            "before={yaw}"
        );
        assert!(a.calibration.is_none() && a.estimate.is_none());
    }

    fn speed_trial(retime: bool) -> Arena {
        let mut a = Arena::new(1371911);
        a.delay = 2;
        a.economy = true;
        a.optics = Settings {
            adapt: true,
            retime,
            sprint_loss: 3,
            ..Default::default()
        };
        a.begin(true);
        a
    }

    fn drive(a: &mut Arena) {
        let order = match a.course.ticks {
            22 | 151 => Some("чередуй цвета"),
            80 => Some("оставь цвет"),
            93 => Some("смени цвет"),
            _ => None,
        };
        if let Some(message) = order {
            assert!(a.live_reply(message, true).is_some());
        }
        a.step();
    }

    // A direct call to Arena::step measures CPU work. It does not include the
    // 50 ms game interval, an OS event queue, UI composition or speech.
    fn timings(values: impl Iterator<Item = f32>) -> serde_json::Value {
        let mut v = values.collect::<Vec<_>>();
        assert!(!v.is_empty() && v.iter().all(|x| x.is_finite() && *x >= 0.));
        v.sort_unstable_by(f32::total_cmp);
        let us = |p: usize| (v[(p * v.len()).div_ceil(100) - 1] * 1000.).round() as u32;
        serde_json::json!({
            "n": v.len(), "p50_us": us(50), "p95_us": us(95),
            "p99_us": us(99), "max_us": us(100),
            "over_50ms": v.iter().filter(|&&ms| ms > 50.).count(),
        })
    }

    #[derive(Debug, PartialEq)]
    struct Trace {
        commands: Vec<[f32; 12]>,
        plans: Vec<(u32, u8)>,
        jumps: Vec<u32>,
        state: State,
        faults: u32,
    }

    // Rendering and nonlinear activations depend on platform math. Replay
    // strictly on this build, emit both endpoints before checking efficacy.
    fn replay(retime: bool, report: bool) -> Trace {
        let mut a = speed_trial(retime);
        a.clock_samples = Some(Vec::with_capacity(480));
        a.optical_samples = Some(Vec::with_capacity(480));
        let mut jumps = vec![];
        let mut plans = vec![];
        while a.active {
            let at = a.course.ticks;
            let before = a.course.jumps;
            drive(&mut a);
            if before != a.course.jumps {
                jumps.push(at);
            }
            if let Some((tick, wait)) = a.jump_note {
                if tick == at {
                    plans.push((tick, wait));
                }
            }
        }
        let tape = a.clock_samples.as_ref().unwrap();
        if report {
            let summary = serde_json::json!({
                "route": a.course.seed, "retime": retime,
                "gate": a.course.done, "faults": a.course.faults,
                "state": format!("{:?}", a.course.state),
                "plans": plans, "launches": jumps,
                "decision": timings(tape.iter().map(|r| r[1])),
                "decision_from_frame": timings(tape.iter().filter(|r| r[0] > 0.).map(|r| r[1])),
                "decision_from_memory": timings(tape.iter().filter(|r| r[0] == 0.).map(|r| r[1])),
                "simulation": timings(tape.iter().map(|r| r[2])),
            });
            println!("SHIRO_SLALOM_LATENCY {summary}");
        }
        assert!(a.jump_timer.is_none() && a.jump_note.is_none());
        assert_eq!(tape.len(), a.course.ticks as usize);
        assert!(tape.iter().all(|row| row[2] >= row[1]));
        let commands = a.optical_samples.take().unwrap();
        assert_eq!(commands.len(), tape.len());
        Trace {
            commands,
            plans,
            jumps,
            state: a.course.state,
            faults: a.course.faults,
        }
    }

    #[test]
    fn speed_drop_replays_development_course_with_commands() {
        assert_eq!(loss_window(1371911), (47, 138, 1));
        let raw = replay(false, true);
        let timed = replay(true, true);
        for (retime, run) in [(false, &raw), (true, &timed)] {
            assert_eq!(run, &replay(retime, false));
            assert_eq!(
                run.commands[47..138]
                    .iter()
                    .filter(|r| r[6] as u8 & 32 != 0)
                    .count(),
                0
            );
            assert!(run
                .jumps
                .iter()
                .all(|&t| run.commands[t as usize][6] as u8 & 16 != 0));
        }
        assert_eq!((raw.state, raw.faults), (State::WrongGate, 2));
        assert!(raw.plans.is_empty() && !raw.jumps.is_empty());
        assert_eq!((timed.state, timed.faults), (State::Complete, 0));
        assert_eq!(timed.plans.len(), 2);
        assert_eq!(timed.jumps.len(), timed.plans.len());
        let first = timed.plans[0].0;
        assert_eq!(first, raw.jumps[0]);
        assert!((47..138).contains(&first));
        assert_eq!(
            raw.commands[..first as usize],
            timed.commands[..first as usize]
        );
        for (&(at, wait), &fired) in timed.plans.iter().zip(&timed.jumps) {
            assert!((1..=8).contains(&wait));
            assert_eq!(fired, at + u32::from(wait));
            assert!(timed.commands[at as usize..fired as usize]
                .iter()
                .all(|r| r[6] as u8 & 16 == 0));
        }
    }

    #[test]
    fn pausing_drops_a_pending_jump_and_restores_manual_controls() {
        let mut a = speed_trial(true);
        while a.active && a.jump_note.is_none() {
            drive(&mut a);
        }
        let (at, wait) = a.jump_note.expect("no scheduled jump before the end");
        assert!(a.active && (1..=8).contains(&wait));
        assert_eq!(at + 1, a.course.ticks);
        assert_eq!(a.course.jumps, 0);
        assert_eq!(a.latest.mask & 16, 0);
        a.pause();
        assert!(a.jump_timer.is_none() && a.jump_note.is_none());
        a.begin(false);
        for _ in 0..9 {
            a.keys[0] = true;
            a.step();
            assert_eq!(a.latest.mask & 16, 0);
            assert!(a.jump_timer.is_none() && a.jump_note.is_none());
        }
        assert_eq!(a.course.jumps, 0);
        a.restart(1371911, 0);
        a.economy = false;
        a.begin(true);
        a.step();
        assert!(a.jump_timer.is_none());
    }

    #[test]
    fn partial_loss_is_local_to_the_configured_window() {
        let (start, end, _) = loss_window(1371911);
        for n in 0..=3 {
            let opts = Settings {
                sprint_loss: n,
                ..Default::default()
            };
            assert!(!opts.drops_sprint(1371911, start - 1));
            assert!(!opts.drops_sprint(1371911, end));
            for i in start..end - 2 {
                let count = (i..i + 3)
                    .filter(|&tick| opts.drops_sprint(1371911, tick))
                    .count();
                assert_eq!(count, n as usize);
            }
        }
    }

    #[test]
    fn adapted_trial_relearns_after_pause_and_restart() {
        let mut a = trial(1371911, true, true);
        let initial = a.course.scale;
        for _ in 0..120 {
            a.step();
        }
        assert!(a.active && a.calibration.is_some());
        assert!(a.estimate.unwrap() < 0.74);
        a.pause();
        assert!(a.calibration.is_none());
        assert_eq!(a.latest, super::super::Decision::default());
        a.begin(true);
        assert!(a.estimate.is_none());
        a.step();
        assert_eq!(a.estimate, Some(1.));
        a.restart(1371911, 0);
        assert_eq!(a.course.scale, initial);
        assert!(a.estimate.is_none() && a.calibration.is_none());
        a.begin(true);
        while a.active {
            a.step();
        }
        assert_eq!(a.course.state, State::Complete);
        assert_eq!(a.course.done, 6);
        assert_eq!(a.course.faults, 0);
        assert!(a.calibration.is_none());
        assert!(a.together > 0);
        assert!(a.estimate.unwrap() < 0.74);
    }
}
