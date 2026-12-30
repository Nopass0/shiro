//! In-app sensitivity exercise. There is no OS mouse input or output here.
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
}

fn onset(seed: u32) -> u32 {
    52 + Rng(seed.wrapping_mul(97513) ^ 0xb513776c).pick(25)
}

impl Settings {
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
        self.optics = Settings { change, adapt };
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
