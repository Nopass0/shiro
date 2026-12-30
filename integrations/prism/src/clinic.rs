//! Opt-in state machine for one local lesson. Never sends input or stores
//! personal data. The binding is checked here, never passed to the learner.
use crate::lesson::{Lesson, Plan, Prior, STEPS};
use crate::steer::Policy;
use crate::trial::{Config, Mode, Rate, Trial, TICKS};
const WEIGHTS: &[u8] = include_bytes!("../../../models/motion/lesson.bin");
pub fn example() -> Config {
    Config {
        seed: 941292,
        rolling: true,
        rate: Rate::Quarter,
    }
}

#[derive(Default, PartialEq, Eq, Clone, Copy, Debug)]
pub enum Phase {
    #[default]
    Off,
    Base,
    Offered,
    Active,
    AwaitingCheck,
    Checking,
    Verified,
    Repeating,
    Exhausted,
    Rejected,
    Done,
}
#[derive(Default)]
pub struct Clinic {
    pub phase: Phase,
    lesson: Option<Lesson>,
    pub action: Plan,
    candidate_tick: u16,
    previous: Option<Plan>,
    binding: Option<(u32, bool)>,
}
impl Clinic {
    pub fn active(&self) -> bool {
        self.phase != Phase::Off
    }
    pub fn clear(&mut self) {
        *self = Self::default();
    }
    pub fn begin(&mut self) {
        self.clear();
        self.phase = Phase::Base;
    }
    pub fn attempts(&self) -> usize {
        self.lesson.as_ref().map_or(0, |m| m.attempts())
    }
    pub fn arm(&self) -> Option<Plan> {
        match self.phase {
            Phase::Off | Phase::Base | Phase::Exhausted | Phase::Rejected | Phase::Done => None,
            Phase::Offered => self.lesson.as_ref()?.next(),
            _ => Some(self.action),
        }
    }
    pub fn prepare(&mut self, cfg: Config) -> Option<[Trial; 2]> {
        if cfg.rate != Rate::Quarter || self.binding != Some((cfg.seed, cfg.rolling)) {
            self.clear();
            return None;
        }
        let next = self.arm()?;
        self.phase = match self.phase {
            Phase::Offered => Phase::Active,
            Phase::AwaitingCheck => Phase::Checking,
            Phase::Verified => Phase::Repeating,
            _ => return None,
        };
        self.action = next;
        let mut pair = [Trial::new(cfg, Mode::Learn), Trial::new(cfg, Mode::Learn)];
        for lane in &mut pair {
            lane.controller.policy = Policy::Coast;
        }
        pair[1].controller.plan = next;
        Some(pair)
    }
    #[cfg(test)]
    pub fn ready(&self) -> bool {
        matches!(
            self.phase,
            Phase::Offered | Phase::AwaitingCheck | Phase::Verified
        )
    }
    pub fn interrupt(&mut self) {
        if self.active() {
            self.clear();
            self.phase = Phase::Rejected;
        }
    }
    pub fn can_learn(end: &Trial) -> bool {
        end.stopped
            && end.cfg.rate == Rate::Quarter
            && end.finish == 0
            && end.tick == TICKS
            && end.stop == TICKS
            && end.controller.policy == Policy::Coast
            && end.controller.plan == Plan::Normal
            && end.controller.history.complete()
    }
    fn load(&mut self, end: &Trial) -> bool {
        if !Self::can_learn(end) {
            return false;
        }
        let Some(lesson) = Prior::decode(WEIGHTS).and_then(|p| p.start(&end.controller.history))
        else {
            return false;
        };
        self.binding = Some((end.cfg.seed, end.cfg.rolling));
        self.lesson = Some(lesson);
        self.phase = Phase::Offered;
        true
    }
    pub fn learn(&mut self, end: &Trial) -> bool {
        self.phase == Phase::Off && self.load(end)
    }
    pub fn settle(&mut self, pair: &[Trial; 2]) {
        if !self.active() || !pair.iter().all(|t| t.stopped) {
            return;
        }
        let end = &pair[1];
        let ok = end.finish != 0 && end.finish == end.tick;
        if self.phase == Phase::Base {
            if ok {
                self.phase = Phase::Done;
            } else if !self.load(end) {
                self.interrupt();
            }
            return;
        }
        if !matches!(
            self.phase,
            Phase::Active | Phase::Checking | Phase::Repeating
        ) {
            return;
        }
        if pair.iter().any(|m| {
            Some((m.cfg.seed, m.cfg.rolling)) != self.binding || m.cfg.rate != Rate::Quarter
        }) || !Self::can_learn(&pair[0])
            || end.controller.plan != self.action
            || end.controller.policy != Policy::Coast
            || (!ok && (end.tick != TICKS || end.stop != TICKS))
        {
            self.interrupt();
            return;
        }
        if self.phase == Phase::Active {
            let Some(lesson) = self.lesson.as_mut() else {
                self.interrupt();
                return;
            };
            if !lesson.observe(self.action, ok) {
                self.interrupt();
                return;
            }
            self.previous = Some(self.action);
            if ok {
                self.phase = Phase::AwaitingCheck;
                self.candidate_tick = end.finish;
            } else if lesson.attempts() >= STEPS {
                self.phase = Phase::Exhausted;
            } else {
                self.phase = Phase::Offered;
            }
        } else if ok && self.candidate_tick == end.finish {
            self.phase = Phase::Verified;
        } else {
            self.interrupt();
        }
    }

    pub fn title(&self) -> String {
        match self.phase {
            Phase::Base | Phase::Done => "02   Без поправки".to_string(),
            Phase::Active => format!("02   Попытка {} из {STEPS}", self.attempts() + 1),
            Phase::Checking | Phase::AwaitingCheck => "02   Проверка решения".to_string(),
            Phase::Verified | Phase::Repeating => "02   Проверено повтором".to_string(),
            Phase::Offered if self.attempts() == 0 => "02   Лимит времени".to_string(),
            Phase::Offered | Phase::Exhausted => {
                format!("02   Попытка {} из {STEPS}", self.attempts())
            }
            _ => "02   Попытка отменена".to_string(),
        }
    }
    pub fn next_label(&self) -> &'static str {
        match self.phase {
            Phase::Offered => "Испытать",
            Phase::AwaitingCheck => "Проверить",
            Phase::Verified => "Повторить",
            _ => "Начать заново",
        }
    }
    pub fn note(&self) -> String {
        let describe = |plan: Plan| {
            let Some((delay, side)) = plan.timing() else {
                return String::new();
            };
            let jump = if delay == 0 {
                String::new()
            } else if delay == 5 {
                "прыжок на 1 с позже".to_string()
            } else {
                format!("прыжок на 0,{} с позже", delay * 2)
            };
            let mut steps = Vec::new();
            if !jump.is_empty() {
                steps.push(jump);
            }
            if side == 0 {
                steps.push("снять A/D на редких кадрах".to_string())
            } else if side < 200 {
                steps.push(format!("снять A/D с шага {side}"))
            }
            steps.join(", ")
        };
        let detail = self.arm().map(describe).unwrap_or_default();
        match self.phase{
            Phase::Base=>"Сначала Ши́ро проходит трассу без урока. Урок доступен после проигрыша при 5 Гц.".to_string(),
            Phase::Offered if self.previous.is_none()=>format!("Промах. Мой вариант — {detail}. Нажмите «Испытать»."),
            Phase::Offered=>format!("Пересчитала 8 оценок. Следующий вариант — {detail}."),
            Phase::Active=>format!("Справа {detail}. Слева та же трасса без урока."),
            Phase::AwaitingCheck=>"Получилось один раз. Нажмите «Проверить» для нового заезда с нуля.".to_string(),
            Phase::Checking=>format!("Проверяю с нуля. Справа {detail}."),
            Phase::Verified|Phase::Repeating=>format!("В памяти до сброса. Справа {detail}."),
            Phase::Exhausted=>"Три попытки не помогли. Успешной поправки нет. Можно сменить карту или сбросить урок.".to_string(),
            Phase::Rejected=>"Этот заезд не зачтён. Урок сброшен, для новой попытки нажмите пробел.".to_string(),
            Phase::Done=>"Ши́ро уже прошла эту трассу. На другой карте можно провести новый урок.".to_string(),
            Phase::Off=>String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn episode(pair: &mut [Trial; 2]) {
        for lane in pair {
            while !lane.stopped {
                lane.step(false)
            }
        }
    }
    fn base() -> [Trial; 2] {
        let mut pair = [
            Trial::new(example(), Mode::Learn),
            Trial::new(example(), Mode::Learn),
        ];
        for lane in &mut pair {
            lane.controller.policy = Policy::Coast;
        }
        episode(&mut pair);
        pair
    }

    #[test]
    fn lesson_reorders_and_rechecks_before_use() {
        let pair = base();
        let mut lesson = Clinic::default();
        assert!(!lesson.active());
        assert!(lesson.learn(&pair[1]));
        assert!(lesson.ready());
        assert_eq!(lesson.attempts(), 0);
        assert_eq!(lesson.phase, Phase::Offered);
        assert_eq!(lesson.arm(), Some(Plan::Retry(3)));
        assert_eq!(lesson.lesson.as_ref().unwrap().frozen_order()[1], 0);
        assert!(!lesson.learn(&pair[1]));
        let mut retry = lesson.prepare(example()).unwrap();
        assert_eq!(lesson.phase, Phase::Active);
        assert!(!lesson.ready());
        assert!(lesson.prepare(example()).is_none());
        episode(&mut retry);
        lesson.settle(&retry);
        assert_eq!(lesson.phase, Phase::Offered);
        assert_eq!(lesson.attempts(), 1);
        assert_eq!(lesson.arm(), Some(Plan::Retry(1)));
        let mut changed = lesson.prepare(example()).unwrap();
        episode(&mut changed);
        lesson.settle(&changed);
        assert_eq!(changed[1].finish, 148);
        assert_eq!(lesson.phase, Phase::AwaitingCheck);
        let mut check = lesson.prepare(example()).unwrap();
        episode(&mut check);
        lesson.settle(&check);
        assert_eq!(lesson.phase, Phase::Verified);
        assert_eq!(check[1].finish, 148);
        assert_eq!(lesson.attempts(), 2);
        let mut repeated = lesson.prepare(example()).unwrap();
        episode(&mut repeated);
        lesson.settle(&repeated);
        assert_eq!(lesson.phase, Phase::Verified);
        assert_eq!(repeated[1].finish, 148);
        lesson.clear();
        assert!(lesson.prepare(example()).is_none());
        assert!(!lesson.active());
    }
    #[test]
    fn incomplete_course_cannot_save_a_result() {
        let mut lesson = Clinic::default();
        let mut pair = base();
        assert!(lesson.learn(&pair[1]));
        pair = lesson.prepare(example()).unwrap();
        pair[1].step(false);
        pair[1].cancel();
        episode(&mut pair);
        lesson.settle(&pair);
        assert_eq!(lesson.phase, Phase::Rejected);
        assert_eq!(lesson.attempts(), 0);
        assert!(lesson.prepare(example()).is_none());
        lesson.clear();
        assert!(!lesson.learn(&pair[1]));
        assert_eq!(lesson.phase, Phase::Off);
    }
    #[test]
    fn retain_only_for_the_same_course_start_and_rate() {
        let pair = base();
        let cfg = example();
        for other in [
            Config {
                seed: cfg.seed + 1,
                ..cfg
            },
            Config {
                rolling: !cfg.rolling,
                ..cfg
            },
            Config {
                rate: Rate::Half,
                ..cfg
            },
        ] {
            let mut lesson = Clinic::default();
            assert!(lesson.learn(&pair[1]));
            assert!(lesson.prepare(other).is_none());
            assert_eq!(lesson.phase, Phase::Off);
            assert!(lesson.prepare(cfg).is_none());
        }
    }
    #[test]
    fn off_by_default_and_abort_during_verification() {
        let mut lesson = Clinic::default();
        let pair = base();
        lesson.settle(&pair);
        assert_eq!(lesson.phase, Phase::Off);
        lesson.begin();
        lesson.settle(&pair);
        for _ in 0..2 {
            let mut next = lesson.prepare(example()).unwrap();
            episode(&mut next);
            lesson.settle(&next);
        }
        let mut check = lesson.prepare(example()).unwrap();
        episode(&mut check);
        check[1].finish -= 1;
        lesson.settle(&check);
        assert_eq!(lesson.phase, Phase::Rejected);
        assert!(lesson.arm().is_none());
    }
}
