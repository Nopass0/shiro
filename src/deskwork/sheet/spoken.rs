//! Одно уведомление в момент события. Никаких путей, имён, чисел и текста
//! документов в синтез не передаётся. Говорить разрешает отдельный флажок.
use crate::{App, Page};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(super) enum Cue {
    Book,
    Draft,
    Word,
    Browser,
    Amount,
    Disagree,
    Currency,
    Fields,
    ReadAgain,
}

impl Cue {
    fn phrase(self) -> &'static str {
        match self {
            Self::Book => "Книга готова.",
            Self::Draft => "Черновик сохранён.",
            Self::Word => "Отчёт сохранён.",
            Self::Browser => "Я сверила суммы. Всё сходится.",
            Self::Amount => "Сумма совпала.",
            Self::Disagree => "Есть разница.",
            Self::Currency => "Уточни валюту.",
            Self::Fields => "Проверь названия столбцов.",
            Self::ReadAgain => "Нужно проверить вручную.",
        }
    }
}

#[derive(Default)]
pub(super) struct Spoken {
    pub(super) enabled: bool,
    pub(super) next: Option<Cue>,
    playing: Option<u64>,
    cancel: bool,
    #[cfg(test)]
    pub(super) started: Option<(u64, std::time::Instant, &'static str)>,
}

impl Spoken {
    // F8 меняет основание для уже начатой реплики. Удаляем также
    // ещё не отданное в синтез уведомление от старой сверки.
    pub(super) fn invalidate(&mut self) {
        self.next = None;
        self.cancel = self.playing.is_some();
    }
}

impl App {
    fn sheet_quiet(&self) -> bool {
        let s = &self.state;
        !s.emitting
            && !s.busy
            && !s.pending
            && s.partial.is_empty()
            && s.closed_turn >= s.listening_turn
            && s.prefill_turn == 0
            && s.series.is_none()
            && s.search.is_none()
            && !self.sound.held()
            && self.sound.queued() == 0
    }

    pub(crate) fn sheet_feedback(&mut self, visible: bool) {
        let quiet = self.sheet_quiet();
        let field = &mut self.work.sheet;
        let cue = field.spoken.next.take();
        let cancelled = std::mem::take(&mut field.spoken.cancel);
        let allow = !cancelled
            && visible
            && self.page == Page::Deskwork
            && field.expanded
            && !field.training_only
            && field.spoken.enabled
            && self.state.talk
            && !field.active()
            && !field.stop.stopped()
            && !self.state.halt.stopped()
            && field
                .saved
                .as_ref()
                .is_none_or(|r| r.statement.current(self.state.target.as_ref()));
        if let Some(token) = field.spoken.playing {
            if token != self.state.token {
                field.spoken.playing = None;
            } else if !allow {
                field.spoken.playing = None;
                self.silence();
                return;
            } else if !self.state.emitting && self.sound.queued() == 0 {
                field.spoken.playing = None;
            }
        }
        let Some(cue) = cue.filter(|_| allow && quiet && self.engine.is_some()) else {
            return;
        };
        #[cfg(test)]
        let now = std::time::Instant::now();
        self.play(cue.phrase(), "", false);
        if self.state.emitting {
            self.work.sheet.spoken.playing = Some(self.state.token);
            #[cfg(test)]
            {
                self.work.sheet.spoken.started = Some((self.state.token, now, cue.phrase()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pages::layout_tests::fixture;

    #[test]
    fn screen_change_retracts_old_announcement_but_never_the_new_turn() {
        let (_, mut app) = fixture(Page::Deskwork);
        app.work.sheet.expanded = true;
        app.work.sheet.spoken.enabled = true;
        app.state.talk = true;
        for (token, still_playing) in [(17, false), (16, true)] {
            app.state.emitting = true;
            app.state.token = 17;
            let s = &mut app.work.sheet.spoken;
            s.playing = Some(token);
            s.next = Some(Cue::Amount);
            s.invalidate();
            assert!(s.next.is_none());
            app.sheet_feedback(true);
            assert_eq!(app.state.emitting, still_playing);
            assert!(!app.work.sheet.spoken.cancel);
        }
    }

    #[test]
    fn sheet_does_not_interrupt_and_drops_busy_cues() {
        let (_, mut app) = fixture(Page::Deskwork);
        assert!(!app.work.sheet.spoken.enabled);
        app.work.sheet.expanded = true;
        app.work.sheet.spoken.enabled = true;
        app.state.talk = true;
        assert!(app.sheet_quiet());
        app.state.listening_turn = 2;
        assert!(!app.sheet_quiet());
        app.work.sheet.spoken.next = Some(Cue::Book);
        app.sheet_feedback(true);
        assert!(app.work.sheet.spoken.next.is_none());
        app.state.closed_turn = 2;
        assert!(app.sheet_quiet());
        app.state.partial = "стоп".into();
        assert!(!app.sheet_quiet());
        app.state.partial.clear();
        app.state.emitting = true;
        assert!(!app.sheet_quiet());
        app.state.token = 6;
        app.work.sheet.spoken.playing = Some(5);
        app.sheet_feedback(false);
        assert_eq!(app.state.token, 6);
        assert!(app.state.emitting);
        app.work.sheet.spoken.playing = Some(6);
        app.sheet_feedback(false);
        assert!(!app.state.emitting);
        assert!(app.state.token > 6);
        app.work.sheet.stop();
        assert!(!app.work.sheet.spoken.enabled);
    }
}
