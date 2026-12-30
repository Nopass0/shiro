//! The only accepted payload from a spoken query is a single, read-only hint.
//! There is no text route, keyboard route, or F10 fallback in this mode.

use super::*;

pub(super) const GOAL: &str = "Подсказка голосом";

#[derive(Default)]
pub(super) struct Vocal {
    queued: Option<(Instant, Value)>,
    rejected: bool,
}

impl Vocal {
    pub(super) fn for_image(&mut self, frame: &Frame) -> Option<Value> {
        let started = self.queued.as_ref()?.0;
        if started.elapsed() > Duration::from_secs(3) {
            self.queued = None;
            self.rejected = true;
            return None;
        }
        if frame.at < started {
            return None;
        }
        self.queued.take().map(|(_, v)| v)
    }

    pub(super) fn status(&self, busy: bool) -> &'static str {
        if self.queued.is_some() || busy {
            "Сравниваю голос с подписями в окне…"
        } else if self.rejected {
            "Скажи «покажи» и русскую подпись из окна."
        } else {
            "Слушаю. Например, «где настройки». Для выхода нажми F9."
        }
    }
}

impl Watch {
    pub fn spoken_stream(&self) -> Option<u64> {
        self.guide_stream().filter(|_| {
            self.by_voice
                && self.hint
                && self.route.is_none()
                && self
                    .session
                    .as_ref()
                    .is_some_and(|s| s.voice.is_some() && s.hint && s.manual())
        })
    }

    pub fn spoken_ready(&mut self, available: bool, worker: Option<&Worker>) {
        self.mic_ready = available;
        if !available && self.session.as_ref().is_some_and(|s| s.voice.is_some()) {
            self.finish(worker, "Просмотр остановлен. Нужен только микрофон.");
        }
    }

    pub fn start_spoken(&mut self) -> Option<u64> {
        let stream = self.spoken_stream()?;
        let session = self.session.as_mut()?;
        // Supersede the previous request even if the same image comes back.
        // Keep already displayed evidence for a possible magnifier command.
        session.voice.as_mut()?.queued = None;
        if let Some(pending) = session.pending.as_mut() {
            pending.invalidated = true;
        }
        Some(stream)
    }

    pub fn end_spoken(&mut self, stream: u64, event: &Value) {
        if self.spoken_stream() != Some(stream)
            || event["nonce"].as_u64() != Some(stream)
            || event["event"] != "pointed"
        {
            return;
        }
        if let Some(guide) = event["guide"].as_str() {
            if event.get("raw").is_none() && event.get("data").is_none() {
                self.guide_phrase(guide);
            }
            return;
        }
        let Some(s) = self.session.as_mut() else {
            return;
        };
        let Some(v) = s.voice.as_mut() else { return };
        v.queued = None;
        v.rejected = true;
        s.evidence = None;
        if let Some(pending) = s.pending.as_mut() {
            pending.invalidated = true;
        }
        if s.guide.showing {
            crate::ink::hide();
        }
        s.guide = Default::default();
        let (Some(raw), Some(data)) = (event["raw"].as_str(), event["data"].as_str()) else {
            return;
        };
        if !(5..=44).contains(&raw.chars().count())
            || !raw.chars().all(|c| matches!(c, 'а'..='я' | 'ё' | ' '))
            || !(900..=16_800).contains(&data.len())
            || !data.is_ascii()
        {
            return;
        }
        let now = Instant::now();
        v.queued = Some((now, json!({"raw":raw, "data":data})));
        v.rejected = false;
        s.due = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window() -> Target {
        Target {
            app: "example.exe".into(),
            title: "Лист".into(),
            class: "Window".into(),
            pid: 96,
            handle: 18,
            rect: [0, 0, 640, 480],
        }
    }
    fn frame(change: bool) -> Arc<Frame> {
        let mut img = image::RgbImage::new(640, 480);
        if change {
            for y in 165..241 {
                for x in 305..388 {
                    img.put_pixel(x, y, image::Rgb([242; 3]));
                }
            }
        }
        Arc::new(Frame::new(img, [0, 0, 640, 480], Instant::now()).unwrap())
    }
    fn watch() -> Watch {
        let mut w = Watch::default();
        w.open = true;
        w.by_voice = true;
        w.hint = true;
        w.permit = true;
        w.spoken_ready(true, None);
        w.begin(window(), &Context::default());
        assert_eq!(w.spoken_stream(), Some(1));
        assert!(w.session.as_ref().unwrap().manual());
        w
    }
    fn spoken(id: u64) -> Value {
        json!({"event":"pointed","nonce":id,"raw":"покажи таблицы","data":"a".repeat(942)})
    }
    fn hint() -> Value {
        json!({"hint":true,"found":true,"source":"spoken-label","label":GOAL,"unique":false,
            "safe":false,"protected":false,"bbox":[0.37,0.4,0.51,0.55],"confidence":0.99})
    }
    #[test]
    fn fresh_frame_once_and_no_click() {
        let mut w = watch();
        let s = w.session.as_mut().unwrap();
        s.next(frame(false));
        assert!(s.request(1, 1).is_none());
        w.end_spoken(1, &spoken(2));
        w.end_spoken(2, &spoken(2));
        let s = w.session.as_mut().unwrap();
        s.next(frame(false));
        assert!(s.request(1, 1).is_none());
        w.end_spoken(1, &spoken(1));
        let s = w.session.as_mut().unwrap();
        assert!(s.request(1, 1).is_none());
        s.next(frame(false));
        let packet = s.request(1, 1).unwrap();
        assert_eq!(packet["spoken"]["raw"], "покажи таблицы");
        assert_eq!(packet["hint"], true);
        assert!(packet.get("choose_row").is_none());
        s.receive(&hint()).unwrap();
        assert!(matches!(
            s.evidence.as_ref().unwrap().answer,
            Answer::Hint(..)
        ));
        assert!(s.confirmation(Instant::now()).is_none());
        s.next(frame(true));
        assert!(s.evidence.is_none() && s.request(2, 1).is_none());
        w.approve(Instant::now(), None);
        assert!(w.session.as_ref().unwrap().clicked.is_none());
        w.spoken_ready(false, None);
        assert!(w.spoken_stream().is_none() && !w.permit && w.session.is_none());
    }

    #[test]
    fn stale_turn_and_malicious_action_are_ignored() {
        let mut w = watch();
        w.end_spoken(1, &spoken(1));
        let s = w.session.as_mut().unwrap();
        s.next(frame(false));
        assert!(s.request(2, 1).is_some());
        assert_eq!(w.start_spoken(), Some(1));
        let s = w.session.as_mut().unwrap();
        s.receive(&hint()).unwrap();
        assert!(s.evidence.is_none());
        for (key, value) in [
            ("source", json!("ocr")),
            ("label", json!("Документы")),
            ("safe", json!(true)),
            ("hint", json!(false)),
            ("unique", json!(true)),
        ] {
            w.end_spoken(1, &spoken(1));
            let s = w.session.as_mut().unwrap();
            s.next(frame(false));
            assert!(s.request(3, 1).is_some());
            let mut h = hint();
            h[key] = value;
            s.receive(&h).unwrap();
            assert!(matches!(
                s.evidence.as_ref().unwrap().answer,
                Answer::Absent
            ));
            assert!(s.confirmation(Instant::now()).is_none());
        }
    }
    #[test]
    fn stale_permission_cannot_change_mode() {
        let mut w = Watch::default();
        w.by_voice = true;
        w.open = true;
        for (ready, hint, sample) in [
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ] {
            w.spoken_ready(ready, None);
            w.permit = true;
            w.hint = hint;
            w.by_sample = sample;
            w.begin(window(), &Context::default());
            assert!(w.session.is_none() && !w.permit);
        }
    }
}
