//! The live game keeps its own input queue. A speaking turn may be interrupted
//! without cancelling this queue. F9, Stop and leaving the page still stop it.
use super::*;

#[derive(Default)]
pub(crate) struct Lane {
    // Stream precedence is separate from both speech synthesis and game ticks.
    pub session_sent: u64,
    pub listening_session: u64,
    pub comment: Option<u64>,
    pub caption: String,
    assessment: Option<&'static str>,
    last_epoch: u64,
    feedback_id: u64,
    feedback_seen: u64,
    end_note: Option<(String, Instant, u64)>,
    #[cfg(test)]
    pub early_stop_count: u32,
    #[cfg(test)]
    pub heard: Vec<(String, Option<u64>)>,
}

impl App {
    fn isolated_simulation(&self) -> bool {
        let s = &self.state;
        !(self.page != Page::Islands
            || s.pending
            || s.search.is_some()
            || s.series.is_some()
            || s.reader.active()
            || self.feed.active()
            || self.copies.in_progress()
            || self.letters.in_progress()
            || self.work.in_progress()
            || !self.camera.idle_for_window()
            || matches!(string(&s.result["status"]), "choose" | "confirm")
            || s.halt.stopped()
            || (s.busy && s.race_chat.comment != Some(s.id)))
    }

    pub(crate) fn isolated_run(&self) -> u64 {
        if self.isolated_simulation() {
            self.voxel.active_race()
        } else {
            0
        }
    }

    pub(crate) fn race_after_finish(&mut self, epoch: u64, body: &str, vote: Option<u64>) {
        if !self.isolated_simulation() || body.trim().is_empty() {
            return;
        }
        let key = body.to_lowercase().replace('ё', "е");
        let Some(reply) =
            self.voxel
                .race_recap(epoch, key.trim_end_matches(['.', '!', '?']).trim(), vote)
        else {
            return;
        };
        if self.state.race_chat.comment.is_some() {
            self.interrupt_race_voice();
        }
        #[cfg(test)]
        self.state.race_chat.heard.push((body.to_owned(), vote));
        self.state.race_chat.end_note = None;
        self.push(Line {
            body: body.chars().take(4096).collect(),
            user: true,
            ..Default::default()
        });
        self.respond(&reply, "", "");
    }

    fn cancel_comment(&mut self) {
        if self.state.race_chat.comment.take() != Some(self.state.id) {
            return;
        }
        self.state.id += 1;
        self.state.spoken.clear();
        self.state.status.clear();
        self.state.busy = false;
        self.state.result = Value::Null;
        if let Some(worker) = self.worker.as_ref() {
            worker.send(json!({"cmd":"cancel","id":self.state.id}));
        }
    }

    pub(crate) fn leave_race_chat(&mut self) {
        if self.state.race_chat.comment.is_some() {
            self.silence();
        }
        self.cancel_comment();
        self.state.race_chat.caption.clear();
        self.state.race_chat.assessment = None;
        self.state.race_chat.end_note = None;
    }

    pub(crate) fn interrupt_race_voice(&mut self) {
        self.silence();
        self.cancel_comment();
        self.state.race_chat.caption.clear();
    }

    pub(crate) fn sync_race(&mut self) {
        let serial = self.isolated_run();
        let epoch = self.voxel.active_race();
        let lane = &mut self.state.race_chat;
        // A new run supersedes any response from the old one, even if
        // both starts were triggered within a single repaint.
        if epoch != 0 && epoch != lane.last_epoch {
            lane.assessment = None;
            lane.end_note = None;
            if lane.last_epoch != 0 && lane.comment.is_some() {
                self.interrupt_race_voice();
            }
        }
        self.state.race_chat.last_epoch = epoch;
        let selected = if self.state.mic { serial } else { 0 };
        if self.state.race_chat.session_sent != selected {
            if let Some(audio) = self.engine.as_ref() {
                let early = selected & (1 << 52) != 0;
                #[cfg(test)]
                let early = early && std::env::var("SHIRO_BEACON_ENDPOINT").as_deref() != Ok("off");
                if audio.send(
                    json!({"cmd":"race","serial":selected,"generation":self.state.generation,
                        "early_stop":early}),
                ) {
                    self.state.race_chat.session_sent = selected;
                }
            }
        }
        if self.page == Page::Islands {
            let assessment = self.voxel.race_assessment();
            if assessment != self.state.race_chat.assessment {
                if let (Some(kind), Some(w)) = (assessment, self.worker.as_ref()) {
                    let lane = &mut self.state.race_chat;
                    lane.feedback_id = lane.feedback_id.wrapping_add(1);
                    let _ = w.send(
                        json!({"cmd":"practice","result":kind,"feedback_id":lane.feedback_id}),
                    );
                }
                self.state.race_chat.assessment = assessment;
            }
        }
    }

    pub(crate) fn note_feedback(&mut self, serial: u64) -> bool {
        let lane = &mut self.state.race_chat;
        if lane.feedback_id != serial || self.page != Page::Islands {
            return false;
        }
        lane.feedback_seen = serial;
        true
    }

    pub(crate) fn island_frame(&mut self, ui: &mut egui::Ui) -> Option<String> {
        self.voxel.set_race_guard(&self.sound.simulation_stop);
        let s = &self.state;
        let caption = if !s.partial.is_empty() {
            format!("Ты   ·   {}", s.partial)
        } else if s.race_chat.comment == Some(s.id) && !s.status.is_empty() {
            format!("Ши́ро   ·   {}", s.status)
        } else {
            s.race_chat.caption.clone()
        };
        let reply = self.voxel.ui_with_caption(ui, &caption);
        let event = self.voxel.take_event();
        self.sync_race();
        let quiet = !self.state.busy
            && !self.state.emitting
            && self.state.partial.is_empty()
            && !self.sound.held()
            && self.sound.queued() == 0;
        let lane = &mut self.state.race_chat;
        if reply.is_some() || !self.state.practice_speak || !quiet {
            lane.end_note = None;
            return reply;
        }
        if let Some(text) = event {
            if !matches!(lane.assessment, Some("success" | "failure")) || self.worker.is_none() {
                return Some(text);
            }
            // Never block the control loop for a mood update. The cue
            // expires on user input, restart, or a different race.
            lane.end_note = Some((text, Instant::now(), self.state.token));
        }
        let (_, since, token) = lane.end_note.as_ref()?;
        if *token != self.state.token || self.voxel.active() {
            lane.end_note = None;
            return None;
        }
        if lane.feedback_seen != lane.feedback_id && since.elapsed() < Duration::from_millis(80) {
            ui.ctx().request_repaint_after(Duration::from_millis(12));
            return None;
        }
        lane.end_note.take().map(|v| v.0)
    }

    pub(crate) fn race_dialogue(&mut self, q: &str, key: &str, source: voxel::RaceInput) -> bool {
        if self.isolated_run() == 0 {
            return false;
        }
        if self.state.race_chat.comment.is_some() {
            self.interrupt_race_voice();
        }
        if let Some(r) = self.voxel.answer_while_running(key, source) {
            self.respond(&r, "", "");
            self.sync_race();
            return true;
        }
        let Some(state) = self.voxel.race_context() else {
            return false;
        };
        if self.worker.is_none() {
            self.respond("Сейчас могу отвечать только о забеге.", "", "");
            return true;
        }
        // No desktop observation, attached window, queued skill, or simulated
        // external action. The response has the same speech cancellation ID.
        self.state.demo = false;
        self.command(json!({"cmd":"comment","text":q,"race":state}));
        if self.state.busy {
            self.state.race_chat.comment = Some(self.state.id);
            self.state.race_chat.caption = format!("Ты   ·   {q}");
        }
        true
    }
}

#[cfg(test)]
#[path = "../tests/race_chat/client.rs"]
mod tests;
