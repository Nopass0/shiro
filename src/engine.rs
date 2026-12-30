//! Resolve one request at a time. Only UI-created receipts reach the desktop.
use super::*;

// This override is valid only for the direct, one-turn read-aloud command.
fn read_aloud_mode(reply: &Value) -> Option<&str> {
    if reply["route"] == "voice" && reply["voice_only"] == true {
        return reply["read_aloud"]
            .as_str()
            .filter(|m| matches!(*m, "elated" | "angry"));
    }
    None
}

fn spoken_guide<'a>(reply: &'a Value, visible: &'a str) -> &'a str {
    if reply["route"] == "chat" && reply["source"] == "guide" {
        if let Some(text) = reply["voice_text"].as_str() {
            if !text.trim().is_empty() && text.chars().count() <= 350 {
                return text;
            }
        }
    }
    visible
}

fn voice_expression(mood: &Value, breaths: bool, dry_voice: bool) -> Value {
    // The listener owns the optional acoustic controls. Never let those
    // settings affect the stored expression or motor timing.
    let mut style = mood
        .get("expression")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    style.remove("breath");
    style.remove("tint");
    if breaths {
        style.insert("breath".into(), Value::Bool(true));
    }
    if dry_voice {
        style.insert("tint".into(), Value::Bool(false));
    }
    if style.is_empty() {
        Value::Null
    } else {
        Value::Object(style)
    }
}

impl App {
    pub fn post(&mut self, obj: Value) -> bool {
        if self.worker.as_ref().is_some_and(|w| w.send(obj)) {
            return true;
        }
        self.state.warning = "Движок недоступен или занят. Повтори запрос.".into();
        false
    }
    pub(crate) fn send_audio(&mut self, obj: Value) -> bool {
        if self.engine.as_ref().is_some_and(|w| w.send(obj)) {
            return true;
        }
        self.state.warning = "Нет связи со звуковым движком.".into();
        false
    }
    pub fn notes(&mut self) {
        self.post(json!({"cmd":"notes","query":self.state.query,"show":self.state.show_archive,"pinned":self.state.pins}));
    }
    pub fn feedback(&mut self, key: &str) {
        self.post(json!({"cmd":"feedback","value":key}));
    }
    pub(crate) fn tick_spoken_screen(&mut self) {
        let ready = self.page == Page::Desk && self.state.mic && self.state.input_ready
            && !self.state.system && !self.state.halt.stopped();
        self.feed.spoken_ready(ready, self.worker.as_ref());
        let generation = self.state.generation;
        let stream = self.feed.spoken_stream();
        let next = stream.map(|s| (generation, s));
        if next == self.state.pointer_bridge {
            return;
        }
        self.state.pointer_bridge = None;
        if self.page == Page::Desk && self.state.mic {
            let msg = json!({"cmd":"support","generation":generation,"chat":false,
                "pointer":stream.unwrap_or_default()});
            if self.send_audio(msg) {
                self.state.pointer_bridge = next;
            } else if stream.is_some() {
                self.feed.close(self.worker.as_ref());
            }
        }
    }
    pub(crate) fn tick_guide(&mut self) {
        let stream = self.feed.guide_stream();
        if let Some((voice, session)) = self.state.guide_voice {
            if voice == self.state.token && stream != Some(session) {
                self.silence();
            }
        }
        let Some(stream) = stream else {
            return;
        };
        if self.state.talk
            && !self.state.emitting
            && !self.sound.held()
            && self.sound.queued() == 0
            && self.state.partial.is_empty()
            && self.state.series.is_none()
            && self.state.search.is_none()
        {
            if let Some(line) = self.feed.take_guide_line() {
                self.play(line, "", false);
                if self.state.emitting {
                    self.state.guide_voice = Some((self.state.token, stream));
                }
            }
        }
    }
    pub fn silence(&mut self) {
        self.state.guide_voice = None;
        self.state.token += 1;
        self.state.emitting = false;
        self.state.playing.clear();
        self.sound.reset(self.state.token);
        if let Some(w) = &self.engine {
            w.send(json!({"cmd":"cancel","token":self.state.token}));
        }
    }
    fn end_series(&mut self) {
        self.state.series = None;
        self.state.search = None;
        self.state.progress = Value::Null;
    }
    fn invalidate(&mut self) {
        ink::hide();
        self.end_series();
        self.state.id += 1;
        self.state.halt.renew();
        self.state.pending = false;
        self.state.shot = None;
        self.state.result = Value::Null;
        self.state.spoken.clear();
        self.state.partial.clear();
        self.state.race_chat.comment = None;
        self.state.busy = false;
    }
    pub fn stop(&mut self) {
        self.familiar_control("stop");
        self.state.lessons.abort_voice();
        self.state.prefill_turn = 0;
        self.state.reader.stop();
        self.copies.stop();
        self.letters.stop();
        self.feed.close(self.worker.as_ref());
        self.stop_camera();
        self.stop_work();
        self.silence();
        self.cancel_idea();
        self.invalidate();
        self.state.listening_for.clear();
        self.chess.stop();
        self.reflex.stop();
        self.voxel.stop();
        self.state.closed_turn = self.state.closed_turn.max(self.state.listening_turn);
        self.sound.release(self.state.listening_turn);
        self.state.listening_turn = 0;
        self.state.race_chat.caption.clear();
        self.arc.stop();
        if self.worker.is_some() {
            self.post(json!({"cmd":"cancel","id":self.state.id}));
        }
        self.state.status = "Остановлено".into();
    }
    pub(crate) fn drop_spoken(&mut self) {
        if std::mem::take(&mut self.state.prefill_turn) != 0 {
            if let Some(w) = &self.worker {
                let _ = w.send(json!({"cmd":"drop_spoken"}));
            }
        }
    }
    fn precompute_spoken(&mut self, id: u64, body: &str) {
        if self.page != Page::Chat
            || self.state.demo
            || self.state.reader.active()
            || self.state.target.is_some()
            || self.state.busy
            || self.state.pending
            || self.state.prefill_turn != 0
            || self.state.emitting
            || self.state.closed_turn >= id
            || self.state.listening_turn != id
            || !self.state.mic
            || !self.state.lines.is_empty()
            || !self.root.join("gguf/Qwen3.5-2B-Q4_K_M.gguf").is_file()
                && !self
                    .root
                    .join(".local/gguf/Qwen3.5-2B-Q4_K_M.gguf")
                    .is_file()
            || !(26..=160).contains(&body.chars().count())
            || body.split_whitespace().count() < 4
            || !body.chars().all(|c| c.is_alphabetic() || c == ' ')
        {
            return;
        }
        if let Some(w) = &self.worker {
            if w.send(json!({"cmd":"precompute_spoken", "text":body, "turn":id, "generation":self.state.generation})) {
                self.state.prefill_turn=id;
            }
        }
    }
    pub fn listening(&mut self) {
        self.state.lessons.abort_voice();
        self.state.prefill_turn = 0;
        self.work.finish_dictation();
        self.devices.stop_input();
        self.state.generation += 1;
        let n = if self.state.mic || self.state.system {
            self.state.generation
        } else {
            0
        };
        self.state.input_ready = false;
        self.state.listening_turn = 0;
        self.state.closed_turn = 0;
        self.state.race_chat.listening_session = 0;
        self.state.race_chat.session_sent = 0;
        self.state.partial.clear();
        self.sound.set_input(n);
        let signal_nonce = self.state.familiar.reconfigure(n);
        self.state.events.clear();
        self.state.listening_for.clear();
        self.post(json!({"cmd":"inputs","mic":self.state.mic,"system":self.state.system}));
        if !self.send_audio(
            json!({"cmd":"setup","generation":n,"chat":self.page==Page::Chat && self.state.mic, "signal_nonce":signal_nonce}),
        ) {
            self.state.mic = false;
            self.state.system = false;
            self.sound.set_input(0);
        }
    }
    fn enable(&mut self) -> bool {
        #[cfg(test)]
        if self.state.lab_playout {
            return true;
        }
        if let Err(e) = self.devices.enable(&self.sound) {
            self.state.warning = format!("Звуковое устройство недоступно. {e}");
            self.state.talk = false;
            return false;
        }
        true
    }
    fn speak_piece(&mut self, body: &str, last: bool) {
        if !self.state.talk || body.trim().is_empty() || !self.enable() {
            return;
        }
        self.queue_speech(body, last, None, None);
    }
    fn queue_speech(&mut self, body: &str, last: bool, cue: Option<&str>, once: Option<&str>) {
        let rate = percent(&self.state.mood["rate"]).clamp(0.95, 1.05) * self.speed;
        let voice = string(&self.state.mood["style"]);
        let mode = once.unwrap_or(&self.voice_mode);
        let expression =
            voice_expression(&self.state.mood, self.state.breaths, self.state.dry_voice);
        let mut msg = json!({"cmd":"speak","text":body,"style":voice,"rate":rate,"tone":self.tone,"mode":mode,"expression":expression,"token":self.state.token,"last":last});
        if let Some(cue) = cue {
            msg["gesture"] = json!(cue);
        }
        self.state.emitting = self.send_audio(msg);
    }
    pub fn play(&mut self, body: &str, recording: &str, explicit: bool) {
        if !explicit && !self.state.talk {
            return;
        }
        if explicit {
            self.state.talk = true;
        }
        self.silence();
        if !self.enable() {
            return;
        }
        if explicit && !recording.is_empty() {
            if studio::NEURAL_CUES.contains(&recording)
                && studio::has_gestures(&self.root)
                && self.engine.is_some()
            {
                self.queue_speech(
                    if body.is_empty() { "Звук" } else { body },
                    true,
                    Some(recording),
                    None,
                );
                if self.state.emitting {
                    self.state.playing = recording.to_owned();
                    return;
                }
            }
            if self.studio_sample(recording) {
                return;
            }
        }
        self.speak_piece(body, true);
    }
    fn studio_sample(&mut self, cue: &str) -> bool {
        let original = if cue == "woo" { "whistle_low" } else { cue };
        if self.sound.preset(&self.root, original, self.state.token) {
            self.state.playing = cue.to_owned();
            true
        } else {
            false
        }
    }
    pub fn push(&mut self, line: Line) {
        if self.page == Page::Islands {
            let who = if line.user { "Ты" } else { "Ши́ро" };
            self.state.race_chat.caption = format!("{who}   ·   {}", line.body);
        }
        let q = &mut self.state.lines;
        if q.len() >= 100 {
            q.pop_front();
        }
        q.push_back(line);
    }
    pub fn respond(&mut self, body: &str, info: &str, wav: &str) {
        if body.trim().is_empty() {
            return;
        }
        self.push(Line {
            body: body.into(),
            info: info.into(),
            recording: String::new(),
            user: false,
        });
        self.play(body, wav, false);
    }
    fn observe(&mut self, msg: Value, action: Option<desktop::Action>) {
        let id = self.state.id;
        let mut target = self.state.target.clone();
        let pix = self.state.pix;
        let expression = &self.state.mood["expression"];
        let settle = expression["check_ms"].as_u64().unwrap_or(25).clamp(16, 90);
        let needle = target.as_ref().is_some_and(desktop::needle_lab);
        let exercise = needle || (target.as_ref().is_some_and(desktop::block_lab) && pix);
        let search_start = needle && msg["start"] == true;
        let selecting = action
            .as_ref()
            .is_some_and(|a| a.op == desktop::NEEDLE_CLICK);
        let shot = self.state.shot.take();
        let progress = &self.state.progress;
        let placed = progress
            .get("placed")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        let retry = progress.get("retry") == Some(&Value::Bool(true));
        let first = if needle { search_start } else { placed == 0 };
        let detailed = self.state.pix && (first || retry || selecting);
        let marks = if self.state.drawings
            && (if needle {
                selecting
            } else {
                self.state.guided || first || retry || !exercise
            }) {
            action
                .as_ref()
                .map(|a| cues::marks(a, self.state.zoom, detailed, retry))
                .unwrap_or_default()
        } else {
            vec![]
        };
        let dwell_ms = if first || retry || !exercise || selecting {
            1650
        } else {
            360
        };
        let stop = self.state.halt.clone();
        self.state.pending = true;
        if let Err(e) = self.desktop.submit(stop, move |stop| {
            let result = (|| {
                stop.check()?;
                if let Some(a) = action {
                    let launch = desktop::launch_op(a.op);
                    let drag = a.op == desktop::DRAG;
                    if needle {
                        let win = target.as_ref().ok_or("Окно поиска отключено.")?;
                        if !desktop::needle_op(a.op) || !pix {
                            return Err("Нет разрешения на поиск по образцу.".into());
                        }
                        if search_start {
                            desktop::foreground_target(win, &stop)?;
                        } else if desktop::foreground()?.ne(win) {
                            return Err("Окно поиска потеряло фокус.".into());
                        }
                    }
                    if !marks.is_empty() {
                        if let Some(s) = shot.as_ref() {
                            cues::display(s, &marks, &stop, dwell_ms, true)?;
                        }
                    }
                    if let Some(verified) = desktop::perform(shot, a, stop.clone())? {
                        return Ok(Some(verified));
                    }
                    if drag || needle {
                        std::thread::sleep(Duration::from_millis(settle));
                        stop.check()?;
                    }
                    for _ in 0..if launch {
                        18
                    } else if drag || needle {
                        0
                    } else {
                        6
                    } {
                        std::thread::sleep(Duration::from_millis(40));
                        stop.check()?;
                    }
                    if launch {
                        target = None;
                    }
                }
                target
                    .map(|win| {
                        if exercise {
                            desktop::inspect_exercise(win, pix, stop)
                        } else {
                            desktop::inspect(win, pix, stop)
                        }
                    })
                    .transpose()
            })();
            Inspected {
                id,
                message: msg,
                result,
            }
        }) {
            self.stop();
            self.state.warning = e;
        }
    }
    pub fn command(&mut self, mut msg: Value) {
        self.state.lessons.abort_voice();
        self.copies.leave();
        self.letters.hide();
        self.feed.close(self.worker.as_ref());
        self.end_series();
        self.silence();
        self.state.id += 1;
        self.state.halt.renew();
        self.state.result = Value::Null;
        self.state.spoken.clear();
        self.state.partial.clear();
        self.state.warning.clear();
        self.state.busy = true;
        self.state.pending = false;
        self.state.status.clear();
        self.state.hint.clear();
        ink::hide();
        self.idea_turn(&mut msg);
        msg["id"] = json!(self.state.id);
        if (msg["cmd"] == "ask" || msg["cmd"] == "lesson_run")
            && self.state.target.is_some() && msg["demo"] != true {
            self.observe(msg, None);
        } else {
            if msg["cmd"] != "choose" {
                self.state.shot = None;
            }
            self.state.busy = self.post(msg);
        }
    }
    pub fn ask(&mut self, q: &str, demo: bool) {
        self.ask_with_race(q, demo, voxel::RaceInput::Typed, None)
    }
    fn ask_with_race(&mut self, q: &str, demo: bool, source: voxel::RaceInput, help: Option<&str>) {
        let q = q.trim();
        if q.is_empty() {
            return;
        }
        if self.state.reader.active() {
            self.reader_input(q, matches!(source, voxel::RaceInput::Speech(_)));
            return;
        }
        if self.state.pending {
            self.stop();
            self.state.warning =
                "Предыдущее действие остановлено. Проверь результат и повтори запрос.".into();
            return;
        }
        let words = q
            .trim_end_matches(['.', '!', '?'])
            .to_lowercase()
            .replace('ё', "е")
            .replace('\u{301}', "")
            .replace([',', '—'], " ");
        let key = words
            .split_whitespace()
            .filter(|s| !matches!(*s, "широ" | "shiro" | "пожалуйста"))
            .collect::<Vec<_>>()
            .join(" ");
        if !demo
            && matches!(
                key.as_str(),
                "открой камеру" | "включи камеру" | "покажи камеру"
            )
        {
            // A phrase can only navigate. Device access needs the camera page button.
            self.navigate(Page::Camera);
            return;
        }
        if !demo && matches!(key.as_str(), "выключи камеру" | "отключи камеру")
        {
            self.stop_camera();
            return;
        }
        if !demo && self.page == Page::Desk && self.feed.guide_phrase(&key) {
            return;
        }
        if !demo
            && self.page == Page::Deskwork
            && self.route_office(q, &key, matches!(source, voxel::RaceInput::Speech(_)))
        {
            return;
        }
        if !demo && self.idea_phrase(&key) {
            return;
        }
        self.state.current = q.into();
        self.push(Line {
            body: q.chars().take(4096).collect(),
            user: true,
            ..Default::default()
        });
        if !demo
            && (voxel::Voxel::bridge_request(q)
                || voxel::Voxel::slalom_request(q)
                || matches!(
                    key.as_str(),
                    "световые острова"
                        | "запусти световые острова"
                        | "поиграй в световые острова"
                        | "открой острова"
                ))
        {
            self.navigate(Page::Islands);
        }
        if !demo && matches!(key.as_str(), "открой задачи" | "покажи задачи" | "перейди к задачам") {
            self.navigate(Page::Deskwork);
            return;
        }
        if !demo
            && matches!(
                key.as_str(),
                "открой закономерности"
                    | "покажи задачи арк"
                    | "открой задачи арк"
                    | "открой арк"
                    | "открой arc"
                    | "открой арк эй джи ай"
            )
        {
            self.navigate(Page::Arc);
            return;
        }
        if matches!(self.page, Page::Chess | Page::Reflex | Page::Islands) && !demo {
            let lower = q.to_lowercase();
            if (lower.starts_with("вернись")
                && !lower.contains("полёт")
                && !lower.contains("полет"))
                || lower == "разговор"
                || lower == "выйди из игры"
            {
                self.navigate(Page::Chat);
                return;
            }
            if self.page == Page::Islands && self.race_dialogue(q, &key, source) {
                return;
            }
            let r = if self.page == Page::Chess {
                self.chess.command(q)
            } else if self.page == Page::Islands {
                self.voxel.command(q)
            } else {
                self.reflex.command(q)
            };
            self.respond(&r, "", "");
            if self.page == Page::Islands {
                self.sync_race();
            }
            return;
        }
        self.state.demo = demo;
        let personal = self.page == Page::Chat
            && !demo
            && self.state.target.is_none()
            && (matches!(source, voxel::RaceInput::Typed) || self.state.answers.spoken);
        let personal_facts = self.page == Page::Chat
            && !demo
            && self.state.target.is_none()
            && (matches!(source, voxel::RaceInput::Typed)
                || (self.state.episode_mic && self.state.mic && !self.state.system));
        let mut msg = json!({"cmd":"ask","text":q,"personal":personal,"personal_facts":personal_facts,"demo":demo,"provider":if self.state.gmail{"gmail"}else{"outlook"}});
        if self.page == Page::Chat
            && matches!(source, voxel::RaceInput::Speech(None))
            && self.state.mic
            && !demo
            && self.state.target.is_none()
            && !self.state.reader.active()
        {
            if personal_facts {
                msg["episode_voice"] = json!(true);
            }
            if let Some(key) = help.filter(|key| {
                (2..=24).contains(&key.len()) && key.bytes().all(|v| v.is_ascii_lowercase())
            }) {
                msg["help_vote"] = json!(key);
            }
        }
        if matches!(source, voxel::RaceInput::Speech(_))
            && self.state.prefill_turn != 0
            && self.state.closed_turn == self.state.prefill_turn
            && self.page == Page::Chat
            && self.state.target.is_none()
            && !demo
        {
            msg["speech_generation"] = json!(self.state.generation);
            msg["speech_turn"] = json!(self.state.prefill_turn);
            self.state.prefill_turn = 0;
        } else {
            self.drop_spoken();
        }
        self.command(msg);
    }
    // Only the F10 edge can grant this series. Generic approval buttons
    // and continuation messages do not share this entry point.
    fn grant_search(&mut self, key: Instant) {
        if self.state.pending
            || self.state.busy
            || self.sound.held()
            || self.state.demo
            || !self.state.pix
            || self.page != Page::Desk
            || self.state.result["status"] != "confirm"
            || self.state.result["route"] != "needle"
        {
            return;
        }
        let (Some(mut plan), Some(win), Some(shot)) = (
            self.state.search.take(),
            self.state.target.as_ref(),
            self.state.shot.as_ref(),
        ) else {
            self.stop();
            return;
        };
        if let Err(e) = plan.grant(key, win, shot) {
            self.stop();
            self.state.warning = e;
            return;
        }
        if self.state.talk && self.state.practice_speak {
            let comment=match string(&plan.progress["kind"]){
                "visual"=>"Проверю рисунки по очереди. Тут у многих совпадает цвет, поэтому сравню и мелкие детали.",
                "phrase"=>"Поищу точное совпадение. Если найду эту фразу, покажу тебе всю строку.",
                _=>"Я буду листать страницы, пока не найду нужное слово."
            };
            self.play(comment, "", false);
        } else {
            self.silence();
        }
        self.run_search(plan, true);
    }

    fn run_search(&mut self, plan: needle::Search, start: bool) {
        let action = plan.action();
        self.state.search = Some(plan);
        self.state.result = Value::Null;
        self.state.busy = true;
        self.state.warning.clear();
        self.state.id += 1;
        self.observe(
            json!({"cmd":"needle_next","id":self.state.id,"start":start}),
            Some(action),
        );
    }

    // Return true if this answer was consumed by a continuation or rejected.
    // Initial previews and terminal messages go through the regular UI path.
    fn review_search(&mut self, v: &Value) -> bool {
        let prior = self.state.search.take();
        let running = prior.is_some();
        if v["route"] != "needle" && !running {
            return false;
        }
        if !running && self.page != Page::Desk {
            self.navigate(Page::Desk);
        }
        let result = (|| {
            if v["route"] != "needle"
                || v["id"].as_u64() != Some(self.state.id)
                || self.page != Page::Desk
                || self.state.demo
                || self.state.series.is_some()
                || self.sound.held()
                || self.state.pending
            {
                return Err("Поиск отменён. Проверь выбранное окно.".to_owned());
            }
            if matches!(string(&v["status"]), "ask" | "blocked") && v["action"].is_null() {
                return Ok(None);
            }
            if !self.state.pix {
                return Err("Нужны снимки выбранного окна.".into());
            }
            let win = self
                .state
                .target
                .as_ref()
                .ok_or("Окно поиска не выбрано.")?;
            let shot = self.state.shot.as_ref().ok_or("Нет свежего снимка.")?;
            needle::Search::review(prior.as_ref(), v, win, shot)
        })();
        match result {
            Err(e) => {
                self.stop();
                self.state.warning = e;
                true
            }
            Ok(Some(plan)) if running => {
                self.run_search(plan, false);
                true
            }
            Ok(plan) => {
                self.state.search = plan;
                false
            }
        }
    }

    fn run_board(&mut self, step: desktop::BoardStep, first: bool) {
        let retry = step.retry;
        let start = first && step.left == step.total;
        let guided = self.state.drawings && (start || retry);
        if retry {
            self.state.hint = format!(
                "Деталь вернулась. Повторю тот же перенос за {} мс.",
                step.action.gesture_ms
            );
        } else if start {
            self.state.hint = if guided {
                "Начну с отмеченной детали."
            } else {
                "Сверяю результат после каждого хода."
            }
            .into();
        } else if step.repaired {
            self.state.hint = "Повтор принят. Продолжаю в новом темпе.".into();
        }
        if self.state.talk && self.state.practice_speak {
            if retry && self.sound.queued() == 0 && !self.state.emitting {
                self.play(
                    "Ой, эта деталь вернулась на место. Попробую подержать её чуть дольше.",
                    "",
                    false,
                );
            } else if start {
                let n = step.total;
                let line = match step.kind.as_str() {
                    "cards" => format!("На поле {n} карточек. Сейчас разложу их по порядку."),
                    "jigsaw" => format!("Тут {n} деталей, а целой картинки нет. Я посмотрю, где у них сходятся края."),
                    _ if guided => format!("Вижу {n} деталей. Смотри, я сейчас покажу, куда поставлю первую."),
                    _ => format!("Давай я соберу эту картинку. Мне осталось поставить {n} деталей."),
                };
                self.play(&line, "", false);
            }
        }
        let action = step.action.clone();
        self.state.series = Some(step);
        self.dispatch_step(action, "board_next");
    }

    // Only an inspected, completed operation may receive feedback, and the
    // matching receipt is consumed before deciding the duration of the next.
    fn review_board(&mut self, v: &Value) -> bool {
        let Some(prior) = self.state.series.take() else {
            return false;
        };
        if self.page != Page::Desk || self.sound.held() {
            self.stop();
            return true;
        }
        let reply = match board_transition(&self.state, &mut self.motor, v, Some(&prior)) {
            Ok(reply) => reply,
            Err(e) => {
                self.stop();
                self.state.warning = e;
                return true;
            }
        };
        if let desktop::BoardReply::Next(step) = reply {
            self.state.progress = v["board"].clone();
            self.run_board(step, false);
            return true;
        }
        if matches!(reply, desktop::BoardReply::Complete)
            && matches!(prior.kind.as_str(), "puzzle" | "jigsaw" | "mosaic")
        {
            // Count one verified finished puzzle, never the individual gestures.
            self.idea_outcome("mosaic", true);
        }
        self.state.progress = Value::Null;
        self.state.hint = if prior.repaired && matches!(reply, desktop::BoardReply::Complete) {
            "Успешно исправила один перенос.".into()
        } else {
            String::new()
        };
        false
    }

    pub fn approve(&mut self) {
        if matches!(self.page, Page::Camera | Page::Deskwork)
            || self.state.search.is_some()
            || self.state.series.is_some()
            || self.state.result["route"] == "needle"
            || self.state.pending
            || self.state.busy
            || self.sound.held()
            || self.state.result["status"] != "confirm"
            || self.state.demo
            || self.state.halt.stopped()
        {
            return;
        }
        if self.state.result["route"] == "board" {
            if self.page != Page::Desk {
                return;
            }
            match board_transition(&self.state, &mut self.motor, &self.state.result, None) {
                Ok(desktop::BoardReply::Next(step)) => {
                    self.state.progress = self.state.result["board"].clone();
                    self.run_board(step, true);
                }
                _ => {
                    self.stop();
                    self.state.warning =
                        "Не удалось подтвердить план переносов. Запроси его заново.".into();
                }
            }
            return;
        }
        let Ok(action) =
            serde_json::from_value::<desktop::Action>(self.state.result["action"].clone())
        else {
            return;
        };
        if desktop::needle_op(action.op)
            || action.op == desktop::DRAG
            || self.state.target.as_ref().is_some_and(desktop::needle_lab)
        {
            self.stop();
            return;
        }
        self.silence();
        if desktop::launch_op(action.op) {
            self.state.target = None;
            self.state.pix = false;
        }
        self.dispatch_step(action, "advance");
    }

    fn dispatch_step(&mut self, action: desktop::Action, next: &str) {
        self.state.warning.clear();
        self.state.result = Value::Null;
        self.state.busy = true;
        self.state.id += 1;
        self.observe(json!({"cmd":next,"id":self.state.id}), Some(action));
    }
    fn inspected(&mut self, mut m: Inspected) {
        if m.id != self.state.id || !self.state.pending || self.state.halt.stopped() {
            return;
        }
        self.state.pending = false;
        match m.result {
            Err(e)
                if e == desktop::CHANGED
                    && m.message["cmd"] == "advance"
                    && self.state.target.is_some() =>
            {
                // No input was dispatched. Discard the receipt and ground the
                // pending step again. A new F10 is always required.
                self.state.warning = e;
                self.state.result = Value::Null;
                self.state.id += 1;
                self.observe(json!({"cmd":"ask","id":self.state.id,"text":"Продолжи","provider":if self.state.gmail{"gmail"}else{"outlook"}}),None);
            }
            Err(e) => {
                self.stop();
                self.state.warning = e;
                self.state.target = None;
                self.state.pix = false;
            }
            Ok(shot) => {
                m.message["screen"] = json!(&shot);
                if let Some(s) = &shot {
                    if let Some(proof) = s.editor.as_ref().and_then(|e| e.verified) {
                        // Never transmit edit contents, selection or the native fingerprint.
                        m.message["screen"]["editor_checked"] = json!(proof);
                        self.state.target = Some(s.win.clone());
                    }
                }
                self.state.shot = shot;
                self.state.busy = self.post(m.message);
                if !self.state.busy && (self.state.search.is_some() || self.state.series.is_some())
                {
                    self.stop();
                    self.state.warning = "Движок недоступен. Серия остановлена.".into();
                }
            }
        }
    }
    pub fn attach(&mut self) {
        if self.state.reader.active() {
            return;
        }
        self.copies.leave();
        self.letters.hide();
        let replacing_stream = self.feed.open;
        self.feed.reselect(self.worker.as_ref());
        if replacing_stream {
            self.state.pix = false;
        }
        if self.state.search.is_some() {
            self.stop();
        }
        let w = desktop::foreground();
        match w {
            Ok(t) => {
                if self.state.busy || self.state.result["status"] == "confirm" {
                    self.stop();
                }
                self.state.shot = None;
                self.state.result = Value::Null;
                let needle = desktop::needle_lab(&t);
                if self.state.target.as_ref() != Some(&t) && (needle || self.state.target.is_some())
                {
                    self.state.pix = false;
                }
                if needle {
                    self.state.demo = false;
                    self.navigate(Page::Desk);
                }
                self.feed.selected_after_f8(&t);
                self.state.target = Some(t);
                self.state.warning.clear();
                self.state.status = if needle {
                    "Окно подключено. Для поиска разреши снимки и выбери «Найди по образцу»."
                } else {
                    "Окно подключено"
                }
                .into();
                #[cfg(debug_assertions)]
                if self.page == Page::Desk && !self.state.page_cmd.is_empty() {
                    self.state.text = std::mem::take(&mut self.state.page_cmd);
                }
            }
            Err(e) => {
                if replacing_stream {
                    self.state.target = None;
                    self.state.shot = None;
                    self.state.pix = false;
                }
                self.state.warning = e;
            }
        }
    }
    pub(crate) fn audio_event(&mut self, event: Value) {
        let typ = string(&event["event"]);
        if typ == "familiar" {
            if event["generation"].as_u64() == Some(self.sound.generation.load(Acquire)) {
                self.familiar_event(&event);
            }
            return;
        }
        if let Some(n) = event["generation"].as_u64() {
            if n == 0 || n != self.sound.generation.load(Acquire) {
                return;
            }
        }
        if typ == "race_brake" {
            // A speculative endpoint can only stop one current Beacon run.
            // No global stop, playback cancellation, input injection or text.
            let race = event["race"].as_u64().unwrap_or(0);
            let turn = event["id"].as_u64().unwrap_or(0);
            if self.state.mic
                && event["generation"].as_u64() == Some(self.state.generation)
                && turn > self.state.closed_turn
                && turn == self.state.listening_turn
                && race & (1 << 52) != 0
                && race == self.state.race_chat.listening_session
                && race == self.state.race_chat.session_sent
                && race == self.isolated_run()
            {
                self.sound.simulation_stop.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                #[cfg(test)]
                {
                    self.state.race_chat.early_stop_count += 1;
                }
            }
            return;
        }
        if let Some(token) = event["token"].as_u64() {
            if token != self.state.token {
                return;
            }
        }
        if matches!(typ, "voicing" | "keyword" | "partial" | "heard" | "dictated" | "pointed") {
            if !self.state.mic || !event["generation"].is_u64() {
                return;
            }
            self.idea_touch();
        }
        let id = event["id"].as_u64().unwrap_or(0);
        let body = string(&event["text"]);
        if matches!(
            typ,
            "voicing" | "partial" | "heard" | "ended" | "incomplete" | "keyword" | "dictated" | "pointed"
        ) {
            let missed = id == 0
                || id <= self.state.closed_turn
                || (if typ == "voicing" {
                    id <= self.state.listening_turn
                } else {
                    id != self.state.listening_turn
                });
            if missed {
                // VAD иногда открывает вторую часть команды раньше, чем
                // декодер закончил первую. Допускается только текстовый
                // префикс учебного плана. Старое событие не исполняется.
                if typ == "heard"
                    && self.page == Page::Deskwork
                    && id > self.state.closed_turn
                    && id.checked_add(1) == Some(self.state.listening_turn)
                {
                    self.work.office_late_prefix(id, body);
                }
                if id != self.state.listening_turn || id <= self.state.closed_turn {
                    self.sound.release(id);
                }
                return;
            }
        }
        // Retain ownership across a window switch or a delayed ASR result.
        // A pointed result can never populate a general text or action event.
        let pointer = self.state.pointer_turn.filter(|(g, serial, _)|
            *g == self.state.generation && *serial == id);
        if typ == "pointed" {
            self.sound.release(id);
            self.state.closed_turn = id;
            self.state.partial.clear();
            self.drop_spoken();
            if self.page == Page::Desk && self.state.input_ready && !self.state.system
                && !self.state.pending && !self.state.busy && !self.state.halt.stopped()
            {
                if let Some((g, _, stream)) = pointer {
                    if self.state.pointer_bridge == Some((g, stream)) {
                        self.feed.end_spoken(stream, &event);
                    }
                }
            }
            return;
        }
        if pointer.is_some() || self.feed.spoken_stream().is_some() {
            match typ {
                "keyword" | "partial" => return,
                "heard" | "ended" | "incomplete" | "dictated" => {
                    self.sound.release(id);
                    self.state.closed_turn = id;
                    self.state.partial.clear();
                    self.drop_spoken();
                    return;
                }
                _ => {}
            }
        }
        // Private forms own a turn even when the editor was closed between VAD
        // and the final result. Never forward a rejected turn to the planner.
        if typ=="dictated" {
            self.sound.release(id);
            self.state.closed_turn=id;
            self.state.partial.clear();
            self.drop_spoken();
            let ok=self.page==Page::Notes && self.state.input_ready && !self.state.system
                && !self.state.pending && !self.state.busy && !self.state.halt.stopped();
            self.state.lessons.voice_result(&event,ok,&self.state.notes);
            return;
        }
        if self.state.lessons.muted(self.state.generation,id) ||
            (self.page==Page::Notes && self.state.lessons.private_entry()) {
            match typ {
                "keyword"|"partial" => return,
                "heard"|"ended"|"incomplete" => {
                    self.sound.release(id);
                    self.state.closed_turn=id;
                    self.state.partial.clear();
                    self.state.lessons.abort_voice();
                    self.drop_spoken();
                    return;
                }
                _=>{}
            }
        }
        match typ {
            "ready" => {
                if let Some(w) = self.engine.as_ref() {
                    match self.devices.listen(
                        &self.sound,
                        w.sender.clone(),
                        self.state.mic,
                        self.state.system,
                    ) {
                        Ok(()) => self.state.input_ready = true,
                        Err(e) => {
                            self.state.mic = false;
                            self.state.system = false;
                            self.listening();
                            self.state.warning = format!("Ошибка записи. {e}");
                        }
                    }
                }
            }
            "voicing" => {
                self.drop_spoken();
                if self.state.pending {
                    self.stop();
                }
                self.state.listening_turn = id;
                self.state.reader.begin_draft_turn(self.state.generation, id);
                self.state.pointer_turn = self.feed.start_spoken()
                    .map(|stream| (self.state.generation, id, stream));
                if self.page==Page::Notes {self.state.lessons.start_voice(self.state.generation,id);}
                self.state.race_chat.listening_session = self.isolated_run();
                if self.page == Page::Deskwork {
                    self.work
                        .office_voice_start(id, self.sound.generation.load(Acquire));
                }
                self.state.partial = "Слушаю…".into();
            }
            "keyword" => {
                // Одноразовая диктовка остаётся внутри формы до финала.
                // Короткая акустическая догадка тоже не попадает в чат.
                if self
                    .work
                    .private_folder_turn(id, self.sound.generation.load(Acquire))
                {
                    return;
                }
                // A short acoustic hypothesis is only a caption. Never let it
                // replace streaming ASR, issue commands or cancel a response.
                const HINTS: [&str; 13] = [
                    "",
                    "",
                    "нет",
                    "да",
                    "вверх",
                    "вниз",
                    "назад",
                    "вперед",
                    "налево",
                    "направо",
                    "включи",
                    "выключи",
                    "иди",
                ];
                let code = event["code"].as_u64().unwrap_or(0);
                if self.state.partial == "Слушаю…"
                    && id != 0
                    && id == self.state.listening_turn
                    && (2..13).contains(&code)
                    && event["word"] == HINTS[code as usize]
                    && event["confidence"]
                        .as_f64()
                        .is_some_and(|p| (0.92..=1.0).contains(&p))
                {
                    self.state.partial =
                        format!("«{}»?", HINTS[code as usize].replace("вперед", "вперёд"));
                }
            }
            "stop" => {
                self.emergency_stop();
                self.sound.release(id);
            }
            "partial" => {
                if !body.is_empty() {
                    if self
                        .work
                        .private_folder_turn(id, self.sound.generation.load(Acquire))
                    {
                        // Пока ожидается итог, название не требуется чату, истории
                        // или спекулятивному ответу даже после закрытия панели.
                        return;
                    }
                    if self.state.race_chat.listening_session != self.isolated_run() {
                        return;
                    }
                    if self.page == Page::Deskwork {
                        self.work.office_partial(id, body);
                    }
                    if self.state.busy || self.state.emitting || self.sound.queued() > 0 {
                        let race = self.isolated_run();
                        if self.page == Page::Chat
                            && self.state.target.is_none()
                            && ((self.state.episode_mic && self.state.result["source"] == "episode")
                                || (self.state.result["source"] == "dialogue"
                                    && self.state.result["route"] == "chat"
                                    && !self.state.reader.active()
                                    && !self.state.demo
                                    && self.state.series.is_none()
                                    && self.state.search.is_none()))
                            && self.state.result["status"] == "done"
                            && !self.state.busy
                            && !self.state.pending
                            && race == 0
                        {
                            // The reply is already committed. Let a new spoken turn
                            // silence it before interpreting a correction or follow-up.
                            // F9 and an explicit stop still cancel all context.
                            self.silence();
                        } else if (self.state.reader.choosing() || self.state.reader.retains_draft())
                            && !self.state.busy && !self.state.pending {
                            // Keep the displayed choice or verified draft during
                            // an interruption. Explicit cancellation still clears it.
                            self.silence();
                        } else if race != 0 && self.state.race_chat.listening_session == race {
                            self.interrupt_race_voice();
                        } else if !self.state.busy
                            && !self.state.pending
                            && self.state.guide_voice.is_some_and(|(voice, stream)| {
                                voice == self.state.token
                                    && self.feed.guide_stream() == Some(stream)
                            })
                        {
                            // Interruption of a direction is local to this audio
                            // turn. Preserve the consented read-only stream.
                            self.silence();
                        } else {
                            // Interrupt an ordinary response while retaining the new mic turn.
                            let closed = self.state.closed_turn;
                            self.stop();
                            self.state.listening_turn = id;
                            self.state.closed_turn = closed;
                        }
                    }
                    self.state.partial = body.to_owned();
                    self.precompute_spoken(id, body);
                }
            }
            "heard" => {
                self.sound.release(id);
                self.state.closed_turn = id;
                self.state.partial.clear();
                if self.work.finish_folder_input(
                    id,
                    self.sound.generation.load(Acquire),
                    body,
                    &event["row_vote"],
                    self.page == Page::Deskwork && self.state.mic && self.state.input_ready,
                ) {
                    self.drop_spoken();
                    return;
                }
                let here = self.isolated_run();
                let origin = self.state.race_chat.listening_session;
                if origin != 0 && here == 0 && event["race"] == origin {
                    self.race_after_finish(origin, body, event["race_vote"].as_u64());
                    return;
                }
                if origin != here || event["race"].as_u64().is_some_and(|r| r != here || r == 0) {
                    return;
                }
                let vote = if here != 0 && event["race"] == here {
                    event["race_vote"].as_u64()
                } else {
                    None
                };
                #[cfg(test)]
                self.state.race_chat.heard.push((body.to_owned(), vote));
                if here == 0 && !body.is_empty()
                    && event["draft_cue"].as_str().is_some_and(|cue| self.draft_cue(id, cue)) {
                    self.drop_spoken();
                    return;
                }
                if let Some(prefix) = event["prior_clause"].as_str().filter(|p| {
                    self.page == Page::Chat && self.state.mic && self.state.target.is_none()
                        && !self.state.reader.active() && !self.state.pending && here == 0
                        && !p.is_empty() && p.chars().count() <= 168
                        && !body.is_empty() && body.chars().count() <= 168
                }) {
                    // The earlier clause is only a read-only chat cue. Never
                    // feed joined speech to a game, action, dictation or tool.
                    self.drop_spoken();
                    let joined = format!("{prefix}. {body}");
                    self.state.current = joined.clone();
                    self.push(Line {
                        body: joined,
                        user: true,
                        ..Default::default()
                    });
                    self.command(json!({"cmd":"ask","text":body,"prior_clause":prefix,"personal":false,"personal_facts":false}));
                } else if !body.is_empty() {
                    self.ask_with_race(
                        body,
                        false,
                        voxel::RaceInput::Speech(vote),
                        event["help_vote"].as_str(),
                    );
                    if self.state.reader.active() {
                        self.state.reader.receive_scores(event["file_scores"].as_str());
                    }
                }
                self.drop_spoken();
            }
            "ended" | "incomplete" => {
                self.drop_spoken();
                self.work.finish_dictation();
                self.sound.release(id);
                self.state.closed_turn = id;
                self.state.partial.clear();
            }
            "finished" => self.state.emitting = false,
            "sound" => {
                if !matches!(
                    (string(&event["source"]), self.state.mic, self.state.system),
                    ("mic", true, _) | ("desktop", _, true)
                ) {
                    return;
                }
                if event["silent"] != true && percent(&event["confidence"]) >= 0.20 {
                    self.idea_touch();
                }
                let label = string(&event["label"]);
                if !label.is_empty() && event["silent"] != true {
                    let src = if event["source"] == "mic" {
                        "Микрофон"
                    } else {
                        "Windows"
                    };
                    let line = format!(
                        "{src}   ·   {label}   ·   {:.0}%",
                        100. * percent(&event["confidence"])
                    );
                    let list = &mut self.state.events;
                    if list.front() != Some(&line) {
                        list.push_front(line);
                        list.truncate(6);
                    }
                }
                self.post(json!({"cmd":"ambient","sound":event}));
            }
            "overrun" => {
                // Старый процесс мог не указывать номер реплики. У нового
                // он относится к оборванной записи, до сброса счётчика.
                if id != 0 && (id < self.state.listening_turn || id <= self.state.closed_turn) {
                    return;
                }
                self.familiar_control("stop");
                self.state.lessons.abort_voice();
                self.work.finish_dictation();
                self.drop_spoken();
                self.state.warning = "Перегрузка записи. Пропущен фрагмент.".into();
                self.sound.release(id);
                self.sound.release(self.state.listening_turn);
                self.state.closed_turn = self.state.closed_turn.max(self.state.listening_turn).max(id);
                self.state.partial.clear();
            }
            "exit" => {
                self.engine = None;
                self.state.familiar = Default::default();
                self.state.talk = false;
                self.state.mic = false;
                self.state.system = false;
                self.sound.set_input(0);
                self.devices.stop_input();
                self.state.warning = "Звуковой процесс остановлен.".into();
            }
            "error" => {
                let cue = self.state.playing.clone();
                let fallback = self.state.emitting
                    && event["part"] == "speech"
                    && event["token"].as_u64() == Some(self.state.token)
                    && studio::NEURAL_CUES.contains(&cue.as_str());
                self.state.emitting = false;
                if fallback {
                    self.silence();
                    if self.studio_sample(&cue) {
                        self.state.warning =
                            "Синтез реакции недоступен. Включила студийную запись.".to_owned();
                        return;
                    }
                }
                self.state.warning = format!(
                    "Ошибка обработки звука. {} · {}",
                    string(&event["part"]),
                    string(&event["reason"])
                );
            }
            _ => {}
        }
    }

    pub(crate) fn message(&mut self, v: Value) {
        if v["event"] == "deskwork" {
            self.work.receive(&v);
            return;
        }
        if v["event"] == "camera" {
            if watch::Watch::tagged(&v) {
                self.feed.receive(&v, self.worker.as_ref());
            } else {
                self.camera.receive(&v);
            }
            return;
        }
        if v["event"] == "initiative" {
            self.idea_message(&v);
            return;
        }
        if v["id"].as_u64().is_some_and(|n| n != self.state.id) {
            return;
        }
        if v["mood"].is_object() {
            if let Some(serial) = v["feedback_id"].as_u64() {
                if !self.note_feedback(serial) {
                    return;
                }
            }
            self.state.mood = v["mood"].clone();
        }
        let body = string(&v["text"]);
        if matches!(string(&v["event"]), "error" | "exit")
            && (self.state.search.is_some()
                || self.state.series.is_some()
                || (self.state.target.as_ref().is_some_and(desktop::needle_lab)
                    && !self.state.demo))
        {
            // A worker failure must also revoke an in-flight native operation.
            self.silence();
            self.invalidate();
        }
        match string(&v["event"]) {
            "agenda" => self.agenda_reply(&v),
            "excerpt" => {
                if self.state.reader.active() && v["id"].as_u64() == Some(self.state.id) {
                    self.state.busy = false;
                    self.state.reader.receive_at(body, v["error"] == true, v["start"].as_u64());
                    if v["needs_review"] == true {
                        self.state.reader.require_review(true);
                    }
                    self.state.reader.receive_name(v["selected"].as_str(), v["adjusted"] == true);
                    self.state.reader.offer_choices(v["choices"].as_array());
                    if let Some(answer) = self.state.reader.reply_once() {
                        if self.file_voice_ready() && !self.sound.held() && self.state.partial.is_empty() {
                            self.play(&answer, "", false);
                        }
                    }
                }
            }
            "ready" => {
                self.state.ready = true;
                self.idea_state();
                if self.page == Page::Notes {
                    self.notes();
                }
                if !self.state.page_cmd.is_empty() && self.page != Page::Desk {
                    let q = std::mem::take(&mut self.state.page_cmd);
                    self.ask(&q, self.page == Page::Desk);
                }
            }
            "exit" => {
                self.state.reader.receive("Движок не отвечает.", true);
                self.stop_camera();
                self.work
                    .failed("Локальный движок остановился. Открой папку сеанса после перезапуска.");
                self.contacts.failed();
                self.arc.failed();
                self.end_series();
                self.worker = None;
                self.state.ideas = Default::default();
                self.state.busy = false;
                self.state.ready = false;
                self.state.warning =
                    "Локальный движок остановился. Проверь комплект файлов.".into();
            }
            "error" => {
                self.state.reader.receive("Ошибка объяснения.", true);
                self.contacts.failed();
                self.arc.failed();
                self.end_series();
                self.state.busy = false;
                self.state.warning = body.into();
            }
            "stream" => {
                self.state.status = body.into();
            }
            "speech" => {
                self.speak_piece(body, v["last"] == true);
                self.state.spoken.push_str(body);
            }
            "notes" if self.page == Page::Notes => self.state.notes = v,
            "people" => self.contacts.receive(&v["result"]),
            "arc" => self.arc.receive(&v["result"]),
            "watch" => {
                self.state.listening_for = body.into();
            }
            "alert" => {
                if v["stop"] == true {
                    self.stop();
                }
                self.state.listening_for.clear();
                self.respond(body, "Звук", "");
            }
            "answer" => {
                if self.state.race_chat.comment == Some(self.state.id) {
                    self.state.race_chat.comment = None;
                    if !matches!(string(&v["route"]), "chat" | "sound")
                        || v.get("action").is_some()
                        || self.page != Page::Islands
                    {
                        self.state.busy = false;
                        self.silence();
                        return;
                    }
                }
                self.state.busy = false;
                self.state.status.clear();
                if self.page == Page::Notes && v["lesson_template"].is_array() {
                    if let Some(steps) = self.state.lessons.receive(self.state.id, &v) {
                        self.state.sequence = steps;
                    }
                }
                let info = string(&v["info"]);
                let cue = string(&v["recording"]);
                let route = string(&v["route"]);
                let current = self.state.current.clone();
                if self.review_search(&v) {
                    return;
                }
                if self.review_board(&v) {
                    return;
                }
                if route == "board" && self.page != Page::Desk {
                    self.navigate(Page::Desk);
                }
                match route {
                    "chess" | "play" => {
                        let r = if route == "chess" {
                            self.navigate(Page::Chess);
                            self.chess.command(&current)
                        } else {
                            self.navigate(Page::Reflex);
                            self.reflex.command(&current)
                        };
                        self.respond(&r, info, "");
                    }
                    "stop" => {
                        self.emergency_stop();
                        self.push(Line {
                            body: body.into(),
                            ..Default::default()
                        });
                    }
                    _ => {
                        if !body.is_empty() {
                            self.push(Line {
                                body: body.into(),
                                user: false,
                                info: info.into(),
                                recording: if v["voice_only"] == true {
                                    cue.into()
                                } else {
                                    String::new()
                                },
                            });
                            if self.state.spoken.is_empty() && v["silent"] != true {
                                if matches!(route, "needle" | "board") {
                                    // Never cut an utterance at the next frame or the final drop.
                                    if self.state.practice_speak && v["status"] != "confirm" {
                                        if self.sound.queued() == 0 && !self.state.emitting {
                                            self.play(body, "", false);
                                        } else if v["status"] == "done" && self.state.talk {
                                            self.speak_piece(body, true);
                                        }
                                    }
                                } else if let Some(mode) = read_aloud_mode(&v) {
                                    // Neither the studio selection nor the preference to
                                    // speak subsequent replies changes with this request.
                                    self.silence();
                                    if self.enable() {
                                        self.queue_speech(body, true, None, Some(mode));
                                    }
                                } else if v["voice_only"] == true {
                                    self.play(body, cue, true);
                                } else {
                                    self.play(spoken_guide(&v, body), cue, false);
                                }
                            }
                        }
                        if v["status"] == "confirm"
                            || v["status"] == "choose"
                            || v["forget"].is_number()
                            || v["demo"].is_object()
                        {
                            if self.page != Page::Desk {
                                self.navigate(Page::Chat);
                            }
                        }
                        if route == "memory" && v["saved_reply"].is_number() {
                            self.state.answers.reset();
                        }
                        if matches!(route, "learn" | "memory") {
                            self.notes();
                        }
                        if self.page == Page::Voice && route != "voice" {
                            self.navigate(Page::Chat);
                        }
                        if v["status"] != "confirm" && v["status"] != "choose" {
                            self.state.shot = None;
                        }
                        self.state.result = v;
                    }
                }
            }
            _ => {}
        }
    }
    pub fn tick(&mut self) {
        if self
            .state
            .search
            .as_ref()
            .is_some_and(needle::Search::expired)
        {
            self.stop();
            self.state.warning = "Истекло время поиска. Запроси его заново.".into();
        }
        if self.state.halt.stopped() {
            while self.shortcuts.try_recv().is_ok() {}
            self.emergency_stop();
        }
        while let Ok((i, pressed)) = self.shortcuts.try_recv() {
            match i {
                0 => self.attach(),
                1 => self.emergency_stop(),
                _ if self.feed.open => self.feed.approve(pressed, self.worker.as_ref()),
                _ if self.state.search.is_some() => self.grant_search(pressed),
                _ => self.approve(),
            }
        }
        if self
            .sound
            .device_error
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            self.state.system = false;
            self.state.mic = false;
            self.state.talk = false;
            self.silence();
            self.devices.mute();
            self.listening();
            self.state.warning =
                "Устройство отключено. Проверь настройки звука и включи его снова.".into();
        }
        if self
            .sound
            .overflow
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            self.silence();
            self.state.pointer_bridge = None;
            if self.state.mic && self.work.awaiting_dictation() {
                // В очереди ещё могут быть начало и конец одной реплики.
                // Отменяем её целиком, иначе после снятия режима диктовки
                // готовая расшифровка может попасть в обычный чат.
                self.listening();
                self.state.warning = if self.state.mic {
                    "Потеряна часть записи. Включи диктовку заново."
                } else {
                    "Запись прервалась. Включи микрофон и повтори диктовку."
                }.into();
            } else {
                let signal_nonce = self.state.familiar.reconfigure(self.sound.generation.load(Acquire));
                self.send_audio(json!({"cmd":"input_reset","signal_nonce":signal_nonce}));
                self.state.warning = "Звуковой буфер переполнен. Прервала воспроизведение.".into();
            }
        }
        while let Some(x) = self.engine.as_ref().and_then(|w| w.rx.try_recv().ok()) {
            self.audio_event(x);
        }
        while let Some(x) = self.worker.as_ref().and_then(|w| w.rx.try_recv().ok()) {
            self.message(x);
        }
        loop {
            match self.desktop.poll() {
                Ok(x) => self.inspected(x),
                Err(mpsc::TryRecvError::Disconnected) if self.state.pending => {
                    self.stop();
                    self.state.warning = "Поток управления окном остановлен.".into();
                    break;
                }
                Err(_) => break,
            }
        }
    }
}

// One checked transition. In particular, never predict a retry before the
// just-completed slip has raised the safety floor for this exercise.
fn board_transition(
    state: &State,
    motor: &mut motor::Motor,
    v: &Value,
    prior: Option<&desktop::BoardStep>,
) -> Result<desktop::BoardReply, String> {
    use desktop::BoardReply;
    if state.demo || !state.pix || state.pending || state.search.is_some() {
        return Err("Серия остановлена. Проверь окно и разрешение на снимки.".into());
    }
    let win = state.target.as_ref().ok_or("Окно упражнения не выбрано.")?;
    let shot = state.shot.as_ref().ok_or("Нет свежего снимка поля.")?;
    let mut result = desktop::board_reply(state.id, win, shot, v, prior)?;
    state.halt.check()?;
    if let Some(last) = prior {
        let accepted = match &result {
            BoardReply::Next(step) => !step.retry,
            BoardReply::Complete => true,
            BoardReply::Uncertain => return Ok(result),
        };
        motor.feedback(&last.kind, last.distance, last.action.gesture_ms, accepted);
    }
    if let BoardReply::Next(step) = &mut result {
        step.action.gesture_ms = motor.predict(&step.kind, step.distance, state.practice_fast);
    }
    Ok(result)
}

#[test]
fn guide_only_reads_variants_for_verified_help() {
    let mut reply = json!({"route":"chat", "source":"guide", "voice_text":"Поиск по дате"});
    let text = "before:2025/01/01";
    assert_eq!(spoken_guide(&reply, text), "Поиск по дате");
    reply["route"] = json!("action");
    assert_eq!(spoken_guide(&reply, text), text);
    reply["route"] = json!("chat");
    reply["source"] = json!("taught");
    assert_eq!(spoken_guide(&reply, text), text);
    reply["source"] = json!("guide");
    for value in [json!(false), json!(" "), json!("э".repeat(351))] {
        reply["voice_text"] = value;
        assert_eq!(spoken_guide(&reply, text), text);
    }
}

#[cfg(test)]
#[test]
fn explicit_read_aloud_is_one_turn_only() {
    for mode in ["angry", "elated"] {
        let v = json!({"route":"voice", "voice_only":true, "read_aloud":mode});
        assert_eq!(read_aloud_mode(&v), Some(mode));
    }
    for v in [
        json!({"route":"chat","voice_only":true,"read_aloud":"angry"}),
        json!({"route":"voice","read_aloud":"angry"}),
        json!({"route":"voice","voice_only":true,"read_aloud":"other"}),
        json!({"route":"voice","voice_only":true,"recording":"tut"}),
        Value::Null,
    ] {
        assert_eq!(read_aloud_mode(&v), None);
    }
}

#[test]
fn breath_is_opt_in_and_preserves_other_controls() {
    let mood = json!({"expression":{"tone":0.1,"check_ms":37,"breath":true}});
    assert_eq!(
        voice_expression(&mood, false, false),
        json!({"tone":0.1,"check_ms":37})
    );
    assert_eq!(voice_expression(&mood, true, false), mood["expression"]);
    assert!(voice_expression(&Value::Null, false, false).is_null());
    assert_eq!(
        voice_expression(&Value::Null, true, false),
        json!({"breath":true})
    );
    assert_eq!(
        voice_expression(&json!({"expression": "invalid"}), true, false),
        json!({"breath":true})
    );
    let suggestion = json!({"expression":{"tone":0.2,"tint":false}});
    assert_eq!(
        voice_expression(&suggestion, true, true),
        json!({"tone":0.2,"breath":true,"tint":false})
    );
    assert_eq!(
        voice_expression(&suggestion, false, false),
        json!({"tone":0.2})
    );
    assert_eq!(suggestion["expression"]["tint"], false);
}

#[cfg(test)]
#[path = "../tests/motor/bridge.rs"]
mod motor_tests;

#[cfg(test)]
mod initiative_events {
    use super::*;
    use crate::pages::layout_tests::fixture;

    #[test]
    fn system_input_cannot_issue_a_spoken_request() {
        let (_, mut app) = fixture(Page::Chat);
        app.state.system = true;
        app.state.mic = false;
        app.sound.set_input(1);
        app.audio_event(json!({"event":"heard","text":"Открой браузер","generation":1}));
        app.audio_event(json!({"event":"heard","text":"Ты что думаешь?"}));
        assert!(app.state.current.is_empty() && app.state.lines.is_empty());
        assert_eq!(app.state.id, 0);
        assert!(!app.state.busy && !app.state.pending && !app.state.mic);
    }

    #[test]
    fn speaker_context_stays_in_the_chat_window() {
        let (_, mut app) = fixture(Page::Chat);
        app.state.mic = true;
        app.sound.set_input(3);
        let first = "Я сейчас в проводнике";
        let last = "Какие кнопки нажать";
        app.audio_event(json!({"event":"voicing","id":7,"generation":3}));
        app.audio_event(json!({"event":"heard","id":7,"generation":3,"text":last, "prior_clause":first}));
        assert_eq!(app.state.current, format!("{first}. {last}"));
        let turns = app.state.lines.len();
        app.audio_event(json!({"event":"heard","id":7,"generation":3,"text":last, "prior_clause":first}));
        assert_eq!(app.state.lines.len(), turns);
        assert!(!app.state.pending);
        assert!(app.page == Page::Chat);
    }

    #[test]
    fn quick_words_are_provisional_for_one_mic_turn_only() {
        let (_, mut app) = fixture(Page::Chat);
        app.state.mic = true;
        app.sound.set_input(3);
        let hint = json!({"event":"keyword","id":22,"generation":3,
            "code":7,"word":"вперед","confidence":0.923,"text":"Открой браузер"});
        app.audio_event(hint.clone());
        assert!(app.state.partial.is_empty());
        app.audio_event(json!({"event":"voicing","id":22,"generation":3}));
        for (key, val) in [
            ("generation", json!(2)),
            ("generation", Value::Null),
            ("id", json!(21)),
            ("word", json!("включи")),
            ("confidence", json!(0.9199)),
            ("code", json!(44)),
        ] {
            let mut other = hint.clone();
            other[key] = val;
            app.audio_event(other);
            assert_eq!(app.state.partial, "Слушаю…");
        }
        app.state.mic = false;
        app.audio_event(hint.clone());
        assert_eq!(app.state.partial, "Слушаю…");
        app.state.mic = true;
        app.state.busy = true;
        app.audio_event(hint.clone());
        assert_eq!(app.state.partial, "«вперёд»?");
        assert!(app.state.busy && app.state.current.is_empty() && app.state.lines.is_empty());
        assert_eq!(app.state.id, 0);
        app.state.busy = false;
        app.audio_event(json!({"event":"partial","id":22,"generation":3,"text":"вперёд не надо"}));
        app.audio_event(hint.clone());
        assert_eq!(app.state.partial, "вперёд не надо");
        app.audio_event(json!({"event":"ended","id":22,"generation":3}));
        app.audio_event(hint);
        assert!(app.state.partial.is_empty() && app.state.lines.is_empty());
    }

    #[test]
    fn initiative_events_do_not_enter_the_action_or_mood_dispatcher() {
        let (_, mut app) = fixture(Page::Chat);
        app.state.id = 92;
        app.state.busy = true;
        app.state.result = json!({"route":"action","status":"confirm"});
        let mood = app.state.mood.clone();
        app.message(json!({"event":"initiative","seq":1,"id":92,
            "route":"stop","action":{"op":1},"mood":{"mood":"unexpected"}}));
        assert_eq!(app.state.id, 92);
        assert_eq!(app.state.result["status"], "confirm");
        assert_eq!(app.state.mood, mood);
        assert!(app.state.busy && !app.state.pending && app.state.lines.is_empty());
    }
}

#[cfg(test)]
mod camera_events {
    use super::*;
    #[test]
    fn camera_observations_never_enter_planning_or_feedback() {
        let (_, mut app) = crate::pages::layout_tests::fixture(Page::Camera);
        app.state.id = 63;
        app.state.result = json!({"status":"confirm","route":"desktop","action":{"op":2}});
        app.state.busy = true;
        let mood = app.state.mood.clone();
        app.message(json!({"event":"camera","seq":7,"text":"Выключи камеру",
            "route":"board","action":{"op":1},"mood":{"mood":"unexpected"}}));
        assert_eq!(app.state.id, 63);
        assert_eq!(app.state.mood, mood);
        assert!(app.state.busy && app.state.lines.is_empty());
        app.state.busy = false;
        app.approve();
        assert_eq!(app.state.result["status"], "confirm");
        assert!(!app.state.busy && !app.state.pending && !app.state.mic);
    }
}
