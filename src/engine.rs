//! Resolve one request at a time. Only UI-created receipts reach the desktop.
use super::*;

impl App {
    fn post(&mut self, obj: Value) -> bool {
        if self.worker.as_ref().is_some_and(|w| w.send(obj)) {
            return true;
        }
        self.state.warning = "Движок недоступен или занят. Повтори запрос.".into();
        false
    }
    fn send_audio(&mut self, obj: Value) -> bool {
        if self.engine.as_ref().is_some_and(|w| w.send(obj)) {
            return true;
        }
        self.state.warning = "Нет связи со звуковым движком.".into();
        false
    }
    pub fn notes(&mut self) {
        self.post(json!({"cmd":"notes","query":self.state.query}));
    }
    pub fn feedback(&mut self, key: &str) {
        self.post(json!({"cmd":"feedback","value":key}));
    }
    pub fn silence(&mut self) {
        self.state.token += 1;
        self.state.emitting = false;
        self.state.playing.clear();
        self.sound.reset(self.state.token);
        if let Some(w) = &self.engine {
            w.send(json!({"cmd":"cancel","token":self.state.token}));
        }
    }
    fn invalidate(&mut self) {
        self.state.id += 1;
        self.state.halt.stop();
        self.state.halt = Halt::default();
        self.state.pending = false;
        self.state.shot = None;
        self.state.result = Value::Null;
        self.state.spoken.clear();
        self.state.partial.clear();
        self.state.busy = false;
    }
    pub fn stop(&mut self) {
        self.silence();
        self.invalidate();
        self.state.listening_for.clear();
        self.chess.stop();
        self.reflex.stop();
        self.post(json!({"cmd":"cancel","id":self.state.id}));
        self.state.status = "Остановлено".into();
    }
    pub fn listening(&mut self) {
        self.devices.stop_input();
        self.state.generation += 1;
        let n = if self.state.mic || self.state.system {
            self.state.generation
        } else {
            0
        };
        self.state.input_ready = false;
        self.state.partial.clear();
        self.sound.set_input(n);
        self.state.events.clear();
        self.state.listening_for.clear();
        self.post(json!({"cmd":"inputs","mic":self.state.mic,"system":self.state.system}));
        if !self.send_audio(json!({"cmd":"setup","generation":n})) {
            self.state.mic = false;
            self.state.system = false;
            self.sound.set_input(0);
        }
    }
    fn enable(&mut self) -> bool {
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
        let rate = percent(&self.state.mood["rate"]).clamp(0.95, 1.05) * self.speed;
        let voice = string(&self.state.mood["style"]);
        let msg = json!({"cmd":"speak","text":body,"style":voice,"rate":rate,"tone":self.tone,"token":self.state.token,"last":last});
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
        if !recording.is_empty() && self.sound.preset(&self.root, recording, self.state.token) {
            self.state.playing = recording.to_owned();
        } else {
            self.speak_piece(body, true);
        }
    }
    pub fn push(&mut self, line: Line) {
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
            recording: wav.into(),
            user: false,
        });
        self.play(body, wav, false);
    }
    fn observe(&mut self, msg: Value, action: Option<desktop::Action>) {
        let sender = self.tx.clone();
        let id = self.state.id;
        let mut target = self.state.target.clone();
        let pix = self.state.pix;
        let shot = self.state.shot.take();
        let stop = self.state.halt.clone();
        self.state.pending = true;
        std::thread::spawn(move || {
            let result = (|| {
                stop.check()?;
                if let Some(a) = action {
                    let launch = desktop::launch_op(a.op);
                    desktop::perform(shot, a, stop.clone())?;
                    for _ in 0..if launch { 18 } else { 6 } {
                        std::thread::sleep(Duration::from_millis(40));
                        stop.check()?;
                    }
                    if launch {
                        target = None;
                    }
                }
                target
                    .map(|win| desktop::inspect(win, pix, stop))
                    .transpose()
            })();
            let _ = sender.send(Inspected {
                id,
                message: msg,
                result,
            });
        });
    }
    pub fn command(&mut self, mut msg: Value) {
        self.silence();
        self.state.id += 1;
        self.state.halt.stop();
        self.state.halt = Halt::default();
        self.state.result = Value::Null;
        self.state.spoken.clear();
        self.state.partial.clear();
        self.state.warning.clear();
        self.state.busy = true;
        self.state.pending = false;
        self.state.status.clear();
        msg["id"] = json!(self.state.id);
        if msg["cmd"] == "ask" && self.state.target.is_some() && msg["demo"] != true {
            self.observe(msg, None);
        } else {
            if msg["cmd"] != "choose" {
                self.state.shot = None;
            }
            self.state.busy = self.post(msg);
        }
    }
    pub fn ask(&mut self, q: &str, demo: bool) {
        let q = q.trim();
        if q.is_empty() {
            return;
        }
        if self.state.pending {
            self.stop();
            self.state.warning =
                "Предыдущее действие остановлено. Проверь результат и повтори запрос.".into();
            return;
        }
        self.state.current = q.into();
        self.push(Line {
            body: q.chars().take(4096).collect(),
            user: true,
            ..Default::default()
        });
        if matches!(self.page, Page::Chess | Page::Reflex) && !demo {
            let lower = q.to_lowercase();
            if lower.starts_with("вернись") || lower == "разговор" || lower == "выйди из игры"
            {
                self.navigate(Page::Chat);
                return;
            }
            let r = if self.page == Page::Chess {
                self.chess.command(q)
            } else {
                self.reflex.command(q)
            };
            self.respond(&r, "", "");
            return;
        }
        self.state.demo = demo;
        self.command(json!({"cmd":"ask","text":q,"demo":demo,"provider":if self.state.gmail{"gmail"}else{"outlook"}}));
    }
    pub fn approve(&mut self) {
        if self.state.pending
            || self.state.busy
            || self.sound.held()
            || self.state.result["status"] != "confirm"
            || self.state.demo
        {
            return;
        }
        let Ok(action) =
            serde_json::from_value::<desktop::Action>(self.state.result["action"].clone())
        else {
            return;
        };
        self.silence();
        self.state.warning.clear();
        self.state.result = Value::Null;
        self.state.busy = true;
        self.state.id += 1;
        if desktop::launch_op(action.op) {
            self.state.target = None;
        }
        self.observe(json!({"cmd":"advance","id":self.state.id}), Some(action));
    }
    fn inspected(&mut self, mut m: Inspected) {
        if m.id != self.state.id {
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
            }
            Ok(shot) => {
                m.message["screen"] = json!(&shot);
                self.state.shot = shot;
                self.state.busy = self.post(m.message);
            }
        }
    }
    pub fn attach(&mut self) {
        let w = desktop::foreground();
        match w {
            Ok(t) => {
                if self.state.busy || self.state.result["status"] == "confirm" {
                    self.stop();
                }
                self.state.shot = None;
                self.state.result = Value::Null;
                self.state.target = Some(t);
                self.state.warning.clear();
                self.state.status = "Окно подключено".into();
                #[cfg(debug_assertions)]
                if self.page == Page::Desk && !self.state.page_cmd.is_empty() {
                    self.state.text = std::mem::take(&mut self.state.page_cmd);
                }
            }
            Err(e) => self.state.warning = e,
        }
    }
    fn audio_event(&mut self, event: Value) {
        let typ = string(&event["event"]);
        if let Some(n) = event["generation"].as_u64() {
            if n == 0 || n != self.sound.generation.load(Acquire) {
                return;
            }
        }
        if let Some(token) = event["token"].as_u64() {
            if token != self.state.token {
                return;
            }
        }
        let id = event["id"].as_u64().unwrap_or(0);
        let body = string(&event["text"]);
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
                if self.state.pending {
                    self.stop();
                }
                self.state.partial = "Слушаю…".into();
            }
            "stop" => {
                self.stop();
                self.sound.release(id);
            }
            "partial" => {
                if !body.is_empty() {
                    if self.state.busy || self.state.emitting || self.sound.queued() > 0 {
                        self.stop();
                    }
                    self.state.partial = body.to_owned();
                }
            }
            "heard" => {
                self.sound.release(id);
                self.state.partial.clear();
                if !body.is_empty() {
                    self.ask(body, false);
                }
            }
            "ended" | "incomplete" => {
                self.sound.release(id);
                self.state.partial.clear();
            }
            "finished" => self.state.emitting = false,
            "sound" => {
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
                self.state.warning = "Перегрузка записи. Пропущен фрагмент.".into();
                self.sound.release(id);
            }
            "exit" => {
                self.engine = None;
                self.state.talk = false;
                self.state.mic = false;
                self.state.system = false;
                self.sound.set_input(0);
                self.devices.stop_input();
                self.state.warning = "Звуковой процесс остановлен.".into();
            }
            "error" => {
                self.state.emitting = false;
                self.state.warning = format!(
                    "Ошибка обработки звука. {} · {}",
                    string(&event["part"]),
                    string(&event["reason"])
                );
            }
            _ => {}
        }
    }

    fn message(&mut self, v: Value) {
        if v["id"].as_u64().is_some_and(|n| n != self.state.id) {
            return;
        }
        if v["mood"].is_object() {
            self.state.mood = v["mood"].clone();
        }
        let body = string(&v["text"]);
        match string(&v["event"]) {
            "ready" => {
                self.state.ready = true;
                if !self.state.page_cmd.is_empty() && self.page != Page::Desk {
                    let q = std::mem::take(&mut self.state.page_cmd);
                    self.ask(&q, self.page == Page::Desk);
                }
            }
            "exit" => {
                self.worker = None;
                self.state.busy = false;
                self.state.ready = false;
                self.state.warning =
                    "Локальный движок остановился. Проверь комплект файлов.".into();
            }
            "error" => {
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
            "notes" => self.state.notes = v,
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
                self.state.busy = false;
                self.state.status.clear();
                let info = string(&v["info"]);
                let cue = string(&v["recording"]);
                let route = string(&v["route"]);
                let current = self.state.current.clone();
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
                        self.stop();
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
                                recording: cue.into(),
                            });
                            if self.state.spoken.is_empty() && v["silent"] != true {
                                if v["voice_only"] == true {
                                    self.play(body, cue, true);
                                } else {
                                    self.play(body, cue, false);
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
        while let Ok(i) = self.shortcuts.try_recv() {
            match i {
                0 => self.attach(),
                1 => self.stop(),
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
            self.send_audio(json!({"cmd":"input_reset"}));
            self.state.warning = "Звуковой буфер переполнен. Прервала воспроизведение.".into();
        }
        while let Some(x) = self.engine.as_ref().and_then(|w| w.rx.try_recv().ok()) {
            self.audio_event(x);
        }
        while let Some(x) = self.worker.as_ref().and_then(|w| w.rx.try_recv().ok()) {
            self.message(x);
        }
        while let Ok(x) = self.rx.try_recv() {
            self.inspected(x);
        }
    }
}
