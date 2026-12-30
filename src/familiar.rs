//! Explicit per-session signal memory. A hit is a notification with no action capability.
use super::*;

#[derive(Default, Copy, Clone, Eq, PartialEq)]
enum Phase {
    #[default]
    Idle,
    Capture,
    Waiting,
    Erasing,
}

#[derive(Default)]
pub(crate) struct Familiar {
    open: bool,
    desktop: bool,
    announce: bool,
    slot: usize,
    saved: [bool; 3],
    generation: u64,
    nonce: u64,
    phase: Phase,
    inventory: Option<(u64, u64)>,
    note: &'static str,
    count: u64,
    recent: Option<Instant>,
}

impl Familiar {
    fn source(&self) -> &'static str {
        if self.desktop {
            "desktop"
        } else {
            "mic"
        }
    }

    pub(crate) fn reset(&mut self) {
        self.nonce += 1;
        self.generation = 0;
        self.count = 0;
        self.recent = None;
        self.note = "";
        self.phase = Phase::Idle;
        self.inventory = None;
    }

    pub(crate) fn reconfigure(&mut self, generation: u64) -> u64 {
        self.reset();
        self.inventory = Some((generation, self.nonce));
        self.nonce
    }

    fn active(&self) -> bool {
        self.phase != Phase::Idle
    }

    pub(crate) fn headline(&self) -> Option<&'static str> {
        match self.phase {
            Phase::Capture => Some("Запись сигнала"),
            Phase::Waiting => Some("Жду сигнал"),
            _ if self.recent.is_some_and(|t| t.elapsed().as_secs() < 9) => Some("Сигнал найден"),
            _ => None,
        }
    }

    fn command(&mut self, action: &str, generation: u64) -> Option<Value> {
        let phase = match action {
            "stop" if self.active() => Phase::Idle,
            "record" if !self.active() && generation > 0 && !self.saved[self.slot] => {
                Phase::Capture
            }
            "listen" if !self.active() && generation > 0 && self.saved[self.slot] => Phase::Waiting,
            "forget" if !self.active() && self.saved[self.slot] => Phase::Erasing,
            _ => return None,
        };
        self.reset();
        self.generation = generation;
        self.phase = phase;
        self.note = if phase == Phase::Idle {
            self.inventory = Some((generation, self.nonce));
            "Остановлено."
        } else {
            "Подключаю…"
        };
        Some(
            json!({"cmd":"familiar","generation":generation,"nonce":self.nonce,
            "slot":self.slot,"source":self.source(),"action":action}),
        )
    }

    fn accept(&mut self, e: &Value) -> bool {
        if !self.active() {
            if let Some((generation, nonce)) = self.inventory {
                if e["generation"].as_u64() == Some(generation)
                    && e["nonce"].as_u64() == Some(nonce)
                    && self.nonce == nonce
                    && matches!(string(&e["kind"]), "snapshot" | "idle")
                {
                    if let Ok(saved) = serde_json::from_value::<[bool; 3]>(e["saved"].clone()) {
                        self.saved = saved;
                        self.inventory = None;
                    }
                }
            }
            return false;
        }
        if e["nonce"].as_u64() != Some(self.nonce)
            || e["generation"].as_u64() != Some(self.generation)
            || e["slot"].as_u64() != Some(self.slot as u64)
            || e["source"] != self.source()
        {
            return false;
        }
        let Ok(saved) = serde_json::from_value::<[bool; 3]>(e["saved"].clone()) else {
            return false;
        };
        let mut matched = false;
        self.note = match (self.phase, string(&e["kind"])) {
            (Phase::Capture, "record") => {
                let Some(n) = e["frames"].as_u64().filter(|v| *v < 80 && *v >= self.count) else {
                    return false;
                };
                self.count = n;
                self.note = "Воспроизведи короткий сигнал сейчас.";
                return false;
            }
            (Phase::Waiting, "listen") if saved[self.slot] => {
                self.note = "Жду повтор. После первого совпадения остановлюсь.";
                return false;
            }
            (Phase::Waiting, "match") if saved[self.slot] => {
                matched = true;
                self.recent = Some(Instant::now());
                "Узнала сигнал. Поиск завершён."
            }
            (Phase::Capture, "stored") if saved[self.slot] => {
                "Запомнила. Теперь можно ждать повтора."
            }
            (Phase::Capture, "occupied") if saved[self.slot] => {
                "Здесь уже есть образец. Для замены сначала удали его."
            }
            (Phase::Capture, "quiet") => "Слишком тихо или громко. Проверь уровень и повтори.",
            (Phase::Capture, "playback") => "Ши́ро говорила во время записи. Попробуй ещё раз.",
            (Phase::Erasing, "idle") if !saved[self.slot] => "Образец удалён.",
            (_, "gap") => "Звук прервался. Запусти снова.",
            (_, "empty") => "Нужен новый образец.",
            (_, "failed") => "Не удалось включить распознавание сигнала.",
            _ => return false,
        };
        self.saved = saved;
        self.phase = Phase::Idle;
        matched
    }

    fn panel(
        &mut self,
        ui: &mut Ui,
        mic: bool,
        system: bool,
        ready: bool,
        talk: bool,
    ) -> Option<&'static str> {
        let mut action = None;
        card(PANEL,14).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui|{
                ui.label(title("Знакомый звук",16.,INK));
                if let Some(label)=self.headline(){badge(ui,label,MINT,TURQ);}
                if key(ui,if self.open{"Свернуть"}else{"Образцы"},false){
                    self.open=!self.open;
                }
            });
            if !self.open {return}
            ui.add_space(4.);
            ui.label(text("Запомню один короткий сигнал за 2,56 с. Образцы остаются в памяти только до выхода.",13.,MUTE));
            ui.add_space(5.);
            let active=self.active();
            ui.add_enabled_ui(!active,|ui|{
                ui.horizontal_wrapped(|ui|{
                    for i in 0..3 {
                        let label=format!("{}  ·  {}",i+1,if self.saved[i]{"есть звук"}else{"пусто"});
                        if key(ui,&label,self.slot==i) && self.slot!=i {
                            self.slot=i;
                            self.note="";
                            self.recent=None;
                        }
                    }
                });
                if !active && mic!=system{self.desktop=system;}
                ui.horizontal_wrapped(|ui|{
                    ui.label(text("Источник",13.,MUTE));
                    ui.add_enabled_ui(mic||!system,|ui|{
                        if key(ui,"С микрофона",!self.desktop){self.desktop=false;}
                    });
                    ui.add_enabled_ui(system||!mic,|ui|{
                        if key(ui,"С компьютера",self.desktop){self.desktop=true;}
                    });
                });
            });
            let available=ready && if self.desktop{system}else{mic};
            if !available{
                ui.label(text(if self.desktop{"Включи «Звук Windows» в панели слева."}else{"Включи «Микрофон» в панели слева."},13.,AMBER));
            }
            if self.phase==Phase::Capture{
                ui.add(ProgressBar::new(self.count as f32/80.).fill(MINT).show_percentage());
            }
            ui.horizontal_wrapped(|ui|{
                if active{
                    if key(ui,"Остановить поиск",false){action=Some("stop");}
                }else if self.saved[self.slot]{
                    ui.add_enabled_ui(available,|ui|{
                        if primary(ui,"Ждать сигнал"){action=Some("listen");}
                    });
                    if key(ui,"Забыть образец",false){action=Some("forget");}
                }else{
                    ui.add_enabled_ui(available,|ui|{
                        if primary(ui,"Запомнить сигнал"){action=Some("record");}
                    });
                }
                if talk{
                    switch(ui,"Сказать вслух",&mut self.announce);
                }
            });
            if !self.note.is_empty(){
                ui.label(text(self.note,13.,if self.recent.is_some(){MINT}else{MUTE}));
            }
        });
        action
    }
}

impl App {
    pub(crate) fn familiar_panel(&mut self, ui: &mut Ui) {
        let s = &mut self.state;
        if let Some(action) = s.familiar.panel(ui, s.mic, s.system, s.input_ready, s.talk) {
            self.familiar_control(action);
        }
    }

    pub(crate) fn familiar_control(&mut self, action: &str) {
        let n = self.sound.generation.load(Acquire);
        if matches!(action, "listen" | "record")
            && (!self.state.input_ready
                || !(if self.state.familiar.desktop {
                    self.state.system
                } else {
                    self.state.mic
                }))
        {
            return;
        }
        if let Some(msg) = self.state.familiar.command(action, n) {
            if !self.send_audio(msg) {
                self.state.familiar.reset();
            }
        }
    }

    pub(crate) fn familiar_event(&mut self, e: &Value) {
        let s = &mut self.state;
        if !s.familiar.accept(e)
            || !s.input_ready
            || !(if s.familiar.desktop { s.system } else { s.mic })
        {
            return;
        }
        let source = if s.familiar.desktop {
            "Windows"
        } else {
            "Микрофон"
        };
        s.events.push_front(format!(
            "{source}  ·  Знакомый звук №{}",
            s.familiar.slot + 1
        ));
        s.events.truncate(6);
        if s.familiar.announce
            && s.talk
            && s.listening_turn == 0
            && !s.busy
            && !s.emitting
            && !s.pending
            && !self.sound.held()
            && self.sound.queued() == 0
        {
            self.play("Я услышала знакомый сигнал.", "", false);
        }
    }
}

#[cfg(test)]
#[path = "../tests/signals/familiar.rs"]
mod testing;
