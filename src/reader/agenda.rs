//! A local file → grounded draft. Excerpts stay inside the existing worker.
//! No desktop operations or crossing over to the conversation / memory path.
use super::{
    index::spoken::{self, Outcome},
    Reader,
};
use crate::{theme::*, App, Page};
use egui::{self, *};
use serde_json::{json, Value};
use std::io::{Read, Seek, SeekFrom};
use std::time::{Duration, Instant};

const CHANGED: &str = "Запись могла измениться. Открой файл ещё раз.";
const OFFLINE: &str = "Дождись загрузки языкового модуля и повтори запрос.";
const FAILED: &str = "Не удалось сверить текст с исходной строкой.";
const END: &str = "Время на подготовку истекло. Попробуй ещё раз.";
#[derive(Default)]
pub(super) struct Agenda {
    pub(super) armed: bool,
    wait: Option<Ticket>,
    pub(super) prompt: Option<Prompt>,
    card: Option<Draft>,
    voice: Option<(u64, u64)>,
}
pub(super) struct Prompt {
    prefix: String,
    heard: String,
    names: Vec<String>,
    until: Instant,
}
struct Ticket {
    id: u64,
    round: u64,
    until: Instant,
}
struct Draft {
    text: String,
    style: u8,
    clock: u16,
    day: u8,
    row: usize,
    act: String,
    topic: String,
    span: (usize, usize),
}
pub(super) enum Action {
    Speak,
    Copy,
    Change(u8),
    Choose(usize),
    Edit(String),
    Clear,
}
pub(super) use spoken::target;

impl Agenda {
    pub(super) fn menu(&self, ui: &mut Ui) -> Option<Action> {
        let p = self.prompt.as_ref()?;
        let mut action = None;
        card(BAR,12).stroke(Stroke::new(1_f32,EDGE)).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            badge(ui,"Уточнение",AMBER,PLUM);
            ui.add_space(6.);
            ui.label(title(format!("Я услышала «{}». Какой проект нужен?",p.heard),17.,INK));
            ui.add_space(2.);
            ui.label(text("Выбери название или назови номер в течение 30 секунд. Чтобы отказаться, скажи «ни один».",14.,MUTE));
            ui.add_space(8.);
            for(i,name) in p.names.iter().enumerate(){
                ui.horizontal(|ui|{
                    if ui.add(Button::new(title(format!("{}  ·  {}",spoken::CHOICE[i],name),16.,MINT)).fill(TURQ)).clicked(){action=Some(Action::Choose(i));}
                });
            }
            ui.add_space(6.);
            if ui.button("Ни один").clicked(){action=Some(Action::Clear);}
        });
        action
    }
    pub(super) fn waiting(&self) -> bool {
        self.wait.is_some()
    }
    pub(super) fn reset(&mut self) {
        *self = Self::default()
    }
    pub(super) fn render(&self, ui: &mut Ui, line: Option<u32>) -> Option<Action> {
        if self.wait.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(text("Проверяю время и собираю черновик…", 14., MINT));
            });
            return None;
        }
        let d = self.card.as_ref()?;
        let line = line?;
        let mut result = None;
        ui.add_space(6.);
        card(BAR, 12)
            .stroke(Stroke::new(1_f32, TURQ))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    let tag = match d.act.as_str() {
                        "confirm" => "Подтверждение",
                        "remind" => "Напоминание",
                        _ => "Отказ",
                    };
                    badge(ui, tag, MINT, TURQ);
                    ui.label(text(
                        format!(
                            "Строка {line}   ·   {:02}:{:02}",
                            d.clock / 60,
                            d.clock % 60
                        ),
                        13.,
                        MINT,
                    ));
                    ui.label(text("Только черновик", 13., MUTE));
                    if ui.small_button("Убрать").clicked() {
                        result = Some(Action::Clear);
                    }
                });
                ui.add_space(3.);
                ui.add(Label::new(text(&d.text, 18., INK)).wrap().selectable(true));
                ui.add_space(5.);
                ui.horizontal_wrapped(|ui| {
                    for (mask, yes, no) in [
                        (2, "Подробнее", "Короче"),
                        (1, "На ты", "На вы"),
                        (4, "Без приветствия", "С приветствием"),
                        (16, "Без спасибо", "Поблагодарить"),
                    ] {
                        if ui
                            .small_button(if d.style & mask != 0 { yes } else { no })
                            .clicked()
                        {
                            let mut val = d.style ^ mask;
                            if mask == 2 && val & 2 != 0 {
                                val &= !4
                            }
                            result = Some(Action::Change(val));
                        }
                    }
                });
                ui.add_space(3.);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add(Button::new(title("Копировать текст", 14., BG)).fill(MINT))
                        .clicked()
                    {
                        result = Some(Action::Copy);
                    }
                    if ui.button("Читать черновик").clicked() {
                        result = Some(Action::Speak);
                    }
                    ui.label(text("Сверь время с выделенной записью.", 12., MUTE));
                });
            });
        result
    }
}

fn number(v: &Value, key: &str) -> Option<usize> {
    usize::try_from(v.get(key)?.as_u64()?).ok()
}
fn to_byte(line: &str, n: usize) -> Option<usize> {
    line.char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(line.len()))
        .nth(n)
}
fn clock(s: &str) -> Option<u16> {
    let (h, m) = s.split_once(':')?;
    if !matches!(h.len(), 1 | 2)
        || m.len() != 2
        || !h.bytes().chain(m.bytes()).all(|x| x.is_ascii_digit())
    {
        return None;
    }
    let h = h.parse::<u16>().ok()?;
    let m = m.parse::<u16>().ok()?;
    (h < 24 && m < 60).then_some(h * 60 + m)
}
impl Reader {
    pub(super) fn draft_line(&self) -> Option<u32> {
        Some(
            self.found
                .as_ref()?
                .quotes
                .get(self.agenda.card.as_ref()?.row)?
                .line,
        )
    }
    pub(crate) fn retains_draft(&self) -> bool {
        self.active() && !self.working() && self.agenda.card.is_some()
    }
    pub(crate) fn begin_draft_turn(&mut self, generation: u64, id: u64) {
        self.agenda.voice =
            (self.hands_free && self.retains_draft() && self.queued.is_none() && id != 0)
                .then_some((generation, id));
    }
    fn take_draft_turn(&mut self, generation: u64, id: u64) -> bool {
        self.agenda.voice.take() == Some((generation, id))
            && self.hands_free
            && self.retains_draft()
            && self.queued.is_none()
    }
    fn checked_lines(&self) -> Result<Vec<&str>, &'static str> {
        let f = self.found.as_ref().ok_or(FAILED)?;
        if f.count == 0 {
            return Err("В расписании не нашлось этого проекта. Проверь название.");
        }
        if !f.quoted || f.quotes.len() != f.count as usize || f.count > 5 {
            return Err("Нужно не больше пяти полных строк. Уточни название проекта или выбери его расписание.");
        }
        let d = self.doc.as_ref().ok_or(CHANGED)?;
        if !self.unchanged() {
            return Err(CHANGED);
        }
        let mut file = d.file.try_clone().map_err(|_| CHANGED)?;
        let mut lines = Vec::new();
        for p in &f.quotes {
            if p.left || p.right || p.text.len() > 2400 {
                return Err("Нужны полные короткие строки расписания. Видна только часть записи.");
            }
            let mut bytes = vec![0; p.text.len()];
            let offset = p.offset.checked_sub(p.focus.0 as u64).ok_or(CHANGED)?;
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.read_exact(&mut bytes))
                .map_err(|_| CHANGED)?;
            if p.text.as_bytes() != bytes {
                return Err(CHANGED);
            }
            lines.push(p.text.as_str());
        }
        if !self.unchanged() {
            return Err(CHANGED);
        }
        Ok(lines)
    }
    fn checked_draft(&self, v: &Value) -> Option<Draft> {
        let lines = self.checked_lines().ok()?;
        let row = number(v, "row")?;
        let source = lines.get(row)?;
        let a = to_byte(source, number(v, "start")?)?;
        let b = to_byte(source, number(v, "end")?)?;
        let minute = clock(source.get(a..b)?)?;
        let body = v["text"].as_str()?;
        let style = number(v, "style")?;
        let day = number(v, "day")?;
        let act = v["act"].as_str()?;
        let topic = v["topic"].as_str()?;
        let value = format!("{:02}:{:02}", minute / 60, minute % 60);
        if !matches!(act,"confirm"|"decline"|"remind")||
            !matches!(topic,"lesson"|"meeting"|"demo"|"session"|"call"|"interview")
            ||day>10||style>63||number(v,"clock")?!=minute as usize||
            body.len()>960||body.matches(&value).count()!=1||
            body.replace(&value,"").chars().any(|c| c.is_numeric() || c==':')||
            !body.chars().all(|c| matches!(c,'а'..='я'|'А'..='Я'|'ё'|'Ё'|'0'..='9'|':'|' '|','|'!'|'.'|'?'|'—'|'-')){return None}
        if let Some(d) = &self.agenda.card {
            if d.row != row
                || d.span != (a, b)
                || d.clock != minute
                || d.topic != topic
                || d.day != day as u8
                || d.act != act
            {
                return None;
            }
        }
        Some(Draft {
            text: body.into(),
            style: style as u8,
            clock: minute,
            day: day as u8,
            row,
            act: act.into(),
            topic: topic.into(),
            span: (a, b),
        })
    }
    pub(super) fn clear_draft(&mut self) {
        if self.agenda.card.is_some() {
            self.literal = None;
            self.requested = None;
        }
        self.agenda.reset();
    }
}

impl App {
    fn fail_draft(&mut self, why: &str) {
        let r = &mut self.state.reader;
        r.clear_draft();
        r.notice = why.to_owned();
    }
    pub(super) fn tick_agenda(&mut self, ctx: &egui::Context) {
        let r = &mut self.state.reader;
        if let Some(p) = r.agenda.prompt.as_ref() {
            if p.until <= Instant::now() {
                return self.fail_draft("Время на выбор вышло. Повтори запрос.");
            }
            ctx.request_repaint_after(p.until.saturating_duration_since(Instant::now()));
            return;
        }
        if let Some(ticket) = &r.agenda.wait {
            if ticket.id != self.state.id || ticket.round != r.round || !self.state.busy {
                self.fail_draft(FAILED);
            } else if ticket.until <= Instant::now() {
                self.stop();
                self.fail_draft(END);
            } else {
                ctx.request_repaint_after(Duration::from_millis(150));
            }
            return;
        }
        if r.agenda.armed && r.task.is_none() && r.queued.is_none() {
            r.agenda.armed = false;
            r.disarm();
            if r.found.is_some() {
                self.request_draft(Value::Null);
            }
        }
    }
    fn request_draft(&mut self, change: Value) {
        let r = &self.state.reader;
        if self.page != Page::Chat
            || !r.active()
            || r.working()
            || self.state.busy
            || !self.state.ready
        {
            self.fail_draft(OFFLINE);
            return;
        }
        let lines = match r.checked_lines() {
            Ok(lines) => lines,
            Err(why) => return self.fail_draft(why),
        };
        let style = r.agenda.card.as_ref().map(|d| d.style);
        let msg =
            json!({"cmd":"agenda","query":r.query,"lines":lines,"style":style,"change":change});
        let round = r.round;
        self.state.reader.agenda.voice = None;
        self.command(msg);
        if !self.state.busy {
            return self.fail_draft(OFFLINE);
        }
        let r = &mut self.state.reader;
        r.notice.clear();
        r.agenda.wait = Some(Ticket {
            id: self.state.id,
            round,
            until: Instant::now() + Duration::from_secs(20),
        });
    }
    pub(crate) fn agenda_reply(&mut self, v: &Value) {
        let r = &mut self.state.reader;
        if self.page != Page::Chat || !r.active() || !self.state.busy {
            return;
        }
        let Some(w) = &r.agenda.wait else { return };
        if w.id != self.state.id || w.round != r.round || v["id"].as_u64() != Some(w.id) {
            return;
        }
        self.state.busy = false;
        if Instant::now() >= w.until {
            return self.fail_draft(END);
        }
        r.agenda.wait = None;
        if let Err(e) = r.checked_lines() {
            return self.fail_draft(e);
        }
        if v["error"] == true {
            let why = v["text"]
                .as_str()
                .filter(|s| s.len() < 420 && !s.is_empty())
                .unwrap_or(FAILED);
            r.notice = why.to_owned();
            return;
        }
        let Some(d) = r.checked_draft(v) else {
            return self.fail_draft(FAILED);
        };
        r.literal = Some((d.row, d.span.0, d.span.1));
        r.requested = Some(d.row);
        r.notice.clear();
        r.agenda.card = Some(d);
    }
    pub(super) fn spoken_agenda(&mut self, command: &str) -> bool {
        let r = &self.state.reader;
        if r.working() || r.queued.is_some() {
            return false;
        }
        if r.agenda.prompt.is_some() {
            if let Some(n) = spoken::ordinal(command) {
                self.match_project(n);
                return true;
            }
            if matches!(command, "ни один" | "ничего" | "не надо" | "нет") {
                self.stop();
                return true;
            }
            self.state.reader.agenda.prompt = None;
        }
        let Some((prefix, heard)) = spoken::split(command) else {
            return false;
        };
        if target(&spoken::quote(prefix, heard)).is_none() {
            return false;
        }
        self.silence();
        let r = &mut self.state.reader;
        r.reset();
        if !r.unchanged() {
            r.notice = CHANGED.into();
            return true;
        }
        let result = r
            .doc
            .as_ref()
            .and_then(|d| d.index.names.as_ref())
            .map(|list| list.offered(heard));
        match result {
            Some(Outcome::Single(name)) => r.queued = Some((spoken::quote(prefix, &name), false)),
            Some(Outcome::Ask(names)) => {
                r.agenda.prompt = Some(Prompt {
                    prefix: prefix.into(),
                    heard: heard.into(),
                    names,
                    until: Instant::now() + Duration::from_secs(30),
                })
            }
            Some(Outcome::Missing) => {
                r.notice = format!(
                    "Не нашла проект «{heard}». Повтори название или напиши его в кавычках."
                )
            }
            _ => {
                r.notice =
                    "Слишком много имён или кэш отключён. Напиши запрос с названием в кавычках."
                        .into()
            }
        }
        true
    }
    fn match_project(&mut self, n: usize) {
        let r = &mut self.state.reader;
        let Some(p) = r.agenda.prompt.take() else {
            return;
        };
        if p.until <= Instant::now() || n >= p.names.len() || !r.unchanged() {
            return self.fail_draft("Проверь файл и повтори запрос.");
        }
        r.queued = Some((spoken::quote(&p.prefix, &p.names[n]), false));
        r.notice.clear();
    }
    /// Consume only the typed action tag for an already displayed draft.
    /// No suggested transcript can enter search, conversation or desktop actions.
    pub(crate) fn draft_cue(&mut self, id: u64, tag: &str) -> bool {
        if !self.state.reader.take_draft_turn(self.state.generation, id)
            || !self.file_voice_ready()
            || self.state.busy
            || self.state.pending
            || self.state.target.is_some()
            || self.state.halt.stopped()
        {
            return false;
        }
        let Some(card) = self.state.reader.agenda.card.as_ref() else {
            return false;
        };
        let before = card.style;
        let action = match tag {
            "read" => Action::Speak,
            "brief" => Action::Change((before | 2) & !4),
            "full" => Action::Change(before & !2),
            "hello" => Action::Change(before | 4),
            "plain" => Action::Change(before & !4),
            "thanks" => Action::Change(before | 16),
            "remove" => Action::Change(before & !16),
            "formal" => Action::Change(before | 1),
            "informal" => Action::Change(before & !1),
            "repeat" => {
                self.state.reader.notice =
                    "Не уверена в команде. Повтори или выбери кнопку у черновика.".into();
                return true;
            }
            _ => return false,
        };
        self.draft_action(action, None);
        true
    }
    pub(super) fn draft_command(&mut self, command: &str, spoken: bool) -> bool {
        let r = &self.state.reader;
        if r.agenda.card.is_none()
            || r.working()
            || r.queued.is_some()
            || command.contains(['«', '»', '"', '„', '“', '”'])
        {
            return false;
        }
        let change = match command {
            "прочти черновик"
            | "озвучь черновик"
            | "прочитай черновик"
            | "прочитай текст черновика" => {
                // A voice decision must have consumed the matching turn in draft_cue.
                // Text alone cannot confirm a missing or ambiguous acoustic vote.
                if spoken {
                    self.state.reader.notice = if !r.hands_free || !self.file_voice_ready() {
                        "Сначала разреши отвечать вслух для этого файла."
                    } else {
                        "Не уверена в команде. Повтори или выбери кнопку у черновика."
                    }
                    .into();
                    return true;
                }
                Action::Speak
            }
            "убери черновик" | "закрой черновик" => Action::Clear,
            _ => {
                if command.chars().count() > 100
                    || command.contains("проект")
                    || ![
                        "покороче",
                        "короче",
                        "кратко",
                        "на ты",
                        "на вы",
                        "сократ",
                        "без привет",
                        "приветств",
                        "поблагодар",
                        "спасибо",
                        "повежливее",
                        "подробнее",
                        "перепиш",
                        "исправь",
                        "неформальн",
                        "официальн",
                        "сделай",
                        "с извин",
                        "измени",
                        "замени",
                        "поменяй",
                        "добавь",
                        "верни",
                        "убери",
                    ]
                    .iter()
                    .any(|s| command.contains(s))
                {
                    return false;
                }
                Action::Edit(command.into())
            }
        };
        self.draft_action(change, None);
        true
    }
    pub(super) fn draft_action(&mut self, action: Action, ctx: Option<&egui::Context>) {
        let r = &mut self.state.reader;
        if r.working() || r.queued.is_some() {
            return;
        }
        if let Action::Choose(n) = action {
            return self.match_project(n);
        }
        if let Action::Clear = action {
            self.silence();
            self.state.reader.clear_draft();
            self.state.reader.notice.clear();
            return;
        }
        let Some(d) = &r.agenda.card else { return };
        if let Err(why) = r.checked_lines() {
            return self.fail_draft(why);
        }
        match action {
            Action::Copy => {
                if let Some(ctx) = ctx {
                    ctx.copy_text(d.text.clone());
                    r.notice = "Текст в буфере обмена.".into();
                }
            }
            Action::Speak => {
                let s = d.text.clone();
                self.play(&s, "", true);
            }
            Action::Change(mask) => self.request_draft(json!(mask)),
            Action::Edit(s) => self.request_draft(json!(s)),
            Action::Clear | Action::Choose(_) => {}
        }
    }
}

#[cfg(test)]
impl Reader {
    pub(super) fn checked_test_lines(&self) -> Result<Vec<&str>, &'static str> {
        self.checked_lines()
    }
    pub(super) fn test_draft_valid(&self, v: &Value) -> bool {
        self.checked_draft(v).is_some()
    }
    pub(crate) fn draft_test(&self) -> Value {
        let Some(d) = self.agenda.card.as_ref() else {
            let mut snap = self.test_log();
            if let Some(prompt) = &self.agenda.prompt {
                snap["options"] = json!(prompt.names);
            }
            return snap;
        };
        let f = self.found.as_ref().unwrap();
        json!({"meta":self.test_log(),"line":self.draft_line(),"style":d.style,"source":f.quotes[d.row].text,
              "clock":d.clock,"answer":d.text,"ms":f.ms,"read":f.read,"rows":f.count,
              "bytes":self.doc.as_ref().unwrap().index.size})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn draft_voice_belongs_to_one_visible_card_and_one_turn() {
        let mut r = Reader::default();
        r.open = true;
        r.begin_draft_turn(4, 1);
        assert!(!r.take_draft_turn(4, 1));
        r.agenda.card = Some(Draft {
            text: "Пример".into(),
            style: 0,
            clock: 0,
            day: 0,
            row: 0,
            act: "confirm".into(),
            topic: "meeting".into(),
            span: (0, 0),
        });
        r.begin_draft_turn(4, 2);
        r.hands_free = true;
        assert!(!r.take_draft_turn(4, 2));
        r.begin_draft_turn(4, 3);
        assert!(!r.take_draft_turn(5, 3));
        r.begin_draft_turn(4, 4);
        assert!(!r.take_draft_turn(4, 3));
        r.begin_draft_turn(4, 5);
        assert!(r.take_draft_turn(4, 5));
        assert!(!r.take_draft_turn(4, 5));
        r.begin_draft_turn(4, 6);
        r.mute_file();
        r.hands_free = true;
        assert!(!r.take_draft_turn(4, 6));
        r.begin_draft_turn(4, 7);
        r.stop();
        assert!(!r.take_draft_turn(4, 7));
    }

    #[test]
    fn do_not_activate_on_plain_search() {
        assert!(target("Во сколько встреча «Родник»?").is_none());
        assert!(target("Как мне найти подтверждение по проекту «Север»?").is_none());
        assert!(target("Напиши ответ по проекту «Север» и «Восток», что я приду").is_none());
        assert_eq!(
            target("Проект «Мой Дом». Составь подтверждение звонка.").as_deref(),
            Some("«мой дом»")
        );
        assert_eq!(clock("5:59"), Some(359));
        for s in ["12:3", "09:75", "24:59", "99:00", "x3:20", "05:25.4"] {
            assert!(clock(s).is_none());
        }
    }
    #[test]
    fn desk_and_visual_reasoning_have_distinct_shortcuts() {
        let (_, mut app) = crate::pages::layout_tests::fixture(Page::Chat);
        app.ask("Открой задачи", false);
        assert!(app.page == Page::Deskwork);
        app.ask("Открой задачи арк", false);
        assert!(app.page == Page::Arc);
    }
}
