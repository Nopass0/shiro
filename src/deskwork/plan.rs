//! Устный или печатный запрос создаёт только предложение.
//! Запуск требует отдельного клика после показа распознанных условий.
use super::*;
use crate::theme::*;
use egui::Ui;

const PROJECTS: [&str; 8] = [
    "Сирень",
    "Каскад",
    "Факел",
    "Ирис",
    "Ладога",
    "Парус",
    "Клевер",
    "Линия",
];
const SENDERS: [&str; 4] = [
    "Отдел снабжения",
    "Группа контроля",
    "Служба выездов",
    "Учёт поставок",
];
const GROUPS: [&str; 2] = ["Район", "Бригада"];
const EXAMPLE: &str = "Учебная почта. Найди проект Линия по бригадам. Сверь заказы и сумму, открой сводку. Подготовь записку и черновик, если сумма больше ста тысяч.";
const LOCKED: &str =
    "Текущее задание сохранено. Сначала заверши его или закрой, затем задай новое.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(test, derive(serde::Serialize))]
enum Relation {
    Gt,
    Lt,
    Ge,
    Le,
    Eq,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(serde::Serialize))]
pub(super) struct Condition {
    field: u8,
    relation: Relation,
    value: u64,
}

fn number(n: u64) -> String {
    let mut result = String::new();
    let raw = n.to_string();
    for (i, c) in raw.chars().enumerate() {
        if i > 0 && (raw.len() - i) % 3 == 0 {
            result.push(' ');
        }
        result.push(c);
    }
    result
}
impl Condition {
    fn name(self) -> &'static str {
        match self.field {
            1 => "Число заказов",
            2 => "Объём",
            _ => "Сумма, ₽",
        }
    }
    fn sign(self) -> &'static str {
        match self.relation {
            Relation::Gt => ">",
            Relation::Lt => "<",
            Relation::Ge => "≥",
            Relation::Le => "≤",
            Relation::Eq => "=",
        }
    }
    fn describe(self) -> String {
        format!("{} {} {}", self.name(), self.sign(), number(self.value))
    }
    pub(super) fn evaluate(self, totals: [u64; 3]) -> (bool, String) {
        let n = totals[self.field.trailing_zeros() as usize];
        let ok = match self.relation {
            Relation::Gt => n > self.value,
            Relation::Lt => n < self.value,
            Relation::Ge => n >= self.value,
            Relation::Le => n <= self.value,
            Relation::Eq => n == self.value,
        };
        let outcome = if ok {
            "Условие выполнено."
        } else {
            "Условие не выполнено."
        };
        (
            ok,
            format!("{} · Получено {}. {outcome}", self.describe(), number(n)),
        )
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(test, derive(serde::Serialize))]
pub(super) struct Plan {
    pub(super) seed: u32,
    project: u8,
    sender: u8,
    group: u8,
    pub(super) fields: u8,
    pub(super) inspect: bool,
    pub(super) mail: bool,
    document: bool,
    condition: Option<Condition>,
    score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Request {
    pub(super) project: u8,
    pub(super) group: u8,
    pub(super) document: bool,
    pub(super) condition: Option<Condition>,
}
impl Request {
    pub(super) fn matches(self, title: &str, group: &str) -> bool {
        GROUPS.get(self.group as usize) == Some(&group)
            && PROJECTS
                .get(self.project as usize)
                .is_some_and(|name| title == format!("Сводка по проекту «{name}»"))
    }
}

impl Plan {
    fn valid(self, base: u32) -> bool {
        self.seed <= i32::MAX as u32
            && self.seed.wrapping_sub(base) & 0x7fff_ffff < 1024
            && self.project < PROJECTS.len() as u8
            && self.sender < SENDERS.len() as u8
            && self.group == u8::from(self.seed % 3 == 1)
            && (1..=7).contains(&self.fields)
            && (0.92..=1.).contains(&self.score)
            && self.condition.is_none_or(|c| {
                self.mail
                    && matches!(c.field, 1 | 2 | 4)
                    && self.fields & c.field != 0
                    && c.value <= 999_999_999
            })
    }
    pub(super) fn request(self) -> Request {
        Request {
            project: self.project,
            group: self.group,
            document: self.document,
            condition: self.condition,
        }
    }
    fn show(self, ui: &mut Ui) {
        let fields = ["заказы", "объём", "сумма"];
        let selected = fields
            .into_iter()
            .enumerate()
            .filter(|(i, _)| self.fields & (1 << i) != 0)
            .map(|(_, f)| f)
            .collect::<Vec<_>>()
            .join(", ");
        card(PANEL,14).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            ui.label(title("Проверь план перед запуском",17.,MINT));
            ui.label(text(format!("1. В Edge найти согласованное письмо. Проект «{}» · {}.", PROJECTS[self.project as usize],SENDERS[self.sender as usize]),15.,INK));
            ui.label(text(format!("2. Объединить CSV с поправками, сгруппировать по полю «{}». В учебной форме появится опечатка. Проверю итог и исправлю её.",GROUPS[self.group as usize]),15.,INK));
            let inspection=if self.inspect {"Открыть сводку и сверить её с вложением."} else {"Сверить данные без открытия сводки."};
            ui.label(text(format!("3. Скачать учебное письмо. {inspection}"),15.,INK));
            ui.label(text(format!("4. Сохранить книгу XLSX со всеми строками. Пересчитать показатели — {selected}."),15.,INK));
            let note=if self.document {"Отдельно сохранить записку DOCX с выбранными итогами."} else {"Без отдельной записки."};
            ui.label(text(format!("5. {note}"),15.,INK));
            let choice=if let Some(c)=self.condition {
                format!("Сохранить черновик EML, только если выполняется условие «{}».",c.describe())
            } else if self.mail {"Сохранить черновик EML с итогами.".to_owned()} else {"Без дополнительного черновика.".to_owned()};
            ui.label(text(format!("6. {choice}"),15.,LILAC));
        });
        ui.label(text("Образец письма со сводкой в учебном браузере создаётся всегда. Условие относится только к итоговому черновику. Все файлы остаются в новой папке. Отправки нет.",13.,MUTE));
    }
}

#[derive(Default)]
pub(super) struct Outline {
    pub(super) open: bool,
    input: String,
    scheduled: bool,
    plan: Option<Plan>,
    dictation: Option<Dictation>,
    voice: Option<VoiceWindow>,
}

// Этот буфер существует только до финала текущего высказывания. В нём
// может быть одна явно адресованная предыдущая часть. Никаких действий
// по ней отдельно не предпринимается.
struct VoiceWindow {
    id: u64,
    generation: u64,
    start: Instant,
    addressed: bool,
    prefix: Option<(u64, Option<String>)>,
}

struct Dictation {
    turn: u64,
    end: Instant,
    next: Option<(u64, Instant)>,
    count: u8,
}

fn direct_followup(key: &str) -> bool {
    let first = key.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "покажи"
            | "составь"
            | "подготовь"
            | "создай"
            | "добавь"
            | "исключи"
            | "пересчитай"
            | "сверь"
            | "проверь"
            | "напиши"
            | "пропусти"
            | "убери"
            | "никаких"
            | "никакой"
            | "никакого"
            | "открой"
            | "сделай"
            | "сохрани"
            | "посчитай"
            | "затем"
            | "потом"
    ) && !is_question(key)
}

fn is_question(key: &str) -> bool {
    key.split_whitespace().any(|word| {
        matches!(
            word,
            "когда" | "почему" | "сколько" | "как" | "зачем" | "что" | "где"
        )
    })
}

fn continuation(key: &str) -> bool {
    let first = key.split_whitespace().next().unwrap_or("");
    if is_question(key) {
        return false;
    }
    if matches!(
        first,
        "отправь" | "вышли" | "перешли" | "отошли" | "пошли" | "разошли"
    ) {
        // Передать потенциально опасное продолжение на полный повторный
        // разбор. Старый план нельзя подтвердить в обход отказа.
        return true;
    }
    let omitted = key.split_whitespace().last().is_some_and(|tail| {
        matches!(
            tail.trim_end_matches(['.', '!', ',']),
            "пропусти"
                | "пропустите"
                | "исключи"
                | "исключите"
                | "убери"
                | "уберите"
        )
    });
    let tail_negative = key.split_whitespace().skip(1).any(|word| word == "не")
        && matches!(
            first,
            "ответ"
                | "черновик"
                | "записку"
                | "записка"
                | "справку"
                | "справка"
                | "отчет"
                | "сводку"
                | "сводка"
                | "заказы"
                | "объем"
                | "сумму"
        );
    let command = omitted
        || tail_negative
        || direct_followup(key)
        || matches!(
            first,
            "не" | "ни"
                | "без"
                | "бес"
                | "но"
                | "плюс"
                | "и"
                | "если"
                | "также"
                | "только"
                | "еще"
                | "нужен"
                | "нужна"
                | "нужны"
                | "учти"
                | "непиши"
                | "неделай"
                | "несохраняй"
                | "неготовь"
                | "несоздавай"
                | "неоткрывай"
        );
    command
        && key.split_whitespace().any(|word| {
            [
                "сумм",
                "объем",
                "заказ",
                "заявк",
                "заявок",
                "ответ",
                "чернов",
                "записк",
                "справк",
                "сводк",
                "сводок",
                "записок",
                "справок",
                "обзор",
                "отчет",
                "показател",
                "выручк",
                "проект",
                "район",
                "бригад",
                "отправ",
            ]
            .iter()
            .any(|stem| word.starts_with(stem))
        })
}

fn addressed(key: &str) -> bool {
    [
        "учебная почта",
        "учебная смена",
        "разбери учебное письмо",
        "проверь учебную почту",
    ]
    .iter()
    .any(|prefix| {
        key.strip_prefix(prefix).is_some_and(|tail| {
            tail.starts_with([' ', '.', ':', '!'])
                && !tail.trim_matches([' ', '.', ':', '!']).is_empty()
        })
    })
}
impl crate::App {
    pub(crate) fn route_office(&mut self, text: &str, key: &str, spoken: bool) -> bool {
        let window = self.work.outline.voice.take();
        if text.contains('?') {
            self.work.outline.dictation = None;
            return false;
        }
        if matches!(
            key,
            "стоп" | "остановись" | "останови смену" | "останови учебную смену" | "отмени задание"
        ) && (self.work.in_progress() || self.work.outline.open || self.work.rehearsal.is_some())
        {
            self.stop_work();
            self.work.notice = "Остановлено. Новых действий не будет.".into();
            return true;
        }
        let adjacent = spoken && continuation(key);
        if adjacent && self.work.extend_dictation(self.state.closed_turn, text) {
            return true;
        }
        if adjacent {
            if let Some(VoiceWindow {
                id,
                start,
                prefix: Some((_, Some(prefix))),
                ..
            }) = window
            {
                if id == self.state.closed_turn && start.elapsed() < Duration::from_secs(25) {
                    let joined = format!("{prefix} {text}");
                    if !self.work.offer(&joined) {
                        self.state.warning = LOCKED.into();
                    } else if self.work.outline.open {
                        self.work.outline.dictation = Some(Dictation {
                            turn: id,
                            end: Instant::now(),
                            next: None,
                            count: 2,
                        });
                    }
                    return true;
                }
            }
        }
        // Если в соседнем фрагменте была ещё команда без знакомого
        // объекта, она может относиться к обычному чату. Не добавляем
        // её молча и не разрешаем запуск неполной предыдущей версии.
        if spoken
            && direct_followup(key)
            && self
                .work
                .outline
                .dictation
                .as_ref()
                .is_some_and(|d| d.next.is_some_and(|(id, _)| id == self.state.closed_turn))
        {
            self.work.finish_dictation();
            self.work.notice = "Уточни вторую часть задания. Проверь текст перед повторным разбором. Выполнение не начато.".into();
            return true;
        }
        // Посторонний запрос не меняет существующее предложение.
        self.work.outline.dictation = None;
        if !addressed(key) && !(spoken && matches!(key, "учебная почта" | "учебная смена"))
        {
            return false;
        }
        if !self.work.offer(text) {
            self.state.warning = LOCKED.into();
        } else if spoken && self.work.outline.open {
            self.work.outline.dictation = Some(Dictation {
                turn: self.state.closed_turn,
                end: Instant::now(),
                next: None,
                count: 1,
            });
        }
        true
    }
}
impl Deskwork {
    pub(crate) fn folder_audio(&mut self, generation: Option<u64>, idle: bool) {
        self.sheet.folder_audio(generation, idle);
    }
    pub(crate) fn private_folder_turn(&self, turn: u64, generation: u64) -> bool {
        self.folder_turn == Some((turn, generation))
    }
    pub(crate) fn row_armed(&self) -> bool {
        self.sheet.row_armed()
    }
    pub(crate) fn awaiting_dictation(&self) -> bool {
        self.sheet.awaiting_title()
            || self.outline.voice.is_some()
            || self.outline.dictation.as_ref().is_some_and(|d| d.next.is_some())
    }
    pub(crate) fn finish_folder_input(
        &mut self,
        turn: u64,
        generation: u64,
        body: &str,
        row_vote: &serde_json::Value,
        on_page: bool,
    ) -> bool {
        if !self.private_folder_turn(turn, generation) {
            return false;
        }
        self.folder_turn = None;
        if on_page && self.picker.is_none() && self.pending.is_none() {
            self.sheet.finish_title(turn, generation, body, row_vote);
        } else {
            self.sheet.disarm_title();
        }
        true
    }
    pub(crate) fn finish_dictation(&mut self) {
        self.sheet.disarm_title();
        self.outline.voice = None;
        if self
            .outline
            .dictation
            .take()
            .is_some_and(|d| d.next.is_some())
        {
            if self.pending.as_ref().is_some_and(|p| p.op == "office_plan") {
                self.pending = None;
            }
            self.outline.plan = None;
            self.outline.scheduled = false;
            self.notice =
                "Продолжение не распознано. Проверь текст перед повторным разбором.".into();
        }
    }
    fn expire_dictation(&mut self) {
        if self
            .outline
            .dictation
            .as_ref()
            .and_then(|d| d.next)
            .is_some_and(|(_, at)| at.elapsed() >= Duration::from_secs(25))
        {
            self.finish_dictation();
        }
    }
    pub(crate) fn office_partial(&mut self, turn: u64, body: &str) {
        if let Some(voice) = self.outline.voice.as_mut().filter(|v| v.id == turn) {
            let key = body.trim().to_lowercase().replace('ё', "е");
            voice.addressed =
                addressed(&key) || matches!(key.as_str(), "учебная почта" | "учебная смена");
        }
    }
    pub(crate) fn office_late_prefix(&mut self, turn: u64, body: &str) {
        if self.outline.open
            || !self.plan_idle()
            || body.contains('?')
            || body.chars().count() > 480
        {
            return;
        }
        let Some(voice) = self.outline.voice.as_mut() else {
            return;
        };
        let Some((previous, value)) = &mut voice.prefix else {
            return;
        };
        if *previous != turn
            || value.is_some()
            || voice.start.elapsed() > Duration::from_millis(1100)
        {
            return;
        }
        let command = body.trim().to_lowercase().replace('ё', "е");
        if addressed(&command) || matches!(command.as_str(), "учебная почта" | "учебная смена")
        {
            *value = Some(body.trim().to_owned());
        }
    }
    pub(crate) fn office_voice_start(&mut self, turn: u64, generation: u64) {
        if self.sheet.start_title(turn, generation) {
            self.folder_turn = Some((turn, generation));
            return;
        }
        let previous = self.outline.voice.take();
        if !self.outline.open && self.plan_idle() {
            let prefix = previous
                .filter(|p| {
                    p.addressed
                        && p.generation == generation
                        && p.id.checked_add(1) == Some(turn)
                        && p.start.elapsed() < Duration::from_secs(25)
                })
                .map(|p| (p.id, None));
            self.outline.voice = Some(VoiceWindow {
                id: turn,
                generation,
                start: Instant::now(),
                prefix,
                addressed: false,
            });
        }
        if let Some(d) = &mut self.outline.dictation {
            if d.turn.checked_add(1) == Some(turn)
                && d.next.is_none()
                && d.count < 5
                && d.end.elapsed() < Duration::from_millis(1100)
            {
                d.next = Some((turn, Instant::now()));
            } else {
                self.finish_dictation();
            }
        }
    }
    fn extend_dictation(&mut self, turn: u64, text: &str) -> bool {
        self.expire_dictation();
        let Some(d) = self.outline.dictation.as_mut() else {
            return false;
        };
        if !d
            .next
            .is_some_and(|(next, at)| next == turn && at.elapsed() < Duration::from_secs(25))
        {
            return false;
        }
        if self.pending.as_ref().is_some_and(|p| p.op == "office_plan") {
            self.pending = None;
        }
        self.outline.plan = None;
        self.outline.scheduled = false;
        if self.outline.input.chars().count() + text.chars().count() + 1 > 480 {
            self.finish_dictation();
            self.notice =
                "Диктовка длиннее 480 символов. Проверь текст перед новым разбором.".into();
            return true;
        }
        self.outline.input.push(' ');
        self.outline.input.push_str(text);
        d.turn = turn;
        d.count += 1;
        d.next = None;
        d.end = Instant::now();
        self.outline.scheduled = true;
        self.notice.clear();
        true
    }
    #[cfg(test)]
    pub(super) fn proposed(&self) -> Option<Value> {
        self.outline.plan.map(|plan| json!(plan))
    }
    fn plan_idle(&self) -> bool {
        self.session.is_none()
            && !self.in_progress()
            && !self.edge.expanded
            && !self.sheet.expanded
            && self.rehearsal.is_none()
            && self.picker.is_none()
            && !self.confirm
    }
    fn offer(&mut self, text: &str) -> bool {
        if !self.plan_idle()
            || self.outline.open && (!self.outline.input.is_empty() || self.outline.plan.is_some())
        {
            return false;
        }
        if text.chars().count() > 480 {
            self.notice = "Уточни запрос в пределах 480 символов.".into();
            return true;
        }
        self.outline = Outline {
            open: true,
            input: text.to_owned(),
            scheduled: true,
            plan: None,
            dictation: None,
            voice: None,
        };
        self.notice.clear();
        true
    }
    fn request_outline(&mut self) -> Option<Value> {
        if !self.outline.open
            || !self.plan_idle()
            || self.outline.input.trim().is_empty()
            || self.outline.plan.is_some()
        {
            return None;
        }
        self.outline.scheduled = false;
        self.begin(
            "office_plan",
            json!({"seed":self.edge.seed(),"text":self.outline.input}),
            String::new(),
        )
    }
    pub(super) fn submit_outline(&mut self) -> Option<Value> {
        if self.outline.scheduled {
            self.request_outline()
        } else {
            None
        }
    }
    pub(super) fn accept_outline(&mut self, v: &Value) -> Result<(), &'static str> {
        if !self.outline.open
            || !self.plan_idle()
            || self.outline.plan.is_some()
            || self.outline.input.is_empty()
            || v["office_plan"].get("condition").is_none()
        {
            return Err(BAD);
        }
        let plan: Plan = serde_json::from_value(v["office_plan"].clone()).map_err(|_| BAD)?;
        if !plan.valid(self.edge.seed()) {
            return Err(BAD);
        }
        self.outline.plan = Some(plan);
        Ok(())
    }
    pub(super) fn plan_ui(&mut self, ui: &mut Ui, free: bool) -> Option<Value> {
        self.expire_dictation();
        let mut msg = None;
        egui::ScrollArea::vertical().id_salt("office-outline").auto_shrink([false,false]).show(ui,|ui|{
            ui.horizontal_wrapped(|ui|{
                badge(ui,"Только учебные данные",LILAC,PLUM);
                ui.label(title("Смена по инструкции",18.,INK));
                if key(ui,"К заданиям",false) {
                    if self.pending.as_ref().is_some_and(|p|p.op=="office_plan"){
                        self.pending=None;
                    }
                    self.outline=Default::default();
                    self.notice.clear();
                }
            });
            if !self.outline.open {return;}
            ui.label(text("Продиктуй задание со слов «Учебная почта» или напиши здесь. Поддерживаются заказы, объём и сумма.",14.,MUTE));
            ui.add_space(4.);
            if let Some(plan)=self.outline.plan {
                ui.label(text(&self.outline.input,15.,INK));
                ui.add_space(5.);
                plan.show(ui);
                let listening=self.outline.dictation.as_ref().is_some_and(|d|d.next.is_some());
                if listening {ui.label(text("Слушаю продолжение задания…",14.,MINT));}
                let enabled=!listening&&free&&self.plan_idle()&&self.edge.available()&&self.sheet.available()&&plan.valid(self.edge.seed());
                ui.horizontal_wrapped(|ui|{
                    if ui.add_enabled_ui(enabled,|ui|primary(ui,"Выполнить в учебной папке")).inner {
                        self.outline=Default::default();
                        self.edge.start_plan(ui.ctx(),plan);
                    }
                    if key(ui,"Изменить задание",false){
                        self.outline.plan=None;
                        self.finish_dictation();
                    }
                });
            } else {
                let busy=self.pending.is_some()||self.outline.scheduled;
                if ui.add_enabled(!busy,egui::TextEdit::multiline(&mut self.outline.input).desired_rows(4).desired_width(f32::INFINITY).char_limit(480).hint_text(EXAMPLE)).changed(){
                    self.finish_dictation();
                    self.notice.clear();
                }
                ui.horizontal_wrapped(|ui|{
                    if ui.add_enabled_ui(!busy&&free&&!self.outline.input.trim().is_empty(),|ui|primary(ui,"Показать план")).inner {
                        msg=self.request_outline();
                    }
                    if ui.add_enabled_ui(!busy,|ui|key(ui,"Подставить пример",false)).inner {
                        self.outline.input=EXAMPLE.to_owned();
                        self.finish_dictation();
                        self.notice.clear();
                    }
                    if ui.add_enabled_ui(!busy,|ui|key(ui,"Очистить",false)).inner {
                        self.outline.input.clear();
                        self.finish_dictation();
                        self.notice.clear();
                    }
                });
                if busy {ui.label(text("Жду локальный разбор задания…",14.,MINT));}
                ui.label(text("Проекты — Сирень, Каскад, Факел, Ирис, Ладога, Парус, Клевер, Линия. Группировка по районам или бригадам.",14.,MUTE));
                ui.label(text("Черновик можно привязать к одному порогу. Например, «Подготовь черновик, если сумма выше 100 000».",14.,MUTE));
            }
            ui.label(text("F9 прерывает выполнение. Браузер открывает только собственную учебную страницу.",13.,MUTE));
        });
        msg
    }
}

#[cfg(test)]
#[path = "../../tests/deskwork/plan.rs"]
mod tests;
