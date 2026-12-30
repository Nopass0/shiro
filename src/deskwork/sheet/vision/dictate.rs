//! Названия и ограниченное условие по текущей таблице. Расшифровка
//! предлагает редактируемую строку. Снимок запрашивается отдельно.
use super::*;

const LIFETIME: Duration = Duration::from_secs(25);
const AGAIN: &str = "Не все названия однозначны. Повтори или введи вручную.";
const CHECK: &str = "Проверь фразу ниже.";
const STOP: &str = "Диктовка остановлена. Можно повторить.";

#[derive(PartialEq)]
struct Target {
    path: PathBuf,
    digest: String,
    sheet: usize,
    csv: Csv,
}

impl Target {
    fn bind(plan: &Check) -> Self {
        Self {
            path: plan.source.path().to_owned(),
            digest: plan.source.digest(),
            sheet: plan.view.sheet,
            csv: plan.csv,
        }
    }
}

struct Listening {
    target: Target,
    since: Instant,
    turn: Option<u64>,
}

struct Offer {
    target: Target,
    phrase: String,
    ids: Option<Vec<usize>>,
}

#[derive(Default)]
pub(super) struct Voice {
    generation: Option<u64>,
    idle: bool,
    waiting: Option<Listening>,
    offer: Option<Offer>,
    notice: &'static str,
}

fn count(token: &str) -> Option<usize> {
    Some(match token {
        "один" | "одну" | "одно" => 1,
        "два" | "две" => 2,
        "три" => 3,
        "четыре" => 4,
        "пять" => 5,
        "шесть" => 6,
        "семь" => 7,
        "восемь" => 8,
        "девять" => 9,
        "десять" => 10,
        v => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=10).contains(n) && n.to_string() == v)?,
    })
}

fn rank(words: &[&str]) -> Option<String> {
    let (unit, rule) = match words {
        ["итоги" | "суммы", "в", u, rule @ ..] => (*u, rule),
        [rule @ .., "итога" | "итогов" | "итог" | "сумм" | "суммы" | "сумму", "в", u] => {
            (*u, rule)
        }
        _ => return None,
    };
    let sign = match unit {
        "рублях" => "₽",
        "евро" => "€",
        "долларах" => "$",
        "штуках" => "шт",
        _ => return None,
    };
    let (quantity, qualifier) = match rule {
        [n, "самых" | "самый" | "самую" | "самые", adjective] => {
            (*n, *adjective)
        }
        [n, "наибольших" | "наибольшие" | "максимальных"] => {
            (*n, "больших")
        }
        [n, "наименьших" | "наименьшие" | "минимальных"] => {
            (*n, "маленьких")
        }
        ["наибольшие", n] => (*n, "больших"),
        ["наименьшие", n] => (*n, "маленьких"),
        _ => return None,
    };
    let direction = match qualifier {
        "больших" | "большую" | "большой" | "крупных" | "большие" | "крупные" => {
            "наибольшие"
        }
        "маленьких" | "маленькую" | "маленький" | "малых" | "маленькие" | "малые" => {
            "наименьшие"
        }
        _ => return None,
    };
    Some(format!("Итоги {sign} {direction} {}", count(quantity)?))
}

fn parse(body: &str, view: &Overview) -> Option<(String, Option<Vec<usize>>)> {
    if body.len() > 512
        || !body.chars().all(|c| {
            c == ' '
                || c.is_ascii_digit()
                || c.is_ascii_alphabetic()
                || matches!(c,'а'..='я'|'А'..='Я'|'ё'|'Ё')
        })
    {
        return None;
    }
    let normalized = body.to_lowercase().replace('ё', "е");
    let words = normalized.split_whitespace().collect::<Vec<_>>();
    let words = match words.as_slice() {
        ["проверь" | "сверь" | "пересчитай" | "сравни" | "отметь" | "выбери" | "проверить", rest @ ..] => {
            rest
        }
        rest => rest,
    };
    if let Some(phrase) = rank(words) {
        let command = phrase.to_lowercase();
        let test = amount::Filter::parse(&command).ok()??;
        test.complete(view).ok()?;
        test.unambiguous(&view.columns).ok()?;
        return Some((phrase, None));
    }
    let words = match words {
        ["столбцы" | "столбец" | "поля" | "колонки" | "колонку", rest @ ..] => {
            rest
        }
        rest => rest,
    };
    if words.is_empty()
        || words.iter().any(|w| {
            matches!(
                *w,
                "не" | "без"
                    | "нет"
                    | "или"
                    | "кроме"
                    | "все"
                    | "всё"
                    | "отправь"
                    | "запиши"
                    | "сохрани"
                    | "стоп"
                    | "письмо"
                    | "покажи"
                    | "итоги"
                    | "отмена"
                    | "переведи"
                    | "оплати"
            )
        })
    {
        return None;
    }
    let fields = words
        .split(|word| *word == "и")
        .map(|field| {
            if !(1..=5).contains(&field.len()) {
                return None;
            }
            let name = field.join(" ");
            (name.chars().count() >= 2).then_some(name)
        })
        .collect::<Option<Vec<_>>>()?;
    let ids = follow::targets(view, &fields)?;
    if ids.iter().any(|id| {
        !view
            .columns
            .iter()
            .any(|c| c.index == *id && c.bad == 0 && c.present > 0)
    }) {
        return None;
    }
    let query = format!("Сверь {}", fields.join(" и "));
    (query.chars().count() <= 220).then_some((query, Some(ids)))
}

impl Voice {
    fn expired(&self) -> bool {
        self.waiting
            .as_ref()
            .is_some_and(|s| s.since.elapsed() >= LIFETIME)
    }
    fn arm(&mut self, plan: &Check) {
        if self.generation.is_some()
            && self.idle
            && self.waiting.is_none()
            && plan.selected.is_empty()
            && plan.view.document.is_none()
        {
            self.notice = "";
            self.waiting = Some(Listening {
                target: Target::bind(plan),
                since: Instant::now(),
                turn: None,
            });
        }
    }
    pub(super) fn abort(&mut self) {
        if self.waiting.take().is_some() {
            self.notice = STOP;
        }
    }
    pub(super) fn clear(&mut self) {
        self.waiting = None;
        self.notice = "";
        self.offer = None;
    }
    pub(super) fn matches(&self, ids: &[usize]) -> bool {
        self.offer
            .as_ref()
            .and_then(|offer| offer.ids.as_deref())
            .is_none_or(|expected| ids == expected)
    }
    pub(super) fn current(&self, query: &str, plan: &Check) -> bool {
        self.offer
            .as_ref()
            .is_none_or(|offer| offer.phrase == query && offer.target == Target::bind(plan))
    }
    pub(super) fn manual_confirmation(&self) -> bool {
        self.offer.is_some()
    }
}

impl Selection {
    pub(in crate::deskwork::sheet) fn awaiting_columns(&self) -> bool {
        self.voice.waiting.is_some()
    }
    pub(in crate::deskwork::sheet) fn columns_audio(
        &mut self,
        generation: Option<u64>,
        idle: bool,
    ) {
        if self.voice.generation != generation || self.voice.expired() {
            self.voice.abort();
        }
        self.voice.generation = generation;
        self.voice.idle = idle;
    }
    pub(in crate::deskwork::sheet) fn cancel_columns(&mut self) {
        self.voice.abort();
    }
    pub(in crate::deskwork::sheet) fn start_columns(&mut self, turn: u64, generation: u64) -> bool {
        if !self.awaiting_columns() {
            return false;
        }
        if turn == 0 || self.voice.generation != Some(generation) || self.voice.expired() {
            self.voice.abort();
        } else if let Some(wait) = self.voice.waiting.as_mut() {
            if wait.turn.replace(turn).is_some() {
                self.voice.abort();
            }
        }
        true
    }
    pub(in crate::deskwork::sheet) fn finish_columns(
        &mut self,
        turn: u64,
        generation: u64,
        body: &str,
        plan: Option<&Check>,
    ) {
        let wait = self.voice.waiting.take();
        self.voice.notice = STOP;
        let (Some(wait), Some(plan)) = (wait, plan) else {
            return;
        };
        if self.busy()
            || !self.query.is_empty()
            || !plan.selected.is_empty()
            || wait.turn != Some(turn)
            || wait.since.elapsed() >= LIFETIME
            || self.voice.generation != Some(generation)
            || wait.target != Target::bind(plan)
        {
            return;
        }
        let Some((phrase, ids)) = parse(body, &plan.view) else {
            self.voice.notice = AGAIN;
            return;
        };
        self.revoke_preview();
        self.correction.invalidate();
        self.query = phrase.clone();
        self.voice.offer = Some(Offer {
            target: wait.target,
            phrase,
            ids,
        });
        self.voice.notice = CHECK;
    }
    pub(in crate::deskwork::sheet) fn column_button(&mut self, ui: &mut Ui, plan: &Check) {
        if !plan.selected.is_empty() {
            return;
        }
        // Между запросом кадра и ответом OCR не сдвигаем строки.
        // На узком экране исчезновение перенесённой подписи меняет их y.
        if self.voice.manual_confirmation() {
            if ui
                .add_enabled_ui(!self.busy(), |ui| key(ui, "Очистить фразу", false))
                .inner
            {
                self.query.clear();
                self.voice.clear();
            } else {
                ui.label(text(CHECK, 13., MINT))
                    .on_hover_text("Для проверки заголовков нажми «Выбрать по окну».");
            }
        } else if self.busy() {
            return;
        } else if self.awaiting_columns() {
            if key(ui, "Отменить диктовку", false) {
                self.voice.abort();
            }
            ui.label(text("Слушаю названия через «и»…", 13., MINT));
            ui.ctx().request_repaint_after(Duration::from_secs(1));
        } else if self.query.is_empty() && self.voice.generation.is_some() {
            let button = ui.add_enabled_ui(self.voice.idle, |ui| key(ui, "Назвать столбцы", false));
            button.response.on_hover_text("Одна фраза. Например, «Проверь сумму и возвраты» или «Итоги в рублях, два самых больших». Сначала покажу текст.");
            if button.inner {
                self.voice.arm(plan);
                ui.ctx().request_repaint();
            }
            if !self.voice.notice.is_empty() {
                ui.label(text(self.voice.notice, 13., MUTE));
            }
        }
    }
}

#[cfg(test)]
impl Sheet {
    pub(in crate::deskwork) fn columns_review(&self) -> Option<serde_json::Value> {
        let state = &self.vision;
        if state.awaiting_columns() {
            return None;
        }
        if state.voice.notice == AGAIN {
            return Some(serde_json::Value::Null);
        }
        let offered = state.voice.offer.as_ref()?;
        let plan = self.preview.as_ref()?;
        if state.busy()
            || !plan.selected.is_empty()
            || self.job.is_some()
            || self.saved.is_some()
            || !state.voice.current(&state.query, plan)
        {
            return None;
        }
        Some(json!({"query":offered.phrase,"confirmed":false}))
    }
}

#[cfg(test)]
#[path = "../../../../tests/deskwork/sheet_columns.rs"]
mod tests;
