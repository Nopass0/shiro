//! Выбор по кадру своего окна. Модели видны только пиксели и фраза.
//! Геометрия egui служит для проверки уже полученной точки перед отметкой.
use super::*;
pub(super) mod amount;
mod dictate;
mod follow;
pub(super) use follow::Next;
mod correction;
pub(super) use correction::Ticket;
mod scroll;
mod session;
use crate::theme::{key, text, MINT, MUTE};
use egui::{
    pos2, ColorImage, Event, Id, Rect, Response, TextEdit, Ui, UserData, ViewportCommand,
    ViewportId,
};
use image::{
    codecs::png::{CompressionType, FilterType, PngEncoder},
    ExtendedColorType, ImageEncoder,
};
use sha2::{Digest, Sha256};

const CHANGED: &str = "Вид окна изменился. Проверь список и повтори выбор.";
const INCOMPLETE: &str =
    "Не получилось собрать все строки. Увеличь окно или выбери столбцы вручную.";
const MISMATCH: &str = "Не удалось подтвердить подписи и точки нажатий. Отметь столбцы вручную.";
const UNAVAILABLE: &str = "Не удалось получить ответ модели. Отметь столбцы вручную.";
const NOTE: &str =
    "Длинный список пролистаю сама. После выбора проверь отметки. Файл автоматически не сохраняется.";

#[derive(Default, PartialEq, Clone)]
pub(super) struct Rows {
    boxes: Vec<(usize, Rect, Rect)>,
    clipped: bool,
}
impl Rows {
    pub(super) fn record(&mut self, ui: &Ui, index: usize, response: &Response) {
        let (_, icon) = ui.spacing().icon_rectangles(response.rect);
        self.boxes.push((index, response.rect, icon));
        self.clipped |= !ui.clip_rect().contains_rect(response.rect);
    }
    // Расширяем область снимка до отрисованного числа, оставляя
    // пиксели самого флажка единственной разрешённой точкой выбора.
    pub(super) fn include_total(&mut self, ui: &Ui, total: &Response) {
        if let Some((_, row, _)) = self.boxes.last_mut() {
            *row = row.union(total.rect);
            self.clipped |= !ui.clip_rect().contains_rect(*row);
        }
    }
    fn bounds(&self) -> Result<Rect, &'static str> {
        if self.clipped || self.boxes.is_empty() {
            return Err(INCOMPLETE);
        }
        let bounds = self
            .boxes
            .iter()
            .fold(Rect::NOTHING, |area, (_, r, _)| area.union(*r));
        Ok(bounds.expand(7.))
    }
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Hit {
    x: u32,
    y: u32,
    label: String,
    #[serde(default)]
    unit: String,
    score: f32,
    #[serde(default)]
    value: Option<i64>,
    #[serde(default)]
    selected: Option<bool>,
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
struct Reply {
    reason: String,
    hits: Vec<Hit>,
}

fn fold(label: &str) -> String {
    label
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| match c {
            'а' => 'a',
            'в' => 'b',
            'е' | 'ё' => 'e',
            'к' => 'k',
            'м' => 'm',
            'н' => 'h',
            'о' => 'o',
            'р' => 'p',
            'с' => 'c',
            'т' => 't',
            'у' => 'y',
            'х' => 'x',
            'і' => 'i',
            'ј' => 'j',
            c => c,
        })
        .collect()
}
fn money_unit(label: &str) -> Option<char> {
    let text = label.trim_end().to_lowercase();
    let mut signs = text
        .chars()
        .filter(|c| matches!(c, '₽' | '€' | '$' | '%' | '£' | '¥' | '₴' | '₸' | '₹'));
    let first = signs.next();
    if signs.next().is_some() {
        return Some('?');
    }
    if first.is_some() {
        return first;
    }
    match text
        .trim_end_matches(['.', ','])
        .split_whitespace()
        .last()?
    {
        "руб" | "rub" => Some('₽'),
        "eur" | "евро" => Some('€'),
        "usd" => Some('$'),
        _ => None,
    }
}
fn numeric_parts(text: &str) -> Vec<String> {
    let mut numbers = Vec::new();
    let mut digits = String::new();
    let mut iter = text.chars().peekable();
    while let Some(c) = iter.next() {
        if c.is_ascii_digit()
            || matches!(c, '+' | '-' | '−' | '.' | ',' | ':' | '/')
                && iter.peek().is_some_and(|n| n.is_ascii_digit())
                && (!digits.is_empty() || matches!(c, '+' | '-' | '−'))
        {
            digits.push(if c == '−' { '-' } else { c });
        } else if !digits.is_empty() {
            numbers.push(std::mem::take(&mut digits));
        }
    }
    if !digits.is_empty() {
        numbers.push(digits);
    }
    numbers
}
fn agrees(visible: &str, observed: &str) -> bool {
    let expected = fold(visible);
    let read = fold(observed);
    let unit = money_unit(observed);
    !expected.is_empty()
        && unit != Some('?')
        && (unit.is_none() || unit == money_unit(visible))
        && numeric_parts(visible) == numeric_parts(observed)
        && (expected == read
            || visible.trim_end().ends_with('₽') && read.strip_suffix('p') == Some(&expected))
}

#[derive(PartialEq, Debug)]
struct Proof {
    width: u32,
    height: u32,
    left: u32,
    top: u32,
    scale: f32,
    hash: [u8; 32],
}

impl Proof {
    fn crop(image: &ColorImage, rect: Rect, scale: f32) -> Result<(Proof, Vec<u8>), &'static str> {
        if !rect.is_positive()
            || !rect.is_finite()
            || !(0.5..=6.).contains(&scale)
            || rect.left() < 0.
            || rect.top() < 0.
        {
            return Err(INCOMPLETE);
        }
        let left = (rect.left() * scale).floor() as u32;
        let top = (rect.top() * scale).floor() as u32;
        let right = (rect.right() * scale).ceil() as u32;
        let bottom = (rect.bottom() * scale).ceil() as u32;
        let width = right - left;
        let height = bottom - top;
        if !(8..=4096).contains(&width)
            || !(8..=4096).contains(&height)
            || width * height > 2_500_000
            || right as usize > image.width()
            || bottom as usize > image.height()
        {
            return Err(INCOMPLETE);
        }
        let mut bytes = Vec::with_capacity((width * height * 3) as usize);
        for y in top..bottom {
            let start = y as usize * image.width() + left as usize;
            for c in &image.pixels[start..start + width as usize] {
                bytes.extend_from_slice(&[c.r(), c.g(), c.b()]);
            }
        }
        let hash = Sha256::digest(&bytes).into();
        Ok((
            Self {
                width,
                height,
                left,
                top,
                scale,
                hash,
            },
            bytes,
        ))
    }
    fn validate(
        &self,
        rows: &Rows,
        columns: &[Column],
        hits: &[Hit],
    ) -> Result<Vec<usize>, &'static str> {
        if rows.clipped || hits.is_empty() || hits.len() > 10 || rows.boxes.len() != columns.len() {
            return Err(MISMATCH);
        }
        let mut ids = Vec::with_capacity(hits.len());
        for hit in hits {
            if hit.x >= self.width
                || hit.y >= self.height
                || hit.value.is_some()
                || hit.selected.is_some()
                || !(0.82..=1.).contains(&hit.score)
                || !plain(&hit.label, 100)
            {
                return Err(MISMATCH);
            }
            let point = pos2(
                (self.left + hit.x) as f32 / self.scale,
                (self.top + hit.y) as f32 / self.scale,
            );
            let mut targets = rows
                .boxes
                .iter()
                .filter(|(_, _, icon)| icon.contains(point));
            let Some((id, _, _)) = targets.next() else {
                return Err(MISMATCH);
            };
            let mut matching = columns.iter().filter(|c| agrees(&c.name, &hit.label));
            let Some(column) = matching.next() else {
                return Err(MISMATCH);
            };
            let explicit = !hit.unit.is_empty();
            let currency = money_unit(&column.name);
            if targets.next().is_some()
                || matching.next().is_some()
                || *id != column.index
                || explicit
                    && (!matches!(hit.unit.as_str(), "₽" | "€" | "$" | "%")
                        || hit.unit.chars().next() != currency
                        || money_unit(&hit.label) != currency)
                || columns.iter().any(|c| {
                    c.index != column.index
                        && fold(&c.name) == fold(&column.name)
                        && (!explicit || money_unit(&c.name) == currency)
                })
                || column.bad != 0
                || ids.contains(id)
            {
                return Err(MISMATCH);
            }
            ids.push(*id);
        }
        ids.sort_unstable();
        Ok(ids)
    }
    fn verify(
        &self,
        command: &str,
        rows: &Rows,
        columns: &[Column],
        hits: &[Hit],
    ) -> Result<Vec<usize>, &'static str> {
        if let Some(test) = amount::Filter::parse(command)? {
            test.validate(self, rows, columns, hits)
        } else {
            self.validate(rows, columns, hits)
        }
    }
}

fn infer(
    worker: session::Reader,
    query: String,
    proof: Proof,
    rgb: Vec<u8>,
    source: Snapshot,
    stop: Halt,
    global: Halt,
) -> Result<(Proof, Vec<Hit>), String> {
    stop.check()?;
    global.check()?;
    let mut png = Vec::new();
    PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Sub)
        .write_image(&rgb, proof.width, proof.height, ExtendedColorType::Rgb8)
        .map_err(|_| UNAVAILABLE)?;
    drop(rgb);
    if png.len() > 8 * 1024 * 1024 {
        return Err(INCOMPLETE.into());
    }
    let by_amount = amount::Filter::parse(&query)?.is_some();
    let input = serde_json::to_vec(&json!({"query":query,"png":STANDARD.encode(png)}))
        .map_err(|_| UNAVAILABLE)?;
    let result = worker
        .read(input, &stop, &global)
        .map_err(|_| UNAVAILABLE)?;
    if result.len() > if by_amount { 16384 } else { 8192 } {
        return Err(UNAVAILABLE.into());
    }
    let reply: Reply = serde_json::from_slice(&result).map_err(|_| UNAVAILABLE)?;
    match reply.reason.as_str() {
        "amount_query" => Err(amount::SYNTAX.into()),
        "amount_incomplete" => Err(amount::UNREADABLE.into()),
        "amount_empty" => Err(amount::EMPTY.into()),
        reason
            if !reply.hits.is_empty() && reason == if by_amount { "amount_ok" } else { "ok" } =>
        {
            // После работы модели повторно читаем именно выбранную копию.
            source.read(&stop)?;
            global.check()?;
            Ok((proof, reply.hits))
        }
        "missing" | "empty" => {
            Err("Не вижу все запрошенные названия. Уточни их или отметь вручную.".into())
        }
        "ambiguous" => Err("Нашла несколько похожих названий. Выбери нужное вручную.".into()),
        "query" | "uncertain" => {
            Err("Неясно, что выбрать. Укажи названия через «и» или запятую.".into())
        }
        _ => Err(UNAVAILABLE.into()),
    }
}

enum Step {
    Read(UserData),
    Thinking(JoinHandle<Result<(Proof, Vec<Hit>), String>>),
    Check(UserData, Proof, Vec<Hit>),
}
struct Request {
    rows: Rows,
    command: String,
    only_differences: bool,
    started: Instant,
    step: Step,
}
fn screenshot(ctx: &Context) -> UserData {
    let marker = UserData::new(());
    ctx.send_viewport_cmd(ViewportCommand::Screenshot(marker.clone()));
    marker
}
fn frame(
    ctx: &Context,
    marker: &UserData,
    rows: &Rows,
) -> Result<Option<(Proof, Vec<u8>)>, String> {
    let image = ctx.input(|i| {
        i.events.iter().find_map(|e| match e {
            Event::Screenshot {
                viewport_id,
                user_data,
                image,
            } if *viewport_id == ViewportId::ROOT && user_data == marker => Some(image.clone()),
            _ => None,
        })
    });
    let Some(image) = image else { return Ok(None) };
    Ok(Some(Proof::crop(
        &image,
        rows.bounds()?,
        ctx.pixels_per_point(),
    )?))
}

#[derive(Default)]
pub(super) struct Selection {
    query: String,
    voice: dictate::Voice,
    review: follow::Review,
    guided: bool,
    correction: correction::Adapt,
    worker: Option<session::Reader>,
    request: Option<Request>,
    sweep: Option<scroll::Sweep>,
    current_target: usize,
    stop: Halt,
    ctx: Option<Context>,
    highlight: Option<Instant>,
}

// Явный ограничитель раскрытия данных. Подпроцессу передаётся
// оставшаяся просьба о выборе колонок. Обратно расширить состав
// вложения модель не может.
fn split_scope(phrase: &str) -> Result<(String, bool), &'static str> {
    let normalized = phrase.to_lowercase().replace('ё', "е");
    let cleaned = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
    let s = cleaned.trim_end_matches(['.', '!', '?']);
    let prefixes = [
        "только расхождения по ",
        "в письмо только расхождения по ",
        "покажи только расхождения по ",
        "сверь только расхождения по ",
    ];
    let suffixes = [
        "в письмо только расхождения",
        "в черновик только расхождения",
        "в письме только расхождения",
        "вложи только расхождения",
        "только расхождения",
    ];
    let mut choice = s;
    let mut limited = false;
    for prefix in prefixes {
        if let Some(rest) = s.strip_prefix(prefix) {
            choice = rest;
            limited = true;
            break;
        }
    }
    if !limited {
        for suffix in suffixes {
            if let Some(rest) = s.strip_suffix(suffix) {
                if rest.ends_with([' ', ',', '.', ';']) {
                    choice = rest.trim_end_matches([' ', ',', '.', ';']);
                    limited = true;
                    break;
                }
            }
        }
    }
    if choice.is_empty()
        || choice.contains("расхожд")
        || choice.contains("письм")
        || choice.contains("черновик")
        || choice.contains("вложи")
    {
        return Err("Укажи названия, например «Только расхождения по сумме и заказам».");
    }
    Ok((choice.to_owned(), limited))
}

#[derive(Default, Clone, Copy, PartialEq)]
pub(super) enum Navigate {
    #[default]
    Idle,
    Column(usize),
    Save,
    Query,
}

impl Selection {
    pub(super) fn wants_word(&self) -> bool {
        self.review.request == Some(folder::Requested::Word)
    }
    pub(super) fn next_step(&self, plan: &Check) -> Next {
        if self.busy() {
            return Next::Manual;
        }
        self.review.decide(plan)
    }
    pub(super) fn revoke_preview(&mut self) {
        self.review = follow::Review::default();
    }
    pub(super) fn take_transfer(&mut self, plan: &Check) -> Option<Ticket> {
        if self.busy() {
            return None;
        }
        self.correction.take(plan)
    }
    pub(super) fn offer_transfer(&mut self, plan: &Check, ticket: Ticket) -> bool {
        self.correction.offer(plan, ticket)
    }
    pub(super) fn maintain(&mut self, ctx: &Context) {
        self.correction.maintain(ctx)
    }
    pub(super) fn begin_lesson(&mut self) {
        self.query = "Сверь заказы, объём и сумму".into();
        self.guided = true;
    }
    pub(super) fn begin_folder(&mut self, query: String) {
        self.query = query;
        self.guided = true;
    }
    pub(super) fn feedback(&mut self, ui: &mut Ui, plan: &mut Check, status: &mut String) -> bool {
        if self.busy() {
            return false;
        }
        let previous = plan.selected.clone();
        let allowed = self.correction.ui(ui, &self.query, plan, status);
        if plan.selected != previous {
            self.revoke_preview();
            self.current_target = 0;
            self.highlight = Some(Instant::now());
            ui.ctx().request_repaint();
            return false;
        }
        allowed
    }
    pub(super) fn navigate(&mut self, ui: &mut Ui, plan: &mut Check) -> Navigate {
        let mut target = Navigate::Idle;
        let n = plan.selected.len();
        if n == 0 {
            return target;
        }
        self.current_target = self.current_target.min(n - 1);
        ui.horizontal_wrapped(|ui| {
            let cursor = self.current_target;
            let id = plan.selected[cursor];
            let Some(item) = plan.view.columns.iter().find(|c| c.index == id) else {
                return;
            };
            if key(ui, "Снять отметки", false) {
                target = Navigate::Query;
            }
            if n > 1 && key(ui, "Назад по списку", false) {
                self.current_target = (cursor + n - 1) % n;
                target = Navigate::Column(plan.selected[self.current_target]);
            }
            let caption = format!("{} из {} · {}", cursor + 1, n, item.name);
            let selected = ui.add_sized(
                [ui.available_width().clamp(96., 186.), 23.],
                egui::Button::new(text(caption, 13., MINT)).truncate(),
            );
            if selected.clicked() {
                target = Navigate::Column(id);
            }
            selected.on_hover_text(format!("Показать «{}»", item.name));
            if n > 1 && key(ui, "Следующий", false) {
                self.current_target = (cursor + 1) % n;
                target = Navigate::Column(plan.selected[self.current_target]);
            }
            if key(ui, "К сохранению", false) {
                target = Navigate::Save;
            }
        });
        if target == Navigate::Query {
            self.cancel();
            plan.selected.clear();
        }
        if matches!(target, Navigate::Column(_)) {
            self.highlight = Some(Instant::now());
        }
        target
    }
    fn id() -> Id {
        Id::new("shiro-sheet-pixel-query")
    }
    pub(super) fn busy(&self) -> bool {
        self.guided || self.request.is_some() || self.sweep.is_some()
    }
    pub(super) fn sweeping(&self) -> bool {
        self.sweep.is_some()
    }
    pub(super) fn with_amounts(&self) -> bool {
        split_scope(&self.query).is_ok_and(|(q, _)| q.starts_with("итоги "))
    }
    pub(super) fn banner(&mut self, ui: &mut Ui) {
        if let Some(sweep) = &self.sweep {
            let msg = sweep.progress();
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(text(msg, 13., MINT));
                if key(ui, "Прервать просмотр", false) {
                    self.cancel();
                }
            });
        }
    }
    pub(super) fn manual(&mut self) {
        self.revoke_preview();
        self.voice.abort();
        self.guided = false;
        self.stop.stop();
        self.request = None;
        self.sweep = None;
        self.current_target = 0;
        self.highlight = None;
    }
    pub(super) fn cancel(&mut self) {
        if self.busy() {
            self.worker = None;
        }
        self.manual();
        self.correction.invalidate();
    }
    pub(super) fn clear(&mut self) {
        self.cancel();
        self.worker = None;
        self.correction = correction::Adapt::default();
        self.query.clear();
        self.voice.clear();
        if let Some(ctx) = self.ctx.take() {
            ctx.memory_mut(|m| m.surrender_focus(Self::id()));
            ctx.data_mut(|d| d.remove::<egui::text_edit::TextEditState>(Self::id()));
        }
    }
    pub(super) fn controls(&mut self, ui: &mut Ui, root: &Path, empty: bool) -> bool {
        let auto = std::mem::take(&mut self.guided);
        if !root.join("models/office_choice.npz").is_file() {
            return false;
        }
        self.ctx = Some(ui.ctx().clone());
        let busy = self.busy();
        let mut request = false;
        ui.horizontal_wrapped(|ui| {
            let w = (ui.available_width() - 267.).clamp(145., 460.);
            let input = ui.add_enabled(
                !busy,
                TextEdit::singleline(&mut self.query)
                    .id(Self::id())
                    .desired_width(w)
                    .char_limit(220)
                    .hint_text("Сверь заказы и сумму без объёма"),
            );
            let enter = input.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if input.changed(){
                self.correction.invalidate();
                self.revoke_preview();
                self.voice.clear();
            }
            if busy {
                if key(ui, "Отменить выбор", false) {
                    self.cancel();
                }
                ui.spinner();
            } else {
                let valid = empty && !self.query.trim().is_empty();
                let control = ui.add_enabled_ui(valid, |ui| key(ui, "Выбрать по окну", false));
                control.response.on_hover_text(NOTE);
                request = valid && (control.inner || !self.voice.manual_confirmation() && (enter || auto && !input.changed()));
                if empty {
                    ui.label(text("По сумме", 13., MINT)).on_hover_text(
                        "Во всех числовых заголовках нужна одна единица — ₽, €, $ или шт.\nНапример, «Итоги ₽ не меньше 1200,50» или «Итоги шт наибольшие 3».\nПоддерживаются больше, меньше, ровно, не меньше, не больше, наибольшие и наименьшие."
                    );
                } else {
                    ui.label(text("Сними отметки.", 12., MUTE));
                }
            }
        });
        request
    }
    pub(super) fn tick(
        &mut self,
        ui: &mut Ui,
        rows: Rows,
        request: bool,
        root: &Path,
        global: &Halt,
        plan: &mut Check,
    ) -> Option<String> {
        let ctx = ui.ctx();
        if let Some(start) = self.highlight {
            let elapsed = start.elapsed().as_secs_f32();
            if elapsed < 1.4 {
                for (id, _, icon) in &rows.boxes {
                    if plan.selected.contains(id) {
                        // Ореол вокруг флажка на пике анимации перекрывал
                        // первую букву. Полоса слева остаётся за пределами
                        // самого флажка и подписи при любом масштабе.
                        let x = icon.left() - 7.;
                        let y = icon.center().y;
                        let radius = 9. + 2. * (elapsed * 6.).sin();
                        ui.painter().line_segment(
                            [pos2(x, y - radius), pos2(x, y + radius)],
                            egui::Stroke::new(2.8_f32, MINT),
                        );
                    }
                }
                ctx.request_repaint_after(Duration::from_millis(18));
            } else {
                self.highlight = None;
            }
        }
        if request && !global.stopped() && plan.selected.is_empty() {
            if self.awaiting_columns() || !self.voice.current(&self.query, plan) {
                self.cancel();
                return Some(CHANGED.into());
            }
            self.correction.invalidate();
            let (command, only_differences) = match self.review.start(&self.query, plan) {
                Ok(request) => request,
                Err(msg) => return Some(msg.into()),
            };
            match amount::Filter::parse(&command) {
                Ok(None) => {}
                Ok(Some(test)) => {
                    if let Err(msg) = test.complete(&plan.view) {
                        return Some(msg.into());
                    }
                }
                Err(msg) => return Some(msg.into()),
            }
            self.stop.renew();
            self.current_target = 0;
            self.highlight = None;
            let worker = self
                .worker
                .get_or_insert_with(|| session::Reader::new(root));
            if rows.clipped {
                self.sweep = Some(scroll::Sweep::new(
                    worker.clone(),
                    command,
                    only_differences,
                    plan,
                ));
                ctx.request_repaint();
                return None;
            }
            if let Err(msg) = rows.bounds() {
                return Some(msg.into());
            }
            self.request = Some(Request {
                rows,
                command,
                only_differences,
                started: Instant::now(),
                step: Step::Read(screenshot(ctx)),
            });
            ctx.request_repaint_after(Duration::from_millis(20));
            return None;
        }
        if let Some(mut sweep) = self.sweep.take() {
            match sweep.advance(ui, rows, plan, &self.stop, global, &self.voice) {
                Err(msg) => {
                    self.cancel();
                    return Some(msg);
                }
                Ok(false) => {
                    self.sweep = Some(sweep);
                    return None;
                }
                Ok(true) => {
                    self.review.read(plan);
                    self.correction.observe(&self.query, plan);
                    self.highlight = Some(Instant::now());
                    ctx.request_repaint();
                    let note = if plan.only_differences {
                        " Для сводки оставлю только расхождения."
                    } else {
                        ""
                    };
                    return Some(format!(
                        "Просмотрела весь список. Выбрано столбцов — {}.{note} Проверь отметки.",
                        plan.selected.len()
                    ));
                }
            }
        }
        let mut current = self.request.take()?;
        if global.stopped()
            || self.stop.stopped()
            || current.rows != rows
            || !plan.selected.is_empty()
        {
            self.cancel();
            return Some(CHANGED.into());
        }
        if current.started.elapsed() > Duration::from_secs(28) {
            self.cancel();
            return Some("Не дождалась снимка или ответа. Отметь столбцы вручную.".into());
        }
        ctx.request_repaint_after(Duration::from_millis(42));
        let next: Result<Step, String> = match current.step {
            Step::Read(token) => match frame(ctx, &token, &rows) {
                Ok(None) => Ok(Step::Read(token)),
                Err(msg) => Err(msg),
                Ok(Some((proof, rgb))) => {
                    let worker = self
                        .worker
                        .clone()
                        .unwrap_or_else(|| session::Reader::new(root));
                    let source = plan.source.clone();
                    let query = current.command.clone();
                    let stop = self.stop.clone();
                    let global = global.clone();
                    let repaint = ctx.clone();
                    thread::Builder::new()
                        .name("shiro-pixel-choice".to_owned())
                        .spawn(move || {
                            let result = infer(worker, query, proof, rgb, source, stop, global);
                            repaint.request_repaint();
                            result
                        })
                        .map(Step::Thinking)
                        .map_err(|_| UNAVAILABLE.into())
                }
            },
            Step::Thinking(job) if job.is_finished() => match job.join() {
                Ok(Ok((proof, hits))) => Ok(Step::Check(screenshot(ctx), proof, hits)),
                Ok(Err(msg)) => Err(msg),
                Err(_) => Err(UNAVAILABLE.into()),
            },
            Step::Thinking(job) => Ok(Step::Thinking(job)),
            Step::Check(token, proof, hits) => match frame(ctx, &token, &rows) {
                Ok(None) => Ok(Step::Check(token, proof, hits)),
                Err(msg) => Err(msg),
                Ok(Some((latest, _))) if latest == proof => {
                    match proof.verify(&current.command, &rows, &plan.view.columns, &hits) {
                        Ok(ids)
                            if !self.stop.stopped()
                                && !global.stopped()
                                && self.voice.current(&self.query, plan)
                                && self.voice.matches(&ids) =>
                        {
                            plan.selected = ids;
                            plan.only_differences |= current.only_differences;
                            self.review.read(plan);
                            self.correction.observe(&self.query, plan);
                            self.highlight = Some(Instant::now());
                            ctx.request_repaint();
                            return Some(if plan.only_differences {
                                "Отметила по снимку. Для сводки оставлю только расхождения. Проверь выбор.".into()
                            } else {
                                "Отметила по снимку окна. Проверь выбор перед сохранением.".into()
                            });
                        }
                        _ => Err(MISMATCH.into()),
                    }
                }
                Ok(Some(_)) => Err(CHANGED.into()),
            },
        };
        match next {
            Ok(step) => {
                current.step = step;
                self.request = Some(current);
                None
            }
            Err(msg) => {
                self.cancel();
                Some(msg)
            }
        }
    }
}
impl Drop for Selection {
    fn drop(&mut self) {
        self.stop.stop();
    }
}

#[cfg(test)]
#[path = "../../../tests/deskwork/sheet_vision.rs"]
mod tests;
