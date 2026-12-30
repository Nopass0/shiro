//! Дополнительная очная проверка по одному явно выбранному источнику.
//! Суммы из книги не входят в запрос к зрению. Чужое окно доступно
//! только через существующую проверку F8, без разрешения на ввод.
use super::*;
use crate::{camera::document, desktop::Target};
use egui::{ColorImage, TextureHandle, TextureOptions};
use image::{
    codecs::png::{CompressionType, FilterType, PngEncoder},
    ExtendedColorType, ImageEncoder,
};

mod row_voice;
mod rows;

const LIMIT: usize = 8 * 1024 * 1024;
const BAD_IMAGE: &str = "Нужен обычный PNG или JPEG до 8 МБ и 16 Мп без прозрачности.";
const BAD_READ: &str = "Не удалось сверить кадр. Подбери более чёткий снимок.";
const BAD_WINDOW: &str = "Выбери окно через F8 и оставь документ видимым.";
const PAPER: &str = "Итог чека";

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum Mode {
    #[default]
    Document,
    Monitor,
    Paper,
    Fiscal,
}
impl Mode {
    fn code(self) -> &'static str {
        match self {
            Self::Document => "image",
            Self::Monitor => "monitor",
            Self::Paper => "receipt",
            Self::Fiscal => "fiscal",
        }
    }
    fn cashier(self) -> bool {
        matches!(self, Self::Paper | Self::Fiscal)
    }
}

#[derive(Clone)]
pub(in crate::deskwork::sheet) enum Action {
    File,
    Message,
    Rows,
    Window(Target),
    Devices,
    Camera(usize),
    #[cfg(test)]
    Path(PathBuf),
}
impl Action {
    pub(super) fn status(&self) -> &'static str {
        match self {
            Self::Devices => "Ищу камеры. Съёмка ещё не началась…",
            Self::Camera(_) => "Один кадр с выбранной камеры и проверка видимой суммы…",
            Self::Window(_) => "Проверяю сумму на кадре выбранного окна…",
            Self::Message => "Сверяю один PNG из выбранного письма…",
            Self::Rows => "Ищу строки с суммами в одном PNG из письма…",
            _ => "Проверяю сумму на выбранном снимке…",
        }
    }
}

struct ColumnRef {
    row: usize,
    name: String,
    unit: String,
    total: i64,
}
struct ResultView {
    preview: ColorImage,
    texture: Option<TextureHandle>,
    observed: i64,
    located: bool,
    unit: String,
    window: Option<Target>,
}

#[derive(Default)]
pub(super) struct Review {
    fields: Vec<ColumnRef>,
    pub(super) picture: bool,
    used_picture: bool,
    menu: rows::Menu,
    pick: Option<rows::Selection>,
    selected: usize,
    label: String,
    code: String,
    mode: Mode,
    dictation: row_voice::State,
    visible: bool,
    camera: bool,
    cameras: Vec<document::Choice>,
    device: Option<usize>,
    target: Option<Target>,
    attempted: bool,
    checked_by_user: bool,
    reason: String,
    result: Option<ResultView>,
}

impl crate::deskwork::Deskwork {
    pub(crate) fn receipt_inputs(&mut self, t: Option<&Target>, camera: bool) {
        let Some(report) = self.sheet.saved.as_mut() else {
            return;
        };
        let r = &mut report.statement.receipt;
        if !r.current(t) {
            self.sheet.spoken.invalidate();
        }
        r.ensure_current_window(t);
        if r.visible && !self.sheet.training_only {
            if t != r.target.as_ref() {
                r.dictation.cancel();
                r.target = t.cloned();
            }
            r.camera = camera;
        }
    }
}

impl Review {
    pub(super) fn current(&self, t: Option<&Target>) -> bool {
        self.result
            .as_ref()
            .and_then(|r| r.window.as_ref())
            .is_none_or(|old| Some(old) == t)
    }
    pub(super) fn cue(&self) -> Option<spoken::Cue> {
        use spoken::Cue;
        if !self.visible || !self.attempted {
            return None;
        }
        let field = self.fields.get(self.selected)?;
        let Some(out) = self.result.as_ref() else {
            return (!self.reason.is_empty() && self.reason != "Снимок не выбран.")
                .then_some(Cue::ReadAgain);
        };
        Some(if out.located {
            Cue::ReadAgain
        } else if out.unit.is_empty() || out.unit != field.unit {
            Cue::Currency
        } else if out.observed != field.total {
            Cue::Disagree
        } else if self.unrelated(field) {
            Cue::Fields
        } else {
            Cue::Amount
        })
    }
    fn ensure_current_window(&mut self, target: Option<&Target>) {
        // Смена F8 отменяет прежнюю сверку, даже если открыта страница
        // черновика или уже закрыта панель исходного снимка.
        if !self.current(target) {
            self.reset();
            self.reason = "Выбрано другое окно. Сделай новый кадр.".into();
        }
    }
    pub(super) fn new(columns: &[&Column], selected: &[usize]) -> Self {
        let fields = selected
            .iter()
            .filter_map(|n| columns.iter().find(|c| c.index == *n))
            .enumerate()
            .filter_map(|(row, c)| {
                if c.bad > 0 || !matches!(c.amount_unit.as_str(), "₽" | "$" | "€") {
                    return None;
                }
                let proof::Cell::Amount { cents } = proof::parse(&c.total)? else {
                    return None;
                };
                Some(ColumnRef {
                    row,
                    name: c.name.clone(),
                    unit: c.amount_unit.clone(),
                    total: cents,
                })
            })
            .collect();
        Self {
            fields,
            label: "Итого".into(),
            ..Self::default()
        }
    }
    pub(super) fn available(&self) -> bool {
        !self.fields.is_empty()
    }
    pub(super) fn enter(&mut self) {
        self.visible = true;
    }
    pub(super) fn visible(&self) -> bool {
        self.visible
    }
    pub(super) fn leave(&mut self) {
        self.visible = false;
        self.menu = Default::default();
        self.pick = None;
        self.dictation = Default::default();
        self.target = None;
        self.camera = false;
        self.cameras.clear();
        self.device = None;
    }
    fn query(&self) -> &str {
        if self.mode.cashier() {
            PAPER
        } else {
            self.label.trim()
        }
    }
    fn row_code(&self) -> Option<&str> {
        (!self.mode.cashier() && !self.code.is_empty()).then_some(self.code.as_str())
    }
    fn selection(&self) -> String {
        match self.row_code() {
            None => self.query().to_owned(),
            Some(code) => format!("{}#{code}", self.query()),
        }
    }
    fn ready(&self) -> bool {
        let query = self.query();
        !self.dictation.wait_for_input()
            && self
                .row_code()
                .is_none_or(|s| (4..=9).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit()))
            && (2..=48).contains(&query.chars().count())
            && query.split([' ', '-']).all(|s| {
                !s.is_empty()
                    && s.chars()
                        .all(|c| matches!(c,'A'..='Z'|'a'..='z'|'А'..='я'|'Ё'|'ё'))
            })
            && self
                .fields
                .get(self.selected)
                .is_some_and(|f| !self.mode.cashier() || f.unit == "₽")
    }
    fn reset(&mut self) {
        self.used_picture = false;
        self.menu = Default::default();
        self.result = None;
        self.checked_by_user = false;
        self.reason.clear();
    }
    fn edited(&mut self, feedback: &mut spoken::Spoken) {
        self.pick = None;
        // Номер меняется во время реплики. Даже подтверждённая пользователем
        // старая строка больше не подтверждает новую.
        self.dictation.clear();
        if self.attempted {
            feedback.invalidate();
        }
        self.reset();
    }
    // В реестре разные показатели могут совпадать до копейки. Для
    // произвольных названий связь оставляем на проверку человеку.
    fn unrelated(&self, field: &ColumnRef) -> bool {
        if self.row_code().is_none() && (!self.used_picture || self.mode.cashier()) {
            return false;
        }
        let label = self.query().to_lowercase();
        if matches!(
            label.as_str(),
            "итого" | "итог" | "сумма" | "всего" | "итого к оплате"
        ) {
            return false;
        }
        if self.used_picture
            && self.row_code().is_none()
            && matches!(
                label.as_str(),
                "к оплате"
                    | "итоговая сумма счета"
                    | "всего по счету"
                    | "итоговая сумма счёта"
                    | "всего по счёту"
            )
        {
            return false;
        }
        let name = field.name.to_lowercase();
        let name = name.trim();
        let plain = name
            .strip_suffix(&field.unit)
            .unwrap_or(name)
            .trim_end_matches(|c: char| c.is_whitespace() || c == ',');
        plain != label
    }
    fn exact(&self) -> bool {
        self.result.as_ref().is_some_and(|r| {
            self.fields
                .get(self.selected)
                .is_some_and(|f| f.unit == r.unit && f.total == r.observed && !self.unrelated(f))
        })
    }
    pub(super) fn blocked(&self) -> bool {
        (self.attempted || self.picture)
            && !(self.exact() && (!self.picture || self.used_picture))
            && !self.checked_by_user
    }
    pub(super) fn acknowledge(&mut self, ui: &mut Ui) {
        if self.picture && !self.used_picture {
            ui.label(text(
                "В письме один PNG. Его содержимое ещё не подтверждено.",
                14.,
                AMBER,
            ));
            ui.checkbox(
                &mut self.checked_by_user,
                text(
                    "Подготовить только итоги таблицы без проверки вложенного PNG.",
                    14.,
                    INK,
                ),
            );
            return;
        }
        if !self.attempted {
            return;
        }
        if self.exact() {
            ui.label(text(
                if self.used_picture {
                    "Выбранная сумма в PNG из письма совпала с итогом книги."
                } else {
                    "Сумма выбранной строки на снимке совпала с итогом книги."
                },
                13.,
                MINT,
            ));
        } else {
            let reason = if self.result.is_some()
                && self
                    .fields
                    .get(self.selected)
                    .is_some_and(|f| self.unrelated(f))
            {
                "Заголовки столбцов различаются. Проверь, что сравниваешь один показатель."
            } else {
                "Проверка снимка не подтвердила сумму и валюту. Сверь их вручную."
            };
            ui.label(text(reason, 14., AMBER));
            ui.checkbox(
                &mut self.checked_by_user,
                text(
                    "Учёл расхождение или проверил вручную. Можно подготовить письмо.",
                    14.,
                    INK,
                ),
            );
        }
    }
}

fn encode(image: image::RgbImage) -> Result<Vec<u8>, String> {
    let (w, h) = image.dimensions();
    if w.min(h) < 48 || w.max(h) > 3840 || u64::from(w) * u64::from(h) > 2_073_600 {
        return Err(BAD_IMAGE.into());
    }
    let mut data = Vec::new();
    PngEncoder::new_with_quality(&mut data, CompressionType::Fast, FilterType::Sub)
        .write_image(image.as_raw(), w, h, ExtendedColorType::Rgb8)
        .map_err(|_| BAD_IMAGE)?;
    if data.len() > LIMIT {
        return Err(BAD_IMAGE.into());
    }
    Ok(data)
}

fn local(path: &Path) -> Result<Vec<u8>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    if !["png", "jpg", "jpeg"]
        .iter()
        .any(|v| v.eq_ignore_ascii_case(ext))
    {
        return Err(BAD_IMAGE.into());
    }
    let file = crate::file_copy::read_document(path).map_err(|_| BAD_IMAGE)?;
    let len = file.metadata().map_err(|_| BAD_IMAGE)?.len();
    if !(25..=LIMIT as u64).contains(&len) {
        return Err(BAD_IMAGE.into());
    }
    let mut bytes = Vec::with_capacity(len as usize);
    file.take(len + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| BAD_IMAGE)?;
    if len != bytes.len() as u64 {
        return Err(BAD_IMAGE.into());
    }
    Ok(bytes)
}

#[cfg(windows)]
fn window(target: &Target, stop: &Halt) -> Result<Vec<u8>, String> {
    let frame = crate::desktop::watch_capture(target, stop)?;
    let [l, t, r, b] = frame.client;
    if frame.paint_pending || l >= r || t >= b || r > frame.rgb.width() || b > frame.rgb.height() {
        return Err(BAD_WINDOW.into());
    }
    let client = image::imageops::crop_imm(&frame.rgb, l, t, r - l, b - t).to_image();
    stop.check()?;
    encode(client)
}
#[cfg(not(windows))]
fn window(_target: &Target, _stop: &Halt) -> Result<Vec<u8>, String> {
    Err(BAD_WINDOW.into())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    source: String,
    query: String,
    status: String,
    mode: String,
    cents: Option<i64>,
    unit: String,
    crop: String,
}

fn preview(encoded: &str) -> Result<ColorImage, String> {
    if !(32..=534_000).contains(&encoded.len()) {
        return Err(BAD_READ.into());
    }
    let bytes = STANDARD.decode(encoded).map_err(|_| BAD_READ)?;
    if bytes.len() < 32 || !bytes.starts_with(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") {
        return Err(BAD_READ.into());
    }
    let w = u32::from_be_bytes(bytes[16..20].try_into().map_err(|_| BAD_READ)?);
    let h = u32::from_be_bytes(bytes[20..24].try_into().map_err(|_| BAD_READ)?);
    if !(30..=900).contains(&w) || !(12..=120).contains(&h) {
        return Err(BAD_READ.into());
    }
    let image = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
        .map_err(|_| BAD_READ)?
        .to_rgb8();
    if image.dimensions() != (w, h) {
        return Err(BAD_READ.into());
    }
    Ok(ColorImage::from_rgb(
        [w as usize, h as usize],
        image.as_raw(),
    ))
}

fn parse(raw: &[u8], source: &str, mode: Mode, query: &str) -> Result<ResultView, String> {
    let reply: Reply = serde_json::from_slice(raw).map_err(|_| BAD_READ)?;
    if reply.source != source
        || reply.query != digest(query.as_bytes())
        || reply.mode != mode.code()
    {
        return Err(BAD_READ.into());
    }
    let located = mode == Mode::Fiscal && reply.status == "found";
    if reply.status != "read" && !located {
        return Err(match reply.status.as_str() {
            "code_unavailable" => {
                "В этой версии нет чтения QR. Можно сверить кассовую строку вручную."
            }
            "code_invalid" => "Нужен кассовый QR покупки. Ссылки и возвраты не поддерживаются.",
            "code_missing" => "Не удалось прочитать QR. Покажи чек целиком при хорошем освещении.",
            "code_many" => "В кадре несколько QR-кодов. Оставь только один чек.",
            "code_conflict" => "В QR и на бумаге разные суммы. Проверь этот чек вручную.",
            "absent" => "Не нашла подпись. Проверь формулировку или выбери снимок крупнее.",
            "label" => "Не получилось уверенно прочитать подпись. Попробуй другой кадр.",
            "duplicate" => "Вижу несколько похожих подписей. Оставь в кадре одну нужную строку.",
            "key" => "Не нашла этот номер целиком. Проверь цифры, включая нули в начале.",
            "key_twice" => "Номер встречается несколько раз. Оставь в кадре одну таблицу.",
            "layout" => "Не вижу однозначного пересечения. Покажи заголовок и три полные строки.",
            "several_numbers" => "Справа от подписи нужна одна сумма. Приблизь нужную строку.",
            "conflict" => "В чеке повторяется другая сумма. Проверь итог вручную.",
            "number" => "Не уверена в цифрах или знаке. Нужны две цифры после запятой или точки.",
            "geometry" => "Не вижу весь экран. Покажи четыре угла или выбери прямой снимок.",
            _ => BAD_READ,
        }
        .into());
    }
    let observed = reply
        .cents
        .filter(|v| v.unsigned_abs() <= 999_999_999_999_999)
        .ok_or(BAD_READ)?;
    if !matches!(reply.unit.as_str(), "" | "₽" | "$" | "€") {
        return Err(BAD_READ.into());
    }
    if query.contains('#') && (mode.cashier() || reply.unit.is_empty()) {
        return Err(BAD_READ.into());
    }
    if mode.cashier() && (!reply.unit.is_empty() || !(0..=99_999_999_999).contains(&observed)) {
        // Сейчас печать «ИТОГ(О)» позволяет прочесть неотрицательное число.
        // Никакое поле из ответа дочернего процесса не подтверждает валюту.
        return Err(BAD_READ.into());
    }
    Ok(ResultView {
        preview: preview(&reply.crop)?,
        texture: None,
        observed,
        located,
        unit: reply.unit,
        window: None,
    })
}

fn capture(
    root: &Path,
    r: &Review,
    action: Action,
    stop: &Halt,
    global: &Halt,
) -> Result<ResultView, String> {
    stop.check()?;
    global.check()?;
    if !r.ready() {
        return Err(BAD_READ.into());
    }
    let mut attached = None;
    let frame = match action {
        Action::File => {
            let path = crate::local::choose(false)?.ok_or("Снимок не выбран.")?;
            stop.check()?;
            global.check()?;
            local(&path)?
        }
        #[cfg(test)]
        Action::Path(path) => local(&path)?,
        Action::Window(target)
            if r.target.as_ref() == Some(&target) && r.mode == Mode::Document =>
        {
            let frame = window(&target, stop)?;
            attached = Some(target);
            frame
        }
        Action::Camera(id) if r.camera && r.device == Some(id) => {
            let selected = r.cameras.get(id).ok_or("Выбери камеру.")?;
            encode(document::read(selected, stop, global)?)?
        }
        _ => return Err(BAD_READ.into()),
    };
    stop.check()?;
    global.check()?;
    read_frame(root, r, frame, attached, stop, global)
}

fn read_frame(
    root: &Path,
    r: &Review,
    frame: Vec<u8>,
    attached: Option<Target>,
    stop: &Halt,
    global: &Halt,
) -> Result<ResultView, String> {
    let source = digest(&frame);
    let mut packet =
        json!({"image":STANDARD.encode(&frame),"mode":r.mode.code(),"query":r.query()});
    if let Some(code) = r.row_code() {
        packet["code"] = json!(code);
    }
    drop(frame);
    let data = serde_json::to_vec(&packet).map_err(|_| BAD_IMAGE)?;
    drop(packet);
    let output = compute(Engine::Receipt, root, data, stop, global).map_err(|_| BAD_READ)?;
    let mut result = parse(&output, &source, r.mode, &r.selection())?;
    result.window = attached;
    Ok(result)
}

fn attachment(root: &Path, report: &Report, stop: &Halt, global: &Halt) -> Result<Vec<u8>, String> {
    let r = &report.statement.receipt;
    if !r.picture || r.mode != Mode::Document {
        return Err(BAD_READ.into());
    }
    let raw = report.book.read_mail(stop, global)?;
    let frame = compute(Engine::ExtractPicture, root, raw, stop, global)
        .map_err(|_| "Нужен один обычный PNG без прозрачности и анимации.")?;
    if !(48..=1 << 20).contains(&frame.len()) || !frame.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err(BAD_IMAGE.into());
    }
    Ok(frame)
}

fn message(root: &Path, report: &Report, stop: &Halt, global: &Halt) -> Result<ResultView, String> {
    let r = &report.statement.receipt;
    if !r.ready() {
        return Err(BAD_READ.into());
    }
    let frame = attachment(root, report, stop, global)?;
    let hash = digest(&frame);
    let result = read_frame(root, r, frame, None, stop, global)?;
    if let Some(pin) = &r.pick {
        pin.check(&hash, r.query(), &result.preview)?;
    }
    Ok(result)
}

fn check_files(report: &Report, stop: &Halt, global: &Halt) -> Result<(), String> {
    let word = report.statement.ready.as_ref().ok_or(VERIFY)?;
    // read_result заново проверяет оригинал, каталог, копию и идентичность
    // файлов. При совпадении тех же входов повторный синтез DOCX не нужен.
    let source = if report.statement.has_picture() {
        digest(&report.book.read_mail_book(stop, global)?)
    } else {
        digest(&report.book.read_result(stop, global)?)
    };
    let current = Binding::new(&source, &report.audit, report.rows, report.only_differences);
    if word.verified != current {
        return Err(VERIFY.into());
    }
    if report.book.undo().is_some_and(|u| u.has_statement()) {
        report.book.read_statement(&word.data, stop, global)?;
    }
    Ok(())
}

pub(super) fn run(
    root: &Path,
    report: &mut Report,
    action: Action,
    stop: &Halt,
    global: &Halt,
) -> Result<(), String> {
    if !report.statement.receipt.visible() {
        return Err(VERIFY.into());
    }
    let r = &mut report.statement.receipt;
    if r.dictation.wait_for_input() {
        return Err(BAD_READ.into());
    }
    if matches!(action, Action::Devices) {
        if !r.camera {
            return Err("Останови прежний сеанс камеры.".into());
        }
        r.cameras.clear();
        r.device = None;
        r.cameras = document::list(stop, global)?;
        return Ok(());
    }
    r.attempted = true;
    r.reset();
    if !matches!(action, Action::Message) {
        r.pick = None;
    }
    if matches!(action, Action::Rows) {
        return rows::load(root, report, stop, global);
    }
    if !r.ready() {
        return Err(BAD_READ.into());
    }
    let f = r.fields.get(r.selected).ok_or(VERIFY)?;
    let column = report.statement.expected.get(f.row).ok_or(VERIFY)?;
    if column[0] != f.name
        || proof::parse(&column[2]) != Some(proof::Cell::Amount { cents: f.total })
    {
        report.statement.invalid = true;
        return Err(VERIFY.into());
    }
    report.statement.invalid = true;
    check_files(report, stop, global)?;
    let from_message = matches!(action, Action::Message);
    let next = if from_message {
        message(root, report, stop, global)
    } else {
        capture(root, &report.statement.receipt, action, stop, global)
    };
    stop.check()?;
    global.check()?;
    // Изменённая книга не может подтвердить ни один старый результат.
    check_files(report, stop, global)?;
    report.statement.invalid = false;
    let r = &mut report.statement.receipt;
    r.used_picture = from_message;
    match next {
        Ok(value) => r.result = Some(value),
        Err(why) => r.reason = why,
    }
    Ok(())
}

impl Review {
    fn evidence(&mut self, ui: &mut Ui) {
        if self.result.is_none() {
            if !self.reason.is_empty() {
                ui.label(text(&self.reason, 14., AMBER));
            }
            return;
        }
        let Some(field) = self.fields.get(self.selected) else {
            return;
        };
        let unrelated = self.unrelated(field);
        let Some(observed) = self.result.as_mut() else {
            return;
        };
        if self.mode == Mode::Fiscal {
            if observed.located {
                ui.label(text(
                    "Сумма из QR есть в печати. Строку итога проверь вручную.",
                    14.,
                    AMBER,
                ));
            } else {
                ui.label(text("Итог в печати совпал с суммой из QR.", 14., INK));
            }
        } else if self.mode == Mode::Paper {
            ui.label(text(
                "Предварительное чтение. Сверь каждую цифру с чеком.",
                14.,
                AMBER,
            ));
        } else if !self.code.is_empty() {
            ui.label(text("Номер  ·  Столбец  ·  Значение на снимке", 13., MUTE));
        } else {
            ui.label(text("Фрагменты одного кадра на момент проверки", 13., MUTE));
        }
        let texture = observed.texture.get_or_insert_with(|| {
            ui.ctx().load_texture(
                "receipt-line",
                observed.preview.clone(),
                TextureOptions::LINEAR,
            )
        });
        let size = texture.size_vec2();
        let factor = (ui.available_width() / size.x).min(1.0);
        ui.image((texture.id(), size * factor));
        let unit = if observed.unit.is_empty() {
            "без валюты"
        } else {
            &observed.unit
        };
        let shown = ui.label(title(
            format!("На снимке   {} {}", proof::number(observed.observed), unit),
            15.,
            INK,
        ));
        let color = if !unrelated && observed.unit == field.unit && observed.observed == field.total
        {
            MINT
        } else {
            AMBER
        };
        let area = shown.rect.translate(egui::vec2(0., 1.5));
        ui.painter().line_segment(
            [area.left_bottom(), area.right_bottom()],
            egui::Stroke::new(1.8_f32, color),
        );
        if !observed.unit.is_empty() && observed.unit != field.unit {
            ui.label(text(
                "Валюта отличается. Сравнение остановлено.",
                14.,
                AMBER,
            ));
            return;
        }
        let delta = observed.observed - field.total;
        if unrelated {
            ui.label(text(
                "Заголовки столбцов различаются. Сверь показатель вручную.",
                14.,
                AMBER,
            ));
        }
        if observed.unit.is_empty() {
            ui.label(text(
                "Валюта не указана. Сравни числа и проверь валюту вручную.",
                14.,
                AMBER,
            ));
        }
        let info = if delta == 0 {
            if observed.unit.is_empty() {
                "Числа совпадают, валюта не подтверждена.".to_owned()
            } else if unrelated {
                "Числа равны. Проверка не завершена.".to_owned()
            } else {
                "Сумма и валюта совпадают.".to_owned()
            }
        } else {
            format!(
                "На снимке {} на {}{}.",
                if delta > 0 {
                    "больше"
                } else {
                    "меньше"
                },
                proof::number(delta.abs()),
                if observed.unit.is_empty() {
                    String::new()
                } else {
                    format!(" {}", field.unit)
                }
            )
        };
        ui.label(title(
            info,
            15.,
            if !unrelated && delta == 0 && !observed.unit.is_empty() {
                MINT
            } else {
                AMBER
            },
        ));
    }
}

pub(super) fn panel(
    report: &mut Report,
    ui: &mut Ui,
    feedback: &mut spoken::Spoken,
) -> Option<Step> {
    let r = &mut report.statement.receipt;
    let mut request = None;
    let mut close = false;
    card(PANEL, 14).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.label(title("Сумма на снимке", 18., MINT));
            close = key(ui, "К книге и письму", false);
        });
        if report.statement.invalid {
            ui.label(text(
                "Книга или отчёт изменились. Повтори проверку.",
                14.,
                AMBER,
            ));
        }
        let old = (r.selected, r.mode);
        if let Some(field) = r.fields.get(r.selected) {
            egui::ComboBox::from_id_salt("book-amount")
                .selected_text(&field.name)
                .width(235.)
                .show_ui(ui, |ui| {
                    for (i, c) in r.fields.iter().enumerate() {
                        ui.selectable_value(&mut r.selected, i, &c.name);
                    }
                });
        }
        let Some(field) = r.fields.get(r.selected) else {
            return;
        };
        ui.label(title(
            format!(
                "По строкам книги   {} {}",
                proof::number(field.total),
                field.unit
            ),
            16.,
            LILAC,
        ));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut r.mode, Mode::Document, "Прямой снимок");
            ui.selectable_value(&mut r.mode, Mode::Monitor, "Фото монитора");
            ui.selectable_value(&mut r.mode, Mode::Paper, "Кассовый чек");
            ui.selectable_value(&mut r.mode, Mode::Fiscal, "Чек с QR");
        });
        let mut changed = false;
        if r.mode == Mode::Fiscal {
            ui.label(text(
                "Один чек покупки и QR целиком. Без переходов по ссылкам и проверки подлинности.",
                13.,
                MUTE,
            ));
        } else if r.mode == Mode::Paper {
            ui.label(text(
                "Нужен «Итог» или «Итого». Возможны ошибки в цифрах. Проверь сумму и валюту.",
                13.,
                AMBER,
            ));
        } else {
            if r.mode == Mode::Monitor {
                ui.label(text("Покажи все четыре угла монитора 16:9.", 13., MUTE));
            }
            ui.horizontal_wrapped(|ui| {
                ui.label(text(
                    if r.code.is_empty() {
                        "Подпись слева"
                    } else {
                        "Столбец"
                    },
                    14.,
                    INK,
                ));
                changed = ui
                    .add(
                        egui::TextEdit::singleline(&mut r.label)
                            .id(egui::Id::new("external-amount-title"))
                            .desired_width(155.)
                            .char_limit(49)
                            .hint_text("Итого к оплате"),
                    )
                    .changed();
                ui.label(text("№ строки", 14., INK));
                changed |= ui
                    .add(
                        egui::TextEdit::singleline(&mut r.code)
                            .id(egui::Id::new("external-amount-code"))
                            .char_limit(10)
                            .desired_width(120.)
                            .hint_text("необязательно"),
                    )
                    .on_hover_text(
                        "Код из таблицы, например 01425. Введи заголовок столбца в соседнем поле.",
                    )
                    .changed();
            });
            if !r.code.is_empty() && r.ready() {
                ui.label(text(
                    "Покажи заголовок и хотя бы три полные строки. Рядом с суммой нужна валюта.",
                    13.,
                    MUTE,
                ));
            }
        }
        if changed || old != (r.selected, r.mode) {
            r.edited(feedback);
        }
        if !r.mode.cashier() {
            r.voice_panel(ui, feedback);
        }
        if !r.ready() && !r.dictation.wait_for_input() {
            ui.label(text(
                if r.mode.cashier() {
                    "Для чека нужен показатель в рублях."
                } else if !r.code.is_empty() {
                    "Нужны название столбца словами и номер из 4–9 цифр без пробелов."
                } else {
                    "Введи подпись словами, без суммы и двоеточия."
                },
                13.,
                AMBER,
            ));
        }
        ui.label(text(
            "Один кадр. Только на этом компьютере. Снимок и результат не попадут в письмо.",
            13.,
            MUTE,
        ));
        ui.horizontal_wrapped(|ui| {
            if r.picture
                && r.mode == Mode::Document
                && ui
                    .add_enabled_ui(r.ready(), |ui| primary(ui, "Прочитать PNG из письма"))
                    .inner
            {
                request = Some(Action::Message);
            }
            if r.picture
                && r.mode == Mode::Document
                && r.row_code().is_none()
                && !r.dictation.wait_for_input()
                && key(ui, "Строки из PNG", !r.menu.is_empty())
            {
                request = Some(Action::Rows);
            }
            if ui
                .add_enabled_ui(r.ready(), |ui| {
                    if r.picture {
                        key(ui, "Другой снимок", false)
                    } else {
                        primary(ui, "Выбрать PNG или JPEG")
                    }
                })
                .inner
            {
                request = Some(Action::File);
            }
            if r.camera
                && !r.dictation.wait_for_input()
                && key(
                    ui,
                    if r.cameras.is_empty() {
                        "Найти камеры"
                    } else {
                        "Обновить камеры"
                    },
                    false,
                )
            {
                request = Some(Action::Devices);
            }
        });
        if r.mode == Mode::Document {
            if let Some(t) = r.target.as_ref() {
                let label = format!(
                    "Окно F8   {} · {}",
                    t.app.chars().take(36).collect::<String>(),
                    t.title.chars().take(70).collect::<String>()
                );
                ui.label(text(label, 13., MUTE));
                if ui
                    .add_enabled_ui(r.ready(), |ui| key(ui, "Получить кадр окна", false))
                    .inner
                {
                    request = Some(Action::Window(t.clone()));
                }
            } else {
                ui.label(text(
                    "Для кадра окна выбери его через F8 и вернись сюда.",
                    13.,
                    MUTE,
                ));
            }
        }
        if r.camera && !r.cameras.is_empty() {
            ui.horizontal_wrapped(|ui| {
                let previous = r.device;
                let name = r
                    .device
                    .and_then(|i| r.cameras.get(i))
                    .map(|d| d.name())
                    .unwrap_or("Выбери камеру");
                egui::ComboBox::from_id_salt("amount-camera")
                    .selected_text(name)
                    .width(216.)
                    .show_ui(ui, |ui| {
                        for (i, d) in r.cameras.iter().enumerate() {
                            ui.selectable_value(&mut r.device, Some(i), d.name());
                        }
                    });
                if r.device != previous {
                    r.edited(feedback);
                }
                if let Some(id) = r.device {
                    if ui
                        .add_enabled_ui(r.ready(), |ui| key(ui, "Снять один кадр", false))
                        .inner
                    {
                        request = Some(Action::Camera(id));
                    }
                }
            });
        }
        ui.add_space(6.);
        if let Some(pick) = r.menu.show(ui) {
            r.select(pick, feedback);
        }
        if r.pick.is_some() && !r.used_picture {
            ui.label(text(
                "Подпись выбрана. Перепроверь сумму через «Прочитать PNG из письма».",
                13.,
                LILAC,
            ));
        }
        if r.picture && r.used_picture {
            ui.label(text(
                "Источник — PNG из выбранного письма. Сверь строку по фрагментам.",
                13.,
                LILAC,
            ));
        }
        r.evidence(ui);
    });
    if close {
        draft::clear_editors(ui.ctx());
        r.leave();
        report.statement.showing = false;
        return None;
    }
    request.map(Step::Receipt)
}

#[cfg(test)]
impl super::Review {
    pub(in crate::deskwork::sheet) fn embedded() -> Step {
        Step::Receipt(Action::Message)
    }
    pub(in crate::deskwork::sheet) fn provided(path: PathBuf) -> Step {
        Step::Receipt(Action::Path(path))
    }
    pub(in crate::deskwork::sheet) fn observed(&self) -> (Option<i64>, bool) {
        (
            self.receipt.result.as_ref().map(|v| v.observed),
            self.receipt.exact(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_requires_the_same_workbook_and_audit_settings() {
        let pinned = Binding::new(&digest(b"book"), b"audit", 31, false);
        assert!(pinned == Binding::new(&digest(b"book"), b"audit", 31, false));
        for changed in [
            Binding::new(&digest(b"BOOK"), b"audit", 31, false),
            Binding::new(&digest(b"book"), b"Audit", 31, false),
            Binding::new(&digest(b"book"), b"audit", 32, false),
            Binding::new(&digest(b"book"), b"audit", 31, true),
        ] {
            assert!(pinned != changed);
        }
    }

    fn amount(total: i64, unit: &str) -> ResultView {
        ResultView {
            observed: total,
            located: false,
            unit: unit.into(),
            texture: None,
            window: None,
            preview: ColorImage::new([2, 2], egui::Color32::WHITE),
        }
    }
    fn fixture() -> Review {
        Review {
            fields: vec![ColumnRef {
                row: 0,
                name: "Сумма, ₽".into(),
                unit: "₽".into(),
                total: -70050,
            }],
            label: "Итого к оплате".into(),
            attempted: true,
            ..Review::default()
        }
    }

    #[test]
    fn receipt_voice_preserves_uncertainty_and_never_reads_document_text() {
        use spoken::Cue;
        let mut r = fixture();
        assert!(r.cue().is_none());
        r.enter();
        r.result = Some(amount(-70050, "₽"));
        assert_eq!(r.cue(), Some(Cue::Amount));
        r.result = Some(amount(-70051, "₽"));
        assert_eq!(r.cue(), Some(Cue::Disagree));
        r.result = Some(amount(-70050, ""));
        assert_eq!(r.cue(), Some(Cue::Currency));
        r.result.as_mut().unwrap().located = true;
        assert_eq!(r.cue(), Some(Cue::ReadAgain));
        r.reset();
        r.reason = "Снимок не выбран.".into();
        assert!(r.cue().is_none());
        r.reason = "Вижу две строки с подписью Итого.".into();
        assert_eq!(r.cue(), Some(Cue::ReadAgain));
        r.leave();
        assert!(r.cue().is_none());
    }

    #[test]
    fn receipt_attached_needs_original_png_or_explicit_review() {
        let mut r = fixture();
        r.picture = true;
        r.attempted = false;
        assert!(r.blocked());
        r.checked_by_user = true;
        assert!(!r.blocked());
        r.reset();
        r.attempted = true;
        r.result = Some(amount(-70050, "₽"));
        // Равенство с отдельно выбранной картинкой не подтверждает письмо.
        assert!(r.exact() && r.blocked());
        r.used_picture = true;
        assert!(!r.blocked());
        r.label = "Другой отдел".into();
        assert!(r.blocked() && !r.exact());
        r.label = "К оплате".into();
        assert!(!r.blocked());
        r.result = Some(amount(-70050, "€"));
        assert!(r.blocked());
        r.checked_by_user = true;
        r.edited(&mut spoken::Spoken::default());
        assert!(r.blocked() && !r.checked_by_user && !r.used_picture);
    }

    #[test]
    fn receipt_mismatch_must_be_confirmed_before_draft() {
        let mut r = fixture();
        assert!(r.ready());
        assert!(r.blocked());
        for (n, unit) in [(-70051, "₽"), (70050, "₽"), (-70050, "$"), (-70050, "")] {
            r.result = Some(amount(n, unit));
            assert!(!r.exact() && r.blocked());
            r.checked_by_user = true;
            assert!(!r.blocked());
            r.reset();
            assert!(r.blocked());
        }
        r.result = Some(amount(-70050, "₽"));
        assert!(r.exact() && !r.blocked());
        r.reset();
        assert!(r.blocked() && r.result.is_none());
    }

    #[test]
    fn row_unrelated_amount_never_confirms_matching_digits() {
        let mut r = fixture();
        r.enter();
        r.code = "003170".into();
        r.fields[0].name = " Доход, ₽ ".into();
        r.result = Some(amount(-70050, "₽"));
        for name in ["Долг", "Продажи", "Доходы", "Доход от аренды", "ДОХОД-НДС"]
        {
            r.label = name.into();
            assert!(r.ready() && r.blocked() && !r.exact());
            assert_eq!(r.cue(), Some(spoken::Cue::Fields));
        }
        for name in ["Доход", "доход", "Итого"] {
            r.label = name.into();
            assert!(r.ready() && r.exact() && !r.blocked());
        }
        r.label = "Возврат".into();
        r.checked_by_user = true;
        assert!(!r.exact() && !r.blocked());
        r.edited(&mut spoken::Spoken::default());
        assert!(r.blocked());
    }
    #[test]
    fn receipt_rejects_amount_hints_and_unknown_currency() {
        let mut r = fixture();
        for bad in [
            "",
            "Итого 100",
            "Итого!",
            "Итого\nс НДС",
            "27",
            "-Доход",
            "Сумма--доход",
            "Итого:",
            "a",
        ] {
            r.label = bad.into();
            assert!(!r.ready());
        }
        r.mode = Mode::Paper;
        assert!(r.ready());
        r.mode = Mode::Fiscal;
        assert!(r.ready() && r.query() == PAPER);
        r.fields[0].unit = "€".into();
        assert!(!r.ready());
        r.mode = Mode::Paper;
        assert!(!r.ready());
    }

    #[test]
    fn changed_number_rejects_old_reading_and_clears_manual_and_spoken_acceptance() {
        let mut r = fixture();
        r.code = "0418".into();
        r.enter();
        r.result = Some(amount(-70050, "₽"));
        assert!(r.exact() && !r.blocked());
        r.checked_by_user = true;
        let mut feedback = spoken::Spoken::default();
        feedback.next = r.cue();
        assert_eq!(feedback.next, Some(spoken::Cue::Amount));
        r.code = "0419".into();
        r.edited(&mut feedback);
        assert!(!r.checked_by_user && r.blocked() && r.result.is_none());
        assert!(feedback.next.is_none());
        r.code = "0418".into();
        r.edited(&mut feedback);
        assert!(r.blocked());
    }

    #[test]
    fn key_is_exact_and_bound_to_column_and_source_kind() {
        let mut r = fixture();
        assert_eq!(r.selection(), "Итого к оплате");
        for code in [
            "12",
            "750.50",
            "08 45",
            "ABC012",
            "0111111111",
            "12\n3",
            "５６７８",
            " 1026",
        ] {
            r.code = code.into();
            assert!(!r.ready());
        }
        r.code = "000184".into();
        assert!(r.ready());
        assert_eq!(r.selection(), "Итого к оплате#000184");
        r.mode = Mode::Monitor;
        assert_eq!(r.row_code(), Some("000184"));
        r.mode = Mode::Fiscal;
        assert!(r.ready() && r.row_code().is_none());
        assert_eq!(r.selection(), PAPER);
        r.mode = Mode::Paper;
        assert_eq!(r.selection(), PAPER);
        r.mode = Mode::Document;
        r.label = "Сумма#0815".into();
        assert!(!r.ready());
    }

    #[test]
    fn receipt_reply_is_bound_to_image_label_and_mode() {
        let png = encode(image::RgbImage::from_pixel(320, 76, image::Rgb([255; 3]))).unwrap();
        let query = "Итого";
        let source = digest(&png);
        let mut reply = json!({"source":source,"mode":"image","query":digest(query.as_bytes()),
            "status":"read","cents":12020,"unit":"₽","crop":STANDARD.encode(png)});
        let check = |v: &serde_json::Value, tag: &str, mode: Mode, q: &str| {
            parse(&serde_json::to_vec(v).unwrap(), tag, mode, q)
        };
        assert_eq!(
            check(&reply, &source, Mode::Document, query)
                .unwrap()
                .observed,
            12020
        );
        assert!(check(&reply, "stale", Mode::Document, query).is_err());
        assert!(check(&reply, &source, Mode::Monitor, query).is_err());
        assert!(check(&reply, &source, Mode::Document, "Итог").is_err());
        let mut row = reply.clone();
        let key = "Сумма#003291";
        row["query"] = json!(digest(key.as_bytes()));
        assert!(check(&row, &source, Mode::Document, key).is_ok());
        for stale in ["Сумма#3291", "Сумма#003292", "Сумма", "Итого#003291"] {
            assert!(check(&row, &source, Mode::Document, stale).is_err());
        }
        row["unit"] = json!("");
        assert!(check(&row, &source, Mode::Document, key).is_err());
        let mut paper = reply.clone();
        paper["mode"] = json!("receipt");
        paper["query"] = json!(digest(PAPER.as_bytes()));
        assert!(check(&paper, &source, Mode::Paper, PAPER).is_err());
        paper["unit"] = json!("");
        assert!(check(&paper, &source, Mode::Paper, PAPER).is_ok());
        let mut code = paper.clone();
        code["mode"] = json!("fiscal");
        code["status"] = json!("found");
        let mut actual = fixture();
        actual.mode = Mode::Fiscal;
        actual.attempted = true;
        actual.result = check(&code, &source, Mode::Fiscal, PAPER).ok();
        assert!(actual.result.as_ref().is_some_and(|r| r.located));
        assert!(!actual.exact() && actual.blocked());
        assert!(check(&code, &source, Mode::Paper, PAPER).is_err());
        code["unit"] = json!("₽");
        assert!(check(&code, &source, Mode::Fiscal, PAPER).is_err());
        code["status"] = json!("read");
        assert!(check(&code, &source, Mode::Fiscal, PAPER).is_err());
        code["unit"] = json!("");
        let exact = check(&code, &source, Mode::Fiscal, PAPER).unwrap();
        assert!(!exact.located && exact.unit.is_empty());
        code["status"] = json!("code_conflict");
        assert!(check(&code, &source, Mode::Fiscal, PAPER).is_err());
        code["status"] = json!("found");
        code["mode"] = json!("receipt");
        assert!(check(&code, &source, Mode::Paper, PAPER).is_err());
        paper["cents"] = json!(-220);
        assert!(check(&paper, &source, Mode::Paper, PAPER).is_err());
        paper["status"] = json!("conflict");
        paper["cents"] = json!(12020);
        assert!(check(&paper, &source, Mode::Paper, PAPER)
            .err()
            .is_some_and(|message| message.contains("вручную")));
        for (key, val) in [
            ("crop", json!("AAA")),
            ("unit", json!("USD")),
            ("mode", json!("other")),
            ("cents", json!(1_000_000_000_000_000_i64)),
            ("status", json!("number")),
        ] {
            let mut mutated = reply.clone();
            mutated[key] = val;
            assert!(check(&mutated, &source, Mode::Document, query).is_err());
        }
        reply["extra"] = json!("test");
        assert!(check(&reply, &source, Mode::Document, query).is_err());
    }

    #[test]
    fn receipt_camera_requires_choice_and_window_requires_current_target() {
        let mut r = fixture();
        r.camera = true;
        let stale = Target {
            handle: 1,
            pid: u32::MAX,
            title: "Учебное окно".into(),
            app: "test.exe".into(),
            class: "Example".into(),
            rect: [0, 0, 420, 320],
        };
        let failed =
            |a| capture(Path::new("."), &r, a, &Halt::default(), &Halt::default()).is_err();
        assert!(failed(Action::Camera(0)));
        assert!(failed(Action::Window(stale.clone())));
        let mut result = amount(-70050, "₽");
        result.window = Some(stale.clone());
        r.result = Some(result);
        r.leave();
        r.ensure_current_window(Some(&stale));
        assert!(!r.blocked());
        r.checked_by_user = true;
        r.ensure_current_window(None);
        assert!(r.blocked() && r.result.is_none() && !r.checked_by_user);
    }
}
