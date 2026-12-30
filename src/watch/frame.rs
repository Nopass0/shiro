//! Pixel evidence belongs to a single session and a single client rectangle.
//! No action coordinates, commands or labels supplied by an OCR transcript.
use image::RgbImage;
use serde_json::Value;
use std::time::Instant;

pub(crate) type Bounds = [f32; 4];
pub(crate) const CHANGED: &str = "Кадр изменился. Клика не было. Найди цель заново.";
const PROTECTED: &str = "Окно или кнопка требует твоего участия. Управление отключено.";

#[derive(Clone)]
pub(crate) struct Hit {
    pub label: String,
    pub bounds: Bounds,
    pub score: f32,
    // Assigned by the local route, never deserialized from the worker.
    pub(super) transferred: bool,
    // Assigned only after a distinct explicit comparison in the live UI.
    pub(crate) compared: Option<[Bounds; 2]>,
}
impl Hit {
    pub fn center(&self) -> [f32; 2] {
        let [l, t, r, b] = self.bounds;
        [(l + r) * 0.5, (t + b) * 0.5]
    }
}

fn phrase(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}
fn flat(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}
pub(crate) fn private_context(title: &str) -> bool {
    let s = flat(title);
    [
        "авторизац",
        "входв",
        "логин",
        "парол",
        "секрет",
        "подтверждениевхода",
        "двухфактор",
        "пинкод",
        "доступк",
        "безопасностьwindows",
        "оплат",
        "банковск",
        "аутентифик",
        "signin",
        "login",
        "password",
        "verificationcode",
        "onepassword",
        "authenticat",
        "checkout",
        "credential",
        "windowssecurity",
    ]
    .iter()
    .any(|x| s.contains(x))
}
pub(crate) fn valid_query(s: &str) -> bool {
    let n = s.chars().count();
    (2..=96).contains(&n) && s==s.trim() && s.chars().any(char::is_alphanumeric)
        && !s.chars().any(|c|c.is_control()|| matches!(c,'\u{061c}'|'\u{200b}'..='\u{200f}'|'\u{202a}'..='\u{202e}'|'\u{2060}'..='\u{2069}'|'\u{feff}'))
}
pub(super) fn forbidden(s: &str) -> bool {
    let lowercase = s.to_lowercase();
    if s.contains(['\\', '/', ':'])
        || lowercase.split('.').skip(1).any(|extension| {
            matches!(
                extension.trim(),
                "exe"
                    | "com"
                    | "cmd"
                    | "bat"
                    | "msi"
                    | "ps1"
                    | "vbs"
                    | "js"
                    | "scr"
                    | "url"
                    | "lnk"
                    | "hta"
                    | "msc"
            )
        })
    {
        return true;
    }
    let v = flat(s);
    if private_context(s) || v.chars().count() < 3 || v.chars().all(|c| c.is_numeric()) {
        return true;
    }
    // Obfuscated or mixed-script commands must never acquire a click.
    let latin = v.chars().any(|c| c.is_ascii_alphabetic());
    let cyr = v.chars().any(|c| ('а'..='я').contains(&c) || c == 'ё');
    if (latin && cyr)
        || v.chars()
            .any(|c| !c.is_ascii_alphanumeric() && !('а'..='я').contains(&c) && c != 'ё')
    {
        return true;
    }
    if matches!(
        v.as_str(),
        "далее"
            | "да"
            | "ок"
            | "вход"
            | "продолжить"
            | "верно"
            | "согласен"
            | "выполнить"
            | "разрешить"
            | "открыть"
            | "open"
            | "выход"
            | "next"
            | "continue"
            | "confirm"
            | "accept"
            | "yes"
            | "allow"
            | "run"
            | "apply"
            | "exit"
    ) {
        return true;
    }
    [
        "удали",
        "удаление",
        "стереть",
        "очист",
        "сброс",
        "отправ",
        "пересла",
        "публиков",
        "поделит",
        "подпис",
        "оплат",
        "купить",
        "покупк",
        "заказ",
        "перевести",
        "оформить",
        "снять",
        "подтверд",
        "принять",
        "соглаша",
        "разреш",
        "войти",
        "войди",
        "выйти",
        "зарегист",
        "выключ",
        "закрыть",
        "отключ",
        "откры",
        "запусти",
        "загруз",
        "скачать",
        "установ",
        "сохран",
        "изменить",
        "отменить",
        "подключ",
        "применить",
        "восстанов",
        "перезапус",
        "заверш",
        "почист",
        "разблок",
        "delete",
        "erase",
        "remove",
        "clear",
        "reset",
        "format",
        "uninstall",
        "send",
        "forward",
        "submit",
        "share",
        "publish",
        "post",
        "subscribe",
        "buy",
        "purchase",
        "order",
        "transfer",
        "pay",
        "donate",
        "approve",
        "accept",
        "authorize",
        "permit",
        "allow",
        "signout",
        "logout",
        "register",
        "shutdown",
        "reboot",
        "restart",
        "close",
        "start",
        "launch",
        "open",
        "download",
        "upload",
        "install",
        "save",
        "update",
        "enable",
        "disable",
        "cancel",
        "disconnect",
        "connect",
        "execute",
        "grant",
        "unlock",
        "discard",
        "export",
        "import",
        "overwrite",
        "replace",
        "withdraw",
        "join",
        "invite",
        "reply",
        "backup",
        "restore",
    ]
    .iter()
    .any(|w| v.contains(w))
}

pub(crate) const PAINT_BUDGET: std::time::Duration = std::time::Duration::from_millis(1400);

/// Readiness probe for a large, visible list inside a classic dialog.
/// Border pixels and solid fills are ignored. This is only a scheduling hint,
/// never evidence for a target or a source of click coordinates.
#[cfg(any(windows, test))]
pub(crate) fn list_ink(rgb: &RgbImage, area: [u32; 4]) -> bool {
    let [l, t, r, b] = area;
    if r > rgb.width() || b > rgb.height() || r.saturating_sub(l) < 64 || b.saturating_sub(t) < 32 {
        return false;
    }
    let mut marked = 0;
    for y in t + 3..b - 3 {
        let index = ((y as usize * rgb.width() as usize) + l as usize + 3) * 3;
        let end = index + ((r - l - 6) as usize) * 3;
        let row = &rgb.as_raw()[index..end];
        let mut edges = 0;
        let mut prev = row[1];
        for pixel in row[3..].chunks_exact(3) {
            let value = pixel[1];
            if value.abs_diff(prev) >= 48 {
                edges += 1;
                if edges == 8 {
                    break;
                }
            }
            prev = value;
        }
        if edges >= 8 {
            marked += 1;
            if marked == 2 {
                return true;
            }
        }
    }
    false
}

/// Only a pixel mismatch on a freshly validated window can preserve preview.
/// Errors or partial input must never be interpreted as a retry invitation.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) enum Click {
    Sent,
    Selection(bool),
    PixelsChanged(Frame),
}

pub(crate) struct Frame {
    pub rgb: RgbImage,
    pub client: [u32; 4],
    pub at: Instant,
    pub capture_ms: u32,
    pub paint_pending: bool,
}
impl Frame {
    pub fn new(rgb: RgbImage, client: [u32; 4], at: Instant) -> Result<Self, String> {
        let (w, h) = rgb.dimensions();
        let [l, t, r, b] = client;
        if w > 3840
            || h > 3840
            || w.min(h) < 32
            || w * h > 2_073_600
            || l >= r
            || t >= b
            || r > w
            || b > h
            || r - l < 32
            || b - t < 32
        {
            return Err("Размер окна не подходит для потока.".into());
        }
        Ok(Self {
            rgb,
            client,
            at,
            paint_pending: false,
            capture_ms: at.elapsed().as_millis().min(u32::MAX as u128) as u32,
        })
    }
    pub(super) fn region(&self, bounds: Bounds) -> Option<[u32; 4]> {
        let [l, t, r, b] = bounds;
        if !bounds.iter().all(|v| (0.0..=1.0).contains(v)) || r <= l || b <= t {
            return None;
        }
        let (w, h) = self.rgb.dimensions();
        let [x, y, a, z] = [
            (l * w as f32).floor() as u32,
            (t * h as f32).floor() as u32,
            (r * w as f32).ceil() as u32,
            (b * h as f32).ceil() as u32,
        ];
        let [i, j, k, m] = self.client;
        if x < i
            || y < j
            || a > k
            || z > m
            || a - x < 6
            || z - y < 5
            || a - x > 3 * w / 4
            || z - y > h / 4
        {
            return None;
        }
        Some([x, y, a, z])
    }
    pub fn validate(&self, goal: &str, hit: &Hit) -> Result<(), String> {
        if !valid_query(goal)
            || !valid_query(&hit.label)
            || phrase(&hit.label) != phrase(goal)
            // Exact Open captions may be highlighted in read-only mode.
            // Dispatch also requires the capability checked in watch_click.
            || ((forbidden(goal) || forbidden(&hit.label)) &&
                !(super::practice::open(goal) && super::practice::open(&hit.label)))
            || !(0.80..=1.).contains(&hit.score)
            || self.region(hit.bounds).is_none()
        {
            return Err(PROTECTED.into());
        }
        Ok(())
    }
    // Even one changed digit far from a hit can introduce a second matching
    // label. Inspect every client pixel. Exclude the title bar, which can
    // change colour on focus. Equal rows take the fast slice comparison.
    fn matches_client(&self, other: &Self, tolerance: u8) -> bool {
        if self.rgb.dimensions() != other.rgb.dimensions() || self.client != other.client {
            return false;
        }
        let [l, t, r, b] = self.client;
        let stride = self.rgb.width() as usize * 3;
        (t..b).all(|row| {
            let offset = row as usize * stride;
            let range = offset + l as usize * 3..offset + r as usize * 3;
            let a = &self.rgb.as_raw()[range.clone()];
            let z = &other.rgb.as_raw()[range];
            if a == z {
                return true;
            }
            // The maximum channel delta can be vectorized on baseline x86-64.
            // A row with a single outlier must still retire the whole proof.
            tolerance != 0
                && a.iter()
                    .zip(z)
                    .fold(0_u8, |d, (&x, &y)| d.max(x.abs_diff(y)))
                    <= tolerance
        })
    }
    pub(crate) fn unchanged_client(&self, other: &Self) -> bool {
        !self.paint_pending && !other.paint_pending && self.matches_client(other, 0)
    }
    #[cfg(any(windows, test))]
    pub(crate) fn matches_hit(&self, other: &Self, hit: &Hit) -> bool {
        if hit.transferred || hit.compared.is_some() {
            self.unchanged_client(other)
        } else {
            self.same(other, Some(hit.bounds))
        }
    }
    pub fn same(&self, other: &Self, bounds: Option<Bounds>) -> bool {
        bounds.is_none_or(|rect| self.region(rect).is_some()) && self.matches_client(other, 17)
    }
}

pub(super) enum Answer {
    Found(Hit),
    Hint(Bounds, &'static str, f32),
    Blocked(&'static str),
    Absent,
}
impl Answer {
    pub fn hint(value: &Value, frame: &Frame) -> Self {
        if value["hint"] != true
            || value["safe"] != false
            || value["protected"] != false
            || value["unique"] != false
            || value["found"] != true
        {
            return Self::Absent;
        }
        let kind = match value["source"].as_str() {
            Some("ocr") => "Подпись",
            Some("spoken-label") => "По голосу",
            Some("glyph") => "Значок",
            Some("field") => "Поле",
            Some("control-field") => "Поле ввода",
            Some("control-arrow") => "Стрелка",
            Some("control-select") => "Стрелка списка",
            Some("control-check") => "Флажок",
            Some("control-radio") => "Переключатель",
            Some("paper-amount") => "Сумма",
            Some("list-row") => "Строка списка",
            Some("paper-compare") => "Номер, дата и сумма совпадают",
            Some("paper-text") => "Надпись",
            Some("paper-edit") => "Поле ввода",
            Some("paper-select") => "Стрелка списка",
            Some("paper-button") => "Кнопка",
            Some("paper-check-on") => "Флажок установлен",
            Some("paper-check-off") => "Флажок снят",
            Some("paper-radio-on") => "Выбрано",
            Some("paper-radio-off") => "Не выбрано",
            _ => return Self::Absent,
        };
        let Some(score) = value["confidence"]
            .as_f64()
            .filter(|f| (0.0..=1.0).contains(f) && *f > 0.)
        else {
            return Self::Absent;
        };
        let Ok(bounds) = serde_json::from_value::<Bounds>(value["bbox"].clone()) else {
            return Self::Absent;
        };
        if frame.region(bounds).is_none() {
            return Self::Absent;
        }
        Self::Hint(bounds, kind, score as f32)
    }
    pub fn read(value: &Value, goal: &str, frame: &Frame) -> Self {
        if value["source"] == "verified-row" || value.get("reference").is_some() {
            return Self::Blocked("Сверка требует отдельного подтверждения.");
        }
        Self::exact(value, goal, frame)
    }
    fn exact(value: &Value, goal: &str, frame: &Frame) -> Self {
        if value["hint"] == true
            || value["source"]
                .as_str()
                .is_some_and(|s| s.starts_with("paper-"))
            || matches!(
                value["source"].as_str(),
                Some(
                    "control-field"
                        | "control-arrow"
                        | "control-select"
                        | "control-check"
                        | "control-radio"
                        | "list-row"
                )
            )
        {
            return Self::Blocked("Подсказки доступны только для просмотра.");
        }
        if value.get("error").is_some_and(|v| !v.is_null() && v != "") {
            return Self::Blocked("Нет достоверного ответа распознавания.");
        }
        if value["found"] != true {
            return Self::Absent;
        }
        if value["unique"] != true || value["count"].as_u64().is_some_and(|n| n != 1) {
            return Self::Blocked("Нужна одна видимая цель с полной подписью.");
        }
        if value["safe"] != true || value["protected"] == true {
            return Self::Blocked(PROTECTED);
        }
        let Ok(bounds) = serde_json::from_value::<Bounds>(value["bbox"].clone()) else {
            return Self::Blocked("Не удалось проверить границы цели.");
        };
        let hit = Hit {
            label: value["label"].as_str().unwrap_or_default().to_owned(),
            transferred: false,
            compared: None,
            bounds,
            score: value["confidence"].as_f64().unwrap_or_default() as f32,
        };
        if frame.validate(goal, &hit).is_err() {
            return Self::Blocked("Подпись, уверенность или действие не прошли проверку.");
        }
        Self::Found(hit)
    }
    /// The literal label, linked amount and date must appear in distinct
    /// fields on the same line. These checks never grant other actions.
    pub(super) fn comparison(
        value: &Value,
        goal: &str,
        frame: &Frame,
        select: bool,
    ) -> (Self, Option<[Bounds; 2]>) {
        let absent = || (Self::Absent, None);
        let Some(key) = super::form::comparison(goal) else {
            return absent();
        };
        if value["found"] == false && value["hint"] == true && !select {
            let note = match value["discrepancy"].as_str() {
                Some("amount") => "Номер и дата совпадают. Сумма отличается.",
                Some("date") => "Номер и сумма совпадают. Дата отличается.",
                Some("both") => "Номер совпадает. Сумма и дата отличаются.",
                Some("id") => "Нет единственной видимой строки с этим номером. Прокрути список.",
                _ => "Не могу уверенно прочитать все поля одной строки.",
            };
            return (Self::Blocked(note), None);
        }
        let mut answer = if select {
            if value["source"] != "verified-row"
                || value["reference"] != goal
                || value["label"] != key
                || value["protected"] != false
                || value["confidence"].as_f64().unwrap_or(0.) < 0.90
            {
                return absent();
            }
            let Self::Found(hit) = Self::exact(value, key, frame) else {
                return absent();
            };
            Self::Found(hit)
        } else if value["source"] == "paper-compare" && value["label"] == goal {
            Self::hint(value, frame)
        } else {
            return absent();
        };
        let Some(id) = answer.bounds() else {
            return absent();
        };
        let Ok(fields) = serde_json::from_value::<[Bounds; 2]>(value["fields"].clone()) else {
            return absent();
        };
        let mut regions = [id, fields[0], fields[1]];
        if regions.iter().any(|v| frame.region(*v).is_none()) {
            return absent();
        }
        let center = (id[1] + id[3]) * 0.5;
        if !fields.iter().all(|[_, y, _, b]| {
            *y < center && center < *b && id[1] < (*y + *b) * 0.5 && (*y + *b) * 0.5 < id[3]
        }) {
            return absent();
        }
        regions.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if regions.windows(2).any(|pair| pair[0][2] >= pair[1][0]) {
            return absent();
        }
        if let Self::Found(hit) = &mut answer {
            hit.compared = Some(fields);
        }
        (answer, Some(fields))
    }
    pub fn bounds(&self) -> Option<Bounds> {
        match self {
            Self::Found(v) => Some(v.bounds),
            Self::Hint(bounds, ..) => Some(*bounds),
            _ => None,
        }
    }
}
