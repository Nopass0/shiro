//! Минимальный локальный черновик без адресатов. Основной вариант имеет
//! одно вложение. Для сводки и отчёта есть отдельный строго заданный формат.
//! Оба проверяются полной побайтовой пересборкой.
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};

const HEAD: &str = "X-Unsent: 1\r\nMIME-Version: 1.0\r\nSubject: ";
const PARTS:&str="\r\nContent-Type: multipart/mixed; boundary=\"Shiro-Local-Draft\"\r\n\r\n--Shiro-Local-Draft\r\nContent-Type: text/plain; charset=UTF-8\r\nContent-Transfer-Encoding: base64\r\n\r\n";
const ATTACH: &str = "--Shiro-Local-Draft\r\n";
const END: &str = "--Shiro-Local-Draft--\r\n";
pub(super) const WRONG: &str =
    "Не удалось сверить черновик и единственное вложение. Файлы не изменены.";

fn subject(value: &str) -> String {
    let mut words = Vec::new();
    let mut rest = value;
    while !rest.is_empty() {
        let mut n = rest.len().min(42);
        while !rest.is_char_boundary(n) {
            n -= 1;
        }
        let (chunk, next) = rest.split_at(n);
        words.push(format!("=?UTF-8?B?{}?=", STANDARD.encode(chunk)));
        rest = next;
    }
    words.join("\r\n ")
}
fn encode_lines(out: &mut String, bytes: &[u8]) {
    for chunk in bytes.chunks(57) {
        STANDARD.encode_string(chunk, out);
        out.push_str("\r\n");
    }
}
fn file_label(name: &str) -> String {
    let mut out = String::new();
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b"._-".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}
#[derive(Default, Clone, PartialEq, Eq)]
pub(crate) struct Letter {
    pub subject: String,
    pub body: String,
}
impl Letter {
    pub fn valid(&self) -> bool {
        !self.subject.trim().is_empty()
            && self.subject.chars().count() <= 125
            && safe_text(&self.subject)
            && !self.subject.contains(['\r', '\n', '\t'])
            && !self.body.trim().is_empty()
            && self.body.chars().count() <= 3000
            && !self.body.contains('\r')
            && safe_text(&self.body)
    }
    pub fn encode(&self, name: &str, doc: &[u8]) -> Result<Vec<u8>, String> {
        if !self.valid() {
            return Err("Проверь тему и текст письма.".into());
        }
        let label = file_label(name);
        let mut out = format!("{HEAD}{}{PARTS}", subject(&self.subject));
        encode_lines(&mut out, self.body.replace('\n', "\r\n").as_bytes());
        out.push_str(ATTACH);
        if name.ends_with(".xlsx") {
            out.push_str("Content-Type: application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\r\n");
        } else {
            out.push_str("Content-Type: application/octet-stream\r\n");
        }
        out.push_str(&format!(
            "Content-Disposition: attachment;\r\n filename*=UTF-8''{label}\r\n"
        ));
        out.push_str("Content-Transfer-Encoding: base64\r\n\r\n");
        encode_lines(&mut out, doc);
        out.push_str(END);
        Ok(out.into_bytes())
    }
    fn parse<'a>(
        text: &'a str,
        separator: &str,
        boundary: &str,
    ) -> Result<(Self, &'a str), String> {
        let (header, parts) = text
            .strip_prefix(HEAD)
            .ok_or(WRONG)?
            .split_once(separator)
            .ok_or(WRONG)?;
        if header.len() > 2048 {
            return Err(WRONG.into());
        }
        let mut subject = String::new();
        for word in header.split("\r\n ") {
            let b64 = word
                .strip_prefix("=?UTF-8?B?")
                .and_then(|part| part.strip_suffix("?="))
                .ok_or(WRONG)?;
            let data = STANDARD.decode(b64).map_err(|_| WRONG)?;
            subject.push_str(std::str::from_utf8(&data).map_err(|_| WRONG)?);
        }
        let (content, tail) = parts.split_once(boundary).ok_or(WRONG)?;
        if content.len() > 24576 {
            return Err(WRONG.into());
        }
        let data = STANDARD
            .decode(content.replace("\r\n", ""))
            .map_err(|_| WRONG)?;
        let body = String::from_utf8(data)
            .map_err(|_| WRONG)?
            .replace("\r\n", "\n");
        Ok((Self { subject, body }, tail))
    }
    pub fn verify(raw: &[u8], name: &str, doc: &[u8]) -> Result<Self, String> {
        let text = std::str::from_utf8(raw).map_err(|_| WRONG)?;
        let (parsed, _) = Self::parse(text, PARTS, ATTACH)?;
        // This also rejects extra headers, recipients, hidden MIME parts,
        // renamed attachments or a different document with the same name.
        if !parsed.valid() || parsed.encode(name, doc)? != raw {
            return Err(WRONG.into());
        }
        Ok(parsed)
    }
}

// Заголовки и имена вложений ASCII для почтовых программ с разной
// поддержкой filename*. Имена и пути настоящих файлов не добавляются.
const PAIR: &str = concat!(
    "\r\nContent-Type: multipart/mixed; boundary=\"Shiro-Local-Pair-01\"\r\n",
    "\r\n--Shiro-Local-Pair-01\r\nContent-Type: text/plain; charset=UTF-8\r\n",
    "Content-Transfer-Encoding: base64\r\n\r\n"
);
const REVIEW: &str = "--Shiro-Local-Pair-01\r\n";
const SUMMARY: &str = concat!(
    "Content-Type: application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\r\n",
    "Content-Disposition: attachment; filename=\"Sverka.xlsx\"\r\n",
    "Content-Transfer-Encoding: base64\r\n\r\n"
);
const REPORT: &str = concat!(
    "Content-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document\r\n",
    "Content-Disposition: attachment; filename=\"Otchet.docx\"\r\n",
    "Content-Transfer-Encoding: base64\r\n\r\n"
);
const CLOSE: &str = "--Shiro-Local-Pair-01--\r\n";
const INVALID_PAIR: &str =
    "Не удалось сверить письмо со сводкой и отчётом. Вложения не открывались.";
const MAX_PART: usize = 64 << 10;
const MAX_PAIR: usize = 224 << 10;

impl Letter {
    pub(crate) fn encode_pair(&self, xlsx: &[u8], docx: &[u8]) -> Result<Vec<u8>, String> {
        if !self.valid() {
            return Err("Проверь тему и текст письма.".into());
        }
        let mut out = format!("{HEAD}{}{PAIR}", subject(&self.subject));
        encode_lines(&mut out, self.body.replace('\n', "\r\n").as_bytes());
        for (header, data) in [(SUMMARY, xlsx), (REPORT, docx)] {
            if !data.starts_with(b"PK\x03\x04") || data.len() > MAX_PART {
                return Err(INVALID_PAIR.into());
            }
            out.push_str(REVIEW);
            out.push_str(header);
            encode_lines(&mut out, data);
        }
        out.push_str(CLOSE);
        if out.len() > MAX_PAIR {
            return Err(INVALID_PAIR.into());
        }
        Ok(out.into_bytes())
    }

    pub(crate) fn is_pair(raw: &[u8]) -> bool {
        // Для остальных EML оставляем прежнее поведение, в том числе
        // отказ при двух неподдержанных вложениях.
        raw.starts_with(HEAD.as_bytes())
            && raw[..raw.len().min(4096)]
                .windows(PAIR.len())
                .any(|w| w == PAIR.as_bytes())
    }

    pub(crate) fn pair(raw: &[u8]) -> Result<(Self, Vec<u8>, Vec<u8>), String> {
        fn read(data: &str, header: &str) -> Result<Vec<u8>, String> {
            let data = data.strip_prefix(header).ok_or(INVALID_PAIR)?;
            if data.len() > 92 << 10 {
                return Err(INVALID_PAIR.into());
            }
            STANDARD
                .decode(data.replace("\r\n", ""))
                .map_err(|_| INVALID_PAIR.into())
        }
        if raw.len() > MAX_PAIR {
            return Err(INVALID_PAIR.into());
        }
        let text = std::str::from_utf8(raw).map_err(|_| INVALID_PAIR)?;
        let (letter, rest) = Self::parse(text, PAIR, REVIEW).map_err(|_| INVALID_PAIR)?;
        let (sheet, document) = rest
            .strip_suffix(CLOSE)
            .and_then(|v| v.split_once(REVIEW))
            .ok_or(INVALID_PAIR)?;
        let audit = read(sheet, SUMMARY)?;
        let word = read(document, REPORT)?;
        if letter.encode_pair(&audit, &word)? != raw {
            return Err(INVALID_PAIR.into());
        }
        Ok((letter, audit, word))
    }
}

#[cfg(test)]
mod pair_tests {
    use super::*;
    #[test]
    fn pair_sheet_preserves_unicode_and_rejects_any_other_envelope() {
        let note = Letter {
            subject: "Сверка майских расходов и договоров за прошлый год".into(),
            body: "Здравствуйте!\n\nИсправьте, пожалуйста, разницу в 43,06 рубля.".into(),
        };
        let x = b"PK\x03\x04sheet";
        let y = b"PK\x03\x04document";
        let data = note.encode_pair(x, y).unwrap();
        let (back, a, b) = Letter::pair(&data).unwrap();
        assert!(back == note && a == x && b == y && Letter::is_pair(&data));
        assert!(Letter::verify(&data, "Sverka.xlsx", x).is_err());
        let raw = String::from_utf8(data).unwrap();
        for (old, new) in [
            (
                "MIME-Version:",
                "To: example@example.invalid\r\nMIME-Version:",
            ),
            ("Sverka.xlsx", "..\\Doc.xls"),
            ("Otchet.docx", "Otchet.docm"),
            ("X-Unsent: 1", "X-Unsent: 0"),
            ("01--\r\n", "01--\r\nextra"),
            ("text/plain", "text/html"),
        ] {
            assert!(Letter::pair(raw.replacen(old, new, 1).as_bytes()).is_err());
        }
        let regular = note.encode("Sverka.xlsx", x).unwrap();
        assert!(!Letter::is_pair(&regular) && Letter::pair(&regular).is_err());
        assert!(note
            .encode_pair(&[x.as_slice(), &vec![0; MAX_PART]].concat(), y)
            .is_err());
    }
}
