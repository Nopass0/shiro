//! Deliberately small draft format. Exactly two MIME parts and no addressees.
//! Existing files must round-trip byte for byte in our own format.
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
    pub fn verify(raw: &[u8], name: &str, doc: &[u8]) -> Result<Self, String> {
        let text = std::str::from_utf8(raw).map_err(|_| WRONG)?;
        let (header, parts) = text
            .strip_prefix(HEAD)
            .ok_or(WRONG)?
            .split_once(PARTS)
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
        let (content, _) = parts.split_once(ATTACH).ok_or(WRONG)?;
        if content.len() > 24576 {
            return Err(WRONG.into());
        }
        let data = STANDARD
            .decode(content.replace("\r\n", ""))
            .map_err(|_| WRONG)?;
        let body = String::from_utf8(data)
            .map_err(|_| WRONG)?
            .replace("\r\n", "\n");
        let parsed = Self { subject, body };
        // This also rejects extra headers, recipients, hidden MIME parts,
        // renamed attachments or a different document with the same name.
        if !parsed.valid() || parsed.encode(name, doc)? != raw {
            return Err(WRONG.into());
        }
        Ok(parsed)
    }
}
