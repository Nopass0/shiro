//! Capability for the last operation of an explicit Notepad practice route.
//! No caption can manufacture this from a frame returned by the worker.
use crate::Target;

pub(crate) const MANUAL_OPEN: &str =
    "Не удалось подтвердить выбранный учебный TXT в Блокноте. Открой его вручную.";

pub(crate) fn open(label: &str) -> bool {
    matches!(label.to_lowercase().as_str(), "open" | "открыть")
}

pub(crate) fn plain_file(label: &str) -> bool {
    let Some((name, extension)) = label.rsplit_once('.') else {
        return false;
    };
    if !extension.eq_ignore_ascii_case("txt")
        || name.trim() != name
        || name.is_empty()
        || name.len() > 80
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b' '))
    {
        return false;
    }
    let name = name.to_ascii_uppercase();
    if matches!(name.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return false;
    }
    !((name.starts_with("COM") || name.starts_with("LPT"))
        && name.len() == 4
        && name.as_bytes()[3].is_ascii_digit())
}

pub(crate) fn available() -> bool {
    std::env::args_os().any(|s| s == "--route-practice")
}

pub(crate) fn dialog(t: &Target) -> bool {
    t.app.eq_ignore_ascii_case("notepad.exe")
        && t.class == "#32770"
        && matches!(
            t.title.to_lowercase().as_str(),
            "open" | "открыть" | "открытие" | "открытие файла"
        )
}

#[derive(Clone)]
pub(crate) struct Selection {
    file: String,
    window: Target,
}

impl Selection {
    pub(super) fn new(win: &Target, filename: &str) -> Option<Self> {
        if !plain_file(filename) || !dialog(win) {
            return None;
        }
        Some(Self {
            file: filename.to_owned(),
            window: win.clone(),
        })
    }

    pub(crate) fn matches(&self, t: &Target, current: &str) -> bool {
        &self.window == t && plain_file(current) && self.file.eq_ignore_ascii_case(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Target {
        Target {
            app: "notepad.exe".into(),
            handle: 35,
            pid: 71,
            title: "Open".into(),
            class: "#32770".into(),
            rect: [11, 25, 751, 552],
        }
    }
    #[test]
    fn only_a_plain_txt_basename_from_one_specific_dialog_is_eligible() {
        let t = sample();
        let p = Selection::new(&t, "List 17.txt").unwrap();
        for text in ["List 17.txt", "LIST 17.TXT"] {
            assert!(p.matches(&t, text));
        }
        for text in [
            r"Z:\test\List 17.txt",
            r"\\host\share\List 17.txt",
            "not.txt",
            "../List 17.txt",
            "List 17.txt:private",
            "List 17.txt.exe",
            "List 17.txt ",
            "List 17.txt\u{200b}",
            "List 17.txt\u{202e}",
            "List\n17.txt",
            "List 17 .txt",
            ".txt",
            "CON.txt",
            "AuX.TXT",
            "LPT9.txt",
            "COM0.TXT",
            "test%USER%.txt",
            "file:///List17.txt",
            "calc.exe.txt",
            "list*.txt",
            "*.txt",
            "foo.lnk",
            "ß.txt",
        ] {
            assert!(!p.matches(&t, text));
            if text != "not.txt" {
                assert!(!plain_file(text), "{text:?}");
            }
        }
        for i in 0..6 {
            let mut u = t.clone();
            match i {
                0 => u.title = "Save As".into(),
                1 => u.class = "Notepad".into(),
                2 => u.app = "explorer.exe".into(),
                3 => u.pid += 1,
                4 => u.handle += 1,
                _ => u.rect = [21, 25, 761, 552],
            }
            assert!(!p.matches(&u, "List 17.txt"));
            if i < 3 {
                assert!(Selection::new(&u, "List 17.txt").is_none());
            }
        }
    }
}
