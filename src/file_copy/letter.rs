//! A user-selected plain document, a separate editable working file and
//! one unsent local message. Nothing from document text is ever executed.
use super::*;
mod mime;
pub(crate) use mime::Letter;
mod view;
pub use view::Letters;

const FOLDER: &str = "Письмо Shiro";
const MAX_DOC: u64 = 1024 * 1024;
const LIMIT: u64 = 2 * 1024 * 1024;
const BAD_DOC: &str = "Нужен непустой TXT или CSV до 1 МиБ с кодировкой UTF-8 или UTF-16 с BOM.";
const REVIEW: &str = "Файл изменился. Перечитай и проверь рабочую копию заново.";

fn safe_text(text: &str) -> bool {
    !text.chars().any(|c|(c.is_control()&&!matches!(c,'\t'|'\n'|'\r'))
        ||matches!(c,'\u{061c}'|'\u{200b}'..='\u{200f}'|'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'|'\u{feff}'))
}
fn decode(bytes: &[u8]) -> Result<String, String> {
    let text = if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        if bytes.len() % 2 != 0 {
            return Err(BAD_DOC.into());
        }
        let le = bytes[0] == 0xff;
        let units = bytes[2..].chunks_exact(2).map(|s| {
            let pair = [s[0], s[1]];
            if le {
                u16::from_le_bytes(pair)
            } else {
                u16::from_be_bytes(pair)
            }
        });
        char::decode_utf16(units)
            .collect::<Result<String, _>>()
            .map_err(|_| BAD_DOC)?
    } else {
        std::str::from_utf8(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes))
            .map_err(|_| BAD_DOC)?
            .to_owned()
    };
    if text.trim().is_empty() || !safe_text(&text) {
        return Err(BAD_DOC.into());
    }
    Ok(text.replace("\r\n", "\n").replace('\r', "\n"))
}
fn ordinary_doc(path: &Path) -> bool {
    let name = path.file_name().and_then(|v| v.to_str()).unwrap_or("");
    let ext = path.extension().and_then(|v| v.to_str()).unwrap_or("");
    if !ext.eq_ignore_ascii_case("txt") && !ext.eq_ignore_ascii_case("csv") {
        return false;
    }
    if name.len() > 210 || name.starts_with('.') || !safe_text(name) || !local::relative(name) {
        return false;
    }
    let Ok(m) = fs::symlink_metadata(path) else {
        return false;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows::Win32::Storage::FileSystem::{
            FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_OFFLINE, FILE_ATTRIBUTE_SYSTEM,
        };
        if m.file_attributes()
            & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM | FILE_ATTRIBUTE_OFFLINE).0
            != 0
        {
            return false;
        }
    }
    m.is_file() && local::ordinary(&m) && (1..=MAX_DOC).contains(&m.len())
}

fn files(root: &Path, stop: &Halt) -> Result<Vec<PathBuf>, String> {
    let _guard = guard_dirs(root)?;
    let mut chosen = Vec::new();
    for (n, item) in fs::read_dir(root).map_err(|_| INVALID)?.enumerate() {
        stop.check()?;
        if n >= 4000 || chosen.len() >= 160 {
            return Err("Слишком много файлов. Выбери папку поменьше.".into());
        }
        let path = item.map_err(|_| INVALID)?.path();
        if ordinary_doc(&path) {
            chosen.push(path);
        }
    }
    if chosen.is_empty() {
        return Err(BAD_DOC.into());
    }
    chosen.sort_by_cached_key(|v| {
        v.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase()
    });
    Ok(chosen)
}

// Keep the same file and parent handles open throughout validation and write.
struct Held {
    _dirs: Vec<File>,
    _file: File,
    stamp: Stamp,
    data: Vec<u8>,
}
impl Held {
    fn open(path: &Path, limit: u64, stop: &Halt) -> Result<Self, String> {
        stop.check()?;
        let dirs = guard_dirs(parent(path)?)?;
        let mut file = source(path)?;
        if file.metadata().map_err(|_| CHANGED)?.len() > limit {
            return Err(BAD_DOC.into());
        }
        let stamp = stream(&mut file, None, stop)?;
        if stamp.bytes > limit {
            return Err(BAD_DOC.into());
        }
        file.rewind().map_err(|_| CHANGED)?;
        let mut data = Vec::with_capacity(stamp.bytes as usize);
        (&mut file)
            .take(limit + 1)
            .read_to_end(&mut data)
            .map_err(|_| CHANGED)?;
        stop.check()?;
        if data.len() as u64 != stamp.bytes
            || <[u8; 32]>::from(Sha256::digest(&data)) != stamp.digest
        {
            return Err(CHANGED.into());
        }
        Ok(Self {
            _dirs: dirs,
            _file: file,
            stamp,
            data,
        })
    }
}

#[derive(Clone)]
struct Case {
    path: PathBuf,
    original: Stamp,
    working: bool,
}
struct Checked {
    stamp: Stamp,
    text: String,
    draft: Option<Letter>,
}
impl Case {
    fn name(&self) -> &str {
        self.path
            .file_name()
            .and_then(|v| v.to_str())
            .unwrap_or_default()
    }
    fn folder(&self) -> PathBuf {
        self.path.with_file_name(FOLDER)
    }
    fn copy(&self) -> PathBuf {
        self.folder().join(self.name())
    }
    fn message(&self) -> PathBuf {
        self.folder().join(format!("{}.eml", self.name()))
    }
    fn csv(&self) -> bool {
        self.name().to_ascii_lowercase().ends_with(".csv")
    }
    fn load(path: PathBuf, stop: &Halt) -> Result<(Self, String), String> {
        stop.check()?;
        let _root = guard_dirs(parent(&path)?)?;
        if !ordinary_doc(&path) {
            return Err(BAD_DOC.into());
        }
        let input = Held::open(&path, MAX_DOC, stop)?;
        let text = decode(&input.data)?;
        let mut case = Self {
            original: input.stamp,
            path,
            working: false,
        };
        let folder = case.folder();
        match fs::symlink_metadata(&folder) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Ok(m) if m.is_dir() && local::ordinary(&m) => {
                let _guard = guard_dirs(&folder)?;
                match fs::symlink_metadata(case.copy()) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                    Ok(_) if ordinary_doc(&case.copy()) => case.working = true,
                    _ => return Err(INVALID.into()),
                }
                if !case.working && fs::symlink_metadata(case.message()).is_ok() {
                    return Err(EXISTS.into());
                }
            }
            _ => return Err(INVALID.into()),
        }
        Ok((case, text))
    }
    fn create(&self, stop: &Halt) -> Result<(), String> {
        stop.check()?;
        let _root = guard_dirs(parent(&self.path)?)?;
        if self.working || !ordinary_doc(&self.path) {
            return Err(EXISTS.into());
        }
        let plan = Plan {
            path: self.path.clone(),
            stamp: self.original.clone(),
        };
        plan.into_folder(FOLDER, stop)?;
        Ok(())
    }
    fn matched(&self, stop: &Halt) -> Result<(Held, Held), String> {
        if !self.working {
            return Err(CHANGED.into());
        }
        let original = Held::open(&self.path, MAX_DOC, stop)?;
        if original.stamp != self.original || !ordinary_doc(&self.path) {
            return Err(CHANGED.into());
        }
        let folder = self.folder();
        let _guard = guard_dirs(&folder)?;
        if !ordinary_doc(&self.copy()) {
            return Err(BAD_DOC.into());
        }
        let current = Held::open(&self.copy(), MAX_DOC, stop)?;
        if current.stamp.file_id == self.original.file_id {
            return Err(INVALID.into());
        }
        Ok((original, current))
    }
    fn review(&self, stop: &Halt) -> Result<Checked, String> {
        let (_original, current) = self.matched(stop)?;
        let text = decode(&current.data)?;
        let draft = match fs::symlink_metadata(self.message()) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Ok(_) => {
                let saved = Held::open(&self.message(), LIMIT, stop)?;
                Some(Letter::verify(&saved.data, self.name(), &current.data)?)
            }
            Err(_) => return Err(mime::WRONG.into()),
        };
        stop.check()?;
        Ok(Checked {
            stamp: current.stamp,
            text,
            draft,
        })
    }
    fn save(&self, checked: &Stamp, letter: &Letter, stop: &Halt) -> Result<Checked, String> {
        let (_original, current) = self.matched(stop)?;
        if &current.stamp != checked {
            return Err(REVIEW.into());
        }
        let text = decode(&current.data)?;
        let packet = letter.encode(self.name(), &current.data)?;
        if packet.len() as u64 > LIMIT {
            return Err(FAILED.into());
        }
        stop.check()?;
        let draft = write_exclusive(&self.message(), |file| {
            stop.check()?;
            file.write_all(&packet).map_err(|_| FAILED)?;
            file.sync_all().map_err(|_| FAILED)?;
            file.rewind().map_err(|_| FAILED)?;
            let mut stored = Vec::with_capacity(packet.len());
            file.take(LIMIT + 1)
                .read_to_end(&mut stored)
                .map_err(|_| FAILED)?;
            if packet != stored {
                return Err(FAILED.into());
            }
            let checked = Letter::verify(&stored, self.name(), &current.data)?;
            stop.check()?;
            Ok(checked)
        })?;
        Ok(Checked {
            stamp: current.stamp,
            text,
            draft: Some(draft),
        })
    }
    fn edit(&self, stop: &Halt) -> Result<(), String> {
        if self.csv() {
            return Err("CSV доступен только как текст.".into());
        }
        let (_input, copy) = self.matched(stop)?;
        match fs::symlink_metadata(self.message()) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            _ => {
                return Err(
                    "Черновик уже существует. Перечитай документ и проверь вложение.".into(),
                )
            }
        }
        decode(&copy.data)?;
        stop.check()?;
        #[cfg(windows)]
        {
            let app = crate::desktop::system_path(false)?.join("notepad.exe");
            std::process::Command::new(app)
                .arg(self.copy())
                .spawn()
                .map_err(|_| "Не удалось открыть Блокнот.")?;
            Ok(())
        }
        #[cfg(not(windows))]
        Err("Блокнот доступен в Windows.".into())
    }
}

#[cfg(test)]
#[path = "../../tests/file_copy/letter.rs"]
mod tests;
