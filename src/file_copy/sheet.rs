//! Один выбранный CSV, XLSX или EML. До повторной сверки записи нет.
pub(crate) use super::letter::Letter;
use super::*;
pub(crate) mod folder;
mod statement;
use folder::{Batch, Undo};

const INPUT_LIMIT: u64 = 1024 * 1024;
const OUTPUT_LIMIT: usize = 2 * 1024 * 1024;
const FORMAT: &str = "Выбери непустой CSV, XLSX или EML до 1 МиБ.";
pub(crate) const FOLDER: &str = "Сверка Shiro";
pub(crate) const AUDIT_LIMIT: usize = 64 * 1024;
pub(crate) const STATEMENT: &str = "Отчёт по сверке.docx";
const DRAFT_LIMIT: usize = 3 * 1024 * 1024;
const DRAFT_ERROR: &str = "Не удалось проверить письмо и вложение. Сверенная книга сохранена.";

pub(crate) struct Published {
    original: Snapshot,
    book: Stamp,
    message: Option<PathBuf>,
    undo: Option<Undo>,
}

impl Published {
    pub(crate) fn digest(&self) -> String {
        local::sha256_hex(self.book.digest)
    }
    pub(crate) fn undo(&self) -> Option<Undo> {
        self.undo.clone()
    }
    pub(crate) fn save_training_note(
        &self,
        bytes: &[u8],
        stop: &Halt,
        global: &Halt,
    ) -> Result<(), String> {
        stop.check()?;
        global.check()?;
        if self.original.kind != "eml"
            || !self.original.new_folder_only
            || self.original.batch.is_some()
            || self.original.peer.is_some()
            || bytes.len() > 64 * 1024
            || !bytes.starts_with(b"PK\x03\x04")
        {
            return Err(INVALID.into());
        }
        let path = self.path();
        let _guard = guard_dirs(parent(&path)?)?;
        let destination = path.with_file_name("Сводка по сверке.docx");
        let (mut original, stamp, _) = snapshot(&self.original.path, stop, INPUT_LIMIT)?;
        let (mut book, book_stamp, _) = snapshot(&path, stop, OUTPUT_LIMIT as u64)?;
        if stamp != self.original.stamp
            || book_stamp != self.book
            || stamp.file_id == book_stamp.file_id
        {
            return Err(CHANGED.into());
        }
        let expected: [u8; 32] = Sha256::digest(bytes).into();
        write_exclusive(&destination, |file| {
            stop.check()?;
            global.check()?;
            file.write_all(bytes).map_err(|_| FAILED)?;
            file.sync_all().map_err(|_| FAILED)?;
            let copy = stream(file, None, stop)?;
            if copy.bytes != bytes.len() as u64
                || copy.digest != expected
                || [stamp.file_id, book_stamp.file_id].contains(&copy.file_id)
                || stream(&mut original, None, stop)? != stamp
                || stream(&mut book, None, stop)? != book_stamp
                || identity(&source(&self.original.path)?)? != stamp.file_id
                || identity(&source(&path)?)? != book_stamp.file_id
            {
                return Err(CHANGED.into());
            }
            global.check()?;
            stop.check()
        })
    }

    pub(crate) fn path(&self) -> PathBuf {
        self.original.output()
    }
    pub(crate) fn destination(&self) -> Option<&Path> {
        self.message.as_deref()
    }
    pub(crate) fn filename(details: bool) -> &'static str {
        if details {
            "Данные и сверка.xlsx"
        } else {
            "Сверка.xlsx"
        }
    }

    pub(crate) fn save_draft(
        &self,
        letter: &Letter,
        audit: &[u8],
        details: bool,
        stop: &Halt,
        global: &Halt,
    ) -> Result<PathBuf, String> {
        Ok(self
            .save_with_undo(letter, audit, details, None, stop, global)?
            .0)
    }
    pub(crate) fn save_with_undo(
        &self,
        letter: &Letter,
        audit: &[u8],
        details: bool,
        statement: Option<&[u8]>,
        stop: &Halt,
        global: &Halt,
    ) -> Result<(PathBuf, Option<Undo>), String> {
        stop.check()?;
        global.check()?;
        let destination = self.destination().ok_or(EXISTS)?;
        let path = self.path();
        let _guard = guard_dirs(parent(&path)?)?;
        if let Some(group) = &self.undo {
            group.verify_destination(&_guard, stop, global)?;
        }
        if parent(destination)? != parent(&path)?
            || (details && self.original.peer.is_some())
            || !letter.valid()
            || audit.is_empty()
            || audit.len() > AUDIT_LIMIT
        {
            return Err(DRAFT_ERROR.into());
        }
        let (mut original, stamp, _) = snapshot(&self.original.path, stop, INPUT_LIMIT)?;
        let mut peer = self.original.lock_peer(stop)?;
        let (mut book, book_stamp, bytes) = snapshot(&path, stop, OUTPUT_LIMIT as u64)?;
        if stamp != self.original.stamp
            || book_stamp != self.book
            || stamp.file_id == book_stamp.file_id
        {
            return Err(CHANGED.into());
        }
        let name = Self::filename(details);
        let attachment = if details { bytes.as_slice() } else { audit };
        // Разрешён только проверенный в текущем сеансе DOCX. Сводка
        // исключает исходные строки даже при ошибке состояния интерфейса.
        let mut report = None;
        let data = if let Some(expected) = statement {
            if details
                || peer.is_some()
                || self.original.batch.is_none()
                || !self.undo.as_ref().is_some_and(|u| u.has_statement())
            {
                return Err(DRAFT_ERROR.into());
            }
            let doc = path.with_file_name(STATEMENT);
            let (file, st, local) = snapshot(&doc, stop, AUDIT_LIMIT as u64)?;
            if local != expected || [stamp.file_id, book_stamp.file_id].contains(&st.file_id) {
                return Err(CHANGED.into());
            }
            report = Some(Peer {
                _dirs: vec![],
                file,
                path: doc,
                stamp: st,
            });
            letter.encode_pair(audit, &local)?
        } else {
            letter.encode(name, attachment)?
        };
        if !attachment.starts_with(b"PK\x03\x04") || data.len() > DRAFT_LIMIT {
            return Err(DRAFT_ERROR.into());
        }
        let verify = |raw: &[u8]| {
            let checked = if let Some(word) = statement {
                Letter::pair(raw).is_ok_and(|(content, tab, doc)| {
                    &content == letter && tab == audit && doc == word
                })
            } else {
                Letter::verify(raw, name, attachment).is_ok_and(|value| &value == letter)
            };
            if checked {
                Ok(())
            } else {
                Err(String::from(DRAFT_ERROR))
            }
        };
        verify(&data)?;
        stop.check()?;
        global.check()?;
        let written = write_exclusive(destination, |file| {
            for chunk in data.chunks(65536) {
                stop.check()?;
                global.check()?;
                file.write_all(chunk).map_err(|_| FAILED)?;
            }
            file.sync_all().map_err(|_| FAILED)?;
            file.rewind().map_err(|_| FAILED)?;
            let mut observed = Vec::with_capacity(data.len());
            (&mut *file)
                .take(DRAFT_LIMIT as u64 + 1)
                .read_to_end(&mut observed)
                .map_err(|_| FAILED)?;
            let id = identity(file)?;
            if observed != data
                || [stamp.file_id, book_stamp.file_id].contains(&id)
                || peer.as_ref().is_some_and(|p| p.stamp.file_id == id)
                || report.as_ref().is_some_and(|p| p.stamp.file_id == id)
            {
                return Err(DRAFT_ERROR.into());
            }
            verify(&observed)?;
            if let Some(guard) = peer.as_mut() {
                guard.verify(stop)?;
            }
            if let Some(guard) = report.as_mut() {
                guard.verify(stop)?;
            }
            if stream(&mut original, None, stop)? != stamp
                || stream(&mut book, None, stop)? != book_stamp
                || identity(&source(&self.original.path)?)? != stamp.file_id
                || identity(&source(&path)?)? != book_stamp.file_id
            {
                return Err(CHANGED.into());
            }
            global.check()?;
            stop.check()?;
            stream(file, None, stop)
        })?;
        let undo = self
            .undo
            .as_ref()
            .map(|item| item.with_letter(&_guard, destination, &written, statement.is_some(), stop))
            .transpose()?;
        Ok((destination.to_owned(), undo))
    }
}

#[derive(Clone)]
pub(crate) struct Snapshot {
    path: PathBuf,
    output: PathBuf,
    stamp: Stamp,
    kind: &'static str,
    new_folder_only: bool,
    peer: Option<(PathBuf, Stamp)>,
    batch: Option<Batch>,
}

// Для пары оставляем открытыми обе цепочки каталогов и оба файла.
// На Windows исходные файлы открыты для чтения без разделения записи.
struct Peer {
    _dirs: Vec<File>,
    file: File,
    path: PathBuf,
    stamp: Stamp,
}
impl Peer {
    fn verify(&mut self, stop: &Halt) -> Result<(), String> {
        if stream(&mut self.file, None, stop)? != self.stamp
            || identity(&source(&self.path)?)? != self.stamp.file_id
        {
            return Err(CHANGED.into());
        }
        Ok(())
    }
}

fn snapshot(path: &Path, halt: &Halt, limit: u64) -> Result<(File, Stamp, Vec<u8>), String> {
    halt.check()?;
    let mut file = source(path)?;
    let m = file.metadata().map_err(|_| INVALID)?;
    if !(1..=limit).contains(&m.len()) {
        return Err(FORMAT.into());
    }
    let expected = stream(&mut file, None, halt)?;
    if expected.bytes != m.len() {
        return Err(CHANGED.into());
    }
    file.rewind().map_err(|_| CHANGED)?;
    let mut data = Vec::with_capacity(expected.bytes as usize);
    (&mut file)
        .take(limit + 1)
        .read_to_end(&mut data)
        .map_err(|_| CHANGED)?;
    if data.len() as u64 != expected.bytes
        || <[u8; 32]>::from(Sha256::digest(&data)) != expected.digest
    {
        return Err(CHANGED.into());
    }
    halt.check()?;
    Ok((file, expected, data))
}

impl Snapshot {
    pub(crate) fn load(path: PathBuf, halt: &Halt) -> Result<(Self, Vec<u8>), String> {
        Self::load_inner(path, halt, None)
    }
    fn load_inner(
        path: PathBuf,
        halt: &Halt,
        batch: Option<Batch>,
    ) -> Result<(Self, Vec<u8>), String> {
        let _guard = guard_dirs(parent(&path)?)?;
        let ext = path.extension().and_then(|s| s.to_str()).ok_or(FORMAT)?;
        let kind = if ext.eq_ignore_ascii_case("csv") {
            "csv"
        } else if ext.eq_ignore_ascii_case("xlsx") {
            "xlsx"
        } else if ext.eq_ignore_ascii_case("eml") {
            "eml"
        } else {
            return Err(FORMAT.into());
        };
        let (_, stamp, data) = snapshot(&path, halt, INPUT_LIMIT)?;
        let child = path.with_file_name(FOLDER);
        let output = if let Some(b) = &batch {
            b.output()
        } else if kind == "eml" {
            // Для имён писем часто используют тему или адрес. В имя новой
            // книги не попадает ни эта строка, ни имя файла из заголовка MIME.
            let _child_guard = match fs::symlink_metadata(&child) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(_) => return Err(INVALID.into()),
                Ok(_) => Some(guard_dirs(&child)?),
            };
            (1..=100)
                .map(|n| child.join(format!("Вложение — сверка {n:02}.xlsx")))
                .find(|p| {
                    fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
                })
                .ok_or(EXISTS)?
        } else {
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            child.join(format!("{stem} — сверка.xlsx"))
        };
        Ok((
            Self {
                path,
                output,
                stamp,
                kind,
                new_folder_only: batch.is_some(),
                peer: None,
                batch,
            },
            data,
        ))
    }
    pub(crate) fn kind(&self) -> &'static str {
        self.kind
    }
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
    pub(crate) fn digest(&self) -> String {
        local::sha256_hex(self.stamp.digest)
    }

    pub(crate) fn output(&self) -> PathBuf {
        self.output.clone()
    }
    pub(crate) fn from_folder(&self) -> bool {
        self.batch.is_some()
    }
    // Разрешение учебного режима относится к ещё не созданной папке
    // единственного сеанса. Обычный ручной режим допускает соседние копии.
    pub(crate) fn require_new_folder(&mut self) {
        self.new_folder_only = true;
    }

    pub(crate) fn paired(&self, other: &Self) -> Result<Self, String> {
        if self.peer.is_some()
            || other.peer.is_some()
            || self.new_folder_only
            || other.new_folder_only
            || self.kind == "eml"
            || other.kind == "eml"
            || self.stamp.file_id == other.stamp.file_id
        {
            return Err("Выбери две разные локальные копии CSV или XLSX.".into());
        }
        let _guard = guard_dirs(parent(&self.path)?)?;
        let child = self.path.with_file_name(FOLDER);
        let _child_guard = match fs::symlink_metadata(&child) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(_) => return Err(INVALID.into()),
            Ok(_) => Some(guard_dirs(&child)?),
        };
        let output = (1..=100)
            .map(|n| child.join(format!("Сопоставление {n:02}.xlsx")))
            .find(|p| {
                fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            })
            .ok_or(EXISTS)?;
        Ok(Self {
            output,
            peer: Some((other.path.clone(), other.stamp.clone())),
            ..self.clone()
        })
    }
    fn lock_peer(&self, stop: &Halt) -> Result<Option<Peer>, String> {
        let Some((path, stamp)) = &self.peer else {
            return Ok(None);
        };
        let dirs = guard_dirs(parent(path)?)?;
        let (file, observed, _) = snapshot(path, stop, INPUT_LIMIT)?;
        if observed != *stamp {
            return Err(CHANGED.into());
        }
        Ok(Some(Peer {
            _dirs: dirs,
            file,
            path: path.clone(),
            stamp: stamp.clone(),
        }))
    }

    pub(crate) fn read(&self, halt: &Halt) -> Result<Vec<u8>, String> {
        let _guard = guard_dirs(parent(&self.path)?)?;
        let (_, stamp, data) = snapshot(&self.path, halt, INPUT_LIMIT)?;
        if stamp != self.stamp {
            return Err(CHANGED.into());
        }
        Ok(data)
    }

    pub(crate) fn save(
        &self,
        bytes: &[u8],
        stop: &Halt,
        global: &Halt,
    ) -> Result<Published, String> {
        if bytes.is_empty() || bytes.len() > OUTPUT_LIMIT {
            return Err(FAILED.into());
        }
        global.check()?;
        let _source_folder = guard_dirs(parent(&self.path)?)?;
        let mut peer = self.lock_peer(stop)?;
        let (mut input, stamp, _) = snapshot(&self.path, stop, INPUT_LIMIT)?;
        if stamp != self.stamp {
            return Err(CHANGED.into());
        }
        let output = self.output();
        let child = output.parent().ok_or(INVALID)?;
        stop.check()?;
        global.check()?;
        if let Some(group) = &self.batch {
            group.verify(&_source_folder, child)?;
        }
        match fs::create_dir(child) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && !self.new_folder_only => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => return Err(EXISTS.into()),
            Err(_) => return Err(FAILED.into()),
        }
        let _guard = guard_dirs(child)?;
        parent(&output)?;
        // В имя письма не попадают ни исходное имя, ни имена листов.
        let message = (1..=100)
            .map(|n| child.join(format!("Черновик сверки {n:02}.eml")))
            .find(|p| {
                fs::symlink_metadata(p).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            });
        let expected: [u8; 32] = Sha256::digest(bytes).into();
        stop.check()?;
        global.check()?;
        let written = write_exclusive(&output, |file| {
            for chunk in bytes.chunks(65536) {
                stop.check()?;
                global.check()?;
                file.write_all(chunk).map_err(|_| FAILED)?;
            }
            file.sync_all().map_err(|_| FAILED)?;
            let recorded = stream(file, None, stop)?;
            if recorded.bytes != bytes.len() as u64
                || recorded.digest != expected
                || recorded.file_id == stamp.file_id
                || peer
                    .as_ref()
                    .is_some_and(|p| p.stamp.file_id == recorded.file_id)
            {
                return Err(FAILED.into());
            }
            if let Some(guard) = peer.as_mut() {
                guard.verify(stop)?;
            }
            if stream(&mut input, None, stop)? != stamp
                || identity(&source(&self.path)?)? != stamp.file_id
            {
                return Err(CHANGED.into());
            }
            global.check()?;
            stop.check()?;
            Ok(recorded)
        })?;
        // Windows может обновить время изменения при закрытии последнего
        // дескриптора записи. Для письма запоминаем уже закрытую книгу.
        let changed =
            "Книга записана, но её не удалось открыть повторно. Проверь файл в папке результата.";
        let mut stored = source(&output).map_err(|_| changed)?;
        let book = stream(&mut stored, None, stop).map_err(|_| changed)?;
        if book.file_id != written.file_id
            || book.bytes != written.bytes
            || book.digest != written.digest
        {
            return Err(changed.into());
        }
        global.check()?;
        stop.check()?;
        Ok(Published {
            original: self.clone(),
            undo: Undo::saved(self, book.clone(), &_guard)?,
            book,
            message,
        })
    }
}

#[cfg(test)]
#[path = "../../tests/file_copy/sheet.rs"]
mod tests;
