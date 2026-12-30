//! Отдельный локальный каталог. До выбора доступны только имена, размеры,
//! идентификаторы и времена изменения. Отмена — переименование своей папки
//! без замены и удаления. Право отмены живёт только в текущей проверке.
use super::*;
pub(crate) mod scratch;

const CHOOSE: &str = "Нужна локальная папка с обычными CSV, XLSX или EML до 1 МиБ.";
const MANY: &str = "В папке больше 64 подходящих файлов или 1 024 объектов. Выбери папку поменьше.";
const REFUSE: &str = "Проверь папку. Состав или файл изменён. Операция остановлена.";
const BUSY: &str = "Не удалось переименовать папку. Закрой открытые файлы и проверь свободное имя.";
const LIMIT: usize = 64;

type Id = (u64, u64);

#[cfg(windows)]
fn folder_id(dir: &File) -> Result<Id, String> {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::{Foundation::HANDLE, Storage::FileSystem::*};
    let mut details = BY_HANDLE_FILE_INFORMATION::default();
    unsafe { GetFileInformationByHandle(HANDLE(dir.as_raw_handle()), &mut details) }
        .map_err(|_| INVALID)?;
    let m = dir.metadata().map_err(|_| INVALID)?;
    if !m.is_dir() || !selectable(&m) {
        return Err(INVALID.into());
    }
    Ok((
        u64::from(details.dwVolumeSerialNumber),
        (u64::from(details.nFileIndexHigh) << 32) | u64::from(details.nFileIndexLow),
    ))
}

#[cfg(not(windows))]
fn folder_id(dir: &File) -> Result<Id, String> {
    use std::os::unix::fs::MetadataExt;
    let m = dir.metadata().map_err(|_| INVALID)?;
    if !m.is_dir() || !selectable(&m) {
        return Err(INVALID.into());
    }
    Ok((m.dev(), m.ino()))
}

fn selectable(m: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows::Win32::Storage::FileSystem::*;
        let blocked = FILE_ATTRIBUTE_OFFLINE
            | FILE_ATTRIBUTE_REPARSE_POINT
            | FILE_ATTRIBUTE_DEVICE
            | FILE_ATTRIBUTE_HIDDEN
            | FILE_ATTRIBUTE_SYSTEM
            | FILE_ATTRIBUTE_RECALL_ON_OPEN
            | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS;
        if m.file_attributes() & blocked.0 != 0 {
            return false;
        }
    }
    local::ordinary(m)
}

fn dir_key(chain: &[File]) -> Result<Id, String> {
    folder_id(chain.last().ok_or(INVALID)?)
}

fn vacant(path: &Path) -> bool {
    fs::symlink_metadata(path).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
}

#[derive(Clone)]
pub(crate) struct Item {
    path: PathBuf,
    root_id: Id,
    id: Id,
    bytes: u64,
    modified: SystemTime,
}

impl Item {
    fn inspect(path: PathBuf, root_id: Id) -> Result<Self, String> {
        parent(&path)?;
        let name = path.file_name().and_then(|s| s.to_str()).ok_or(CHOOSE)?;
        if name.starts_with(['.', '~'])
            || name.len() > 420
            || !path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| {
                    ["csv", "xlsx", "eml"]
                        .iter()
                        .any(|e| ext.eq_ignore_ascii_case(e))
                })
        {
            return Err(CHOOSE.into());
        }
        let m = fs::symlink_metadata(&path).map_err(|_| CHOOSE)?;
        if !m.is_file() || !selectable(&m) || !(1..=INPUT_LIMIT).contains(&m.len()) {
            return Err(CHOOSE.into());
        }
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows::Win32::Storage::FileSystem::*;
            native::input(&mut options);
            options.access_mode(FILE_READ_ATTRIBUTES.0);
        }
        let file = options.open(&path).map_err(|_| CHOOSE)?;
        let id = identity(&file)?;
        let meta = file.metadata().map_err(|_| CHOOSE)?;
        if !selectable(&meta) || !(1..=INPUT_LIMIT).contains(&meta.len()) {
            return Err(CHOOSE.into());
        }
        Ok(Self {
            path,
            root_id,
            id,
            bytes: meta.len(),
            modified: meta.modified().map_err(|_| CHOOSE)?,
        })
    }

    pub(crate) fn name(&self) -> &str {
        self.path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn open(self, halt: &Halt) -> Result<(Snapshot, Vec<u8>), String> {
        halt.check()?;
        let root = parent(&self.path)?;
        let guard = guard_dirs(root)?;
        if dir_key(&guard)? != self.root_id {
            return Err(CHANGED.into());
        }
        let now = Self::inspect(self.path.clone(), self.root_id)?;
        if now.id != self.id || now.bytes != self.bytes || now.modified != self.modified {
            return Err(CHANGED.into());
        }
        let target = Batch::next(root, self.root_id)?;
        let (source, data) = Snapshot::load_inner(self.path, halt, Some(target))?;
        if source.stamp.file_id != self.id
            || source.stamp.bytes != self.bytes
            || source.stamp.modified != self.modified
        {
            return Err(CHANGED.into());
        }
        Ok((source, data))
    }
}

pub(crate) struct Catalog {
    pub(crate) root: PathBuf,
    pub(crate) items: Vec<Item>,
}
impl Catalog {
    pub(crate) fn list(root: PathBuf, stop: &Halt, global: &Halt) -> Result<Self, String> {
        stop.check()?;
        global.check()?;
        // Без выбора корня диска и необозначенных пользовательских областей.
        if root.file_name().is_none() {
            return Err(CHOOSE.into());
        }
        let guard = guard_dirs(&root)?;
        let id = dir_key(&guard)?;
        let mut items = Vec::new();
        for (n, entry) in fs::read_dir(&root).map_err(|_| CHOOSE)?.enumerate() {
            stop.check()?;
            global.check()?;
            if n >= 1024 {
                return Err(MANY.into());
            }
            let entry = entry.map_err(|_| CHOOSE)?;
            if let Ok(item) = Item::inspect(entry.path(), id) {
                if items.len() >= LIMIT {
                    return Err(MANY.into());
                }
                items.push(item);
            }
        }
        if items.is_empty() {
            return Err(CHOOSE.into());
        }
        items.sort_by_cached_key(|x| x.name().to_lowercase());
        Ok(Self { root, items })
    }
}

#[derive(Clone)]
pub(super) struct Batch {
    root_id: Id,
    target: PathBuf,
    archived: PathBuf,
    // Пользователь дал доступ к одному файлу. Каталог не перечислялся.
    direct: bool,
}
impl Batch {
    fn next(root: &Path, root_id: Id) -> Result<Self, String> {
        (1..=100)
            .map(|n| Self {
                root_id,
                direct: false,
                target: root.join(format!("Сверка Shiro {n:02}")),
                archived: root.join(format!("Отменено Shiro {n:02}")),
            })
            .find(|g| vacant(&g.target) && vacant(&g.archived))
            .ok_or_else(|| EXISTS.into())
    }

    pub(super) fn output(&self) -> PathBuf {
        self.target.join("Сверка.xlsx")
    }

    pub(super) fn verify(&self, parent_guards: &[File], child: &Path) -> Result<(), String> {
        if self.target != child
            || dir_key(parent_guards)? != self.root_id
            || !vacant(&self.archived)
        {
            return Err(CHANGED.into());
        }
        Ok(())
    }
}

impl Snapshot {
    pub(crate) fn direct_mode(&self) -> Option<bool> {
        if !matches!(self.kind, "csv" | "xlsx") || self.peer.is_some() {
            return None;
        }
        match &self.batch {
            Some(group) if group.direct => Some(true),
            None if !self.new_folder_only => Some(false),
            _ => None,
        }
    }

    // Смена пути не даёт доступа к списку файлов. Проверяем только источник
    // и наличие конкретных имён возможных папок до явной записи.
    pub(crate) fn direct_output(
        &self,
        separate: bool,
        stop: &Halt,
        global: &Halt,
    ) -> Result<Self, String> {
        stop.check()?;
        global.check()?;
        if self.direct_mode() != Some(!separate) {
            return Err(INVALID.into());
        }
        let root = parent(&self.path)?;
        if root.file_name().is_none() {
            return Err("Выбери таблицу в папке, а не в корне диска.".into());
        }
        let guard = guard_dirs(root)?;
        let id = dir_key(&guard)?;
        if self.batch.as_ref().is_some_and(|b| b.root_id != id) {
            return Err(CHANGED.into());
        }
        let group = if separate {
            let mut group = Batch::next(root, id)?;
            group.direct = true;
            Some(group)
        } else {
            None
        };
        let (new, _) = Self::load_inner(self.path.clone(), stop, group)?;
        if new.stamp != self.stamp || new.kind != self.kind {
            return Err(CHANGED.into());
        }
        stop.check()?;
        global.check()?;
        Ok(new)
    }
}

#[derive(Clone)]
pub(crate) struct Undo {
    batch: Batch,
    id: Id,
    source: PathBuf,
    initial: Stamp,
    outputs: Vec<(std::ffi::OsString, Stamp)>,
    includes_word: bool,
    undone: bool,
}

impl Undo {
    pub(super) fn verify_destination(
        &self,
        chain: &[File],
        stop: &Halt,
        global: &Halt,
    ) -> Result<(), String> {
        if self.undone
            || self.has_draft()
            || self.outputs.len() != 1 + usize::from(self.has_statement())
            || dir_key(chain)? != self.id
            || !vacant(&self.batch.archived)
        {
            return Err(REFUSE.into());
        }
        self.inspect(self.current(), stop, global)
    }
    pub(super) fn saved(
        snapshot: &Snapshot,
        book: Stamp,
        chain: &[File],
    ) -> Result<Option<Self>, String> {
        let Some(batch) = snapshot.batch.as_ref() else {
            return Ok(None);
        };
        let expected_dir = parent(&snapshot.output)?;
        if batch.target != expected_dir || snapshot.output != batch.output() {
            return Err(CHANGED.into());
        }
        Ok(Some(Self {
            batch: batch.clone(),
            id: dir_key(chain)?,
            source: snapshot.path.clone(),
            initial: snapshot.stamp.clone(),
            outputs: vec![(
                snapshot.output.file_name().ok_or(INVALID)?.to_os_string(),
                book,
            )],
            undone: false,
            includes_word: false,
        }))
    }

    pub(super) fn with_letter(
        &self,
        chain: &[File],
        path: &Path,
        written: &Stamp,
        includes_word: bool,
        stop: &Halt,
    ) -> Result<Self, String> {
        if path.extension() != Some(std::ffi::OsStr::new("eml"))
            || includes_word && !self.has_statement()
        {
            return Err(CHANGED.into());
        }
        let mut verified = self.with_output(chain, path, written, stop)?;
        verified.includes_word = includes_word;
        Ok(verified)
    }

    pub(super) fn with_statement(
        &self,
        chain: &[File],
        path: &Path,
        written: &Stamp,
        stop: &Halt,
    ) -> Result<Self, String> {
        if path.file_name() != Some(std::ffi::OsStr::new(STATEMENT)) || self.has_statement() {
            return Err(CHANGED.into());
        }
        self.with_output(chain, path, written, stop)
    }

    fn with_output(
        &self,
        chain: &[File],
        path: &Path,
        written: &Stamp,
        stop: &Halt,
    ) -> Result<Self, String> {
        if self.undone
            || self.has_draft()
            || self.outputs.len() != 1 + usize::from(self.has_statement())
            || dir_key(chain)? != self.id
            || parent(path)? != self.batch.target
        {
            return Err(CHANGED.into());
        }
        let mut stored = source(path)?;
        let stamp = stream(&mut stored, None, stop)?;
        if (written.file_id, written.digest, written.bytes)
            != (stamp.file_id, stamp.digest, stamp.bytes)
        {
            return Err(CHANGED.into());
        }
        let mut next = self.clone();
        next.outputs
            .push((path.file_name().ok_or(INVALID)?.to_os_string(), stamp));
        Ok(next)
    }

    pub(crate) fn current(&self) -> &Path {
        if self.undone {
            &self.batch.archived
        } else {
            &self.batch.target
        }
    }
    pub(crate) fn destination(&self) -> &Path {
        if self.undone {
            &self.batch.target
        } else {
            &self.batch.archived
        }
    }
    pub(crate) fn undone(&self) -> bool {
        self.undone
    }
    pub(crate) fn has_draft(&self) -> bool {
        self.outputs
            .iter()
            .skip(1)
            .any(|(name, _)| Path::new(name).extension() == Some(std::ffi::OsStr::new("eml")))
    }
    pub(crate) fn has_statement(&self) -> bool {
        self.outputs
            .iter()
            .skip(1)
            .any(|(name, _)| name == STATEMENT)
    }
    pub(crate) fn includes_word(&self) -> bool {
        self.includes_word
    }
    pub(crate) fn read_pair(&self, stop: &Halt, global: &Halt) -> Result<Vec<u8>, String> {
        stop.check()?;
        global.check()?;
        if !self.includes_word || !self.has_draft() || !self.has_statement() || self.undone {
            return Err(REFUSE.into());
        }
        let root = self.current();
        let held = guard_dirs(root)?;
        if dir_key(&held)? != self.id {
            return Err(REFUSE.into());
        }
        self.inspect(root, stop, global)?;
        let (leaf, stamp) = self.outputs.last().ok_or(REFUSE)?;
        if Path::new(leaf).extension() != Some(std::ffi::OsStr::new("eml")) {
            return Err(REFUSE.into());
        }
        let (_, recent, bytes) = snapshot(&root.join(leaf), stop, INPUT_LIMIT)?;
        if &recent != stamp {
            return Err(REFUSE.into());
        }
        global.check()?;
        Ok(bytes)
    }

    fn inspect(&self, root: &Path, stop: &Halt, global: &Halt) -> Result<(), String> {
        let mut names = Vec::new();
        for item in fs::read_dir(root).map_err(|_| REFUSE)? {
            if names.len() >= self.outputs.len() {
                return Err(REFUSE.into());
            }
            names.push(item.map_err(|_| REFUSE)?.file_name());
        }
        if names.len() != self.outputs.len() {
            return Err(REFUSE.into());
        }
        for (name, stamp) in &self.outputs {
            if !names.contains(name) {
                return Err(REFUSE.into());
            }
            let mut input = source(&root.join(name)).map_err(|_| REFUSE)?;
            if input.metadata().map_err(|_| REFUSE)?.len() != stamp.bytes
                || stream(&mut input, None, stop).map_err(|_| REFUSE)? != *stamp
            {
                return Err(REFUSE.into());
            }
            global.check()?;
        }
        Ok(())
    }

    pub(crate) fn toggle(mut self, stop: &Halt, global: &Halt) -> Result<Self, String> {
        stop.check()?;
        global.check()?;
        let root = parent(self.current())?;
        let guards = guard_dirs(root)?;
        if parent(self.destination())? != root
            || parent(&self.source)? != root
            || dir_key(&guards)? != self.batch.root_id
        {
            return Err(REFUSE.into());
        }
        let mut src = source(&self.source).map_err(|_| REFUSE)?;
        if src.metadata().map_err(|_| REFUSE)?.len() != self.initial.bytes
            || stream(&mut src, None, stop).map_err(|_| REFUSE)? != self.initial
        {
            return Err(REFUSE.into());
        }
        if !vacant(self.destination()) {
            return Err(EXISTS.into());
        }
        let held = pin(self.current())?;
        if folder_id(&held)? != self.id {
            return Err(REFUSE.into());
        }
        self.inspect(self.current(), stop, global)?;
        stop.check()?;
        global.check()?;
        rename_exclusive(&held, self.current(), self.destination())?;
        self.undone = !self.undone;
        Ok(self)
    }
}

#[cfg(windows)]
fn pin(dir: &Path) -> Result<File, String> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows::Win32::Storage::FileSystem::*;
    OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES.0 | DELETE.0)
        .share_mode((FILE_SHARE_READ | FILE_SHARE_WRITE).0)
        .custom_flags((FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS).0)
        .open(dir)
        .map_err(|_| BUSY.into())
}

#[cfg(windows)]
fn rename_exclusive(held: &File, _dir: &Path, dest: &Path) -> Result<(), String> {
    use std::{
        mem::{offset_of, size_of},
        os::windows::{ffi::OsStrExt, io::AsRawHandle},
    };
    use windows::Win32::{Foundation::HANDLE, Storage::FileSystem::*};
    let wide = dest.as_os_str().encode_wide().collect::<Vec<_>>();
    if wide.is_empty() || wide.len() > 32760 || wide.contains(&0) {
        return Err(BUSY.into());
    }
    // FILE_RENAME_INFO заканчивается массивом переменной длины. Выравнивание
    // под HANDLE, RootDirectory = NULL, ReplaceIfExists = FALSE. Длина в байтах.
    let bytes = wide.len() * 2;
    let size = size_of::<FILE_RENAME_INFO>() + bytes;
    let mut aligned = vec![0usize; size.div_ceil(size_of::<usize>())];
    let ptr = aligned.as_mut_ptr().cast::<FILE_RENAME_INFO>();
    unsafe {
        (*ptr).FileNameLength = bytes as u32;
        std::ptr::copy_nonoverlapping(
            wide.as_ptr(),
            ptr.cast::<u8>()
                .add(offset_of!(FILE_RENAME_INFO, FileName))
                .cast::<u16>(),
            wide.len(),
        );
        SetFileInformationByHandle(
            HANDLE(held.as_raw_handle()),
            FileRenameInfo,
            ptr.cast(),
            size as u32,
        )
    }
    .map_err(|_| BUSY.into())
}

#[cfg(not(windows))]
fn pin(dir: &Path) -> Result<File, String> {
    if !local::directory(dir) {
        return Err(REFUSE.into());
    }
    File::open(dir).map_err(|_| BUSY.into())
}

#[cfg(target_os = "linux")]
fn rename_exclusive(held: &File, dir: &Path, dest: &Path) -> Result<(), String> {
    // Лаборатория Linux. Обычный rename может заменить пустой каталог.
    use std::{
        ffi::{c_char, c_int, CString},
        os::unix::ffi::OsStrExt,
    };
    unsafe extern "C" {
        fn renameat2(
            from_fd: c_int,
            from: *const c_char,
            to_fd: c_int,
            to: *const c_char,
            flags: u32,
        ) -> c_int;
    }
    if folder_id(held)? != folder_id(&pin(dir)?)? {
        return Err(REFUSE.into());
    }
    let before = CString::new(dir.as_os_str().as_bytes()).map_err(|_| INVALID)?;
    let after = CString::new(dest.as_os_str().as_bytes()).map_err(|_| INVALID)?;
    // AT_FDCWD, RENAME_NOREPLACE
    if unsafe { renameat2(-100, before.as_ptr(), -100, after.as_ptr(), 1) } == 0 {
        Ok(())
    } else {
        Err(BUSY.into())
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn rename_exclusive(_held: &File, _dir: &Path, _dest: &Path) -> Result<(), String> {
    Err("Перенос результата поддерживается на Windows.".into())
}

#[cfg(test)]
#[path = "../../../tests/file_copy/sheet/folder.rs"]
mod tests;
