//! One explicitly picked local file. No clipboard, shell verbs or worker data.
mod letter;
#[cfg(windows)]
mod native;
pub(crate) mod sheet;
mod view;
use crate::{desktop::Halt, local};
pub use letter::Letters;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

const CHILD: &str = "Копии Shiro";
const INVALID: &str = "Выбери один обычный файл на локальном диске, без ссылок.";
const CHANGED: &str = "Исходник изменился или недоступен. Выбери файл заново.";
const EXISTS: &str = "Такое имя уже занято. Существующий файл оставлен без изменений.";
const FAILED: &str = "Не удалось записать и проверить копию. Проверь доступ и свободное место.";
const MAX: u64 = 512 * 1024 * 1024;

#[derive(Clone, PartialEq, Eq, Debug)]
struct Stamp {
    file_id: (u64, u64),
    bytes: u64,
    modified: SystemTime,
    digest: [u8; 32],
}
struct Plan {
    path: PathBuf,
    stamp: Stamp,
}
struct Receipt {
    name: String,
    bytes: u64,
    hash: String,
}

fn parent(path: &Path) -> Result<&Path, String> {
    let name = path.file_name().and_then(|v| v.to_str()).ok_or(INVALID)?;
    let root = path.parent().ok_or(INVALID)?;
    // Reject streams and filenames whose extension or order can be hidden.
    if !local::relative(name) || name.contains(['/', '\\'])
        || name.chars().any(|c| matches!(c,'\u{061c}'|'\u{200b}'..='\u{200f}'|'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'|'\u{feff}'))
        || !local::directory(root) {
        return Err(INVALID.into());
    }
    Ok(root)
}

fn guard_dirs(root: &Path) -> Result<Vec<File>, String> {
    if !local::directory(root) {
        return Err(INVALID.into());
    }
    let mut locks = Vec::new();
    for path in root
        .ancestors()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .filter(|p| p.is_absolute())
    {
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(windows)]
        native::directory(&mut opts);
        let dir = opts.open(path).map_err(|_| INVALID)?;
        if !dir
            .metadata()
            .is_ok_and(|m| m.is_dir() && local::ordinary(&m))
        {
            return Err(INVALID.into());
        }
        locks.push(dir);
    }
    Ok(locks)
}

fn identity(file: &File) -> Result<(u64, u64), String> {
    let m = file.metadata().map_err(|_| INVALID)?;
    if !m.is_file() || !local::ordinary(&m) {
        return Err(INVALID.into());
    }
    if m.len() > MAX {
        return Err("Выбери файл не больше 512 МиБ.".into());
    }
    #[cfg(windows)]
    return native::identity(file);
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::MetadataExt;
        if m.nlink() != 1 {
            return Err(INVALID.into());
        }
        Ok((m.dev(), m.ino()))
    }
}

// Re-read from offset zero. Bound both allocation and bytes, even if a file
// changes while the first hash is being computed.
fn stream(file: &mut File, mut target: Option<&mut File>, stop: &Halt) -> Result<Stamp, String> {
    let file_id = identity(file)?;
    let meta = file.metadata().map_err(|_| CHANGED)?;
    let modified = meta.modified().map_err(|_| CHANGED)?;
    file.rewind().map_err(|_| CHANGED)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 128 * 1024];
    let mut bytes = 0_u64;
    loop {
        stop.check()?;
        let n = file.read(&mut buf).map_err(|_| CHANGED)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        if bytes > meta.len() || bytes > MAX {
            return Err(CHANGED.into());
        }
        hash.update(&buf[..n]);
        if let Some(writer) = target.as_mut() {
            writer.write_all(&buf[..n]).map_err(|_| FAILED)?;
        }
    }
    stop.check()?;
    if bytes != meta.len()
        || file_id != identity(file)?
        || file.metadata().and_then(|m| m.modified()).ok() != Some(modified)
    {
        return Err(CHANGED.into());
    }
    Ok(Stamp {
        file_id,
        bytes,
        modified,
        digest: hash.finalize().into(),
    })
}

fn source(path: &Path) -> Result<File, String> {
    if !fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && local::ordinary(&m)) {
        return Err(INVALID.into());
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    native::input(&mut opts);
    opts.open(path).map_err(|_| CHANGED.into())
}

/// Reuse the verified local chain and Win32 read-sharing mode for explicit
/// document searches. No copy, persistence, directory enumeration or shell.
pub(super) fn read_document(path: &Path) -> Result<File, String> {
    let _directories = guard_dirs(parent(path)?)?;
    let file = source(path)?;
    identity(&file)?;
    Ok(file)
}

fn destination(path: &Path, folder: &str) -> Result<PathBuf, String> {
    let root = parent(path)?;
    if !local::relative(folder) || folder.contains(['/', '\\']) {
        return Err(INVALID.into());
    }
    let child = root.join(folder);
    let dest = child.join(path.file_name().ok_or(INVALID)?);
    match fs::symlink_metadata(&child) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(dest),
        Ok(m) if m.is_dir() && local::ordinary(&m) => (),
        _ => return Err(INVALID.into()),
    }
    match fs::symlink_metadata(&dest) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(dest),
        Ok(_) => Err(EXISTS.into()),
        _ => Err(FAILED.into()),
    }
}

impl Plan {
    fn prepare(path: PathBuf, stop: &Halt) -> Result<Self, String> {
        stop.check()?;
        let _guard = guard_dirs(parent(&path)?)?;
        destination(&path, CHILD)?;
        let stamp = stream(&mut source(&path)?, None, stop)?;
        Ok(Self { path, stamp })
    }

    // Approval consumes the plan. Reopen with writers and renames excluded,
    // verify identity, timestamp, length and digest before creating anything.
    fn execute(self, stop: &Halt) -> Result<Receipt, String> {
        self.into_folder(CHILD, stop)
    }
    fn into_folder(self, folder: &str, stop: &Halt) -> Result<Receipt, String> {
        stop.check()?;
        let _parent = guard_dirs(parent(&self.path)?)?;
        let dest = destination(&self.path, folder)?;
        let mut input = source(&self.path)?;
        if stream(&mut input, None, stop)? != self.stamp {
            return Err(CHANGED.into());
        }
        let child = dest.parent().ok_or(INVALID)?;
        stop.check()?;
        match fs::create_dir(child) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
            Err(_) => return Err(FAILED.into()),
        }
        let _child = guard_dirs(child)?;
        stop.check()?;
        write_exclusive(&dest, |output| {
            if stream(&mut input, Some(output), stop)? != self.stamp {
                return Err(CHANGED.into());
            }
            output.sync_all().map_err(|_| FAILED)?;
            let copy = stream(output, None, stop)?;
            if copy.bytes != self.stamp.bytes
                || copy.digest != self.stamp.digest
                || copy.file_id == self.stamp.file_id
            {
                return Err(FAILED.into());
            }
            stop.check()?;
            Ok(Receipt {
                name: dest
                    .file_name()
                    .ok_or(INVALID)?
                    .to_string_lossy()
                    .into_owned(),
                bytes: copy.bytes,
                hash: local::sha256_hex(copy.digest),
            })
        })
    }
}

// Callers hold the validated directory handles for the full operation.
// A failed verification can discard only our own newly created file.
fn write_exclusive<T>(
    dest: &Path,
    write: impl FnOnce(&mut File) -> Result<T, String>,
) -> Result<T, String> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(windows)]
    native::output(&mut opts);
    let mut output = opts.open(dest).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            EXISTS
        } else {
            FAILED
        }
    })?;
    let result = write(&mut output);
    if result.is_err() {
        // Only the new exclusive output created by this call is eligible.
        #[cfg(windows)]
        let removed = native::discard(&output);
        #[cfg(not(windows))]
        let removed = source(dest).is_ok_and(|on_disk| {
            identity(&on_disk).is_ok_and(|id| identity(&output).ok() == Some(id))
        }) && fs::remove_file(dest).is_ok();
        if !removed {
            return Err("Копия не подтверждена. В папке мог остаться неполный файл.".into());
        }
    }
    result
}
pub use view::Copies;

#[cfg(test)]
#[path = "../tests/file_copy/backend.rs"]
mod tests;
