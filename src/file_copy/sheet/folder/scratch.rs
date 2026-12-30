//! На время просмотра владеем собственной новой папкой. Имена документов и
//! пути пользователя сюда не попадают. Не очищаем чужие папки при запуске.
use super::*;
use std::hash::{BuildHasher, RandomState};

const TEMP: &str = "Не удалось подготовить отдельную локальную папку для просмотра.";
const CLEAN: &str = "Временные копии ещё заняты. Закрой окна LibreOffice и проверь папку Shiro-Office в локальных временных файлах.";

#[cfg(windows)]
fn base() -> Result<PathBuf, String> {
    use windows::Win32::UI::Shell::{SHGetFolderPathW, CSIDL_LOCAL_APPDATA};
    let mut buf = [0u16; 260];
    unsafe { SHGetFolderPathW(None, CSIDL_LOCAL_APPDATA as i32, None, 0, &mut buf) }
        .map_err(|_| TEMP)?;
    let end = buf.iter().position(|x| *x == 0).ok_or(TEMP)?;
    Ok(PathBuf::from(String::from_utf16(&buf[..end]).map_err(|_| TEMP)?).join("Temp"))
}

#[cfg(not(windows))]
fn base() -> Result<PathBuf, String> {
    Ok(std::env::temp_dir())
}

#[cfg(test)]
pub(crate) fn removed(name: &str) -> bool {
    name.strip_prefix("Shiro-Office-")
        .is_some_and(|n| n.len() == 32 && n.bytes().all(|b| b.is_ascii_hexdigit()))
        && base().is_ok_and(|root| vacant(&root.join(name)))
}

pub(crate) struct Scratch {
    path: PathBuf,
    held: Vec<File>,
    key: Id,
    cleaned: bool,
}

impl Scratch {
    pub(crate) fn create() -> Result<Self, String> {
        Self::create_at(&base()?)
    }
    fn create_at(root: &Path) -> Result<Self, String> {
        let _locks = guard_dirs(root)?;
        let random = RandomState::new();
        let token = (std::process::id(), SystemTime::now());
        let name = format!(
            "Shiro-Office-{:016x}{:016x}",
            random.hash_one((0, token)),
            random.hash_one((1, token))
        );
        let path = root.join(name);
        let dir = fs::DirBuilder::new();
        #[cfg(unix)]
        let dir = {
            use std::os::unix::fs::DirBuilderExt;
            let mut dir = dir;
            dir.mode(0o700);
            dir
        };
        dir.create(&path).map_err(|_| TEMP)?;
        // Под Windows блокировка переименования каждого каталога остаётся
        // на стороне Rust, даже если Python прервали до выхода из finally.
        let held = guard_dirs(&path)?;
        let key = dir_key(&held)?;
        Ok(Self {
            path,
            held,
            key,
            cleaned: false,
        })
    }
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    fn clear(&mut self) -> Result<(), String> {
        if self.cleaned {
            return Ok(());
        }
        let latest = guard_dirs(&self.path).map_err(|_| CLEAN)?;
        if dir_key(&latest).map_err(|_| CLEAN)? != self.key {
            return Err(CLEAN.into());
        }
        let child = self.path.join("Pair");
        match fs::symlink_metadata(&child) {
            Ok(m) if m.is_dir() && local::ordinary(&m) => {
                fs::remove_dir_all(child).map_err(|_| CLEAN)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            _ => return Err(CLEAN.into()),
        }
        drop(latest);
        self.held.pop();
        fs::remove_dir(&self.path).map_err(|_| CLEAN)?;
        self.cleaned = true;
        Ok(())
    }
    pub(crate) fn remove(mut self) -> Result<(), String> {
        // Закрытие Job освобождает последние файловые дескрипторы асинхронно.
        for _ in 0..24 {
            if self.clear().is_ok() {
                return Ok(());
            }
            if self
                .held
                .last()
                .is_none_or(|p| folder_id(p).ok() != Some(self.key))
            {
                return Err(CLEAN.into());
            }
            std::thread::sleep(std::time::Duration::from_millis(65));
        }
        self.clear()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheet_scratch_only_clears_own_pair() {
        let one = Scratch::create().unwrap();
        let two = Scratch::create().unwrap();
        let private = one.path().join("Pair");
        fs::create_dir(&private).unwrap();
        fs::write(private.join("example"), b"synthetic").unwrap();
        assert_ne!(one.path(), two.path());
        let old = one.path().to_owned();
        one.remove().unwrap();
        assert!(!old.exists());
        assert!(two.path().is_dir());
        two.remove().unwrap();
    }
    #[cfg(unix)]
    #[test]
    fn sheet_scratch_rejects_replaced_directory_or_symlink() {
        let mut one = Scratch::create().unwrap();
        let other = Scratch::create().unwrap();
        let link = one.path().join("Pair");
        let item = other.path().join("proof");
        fs::write(&item, b"other").unwrap();
        std::os::unix::fs::symlink(other.path(), &link).unwrap();
        assert!(one.clear().is_err());
        assert_eq!(fs::read(&item).unwrap(), b"other");
        fs::remove_file(&link).unwrap();
        let displaced = one.path().with_extension("move");
        fs::rename(one.path(), &displaced).unwrap();
        fs::create_dir(one.path()).unwrap();
        assert!(one.clear().is_err());
        fs::remove_dir(one.path()).unwrap();
        fs::rename(&displaced, one.path()).unwrap();
        fs::remove_file(item).unwrap();
        one.remove().unwrap();
        other.remove().unwrap();
    }
}
