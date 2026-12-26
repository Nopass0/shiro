//! Allow only the generated local HTML that the worker verified.
pub(super) use crate::local::{directory, folder, relative};
use crate::local::{ordinary, show};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};
const UNSAFE: &str = "Файл изменился или путь не совпадает. Открой просмотр заново.";
pub(super) fn choose() -> Result<Option<PathBuf>, String> {
    crate::local::choose(true)
}

fn verify(root: &Path, rel: &str, path: &Path, digest: &str) -> Result<fs::File, String> {
    if !relative(rel)
        || root.join(rel) != path
        || !rel.to_ascii_lowercase().ends_with(".html")
        || digest.len() != 64
        || !path.parent().is_some_and(directory)
        || !fs::symlink_metadata(path)
            .is_ok_and(|m| m.is_file() && ordinary(&m) && m.len() <= 4 * 1024 * 1024)
    {
        return Err(UNSAFE.into());
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows::Win32::Storage::FileSystem::{FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ};
        opts.share_mode(FILE_SHARE_READ.0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT.0);
    }
    let mut file = opts.open(path).map_err(|_| UNSAFE)?;
    if !file.metadata().is_ok_and(|m| m.is_file() && ordinary(&m)) {
        return Err(UNSAFE.into());
    }
    let mut hash = Sha256::new();
    let count =
        std::io::copy(&mut (&mut file).take(4 * 1024 * 1024 + 1), &mut hash).map_err(|_| UNSAFE)?;
    if count > 4 * 1024 * 1024 || crate::local::sha256_hex(hash.finalize().into()) != digest {
        return Err(UNSAFE.into());
    }
    Ok(file)
}

pub(super) fn html(root: &Path, rel: &str, path: &Path, digest: &str) -> Result<(), String> {
    let _read_guard = verify(root, rel, path, digest)?;
    show(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_verified_local_html_below_the_selected_folder() {
        for p in [
            "",
            ".",
            "../tmp",
            "tmp/../file",
            "https://example.org",
            "C:\\x",
            "//root",
            "mail/a.eml:stream",
            "a/./x",
            "x.. /p",
            "a\0b",
        ] {
            assert!(!relative(p));
        }
        let root =
            std::env::temp_dir().join(format!("shiro-practice-local-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let rel = "Страница.html";
        let path = root.join(rel);
        let contents = b"<p>Example</p>";
        fs::write(&path, contents).unwrap();
        let digest = crate::local::sha256_hex(Sha256::digest(contents).into());
        assert!(verify(&root, rel, &path, &digest).is_ok());
        assert!(verify(&root, "other.html", &path, &digest).is_err());
        assert!(verify(&root, "../other.html", &path, &digest).is_err());
        #[cfg(unix)]
        {
            let symlink = root.join("test.html");
            std::os::unix::fs::symlink(&path, &symlink).unwrap();
            assert!(verify(&root, "test.html", &symlink, &digest).is_err());
            fs::remove_file(symlink).unwrap();
        }
        fs::write(&path, b"<p>Changed</p>").unwrap();
        assert!(verify(&root, rel, &path, &digest).is_err());
        fs::remove_file(path).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
