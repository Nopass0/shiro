//! Native local selectors shared by file copy and practice sessions.
//! Paths are picked by the user. Network drives and reparse points are refused.
use std::{
    fs,
    path::{Path, PathBuf},
};

const FOLDER: &str = "Выбери обычную локальную папку без ссылок.";

pub(super) fn relative(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 1024
        && s.split(['/', '\\']).all(|part| {
            !part.is_empty()
                && !part.ends_with(['.', ' '])
                && !part
                    .chars()
                    .any(|c| c.is_control() || ":*?\"<>|".contains(c))
        })
}

#[cfg(windows)]
fn local_drive(p: &Path) -> bool {
    use std::path::{Component, Prefix};
    use windows::{core::PCWSTR, Win32::Storage::FileSystem::GetDriveTypeW};
    let Some(Component::Prefix(prefix)) = p.components().next() else {
        return false;
    };
    let Prefix::Disk(disk) = prefix.kind() else {
        return false;
    };
    let root = [disk as u16, 58, 92, 0];
    // DRIVE_REMOVABLE, DRIVE_FIXED, DRIVE_RAMDISK. Exclude mapped drives.
    matches!(unsafe { GetDriveTypeW(PCWSTR(root.as_ptr())) }, 2 | 3 | 6)
}

#[cfg(not(windows))]
fn local_drive(p: &Path) -> bool {
    p.is_absolute()
}

pub(super) fn ordinary(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0 != 0 {
            return false;
        }
    }
    !meta.is_symlink()
}

pub(super) fn directory(path: &Path) -> bool {
    if !path.is_absolute()
        || !local_drive(path)
        || path.to_str().is_none()
        || path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return false;
    }
    path.ancestors()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .all(|p| {
            // A bare drive prefix on Windows is not itself a directory component.
            !p.is_absolute() || fs::symlink_metadata(p).is_ok_and(|m| m.is_dir() && ordinary(&m))
        })
}

#[cfg(windows)]
pub(super) fn choose(folder: bool) -> Result<Option<PathBuf>, String> {
    use windows::{
        core::w,
        Win32::{
            System::Com::{
                CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize,
                CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
            },
            UI::Shell::{
                FileOpenDialog, IFileOpenDialog, FOS_DONTADDTORECENT, FOS_FILEMUSTEXIST,
                FOS_FORCEFILESYSTEM, FOS_NOCHANGEDIR, FOS_NODEREFERENCELINKS, FOS_PATHMUSTEXIST,
                FOS_PICKFOLDERS, SIGDN_FILESYSPATH,
            },
        },
    };
    unsafe fn pick(folder: bool) -> windows::core::Result<PathBuf> {
        let dlg: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
        dlg.SetOptions(
            dlg.GetOptions()?
                | if folder {
                    FOS_PICKFOLDERS
                } else {
                    FOS_FILEMUSTEXIST
                }
                | FOS_FORCEFILESYSTEM
                | FOS_NOCHANGEDIR
                | FOS_NODEREFERENCELINKS
                | FOS_PATHMUSTEXIST
                | FOS_DONTADDTORECENT,
        )?;
        dlg.SetTitle(if folder {
            w!("Выбери локальную папку для работы")
        } else {
            w!("Выбери один файл для копии")
        })?;
        dlg.Show(None)?;
        let wide = dlg.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
        let s = wide.to_string();
        CoTaskMemFree(Some(wide.0.cast()));
        Ok(PathBuf::from(s?))
    }
    let error = if folder {
        FOLDER
    } else {
        "Выбери обычный локальный файл без ссылок."
    };
    let selected = unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED)
            .ok()
            .map_err(|_| error)?;
        let outcome = pick(folder);
        CoUninitialize();
        outcome
    };
    match selected {
        Ok(p) if folder && directory(&p) => Ok(Some(p)),
        Ok(p) if !folder && p.parent().is_some_and(directory) => Ok(Some(p)),
        Err(e) if e.code().0 as u32 == 0x800704c7 => Ok(None),
        _ => Err(error.into()),
    }
}
#[cfg(not(windows))]
pub(super) fn choose(_folder: bool) -> Result<Option<PathBuf>, String> {
    Err("Выбор папки доступен в Windows 10 и 11.".into())
}

#[cfg(windows)]
pub(super) fn show(path: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::{
        core::{w, PCWSTR},
        Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL},
    };
    let value: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let call = unsafe {
        ShellExecuteW(
            None,
            w!("open"),
            PCWSTR(value.as_ptr()),
            None,
            None,
            SW_SHOWNORMAL,
        )
    };
    if call.0 as isize > 32 {
        Ok(())
    } else {
        Err("Windows не удалось открыть файл или папку.".into())
    }
}
#[cfg(not(windows))]
pub(super) fn show(_: &Path) -> Result<(), String> {
    Err("Просмотр доступен в Windows.".into())
}

pub(super) fn folder(root: &Path) -> Result<(), String> {
    if !directory(root) {
        return Err(FOLDER.into());
    }
    show(root)
}

pub(super) fn sha256_hex(hash: [u8; 32]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}
