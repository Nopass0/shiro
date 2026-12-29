//! Копия ровно одного локального CSV или XLSX. До повторной сверки записи нет.
use super::*;

const INPUT_LIMIT: u64 = 1024 * 1024;
const OUTPUT_LIMIT: usize = 2 * 1024 * 1024;
const FORMAT: &str = "Выбери непустой CSV или XLSX до 1 МиБ.";
pub(crate) const FOLDER: &str = "Сверка Shiro";

#[derive(Clone)]
pub(crate) struct Snapshot {
    path: PathBuf,
    stamp: Stamp,
    kind: &'static str,
}

fn snapshot(path: &Path, halt: &Halt) -> Result<(File, Stamp, Vec<u8>), String> {
    halt.check()?;
    let mut file = source(path)?;
    let m = file.metadata().map_err(|_| INVALID)?;
    if !(1..=INPUT_LIMIT).contains(&m.len()) {
        return Err(FORMAT.into());
    }
    let expected = stream(&mut file, None, halt)?;
    if expected.bytes != m.len() {
        return Err(CHANGED.into());
    }
    file.rewind().map_err(|_| CHANGED)?;
    let mut data = Vec::with_capacity(expected.bytes as usize);
    (&mut file)
        .take(INPUT_LIMIT + 1)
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
        let _guard = guard_dirs(parent(&path)?)?;
        let ext = path.extension().and_then(|s| s.to_str()).ok_or(FORMAT)?;
        let kind = if ext.eq_ignore_ascii_case("csv") {
            "csv"
        } else if ext.eq_ignore_ascii_case("xlsx") {
            "xlsx"
        } else {
            return Err(FORMAT.into());
        };
        let (_, stamp, data) = snapshot(&path, halt)?;
        Ok((Self { path, stamp, kind }, data))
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
        let stem = self.path.file_stem().unwrap_or_default().to_string_lossy();
        self.path
            .with_file_name(FOLDER)
            .join(format!("{stem} — сверка.xlsx"))
    }

    pub(crate) fn read(&self, halt: &Halt) -> Result<Vec<u8>, String> {
        let _guard = guard_dirs(parent(&self.path)?)?;
        let (_, stamp, data) = snapshot(&self.path, halt)?;
        if stamp != self.stamp {
            return Err(CHANGED.into());
        }
        Ok(data)
    }

    pub(crate) fn save(&self, bytes: &[u8], stop: &Halt, global: &Halt) -> Result<PathBuf, String> {
        if bytes.is_empty() || bytes.len() > OUTPUT_LIMIT {
            return Err(FAILED.into());
        }
        global.check()?;
        let _source_folder = guard_dirs(parent(&self.path)?)?;
        let (mut input, stamp, _) = snapshot(&self.path, stop)?;
        if stamp != self.stamp {
            return Err(CHANGED.into());
        }
        let output = self.output();
        let child = output.parent().ok_or(INVALID)?;
        stop.check()?;
        global.check()?;
        match fs::create_dir(child) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
            Err(_) => return Err(FAILED.into()),
        }
        let _guard = guard_dirs(child)?;
        parent(&output)?;
        let expected: [u8; 32] = Sha256::digest(bytes).into();
        stop.check()?;
        global.check()?;
        write_exclusive(&output, |file| {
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
            {
                return Err(FAILED.into());
            }
            if stream(&mut input, None, stop)? != stamp
                || identity(&source(&self.path)?)? != stamp.file_id
            {
                return Err(CHANGED.into());
            }
            global.check()?;
            stop.check()?;
            Ok(output.clone())
        })
    }
}

#[cfg(test)]
#[path = "../../tests/file_copy/sheet.rs"]
mod tests;
