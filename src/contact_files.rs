//! Manual local selection only. No capture, upload, recent-file entry or disk cache.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use std::{
    fs::File,
    io::{Cursor, Read},
    path::{Path, PathBuf},
};

const IMAGE_LIMIT: usize = 1024 * 1024;
const WAV_LIMIT: usize = 8 * 1024 * 1024;
const RATE: usize = 16_000;
const FORMAT: &str = "Выбери WAV с одним или двумя каналами, PCM или Float32, 8–96 кГц.";
const LENGTH: &str = "Длительность каждого WAV должна быть от 2 до 8 секунд.";
const PHOTO: &str = "Выбери JPEG или PNG размером до 1 МиБ.";
const READ: &str = "Не удалось прочитать файл. Выбери обычный файл на этом компьютере.";
const COUNT: &str = "Выбери не больше файлов, чем осталось свободных мест.";
const SAME: &str = "Нужны разные образцы. Этот файл уже выбран.";
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Face,
    Voice,
}

impl Mode {
    pub fn code(self) -> &'static str {
        match self {
            Self::Face => "face",
            Self::Voice => "voice",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Face => "Лицо",
            Self::Voice => "Голос",
        }
    }
    pub fn hint(self) -> &'static str {
        match self {
            Self::Face => "JPEG или PNG до 1 МиБ и 1280 × 960. В кадре одно чёткое лицо.",
            Self::Voice => "WAV от 2 до 8 секунд. Один голос без музыки и сильного шума.",
        }
    }

    fn check_type(self, path: &Path) -> Result<()> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match self {
            Self::Face if !matches!(ext.as_str(), "jpg" | "jpeg" | "png") => Err(PHOTO),
            Self::Voice if ext != "wav" => Err(FORMAT),
            _ => Ok(()),
        }
    }
}

#[cfg(windows)]
pub fn choose(mode: Mode, room: usize) -> Result<Vec<PathBuf>> {
    use ::windows::{
        core::{PCWSTR, PWSTR},
        Win32::UI::{
            Controls::Dialogs::{
                CommDlgExtendedError, GetOpenFileNameW, OFN_ALLOWMULTISELECT, OFN_DONTADDTORECENT,
                OFN_ENABLESIZING, OFN_EXPLORER, OFN_FILEMUSTEXIST, OFN_HIDEREADONLY,
                OFN_NOCHANGEDIR, OFN_NODEREFERENCELINKS, OFN_NONETWORKBUTTON, OFN_PATHMUSTEXIST,
                OPENFILENAMEW,
            },
            Input::KeyboardAndMouse::GetActiveWindow,
        },
    };
    use std::{ffi::OsString, os::windows::ffi::OsStringExt};
    if !(1..=3).contains(&room) {
        return Err(COUNT);
    }
    let filter = match mode {
        Mode::Face => "Фотографии JPEG и PNG\0*.jpg;*.jpeg;*.png\0\0",
        Mode::Voice => "Записи WAV\0*.wav\0\0",
    }
    .encode_utf16()
    .collect::<Vec<_>>();
    let title = if room == 1 {
        "Выбери один файл на компьютере\0".to_owned()
    } else {
        format!("Выбери до {room} файлов на компьютере\0")
    }
    .encode_utf16()
    .collect::<Vec<_>>();
    let mut data = vec![0u16; 32768];
    let mut flags = OFN_FILEMUSTEXIST
        | OFN_PATHMUSTEXIST
        | OFN_EXPLORER
        | OFN_NOCHANGEDIR
        | OFN_DONTADDTORECENT
        | OFN_HIDEREADONLY
        | OFN_ENABLESIZING
        | OFN_NODEREFERENCELINKS
        | OFN_NONETWORKBUTTON;
    if room > 1 {
        flags |= OFN_ALLOWMULTISELECT;
    }
    // The native dialog is modal on the UI thread. All UTF-16 buffers stay
    // alive, correctly terminated and unmodified for the duration of the call.
    unsafe {
        let mut dialog = OPENFILENAMEW {
            lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
            hwndOwner: GetActiveWindow(),
            lpstrFilter: PCWSTR(filter.as_ptr()),
            nFilterIndex: 1,
            lpstrTitle: PCWSTR(title.as_ptr()),
            lpstrFile: PWSTR(data.as_mut_ptr()),
            nMaxFile: data.len() as u32,
            Flags: flags,
            ..Default::default()
        };
        if !GetOpenFileNameW(&mut dialog).as_bool() {
            return if CommDlgExtendedError().0 == 0 {
                Ok(Vec::new())
            } else {
                Err("Не удалось открыть выбор файлов. Попробуй ещё раз.")
            };
        }
    }
    let entries = data
        .split(|u| *u == 0)
        .take_while(|s| !s.is_empty())
        .take(room + 2)
        .map(|s| PathBuf::from(OsString::from_wide(s)))
        .collect();
    selection(entries, room)
}

#[cfg(not(windows))]
pub fn choose(_mode: Mode, _room: usize) -> Result<Vec<PathBuf>> {
    Err("Выбор файлов доступен в приложении для Windows.")
}

#[cfg(any(windows, test))]
fn selection(mut entries: Vec<PathBuf>, room: usize) -> Result<Vec<PathBuf>> {
    // Explorer returns a full path for one file, or directory + leaf names.
    if entries.is_empty() || room == 0 || entries.len() > room + 1 {
        return Err(COUNT);
    }
    if entries.len() == 1 {
        return Ok(entries);
    }
    let directory = entries.remove(0);
    for file in &mut entries {
        if file.file_name() != Some(file.as_os_str()) {
            return Err(READ);
        }
        *file = directory.join(&file);
    }
    Ok(entries)
}

pub fn append(
    files: &mut Vec<PathBuf>,
    additional: Vec<PathBuf>,
    mode: Mode,
    count: usize,
) -> Result<()> {
    if files.len() + additional.len() > count || !matches!(count, 1 | 3) {
        return Err(COUNT);
    }
    for (i, file) in additional.iter().enumerate() {
        mode.check_type(file)?;
        if files.contains(file) || additional[..i].contains(file) {
            return Err(SAME);
        }
    }
    files.extend(additional);
    Ok(())
}

#[cfg(windows)]
fn local_only(path: &Path) -> Result<()> {
    use ::windows::{core::PCWSTR, Win32::Storage::FileSystem::GetDriveTypeW};
    use std::{
        os::windows::fs::MetadataExt,
        path::{Component, Prefix},
    };

    let mut parts = path.components();
    let Some(Component::Prefix(prefix)) = parts.next() else {
        return Err(READ);
    };
    let Prefix::Disk(letter) = prefix.kind() else {
        return Err(READ);
    };
    if parts.next() != Some(Component::RootDir) {
        return Err(READ);
    }
    let root = [letter as u16, b':' as u16, b'\\' as u16, 0];
    // Windows assigns 2/3/5/6 to removable/fixed/optical/RAM disks.
    if !matches!(
        unsafe { GetDriveTypeW(PCWSTR(root.as_ptr())) },
        2 | 3 | 5 | 6
    ) {
        return Err(READ);
    }
    let mut current = PathBuf::from(format!("{}:\\", letter as char));
    for part in parts {
        let Component::Normal(name) = part else {
            return Err(READ);
        };
        if name.to_string_lossy().contains(':') {
            return Err(READ);
        }
        current.push(name);
        let attrs = std::fs::symlink_metadata(&current)
            .map_err(|_| READ)?
            .file_attributes();
        // Skip reparse points, offline entries and cloud recall placeholders.
        if attrs & (0x400 | 0x1000 | 0x40000 | 0x400000) != 0 {
            return Err(READ);
        }
    }
    Ok(())
}

fn load(path: &Path, mode: Mode) -> Result<Vec<u8>> {
    mode.check_type(path)?;
    #[cfg(windows)]
    local_only(path)?;
    let source = File::open(path).map_err(|_| READ)?;
    let metadata = source.metadata().map_err(|_| READ)?;
    let (limit, size_error) = match mode {
        Mode::Face => (IMAGE_LIMIT, PHOTO),
        Mode::Voice => (WAV_LIMIT, "Выбери файл WAV размером до 8 МиБ."),
    };
    if !metadata.is_file() {
        return Err(READ);
    }
    if metadata.len() == 0 || metadata.len() > limit as u64 {
        return Err(size_error);
    }
    let mut data = Vec::with_capacity(metadata.len() as usize);
    source
        .take((limit + 1) as u64)
        .read_to_end(&mut data)
        .map_err(|_| READ)?;
    if data.len() > limit {
        return Err(size_error);
    }
    match mode {
        Mode::Face => {
            if !data.starts_with(b"\xff\xd8\xff") && !data.starts_with(b"\x89PNG\r\n\x1a\n") {
                return Err(PHOTO);
            }
            // Only the engine decodes the image, after checking its dimensions.
            Ok(data)
        }
        Mode::Voice => decode_wav(&data),
    }
}

pub fn samples(mode: Mode, paths: &[PathBuf]) -> Result<Vec<String>> {
    if !matches!(paths.len(), 1 | 3) {
        return Err(COUNT);
    }
    let mut result = Vec::with_capacity(paths.len());
    for path in paths {
        let sample = STANDARD.encode(load(path, mode)?);
        if result.contains(&sample) {
            return Err(SAME);
        }
        result.push(sample);
    }
    Ok(result)
}

fn decode_wav(bytes: &[u8]) -> Result<Vec<u8>> {
    use hound::{SampleFormat, WavReader};
    let mut reader = WavReader::new(Cursor::new(bytes)).map_err(|_| FORMAT)?;
    let spec = reader.spec();
    let rate = spec.sample_rate as usize;
    let n = reader.duration() as usize;
    if !(8_000..=96_000).contains(&rate) || !matches!(spec.channels, 1 | 2) {
        return Err(FORMAT);
    }
    if !(2 * rate..=8 * rate).contains(&n) {
        return Err(LENGTH);
    }
    let channels = spec.channels as usize;
    let mut mono = Vec::with_capacity(n);
    let mut push = |i: usize, sample: f32| -> Result<()> {
        if !sample.is_finite() || sample.abs() > 1.05 {
            return Err(FORMAT);
        }
        if channels == 1 || i & 1 == 0 {
            mono.push(sample / channels as f32);
        } else if let Some(value) = mono.last_mut() {
            *value += sample / channels as f32;
        }
        Ok(())
    };
    match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = 1.0 / (1u32 << (bits - 1)) as f32;
            for (i, v) in reader.samples::<i32>().enumerate() {
                push(i, v.map_err(|_| FORMAT)? as f32 * scale)?;
            }
        }
        (SampleFormat::Float, 32) => {
            for (i, v) in reader.samples::<f32>().enumerate() {
                push(i, v.map_err(|_| FORMAT)?)?;
            }
        }
        _ => return Err(FORMAT),
    }
    if mono.len() != n {
        return Err(FORMAT);
    }
    Ok(pcm16(&mono, rate))
}

fn pcm16(samples: &[f32], rate: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * RATE / rate * 2);
    let mut push = |v: f32| out.extend_from_slice(&((v * 32768.0).round() as i16).to_le_bytes());
    if rate == RATE {
        for v in samples {
            push(*v)
        }
        return out;
    }
    // Precompute a short windowed-sinc low pass. Simple decimation would fold
    // frequencies above 8 kHz into the speaker features.
    const TAPS: usize = 48;
    const PHASES: usize = 128;
    let cutoff = 0.92 * (RATE as f64 / rate as f64).min(1.0);
    let mut filters = vec![[0f32; TAPS]; PHASES];
    for (phase, row) in filters.iter_mut().enumerate() {
        let mut sum = 0f32;
        for (k, tap) in row.iter_mut().enumerate() {
            let x = k as f64 - (TAPS / 2 - 1) as f64 - phase as f64 / PHASES as f64;
            let p = std::f64::consts::PI * x;
            let sinc = if x == 0. {
                cutoff
            } else {
                (p * cutoff).sin() / p
            };
            let window = 0.5 + 0.5 * (p / (TAPS / 2) as f64).cos();
            *tap = (sinc * window) as f32;
            sum += *tap;
        }
        for tap in row {
            *tap /= sum;
        }
    }
    let mut padded = vec![0f32; TAPS / 2 - 1];
    padded.extend_from_slice(samples);
    padded.resize(samples.len() + TAPS, 0.);
    for i in 0..samples.len() * RATE / rate {
        let position = i * rate;
        let start = position / RATE;
        let row = &filters[position % RATE * PHASES / RATE];
        let x = &padded[start..start + TAPS];
        push(x.iter().zip(row).map(|(v, h)| v * h).sum())
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(rate: u32, channels: u16, bits: u16, secs: u32, hz: f32, float: bool) -> Vec<u8> {
        use hound::{SampleFormat, WavSpec, WavWriter};
        let mut out = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(
            &mut out,
            WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: bits,
                sample_format: if float {
                    SampleFormat::Float
                } else {
                    SampleFormat::Int
                },
            },
        )
        .unwrap();
        for n in 0..rate * secs {
            let signal = 0.5 * (std::f32::consts::TAU * hz * n as f32 / rate as f32).sin();
            for ch in 0..channels {
                let v = if ch == 0 { signal } else { 0. };
                if float {
                    writer.write_sample(v).unwrap()
                } else {
                    writer
                        .write_sample((v * (1u32 << (bits - 1)) as f32).round() as i32)
                        .unwrap()
                }
            }
        }
        writer.finalize().unwrap();
        out.into_inner()
    }

    fn rms(data: &[u8]) -> f32 {
        let mut n = 0usize;
        let mut sum = 0f64;
        for s in data[128..data.len() - 128].chunks(2) {
            let v = i16::from_le_bytes([s[0], s[1]]) as f64 / 32768.;
            n += 1;
            sum += v * v;
        }
        (sum / n as f64).sqrt() as f32
    }

    #[test]
    fn exact_mono_pcm_and_length_limits() {
        let original = wav(16_000, 1, 16, 2, 300., false);
        let pcm = decode_wav(&original).unwrap();
        assert_eq!(pcm.len(), 64_000);
        assert_eq!(pcm, &original[original.len() - pcm.len()..]);
        assert_eq!(
            decode_wav(&wav(16_000, 1, 16, 8, 190., false))
                .unwrap()
                .len(),
            256_000
        );
        for n in [1, 9] {
            assert_eq!(decode_wav(&wav(16_000, 1, 16, n, 190., false)), Err(LENGTH));
        }
    }

    #[test]
    fn stereo_downmix_and_speech_band() {
        for (rate, bits, float) in [
            (8_000, 8, false),
            (44_100, 16, false),
            (48_000, 24, false),
            (96_000, 32, true),
        ] {
            let pcm = decode_wav(&wav(rate, 2, bits, 2, 440., float)).unwrap();
            assert_eq!(pcm.len(), 64_000);
            assert!((rms(&pcm) - 0.17678).abs() < 0.004, "{rate} {}", rms(&pcm));
        }
        let alias = decode_wav(&wav(48_000, 1, 16, 2, 12000., false)).unwrap();
        assert!(rms(&alias) < 0.002);
    }

    #[test]
    fn reject_damaged_and_unsupported_audio() {
        let audio = wav(16_000, 1, 16, 2, 145., false);
        for n in [0, 4, 12, 16, 30, 44, 100, audio.len() - 1] {
            assert!(decode_wav(&audio[..n]).is_err());
        }
        for rate in [7_000, 98_000] {
            assert_eq!(decode_wav(&wav(rate, 1, 16, 2, 440., false)), Err(FORMAT));
        }
        let mut data = wav(16_000, 1, 32, 2, 180., true);
        let n = data.len();
        data[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(decode_wav(&data), Err(FORMAT));
    }

    #[test]
    fn explorer_multiselect_is_bounded_to_leaf_names() {
        let folder = PathBuf::from("Каталог");
        let first = folder.join("Портрет 1.jpg");
        let last = folder.join("Лицо.png");
        assert_eq!(selection(vec![first.clone()], 1), Ok(vec![first.clone()]));
        let set = vec![folder.clone(), "Портрет 1.jpg".into(), "Лицо.png".into()];
        assert_eq!(selection(set.clone(), 1), Err(COUNT));
        assert_eq!(selection(set, 3), Ok(vec![first, last]));
        assert_eq!(selection(vec![folder, "../a.png".into()], 2), Err(READ));
    }

    #[test]
    fn selection_is_atomic_and_mode_specific() {
        let mut files = vec!["a.JPG".into()];
        assert_eq!(
            append(
                &mut files,
                vec!["b.PNG".into(), "a.JPG".into()],
                Mode::Face,
                3
            ),
            Err(SAME)
        );
        assert_eq!(
            append(&mut files, vec!["b.WAV".into()], Mode::Face, 3),
            Err(PHOTO)
        );
        assert_eq!(files.len(), 1);
        append(
            &mut files,
            vec!["b.PNG".into(), "c.JPEG".into()],
            Mode::Face,
            3,
        )
        .unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(
            append(&mut files, vec!["d.jpg".into()], Mode::Face, 3),
            Err(COUNT)
        );
        assert_eq!(samples(Mode::Face, &files[..2]), Err(COUNT));
    }
}
