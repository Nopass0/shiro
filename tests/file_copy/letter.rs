use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct Sample(pub(super) PathBuf);
impl Sample {
    pub(super) fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "shiro-draft-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let sample = Self(dir);
        fs::write(sample.path(), "Тест\r\n").unwrap();
        sample
    }
    pub(super) fn path(&self) -> PathBuf {
        self.0.join("Запись 07.txt")
    }
    fn working(&self) -> Case {
        let h = Halt::default();
        let (mut case, _) = Case::load(self.path(), &h).unwrap();
        assert!(!case.working);
        assert!(!case.folder().exists());
        case.create(&h).unwrap();
        case.working = true;
        assert_eq!(
            fs::read(self.path()).unwrap(),
            fs::read(case.copy()).unwrap()
        );
        case
    }
}
impl Drop for Sample {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn message() -> Letter {
    Letter {
        subject: "Сверка списка за декабрь и приложение к записке".into(),
        body: "Здравствуйте!\n\nЗапись прилагаю.\n".into(),
    }
}

#[test]
fn corrected_copy_is_the_only_attachment_and_can_be_rechecked_after_restart() {
    let f = Sample::new();
    let h = Halt::default();
    let c = f.working();
    let changed = "Внесена правка\r\n".as_bytes();
    fs::write(c.copy(), changed).unwrap();
    let checked = c.review(&h).unwrap();
    assert!(checked.draft.is_none());
    assert_eq!(checked.text, "Внесена правка\n");
    assert!(!c.message().exists());
    let letter = message();
    let result = c.save(&checked.stamp, &letter, &h).unwrap();
    assert!(result.draft.as_ref() == Some(&letter));
    let packet = fs::read(c.message()).unwrap();
    assert!(Letter::verify(&packet, c.name(), b"other").is_err());
    assert!(Letter::verify(&packet, "fake.csv", changed).is_err());
    let s = std::str::from_utf8(&packet).unwrap();
    assert_eq!(s.matches("Content-Disposition: attachment").count(), 1);
    assert!(s.contains("filename*=UTF-8''%D0%97%D0%B0"));
    assert_eq!(s.matches("--Shiro-Local-Draft").count(), 3);
    assert!(s.contains("\r\n =?UTF-8?B?"));
    assert!(s.lines().all(|l| l.len() <= 998));
    assert_eq!(fs::read(f.path()).unwrap(), "Тест\r\n".as_bytes());
    let (again, _) = Case::load(f.path(), &h).unwrap();
    assert!(again.working);
    assert!(again.review(&h).unwrap().draft.as_ref() == Some(&letter));
    assert!(again.save(&checked.stamp, &letter, &h).is_err());
    assert_eq!(fs::read(c.message()).unwrap(), packet);
    fs::write(c.copy(), b"different").unwrap();
    assert!(again.review(&h).is_err());
}
#[test]
fn body_header_and_extra_mime_parts_are_checked() {
    let mut letter = message();
    let packet = letter.encode("sample.txt", b"abc").unwrap();
    let data = String::from_utf8(packet).unwrap();
    for tampered in [
        format!("To: example@example.invalid\r\n{data}"),
        data.replace("Subject: ","Bcc: example@example.invalid\r\nSubject: "),
        data.replace("--Shiro-Local-Draft--","--Shiro-Local-Draft\r\nContent-Disposition: attachment\r\n\r\nhidden\r\n--Shiro-Local-Draft--"),
        data.replace("X-Unsent: 1","X-Unsent: 0"),
        data.replace("YWJj","YWRj"),
        format!("{data}hidden"),
    ]{assert!(Letter::verify(tampered.as_bytes(),"sample.txt",b"abc").is_err());}
    letter.subject = "Проект\r\nCc: hidden".into();
    assert!(letter.encode("ok.txt", b"ok").is_err());
    letter.subject = "ф".repeat(125);
    letter.body = "📌".repeat(3000);
    let long = letter.encode("123.txt", b"123").unwrap();
    assert!(Letter::verify(&long, "123.txt", b"123").is_ok());
    letter.body.push('!');
    assert!(!letter.valid());
}
#[test]
fn csv_is_inert_plain_text_with_original_bytes_and_no_editor() {
    let f = Sample::new();
    let p = f.0.join("Подбор.CSV");
    let bytes = b"\xef\xbb\xbfkey,value\r\nA,=1+2\r\nB,+2\r\n";
    fs::write(&p, bytes).unwrap();
    let h = Halt::default();
    let (mut c, text) = Case::load(p, &h).unwrap();
    assert_eq!(text, "key,value\nA,=1+2\nB,+2\n");
    c.create(&h).unwrap();
    c.working = true;
    assert!(c.csv());
    assert!(c.edit(&h).is_err());
    let review = c.review(&h).unwrap();
    c.save(&review.stamp, &message(), &h).unwrap();
    let raw = fs::read(c.message()).unwrap();
    assert!(Letter::verify(&raw, c.name(), bytes).is_ok());
    assert_eq!(fs::read(c.copy()).unwrap(), bytes);
}
#[test]
fn only_visible_direct_documents_and_supported_encodings() {
    let f = Sample::new();
    let h = Halt::default();
    for skip in [
        "x.txt.exe",
        ".secret.txt",
        "wrong.lnk",
        "file.eml",
        "book.xls",
    ] {
        fs::write(f.0.join(skip), b"other").unwrap();
    }
    let sub = f.0.join("sub");
    fs::create_dir(&sub).unwrap();
    fs::write(sub.join("nested.txt"), b"nested").unwrap();
    assert_eq!(files(&f.0, &h).unwrap(), vec![f.path()]);
    for data in [
        &b""[..],
        b"\x00\x01",
        b"\xff\xfe\x43",
        b"\x80",
        b"\xff\xfe\x00\xd8",
        " \n ".as_bytes(),
        "a\u{202e}b".as_bytes(),
    ] {
        fs::write(f.path(), data).unwrap();
        assert!(Case::load(f.path(), &h).is_err());
    }
    for little in [true, false] {
        let bytes = if little { [255, 254] } else { [254, 255] }
            .into_iter()
            .chain("Тест\r\n".encode_utf16().flat_map(|c| {
                if little {
                    c.to_le_bytes()
                } else {
                    c.to_be_bytes()
                }
            }))
            .collect::<Vec<u8>>();
        fs::write(f.path(), bytes).unwrap();
        let (_, text) = Case::load(f.path(), &h).unwrap();
        assert_eq!(text, "Тест\n");
    }
    File::create(f.path())
        .unwrap()
        .set_len(MAX_DOC + 1)
        .unwrap();
    assert!(Case::load(f.path(), &h).is_err());
}
#[test]
fn stale_original_changed_copy_collision_and_stop_cannot_write() {
    let f = Sample::new();
    let h = Halt::default();
    let c = f.working();
    let first = c.review(&h).unwrap();
    fs::write(c.copy(), "Лист\r\n").unwrap();
    assert!(c.save(&first.stamp, &message(), &h).is_err());
    assert!(!c.message().exists());
    let checked = c.review(&h).unwrap();
    let cancelled = Halt::default();
    cancelled.interrupt();
    assert!(c.save(&checked.stamp, &message(), &cancelled).is_err());
    assert!(!c.message().exists());
    fs::write(c.message(), b"keep").unwrap();
    assert!(c.save(&checked.stamp, &message(), &h).is_err());
    assert!(c.review(&h).is_err());
    assert_eq!(fs::read(c.message()).unwrap(), b"keep");
    fs::remove_file(c.message()).unwrap();
    fs::write(c.path.clone(), "Торт\r\n").unwrap();
    assert!(c.save(&checked.stamp, &message(), &h).is_err());
    assert!(!c.message().exists());
}
#[test]
fn interrupted_new_output_is_discarded() {
    let f = Sample::new();
    let dest = f.0.join("partial.eml");
    let result: Result<(), _> = write_exclusive(&dest, |file| {
        file.write_all(b"part").unwrap();
        Err("cancel".into())
    });
    assert!(result.is_err());
    assert!(!dest.exists());
}
#[test]
fn linked_files_are_not_attachments() {
    let f = Sample::new();
    let h = Halt::default();
    let c = f.working();
    let checked = c.review(&h).unwrap();
    fs::hard_link(c.copy(), f.0.join("alias.txt")).unwrap();
    assert!(c.review(&h).is_err());
    assert!(c.save(&checked.stamp, &message(), &h).is_err());
    assert!(!c.message().exists());
}
#[cfg(unix)]
#[test]
fn redirected_output_folders_are_rejected() {
    use std::os::unix::fs::symlink;
    let f = Sample::new();
    let elsewhere = Sample::new();
    let h = Halt::default();
    let (c, _) = Case::load(f.path(), &h).unwrap();
    symlink(&elsewhere.0, c.folder()).unwrap();
    assert!(c.create(&h).is_err());
    assert!(Case::load(f.path(), &h).is_err());
    assert_eq!(fs::read(elsewhere.path()).unwrap(), "Тест\r\n".as_bytes());
    assert!(!elsewhere.0.join("Запись 07.txt.eml").exists());
}
