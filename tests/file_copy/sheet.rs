use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "shiro-sheet-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let tree = Self(root);
        fs::write(tree.file(), b"X;Y\nA;12\n").unwrap();
        tree
    }
    fn file(&self) -> PathBuf {
        self.0.join("Товар.CSV")
    }
    fn open(&self) -> Snapshot {
        Snapshot::load(self.file(), &Halt::default()).unwrap().0
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn sheet_creates_only_new_file_after_right_input() {
    let dir = Fixture::new();
    let source = dir.open();
    let halt = Halt::default();
    assert_eq!(source.read(&halt).unwrap(), b"X;Y\nA;12\n");
    assert_eq!(source.kind(), "csv");
    assert_eq!(source.path(), dir.file());
    assert!(!source.output().exists());
    let out = source.save(b"PK book", &halt, &halt).unwrap().path();
    assert_eq!(out, dir.0.join(FOLDER).join("Товар — сверка.xlsx"));
    assert_eq!(fs::read(dir.file()).unwrap(), b"X;Y\nA;12\n");
    assert_eq!(fs::read(&out).unwrap(), b"PK book");
    assert!(source.save(b"PK other", &halt, &halt).is_err());
    assert_eq!(fs::read(&out).unwrap(), b"PK book");
}

#[test]
fn sheet_rechecks_same_size_source_and_both_stops() {
    let dir = Fixture::new();
    let source = dir.open();
    let go = Halt::default();
    let stop = Halt::default();
    stop.stop();
    assert!(source.save(b"PK book", &go, &stop).is_err());
    assert!(source.save(b"PK book", &stop, &go).is_err());
    fs::write(dir.file(), b"X;Y\nA;13\n").unwrap();
    assert!(source.read(&go).is_err());
    assert!(source.save(b"PK book", &go, &go).is_err());
    assert!(!source.output().exists() && !dir.0.join(FOLDER).exists());
}

#[test]
fn sheet_rejects_links_wrong_extensions_and_big_tables() {
    let dir = Fixture::new();
    let go = Halt::default();
    let other = dir.0.join("книга.xlsm");
    fs::write(&other, b"X;Y\nA;12\n").unwrap();
    assert!(Snapshot::load(other, &go).is_err());
    let link = dir.0.join("test.csv");
    fs::hard_link(dir.file(), &link).unwrap();
    assert!(Snapshot::load(link, &go).is_err());
    let big = dir.0.join("big.xlsx");
    fs::write(&big, vec![0; INPUT_LIMIT as usize + 1]).unwrap();
    assert!(Snapshot::load(big, &go).is_err());
}

#[cfg(unix)]
#[test]
fn sheet_refuses_output_folder_link() {
    use std::os::unix::fs::symlink;
    let dir = Fixture::new();
    let other = Fixture::new();
    let go = Halt::default();
    let s = dir.open();
    symlink(&other.0, dir.0.join(FOLDER)).unwrap();
    assert!(s.save(b"PK book", &go, &go).is_err());
    assert_eq!(fs::read_dir(&other.0).unwrap().count(), 1);
}

fn draft_fixture(dir: &Fixture) -> (Published, Letter) {
    let halt = Halt::default();
    let report = dir.open().save(b"PK\x03\x04source", &halt, &halt).unwrap();
    let letter = Letter {
        subject: "Сверка итогов".into(),
        body: "Десять заказов.".into(),
    };
    (report, letter)
}

#[test]
fn sheet_draft_rechecks_both_files_and_stops() {
    let post = |item: &Published, mail: &Letter, stop: &Halt, global: &Halt| {
        item.save_draft(mail, b"PK\x03\x04summary", false, stop, global)
    };
    let go = Halt::default();
    let stop = Halt::default();
    stop.stop();
    for changed in [false, true] {
        let dir = Fixture::new();
        let (item, letter) = draft_fixture(&dir);
        assert!(post(&item, &letter, &stop, &go).is_err());
        assert!(post(&item, &letter, &go, &stop).is_err());
        assert!(!item.destination().unwrap().exists());
        if changed {
            fs::write(item.path(), b"PK\x03\x04edited").unwrap();
        } else {
            fs::write(dir.file(), b"X;Y\nA;13\n").unwrap();
        }
        assert!(post(&item, &letter, &go, &go).is_err());
        assert!(!item.destination().unwrap().exists());
    }
}
#[test]
fn sheet_draft_no_name_leak_no_overwrite_and_explicit_full_book() {
    let go = Halt::default();
    for full in [false, true] {
        let dir = Fixture::new();
        let (item, letter) = draft_fixture(&dir);
        let audit = b"PK\x03\x04summary";
        let path = item.save_draft(&letter, audit, full, &go, &go).unwrap();
        assert_eq!(path.file_name().unwrap(), "Черновик сверки 01.eml");
        let bytes = fs::read(&path).unwrap();
        let name = Published::filename(full);
        let attachment: &[u8] = if full { b"PK\x03\x04source" } else { audit };
        let parsed = Letter::verify(&bytes, name, attachment).unwrap();
        assert!(parsed == letter);
        assert!(!parsed.body.contains("Товар"));
        let raw = std::str::from_utf8(&bytes).unwrap();
        assert!(raw.contains("X-Unsent: 1\r\n"));
        assert!(raw.contains(
            "Content-Type: application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\r\n"
        ));
        for extra in [
            "To:",
            "Bcc:",
            "Cc:",
            "From:",
            "Message-ID:",
            "Date:",
            "Товар",
            "shiro-sheet-",
        ] {
            assert!(!raw.contains(extra));
        }
        assert!(item.save_draft(&letter, audit, !full, &go, &go).is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }
}
#[test]
fn sheet_draft_rejects_header_injection_and_unexpected_payload() {
    let go = Halt::default();
    let dir = Fixture::new();
    let (item, mut letter) = draft_fixture(&dir);
    for data in [vec![1; 10], vec![1; AUDIT_LIMIT + 1]] {
        assert!(item.save_draft(&letter, &data, false, &go, &go).is_err());
    }
    letter.subject = "Тест\r\nBcc: nobody@example.invalid".into();
    assert!(item
        .save_draft(&letter, b"PK\x03\x04summary", false, &go, &go)
        .is_err());
    assert!(!item.destination().unwrap().exists());
}

#[test]
fn sheet_checks_entire_envelope_and_keeps_its_name_private() {
    let dir = Fixture::new();
    let path = dir.0.join("Клиент личная переписка.EML");
    let stop = Halt::default();
    fs::write(&path, b"To: person1\r\n\r\nbody").unwrap();
    let (snapshot, _) = Snapshot::load(path.clone(), &stop).unwrap();
    assert_eq!(snapshot.kind(), "eml");
    assert_eq!(
        snapshot.output().file_name().unwrap(),
        "Вложение — сверка 01.xlsx"
    );
    fs::write(&path, b"To: person2\r\n\r\nbody").unwrap();
    assert!(snapshot.read(&stop).is_err());
    assert!(snapshot.save(b"PK\x03\x04sheet", &stop, &stop).is_err());
    assert!(!snapshot.output().exists());
    let (second, _) = Snapshot::load(path.clone(), &stop).unwrap();
    let report = second.save(b"PK\x03\x04sheet", &stop, &stop).unwrap();
    assert_eq!(report.path(), second.output());
    let again = Snapshot::load(path.clone(), &stop).unwrap().0;
    assert_eq!(
        again.output().file_name().unwrap(),
        "Вложение — сверка 02.xlsx"
    );
    fs::write(&path, b"To: person3\r\n\r\nbody").unwrap();
    let doc = Letter {
        subject: "Итог".into(),
        body: "Итог 7.".into(),
    };
    assert!(report
        .save_draft(&doc, b"PK\x03\x04sample", false, &stop, &stop)
        .is_err());
    assert!(!report.destination().unwrap().exists());
    assert_eq!(fs::read(&path).unwrap(), b"To: person3\r\n\r\nbody");
}

#[test]
fn paired_rechecks_both_copies_before_book_and_draft() {
    for side in [0, 1] {
        for late in [false, true] {
            let left = Fixture::new();
            let right = Fixture::new();
            let go = Halt::default();
            let origin = left.open();
            let peer = right.open();
            let chosen = origin.paired(&peer).unwrap();
            let change = if side == 0 { left.file() } else { right.file() };
            let output = chosen.output();
            assert_eq!(output.parent().unwrap(), left.file().with_file_name(FOLDER));
            assert_ne!(output, origin.output());
            if late {
                let saved = chosen.save(b"PK\x03\x04pair", &go, &go).unwrap();
                fs::write(change, b"X;Y\nA;15\n").unwrap();
                let letter = Letter {
                    subject: "Проверить две выгрузки".into(),
                    body: "Две строки не совпали.".into(),
                };
                assert!(saved
                    .save_draft(&letter, b"PK\x03\x04sample", false, &go, &go)
                    .is_err());
                assert!(!saved.destination().unwrap().exists());
                assert_eq!(fs::read(output).unwrap(), b"PK\x03\x04pair");
            } else {
                fs::write(change, b"X;Y\nA;11\n").unwrap();
                assert!(chosen.save(b"PK\x03\x04pair", &go, &go).is_err());
                assert!(!output.exists());
            }
        }
    }
}

#[test]
fn paired_refuses_one_copy_twice_and_unrelated_write() {
    let left = Fixture::new();
    let right = Fixture::new();
    let key = left.open();
    let go = Halt::default();
    assert!(key.paired(&left.open()).is_err());
    let mut lesson = right.open();
    lesson.require_new_folder();
    assert!(key.paired(&lesson).is_err());
    let second = right.open();
    let same = key.paired(&second).unwrap();
    assert!(same.paired(&second).is_err());
    let output = same.output();
    fs::create_dir(output.parent().unwrap()).unwrap();
    fs::write(&output, b"prior").unwrap();
    assert!(same.save(b"PK\x03\x04new", &go, &go).is_err());
    assert_eq!(fs::read(&output).unwrap(), b"prior");
    let fresh = key.paired(&second).unwrap();
    assert_ne!(output, fresh.output());
    let stop = Halt::default();
    stop.stop();
    assert!(fresh.save(b"PK\x03\x04new", &go, &stop).is_err());
    assert!(!fresh.output().exists());
}
