use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(1);
const TEXT: &str = "Заказ;Сумма\nА01;31,08\nИтого;31,18\n";
struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "shiro-audit-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("Приход.csv"), TEXT).unwrap();
        Self(root)
    }
    fn source(&self) -> PathBuf {
        self.0.join("Приход.csv")
    }
    fn list(&self) -> Result<Catalog, String> {
        Catalog::list(self.0.clone(), &Halt::default(), &Halt::default())
    }
    fn one(&self) -> Item {
        let list = self.list().unwrap();
        assert_eq!(list.root, self.0);
        assert_eq!(list.items.len(), 1);
        list.items[0].clone()
    }
    fn save(&self) -> Published {
        let h = Halt::default();
        let (s, bytes) = self.one().open(&h).unwrap();
        assert!(s.from_folder());
        assert_eq!(bytes, TEXT.as_bytes());
        s.save(b"PK\x03\x04verified", &h, &h).unwrap()
    }
    fn complete(&self) -> (Undo, PathBuf) {
        let h = Halt::default();
        let book = self.save();
        let letter = Letter {
            subject: "Проверка".into(),
            body: "Расхождение".into(),
        };
        let (path, receipt) = book
            .save_with_undo(&letter, b"PK\x03\x04audit", false, None, &h, &h)
            .unwrap();
        (receipt.unwrap(), path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn folder_one_level_only_ordinary_eligible_files() {
    let dir = Fixture::new();
    for name in [
        "артикулы.txt",
        "~$Книга.xlsx",
        ".Скрыто.csv",
        "автор.eml.txt",
        "отчёт\u{202e}.csv",
    ] {
        fs::write(dir.0.join(name), b"skip").unwrap();
    }
    fs::write(dir.0.join("Пусто.csv"), b"").unwrap();
    fs::write(
        dir.0.join("Большое.eml"),
        vec![0u8; INPUT_LIMIT as usize + 1],
    )
    .unwrap();
    fs::create_dir(dir.0.join("детали")).unwrap();
    fs::write(dir.0.join("детали/Внутри.csv"), TEXT).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.source(), dir.0.join("alias.csv")).unwrap();
    fs::hard_link(dir.0.join("артикулы.txt"), dir.0.join("alias2.csv")).unwrap();
    let item = dir.one();
    assert_eq!(item.name(), "Приход.csv");
    assert_eq!(item.bytes(), TEXT.len() as u64);
    fs::write(dir.0.join("Заказы.XLSX"), b"not an actual book").unwrap();
    fs::write(dir.0.join("Аудит.eml"), b"not an actual letter").unwrap();
    let names = dir
        .list()
        .unwrap()
        .items
        .iter()
        .map(|x| x.name().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(names, ["Аудит.eml", "Заказы.XLSX", "Приход.csv"]);
    for n in 0..62 {
        fs::write(dir.0.join(format!("блок-{n}.csv")), TEXT).unwrap();
    }
    assert!(matches!(dir.list(),Err(s) if s==MANY));
}

#[test]
fn folder_replaced_after_listing_same_size_file_never_used() {
    let dir = Fixture::new();
    let item = dir.one();
    fs::rename(dir.source(), dir.0.join("исходная.txt")).unwrap();
    fs::write(dir.source(), TEXT).unwrap();
    assert!(item.open(&Halt::default()).is_err());
    assert_eq!(dir.0.read_dir().unwrap().count(), 2);
}

#[test]
fn folder_different_contents_or_cancellation_between_preview_and_save() {
    for variant in 0..4 {
        let dir = Fixture::new();
        let h = Halt::default();
        let global = Halt::default();
        let source = dir.one().open(&h).unwrap().0;
        let out = source.output();
        match variant {
            0 => fs::write(dir.source(), TEXT.replace("31,08", "30,08")).unwrap(),
            1 => fs::create_dir(out.parent().unwrap()).unwrap(),
            2 => global.stop(),
            _ => fs::create_dir(dir.0.join("Отменено Shiro 01")).unwrap(),
        }
        assert!(source.save(b"new", &h, &global).is_err());
        assert!(!out.exists());
    }
}

#[test]
fn folder_undo_and_restore_book_then_book_with_mail_never_change_input() {
    for with_mail in [false, true] {
        let dir = Fixture::new();
        let receipt = if with_mail {
            dir.complete().0
        } else {
            dir.save().undo().unwrap()
        };
        let a = receipt.current().to_owned();
        let b = receipt.destination().to_owned();
        let expected = a
            .read_dir()
            .unwrap()
            .map(|e| {
                let e = e.unwrap();
                (e.file_name(), fs::read(e.path()).unwrap())
            })
            .collect::<Vec<_>>();
        let h = Halt::default();
        assert_eq!(receipt.has_draft(), with_mail);
        let renamed = receipt.toggle(&h, &h).unwrap();
        assert!(renamed.undone() && !a.exists() && b.is_dir());
        for (name, bytes) in &expected {
            assert_eq!(&fs::read(b.join(name)).unwrap(), bytes);
        }
        let restored = renamed.toggle(&h, &h).unwrap();
        assert!(!restored.undone() && !b.exists() && a.is_dir());
        for (name, bytes) in &expected {
            assert_eq!(&fs::read(a.join(name)).unwrap(), bytes);
        }
        assert_eq!(fs::read_to_string(dir.source()).unwrap(), TEXT);
    }
}

#[test]
fn folder_changed_source_or_result_extra_entry_and_occupied_target_block_undo() {
    for variant in 0..9 {
        let dir = Fixture::new();
        let (receipt, mail) = dir.complete();
        let a = receipt.current().to_owned();
        let b = receipt.destination().to_owned();
        let h = Halt::default();
        let g = Halt::default();
        match variant {
            0 => fs::write(dir.source(), TEXT.replace("31,08", "99,99")).unwrap(),
            1 => fs::write(&mail, b"changed").unwrap(),
            2 => fs::write(a.join("Сверка.xlsx"), b"changed").unwrap(),
            3 => fs::write(a.join("не трогать.txt"), b"private").unwrap(),
            4 => fs::create_dir(&b).unwrap(),
            5 => h.stop(),
            6 => g.stop(),
            7 => fs::hard_link(&mail, dir.0.join("чужой.eml")).unwrap(),
            _ => {
                let saved = dir.0.join("старый результат");
                fs::rename(&a, &saved).unwrap();
                fs::create_dir(&a).unwrap();
                for entry in saved.read_dir().unwrap() {
                    let e = entry.unwrap();
                    fs::rename(e.path(), a.join(e.file_name())).unwrap();
                }
            }
        }
        let snapshot = fs::read(&mail).unwrap();
        assert!(receipt.toggle(&h, &g).is_err(), "{variant}");
        assert!(a.exists() && mail.exists());
        assert_eq!(fs::read(mail).unwrap(), snapshot);
        assert_eq!(b.exists(), variant == 4);
    }
}

#[test]
fn folder_second_session_skips_previous_book_and_archived_names() {
    let dir = Fixture::new();
    let h = Halt::default();
    let archived = dir.save().undo().unwrap().toggle(&h, &h).unwrap();
    let next = dir.save().undo().unwrap();
    assert_eq!(next.current(), dir.0.join("Сверка Shiro 02"));
    assert!(archived.current().exists());
    assert!(!archived.destination().exists());
    assert!(next.current().exists());
}

#[test]
fn folder_statement_and_draft_use_one_checked_receipt() {
    let dir = Fixture::new();
    let h = Halt::default();
    let mut book = dir.save();
    let raw = b"PK\x03\x04word";
    let path = book.path().with_file_name(STATEMENT);
    assert_eq!(book.read_result(&h, &h).unwrap(), b"PK\x03\x04verified");
    assert!(book.read_statement(raw, &h, &h).is_err());
    assert!(!path.exists());
    book.save_statement(raw, &h, &h).unwrap();
    assert!(book.save_statement(raw, &h, &h).is_err());
    assert!(book.read_statement(b"other", &h, &h).is_err());
    assert_eq!(book.read_statement(raw, &h, &h).unwrap(), raw);
    let receipt = book.undo().unwrap();
    assert!(receipt.has_statement() && !receipt.has_draft());
    let letter = Letter {
        subject: "Проверка".into(),
        body: "Итоги".into(),
    };
    let (eml, receipt) = book
        .save_with_undo(&letter, b"PK\x03\x04audit", false, None, &h, &h)
        .unwrap();
    let receipt = receipt.unwrap();
    assert!(receipt.has_statement() && receipt.has_draft());
    let undo = receipt.toggle(&h, &h).unwrap();
    assert!(!path.exists() && !eml.exists());
    assert_eq!(fs::read(undo.current().join(STATEMENT)).unwrap(), raw);
    assert_eq!(fs::read_to_string(dir.source()).unwrap(), TEXT);
    let restore = undo.toggle(&h, &h).unwrap();
    assert_eq!(fs::read(&path).unwrap(), raw);
    assert!(eml.exists() && book.path().exists());
    fs::write(&path, b"changed").unwrap();
    assert!(restore.toggle(&h, &h).is_err());
    assert!(eml.exists());
}

#[test]
fn folder_statement_refuses_stale_changed_or_cancelled_input() {
    let h = Halt::default();
    let raw = b"PK\x03\x04report";
    for n in 0..6 {
        let dir = Fixture::new();
        let mut book = dir.save();
        let path = book.path().with_file_name(STATEMENT);
        let stop = Halt::default();
        let global = Halt::default();
        match n {
            0 => fs::write(dir.source(), b"replaced").unwrap(),
            1 => fs::write(book.path(), b"replaced").unwrap(),
            2 => fs::write(&path, b"keep").unwrap(),
            3 => stop.stop(),
            4 => global.stop(),
            _ => fs::write(path.with_file_name("readme"), b"keep").unwrap(),
        }
        assert!(book.read_result(&stop, &global).is_err());
        assert!(book.save_statement(raw, &stop, &global).is_err());
        if n == 2 {
            assert_eq!(fs::read(&path).unwrap(), b"keep");
        } else {
            assert!(!path.exists());
        }
    }
    let dir = Fixture::new();
    let mut book = dir.save();
    assert!(book.save_statement(b"garbage", &h, &h).is_err());
    assert!(book
        .save_statement(&vec![0; AUDIT_LIMIT + 1], &h, &h)
        .is_err());
    book.save_statement(raw, &h, &h).unwrap();
    fs::write(book.path().with_file_name(STATEMENT), b"other").unwrap();
    assert!(book.read_statement(raw, &h, &h).is_err());
    let letter = Letter {
        subject: "Без отправки".into(),
        body: "Отчёт".into(),
    };
    assert!(book
        .save_with_undo(&letter, b"PK\x03\x04audit", false, None, &h, &h)
        .is_err());
    assert!(!book.destination().unwrap().exists());
}

#[test]
fn folder_statement_needs_a_batch_chosen_in_this_session() {
    let h = Halt::default();
    let dir = Fixture::new();
    let (s, _) = Snapshot::load(dir.source(), &h).unwrap();
    let mut book = s.save(b"PK\x03\x04copy", &h, &h).unwrap();
    assert!(book.read_result(&h, &h).is_err());
    assert!(book.save_statement(b"PK\x03\x04docx", &h, &h).is_err());
    assert!(!book.path().with_file_name(STATEMENT).exists());
}

#[test]
fn worksheet_letter_accepts_only_saved_summary_pair_and_never_source() {
    let dir = Fixture::new();
    let mut book = dir.save();
    let h = Halt::default();
    let word = b"PK\x03\x04docx";
    let short = b"PK\x03\x04summary";
    let letter = Letter {
        subject: "Сводка".into(),
        body: "Готово".into(),
    };
    let expected = book.destination().unwrap().to_owned();
    assert!(book
        .save_with_undo(&letter, short, false, Some(word), &h, &h)
        .is_err());
    book.save_statement(word, &h, &h).unwrap();
    assert!(book
        .save_with_undo(&letter, short, true, Some(word), &h, &h)
        .is_err());
    assert!(book
        .save_with_undo(&letter, short, false, Some(b"PK\x03\x04other"), &h, &h)
        .is_err());
    assert!(!expected.exists());
    let (path, receipt) = book
        .save_with_undo(&letter, short, false, Some(word), &h, &h)
        .unwrap();
    let group = receipt.unwrap();
    assert!(group.includes_word());
    let (note, a, b) = Letter::pair(&group.read_pair(&h, &h).unwrap()).unwrap();
    assert!(note == letter && a == short && b == word);
    assert_eq!(path, expected);
    let moved = group.toggle(&h, &h).unwrap();
    assert!(!path.exists() && moved.read_pair(&h, &h).is_err());
    let back = moved.toggle(&h, &h).unwrap();
    assert_eq!(back.read_pair(&h, &h).unwrap(), fs::read(&path).unwrap());
    fs::write(path.with_file_name(STATEMENT), b"PK\x03\x04changed").unwrap();
    assert!(back.read_pair(&h, &h).is_err());
    assert!(back.toggle(&h, &h).is_err());
    assert_eq!(fs::read(dir.source()).unwrap(), TEXT.as_bytes());
}

#[test]
fn worksheet_letter_rejects_modified_sources_before_pair() {
    for k in 0..3 {
        let dir = Fixture::new();
        let mut book = dir.save();
        let h = Halt::default();
        let word = b"PK\x03\x04docx";
        let note = Letter {
            subject: "Данные".into(),
            body: "Проверь".into(),
        };
        book.save_statement(word, &h, &h).unwrap();
        let dest = book.destination().unwrap().to_owned();
        let path = match k {
            0 => dir.source(),
            1 => book.path(),
            _ => book.path().with_file_name(STATEMENT),
        };
        fs::write(path, b"PK\x03\x04changed").unwrap();
        assert!(book
            .save_with_undo(&note, b"PK\x03\x04summary", false, Some(word), &h, &h)
            .is_err());
        assert!(!dest.exists());
    }
}

#[test]
fn worksheet_letter_only_one_file_in_a_folder_too_large_to_list() {
    let h = Halt::default();
    let dir = Fixture::new();
    let (original, _) = Snapshot::load(dir.source(), &h).unwrap();
    assert_eq!(original.direct_mode(), Some(false));
    for i in 0..65 {
        fs::write(dir.0.join(format!("separate-{i}.csv")), TEXT).unwrap();
    }
    assert!(dir.list().is_err());
    let occupied = dir.0.join("Сверка Shiro 01");
    fs::create_dir(&occupied).unwrap();
    let other = occupied.join("Ранее.xlsx");
    fs::write(&other, b"other").unwrap();
    let direct = original.direct_output(true, &h, &h).unwrap();
    assert!(direct.direct_output(true, &h, &h).is_err());
    assert_eq!(direct.direct_mode(), Some(true));
    assert_eq!(direct.path(), original.path());
    assert_eq!(
        direct.output(),
        dir.0.join("Сверка Shiro 02").join("Сверка.xlsx")
    );
    assert!(!direct.output().parent().unwrap().exists());
    let switched = direct.direct_output(false, &h, &h).unwrap();
    assert_eq!(switched.output(), original.output());
    assert_eq!(switched.direct_mode(), Some(false));
    assert!(!switched.output().exists());
    let mut saved = direct.save(b"PK\x03\x04table", &h, &h).unwrap();
    saved.save_statement(b"PK\x03\x04doc", &h, &h).unwrap();
    let letter = Letter {
        subject: "Сверка".into(),
        body: "Подтверждено".into(),
    };
    let (draft, receipt) = saved
        .save_with_undo(
            &letter,
            b"PK\x03\x04audit",
            false,
            Some(b"PK\x03\x04doc"),
            &h,
            &h,
        )
        .unwrap();
    assert!(draft.exists());
    let hidden = receipt.unwrap().toggle(&h, &h).unwrap();
    assert!(!draft.exists());
    assert_eq!(fs::read(&other).unwrap(), b"other");
    hidden.toggle(&h, &h).unwrap();
    assert!(draft.exists());
    assert_eq!(fs::read(dir.source()).unwrap(), TEXT.as_bytes());
    assert_eq!(fs::read(&other).unwrap(), b"other");
}

#[test]
fn worksheet_letter_rejects_direct_mode_after_replacement_or_stop() {
    let h = Halt::default();
    let dir = Fixture::new();
    let (one, _) = Snapshot::load(dir.source(), &h).unwrap();
    let direct = one.direct_output(true, &h, &h).unwrap();
    let stopped = Halt::default();
    stopped.stop();
    assert!(one.direct_output(true, &h, &stopped).is_err());
    assert!(direct.direct_output(false, &stopped, &h).is_err());
    assert!(direct.save(b"abc", &h, &stopped).is_err());
    assert!(!direct.output().parent().unwrap().exists());
    let (folder, _) = dir.one().open(&h).unwrap();
    assert_eq!(folder.direct_mode(), None);
    assert!(folder.direct_output(false, &h, &h).is_err());
    let name = dir.0.join("Вход.eml");
    fs::write(&name, b"message").unwrap();
    let (msg, _) = Snapshot::load(name, &h).unwrap();
    assert_eq!(msg.direct_mode(), None);
    assert!(msg.direct_output(true, &h, &h).is_err());
    fs::write(dir.source(), TEXT.replace("31,08", "31,80")).unwrap();
    assert!(one.direct_output(true, &h, &h).is_err());
    assert!(direct.direct_output(false, &h, &h).is_err());
    assert!(direct.save(b"abc", &h, &h).is_err());
    assert!(!direct.output().parent().unwrap().exists());
}
