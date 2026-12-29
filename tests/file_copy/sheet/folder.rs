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
            .save_with_undo(&letter, b"PK\x03\x04audit", false, &h, &h)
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
