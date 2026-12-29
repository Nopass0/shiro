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
    let out = source.save(b"PK book", &halt, &halt).unwrap();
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
