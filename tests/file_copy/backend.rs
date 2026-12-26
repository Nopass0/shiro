use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Sample(PathBuf);
impl Sample {
    fn new() -> Self {
        static NUM: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "shiro-copy-{}-{}",
            std::process::id(),
            NUM.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let out = Self(dir);
        fs::write(out.src(), b"abc").unwrap();
        out
    }
    fn src(&self) -> PathBuf {
        self.0.join("Отчёт.txt")
    }
    fn dest(&self) -> PathBuf {
        self.0.join(CHILD).join("Отчёт.txt")
    }
    fn plan(&self) -> Plan {
        Plan::prepare(self.src(), &Halt::default()).unwrap()
    }
}
impl Drop for Sample {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn review_does_not_write_and_confirmed_copy_has_exact_digest() {
    let f = Sample::new();
    let plan = f.plan();
    assert!(!f.0.join(CHILD).exists());
    let receipt = plan.execute(&Halt::default()).unwrap();
    assert_eq!(receipt.name, "Отчёт.txt");
    assert_eq!(
        receipt.hash,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(receipt.bytes, 3);
    assert_eq!(fs::read(f.src()).unwrap(), fs::read(f.dest()).unwrap());
    assert!(Plan::prepare(f.src(), &Halt::default()).is_err());
}

#[test]
fn same_size_edits_and_file_replacement_are_not_authorized() {
    let f = Sample::new();
    let plan = f.plan();
    fs::write(f.src(), b"xyz").unwrap();
    assert!(plan.execute(&Halt::default()).is_err());
    let plan = f.plan();
    fs::rename(f.src(), f.0.join("before.txt")).unwrap();
    fs::write(f.src(), b"xyz").unwrap();
    assert!(plan.execute(&Halt::default()).is_err());
    assert!(!f.dest().exists());
}

#[test]
fn no_overwrite_even_if_another_writer_arrives_after_the_review() {
    let f = Sample::new();
    let plan = f.plan();
    fs::create_dir(f.0.join(CHILD)).unwrap();
    fs::write(f.dest(), b"protected").unwrap();
    assert_eq!(plan.execute(&Halt::default()).err().unwrap(), EXISTS);
    assert_eq!(fs::read(f.dest()).unwrap(), b"protected");
    assert_eq!(fs::read(f.src()).unwrap(), b"abc");
}

#[test]
fn stop_is_checked_before_any_write() {
    let f = Sample::new();
    let stop = Halt::default();
    let plan = f.plan();
    stop.interrupt();
    assert!(plan.execute(&stop).is_err());
    assert!(Plan::prepare(f.src(), &stop).is_err());
    assert!(!f.dest().exists());
}

#[test]
fn local_copy_rejects_hard_links_streams_and_misleading_names() {
    let f = Sample::new();
    for name in [
        "hidden:secret",
        "a. ",
        "abc\u{202e}cod.txt",
        "file\u{2067}.txt",
        "\u{feff}a.txt",
    ] {
        assert!(parent(&f.0.join(name)).is_err());
    }
    fs::hard_link(f.src(), f.0.join("linked.txt")).unwrap();
    assert!(Plan::prepare(f.src(), &Halt::default()).is_err());
}

#[cfg(unix)]
#[test]
fn no_links_in_source_parent_child_or_destination() {
    use std::os::unix::fs::symlink;
    let f = Sample::new();
    let other = Sample::new();
    symlink(other.src(), f.0.join("p.txt")).unwrap();
    assert!(Plan::prepare(f.0.join("p.txt"), &Halt::default()).is_err());
    let linked = f.0.join("redirect");
    symlink(&other.0, &linked).unwrap();
    assert!(Plan::prepare(linked.join("Отчёт.txt"), &Halt::default()).is_err());
    let plan = f.plan();
    symlink(&other.0, f.0.join(CHILD)).unwrap();
    assert!(plan.execute(&Halt::default()).is_err());
    assert_eq!(fs::read(other.src()).unwrap(), b"abc");
    fs::remove_file(f.0.join(CHILD)).unwrap();
    let plan = f.plan();
    fs::create_dir(f.0.join(CHILD)).unwrap();
    symlink(other.src(), f.dest()).unwrap();
    assert!(plan.execute(&Halt::default()).is_err());
    assert_eq!(fs::read(other.src()).unwrap(), b"abc");
}
