//! От подтверждённого скачивания в Edge до независимого черновика.
//! Ввод на кнопках подтверждения принадлежит тесту, выбор строк — Ши́ро.
use super::*;
use crate::deskwork::edge::{Download, Practice};

const QUERY: &str = "Сверь заказы и сумму без объёма";
const SOURCE: &str = "Загруженный черновик.eml";

fn copy_checked(source: &Path, path: &Path, limit: u64) {
    let metadata = source.symlink_metadata().unwrap();
    assert!(metadata.is_file() && crate::local::ordinary(&metadata));
    assert!((1..=limit).contains(&metadata.len()));
    let mut input = fs::File::open(source).unwrap().take(limit + 1);
    let mut sink = fs::File::create_new(path).unwrap();
    assert_eq!(
        std::io::copy(&mut input, &mut sink).unwrap(),
        metadata.len()
    );
}

pub(in crate::deskwork) fn run_envelope(
    session: Practice,
    receipt: Download,
    times: Vec<u64>,
    edge_ms: u64,
) {
    let handoff = Instant::now();
    let root = std::env::current_dir().unwrap();
    let out = root
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-envelope");
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::create_dir(&out).unwrap();
    let folder = receipt.path.parent().unwrap();
    let message = fs::read(&receipt.path).unwrap();
    copy_checked(&receipt.path, &out.join(SOURCE), 1 << 20);
    copy_checked(
        &folder.join("Проверка.json"),
        &out.join("Проверка.json"),
        1 << 20,
    );
    let original = folder.join("Итоги").join("Таблица.xlsx");
    copy_checked(&original, &out.join("Таблица.xlsx"), 1 << 20);
    let frames = folder.join("Кадры");
    let target = out.join("Кадры");
    fs::create_dir(&target).unwrap();
    copy_checked(
        &frames.join("actions.jsonl"),
        &target.join("actions.jsonl"),
        1 << 20,
    );
    assert!((1..=100).contains(&times.len()));
    for i in 1..=times.len() + 1 {
        let name = format!("{i:04}.png");
        copy_checked(&frames.join(&name), &target.join(name), 4 << 20);
    }
    let mut lab = Lab::new(out);
    let handoff_ms = handoff.elapsed().as_millis() as u64;
    lab.app.work.loaded = true;
    lab.app.work.edge = session;
    lab.log(
        "edge",
        json!({"steps_ms":times,"elapsed_ms":edge_ms,"handoff_ms":handoff_ms,"sha256":receipt.digest}),
    );
    lab.view("edge");
    lab.click("Сверить вложение");
    lab.settle("loaded");
    let sheet = &lab.app.work.sheet;
    let v = sheet.preview.as_ref().expect(&sheet.status);
    assert_eq!(v.source.path(), receipt.path);
    assert_eq!(v.source.digest(), receipt.digest);
    assert_eq!(v.view.codec, "EML · XLSX · значения ячеек");
    assert_eq!(&v.view.headers[1..], &["Заказов", "Объём", "Сумма, ₽"]);
    assert!(v.selected.is_empty());
    assert!(!v.source.output().exists());
    lab.click("Сверь заказы и сумму без объёма");
    lab.log("prompt", json!(QUERY));
    lab.tick(vec![Event::Text(QUERY.into())], None, None);
    lab.view("prompt");
    lab.click("Выбрать по окну");
    lab.settle("selected");
    let v = lab.app.work.sheet.preview.as_ref().unwrap();
    assert_eq!(v.selected, vec![1, 3], "{}", lab.app.work.sheet.status);
    assert!(lab.pages >= 2 && lab.pages % 2 == 0);
    assert!(!v.only_differences && v.diff_count() == 0);
    let book = v.source.output();
    assert!(!book.exists());
    lab.click("Сохранить новый XLSX");
    lab.settle("saved");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    let draft = report.book.destination().unwrap().to_owned();
    assert_eq!(report.book.path(), book);
    assert!(book.is_file() && !draft.exists() && !report.preview);
    lab.click("Подготовить письмо");
    lab.view("draft");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.preview && !report.details && !report.only_differences);
    assert!(report.letter.body.contains("Заказов") && report.letter.body.contains("Сумма"));
    assert!(!report.letter.body.contains("Объём"));
    let audit = report.audit.clone();
    let letter = report.letter.clone();
    lab.click("Сохранить черновик EML");
    lab.settle("finished");
    text_rect(&lab.out, "Книга и черновик проверены");
    let bytes = fs::read(&draft).unwrap();
    assert!(Letter::verify(&bytes, "Сверка.xlsx", &audit).unwrap() == letter);
    assert_eq!(fs::read(receipt.path).unwrap(), message);
    copy_checked(&book, &lab.scene.join("Новая книга.xlsx"), 2 << 20);
    copy_checked(&draft, &lab.scene.join("Новый черновик.eml"), 1 << 20);
    assert_eq!(lab.app.work.sheet.written, Some((book, draft)));
    lab.log(
        "checked",
        json!({"selected":[1,3],"source_unchanged":true,"embedded":true}),
    );
}
