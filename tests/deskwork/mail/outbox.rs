//! Неизвестные до запуска суммы. Драйвер выбирает источник и подтверждает
//! операции. Отметки в таблице, извлечение и повторная сверка идут в приложении.
use super::*;
#[path = "outbox/apps.rs"]
mod apps;
#[path = "outbox/speech.rs"]
pub(super) mod speech;

const CSV: &str = "Декабрь.csv";
const PROMPT: &str = "Итоги ₽ наибольшие 2";
const INCLUDE: &str = "Приложить отчёт Word к сводке";
const MODE: &str = "Отдельная папка с отменой";

fn drop_file(lab: &mut Lab, path: PathBuf, stage: &str) {
    lab.log("drop", json!("fixture"));
    lab.tick(vec![], Some(path), None);
    lab.settle(stage);
}

#[test]
#[ignore = "Нужна отдельная папка с проверочными файлами и SHIRO_OUTBOX=1"]
fn office_outbox_runtime() {
    assert_eq!(std::env::var("SHIRO_OUTBOX").as_deref(), Ok("1"));
    let direct = std::env::var("SHIRO_DIRECT").ok();
    assert!(matches!(
        direct.as_deref(),
        None | Some("csv" | "xlsx" | "columns")
    ));
    let columns = direct.as_deref() == Some("columns");
    let workbook = columns || direct.as_deref() == Some("xlsx");
    let base = if cfg!(windows) {
        root().join("staging")
    } else {
        std::env::temp_dir()
    };
    let scene = base.join(if columns {
        "office-columns"
    } else if workbook {
        "office-workbook"
    } else {
        "office-outbox"
    });
    let dir = scene.join("Проверка");
    let source = dir.join(if workbook {
        "Отчёт филиалов.xlsx"
    } else {
        CSV
    });
    let out = dir.join("Сверка Shiro 01");
    let archive = dir.join("Отменено Shiro 01");
    assert_eq!(fs::read(scene.join("fixture")).unwrap(), b"shiro-outbox-v1");
    assert!([&scene, &dir, &source].into_iter().all(|p| !p.is_symlink()));
    assert!(!scene.join("route.json").exists() && !out.exists() && !archive.exists());
    let original = fs::read(&source).unwrap();
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    lab.view("start");
    if direct.is_some() {
        drop_file(&mut lab, source.clone(), "single");
    } else {
        drop_file(&mut lab, dir.clone(), "listing");
        lab.click(CSV);
        lab.view("picked");
        lab.click("Например, «Сверь выручку и возвраты»");
        lab.tick(vec![Event::Text(PROMPT.into())], None, None);
        lab.view("command");
        lab.click("Открыть и сверить по окну");
        lab.settle("selection");
    }
    if lab.app.work.sheet.retry.is_some() {
        lab.click("Авто");
        lab.view("separator");
        lab.click("Точка с запятой");
        lab.settle("parsed");
    }
    if direct.is_some() {
        let first = lab.app.work.sheet.preview.as_ref().unwrap();
        assert_eq!(first.source.direct_mode(), Some(false));
        assert!(!lab.app.work.sheet.folder.has_catalog());
        if workbook {
            assert_eq!(first.view.sheets, ["Справочно", "Расходы"]);
            assert_eq!(first.view.sheet, 0);
            lab.click("Справочно");
            lab.view("tabs");
            lab.click("Расходы");
            lab.settle("charges");
            let charges = lab.app.work.sheet.preview.as_ref().unwrap();
            assert_eq!(charges.view.sheet, 1);
            assert!(charges.selected.is_empty() && charges.source.direct_mode() == Some(false));
        }
        if columns {
            speech::prompt(&mut lab);
        } else {
            lab.click("Сверь заказы и сумму без объёма");
            lab.tick(vec![Event::Text(PROMPT.into())], None, None);
        }
        lab.view("command");
        lab.click("Выбрать по окну");
        lab.settle("selection");
        let chosen = lab
            .app
            .work
            .sheet
            .preview
            .as_ref()
            .unwrap()
            .selected
            .clone();
        assert_eq!(chosen.len(), 2);
        for (step, value) in [("separate", true), ("plain", false), ("batch", true)] {
            lab.lower(MODE);
            lab.click(MODE);
            lab.settle(step);
            let now = lab.app.work.sheet.preview.as_ref().unwrap();
            assert_eq!(now.source.direct_mode(), Some(value));
            assert_eq!(now.selected, chosen);
            assert_eq!(now.source.path(), source.as_path());
            assert_eq!(now.view.sheet, usize::from(workbook));
            assert!(!out.exists() && !archive.exists() && !lab.app.work.sheet.folder.has_catalog());
        }
    }
    publish(lab, source, columns, original);
}

// Общая проверка обоих входов. Во втором случае источник — исходный лист из пары.
pub(super) fn publish(mut lab: Lab, source: PathBuf, columns: bool, original: Vec<u8>) {
    let dir = source.parent().unwrap();
    let out = dir.join("Сверка Shiro 01");
    let archive = dir.join("Отменено Shiro 01");
    let tab = out.join("Сверка.xlsx");
    let doc = out.join("Отчёт по сверке.docx");
    let draft = out.join("Черновик сверки 01.eml");
    let plan = lab.app.work.sheet.preview.as_ref().expect("Нет задания");
    assert!(plan.source.from_folder() && lab.pages >= 2 && !plan.only_differences);
    assert_eq!(plan.selected.len(), 2);
    assert!(!out.exists());
    lab.log("selected", json!(plan.selected));
    lab.lower("Сохранить новый XLSX");
    lab.click("Сохранить новый XLSX");
    lab.settle("book");
    let data = fs::read(&tab).unwrap();
    assert!(!draft.exists() && !doc.exists());
    lab.click("Проверить отчёт Word");
    lab.settle("word");
    lab.lower("Сохранить отчёт DOCX");
    lab.click("Сохранить отчёт DOCX");
    lab.settle("saved");
    let word = fs::read(&doc).unwrap();
    assert!(!draft.exists());
    if std::env::var("SHIRO_OFFICE_REPORT").as_deref() == Ok("1") {
        let proof = "Проверить цифры в браузере";
        lab.lower(proof);
        lab.click(proof);
        lab.settle("checked");
        let r = lab.app.work.sheet.saved.as_ref().unwrap();
        let [matched, unclear, different, takes] =
            r.statement.reviewed().expect("Нет результата чтения");
        lab.log(
            "proof",
            json!({"matched":matched,"unclear":unclear,"different":different,"takes":takes}),
        );
        assert_eq!((matched, unclear, different), (6, 0, 0));
        assert!(!lab
            .app
            .work
            .sheet
            .saved
            .as_ref()
            .unwrap()
            .statement
            .blocked());
        lab.lower("Открыть в браузере");
        lab.click("Открыть в браузере");
        lab.settle("browser");
        let (version, png) = lab
            .app
            .work
            .sheet
            .saved
            .as_mut()
            .unwrap()
            .statement
            .capture
            .take()
            .unwrap();
        fs::File::create_new(lab.scene.join("browser.png"))
            .unwrap()
            .write_all(&png)
            .unwrap();
        lab.log("browser", json!({"version":version}));
    }
    lab.click("К письму и книге");
    lab.view("back");
    lab.click("Подготовить письмо");
    lab.view("draft");
    let before = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(!before.include_word && !before.details);
    lab.lower(INCLUDE);
    lab.click(INCLUDE);
    lab.view("attached");
    let after = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(after.include_word && !after.details && !draft.exists());
    lab.lower("Сохранить черновик EML");
    lab.click("Сохранить черновик EML");
    lab.settle("written");
    let message = fs::read(&draft).unwrap();
    let (_, short, body) = Letter::pair(&message).unwrap();
    assert_eq!(word, body);
    assert_ne!(short, data);
    lab.lower("Сверить оба вложения");
    lab.click("Сверить оба вложения");
    lab.settle("reviewed");
    text_rect(&lab.out, "Сводка и отчёт совпадают");
    if std::env::var("SHIRO_TEST_APPS").as_deref() == Ok("1") {
        assert!(columns && cfg!(windows));
        apps::check(&mut lab);
    }
    for (label, stage, undone) in [
        ("Отменить сохранение", "archived", true),
        ("Вернуть результат", "restored", false),
    ] {
        lab.lower(label);
        lab.click(label);
        lab.view("ask");
        lab.click("Подтвердить перенос");
        lab.settle(stage);
        assert_eq!(out.exists(), !undone);
        assert_eq!(archive.exists(), undone);
    }
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read(&tab).unwrap(), data);
    assert_eq!(fs::read(&doc).unwrap(), word);
    assert_eq!(fs::read(&draft).unwrap(), message);
    lab.app.work.sheet.stop();
    lab.view("closed");
    assert!(lab.app.work.sheet.outbox.is_none());
    drop_file(&mut lab, draft.clone(), "reopened");
    text_rect(&lab.out, "Сводка и отчёт совпадают");
    assert!(lab.app.work.sheet.folder.receipt.is_none());
    if std::env::var("SHIRO_TEST_APPS").as_deref() == Ok("1") {
        apps::interrupt(&mut lab);
        assert_eq!(fs::read(&draft).unwrap(), message);
    }
    // Ещё одно письмо имеет корректный MIME, но DOCX из другого расчёта.
    let bad = lab.scene.join("Изменено.eml");
    let (_, bad_short, bad_word) =
        Letter::pair(&fs::read(&bad).unwrap()).expect("Подмена должна быть корректным MIME");
    assert!(bad_short == short && bad_word != word);
    drop_file(&mut lab, bad, "refused");
    let s = &lab.app.work.sheet;
    assert!(s.outbox.is_none() && s.preview.is_none() && s.saved.is_none());
    assert!(s.status.contains("два вложения"), "{}", s.status);
    assert_eq!(fs::read(&draft).unwrap(), message);
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read_dir(&out).unwrap().count(), 3);
    assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
    lab.log(
        "complete",
        json!({"sent":false,"reopened":true,"tamper_blocked":true}),
    );
}
