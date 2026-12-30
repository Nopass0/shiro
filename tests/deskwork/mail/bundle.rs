//! Сквозная задача в отдельной папке. Подтверждения пользователя имитирует
//! только драйвер. Он не подсказывает намерение, цифры или выбор столбцов.
use super::*;
use crate::deskwork::sheet::vision;
use sha2::{Digest, Sha256};
use spoken_test::Feedback;

const FILES: [&str; 3] = [
    "Сверка.xlsx",
    "Отчёт по сверке.docx",
    "Черновик сверки 01.eml",
];
const PROVE: &str = "Проверить цифры в браузере";

fn fingerprint(path: &Path) -> String {
    assert!(path.is_file() && !path.is_symlink() && path.metadata().unwrap().len() < 1 << 20);
    crate::local::sha256_hex(Sha256::digest(fs::read(path).unwrap()).into())
}

fn state(lab: &mut Lab, step: &str, count: usize, archived: bool) {
    let parent = lab.scene.join("Проверка");
    assert!(!parent.is_symlink());
    let result = parent.join("Сверка Shiro 01");
    let inbox = parent.join("Отменено Shiro 01");
    assert_eq!(inbox.exists(), archived);
    assert_eq!(result.exists(), count > 0 && !archived);
    let location = if archived { inbox } else { result };
    assert!(!location.is_symlink());
    let items: Vec<_> = FILES[..count]
        .iter()
        .map(|name| fingerprint(&location.join(name)))
        .collect();
    if count > 0 {
        assert_eq!(count, fs::read_dir(location).unwrap().count());
    }
    let source = fingerprint(&parent.join("Восток.eml"));
    lab.log(
        "state",
        json!({"step":step,"archived":archived,"source":source,"sha256":items}),
    );
}

fn browser(lab: &mut Lab, voice: &mut Feedback) {
    lab.lower("Проверить отчёт Word");
    lab.click("Проверить отчёт Word");
    lab.settle("preview");
    state(lab, "preview", 1, false);
    lab.lower("Сохранить отчёт DOCX");
    lab.click("Сохранить отчёт DOCX");
    lab.settle("word");
    voice.collect(lab, "word");
    state(lab, "word", 2, false);

    lab.lower(PROVE);
    lab.click(PROVE);
    lab.settle("checked");
    voice.collect(lab, "checked");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    let [matched, unclear, different, takes] = report.statement.reviewed().unwrap();
    assert_eq!((matched, unclear, different), (3, 0, 0));
    assert!((1..=2).contains(&takes));
    assert!(!report.statement.blocked() && report.statement.capture.is_none());
    lab.log(
        "proof",
        json!({"matched":matched,"unclear":unclear,"different":different,"takes":takes}),
    );

    lab.lower("Открыть в браузере");
    lab.click("Открыть в браузере");
    lab.settle("visible");
    let report = lab.app.work.sheet.saved.as_mut().unwrap();
    let (version, data) = report
        .statement
        .capture
        .take()
        .expect("Нет снимка браузера");
    fs::File::create_new(lab.scene.join("browser.png"))
        .unwrap()
        .write_all(&data)
        .unwrap();
    lab.log(
        "browser",
        json!({"version":version,"sha256":crate::local::sha256_hex(Sha256::digest(data).into())}),
    );
    state(lab, "browser", 2, false);
    lab.click("К письму и книге");
    lab.view("return");
    assert!(lab.app.work.sheet.saved.as_ref().unwrap().preview);
    lab.lower("Свернуть");
    lab.click("Свернуть");
    lab.view("collapsed");
}

fn recover(lab: &mut Lab, voice: &mut Feedback) {
    lab.lower(LABEL);
    lab.click(LABEL);
    lab.settle("choice");
    provide(lab, "changed.png");
    check(lab, "difference", Some(75051), false);
    voice.collect(lab, "difference");
    lab.click(MENU);
    lab.view("refused");
    lab.lower("Подготовить письмо");
    lab.click("Подготовить письмо");
    lab.view("guard");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(!report.preview && report.statement.blocked());
    state(lab, "guard", 2, false);

    lab.lower(LABEL);
    lab.click(LABEL);
    lab.settle("again");
    #[cfg(windows)]
    live::test(lab);
    #[cfg(not(windows))]
    {
        provide(lab, "matched.png");
        check(lab, "file", Some(75050), true);
    }
    voice.collect(lab, "matched");
    lab.click(MENU);
    lab.view("back");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.statement.reviewed().is_some_and(|p| p[0] == 3));
    assert!(!report.preview && !report.statement.blocked() && !report.details);
    state(lab, "match", 2, false);
    lab.lower("Подготовить письмо");
    lab.click("Подготовить письмо");
    lab.view("letter");
    state(lab, "letter", 2, false);
    lab.lower("Сохранить черновик EML");
    lab.click("Сохранить черновик EML");
    lab.settle("saved");
    voice.collect(lab, "saved");
    state(lab, "saved", 3, false);
}

#[test]
#[ignore = "Созданные для Windows CI учебное письмо и запись, без адресатов и устройств"]
fn office_bundle_runtime() {
    for key in [
        "SHIRO_OFFICE_RECEIPT",
        "SHIRO_OFFICE_BUNDLE",
        "SHIRO_OFFICE_REPORT",
        "SHIRO_OFFICE_SPEECH",
        "SHIRO_LAB_PLAYBACK",
        "SHIRO_OFFICE_VOICE",
    ] {
        assert_eq!(std::env::var(key).as_deref(), Ok("1"), "{key}");
    }
    let staging = if cfg!(windows) {
        root().join("staging")
    } else {
        std::env::temp_dir()
    };
    let scene = staging.join("office-bundle");
    assert!(!scene.is_symlink() && !scene.join("route.json").exists());
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-office-bundle-02"
    );
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    let folder = lab.scene.join("Проверка");
    state(&mut lab, "before", 0, false);
    lab.view("start");
    lab.log("drop", json!("synthetic"));
    lab.tick(vec![], Some(folder), None);
    lab.settle("listing");
    plan::listen_to_order(&mut lab);
    state(&mut lab, "request", 0, false);
    let mut voice = Feedback::new(&mut lab);
    voice.enable(&mut lab);
    lab.click("Открыть и сверить по окну");
    lab.settle("decision");
    let found = lab.app.work.sheet.preview.as_ref().expect("Нет таблицы");
    assert!(found.source.from_folder() && found.only_differences && lab.pages >= 2);
    assert_eq!(found.selected, vec![1]);
    assert_eq!(
        lab.app.work.sheet.vision.next_step(found),
        vision::Next::Show(1)
    );
    lab.log(
        "selection",
        json!({"matched":[1],"pages":lab.pages,"changes":1}),
    );
    state(&mut lab, "decision", 0, false);
    lab.lower("Сохранить новый XLSX");
    lab.click("Сохранить новый XLSX");
    lab.settle("book");
    voice.collect(&mut lab, "book");
    state(&mut lab, "book", 1, false);
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.only_differences && report.preview && !report.details);
    browser(&mut lab, &mut voice);
    recover(&mut lab, &mut voice);
    for (verb, step, archived) in [
        ("Отменить сохранение", "archived", true),
        ("Вернуть результат", "restored", false),
    ] {
        lab.lower(verb);
        lab.click(verb);
        lab.view("ask");
        lab.click("Подтвердить перенос");
        lab.settle(step);
        state(&mut lab, step, 3, archived);
    }
    assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
    lab.log(
        "complete",
        json!({"blocked":true,"draft":true,"restored":true,"sent":false}),
    );
}
