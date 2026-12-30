//! Снимки предоставлены стендом. Вводы пользователя выбирают один путь,
//! приложение получает обычный локальный файл или кадр окна через F8.
use super::*;

#[path = "bundle.rs"]
mod bundle;
#[path = "receipt_grid.rs"]
mod grid;
#[path = "receipt_invoice.rs"]
mod invoice;
#[cfg(windows)]
#[path = "receipt_window.rs"]
mod live;
#[path = "spoken.rs"]
mod spoken_test;

const LABEL: &str = "Сверить со снимком";
const MENU: &str = "К книге и письму";

fn same(lab: &Lab, amount: Option<i64>, confirmed: bool) {
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert_eq!(report.statement.observed(), (amount, confirmed));
    assert_eq!(report.statement.blocked(), !confirmed);
}

fn check(lab: &mut Lab, stage: &str, amount: Option<i64>, confirmed: bool) {
    lab.settle(stage);
    same(lab, amount, confirmed);
    lab.log(
        "check",
        json!({"stage":stage,"amount":amount,"confirmed":confirmed,"blocked":!confirmed}),
    );
}

fn provide(lab: &mut Lab, name: &str) {
    text_rect(&lab.out, "Выбрать PNG или JPEG");
    let path = lab.scene.join(name);
    assert!(!path.is_symlink() && path.is_file());
    lab.log("provide", json!({"fixture":name}));
    let control = &mut lab.app.work.sheet;
    let saved = control.saved.take().unwrap();
    control.start(
        &lab.ctx,
        Action::Statement(saved, statement::Review::provided(path)),
    );
}

#[test]
#[ignore = "SHIRO_OFFICE_RECEIPT=1 подтвердить только на отдельном тренировочном наборе"]
fn office_receipt_runtime() {
    assert_eq!(std::env::var("SHIRO_OFFICE_RECEIPT").as_deref(), Ok("1"));
    let staging = if cfg!(windows) {
        root().join("staging")
    } else {
        std::env::temp_dir()
    };
    let scene = staging.join("office-receipt");
    assert!(!scene.is_symlink() && !scene.join("route.json").exists());
    let fiscal = std::env::var("SHIRO_OFFICE_FISCAL").as_deref() == Ok("1");
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        if fiscal {
            b"shiro-office-receipt-03"
        } else {
            b"shiro-office-receipt-02"
        }
    );
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    let mut voice = spoken_test::Feedback::new(&mut lab);
    let folder = lab.scene.join("Проверка");
    let source = folder.join("Склад.xlsx");
    let dest = folder.join("Сверка Shiro 01");
    let book = dest.join("Сверка.xlsx");
    let draft = dest.join("Черновик сверки 01.eml");
    let original = fs::read(&source).unwrap();
    assert!(!source.is_symlink() && !folder.is_symlink() && !dest.exists());

    lab.view("start");
    lab.log("drop", json!("synthetic"));
    lab.tick(vec![], Some(folder), None);
    lab.settle("listing");
    voice.enable(&mut lab);
    lab.click("Склад.xlsx");
    lab.view("picked");
    lab.click("Например, «Сверь выручку и возвраты»");
    lab.tick(
        vec![Event::Text("Итоги ₽ не меньше 750,50".into())],
        None,
        None,
    );
    lab.view("request");
    lab.click("Открыть и сверить по окну");
    lab.settle("selected");
    let found = lab.app.work.sheet.preview.as_ref().unwrap();
    assert!(lab.pages >= 2 && found.source.from_folder());
    assert_eq!(found.selected, vec![1, 3]);
    assert!(!dest.exists());
    lab.log("selection", json!({"matched":[1,3],"pages":lab.pages}));
    lab.lower("Сохранить новый XLSX");
    lab.click("Сохранить новый XLSX");
    lab.settle("book");
    voice.collect(&mut lab, "book");
    let saved = fs::read(&book).unwrap();
    assert!(!draft.exists());
    lab.click(LABEL);
    lab.settle("choice");
    lab.click("Фото монитора");
    lab.view("photo_mode");
    provide(&mut lab, "monitor.jpg");
    check(&mut lab, "photo", Some(75050), true);
    voice.collect(&mut lab, "photo");
    lab.click("Прямой снимок");
    lab.view("reset");
    same(&lab, None, false);
    provide(&mut lab, "duplicate.png");
    check(&mut lab, "ambiguous", None, false);
    voice.collect(&mut lab, "ambiguous");
    lab.click("Кассовый чек");
    lab.view("paper_mode");
    provide(&mut lab, "till.png");
    // У кассового оттиска нет знака валюты. Даже если число верно,
    // согласие на черновик автоматически не даётся.
    check(&mut lab, "paper", Some(75050), false);
    voice.collect(&mut lab, "paper");
    text_rect(
        &lab.out,
        "Предварительное чтение. Сверь каждую цифру с чеком.",
    );
    assert!(!draft.exists());
    if fiscal {
        lab.click("Чек с QR");
        lab.view("qr_mode");
        same(&lab, None, false);
        for (sample, stage, amount) in [
            ("code-shift.png", "code_shift", None),
            ("code-prices.png", "code_prices", None),
            ("code-transfer.png", "code_transfer", Some(75050)),
            ("code-matched.png", "code_matched", Some(75050)),
        ] {
            provide(&mut lab, sample);
            check(&mut lab, stage, amount, false);
            voice.collect(&mut lab, stage);
            assert!(!draft.exists());
            if stage == "code_shift" {
                text_rect(
                    &lab.out,
                    "В QR и на бумаге разные суммы. Проверь этот чек вручную.",
                );
            } else if stage == "code_transfer" {
                text_rect(
                    &lab.out,
                    "Сумма из QR есть в печати. Строку итога проверь вручную.",
                );
            } else if stage == "code_matched" {
                text_rect(&lab.out, "Итог в печати совпал с суммой из QR.");
            }
        }
    }
    lab.click("Прямой снимок");
    lab.view("reset_again");
    same(&lab, None, false);
    provide(&mut lab, "changed.png");
    check(&mut lab, "difference", Some(75051), false);
    voice.collect(&mut lab, "difference");
    lab.click(MENU);
    lab.view("refused");
    lab.lower("Подготовить письмо");
    lab.click("Подготовить письмо");
    lab.view("guard");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(!report.preview && !draft.exists() && report.statement.blocked());
    lab.lower(LABEL);
    lab.click(LABEL);
    lab.settle("again");
    #[cfg(windows)]
    live::test(&mut lab);
    #[cfg(not(windows))]
    {
        provide(&mut lab, "matched.png");
        check(&mut lab, "file", Some(75050), true);
    }
    lab.click(MENU);
    lab.view("back");
    voice.collect(&mut lab, "matched");
    lab.lower("Подготовить письмо");
    lab.click("Подготовить письмо");
    lab.view("letter");
    lab.lower("Сохранить черновик EML");
    lab.click("Сохранить черновик EML");
    lab.settle("saved");
    voice.collect(&mut lab, "saved");
    text_rect(&lab.out, "Книга и черновик проверены");
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read(&book).unwrap(), saved);
    assert!(draft.exists() && fs::read_dir(&dest).unwrap().count() == 2);
    assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
    lab.log(
        "complete",
        json!({"blocked":true,"draft":true,"original":true,"sent":false}),
    );
}
