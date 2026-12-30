//! Учебная выгрузка Chromium, одноразовый снимок реестра и собственное окно GDI.
//! Кнопки сохранения и ввод номера подтверждает драйвер. Цифры и флажки читает клиент.
use super::*;
use sha2::{Digest, Sha256};

const CAPTION: &str = "Итого";
const KEY: &str = "003291";

fn fingerprint(input: &[u8]) -> String {
    crate::local::sha256_hex(Sha256::digest(input).into())
}

fn set_key(lab: &mut Lab) {
    if std::env::var("SHIRO_GRID_SPEAK").as_deref() == Ok("1") {
        plan::listen_to_row(lab, false);
    } else {
        lab.click("необязательно");
        lab.tick(vec![Event::Text(KEY.into())], None, None);
    }
    lab.view("lookup");
    text_rect(&lab.out, KEY);
    text_rect(&lab.out, CAPTION);
}

pub(super) fn replace_number(lab: &mut Lab, number: &str, stage: &str) {
    let mut events = Vec::new();
    for pressed in [true, false] {
        events.push(Event::Key {
            key: egui::Key::A,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers: Modifiers::COMMAND,
        });
    }
    events.push(Event::Text(number.into()));
    lab.tick(events, None, None);
    lab.view(stage);
    text_rect(&lab.out, number);
    same(lab, None, false);
}

#[test]
#[ignore = "SHIRO_OFFICE_GRID=1 только на своей учебной выгрузке"]
fn office_grid_runtime() {
    run(false);
}

#[test]
#[ignore = "Синтез cl15 перед проверкой. Условия совпадают с office_grid_runtime"]
fn office_grid_repair_runtime() {
    assert_eq!(std::env::var("SHIRO_GRID_REPAIR").as_deref(), Ok("1"));
    run(true);
}

fn run(repair: bool) {
    for name in ["SHIRO_OFFICE_RECEIPT", "SHIRO_OFFICE_GRID"] {
        assert_eq!(std::env::var(name).as_deref(), Ok("1"));
    }
    let staging = if cfg!(windows) {
        root().join("staging")
    } else {
        std::env::temp_dir()
    };
    let scene = staging.join(if repair {
        "office-row-repair"
    } else {
        "office-grid"
    });
    assert!(!scene.is_symlink() && !scene.join("route.json").exists());
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-office-grid-01"
    );
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    let mut voice = spoken_test::Feedback::new(&mut lab);
    let folder = lab.scene.join("Проверка");
    let source = folder.join("Выдача.csv");
    let dest = folder.join("Сверка Shiro 01");
    let book = dest.join("Сверка.xlsx");
    let draft = dest.join("Черновик сверки 01.eml");
    assert!(!source.is_symlink() && !folder.is_symlink() && !dest.exists());
    let original = fs::read(&source).unwrap();

    lab.view("start");
    lab.log("drop", json!({"sha256":fingerprint(&original)}));
    lab.tick(vec![], Some(folder), None);
    lab.settle("listing");
    voice.enable(&mut lab);
    lab.click("Выдача.csv");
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
    let selected = lab.app.work.sheet.preview.as_ref().unwrap();
    assert!(lab.pages >= 2 && selected.source.from_folder() && !dest.exists());
    assert_eq!(selected.selected, vec![1, 3]);
    lab.log("selection", json!({"matched":[1,3],"pages":lab.pages}));
    lab.lower("Сохранить новый XLSX");
    lab.click("Сохранить новый XLSX");
    lab.settle("book");
    voice.collect(&mut lab, "book");
    let saved = fs::read(&book).unwrap();
    assert!(!draft.exists());
    lab.lower(LABEL);
    lab.click(LABEL);
    lab.settle("choice");
    if repair {
        plan::listen_to_row(&mut lab, true);
        lab.view("lookup");
        text_rect(&lab.out, "003170");
        text_rect(&lab.out, "Долг");
        same(&lab, None, false);
        assert!(!draft.exists() && !lab.app.work.sheet.saved.as_ref().unwrap().preview);
        provide(&mut lab, "changed.png");
        check(&mut lab, "difference", Some(75051), false);
        voice.collect(&mut lab, "difference");
        provide(&mut lab, "matched.png");
        check(&mut lab, "unrelated", Some(75050), false);
        voice.collect(&mut lab, "unrelated");
        text_rect(&lab.out, "Числа равны. Проверка не завершена.");
        lab.click(MENU);
        lab.view("withheld");
        lab.lower("Подготовить письмо");
        lab.click("Подготовить письмо");
        lab.view("blocked");
        assert!(!draft.exists() && !lab.app.work.sheet.saved.as_ref().unwrap().preview);
        lab.lower(LABEL);
        lab.click(LABEL);
        lab.settle("again");
        lab.click("Долг");
        replace_number(&mut lab, "Доход", "income");
        provide(&mut lab, "matched.png");
        check(&mut lab, "matched", Some(75050), true);
        voice.collect(&mut lab, "matched");
        assert_eq!(fs::read(&source).unwrap(), original);
        assert_eq!(fs::read(&book).unwrap(), saved);
        assert!(!draft.exists() && fs::read_dir(&dest).unwrap().count() == 1);
        assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
        lab.log("repair",json!({"book":fingerprint(&saved),"source":fingerprint(&original),"sent":false,"draft":false}));
        return;
    }
    set_key(&mut lab);
    provide(&mut lab, "duplicate.png");
    check(&mut lab, "duplicate", None, false);
    voice.collect(&mut lab, "duplicate");
    provide(&mut lab, "changed.png");
    check(&mut lab, "difference", Some(75051), false);
    voice.collect(&mut lab, "difference");
    lab.click(MENU);
    lab.view("refused");
    for id in ["external-amount-code", "external-amount-title"] {
        assert!(egui::TextEdit::load_state(&lab.ctx, egui::Id::new(id)).is_none());
    }
    lab.lower("Подготовить письмо");
    lab.click("Подготовить письмо");
    lab.view("guard");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(!report.preview && !draft.exists() && report.statement.blocked());

    lab.lower(LABEL);
    lab.click(LABEL);
    lab.settle("again");
    text_rect(&lab.out, KEY);
    // Не переносить результат даже при удалении и восстановлении одной цифры.
    lab.click(KEY);
    replace_number(&mut lab, "003297", "edited");
    replace_number(&mut lab, KEY, "reset");
    #[cfg(windows)]
    live::test(&mut lab);
    #[cfg(not(windows))]
    {
        provide(&mut lab, "matched.png");
        check(&mut lab, "file", Some(75050), true);
    }
    voice.collect(&mut lab, "matched");
    lab.click(MENU);
    lab.view("back");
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
    lab.log("complete",json!({"blocked":true,"draft":true,"original":true,"sent":false,"book":fingerprint(&saved),"letter":fingerprint(&fs::read(draft).unwrap())}));
}
