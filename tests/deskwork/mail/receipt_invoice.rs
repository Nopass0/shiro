//! Вложение из учебного EML. График чека приходит в Python и Rust в памяти.
//! Разрешения на разбор картинки и сохранение копий даёт драйвер.
use super::*;
use sha2::{Digest, Sha256};

const PROBE: &str = "Сверить PNG из письма";
const READ: &str = "Прочитать PNG из письма";

fn fixture_dir() -> PathBuf {
    for key in ["SHIRO_OFFICE_RECEIPT", "SHIRO_OFFICE_INVOICE"] {
        assert_eq!(std::env::var(key).as_deref(), Ok("1"));
    }
    let staging = if cfg!(windows) {
        root().join("staging")
    } else {
        std::env::temp_dir()
    };
    let scene = staging.join("office-invoice");
    assert!(!scene.is_symlink() && !scene.join("Проверка").is_symlink());
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-office-invoice-01"
    );
    scene
}

fn mark(file: &Path) -> String {
    assert!(file.is_file() && !file.is_symlink() && file.metadata().unwrap().len() < 1 << 20);
    crate::local::sha256_hex(Sha256::digest(fs::read(file).unwrap()).into())
}

fn state(
    lab: &mut Lab,
    stage: &str,
    archived: bool,
    source: &str,
    book: &str,
    draft: Option<&str>,
) {
    let folder = lab.scene.join("Проверка");
    let a = folder.join("Отменено Shiro 01");
    let b = folder.join("Сверка Shiro 01");
    assert_eq!(a.exists(), archived);
    assert_eq!(b.exists(), !archived);
    let dest = if archived { a } else { b };
    assert!(!dest.is_symlink());
    assert_eq!(mark(&folder.join("Восток.eml")), source);
    assert_eq!(mark(&dest.join("Сверка.xlsx")), book);
    if let Some(expected) = draft {
        assert_eq!(mark(&dest.join("Черновик сверки 01.eml")), expected);
    }
    assert_eq!(
        fs::read_dir(dest).unwrap().count(),
        1 + usize::from(draft.is_some())
    );
    lab.log(
        "state",
        json!({"stage":stage,"archived":archived,"original":source,"book":book,"draft":draft}),
    );
}

#[test]
#[ignore = "Только новая учебная папка с оригинальной браузерной выгрузкой"]
fn office_invoice_runtime() {
    for key in [
        "SHIRO_OFFICE_SPEECH",
        "SHIRO_LAB_PLAYBACK",
        "SHIRO_OFFICE_VOICE",
    ] {
        assert_eq!(std::env::var(key).as_deref(), Ok("1"));
    }
    let scene = fixture_dir();
    let folder = scene.join("Проверка");
    let dest = folder.join("Сверка Shiro 01");
    let draft = dest.join("Черновик сверки 01.eml");
    let raw = mark(&folder.join("Восток.eml"));
    assert!(!scene.join("route.json").exists() && !dest.exists());
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    lab.view("start");
    lab.log("drop", json!("synthetic"));
    lab.tick(vec![], Some(folder), None);
    lab.settle("listing");
    plan::listen_to_order(&mut lab);
    let mut voice = spoken_test::Feedback::new(&mut lab);
    voice.enable(&mut lab);
    lab.click("Открыть и сверить по окну");
    lab.settle("decision");
    let found = lab.app.work.sheet.preview.as_ref().expect("Нет таблицы");
    assert!(found.view.png_attachment && found.source.from_folder() && found.only_differences);
    assert!(lab.pages >= 2 && !dest.exists());
    assert_eq!(found.selected, vec![1]);
    assert_eq!(
        lab.app.work.sheet.vision.next_step(found),
        vision::Next::Show(1)
    );
    lab.log(
        "selection",
        json!({"matched":[1],"pages":lab.pages,"changes":1}),
    );
    lab.lower("Сохранить новый XLSX");
    lab.click("Сохранить новый XLSX");
    lab.settle("book");
    voice.collect(&mut lab, "book");
    let book = mark(&dest.join("Сверка.xlsx"));
    state(&mut lab, "book", false, &raw, &book, None);
    same(&lab, None, false);
    assert!(!lab.app.work.sheet.saved.as_ref().unwrap().preview);
    lab.lower(PROBE);
    lab.click(PROBE);
    lab.settle("choice");
    same(&lab, None, false);
    lab.click(READ);
    check(&mut lab, "difference", Some(75051), false);
    voice.collect(&mut lab, "difference");
    lab.click(MENU);
    lab.view("withheld");
    lab.lower("Подготовить письмо");
    lab.click("Подготовить письмо");
    lab.view("blocked");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(!report.preview && report.statement.blocked());
    state(&mut lab, "blocked", false, &raw, &book, None);
    lab.lower(PROBE);
    lab.click(PROBE);
    lab.settle("again");
    lab.click("Строки из PNG");
    lab.settle("rows");
    same(&lab, None, false);
    for shown in ["Услуги", "Скидка", "К оплате"] {
        text_rect(&lab.out, shown);
    }
    lab.lower("К оплате");
    lab.click("К оплате");
    lab.view("edited");
    text_rect(&lab.out, "К оплате");
    same(&lab, None, false);
    lab.click(READ);
    check(&mut lab, "matched", Some(75050), true);
    voice.collect(&mut lab, "matched");
    lab.click(MENU);
    lab.view("back");
    lab.lower("Подготовить письмо");
    lab.click("Подготовить письмо");
    lab.view("letter");
    state(&mut lab, "letter", false, &raw, &book, None);
    lab.lower("Сохранить черновик EML");
    lab.click("Сохранить черновик EML");
    lab.settle("saved");
    voice.collect(&mut lab, "saved");
    text_rect(&lab.out, "Книга и черновик проверены");
    let mail = mark(&draft);
    state(&mut lab, "saved", false, &raw, &book, Some(&mail));
    for (label, step, archived) in [
        ("Отменить сохранение", "archived", true),
        ("Вернуть результат", "restored", false),
    ] {
        lab.lower(label);
        lab.click(label);
        lab.view("ask");
        lab.click("Подтвердить перенос");
        lab.settle(step);
        state(&mut lab, step, archived, &raw, &book, Some(&mail));
    }
    assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
    lab.log(
        "complete",
        json!({"blocked":true,"draft":true,"original":true,"sent":false}),
    );
}

#[test]
#[ignore = "Не проверяет пользовательские пути. Нужен свежий учебный экземпляр"]
fn office_invoice_runtime_tamper() {
    let input = fixture_dir().join("Проверка").join("Восток.eml");
    let raw = fs::read(input).unwrap();
    let root = root();
    let stop = Halt::default();
    for change_mail in [true, false] {
        let dir = crate::deskwork::sheet::tests::Fixture::new();
        let source = dir.first().with_extension("eml");
        fs::File::create_new(&source).unwrap();
        fs::write(&source, &raw).unwrap();
        let execute = |action| perform(&root, action, Csv::default(), &stop, &stop);
        let Outcome::Ready(mut plan) = execute(Action::Dropped(source.clone())).unwrap() else {
            panic!()
        };
        assert!(plan.view.png_attachment && !plan.source.from_folder());
        plan.selected = vec![1];
        plan.only_differences = true;
        let Outcome::Saved(mut report) = execute(Action::Save(plan)).unwrap() else {
            panic!()
        };
        let step = report.statement.compare().unwrap();
        statement::advance(&root, &mut report, step, &stop, &stop).unwrap();
        let read = |report: &mut Report| {
            statement::advance(&root, report, statement::Review::embedded(), &stop, &stop)
        };
        read(&mut report).unwrap();
        assert_eq!(report.statement.observed(), (Some(75051), false));
        let file = if change_mail {
            source
        } else {
            report.book.path()
        };
        let mut bytes = fs::read(&file).unwrap();
        bytes[3] ^= 1;
        fs::write(&file, &bytes).unwrap();
        assert!(read(&mut report).is_err());
        assert_eq!(report.statement.observed(), (None, false));
        assert!(report.statement.blocked());
        report.preview = true;
        assert!(report.write(&stop, &stop).is_err());
        assert!(!report.book.destination().unwrap().exists());
        assert_eq!(fs::read(&file).unwrap(), bytes);
    }
}
