//! Внешний драйвер заменяет только подтверждения пользователя.
//! Выбор столбцов и проверка цифр выполняются по независимым снимкам.
use super::*;

const PROVE: &str = "Проверить цифры в браузере";
const QUERY: &str = "Итоги ₽ не меньше 750,50";
const NAME: &str = "Склад.xlsx";

#[test]
#[ignore = "SHIRO_OFFICE_PROOF=1, только отдельный тестовый каталог"]
fn office_proof_runtime() {
    assert_eq!(std::env::var("SHIRO_OFFICE_PROOF").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_REPORT").as_deref(), Ok("1"));
    let root = if cfg!(windows) {
        root().join("staging")
    } else {
        std::env::temp_dir()
    };
    let scene = root.join("office-proof");
    assert!(!scene.is_symlink() && !scene.join("route.json").exists());
    assert_eq!(fs::read(scene.join("fixture")).unwrap(), b"shiro-proof-01");
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    let folder = lab.scene.join("Проверка");
    let source = folder.join(NAME);
    let dest = folder.join("Сверка Shiro 01");
    let book = dest.join("Сверка.xlsx");
    let docx = dest.join("Отчёт по сверке.docx");
    let draft = dest.join("Черновик сверки 01.eml");
    let original = fs::read(&source).unwrap();
    assert!(!folder.is_symlink() && !source.is_symlink() && !dest.exists());
    lab.view("start");
    text_rect(&lab.out, "Из папки");
    lab.log("drop", json!("synthetic"));
    lab.tick(vec![], Some(folder), None);
    lab.settle("listing");
    lab.click(NAME);
    lab.view("picked");
    lab.click("Например, «Сверь выручку и возвраты»");
    lab.tick(vec![Event::Text(QUERY.into())], None, None);
    lab.view("request");
    lab.click("Открыть и сверить по окну");
    lab.settle("selected");
    let check = lab.app.work.sheet.preview.as_ref().expect("Нет таблицы");
    assert!(lab.pages >= 2 && check.source.from_folder());
    assert_eq!(check.selected, vec![1, 3]);
    assert!(!check.only_differences && !dest.exists());
    lab.log("selection", json!({"matched":[1,3],"pages":lab.pages}));
    lab.lower("Сохранить новый XLSX");
    lab.click("Сохранить новый XLSX");
    lab.settle("book");
    let saved = fs::read(&book).unwrap();
    assert!(!draft.exists() && !docx.exists());
    lab.click("Проверить отчёт Word");
    lab.settle("preview");
    assert!(lab.app.work.sheet.status.is_empty() && !docx.exists());
    lab.lower("Сохранить отчёт DOCX");
    lab.click("Сохранить отчёт DOCX");
    lab.settle("word");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.statement.visible() && !report.preview && report.statement.reviewed().is_none());
    let published = fs::read(&docx).unwrap();
    assert!(lab.app.work.sheet.status.is_empty() && !draft.exists());

    // Контроль до первого чтения. Событие может закрыть окно до его открытия.
    lab.lower(PROVE);
    lab.click(PROVE);
    lab.tick(vec![], None, None);
    assert!(lab.app.work.sheet.active());
    lab.click("Закрыть просмотр");
    lab.settle("cancelled");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.statement.blocked() && report.statement.capture.is_none());
    assert_eq!(report.statement.reviewed(), Some([0, 6, 0, 0]));
    assert_eq!(fs::read(&docx).unwrap(), published);
    assert!(!draft.exists());

    // Никаких подсказок цели и значений OCR-процесс не получает.
    lab.lower(PROVE);
    lab.click(PROVE);
    lab.settle("checked");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    let [matched, unclear, different, takes] = report.statement.reviewed().unwrap();
    assert_eq!((matched, unclear, different), (6, 0, 0));
    assert!((1..=2).contains(&takes));
    assert!(!report.statement.blocked() && report.statement.capture.is_none());
    assert!(lab.app.work.sheet.status.is_empty());
    lab.log(
        "proof",
        json!({"matched":matched,"unclear":unclear,"different":different,"takes":takes}),
    );

    // Дополнительный снимок с той же локальной страницы нужен демонстрации.
    // В рабочей сборке режим открытия возвращает только квитанцию.
    lab.lower("Открыть в браузере");
    lab.click("Открыть в браузере");
    lab.settle("visible");
    let report = lab.app.work.sheet.saved.as_mut().unwrap();
    let (version, png) = report.statement.capture.take().expect("Нет кадра");
    assert!(report.statement.reviewed().is_some());
    fs::File::create_new(lab.scene.join("browser.png"))
        .unwrap()
        .write_all(&png)
        .unwrap();
    lab.log("preview", json!({"version":version,"separate":true}));
    assert_eq!(fs::read(&docx).unwrap(), published);
    assert_eq!(fs::read(&book).unwrap(), saved);

    // Случайная замена другим правильным документом с отличием в копейку.
    // Стенд меняет исключительно свой вновь созданный файл.
    let alternate = fs::read(lab.scene.join("Замена.docx")).unwrap();
    assert_ne!(published, alternate);
    assert!(!dest.is_symlink() && !docx.is_symlink() && docx.is_file());
    fs::write(&docx, &alternate).unwrap();
    lab.log("change", json!({"by":"fixture","cents":1}));
    lab.lower(PROVE);
    lab.click(PROVE);
    lab.settle("blocked");
    assert!(lab.app.work.sheet.status.contains("измен"));
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert_eq!(report.statement.reviewed(), Some([0, 6, 0, 0]));
    assert!(report.statement.blocked() && report.statement.capture.is_none());
    lab.click("К письму и книге");
    lab.view("back");
    lab.click("Подготовить письмо");
    lab.view("refused");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(!report.preview && !draft.exists() && !report.statement.visible());
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read(&docx).unwrap(), alternate);
    assert_eq!(fs::read(&book).unwrap(), saved);
    assert_eq!(fs::read_dir(&dest).unwrap().count(), 2);
    assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
    lab.log(
        "complete",
        json!({"blocked":true,"draft":false,"original":true,"kept":true}),
    );
}
