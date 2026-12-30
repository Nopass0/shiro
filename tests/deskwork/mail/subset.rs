//! Только явно сгенерированные тестовые выгрузки. Голос заполняет условие,
//! а тест подтверждает запрос и отдельно каждую запись файла.
use super::*;
use crate::bridge::Worker;
use serde_json::Value;

const NAMES: [&str; 2] = ["Начисления.csv", "Возвраты.xlsx"];
const LIMIT: &str = "Модуль разницы больше 100,00 ₽";
const IDENTITY: &str = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5";

pub(super) fn target(index: usize, scene: &Path) -> Value {
    assert_eq!(scene.file_name().unwrap(), "office-condition");
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-office-condition-01"
    );
    let path = scene.join(format!("spoken-{index}.json"));
    assert!(!scene.is_symlink() && !path.is_symlink() && path.metadata().unwrap().len() < 2048);
    let payload: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let (seed, mode, text, label) = match index {
        17 => (
            509238,
            "focused",
            "Сравни две таблицы. В письмо только дубли.",
            "Повторяющиеся ключи",
        ),
        18 => (
            418040,
            "neutral",
            "В черновик только разницы свыше ста рублей.",
            LIMIT,
        ),
        _ => unreachable!(),
    };
    assert_eq!(payload["identity"], IDENTITY);
    assert_eq!(payload["mode"], mode);
    assert_eq!(payload["seed"], seed);
    assert_eq!(payload["text"], text);
    assert_eq!(
        payload["expected"],
        json!({"query":label,"draft":true,"confirmed":false})
    );
    payload
}

#[test]
#[ignore = "Только учебные данные и тестовый WAV под флагом SHIRO_PAIR_CONDITION=1"]
fn office_pair_condition_runtime() {
    if std::env::var("SHIRO_PAIR_CONDITION").as_deref() != Ok("1") {
        return;
    }
    for name in ["SHIRO_LAB_PLAYBACK", "SHIRO_OFFICE_VOICE"] {
        assert_eq!(std::env::var(name).as_deref(), Ok("1"));
    }
    let scene = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-condition");
    assert_eq!(fs::read_dir(&scene).unwrap().count(), 8);
    for n in [17, 18] {
        target(n, &scene);
    }
    let original = NAMES.map(|name| fs::read(scene.join(name)).unwrap());
    let folder = scene.join("Сверка Shiro");
    let mut lab = Lab::new(scene.clone());
    lab.size = [892, 832];
    assert!(lab.app.engine.is_none());
    lab.view("overview");
    lab.click("Сравнить два файла");
    lab.view("open");
    for (file, stage) in NAMES.into_iter().zip(["first", "second"]) {
        lab.log("drop", json!(file));
        lab.tick(vec![], Some(scene.join(file)), None);
        lab.settle(stage);
    }
    lab.lower("Подобрать по данным");
    lab.click("Подобрать по данным");
    lab.settle("chosen");
    for field in ["Талон", "Начислено ₽", "Метка", "После сверки, ₽"]
    {
        text_rect(&lab.out, field);
    }
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    plan::wait(&mut lab, |app| app.state.ready);
    let (_, first) = plan::wave::listen(&mut lab, 17, None, "duplicate.json");
    lab.view("duplicate");
    assert!(!folder.exists());
    lab.lower("Сравнить строки");
    lab.click("Сравнить строки");
    lab.settle("none");
    lab.lower("По условию — 0");
    assert!(!folder.exists());
    lab.click("Очистить");
    lab.view("cleared");
    assert!(lab.app.work.sheet.condition_review().is_none());
    let (_, second) = plan::wave::listen(&mut lab, 18, Some(first), "amount.json");
    drop(second);
    lab.view("amount");
    lab.app.state.mic = false;
    lab.app.state.input_ready = false;
    lab.lower("Сравнить строки");
    lab.click("Сравнить строки");
    lab.settle("compared");
    lab.lower("По условию — 2");
    lab.lower("−100,01");
    text_rect(&lab.out, "100,01");
    assert!(!folder.exists());
    lab.click("Сохранить сопоставление");
    lab.settle("book");
    text_rect(&lab.out, "Черновик письма");
    text_rect(&lab.out, "Получателя нет");
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
    lab.lower("Сохранить черновик EML");
    lab.click("Сохранить черновик EML");
    lab.settle("draft");
    text_rect(&lab.out, "Книга и черновик проверены");
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);
    assert_eq!(
        original,
        NAMES.map(|name| fs::read(scene.join(name)).unwrap())
    );
    assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty() && lab.pages == 0);
    lab.log(
        "checked",
        json!({"originals_unchanged":true,"partial_in_chat":false,"files":2}),
    );
}
