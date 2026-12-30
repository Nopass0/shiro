//! Один непрерывный сеанс. Два запроса по перемешанным строкам и переход
//! к ошибочной итоговой строке без повторного выбора файла драйвером.
use super::*;
use crate::bridge::Worker;
use serde_json::Value;

const NAMES: [&str; 2] = ["Начисления.csv", "Возвраты.xlsx"];
const CHECK: &str = "Проверить итог второй выгрузки";
const REVERSED: &str = "Сначала назван второй файл. Проверь порядок ниже";
const LIMIT: &str = "Модуль разницы больше 100,00 ₽";
const IDENTITY: &str = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5";

pub(super) fn target(index: usize, scene: &Path) -> Value {
    assert_eq!(scene.file_name().unwrap(), "office-transfer");
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-office-transfer-01"
    );
    let path = scene.join(format!("spoken-{index}.json"));
    assert!(!scene.is_symlink() && !path.is_symlink() && path.metadata().unwrap().len() < 2048);
    let payload: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let (seed, mode, text, expected) = match index {
        23 => (
            132781,
            "focused",
            "Сравни валовый доход и чистый доход. В письмо разницы больше ста рублей.",
            json!({"fields":[0,2],"query":LIMIT,"draft":true,"confirmed":false,"forms":true}),
        ),
        24 => (
            432588,
            "focused",
            "Сравни новые расходы и старые расходы, в письмо разницы больше ста рублей.",
            json!({"fields":[2,0],"query":LIMIT,"draft":true,"confirmed":false,"forms":true}),
        ),
        25 => (
            432585,
            "neutral",
            "Проверь расходы новые и доход валовый.",
            json!({"query":"Сверь расходы новые и доход валовый","confirmed":false}),
        ),
        _ => unreachable!(),
    };
    assert_eq!(payload["identity"], IDENTITY);
    assert_eq!(payload["mode"], mode);
    assert_eq!(payload["seed"], seed);
    assert_eq!(payload["text"], text);
    assert_eq!(payload["expected"], expected);
    payload
}

#[test]
#[ignore = "Только собственная проверочная папка и SHIRO_PAIR_TRANSFER=1"]
fn office_pair_transfer_runtime() {
    if std::env::var("SHIRO_PAIR_TRANSFER").as_deref() != Ok("1") {
        return;
    }
    for name in ["SHIRO_LAB_PLAYBACK", "SHIRO_OFFICE_VOICE"] {
        assert_eq!(std::env::var(name).as_deref(), Ok("1"));
    }
    let scene = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-transfer");
    assert_eq!(fs::read_dir(&scene).unwrap().count(), 11);
    for n in 23..=25 {
        target(n, &scene);
    }
    let source = scene.join(NAMES[1]);
    let original = NAMES.map(|name| fs::read(scene.join(name)).unwrap());
    let pair = scene.join("Сверка Shiro");
    let output = scene.join("Сверка Shiro 01");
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
    lab.settle("ambiguous");
    text_rect(
        &lab.out,
        "Не удалось однозначно подобрать поля. Выбери их вручную.",
    );
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    plan::wait(&mut lab, |app| app.state.ready);
    let (_, first) = plan::wave::listen(&mut lab, 23, None, "income.json");
    lab.view("income");
    text_rect(&lab.out, REVERSED);
    subset::approve(
        &mut lab,
        "approved_income",
        ["Доход чистый ₽", "Доход валовый ₽"],
    );
    lab.lower("Сравнить строки");
    lab.click("Сравнить строки");
    lab.settle("none");
    lab.lower("По условию — 0");
    lab.lower(CHECK);
    lab.click(CHECK);
    lab.view("decline");
    text_rect(&lab.out, "Несохранённое сопоставление закроется.");
    lab.click("Оставить сравнение");
    lab.view("returned");
    assert!(!pair.exists() && !output.exists() && lab.app.work.sheet.preview.is_none());
    lab.click("Очистить");
    lab.view("cleared");
    assert!(lab.app.work.sheet.condition_review().is_none());
    let (_, second) = plan::wave::listen(&mut lab, 24, Some(first), "cost.json");
    lab.view("cost");
    text_rect(&lab.out, REVERSED);
    subset::approve(
        &mut lab,
        "approved_cost",
        ["Расходы старые ₽", "Расходы новые ₽"],
    );
    lab.lower("Сравнить строки");
    lab.click("Сравнить строки");
    lab.settle("compared");
    lab.lower("По условию — 2");
    lab.lower("−100,01");
    text_rect(&lab.out, "100,01");
    assert!(!pair.exists() && !output.exists());
    lab.click("Сохранить сопоставление");
    lab.settle("match");
    text_rect(&lab.out, "Черновик письма");
    text_rect(&lab.out, "Получателя нет");
    assert_eq!(fs::read_dir(&pair).unwrap().count(), 1);
    lab.lower("Сохранить черновик EML");
    lab.click("Сохранить черновик EML");
    lab.settle("letter");
    text_rect(&lab.out, "Книга и черновик проверены");
    assert_eq!(fs::read_dir(&pair).unwrap().count(), 2);
    lab.lower(CHECK);
    lab.click(CHECK);
    lab.view("reason");
    text_rect(&lab.out, "Расходы новые ₽");
    text_rect(&lab.out, "Разница 0,51");
    lab.click("Открыть копию для проверки");
    lab.settle("again");
    let plan = lab
        .app
        .work
        .sheet
        .preview
        .as_ref()
        .expect("Нет второй выгрузки");
    assert!(plan.selected.is_empty() && plan.source.direct_mode() == Some(true));
    assert!(plan.source.path() == source && plan.view.sheet == 0 && !output.exists());
    assert_eq!(lab.pages, 0);
    let (_, third) = plan::wave::listen(&mut lab, 25, Some(second), "column.json");
    drop(third);
    lab.app.state.mic = false;
    lab.app.state.input_ready = false;
    lab.view("column");
    lab.click("Выбрать по окну");
    lab.settle("selection");
    let mut ids = lab
        .app
        .work
        .sheet
        .preview
        .as_ref()
        .unwrap()
        .selected
        .clone();
    ids.sort_unstable();
    assert_eq!(ids, [0, 2]);
    assert!(!output.exists() && lab.pages >= 2);
    outbox::publish(lab, source, true, original[1].clone());
    assert_eq!(
        original,
        NAMES.map(|name| fs::read(scene.join(name)).unwrap())
    );
}
