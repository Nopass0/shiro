//! Только явно сгенерированные тестовые выгрузки. Голос заполняет условие,
//! а тест подтверждает запрос и отдельно каждую запись файла.
use super::*;
use crate::bridge::Worker;
use serde_json::Value;

const NAMES: [&str; 2] = ["Начисления.csv", "Возвраты.xlsx"];
const LIMIT: &str = "Модуль разницы больше 100,00 ₽";
const IDENTITY: &str = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5";

pub(super) fn target(index: usize, scene: &Path) -> Value {
    let (folder, marker) = if index > 20 {
        ("office-forms", "shiro-office-forms-01")
    } else if index > 18 {
        ("office-intent", "shiro-office-intent-01")
    } else {
        ("office-condition", "shiro-office-condition-01")
    };
    assert_eq!(scene.file_name().unwrap(), folder);
    assert_eq!(fs::read(scene.join("fixture")).unwrap(), marker.as_bytes());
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
        19 => (
            681220,
            "focused",
            "Сравни цену и тариф. В письмо разницы больше ста рублей.",
            LIMIT,
        ),
        20 => (
            650802,
            "focused",
            "Сравни выручку с поступлениями. В письмо разницы больше ста рублей.",
            LIMIT,
        ),
        21 => (
            630019,
            "focused",
            "Сравни цены с тарифами. В письмо разницы больше ста рублей.",
            LIMIT,
        ),
        22 => (
            630018,
            "neutral",
            "Сравни расходы и выплаты. В письмо разницы больше ста рублей.",
            LIMIT,
        ),
        _ => unreachable!(),
    };
    assert_eq!(payload["identity"], IDENTITY);
    assert_eq!(payload["mode"], mode);
    assert_eq!(payload["seed"], seed);
    assert_eq!(payload["text"], text);
    let mut expected = json!({"query":label,"draft":true,"confirmed":false});
    if index > 18 {
        expected["fields"] = if index % 2 == 1 {
            json!([0, 2])
        } else {
            json!([2, 0])
        };
        if index > 20 {
            expected["forms"] = json!(true);
        }
    }
    assert_eq!(payload["expected"], expected);
    payload
}

#[test]
#[ignore = "Только учебные данные и тестовый WAV под флагом SHIRO_PAIR_CONDITION=1"]
fn office_pair_condition_runtime() {
    if std::env::var("SHIRO_PAIR_CONDITION").as_deref() != Ok("1") {
        return;
    }
    runtime([17, 18]);
}

#[test]
#[ignore = "Две синтетические пары показателей и T-One под флагом SHIRO_PAIR_INTENT=1"]
fn office_pair_intent_runtime() {
    if std::env::var("SHIRO_PAIR_INTENT").as_deref() == Ok("1") {
        runtime([19, 20]);
    }
}

#[test]
#[ignore = "Новый учебный синтез с парой словоформ, SHIRO_PAIR_FORMS=1"]
fn office_pair_forms_runtime() {
    if std::env::var("SHIRO_PAIR_FORMS").as_deref() == Ok("1") {
        runtime([21, 22]);
    }
}

fn runtime(indices: [usize; 2]) {
    let named = indices[0] >= 19;
    let forms = indices[0] >= 21;
    for name in ["SHIRO_LAB_PLAYBACK", "SHIRO_OFFICE_VOICE"] {
        assert_eq!(std::env::var(name).as_deref(), Ok("1"));
    }
    let scene = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join(if forms {
            "office-forms"
        } else if named {
            "office-intent"
        } else {
            "office-condition"
        });
    assert_eq!(fs::read_dir(&scene).unwrap().count(), 8);
    for n in indices {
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
    if named {
        lab.settle("ambiguous");
        text_rect(
            &lab.out,
            "Не удалось однозначно подобрать поля. Выбери их вручную.",
        );
    } else {
        lab.settle("chosen");
        for field in ["Талон", "Начислено ₽", "Метка", "После сверки, ₽"]
        {
            text_rect(&lab.out, field);
        }
    }
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    plan::wait(&mut lab, |app| app.state.ready);
    let label = if named { "price" } else { "duplicate" };
    let (_, first) = plan::wave::listen(&mut lab, indices[0], None, &format!("{label}.json"));
    lab.view(label);
    if forms {
        text_rect(&lab.out, "Похожие названия. Проверь оба показателя");
    }
    if named {
        approve(&mut lab, "approved_price", ["Цена ₽", "Тариф ₽"]);
    }
    assert!(!folder.exists());
    lab.lower("Сравнить строки");
    lab.click("Сравнить строки");
    lab.settle("none");
    lab.lower("По условию — 0");
    assert!(!folder.exists());
    lab.click("Очистить");
    lab.view("cleared");
    assert!(lab.app.work.sheet.condition_review().is_none());
    let (_, second) = plan::wave::listen(&mut lab, indices[1], Some(first), "amount.json");
    drop(second);
    lab.view("amount");
    if forms {
        text_rect(&lab.out, "Похожие названия. Проверь оба показателя");
    }
    if named {
        let names = if forms {
            ["Расход ₽", "Выплата ₽"]
        } else {
            ["Выручка ₽", "Поступления ₽"]
        };
        approve(&mut lab, "approved_amount", names);
    }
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

pub(super) fn approve(lab: &mut Lab, stage: &str, headings: [&str; 2]) {
    lab.lower("Выбрать показатели");
    lab.click("Выбрать показатели");
    lab.view(stage);
    for key in ["Номер заказа", "Код заказа"].into_iter().chain(headings) {
        text_rect(&lab.out, key);
    }
    assert!(lab.app.work.sheet.condition_review().is_none());
    assert!(!lab.app.work.sheet.active());
    assert!(!lab.scene.join("Сверка Shiro").exists());
}
