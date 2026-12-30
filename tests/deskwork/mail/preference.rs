//! Два последовательных дня, подсказка после одного выбора. Win32 как в
//! сценарии письма. Контрольная книга сверяется отдельно вне процесса клиента.
use super::*;

fn offer(lab: &mut Lab, name: &str, stage: &str) {
    let source = lab.scene.join(name);
    lab.log("drop", json!(name));
    lab.tick(vec![], Some(source), None);
    lab.settle(stage);
}

fn offer_pair(lab: &mut Lab, name: &str, stage: &str) {
    let both = ["Второй день.csv", name];
    lab.log("pair", json!(both));
    lab.tick_files(vec![], both.map(|p| lab.scene.join(p)).into(), None);
    lab.settle(stage);
}

fn choose(lab: &mut Lab, replacement: &str, stage: &str) {
    lab.click("Выбрать…");
    lab.view(&format!("menu-{stage}"));
    lab.click(replacement);
    lab.view(stage);
}

#[test]
#[ignore = "Нужны учебные таблицы и подготовленный локальный Python."]
fn office_pair_preference_runtime() {
    if std::env::var("SHIRO_PAIR_PREFERENCE").as_deref() != Ok("1") {
        return;
    }
    let folder = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-preference");
    assert!(!folder.join("route.json").exists());
    let originals = [
        "Учёт.csv",
        "Подтверждение.xlsx",
        "Второй день.csv",
        "Зачисления.xlsx",
        "В другой валюте.xlsx",
    ]
    .map(|n| (folder.join(n), std::fs::read(folder.join(n)).unwrap()));
    let result = folder.join("Сверка Shiro");
    let mut lab = Lab::new(folder);
    lab.size = [892, 832];
    lab.view("overview");
    lab.click("Сравнить два файла");
    lab.view("pair");
    offer(&mut lab, "Учёт.csv", "left");
    offer(&mut lab, "Подтверждение.xlsx", "right");
    lab.click("Подобрать по данным");
    lab.settle("declined");
    text_rect(
        &lab.out,
        "Не удалось однозначно подобрать поля. Выбери их вручную.",
    );
    choose(&mut lab, "Поступило ₽", "receipt");
    choose(&mut lab, "Выручка магазина ₽", "revenue");
    lab.click("Сравнить строки");
    lab.settle("first");
    lab.lower("Запомнить выбор");
    lab.view("learning");
    lab.click("Запомнить выбор");
    lab.view("learned");
    text_rect(
        &lab.out,
        "Запомнила выбор до выхода из сравнения. Перетащи две новые копии.",
    );
    assert!(!result.exists());
    offer_pair(&mut lab, "В другой валюте.xlsx", "currency");
    text_rect(
        &lab.out,
        "Не переношу прошлый выбор. Проверь единицы и подбери поля в этой паре.",
    );
    assert!(!result.exists());
    offer_pair(&mut lab, "Зачисления.xlsx", "proposed");
    text_rect(&lab.out, "По прошлому выбору");
    lab.click("Применить выбор");
    lab.view("applied");
    text_rect(
        &lab.out,
        "Применён прошлый выбор. Сверь названия с примерами значений перед расчётом.",
    );
    assert!(!result.exists());
    lab.click("Сравнить строки");
    lab.settle("compared");
    assert!(!result.exists());
    lab.click("Сохранить сопоставление");
    lab.settle("saved");
    text_rect(&lab.out, "Новая книга проверена");
    assert_eq!(std::fs::read_dir(&result).unwrap().count(), 1);
    lab.click("Забыть выбор");
    lab.view("forgotten");
    text_rect(&lab.out, "Заголовки и настройки подсказки забыты.");
    lab.click("К сравнению");
    lab.view("again");
    assert_eq!(std::fs::read_dir(&result).unwrap().count(), 1);
    for (path, raw) in originals {
        assert_eq!(std::fs::read(path).unwrap(), raw);
    }
    lab.log(
        "verified",
        json!({"originals_unchanged":true,"folder_files":1,"sent":false}),
    );
}
