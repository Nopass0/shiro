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

fn next_batch(lab: &mut Lab, names: [&str; 2], stage: &str) {
    lab.log("pair", json!(names));
    lab.tick_files(vec![], names.map(|p| lab.scene.join(p)).into(), None);
    lab.settle(stage);
}

#[test]
#[ignore = "Три смены в двух системах учёта с ручным подтверждением их общей задачи."]
fn office_pair_variants_runtime() {
    if std::env::var("SHIRO_PAIR_VARIANTS").as_deref() != Ok("1") {
        return;
    }
    let folder = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-variants");
    assert!(!folder.join("route.json").exists());
    let first = ["Кассы.csv", "Банк.xlsx"];
    let second = ["Терминалы.csv", "Ведомость.xlsx"];
    let invalid = ["Смена.csv", "Валюта.xlsx"];
    let disputed = ["Сводный.csv", "Два счёта.xlsx"];
    let mixed = ["Смена.csv", "Проверено.xlsx"];
    let result = folder.join("Сверка Shiro");
    let originals: Vec<_> = [first, second, invalid, disputed, mixed]
        .into_iter()
        .flatten()
        .map(|n| (folder.join(n), std::fs::read(folder.join(n)).unwrap()))
        .collect();
    let mut lab = Lab::new(folder);
    lab.size = [892, 832];
    lab.view("overview");
    lab.click("Сравнить два файла");
    lab.view("pair");
    next_batch(&mut lab, first, "day1");
    choose(&mut lab, "Сдано в банк ₽", "bank");
    choose(&mut lab, "Выручка по смене ₽", "turnover");
    lab.click("Сравнить строки");
    lab.settle("first");
    lab.lower("Запомнить выбор");
    lab.view("learn1");
    lab.click("Запомнить выбор");
    lab.view("learned1");
    text_rect(
        &lab.out,
        "Запомнила выбор до выхода из сравнения. Перетащи две новые копии.",
    );
    assert!(!result.exists());
    next_batch(&mut lab, second, "day2");
    text_rect(
        &lab.out,
        "Не переношу прошлый выбор. Проверь единицы и подбери поля в этой паре.",
    );
    choose(&mut lab, "Принял банк ₽", "received");
    choose(&mut lab, "Итог сменного отчёта ₽", "summary");
    lab.click("Сравнить строки");
    lab.settle("second");
    lab.lower("Запомнить второй вариант");
    lab.view("learn2");
    lab.click("Запомнить второй вариант");
    lab.view("learned2");
    text_rect(
        &lab.out,
        "Запомнила второй вариант. Оба действуют до выхода из сравнения.",
    );
    text_rect(&lab.out, "Два примера");
    assert!(!result.exists());
    next_batch(&mut lab, first, "retained");
    text_rect(&lab.out, "По прошлому выбору");
    next_batch(&mut lab, disputed, "conflict");
    text_rect(&lab.out, "Примеры предлагают разные поля. Выбери вручную.");
    next_batch(&mut lab, invalid, "currency");
    text_rect(
        &lab.out,
        "Не переношу прошлый выбор. Проверь единицы и подбери поля в этой паре.",
    );
    assert!(!result.exists());
    next_batch(&mut lab, mixed, "proposed");
    text_rect(&lab.out, "Поля из двух примеров. Это одна и та же сверка?");
    lab.click("Да, выбрать эти поля");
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
    for (path, original) in originals {
        assert_eq!(std::fs::read(path).unwrap(), original);
    }
    lab.log(
        "verified",
        json!({"originals_unchanged":true,"folder_files":1,"sent":false}),
    );
}
