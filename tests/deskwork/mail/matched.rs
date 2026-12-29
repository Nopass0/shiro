//! Драйвер подтверждает запрос на подбор. Поля он не выбирает.
//! Сверяем показанное предложение, входные документы и результат.
use super::*;

const FIRST: &str = "Приёмка.csv";
const SECOND: &str = "Контроль.xlsx";
const CONFIRM: &str = "Проверил единицы измерения. Оба столбца используют одинаковый масштаб.";

#[test]
#[ignore = "Только подготовленные примеры, SHIRO_MATCH_LAB=1."]
fn office_match_workflow() {
    if std::env::var("SHIRO_MATCH_LAB").as_deref() != Ok("1") {
        return;
    }
    let parent = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-match");
    for case in ["reordered", "ambiguous"] {
        let dir = parent.join(case);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        let original = [FIRST, SECOND].map(|s| fs::read(dir.join(s)).unwrap());
        let mut lab = Lab::new(dir.clone());
        let folder = dir.join("Сверка Shiro");
        lab.view("overview");
        lab.click("Сравнить два файла");
        lab.view("open");
        for (file, stage) in [(FIRST, "first"), (SECOND, "second")] {
            lab.log("drop", json!(file));
            lab.tick(vec![], Some(dir.join(file)), None);
            lab.settle(stage);
        }
        lab.click("Подобрать по данным");
        lab.settle("chosen");
        assert!(!folder.exists());
        if case == "ambiguous" {
            text_rect(
                &lab.out,
                "Не удалось однозначно подобрать поля. Выбери их вручную.",
            );
        } else {
            text_rect(&lab.out, "Подсказка модели");
            for label in ["Пломба", "Пакет", "Приход", "По факту"] {
                text_rect(&lab.out, label);
            }
            lab.click(CONFIRM);
            lab.view("approved");
            lab.click("Сравнить строки");
            lab.settle("compared");
            text_rect(&lab.out, "−18,00");
            assert!(!folder.exists());
            lab.click("Сохранить сопоставление");
            lab.settle("book");
            text_rect(&lab.out, "Новая книга проверена");
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
            lab.click("Подготовить письмо");
            lab.view("preview");
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
            lab.click("Сохранить черновик EML");
            lab.settle("complete");
            text_rect(&lab.out, "Книга и черновик проверены");
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);
        }
        assert_eq!(
            original,
            [FIRST, SECOND].map(|s| fs::read(dir.join(s)).unwrap())
        );
        lab.log("checked", json!({"originals_unchanged":true,"case":case}));
    }
}
