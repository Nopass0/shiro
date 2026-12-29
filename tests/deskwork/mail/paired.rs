//! Сценарий реальных виджетов для двух вымышленных копий. Нажатия кнопок
//! подтверждения делает драйвер, выбор столбцов предлагает приложение.
use super::*;

const FIRST: &str = "Учёт операций.csv";
const SECOND: &str = "Регистрация.xlsx";

fn offer(lab: &mut Lab, name: &str, stage: &str) {
    let path = lab.scene.join(name);
    lab.log("drop", json!(name));
    lab.tick(vec![], Some(path), None);
    lab.settle(stage);
}
fn run_case(mut lab: Lab, profile: &str) {
    let original = [FIRST, SECOND].map(|s| fs::read(lab.scene.join(s)).unwrap());
    let folder = lab.scene.join("Сверка Shiro");
    assert!(!folder.exists());
    lab.view("overview");
    lab.click("Сравнить два файла");
    lab.view("open");
    offer(&mut lab, FIRST, "account");
    if profile != "choices" {
        lab.click("Авто");
        lab.view("delimiters");
        lab.click("Точка с запятой");
        lab.settle("parsed");
    }
    offer(&mut lab, SECOND, "ledger");
    if profile == "blocked" {
        text_rect(
            &lab.out,
            "Единицы измерения различаются. Укажи сопоставимые столбцы.",
        );
        assert!(!folder.exists());
    } else {
        if profile == "choices" {
            lab.click("Обложка");
            lab.view("tabs");
            lab.click("Выдачи");
            lab.settle("table");
            lab.click("Проверил единицы измерения. Оба столбца используют одинаковый масштаб.");
            lab.view("accepted");
        }
        lab.click("Сравнить строки");
        lab.settle("comparison");
        assert!(!folder.exists());
        lab.click("Сохранить сопоставление");
        lab.settle("created");
        text_rect(&lab.out, "Новая книга проверена");
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        assert!(folder.join("Сопоставление 01.xlsx").is_file());
        if profile != "clean" {
            lab.click("Подготовить письмо");
            lab.view("draft");
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
            lab.click("Сохранить черновик EML");
            lab.settle("written");
            text_rect(&lab.out, "Книга и черновик проверены");
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);
            assert!(folder.join("Черновик сверки 01.eml").is_file());
        } else {
            text_rect(
                &lab.out,
                "Расхождений нет. Письмо с итогами проверки не требуется.",
            );
        }
    }
    assert_eq!(
        original,
        [FIRST, SECOND].map(|s| fs::read(lab.scene.join(s)).unwrap())
    );
    lab.log(
        "verified",
        json!({"originals_unchanged":true,"profile":profile}),
    );
}

#[test]
#[ignore = "Только для подготовленных вымышленных копий, SHIRO_PAIR_LAB=1."]
fn office_pair_workflow() {
    if std::env::var("SHIRO_PAIR_LAB").as_deref() != Ok("1") {
        return;
    }
    let parent = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-pair");
    for profile in ["balanced", "duplicates", "clean", "choices", "blocked"] {
        let out = parent.join(profile);
        assert!(!out.join("route.json").exists());
        assert_eq!(fs::read_dir(&out).unwrap().count(), 2);
        run_case(Lab::new(out), profile);
    }
}
