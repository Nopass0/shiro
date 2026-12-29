//! Независимое чтение второй ведомости со столбцами в другом порядке.
use super::*;

const FIRST: &str =
    "Филиал;Заказов;Объём;Сумма, ₽\nТверь;2;5;21\nВладимир;3;9;100\nИтого;5;14;121\n";
const SECOND: &str = "Филиал;Объём;Сумма, ₽;Заказов\nЗлатоуст;6;42;14\nКурск;8;30;6\nТверь;12;53;11\nИтого;26;125;31\n";
const BLOCK: &str =
    "Филиал;Объём;Сумма, ₽;Заказов\nИваново;6;45;12\nОрёл;18;30;8\nИтого;29;75;20\n";
const SOURCE_A: &str = "Реестр А.csv";
const SOURCE_B: &str = "Реестр Б.csv";
const SOURCE_C: &str = "Реестр В.csv";
const INCLUDE: &str = "Предложить эту правку в следующей таблице";
const CHOOSE: &str = "Сверь заказы, объём и сумму";
const AGAIN: &str = "Проверь заказы, объём и сумму";

impl Lab {
    fn sheet_drop(&mut self, source: &str, stage: &str) {
        self.log("drop", json!(source));
        self.tick(vec![], Some(self.scene.join(source)), None);
        self.settle(stage);
        if self.app.work.sheet.retry.is_some() {
            self.click("Авто");
            self.view("options");
            self.click("Точка с запятой");
            self.settle("loaded");
        }
        let plan = self.app.work.sheet.preview.as_ref().unwrap();
        assert!(plan.selected.is_empty());
        assert_eq!(plan.view.columns.len(), 3);
        assert_eq!(plan.source.path(), self.scene.join(source));
    }
    fn sheet_select(&mut self, query: &str, stage: &str) {
        let before = self.pages;
        let destination = self
            .app
            .work
            .sheet
            .preview
            .as_ref()
            .unwrap()
            .source
            .output();
        let opened = fs::read(&destination).ok();
        self.click("Сверь заказы и сумму без объёма");
        self.log("prompt", json!(query));
        self.tick(vec![Event::Text(query.into())], None, None);
        self.view("prompt");
        self.click("Выбрать по окну");
        self.settle(stage);
        let task = self.app.work.sheet.preview.as_ref().unwrap();
        assert_eq!(task.selected, vec![1, 2, 3]);
        assert_eq!(self.pages, before + 2);
        assert_eq!(task.source.output(), destination);
        assert_eq!(fs::read(destination).ok(), opened);
    }
    fn sheet_teach(&mut self) {
        self.sheet_drop(SOURCE_A, "first");
        self.sheet_select(CHOOSE, "read");
        self.click("Объём");
        self.view("corrected");
        let task = self.app.work.sheet.preview.as_ref().unwrap();
        assert_eq!(task.selected, vec![1, 3]);
        self.click("Обучить на правке");
        self.view("learned");
        self.click(INCLUDE);
        self.view("confirmed");
    }
    fn sheet_sequence(&mut self) {
        self.view("start");
        self.sheet_teach();
        self.click("Сохранить новый XLSX");
        self.settle("saved_first");
        assert!(self.app.work.sheet.saved.is_some() && self.app.work.sheet.transfer.is_some());
        self.sheet_drop(SOURCE_B, "second");
        self.sheet_select(AGAIN, "suggested");
        let task = self.app.work.sheet.preview.as_ref().unwrap();
        assert_eq!(task.view.columns[0].name, "Объём");
        assert_eq!(task.view.columns[0].state, "Совпало");
        assert_eq!(task.view.row_count, 3);
        let destination = task.source.output();
        text_rect(&self.out, "Применить правку");
        self.click("Применить правку");
        self.view("accepted");
        let task = self.app.work.sheet.preview.as_ref().unwrap();
        assert_eq!(task.selected, vec![2, 3]);
        assert!(!destination.exists());
        self.click("Сохранить новый XLSX");
        self.settle("saved");
        assert!(self.app.work.sheet.saved.is_some() && self.app.work.sheet.transfer.is_none());
        self.click("Подготовить письмо");
        self.view("draft");
        let report = self.app.work.sheet.saved.as_ref().unwrap();
        let body = &report.letter.body;
        assert!(body.contains("Заказов") && body.contains("Сумма") && !body.contains("Объём"));
        self.click("Сохранить черновик EML");
        self.settle("finished");
        assert!(self.app.work.sheet.written.is_some());
        self.log("checked", json!({"selected":[2,3],"excluded":1}));
        self.sheet_teach();
        self.sheet_drop(SOURCE_C, "third");
        self.sheet_select(AGAIN, "refused");
        let task = self.app.work.sheet.preview.as_ref().unwrap();
        assert_eq!(task.view.columns[0].state, "Расхождение");
        text_rect(&self.out, "Перенос отменён. Проверь отметки этой таблицы.");
        self.log("blocked", json!({"selected":[1,2,3],"disputed":1}));
        assert_eq!(self.pages, 8);
        for (name, data) in [(SOURCE_A, FIRST), (SOURCE_B, SECOND), (SOURCE_C, BLOCK)] {
            assert_eq!(fs::read(self.scene.join(name)).unwrap(), data.as_bytes());
        }
    }
}

#[test]
#[ignore = "Нужен встроенный OCR и пустая папка лаборатории."]
fn office_corrected_copy_route() {
    // Общая серия с фильтром sheet также запускает ignored-тесты без окон.
    if std::env::var("SHIRO_SHEET_TRANSFER_LAB").as_deref() != Ok("1") {
        return;
    }
    let out = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-transfer");
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::create_dir(&out).unwrap();
    for (name, data) in [(SOURCE_A, FIRST), (SOURCE_B, SECOND), (SOURCE_C, BLOCK)] {
        fs::write(out.join(name), data).unwrap();
    }
    let mut lab = Lab::new(out);
    lab.sheet_sequence();
}
