//! Только файлы синтетического стенда в отдельно созданной папке.
//! Выбор файла и разрешение записи даёт тест. Отметки выбирает OCR.
use super::*;
const CASES: [(&str, &str, &str, &[usize]); 3] = [
    (
        "csv",
        "Смена.csv",
        "Только расхождения по поставкам и выручке",
        &[1, 3],
    ),
    ("xlsx", "Склад.xlsx", "Итоги ₽ не меньше 750,50", &[1, 3]),
    ("eml", "Отчёт.eml", "Сверь возвраты", &[2]),
];

fn source_path() -> PathBuf {
    let parent = if cfg!(windows) {
        std::env::current_dir().unwrap().join("staging")
    } else {
        std::env::temp_dir()
    };
    parent.join("office-folder")
}

fn key_visible(out: &FullOutput, name: &str) -> bool {
    out.shapes.iter().any(|elem| match &elem.shape {
        egui::Shape::Text(t) if t.galley.text() == name => elem
            .clip_rect
            .contains_rect(t.galley.rect.translate(t.pos.to_vec2())),
        _ => false,
    })
}
impl Lab {
    pub(super) fn lower(&mut self, name: &str) {
        if key_visible(&self.out, name) {
            return;
        }
        let mut n = 0;
        while n < 9 && !key_visible(&self.out, name) {
            self.tick(
                vec![
                    Event::PointerMoved(Pos2::new(827., 705.)),
                    Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta: vec2(0., -168.),
                        modifiers: Modifiers::NONE,
                    },
                ],
                None,
                None,
            );
            for _ in 0..7 {
                self.tick(vec![], None, None);
            }
            n += 1;
        }
        self.log("scroll", json!({"pages":n}));
        self.view("review");
        text_rect(&self.out, name);
    }
    fn run_folder(&mut self, profile: &str, name: &str, query: &str, expected: &[usize]) {
        self.size = [892, 832];
        let target = self.scene.join("Документы");
        let original = fs::read(target.join(name)).unwrap();
        let normal = target.join("Сверка Shiro 01");
        let archive = target.join("Отменено Shiro 01");
        assert!(!normal.exists() && !archive.exists());
        self.view("start");
        text_rect(&self.out, "Из папки");
        self.log("drop", json!("synthetic directory"));
        self.tick(vec![], Some(target.clone()), None);
        self.settle("listing");
        assert!(self.app.work.sheet.preview.is_none());
        text_rect(&self.out, "Найдено 3 из 3");
        self.click("Поиск по имени или расширению");
        self.tick(vec![Event::Text(profile.into())], None, None);
        self.view("match");
        text_rect(&self.out, "Найдено 1 из 3");
        self.click(name);
        self.view("picked");
        self.click("Например, «Сверь выручку и возвраты»");
        self.tick(vec![Event::Text(query.into())], None, None);
        self.view("request");
        self.click("Открыть и сверить по окну");
        self.settle("selected");
        if self.app.work.sheet.retry.is_some() {
            self.click("Авто");
            self.view("separator");
            self.click("Точка с запятой");
            self.settle("parsed");
        }
        let check = self
            .app
            .work
            .sheet
            .preview
            .as_ref()
            .expect("Нет результата чтения");
        assert_eq!(check.selected, expected);
        assert!(check.source.from_folder() && self.pages >= 2);
        assert_eq!(check.only_differences, profile == "csv");
        assert!(!normal.exists() && !archive.exists());
        self.log("chosen", json!(expected));
        self.lower("Сохранить новый XLSX");
        self.click("Сохранить новый XLSX");
        self.settle("saved");
        text_rect(&self.out, "Отменить сохранение");
        let book = normal.join("Сверка.xlsx");
        let saved = fs::read(&book).unwrap();
        let mut mail = None;
        if profile == "csv" {
            self.click("Подготовить письмо");
            self.view("letter");
            self.lower("Сохранить черновик EML");
            self.click("Сохранить черновик EML");
            self.settle("draft");
            let path = normal.join("Черновик сверки 01.eml");
            assert!(self.app.work.sheet.written.is_some());
            mail = Some(fs::read(path).unwrap());
        }
        self.click("Отменить сохранение");
        self.view("confirm");
        assert!(normal.is_dir() && !archive.exists());
        self.click("Оставить как есть");
        self.view("kept");
        assert!(normal.is_dir() && !archive.exists());
        self.click("Отменить сохранение");
        self.view("ask");
        if profile == "eml" {
            fs::write(normal.join("Изменение.txt"), b"test only").unwrap();
        }
        self.click("Подтвердить перенос");
        self.settle("after");
        if profile == "eml" {
            assert!(self.app.work.sheet.status.contains("Состав"));
            assert!(normal.is_dir() && !archive.exists());
        } else {
            text_rect(&self.out, "Сохранение отменено");
            assert!(!normal.exists() && archive.is_dir());
            assert_eq!(fs::read(archive.join("Сверка.xlsx")).unwrap(), saved);
            self.click("Вернуть результат");
            self.view("again");
            self.click("Подтвердить перенос");
            self.settle("restored");
            text_rect(&self.out, "Результат восстановлен");
        }
        assert!(!archive.exists() && normal.is_dir());
        assert_eq!(fs::read(book).unwrap(), saved);
        if let Some(raw) = mail {
            assert_eq!(
                fs::read(normal.join("Черновик сверки 01.eml")).unwrap(),
                raw
            );
        }
        assert_eq!(fs::read(target.join(name)).unwrap(), original);
        self.log(
            "checked",
            json!({"input_unchanged":true,"refused":profile=="eml","draft":profile=="csv"}),
        );
    }
}

#[test]
#[ignore = "Только новые вымышленные материалы и SHIRO_FOLDER_LAB=1"]
fn office_folder_run() {
    if std::env::var("SHIRO_FOLDER_LAB").as_deref() != Ok("1") {
        return;
    }
    let folder = source_path();
    for (profile, name, query, ids) in CASES {
        let scene = folder.join(profile);
        assert!(scene.join("Документы").is_dir() && !scene.join("route.json").exists());
        assert_eq!(
            fs::read(scene.join("fixture")).unwrap(),
            b"shiro-generated-01"
        );
        let mut demo = Lab::new(scene);
        demo.run_folder(profile, name, query, ids);
    }
}
