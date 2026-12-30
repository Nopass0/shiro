//! В этом сценарии ввод стенда ограничен согласием на фиктивный каталог,
//! передачей cl15 и подтверждениями. Не вводит имя или названия колонок.
use super::*;

const CASES: [(&str, &str, usize); 4] = [
    ("Май", "", 0),
    ("Май", "Смена.csv", 3),
    ("Июнь", "Склад.xlsx", 1),
    ("Июль", "Смена.eml", 2),
];

#[test]
#[ignore = "Только подготовленные папки, SHIRO_FOLDER_SPOKEN=1 и синтез cl15"]
fn office_streamed_folder() {
    if std::env::var("SHIRO_FOLDER_SPOKEN").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    let scene = staging().join("office-catalog");
    assert!(!scene.join("route.json").exists());
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-folder-voice-01"
    );
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(&mut lab, |a| a.state.ready);
    let mut worker = None;
    for (i, (title, file, column)) in CASES.into_iter().enumerate() {
        let path = lab.scene.join(title);
        let dest = path.join("Сверка Shiro 01");
        let undo = path.join("Отменено Shiro 01");
        assert!(path.is_dir() && !dest.exists() && !undo.exists());
        if i != 1 {
            lab.log("drop", json!({"fixture":title}));
            lab.tick(vec![], Some(path.clone()), None);
            lab.settle("listing");
        }
        assert!(lab.app.work.sheet.preview.is_none());
        let pages = lab.pages;
        let filename = format!("dictation-{i}.json");
        let (_, audio) = listen(&mut lab, i + 5, worker.take(), &filename);
        worker = Some(audio);
        lab.view(if i == 0 { "unavailable" } else { "review" });
        assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
        assert!(lab.app.work.sheet.preview.is_none() && !lab.app.work.in_progress());
        assert!(lab.pages == pages && !dest.exists() && !undo.exists());
        lab.log(
            "reviewed",
            json!({"index":i,"opened":false,"field_screens":0,"matched":i!=0}),
        );
        if i == 0 {
            text_rect(
                &lab.out,
                "Такого файла нет или названия совпадают. Выбери в списке.",
            );
            verify_absent(&lab, "Открыть и сверить по окну");
            continue;
        }
        text_rect(&lab.out, &format!("Файл «{file}»"));
        lab.click("Открыть и сверить по окну");
        lab.settle("opened");
        if lab.app.work.sheet.retry.is_some() {
            lab.click("Авто");
            lab.view("options");
            lab.click("Точка с запятой");
            lab.settle("parsed");
        }
        let view = lab.app.work.sheet.preview.as_ref().expect("Нет таблицы");
        assert!(view.source.from_folder() && lab.pages >= pages + 2);
        assert_eq!(
            view.selected,
            vec![column],
            "Не совпал визуальный выбор поля"
        );
        assert!(!view.only_differences);
        assert!(!dest.exists() && !undo.exists());
        lab.log(
            "verified",
            json!({"index":i,"reads":lab.pages-pages,"selected":column}),
        );
        lab.lower("Сохранить новый XLSX");
        lab.click("Сохранить новый XLSX");
        lab.settle("saved");
        text_rect(&lab.out, "Отменить сохранение");
        assert!(dest.join("Сверка.xlsx").is_file());
        if i == 1 {
            lab.click("Подготовить письмо");
            lab.view("letter");
            lab.lower("Сохранить черновик EML");
            lab.click("Сохранить черновик EML");
            lab.settle("draft");
            assert!(lab.app.work.sheet.written.is_some());
        }
        if i != 2 {
            let bytes = fs::read(dest.join("Сверка.xlsx")).unwrap();
            lab.click("Отменить сохранение");
            lab.view("confirm");
            assert!(dest.is_dir() && !undo.exists());
            lab.click("Подтвердить перенос");
            lab.settle("rollback");
            assert!(!dest.exists() && undo.is_dir());
            assert_eq!(fs::read(undo.join("Сверка.xlsx")).unwrap(), bytes);
        }
        lab.log("complete", json!({"index":i,"archived":i!=2,"draft":i==1}));
        assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
    }
    drop(worker);
}
