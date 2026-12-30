//! Одна запись и два каталога с разными итогами. Стенд выбирает только
//! каталог, передаёт аудио и подтверждает видимые кнопки. Черновик должен
//! появиться сам по двум сверенным числам и только в одном случае.
use super::*;
use crate::deskwork::sheet::vision;

#[test]
#[ignore = "SHIRO_OFFICE_CONDITIONAL=1, два созданных для проверки письма"]
fn office_conditional_review() {
    if std::env::var("SHIRO_OFFICE_CONDITIONAL").as_deref() != Ok("1") {
        return;
    }
    exercise(false);
}

#[test]
#[ignore = "SHIRO_OFFICE_STATEMENT=1, тот же звуковой тракт и отдельный браузер"]
fn office_statement_runtime() {
    if std::env::var("SHIRO_OFFICE_STATEMENT").as_deref() != Ok("1") {
        return;
    }
    exercise(true);
}

fn exercise(statement: bool) {
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    let scene = staging().join(if statement {
        "office-statement"
    } else {
        "office-conditional"
    });
    assert!(!scene.join("route.json").exists());
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-conditional-01"
    );
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(&mut lab, |a| a.state.ready);
    let mut worker = None;
    for (i, sub) in ["Первый", "Второй"].into_iter().enumerate() {
        let folder = lab.scene.join(sub);
        let destination = folder.join("Сверка Shiro 01");
        let book = destination.join("Сверка.xlsx");
        let draft = destination.join("Черновик сверки 01.eml");
        assert!(folder.is_dir() && !destination.exists());
        let previous = lab.pages;
        lab.log("drop", json!({"fixture":sub}));
        lab.tick(vec![], Some(folder.clone()), None);
        lab.settle("listing");
        let (spoken, audio) = listen(&mut lab, 9, worker.take(), &format!("voice-{i}.json"));
        worker = Some(audio);
        assert_eq!(
            spoken,
            "письмо восток проверь доход при разнице покажи черновик"
        );
        lab.view("review");
        text_rect(&lab.out, "Файл «Восток.eml»");
        assert_eq!(lab.pages, previous);
        assert!(!destination.exists() && lab.app.work.sheet.preview.is_none());
        assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
        lab.click("Открыть и сверить по окну");
        lab.settle("decision");
        let plan = lab.app.work.sheet.preview.as_ref().expect("Файл не открыт");
        assert_eq!(plan.selected, vec![1]);
        assert!(plan.source.from_folder() && plan.only_differences);
        assert!(lab.pages >= previous + 2 && !destination.exists());
        let next = lab.app.work.sheet.vision.next_step(plan);
        assert_eq!(
            next,
            if i == 0 {
                vision::Next::Show(1)
            } else {
                vision::Next::Same
            }
        );
        let delta = plan
            .view
            .columns
            .iter()
            .find(|c| c.index == 1)
            .unwrap()
            .delta
            .clone();
        lab.log(
            "decision",
            json!({"index":i,"reads":lab.pages-previous,
            "delta":delta,"show":next==vision::Next::Show(1),"written":false}),
        );
        lab.lower("Сохранить новый XLSX");
        lab.click("Сохранить новый XLSX");
        lab.settle("saved");
        let report = lab
            .app
            .work
            .sheet
            .saved
            .as_ref()
            .expect("Книга не сохранена");
        assert_eq!(report.preview, i == 0);
        assert!(report.only_differences && !report.details);
        assert!(book.is_file() && !draft.exists());
        lab.log("saved", json!({"index":i,"shown":i==0,"eml":false}));
        if i == 0 {
            if statement {
                word_and_browser(&mut lab, &destination);
            }
            lab.lower("Сохранить черновик EML");
            lab.click("Сохранить черновик EML");
            lab.settle("draft");
            assert!(draft.is_file() && lab.app.work.sheet.written.is_some());
            if statement {
                undo_and_restore(&mut lab, &folder, &destination);
            }
        } else {
            verify_absent(&lab, "Сохранить черновик EML");
            verify_absent(&lab, "Подготовить письмо");
            verify_absent(&lab, "Проверить отчёт Word");
            verify_absent(&lab, "Открыть в браузере");
            assert!(!draft.exists());
        }
        assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
        lab.log("complete", json!({"index":i,"draft":draft.exists()}));
    }
    drop(worker);
}

fn word_and_browser(lab: &mut Lab, dir: &Path) {
    let book = dir.join("Сверка.xlsx");
    let word = dir.join("Отчёт по сверке.docx");
    let mail = dir.join("Черновик сверки 01.eml");
    let before = fs::read(&book).unwrap();
    let previous = lab.app.work.sheet.saved.as_ref().unwrap().letter.clone();
    assert!(!word.exists());
    lab.click("Проверить отчёт Word");
    lab.settle("word");
    text_rect(&lab.out, "Доход, ₽");
    text_rect(&lab.out, "−5,00");
    verify_absent(lab, "Расход, ₽");
    verify_absent(lab, "Возвраты, ₽");
    verify_absent(lab, "Открыть в браузере");
    assert!(!word.exists() && !mail.exists());
    lab.click("Сохранить отчёт DOCX");
    lab.settle("docx");
    assert!(word.is_file() && !mail.exists());
    let doc = fs::read(&word).unwrap();
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.statement.capture.is_none() && report.book.undo().unwrap().has_statement());
    lab.click("Открыть в браузере");
    lab.settle("viewed");
    let report = lab.app.work.sheet.saved.as_mut().unwrap();
    let (version, png) = report.statement.capture.take().expect("Нет кадра браузера");
    let image = image::load_from_memory(&png).unwrap();
    assert_eq!((image.width(), image.height()), (1024, 700));
    fs::File::create_new(lab.scene.join("browser.png"))
        .unwrap()
        .write_all(&png)
        .unwrap();
    lab.log(
        "browser",
        json!({"version":version,"offline":true,"file":"browser.png"}),
    );
    assert!(!mail.exists());
    assert_eq!(fs::read(&book).unwrap(), before);
    assert_eq!(fs::read(&word).unwrap(), doc);
    lab.click("К письму и книге");
    lab.view("back");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.preview && report.letter == previous && !report.statement.visible());
}

fn undo_and_restore(lab: &mut Lab, folder: &Path, dir: &Path) {
    let items = [
        "Сверка.xlsx",
        "Отчёт по сверке.docx",
        "Черновик сверки 01.eml",
    ];
    let archive = folder.join("Отменено Shiro 01");
    let before = items.map(|name| fs::read(dir.join(name)).unwrap());
    let initial = fs::read(folder.join("Восток.eml")).unwrap();
    for (verb, step, target, missing) in [
        ("Отменить сохранение", "archived", archive.as_path(), dir),
        ("Вернуть результат", "restored", dir, archive.as_path()),
    ] {
        lab.click(verb);
        lab.view("ask");
        assert!(missing.is_dir() && !target.exists());
        lab.click("Подтвердить перенос");
        lab.settle(step);
        assert!(target.is_dir() && !missing.exists());
        assert_eq!(
            items.map(|name| fs::read(target.join(name)).unwrap()),
            before
        );
        assert_eq!(fs::read(folder.join("Восток.eml")).unwrap(), initial);
    }
}
