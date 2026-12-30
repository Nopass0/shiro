//! Второй голосовой сценарий. Сейчас нужен отчёт, а не письмо.
//! Пробуем сохранить при постороннем файле и после явного исправления.
//! Снимок браузера ограничен собственной страницей одноразового профиля.
use super::*;
use crate::deskwork::sheet::vision;

#[test]
#[ignore = "SHIRO_OFFICE_REPORT=1, только закрытый стенд с видимым окном браузера"]
fn office_report_runtime() {
    if std::env::var("SHIRO_OFFICE_REPORT").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    let scene = staging().join("office-report");
    assert!(!scene.join("route.json").exists());
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-folder-word-01"
    );
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(&mut lab, |a| a.state.ready);
    let mut worker = None;
    for (i, sub) in ["Март", "Апрель"].into_iter().enumerate() {
        let folder = lab.scene.join(sub);
        let source = folder.join("Весна.eml");
        let original = fs::read(&source).unwrap();
        let dest = folder.join("Сверка Shiro 01");
        let book = dest.join("Сверка.xlsx");
        let docx = dest.join("Отчёт по сверке.docx");
        assert!(!dest.exists() && !source.is_symlink() && !folder.is_symlink());
        let previous = lab.pages;
        lab.log("drop", json!({"fixture":sub}));
        lab.tick(vec![], Some(folder), None);
        lab.settle("listing");
        let (heard, audio) = listen(&mut lab, 10, worker.take(), &format!("voice-{i}.json"));
        worker = Some(audio);
        assert_eq!(
            heard,
            "письмо весна проверь расходы при разнице покажи отчет"
        );
        lab.view("review");
        text_rect(&lab.out, "Файл «Весна.eml»");
        assert_eq!(lab.pages, previous);
        assert!(!dest.exists() && lab.app.work.sheet.preview.is_none());
        lab.click("Открыть и сверить по окну");
        lab.settle("decision");
        let plan = lab
            .app
            .work
            .sheet
            .preview
            .as_ref()
            .expect("Книга не открыта");
        assert_eq!(plan.selected, vec![3]);
        assert!(plan.source.from_folder() && plan.only_differences);
        assert!(lab.pages >= previous + 2 && !dest.exists());
        let next = lab.app.work.sheet.vision.next_step(plan);
        assert_eq!(
            next,
            if i == 0 {
                vision::Next::Word(1)
            } else {
                vision::Next::Same
            }
        );
        let delta = plan
            .view
            .columns
            .iter()
            .find(|c| c.index == 3)
            .unwrap()
            .delta
            .clone();
        lab.log(
            "decision",
            json!({"index":i,"reads":lab.pages-previous,
            "delta":delta,"word":next==vision::Next::Word(1),"written":false}),
        );
        lab.lower("Сохранить новый XLSX");
        lab.click("Сохранить новый XLSX");
        lab.settle(if i == 0 { "word" } else { "saved" });
        let report = lab
            .app
            .work
            .sheet
            .saved
            .as_ref()
            .expect("Не сохранена книга");
        assert!(report.only_differences && !report.preview && !report.details);
        assert_eq!(report.statement.visible(), i == 0);
        assert!(book.is_file() && !docx.exists());
        verify_absent(&lab, "Сохранить черновик EML");
        verify_absent(&lab, "Открыть в браузере");
        lab.log(
            "saved",
            json!({"index":i,"word":i==0,"docx":false,"eml":false}),
        );
        if i == 0 {
            text_rect(&lab.out, "Расходы, ₽");
            text_rect(&lab.out, "−26,15");
            verify_absent(&lab, "Доход, ₽");
            verify_absent(&lab, "Заказы, шт");
            check_recovery(&mut lab, &dest, &book, &docx);
        } else {
            verify_absent(&lab, "Сохранить отчёт DOCX");
            verify_absent(&lab, "Проверить отчёт Word");
            verify_absent(&lab, "Подготовить письмо");
        }
        assert_eq!(
            fs::read_dir(&dest).unwrap().count(),
            if i == 0 { 2 } else { 1 }
        );
        assert_eq!(fs::read(&source).unwrap(), original);
        assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
        lab.log(
            "complete",
            json!({"index":i,"docx":docx.is_file(),"draft":false}),
        );
    }
    drop(worker);
}

fn check_recovery(lab: &mut Lab, dest: &Path, book: &Path, docx: &Path) {
    const TAG: &[u8] = b"shiro-report-guard-synthetic";
    let before = fs::read(book).unwrap();
    let extra = dest.join("Только тест.txt");
    assert!(!dest.is_symlink());
    fs::File::create_new(&extra)
        .unwrap()
        .write_all(TAG)
        .unwrap();
    lab.log("interference", json!({"added":true}));
    lab.click("Сохранить отчёт DOCX");
    lab.settle("blocked");
    assert!(lab
        .app
        .work
        .sheet
        .status
        .contains("Состав или файл изменён"));
    assert!(
        !docx.exists()
            && lab
                .app
                .work
                .sheet
                .saved
                .as_ref()
                .unwrap()
                .statement
                .visible()
    );
    assert_eq!(fs::read(book).unwrap(), before);
    assert!(!extra.is_symlink());
    assert_eq!(fs::read(&extra).unwrap(), TAG);
    // Вмешательство убирает сам стенд. Широ не удаляет посторонние файлы.
    fs::remove_file(&extra).unwrap();
    lab.log("interference", json!({"added":false}));
    lab.view("confirm");
    assert!(!docx.exists());
    lab.click("Сохранить отчёт DOCX");
    lab.settle("docx");
    assert!(docx.is_file() && lab.app.work.sheet.status.is_empty());
    let complete = fs::read(docx).unwrap();
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(report.statement.capture.is_none() && report.book.undo().unwrap().has_statement());
    lab.click("Открыть в браузере");
    lab.settle("viewed");
    let report = lab.app.work.sheet.saved.as_mut().unwrap();
    let (version, png) = report
        .statement
        .capture
        .take()
        .expect("Нет снимка локальной страницы");
    let image = image::load_from_memory(&png).unwrap();
    assert_eq!((image.width(), image.height()), (1024, 700));
    fs::File::create_new(lab.scene.join("browser.png"))
        .unwrap()
        .write_all(&png)
        .unwrap();
    lab.log(
        "browser",
        json!({"version":version,"offline":true,"file":"browser.png","visible":true}),
    );
    assert_eq!(fs::read(book).unwrap(), before);
    assert_eq!(fs::read(docx).unwrap(), complete);
    lab.click("К письму и книге");
    lab.view("back");
    let report = lab.app.work.sheet.saved.as_ref().unwrap();
    assert!(!report.preview && !report.statement.visible());
}
