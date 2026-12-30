//! Поправка сама по себе не даёт разрешения на открытие. Здесь два
//! повтора исходного cl15. Первое предположение отклонено, второе принято.
use super::*;

#[test]
#[ignore = "SHIRO_OFFICE_REPAIR=1, локальная запись с известной ошибкой"]
fn office_repair_runtime() {
    if std::env::var("SHIRO_OFFICE_REPAIR").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    let scene = staging().join("office-repair");
    assert!(!scene.join("route.json").exists());
    assert_eq!(
        fs::read(scene.join("fixture")).unwrap(),
        b"shiro-word-fix-01"
    );
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(&mut lab, |a| a.state.ready);
    let folder = lab.scene.join("Материалы");
    let dest = folder.join("Сверка Shiro 01");
    assert!(folder.is_dir() && !folder.is_symlink() && !dest.exists());
    lab.tick(vec![], Some(folder.clone()), None);
    lab.settle("listing");
    let mut worker = None;
    for i in 0..2 {
        let (heard, audio) = listen(&mut lab, 11, worker.take(), &format!("voice-{i}.json"));
        worker = Some(audio);
        assert_eq!(heard, "письмо база свель оплату и сумму");
        lab.view("offer");
        text_rect(&lab.out, "Возможно, «сверь» вместо «свель»?");
        verify_absent(&lab, "Открыть и сверить по окну");
        verify_absent(&lab, "Открыть выбранный файл");
        assert_eq!(lab.pages, 0);
        assert!(!dest.exists() && lab.app.work.sheet.preview.is_none());
        if i == 0 {
            lab.click("Отклонить");
            lab.view("refused");
            verify_absent(&lab, "Принять поправку");
            verify_absent(&lab, "Открыть и сверить по окну");
            assert!(lab.app.work.sheet.title_review().is_none());
        }
    }
    lab.click("Принять поправку");
    lab.view("review");
    assert_eq!(
        lab.app.work.sheet.title_review(),
        Some(json!(["База.eml", "Сверь оплату и сумму"]))
    );
    text_rect(&lab.out, "Файл «База.eml»");
    verify_absent(&lab, "Принять поправку");
    assert!(lab.app.work.sheet.preview.is_none() && lab.pages == 0 && !dest.exists());
    lab.app.state.mic = false;
    lab.app.state.input_ready = false;
    drop(worker);
    lab.click("Открыть и сверить по окну");
    lab.settle("selection");
    let view = lab.app.work.sheet.preview.as_ref().expect("Нет книги");
    assert!(view.source.from_folder() && !view.only_differences);
    assert_eq!(view.selected, vec![1, 3]);
    assert!(lab.pages >= 2 && !dest.exists());
    lab.lower("Сохранить новый XLSX");
    lab.click("Сохранить новый XLSX");
    lab.settle("saved");
    assert!(dest.join("Сверка.xlsx").is_file());
    assert_eq!(fs::read_dir(&dest).unwrap().count(), 1);
    assert!(lab.app.state.current.is_empty() && lab.app.state.lines.is_empty());
    lab.log(
        "complete",
        json!({"opened":1,"accepted":1,"refused":1,"recipients":0,"ocr":lab.pages}),
    );
}
