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
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    let scene = staging().join("office-conditional");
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
            lab.lower("Сохранить черновик EML");
            lab.click("Сохранить черновик EML");
            lab.settle("draft");
            assert!(draft.is_file() && lab.app.work.sheet.written.is_some());
        } else {
            verify_absent(&lab, "Сохранить черновик EML");
            verify_absent(&lab, "Подготовить письмо");
            assert!(!draft.exists());
        }
        assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
        lab.log("complete", json!({"index":i,"draft":draft.exists()}));
    }
    drop(worker);
}
