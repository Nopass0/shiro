//! Запускается только в одноразовой среде Windows с тестовыми данными.
use super::*;

const OPEN: &str = "Сравнить в LibreOffice";
const STOP: &str = "Остановить    F9";

fn scratch_gone(lab: &Lab, name: &str) {
    let leaf = fs::read_to_string(lab.scene.join("apps").join(name)).unwrap();
    assert!(crate::file_copy::sheet::folder::scratch::removed(&leaf));
}

pub(super) fn check(lab: &mut Lab) {
    assert_eq!(std::env::var("GITHUB_ACTIONS").as_deref(), Ok("true"));
    assert_eq!(std::env::var("RUNNER_OS").as_deref(), Ok("Windows"));
    assert!(!lab.scene.join("apps").exists());
    lab.lower(OPEN);
    lab.click(OPEN);
    lab.view("opening");
    assert!(lab.app.work.sheet.active());
    lab.settle("compared");
    let view = lab.app.work.sheet.outbox.as_ref().expect("Письмо закрыто");
    let [calc, writer] = view.app_result().expect("Не прочитаны оба окна");
    assert_eq!([calc, writer], [[6, 0, 0], [6, 0, 0]]);
    scratch_gone(lab, "finished.txt");
    text_rect(&lab.out, "Суммы совпали в обоих окнах");
    lab.log(
        "native",
        json!({"calc":calc,"writer":writer,"removed":true}),
    );
}

pub(super) fn interrupt(lab: &mut Lab) {
    assert!(lab.scene.join("apps/captured.json").is_file());
    lab.lower(OPEN);
    lab.click(OPEN);
    let start = Instant::now();
    let flag = lab.scene.join("apps/interrupt.txt");
    while !flag.metadata().is_ok_and(|m| m.len() > 32) {
        lab.tick(vec![], None, None);
        assert!(
            start.elapsed() < Duration::from_secs(40) && lab.app.work.sheet.active(),
            "Нет своего окна для прерывания"
        );
        thread::sleep(Duration::from_millis(20));
    }
    lab.view("interrupt");
    let fired = Instant::now();
    lab.click(STOP);
    lab.settle("stopped");
    assert!(lab.app.work.sheet.outbox.is_none() && !lab.app.work.sheet.active());
    scratch_gone(lab, "interrupt.txt");
    let ms = fired.elapsed().as_millis();
    assert!(ms < 8000);
    lab.log("interrupted", json!({"removed":true,"ms":ms}));
}
