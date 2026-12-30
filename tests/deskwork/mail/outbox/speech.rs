//! Книга уже открыта. Диктуем три фразы без клавиатурной подстановки.
//! Вторая отменяется вручную, третья должна пройти по экрану до EML.
use super::*;
use crate::bridge::Worker;
use serde_json::Value;

const SPEAKER: &str = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5";

pub(in crate::deskwork::sheet::mail) fn target(index: usize, scene: &Path) -> Value {
    assert_eq!(scene.file_name().unwrap(), "office-columns");
    assert_eq!(fs::read(scene.join("fixture")).unwrap(), b"shiro-outbox-v1");
    let path = scene.join(format!("spoken-{index}.json"));
    assert!(!scene.is_symlink() && !path.is_symlink() && path.metadata().unwrap().len() <= 2048);
    let payload: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let (seed, mode, text, query) = match index {
        14 => (146283, "neutral", "Сравни прокат и доставку.", None),
        15 => (
            730515,
            "calm",
            "Итоги в рублях, два самых больших.",
            Some(PROMPT),
        ),
        16 => (
            146282,
            "focused",
            "Проверь печать бирок и прокат.",
            Some("Сверь печать бирок и прокат"),
        ),
        _ => unreachable!(),
    };
    assert_eq!(payload["seed"], seed);
    assert_eq!(payload["identity"], SPEAKER);
    assert_eq!(payload["mode"], mode);
    assert_eq!(payload["text"], text);
    assert_eq!(
        payload["expected"],
        query
            .map(|q| json!({"query":q,"confirmed":false}))
            .unwrap_or(Value::Null)
    );
    payload
}

pub(super) fn prompt(lab: &mut Lab) {
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    assert!(lab.app.engine.is_none());
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    plan::wait(lab, |a| a.state.ready);
    let (absent, first) = plan::wave::listen(lab, 14, None, "absent.json");
    assert_eq!(absent, "сравни прокат и доставку");
    lab.view("absent");
    assert_eq!(lab.app.work.sheet.columns_review(), Some(Value::Null));
    let (_, second) = plan::wave::listen(lab, 15, Some(first), "ranking.json");
    lab.view("ranking");
    text_rect(&lab.out, PROMPT);
    lab.click("Очистить фразу");
    lab.view("cleared");
    assert!(lab.app.work.sheet.columns_review().is_none());
    let (_, audio) = plan::wave::listen(lab, 16, Some(second), "column.json");
    drop(audio);
    assert!(lab.app.work.sheet.columns_review().is_some());
    assert_eq!(lab.pages, 0);
    lab.app.state.mic = false;
    lab.app.state.input_ready = false;
}
