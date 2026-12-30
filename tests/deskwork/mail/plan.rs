//! Единственный ввод теста в интерфейс — подтверждение предложенного плана.
//! Старт обычным текстом либо событием распознавания. Только учебная почта.
use super::*;
use crate::bridge::Worker;
use std::sync::atomic::Ordering;
#[path = "plan/wave.rs"]
pub(super) mod wave;

const TYPED:&str="Широ, учебная почта. Сверь заказы и сумму по проекту Линия. Покажи сводку. Подготовь записку и черновик, если сумма больше 700 000.";
const TRANSCRIPT:&str="учебная почта проверь сумму по районам подготовь записку и черновик если сумма больше семисот тысяч";

pub(super) fn wait(lab: &mut Lab, state: impl Fn(&App) -> bool) {
    let t = Instant::now();
    loop {
        lab.tick(vec![], None, None);
        assert!(
            lab.app.state.warning.is_empty(),
            "{}",
            lab.app.state.warning
        );
        assert!(lab.app.work.notice.is_empty(), "{}", lab.app.work.notice);
        if state(&lab.app) {
            return;
        }
        assert!(
            t.elapsed() < Duration::from_secs(60),
            "Превышено время разбора задания"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

// Сигнал с той же акустической контрольной суммой, что и в паре
// «совпало / есть расхождение». Файл передаётся по 512 отсчётов.
pub(super) fn listen_to_order(lab: &mut Lab) {
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(lab, |a| a.state.ready);
    let (heard, _audio) = wave::listen(lab, 9, None, "heard.json");
    assert_eq!(
        heard,
        "письмо восток проверь доход при разнице покажи черновик"
    );
    assert!(lab.app.work.sheet.preview.is_none() && lab.pages == 0);
    lab.view("review");
    text_rect(&lab.out, "Файл «Восток.eml»");
}

pub(super) fn listen_to_row(lab: &mut Lab, repair: bool) {
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    // Реплика о готовности книги уже закончена. На вход подаётся только
    // учебный WAV, ни микрофон, ни динамики у стенда не открыты.
    let speaker = lab.app.engine.take();
    assert!(!lab.app.state.emitting && lab.app.sound.queued() == 0);
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(lab, |a| a.state.ready);
    if repair {
        let first = "звявка ноль ноль три один семь ноль столбец долг";
        let (heard, reuse) = wave::listen(lab, 13, None, "declined.json");
        assert_eq!(heard, first);
        lab.view("suggested");
        text_rect(&lab.out, "«заявка» вместо «звявка»?");
        assert!(lab.app.work.sheet.row_review().is_some());
        lab.click("Отменить диктовку");
        lab.view("cancelled");
        text_rect(&lab.out, "необязательно");
        assert!(!lab.app.work.sheet.awaiting_title());
        assert!(lab.app.work.sheet.row_review().is_none());
        let (heard, _audio) = wave::listen(lab, 13, Some(reuse), "accepted.json");
        lab.view("repeated");
        if heard == first {
            text_rect(&lab.out, "«заявка» вместо «звявка»?");
        } else {
            assert_eq!(heard, "заявка ноль ноль три один семь ноль столбец долг");
        }
    } else {
        let (heard, _audio) = wave::listen(lab, 12, None, "address.json");
        assert_eq!(heard, "номер ноль ноль три два девять один столбец итого");
        lab.view("suggested");
    }
    assert!(lab.app.work.sheet.row_review().is_some());
    lab.click("Подставить поля");
    assert!(!lab.app.work.sheet.awaiting_title());
    lab.app.state.mic = false;
    lab.app.state.input_ready = false;
    lab.app.engine = speaker;
}

fn transcript(lab: &mut Lab, text: &str) {
    // Не открывать микрофон. У приложения нет аудиопроцесса.
    assert!(lab.app.engine.is_none());
    lab.app.state.mic = true;
    lab.app.sound.generation.store(3, Ordering::Release);
    lab.app
        .audio_event(json!({"event":"voicing","generation":3,"id":21}));
    lab.app
        .audio_event(json!({"event":"partial","generation":3,"id":21,"text":text}));
    assert!(lab.app.work.proposed().is_none() && !lab.app.work.in_progress());
    lab.app
        .audio_event(json!({"event":"heard","generation":3,"id":21,"text":text}));
    lab.app.state.mic = false;
}

fn check_edge(lab: &mut Lab, start: Instant) -> (PathBuf, Vec<u8>) {
    let mut times = vec![];
    let mut last = 0;
    let mut finished = None;
    while lab.app.work.rehearsal.is_none() {
        assert!(start.elapsed() < Duration::from_secs(340));
        lab.tick(vec![], None, None);
        let (step, status, download) = lab.app.work.edge.lab_observation();
        if step != last {
            assert_eq!(step, last + 1);
            last = step;
            times.push(start.elapsed().as_millis());
        }
        if !lab.app.work.edge.active() && lab.app.work.rehearsal.is_none() {
            // poll() в конце кадра принимает квитанцию, а новая панель
            // появится при следующей отрисовке.
            assert!(
                download.is_some() && finished.is_none(),
                "Тренировка прервана. {status}"
            );
            finished = Some(Instant::now());
        }
        thread::sleep(Duration::from_millis(18));
    }
    let (_, _, receipt) = lab.app.work.edge.lab_observation();
    let receipt = receipt.unwrap();
    let folder = receipt.path.parent().unwrap();
    let done = finished.unwrap_or_else(Instant::now);
    let elapsed = done.duration_since(start).as_millis();
    let handoff_ms = done.elapsed().as_millis();
    let message = fs::read(&receipt.path).unwrap();
    envelope::copy_checked(
        &receipt.path,
        &lab.scene.join("Загруженный черновик.eml"),
        1 << 20,
    );
    envelope::copy_checked(
        &folder.join("Проверка.json"),
        &lab.scene.join("Проверка.json"),
        1 << 20,
    );
    envelope::copy_checked(
        &folder.join("Итоги").join("Таблица.xlsx"),
        &lab.scene.join("Таблица.xlsx"),
        1 << 20,
    );
    let frames = folder.join("Кадры");
    let dest = lab.scene.join("Кадры");
    fs::create_dir(&dest).unwrap();
    envelope::copy_checked(
        &frames.join("actions.jsonl"),
        &dest.join("actions.jsonl"),
        1 << 20,
    );
    assert!((1..=100).contains(&last));
    for i in 1..=last + 1 {
        let name = format!("{i:04}.png");
        envelope::copy_checked(&frames.join(&name), &dest.join(name), 4 << 20);
    }
    lab.log(
        "edge",
        json!({"steps_ms":times,"elapsed_ms":elapsed,"handoff_ms":handoff_ms,"sha256":receipt.digest}),
    );
    (receipt.path, message)
}

fn episode(scene: PathBuf, spoken: bool, streamed: bool) {
    fs::create_dir(&scene).unwrap();
    let mut lab = Lab::new(scene);
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(&mut lab, |app| app.state.ready);
    let seed = if spoken { 419956091 } else { 576983278 };
    lab.app.work.edge.lab_seed(seed);
    assert!(!streamed || spoken);
    let utterance = if streamed {
        wave::run(&mut lab, 0)
    } else if spoken {
        std::env::var("SHIRO_OFFICE_TRANSCRIPT").unwrap_or_else(|_| TRANSCRIPT.into())
    } else {
        TYPED.to_owned()
    };
    let mode = if !spoken {
        "typed"
    } else if streamed {
        "stream"
    } else if std::env::var_os("SHIRO_OFFICE_TRANSCRIPT").is_some() {
        "replay"
    } else {
        "transcript"
    };
    assert!(utterance.chars().count() <= 480);
    lab.log("request", json!({"mode":mode,"seed":seed,"text":utterance}));
    if spoken && !streamed {
        transcript(&mut lab, &utterance);
    } else if !spoken {
        lab.app.ask(&utterance, false);
    }
    wait(&mut lab, |app| app.work.proposed().is_some());
    let plan = lab.app.work.proposed().unwrap();
    assert_eq!(plan["seed"], seed);
    assert_eq!(plan["fields"], if spoken { 4 } else { 5 });
    assert_eq!(plan["inspect"], !spoken);
    assert_eq!(plan["mail"], true);
    assert_eq!(plan["document"], true);
    assert_eq!(
        plan["condition"],
        json!({"field":4,"relation":"gt","value":700000})
    );
    assert_eq!(plan["group"], u8::from(!spoken));
    assert!(!lab.app.work.in_progress());
    assert!(lab.app.work.edge.lab_observation().2.is_none());
    lab.log("proposal", plan);
    lab.view("plan");
    let start = Instant::now();
    lab.click("Выполнить в учебной папке");
    assert!(lab.app.work.edge.active());
    let (file, original) = check_edge(&mut lab, start);
    let mut n = 0;
    loop {
        assert!(start.elapsed() < Duration::from_secs(440));
        lab.tick(vec![], None, None);
        let panel = lab.app.work.rehearsal.as_ref().unwrap();
        let (step, answer, status, png) = panel.observed();
        if !panel.active() {
            assert!(
                status.starts_with("Книга") && status.contains("записка")
                    || status.starts_with("Книга и записка"),
                "{status}"
            );
            lab.save_frame("finished", vec![]);
            break;
        }
        if n != step {
            assert_eq!(n + 1, step);
            fs::File::create_new(lab.scene.join(format!("input-{step:02}.png")))
                .unwrap()
                .write_all(png)
                .unwrap();
            let event = json!(answer.unwrap());
            lab.log("adapter", event);
            lab.save_frame("shown", vec![]);
            n = step;
        }
        thread::sleep(Duration::from_millis(24));
    }
    assert_eq!(fs::read(&file).unwrap(), original);
    let folder = file.with_file_name(crate::file_copy::sheet::FOLDER);
    assert_eq!(
        fs::read_dir(&folder).unwrap().count(),
        if spoken { 2 } else { 3 }
    );
    let dest = lab.scene.join("result");
    fs::create_dir(&dest).unwrap();
    envelope::copy_checked(
        &folder.join("Вложение — сверка 01.xlsx"),
        &dest.join("Новая книга.xlsx"),
        2 << 20,
    );
    envelope::copy_checked(
        &folder.join("Сводка по сверке.docx"),
        &dest.join("Сводка по сверке.docx"),
        64 << 10,
    );
    if !spoken {
        envelope::copy_checked(
            &folder.join("Черновик сверки 01.eml"),
            &dest.join("Новый черновик.eml"),
            1 << 20,
        );
    }
    lab.log(
        "checked",
        json!({"source_unchanged":true,"draft":!spoken,"user_inputs_after_confirmation":0}),
    );
}

fn staging() -> PathBuf {
    let base = if cfg!(windows) {
        root().join("staging")
    } else {
        std::env::temp_dir()
    };
    fs::create_dir_all(&base).unwrap();
    base
}

#[test]
#[ignore = "Только учебный голос cl15 и разрешение SHIRO_OFFICE_VOICE=1"]
fn office_streamed_full_route() {
    if std::env::var("SHIRO_OFFICE_VOICE").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(std::env::var("SHIRO_OFFICE_PLAN").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    episode(staging().join("office-spoken"), true, true);
}

#[test]
#[ignore = "Только собственный стенд с SHIRO_OFFICE_PLAN=1 и SHIRO_LAB_PLAYBACK=1"]
fn office_spoken_route() {
    // Общая серия sheet включает ignored-тесты без браузера.
    if std::env::var("SHIRO_OFFICE_PLAN").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    let dest = staging().join("office-plan");
    fs::create_dir(&dest).unwrap();
    episode(dest.join("typed"), false, false);
    episode(dest.join("transcript"), true, false);
}
