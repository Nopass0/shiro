//! Реальный путь PCM → VAD → T-One → Rust → локальный планировщик.
//! Ни один аудиопроцесс не присваивается engine приложения. Никакой
//! регистрации устройства, захвата микрофона или отправки чужих файлов.
use super::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{io::Cursor, sync::mpsc::TryRecvError};

const GEN: u64 = 3;
const PCM_FRAMES: usize = 512;
const BLOCK_MS: u64 = 32;
const BEFORE: usize = 8;
const AFTER: usize = 36;
const SEED: u32 = 419956091;

fn sample(index: usize, scene: &std::path::Path) -> (Vec<i16>, Value) {
    let records: Value =
        serde_json::from_str(include_str!("../../../../reports/office-request-cl15.json")).unwrap();
    let target = if (23..=25).contains(&index) {
        super::super::continuation::target(index, scene)
    } else if (17..=22).contains(&index) {
        super::super::subset::target(index, scene)
    } else if (14..=16).contains(&index) {
        super::super::outbox::speech::target(index, scene)
    } else if index == 13 {
        assert_eq!(scene.file_name().unwrap(), "office-row-repair");
        assert_eq!(
            fs::read(scene.join("fixture")).unwrap(),
            b"shiro-office-grid-01"
        );
        let path = scene.join("prompt.json");
        assert!(
            !scene.is_symlink() && !path.is_symlink() && path.metadata().unwrap().len() <= 2048
        );
        let reference: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert_eq!(reference["seed"], 943572);
        assert_eq!(reference["mode"], "calm");
        assert_eq!(
            reference["text"],
            "Заявка н+оль н+оль три один семь н+оль, столбец долг."
        );
        assert_eq!(
            reference["identity"],
            "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"
        );
        assert_eq!(
            reference["expected"],
            json!({"label":"Долг","code":"003170","confirmed":false})
        );
        reference
    } else if index == 12 {
        serde_json::from_str(include_str!("../../../../reports/office-grid-cl15.json")).unwrap()
    } else if index == 11 {
        serde_json::from_str(include_str!("../../../../reports/office-repair-cl15.json")).unwrap()
    } else if index == 10 {
        serde_json::from_str(include_str!("../../../../reports/office-report-cl15.json")).unwrap()
    } else if index == 9 {
        serde_json::from_str(include_str!(
            "../../../../reports/office-conditional-cl15.json"
        ))
        .unwrap()
    } else if index >= 5 {
        let rows: Value =
            serde_json::from_str(include_str!("../../../../reports/office-folder-cl15.json"))
                .unwrap();
        rows["samples"][index - 5].clone()
    } else if index == 4 {
        serde_json::from_str(include_str!("../../../../reports/office-clarify-cl15.json")).unwrap()
    } else {
        records["samples"][index].clone()
    };
    let dir = std::env::current_dir()
        .unwrap()
        .join("bench/fixtures/office");
    let file = if (14..=25).contains(&index) {
        scene.join(format!("spoken-{index}.wav"))
    } else if index == 13 {
        scene.join("grid-repair.wav")
    } else if index == 12 {
        dir.join("grid-08.wav")
    } else if index == 11 {
        dir.join("fix-57.wav")
    } else if index == 10 {
        dir.join("statement-06.wav")
    } else if index == 9 {
        dir.join("review-04.wav")
    } else if index >= 5 {
        let number = [4u8, 5, 12, 15][index - 5];
        dir.join(format!("folder-{number:02}.wav"))
    } else {
        dir.join(format!("task-{:02}.wav", index + 1))
    };
    let input = crate::file_copy::read_document(&file).unwrap();
    assert!((44..=655360).contains(&input.metadata().unwrap().len()));
    let mut bytes = vec![];
    input.take(655361).read_to_end(&mut bytes).unwrap();
    let sha = crate::local::sha256_hex(Sha256::digest(&bytes).into());
    assert!(
        target["sha256"] == sha,
        "Разрешён только известный акустический пример"
    );
    let mut wav = hound::WavReader::new(Cursor::new(bytes)).unwrap();
    let spec = wav.spec();
    assert_eq!(
        (spec.sample_rate, spec.channels, spec.bits_per_sample),
        (16_000, 1, 16)
    );
    assert_eq!(spec.sample_format, hound::SampleFormat::Int);
    let pcm = wav.samples::<i16>().collect::<Result<Vec<_>, _>>().unwrap();
    (pcm, target)
}

fn check(event: &Value) {
    assert!(
        !matches!(
            event["event"].as_str(),
            Some("error" | "overrun" | "fault" | "input_reset" | "offline")
        ),
        "Ошибка аудиопроцесса {:?} {:?}",
        event["event"],
        event["part"]
    );
}

struct Stream {
    worker: Worker,
    time: Instant,
    log: Vec<Value>,
    phrases: Vec<String>,
    scenes: u64,
    partials: u64,
    last_heard: u64,
    starts: usize,
    last_settled: Option<u64>,
    allow_question: bool,
    folder: bool,
    grid: bool,
    columns: bool,
    condition: bool,
}

impl Stream {
    fn receive(&mut self, lab: &mut Lab) {
        while let Ok(event) = match self.worker.rx.try_recv() {
            Err(TryRecvError::Disconnected) => panic!("Аудиопроцесс закрыл канал"),
            e => e,
        } {
            check(&event);
            if event["generation"] != GEN {
                continue;
            }
            let ms = self.time.elapsed().as_millis() as u64;
            let kind = event["event"].as_str().unwrap_or_default();
            match kind {
                "sound" => {
                    self.scenes += 1;
                    continue;
                }
                "voicing" => {
                    self.starts += 1;
                }
                "partial" => {
                    self.partials += 1;
                }
                "heard" => {
                    self.last_heard = ms;
                    self.phrases
                        .push(event["text"].as_str().unwrap().to_owned());
                }
                "stop" | "incomplete" | "ended" => panic!("Потеря высказывания {kind}"),
                "keyword" => (),
                _ => continue,
            }
            self.log
                .push(json!({"ms":ms,"event":kind,"id":event["id"],"text":event["text"]}));
            lab.app.audio_event(event);
        }
        lab.tick(vec![], None, None);
        assert!(lab.app.engine.is_none());
        assert!(
            lab.app.state.warning.is_empty(),
            "{}",
            lab.app.state.warning
        );
        assert!(lab.app.work.edge.lab_observation().2.is_none() && !lab.app.work.edge.active());
        let proposed = lab.app.work.proposed().is_some();
        if self.condition {
            let sheet = &lab.app.work.sheet;
            assert!(
                !proposed && !sheet.active() && sheet.saved.is_none() && sheet.preview.is_none()
            );
            assert!(
                lab.app.state.lines.is_empty()
                    && lab.app.state.current.is_empty()
                    && matches!(lab.app.state.partial.as_str(), "" | "Слушаю…")
            );
            assert!(lab.pages == 0 && !lab.scene.join("Сверка Shiro").exists());
            if sheet.condition_review().is_some() && self.last_settled.is_none() {
                self.last_settled = Some(self.time.elapsed().as_millis() as u64);
            }
            return;
        }
        if self.columns {
            let sheet = &lab.app.work.sheet;
            assert!(!proposed && !sheet.active() && sheet.saved.is_none());
            assert!(sheet.preview.as_ref().unwrap().selected.is_empty());
            assert!(
                lab.app.state.lines.is_empty()
                    && lab.app.state.current.is_empty()
                    && matches!(lab.app.state.partial.as_str(), "" | "Слушаю…")
            );
            assert!(lab.pages == 0 && !lab.scene.join("Проверка/Сверка Shiro 01").exists());
            if sheet.columns_review().is_some() && self.last_settled.is_none() {
                self.last_settled = Some(self.time.elapsed().as_millis() as u64);
            }
            return;
        }
        if self.grid {
            let sheet = &lab.app.work.sheet;
            assert!(!proposed && !sheet.active() && sheet.preview.is_none());
            let saved = sheet.saved.as_ref().expect("Потеряна сводка");
            assert_eq!(saved.statement.observed(), (None, false));
            assert!(
                !saved.preview
                    && lab.app.state.lines.is_empty()
                    && lab.app.state.current.is_empty()
            );
            if sheet.row_review().is_some() && self.last_settled.is_none() {
                self.last_settled = Some(self.time.elapsed().as_millis() as u64);
            }
            return;
        }
        if self.folder {
            assert!(!proposed && !lab.app.work.sheet.active());
            assert!(lab.app.work.sheet.preview.is_none() && lab.app.work.sheet.saved.is_none());
            assert!(lab.app.state.lines.is_empty() && lab.app.state.current.is_empty());
            if lab.app.work.sheet.title_review().is_some() && self.last_settled.is_none() {
                self.last_settled = Some(self.time.elapsed().as_millis() as u64);
            }
            return;
        }
        if self.allow_question {
            assert!(!proposed, "До уточнения появился исполняемый план");
        }
        if proposed || (self.allow_question && !lab.app.work.notice.is_empty()) {
            if self.last_settled.is_none() {
                self.last_settled = Some(self.time.elapsed().as_millis() as u64);
            }
        } else {
            self.last_settled = None;
        }
    }
    fn send(sender: &crate::bridge::Sender, samples: &[i16]) {
        let mut row = [0u8; PCM_FRAMES * 2];
        for (dst, sample) in row.chunks_exact_mut(2).zip(samples) {
            dst.copy_from_slice(&sample.to_le_bytes());
        }
        assert!(
            sender.send(
                json!({"cmd":"frame","generation":GEN,"source":"mic","pcm":STANDARD.encode(row)})
            ),
            "Переполнение ввода аудиопроцесса"
        );
    }
}

pub(super) fn run(lab: &mut Lab, index: usize) -> String {
    let (text, _worker) = listen(lab, index, None, "voice.json");
    text
}

pub(in crate::deskwork::sheet) fn listen(
    lab: &mut Lab,
    index: usize,
    ready: Option<Worker>,
    filename: &str,
) -> (String, Worker) {
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert!(lab.app.engine.is_none() && lab.app.worker.is_some());
    let (samples, target) = sample(index, &lab.scene);
    let condition = (17..=24).contains(&index);
    let startup = Instant::now();
    let reused = ready.is_some();
    let worker = if let Some(worker) = ready {
        worker
    } else {
        let worker = Worker::open(&lab.app.root, true, None, lab.ctx.clone()).unwrap();
        assert!(worker.send(json!({"cmd":"setup","generation":GEN})));
        loop {
            assert!(startup.elapsed() < Duration::from_secs(80));
            let packet = worker.rx.recv_timeout(Duration::from_secs(80)).unwrap();
            check(&packet);
            if packet["event"] == "ready" && packet["generation"] == GEN {
                break;
            }
        }
        worker
    };
    let startup_ms = startup.elapsed().as_millis();
    lab.app.state.mic = true;
    lab.app.sound.generation.store(GEN, Ordering::Release);
    if index >= 5 {
        lab.app.state.input_ready = true;
        lab.view("listed");
        if condition {
            lab.lower("Сказать условие");
        }
        lab.click(if condition {
            "Сказать условие"
        } else if index >= 14 {
            "Назвать столбцы"
        } else if index >= 12 {
            "Продиктовать строку"
        } else {
            "Продиктовать"
        });
        lab.view("armed");
        assert!(lab.app.work.sheet.awaiting_title());
        // В этом сценарии отдельный Worker воспроизводит запись вместо
        // микрофона. Передаём ему тот же режим, что в App::work_page.
        if (12..=13).contains(&index) {
            assert!(worker.send(json!({"cmd":"support","generation":GEN,"chat":false,"row":true})));
        }
    }
    let mut feeder = Stream {
        worker,
        time: Instant::now(),
        log: vec![],
        phrases: vec![],
        scenes: 0,
        partials: 0,
        starts: 0,
        last_heard: 0,
        last_settled: None,
        allow_question: index == 4,
        folder: (5..12).contains(&index),
        grid: (12..=13).contains(&index),
        columns: matches!(index, 14..=16 | 25),
        condition,
    };
    // Как у callback реального устройства, выдача блоков не должна
    // зависеть от перерисовки окна или ожидания ответа планировщика.
    let sender = feeder.worker.sender.clone();
    let start = feeder.time;
    let stream_start_ms = start.duration_since(lab.start).as_millis();
    let count = samples.len();
    let input = thread::spawn(move || {
        let mut delays = vec![];
        for (block, data) in std::iter::repeat_n(&[][..], BEFORE)
            .chain(samples.chunks(PCM_FRAMES))
            .chain(std::iter::repeat_n(&[][..], AFTER))
            .enumerate()
        {
            let next = start + Duration::from_millis(block as u64 * BLOCK_MS);
            if let Some(left) = next.checked_duration_since(Instant::now()) {
                thread::sleep(left);
            }
            delays.push(next.elapsed().as_millis());
            Stream::send(&sender, data);
        }
        assert!(sender.send(json!({"cmd":"flush"})));
        (delays, start.elapsed().as_millis() as u64)
    });
    while !input.is_finished() {
        feeder.receive(lab);
        thread::sleep(Duration::from_millis(20));
    }
    let (mut delays, sent) = input.join().unwrap();
    let timeout = Instant::now();
    while timeout.elapsed() < Duration::from_secs(7) {
        feeder.receive(lab);
        if feeder.last_settled.is_some()
            && feeder.starts > 0
            && feeder.starts == feeder.phrases.len()
            && timeout.elapsed() > Duration::from_millis(225)
        {
            break;
        }
        thread::sleep(Duration::from_millis(12));
    }
    // В опыте с исправлением микрофон (виртуальный источник) остаётся
    // включён до отказа или принятия, иначе клиент обязан снять подсказку.
    lab.app.state.mic = matches!(index, 11..=25);
    let mut observed = if condition {
        lab.app.work.sheet.condition_review().unwrap_or(Value::Null)
    } else if index >= 14 {
        lab.app
            .work
            .sheet
            .columns_review()
            .expect("Нет решения по названиям")
    } else if index >= 12 {
        lab.app.work.sheet.row_review().unwrap_or(Value::Null)
    } else if index >= 5 {
        lab.app.state.input_ready = index == 11;
        lab.app
            .work
            .sheet
            .title_review()
            .expect("Нет решения по каталогу")
    } else {
        lab.app.work.proposed().unwrap_or(Value::Null)
    };
    if let Some(obj) = observed.as_object_mut() {
        obj.remove("score");
    }
    let question = if index == 4 {
        Some(lab.app.work.notice.clone())
    } else {
        None
    };
    let ok = observed == target["expected"]
        && (index != 4 || target["question"] == lab.app.work.notice)
        && feeder.starts > 0
        && feeder.starts == feeder.phrases.len();
    delays.sort_unstable();
    let proof = json!({
        "sha256":target["sha256"],"pcm_samples":count,"block_size":PCM_FRAMES,
        "prefix_blocks":BEFORE,"suffix_blocks":AFTER,"startup_ms":startup_ms,
        "stream_start_ms":stream_start_ms,"worker_reused":reused,"question":question,
        "p95_delivery_skew_ms":delays[delays.len()*95/100],"max_delivery_skew_ms":delays.last(),
        "sent_ms":sent,"partials":feeder.partials,"events":feeder.log,"sound_events":feeder.scenes,
        "last_heard_ms":feeder.last_heard,"proposal_ms":feeder.last_settled,
        "goal_matches":ok,"proposal":observed,"no_device":lab.app.engine.is_none(),
    });
    fs::File::create_new(lab.scene.join(filename))
        .unwrap()
        .write_all(&serde_json::to_vec_pretty(&proof).unwrap())
        .unwrap();
    assert!(
        ok,
        "Получен неполный план. См. журнал голосовой лаборатории."
    );
    assert!(feeder.last_settled.is_some_and(|t| t >= feeder.last_heard));
    (feeder.phrases.join(" "), feeder.worker)
}

#[test]
#[ignore = "Только контролируемые WAV, SHIRO_OFFICE_VOICE и отдельный локальный процесс"]
fn office_streamed_audio() {
    if std::env::var("SHIRO_OFFICE_VOICE").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    let out = staging().join("voice-to-office");
    fs::create_dir(&out).unwrap();
    for i in 0..4 {
        let scene = out.join(format!("{:02}", i + 1));
        fs::create_dir(&scene).unwrap();
        let mut lab = Lab::new(scene);
        lab.app.state.ready = false;
        lab.app.work.loaded = true;
        lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
        wait(&mut lab, |app| app.state.ready);
        lab.app.work.edge.lab_seed(SEED);
        let text = run(&mut lab, i);
        eprintln!("Фраза {}, символов {}", i + 1, text.chars().count());
        lab.view("plan");
        assert!(!lab.app.work.in_progress() && !lab.app.work.edge.active());
    }
}

fn verify_absent(lab: &Lab, label: &str) {
    assert!(
        !lab.out
            .shapes
            .iter()
            .any(|s| matches!(&s.shape, egui::epaint::Shape::Text(t) if t.galley.text()==label)),
        "Лишняя кнопка {label}"
    );
}

#[test]
#[ignore = "Только пять утверждённых WAV, повтор в том же тракте без микрофона"]
fn office_streamed_clarification() {
    if std::env::var("SHIRO_OFFICE_CLARIFY").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SHIRO_OFFICE_VOICE").as_deref(), Ok("1"));
    let scene = staging().join("office-clarification");
    fs::create_dir(&scene).unwrap();
    let mut lab = Lab::new(scene);
    lab.size = [892, 832];
    lab.app.state.ready = false;
    lab.app.work.loaded = true;
    lab.app.worker = Some(Worker::open(&lab.app.root, false, None, lab.ctx.clone()).unwrap());
    wait(&mut lab, |app| app.state.ready);
    lab.app.work.edge.lab_seed(SEED);
    let (_, worker) = listen(&mut lab, 4, None, "blocked.json");
    let question = lab.app.work.notice.clone();
    assert!(!question.is_empty());
    lab.view("clarify");
    text_rect(&lab.out, &question);
    text_rect(&lab.out, "Очистить");
    let launch = "Выполнить в учебной папке";
    verify_absent(&lab, launch);
    assert!(lab.app.work.proposed().is_none() && !lab.app.work.in_progress());
    lab.log(
        "blocked",
        json!({"plan":false,"button":false,"running":false}),
    );
    lab.click("Очистить");
    lab.view("cleared");
    assert!(lab.app.work.notice.is_empty() && lab.app.work.proposed().is_none());
    verify_absent(&lab, launch);
    let (_, worker) = listen(&mut lab, 0, Some(worker), "repeated.json");
    lab.view("proposal");
    text_rect(&lab.out, launch);
    text_rect(&lab.out, "Проверь план перед запуском");
    assert!(lab.app.work.proposed().is_some() && lab.app.work.notice.is_empty());
    assert!(!lab.app.work.in_progress() && !lab.app.work.edge.active());
    assert!(lab.app.work.edge.lab_observation().2.is_none());
    lab.log(
        "awaiting",
        json!({"plan":true,"button":true,"running":false,"confirmed":false}),
    );
    drop(worker);
}

#[path = "catalog.rs"]
mod catalog;
#[path = "conditional.rs"]
mod conditional;
#[path = "repair.rs"]
mod repair;
#[path = "report.rs"]
mod report;
