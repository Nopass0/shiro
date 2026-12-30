//! Локальный тест звукового потока. Берём блоки после Player::render,
//! без динамиков. Ни микрофон, ни пользовательские данные не нужны.
use super::*;
use crate::bridge::Worker;
use serde_json::Value;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};

const VOICE: &str = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5";

// Замена только часов устройства. По 10 мс, как у потока 24 кГц.
const BLOCK: usize = 240;
const DEADLINE: Duration = Duration::from_secs(20);

struct Block {
    number: u64,
    when: Instant,
    late: u128,
    taken: usize,
    pcm: [i16; BLOCK],
}

struct Stream {
    worker: mpsc::Receiver<(Instant, Value)>,
    audio: mpsc::Receiver<Block>,
    stop: Arc<AtomicBool>,
    task: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(task) = self.task.take() {
            task.join().unwrap();
        }
    }
}

pub(super) struct Feedback(Option<Stream>);

impl Feedback {
    pub(super) fn new(lab: &mut Lab) -> Self {
        if std::env::var("SHIRO_OFFICE_SPEECH").as_deref() != Ok("1") {
            return Self(None);
        }
        // Сначала проверяется метка закрытой лаборатории.
        assert!(lab.scene.join("fixture").is_file());
        let folder = lab.scene.join("voice");
        fs::create_dir(&folder).unwrap();
        let (tx, rx) = mpsc::sync_channel(32);
        let hook = lab.app.sound.hook();
        let sink = Arc::new(move |v: &Value| {
            let used = hook(v);
            if v["event"] == "pcm" || v["event"] == "finished" {
                tx.try_send((Instant::now(), v.clone())).unwrap();
            }
            used
        });
        let w = Worker::open(&root(), true, Some(sink), lab.ctx.clone()).unwrap();
        assert!(w.send(json!({"cmd":"warm"})));
        let identity = w.rx.recv_timeout(Duration::from_secs(45)).unwrap();
        assert_eq!(identity["event"], "speaker", "{identity}");
        assert_eq!(identity["rate"], 24000);
        assert_eq!(identity["identity"], VOICE);
        lab.app.engine = Some(w);
        lab.app.state.talk = true;
        lab.app.state.lab_playout = true;
        lab.log("voice", identity);
        let (output, audio) = mpsc::sync_channel(820);
        let sound = lab.app.sound.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let done = stop.clone();
        let task = std::thread::spawn(move || {
            let mut play = sound.lab_player();
            let start = Instant::now();
            for number in 0.. {
                if done.load(Ordering::Acquire) {
                    break;
                }
                let next = start + Duration::from_millis(number * 10);
                std::thread::sleep(next.saturating_duration_since(Instant::now()));
                let when = Instant::now();
                let late = when.duration_since(next).as_micros();
                let mut pcm = [0i16; BLOCK];
                let taken = play(&mut pcm);
                if taken > 0
                    && output
                        .try_send(Block {
                            number,
                            when,
                            late,
                            taken,
                            pcm,
                        })
                        .is_err()
                {
                    break;
                }
            }
        });
        Self(Some(Stream {
            worker: rx,
            audio,
            stop,
            task: Some(task),
        }))
    }
    pub(super) fn enable(&self, lab: &mut Lab) {
        if self.0.is_some() {
            assert!(!lab.app.work.sheet.spoken.enabled);
            lab.click("Голос");
            lab.view("voice");
            assert!(lab.app.work.sheet.spoken.enabled);
        }
    }
    pub(super) fn collect(&mut self, lab: &mut Lab, label: &str) {
        let Some(stream) = self.0.as_ref() else {
            return;
        };
        let (token, start, text) = lab
            .app
            .work
            .sheet
            .spoken
            .started
            .take()
            .unwrap_or_else(|| panic!("Нет сигнала на этапе {label}"));
        assert!(!text.chars().any(|v| v.is_ascii_digit()));
        let mut frames = Vec::new();
        let file = lab.scene.join("voice").join(format!("{label}.pcm"));
        let mut reference = Vec::new();
        loop {
            let (when, packet) = stream.worker.recv_timeout(DEADLINE).unwrap();
            assert_eq!(packet["token"], token);
            if packet["event"] == "finished" {
                break;
            }
            assert_eq!(packet["rate"], 24000);
            let bytes = STANDARD.decode(packet["pcm"].as_str().unwrap()).unwrap();
            assert!(bytes.len() >= 2 && bytes.len() % 2 == 0 && bytes.len() <= 288_000);
            reference.extend(
                bytes
                    .chunks_exact(2)
                    .map(|x| i16::from_le_bytes([x[0], x[1]])),
            );
            let ms = when.duration_since(start).as_micros() as f64 * 0.001;
            frames.push(json!([ms, bytes.len() / 2, packet["reserve_ms"]]));
            assert!(frames.len() <= 12 && reference.len() <= 192000);
        }
        let count = reference.len();
        assert!(count > 2500);
        let mut taken = 0;
        let mut result = Vec::new();
        let mut first = None;
        let mut latency = None;
        let mut late = 0;
        let mut blocks = 0;
        while taken < count {
            let block = stream.audio.recv_timeout(DEADLINE).unwrap();
            let index = block.number - *first.get_or_insert(block.number);
            assert!(index < 1600 && block.when >= start);
            latency.get_or_insert(block.when.duration_since(start).as_micros() as f64 * 0.001);
            late = late.max(block.late);
            result.resize(index as usize * BLOCK, 0);
            result.extend_from_slice(&block.pcm);
            taken += block.taken;
            blocks += 1;
        }
        assert_eq!(taken, count);
        // Player может вставить тишину при ожидании блока. Любая потеря,
        // подмена или обрезание звучащей части считается ошибкой.
        assert!(reference
            .iter()
            .filter(|&&n| n != 0)
            .eq(result.iter().filter(|&&n| n != 0)));
        assert!(reference.iter().any(|x| x.unsigned_abs() > 512));
        let pcm: Vec<u8> = result.iter().copied().flat_map(i16::to_le_bytes).collect();
        let sha = crate::local::sha256_hex(<sha2::Sha256 as sha2::Digest>::digest(&pcm).into());
        fs::File::create_new(&file)
            .unwrap()
            .write_all(&pcm)
            .unwrap();
        let elapsed = start.duration_since(lab.start).as_micros() as f64 * 0.001;
        lab.log(
            "spoken",
            json!({"stage":label,"text":text,"start_ms":elapsed,"frames":frames,"samples":count,
            "callback_ms":latency,"late_us":late,"empty_callbacks":result.len()/BLOCK-blocks,
            "rendered":result.len(),"sha256":sha}),
        );
        // Сигнал sink предшествует доставке finished в основную очередь.
        let deadline = Instant::now() + Duration::from_secs(3);
        while lab.app.state.emitting && Instant::now() < deadline {
            lab.tick(vec![], None, None);
            if lab.app.state.emitting {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert_eq!(lab.app.state.token, token);
        assert!(!lab.app.state.emitting);
    }
}
