//! Отдельный закрытый опыт. Нет разрешений для пользовательских документов,
//! кликов по рабочему столу и сетевых вызовов. Ввод только в это тестовое окно.
use super::*;
use crate::deskwork::edge::{python, Download};
use sha2::{Digest, Sha256};
use std::{
    io::{BufRead, BufReader},
    process::Child,
    sync::mpsc::{self, Receiver, SyncSender},
};

const ACTIONS: [&str; 9] = [
    "Готово",
    "Открыть сводку",
    "Вернуться к выбору",
    "Заказов",
    "Объём",
    "Сумма, ₽",
    "Сохранить новый XLSX",
    "Подготовить письмо",
    "Сохранить черновик EML",
];
type Goal = (u8, bool, bool);
const MAIN: Goal = (5, true, true);

struct PolicyPipe {
    child: Child,
    tx: SyncSender<Vec<u8>>,
    rx: Receiver<Vec<u8>>,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    frame: String,
    action: usize,
    page: String,
    selected: u8,
    score: f32,
    point: Option<[u32; 2]>,
    read: bool,
    vision_ms: f32,
    predict_us: f32,
}

impl PolicyPipe {
    fn start(root: &Path) -> Self {
        let mut cmd = Command::new(python(root).unwrap());
        cmd.current_dir(root).env_clear().args(["-I","-X","utf8","-u","-B","-c","import sys,runpy; sys.path.insert(0,'.'); runpy.run_module('bench.office_decide',run_name='__main__')"])
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit());
        for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"] {
            cmd.env(key, "1");
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            for key in ["SYSTEMROOT", "WINDIR"] {
                if let Some(v) = std::env::var_os(key) {
                    cmd.env(key, v);
                }
            }
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn().unwrap();
        let mut input = child.stdin.take().unwrap();
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let (tx, requests) = mpsc::sync_channel::<Vec<u8>>(1);
        let (answers, rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            for line in requests {
                if input.write_all(&line).is_err() || input.flush().is_err() {
                    break;
                }
                let mut response = vec![];
                let mut limited = (&mut output).take(2048);
                if limited.read_until(b'\n', &mut response).is_err()
                    || !response.ends_with(b"\n")
                    || answers.send(response).is_err()
                {
                    break;
                }
            }
        });
        Self { child, tx, rx }
    }
    fn decide(&self, png: &[u8], goal: Goal) -> Answer {
        assert!(png.len() < 1_000_000);
        let mut payload =
            serde_json::to_vec(&json!({"png":STANDARD.encode(png),"goal":goal})).unwrap();
        payload.push(b'\n');
        self.tx.try_send(payload).unwrap();
        let data = self
            .rx
            .recv_timeout(Duration::from_secs(20))
            .expect("Нет ответа от адаптера");
        let answer: Answer = serde_json::from_slice(&data).expect("Адаптер отказался");
        assert_eq!(
            answer.frame,
            crate::local::sha256_hex(Sha256::digest(png).into())
        );
        assert!(answer.action < ACTIONS.len());
        assert!((0.95..=1.).contains(&answer.score));
        answer
    }
}
impl Drop for PolicyPipe {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// Срабатывает только после получения единственного выбранного действия.
// Геометрия виджета ограничивает доступ, координаты не возвращаются в модель.
fn guard(lab: &Lab, a: &Answer, goal: Goal, read: bool, source: &Download) {
    let sh = &lab.app.work.sheet;
    assert!(!sh.active() && !sh.global.stopped() && sh.expanded);
    assert_eq!(read, a.read);
    let page = if let Some(v) = sh.preview.as_ref() {
        assert_eq!(v.source.digest(), source.digest);
        assert_eq!(v.source.path(), source.path);
        assert!(v.view.document.is_some() && !v.only_differences && v.diff_count() == 0);
        assert!(!v.source.output().exists());
        if sh.lesson.visible() {
            "report"
        } else {
            "table"
        }
    } else if let Some(saved) = sh.saved.as_ref() {
        assert!(!saved.details && !saved.only_differences);
        if saved.preview {
            "letter"
        } else {
            "book"
        }
    } else {
        assert!(sh.written.is_some());
        "saved"
    };
    assert_eq!(a.page, page);
    let selected = if page == "table" {
        sh.preview
            .as_ref()
            .unwrap()
            .selected
            .iter()
            .fold(0u8, |m, i| m | 1 << (i - 1))
    } else {
        0
    };
    assert_eq!(a.selected, selected);
    match a.action {
        0 => {
            assert!(a.point.is_none());
            assert_eq!(page, if goal.2 { "saved" } else { "book" });
            return;
        }
        1 => assert!(page == "table" && goal.1 && !read),
        2 => assert_eq!(page, "report"),
        3..=5 => assert_eq!(page, "table"),
        6 => assert!(page == "table" && selected == goal.0 && (!goal.1 || read)),
        7 => assert!(page == "book" && goal.2),
        8 => assert!(page == "letter" && goal.2),
        _ => unreachable!(),
    }
    let [x, y] = a.point.unwrap();
    assert!(x < W as u32 && y < H as u32);
    let point = Pos2::new(x as f32, y as f32);
    let mut rect = text_rect(&lab.out, ACTIONS[a.action]);
    if matches!(a.action, 3..=5) {
        rect.min.x -= 20.;
    }
    assert!(rect.expand(1.).contains(point), "Промах {point:?} {rect:?}");
}

fn episode(lab: &mut Lab, receipt: &Download, goal: Goal) {
    let source = fs::read(&receipt.path).unwrap();
    let sheet = &lab.app.work.sheet;
    let v = sheet.preview.as_ref().expect("Окно сверки");
    let output = v.source.output();
    assert_eq!(v.selected, vec![1, 2, 3]);
    assert_eq!(lab.pages, 2);
    let mut seen = false;
    let mut stopped = false;
    let mut expected = None;
    let mut draft = None;
    lab.log("goal", json!(goal));
    let agent = PolicyPipe::start(&lab.app.root);
    for _ in 0..14 {
        let name = lab
            .events
            .iter()
            .rev()
            .find(|e| e["kind"] == "frame")
            .unwrap()["detail"]["file"]
            .as_str()
            .unwrap();
        let png = fs::read(lab.scene.join(name)).unwrap();
        let answer = agent.decide(&png, goal);
        seen |= lab.app.work.sheet.lesson.visible();
        lab.log("policy", json!(&answer));
        eprintln!(
            "{} • {} • {:?} • {:.1} мс",
            answer.page, ACTIONS[answer.action], answer.point, answer.vision_ms
        );
        guard(lab, &answer, goal, seen, receipt);
        if answer.action == 0 {
            stopped = true;
            break;
        }
        if answer.action == 8 {
            let saved = lab.app.work.sheet.saved.as_ref().unwrap();
            expected = Some((saved.audit.clone(), saved.letter.clone()));
            draft = saved.book.destination().map(Path::to_owned);
        }
        let [x, y] = answer.point.unwrap();
        lab.press(Pos2::new(x as f32, y as f32));
        lab.settle("observed");
    }
    assert!(stopped);
    assert_eq!(seen, goal.1);
    assert_eq!(fs::read(&receipt.path).unwrap(), source);
    envelope::copy_checked(&output, &lab.scene.join("Новая книга.xlsx"), 2 << 20);
    if goal.2 {
        let (audit, wanted) = expected.unwrap();
        let path = draft.unwrap();
        assert!(
            Letter::verify(&fs::read(&path).unwrap(), "Сверка.xlsx", &audit).unwrap() == wanted
        );
        assert_eq!(lab.app.work.sheet.written, Some((output, path.clone())));
        envelope::copy_checked(&path, &lab.scene.join("Новый черновик.eml"), 1 << 20);
    } else {
        let saved = lab.app.work.sheet.saved.as_ref().unwrap();
        assert!(!saved.preview && !saved.book.destination().unwrap().exists());
    }
    lab.log(
        "checked",
        json!({"source_unchanged":true,"embedded":goal.2}),
    );
}

pub(super) fn run(mut lab: Lab, receipt: Download, message: Vec<u8>) {
    let scene = lab.scene.clone();
    episode(&mut lab, &receipt, MAIN);
    drop(lab);
    for (name, goal) in [("book", (3, false, false)), ("amount", (4, true, true))] {
        let folder = scene.join(name);
        fs::create_dir(&folder).unwrap();
        let source = folder.join("Загруженный черновик.eml");
        envelope::copy_checked(&receipt.path, &source, 1 << 20);
        let mut test = Lab::new(folder);
        test.app.work.loaded = true;
        test.app
            .work
            .update_practice(&test.app.root, &test.app.state.halt, &test.ctx);
        let ticket = || Download {
            path: source.clone(),
            digest: receipt.digest.clone(),
        };
        test.app
            .work
            .sheet
            .accept_download(&test.ctx, ticket(), true);
        test.settle("initial");
        episode(&mut test, &ticket(), goal);
    }
    assert_eq!(fs::read(receipt.path).unwrap(), message);
}
