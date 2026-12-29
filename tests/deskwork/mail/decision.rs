//! Отдельный закрытый опыт. Нет разрешений для пользовательских документов,
//! кликов по рабочему столу и сетевых вызовов. Ввод только в это тестовое окно.
use super::super::autoplay::policy::{Answer, Policy, ACTIONS};
use super::*;
use crate::deskwork::edge::Download;

type Goal = (u8, bool, bool);
const MAIN: Goal = (5, true, true);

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
    let agent = Policy::start(&lab.app.root).unwrap();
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
        let answer = agent.decide(&png, goal, || Ok(())).unwrap();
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

// Проверяем обычный, поставляемый с клиентом режим. Никаких команд после
// разрешения на одну цель. Стенд записывает готовые кадры внешнего окна.
pub(super) fn app(lab: Lab, receipt: Download, message: Vec<u8>) {
    app_goal(lab, receipt, message, MAIN);
}

pub(super) fn app_goal(mut lab: Lab, receipt: Download, message: Vec<u8>, goal: Goal) {
    let start = Instant::now();
    lab.log("goal", json!(goal));
    let expected = (7 ^ goal.0).count_ones() as u8 + 2 + 2 * (goal.1 as u8 + goal.2 as u8);
    let mut n = 0;
    loop {
        assert!(
            start.elapsed() < Duration::from_secs(95),
            "Панель не ответила"
        );
        lab.tick(vec![], None, None);
        let panel = lab
            .app
            .work
            .rehearsal
            .as_ref()
            .expect("Нужен переход в учебную панель");
        let (step, answer, status, png) = panel.observed();
        if !panel.active() {
            assert_eq!(step, expected, "{status}");
            let prefix = if goal.2 {
                "Книга и черновик проверены."
            } else {
                "Книга проверена."
            };
            assert!(status.starts_with(prefix), "{status}");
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
            eprintln!("{} мс, {}: {}", start.elapsed().as_millis(), n + 1, status);
            lab.log("adapter", event);
            lab.save_frame("shown", vec![]);
            n = step;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert_eq!(n, expected);
    assert_eq!(fs::read(&receipt.path).unwrap(), message);
    let folder = receipt.path.with_file_name(crate::file_copy::sheet::FOLDER);
    assert_eq!(
        fs::read_dir(&folder).unwrap().count(),
        1 + usize::from(goal.2)
    );
    envelope::copy_checked(
        &folder.join("Вложение — сверка 01.xlsx"),
        &lab.scene.join("Новая книга.xlsx"),
        2 << 20,
    );
    if goal.2 {
        envelope::copy_checked(
            &folder.join("Черновик сверки 01.eml"),
            &lab.scene.join("Новый черновик.eml"),
            1 << 20,
        );
    }
    lab.log(
        "checked",
        json!({"source_unchanged":true,"embedded":goal.2,"user_inputs":0}),
    );
}
