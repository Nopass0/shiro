use super::super::tests::{root, Fixture};
use super::*;
use sha2::{Digest, Sha256};
use std::fs;

// Создаём одноразовые учебные вложения через генератор теста, вне policy.
// Данные на вход поступают точно так же, как после скачивания из Edge.
fn temporary(seed: u32, goal: Goal) -> (Fixture, Task) {
    let (dir, file) = sample_download(seed);
    (
        dir,
        Task {
            root: root(),
            file,
            goal,
            cancel: Halt::default(),
            global: Halt::default(),
        },
    )
}

pub(in crate::deskwork::sheet) fn sample_download(seed: u32) -> (Fixture, Download) {
    let dir = Fixture::new();
    let path = dir.first().with_file_name("Загруженный черновик.eml");
    let root = root();
    let out=Command::new(crate::deskwork::edge::python(&root).unwrap()).args(["-I","-B","-X","utf8","-c",r#"
import sys
sys.path.insert(0,'.')
from bench.office_envelope_verify import Files
from bench.office_web.artifacts import document, draft, workbook
from bench.office_web.records import BOOK, REPORT, create_case
from bench.office_web.verify import truth
files=Files()
case=create_case(int(sys.argv[1]),files)
_,rows=truth(case,files)
book=workbook(case.group,rows[1:-1])
html=document(case.group,rows[1:-1],(case.heading,rows[1][0],rows[-1][-1],True,True))
sys.stdout.buffer.write(draft(case.last_approved(),"Приложены результаты учебной смены.",[(BOOK,book),(REPORT,html)]))
"#]).arg(seed.to_string()).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let digest = crate::local::sha256_hex(Sha256::digest(&out.stdout).into());
    fs::write(&path, &out.stdout).unwrap();
    (dir, Download { path, digest })
}

fn answer(page: &str, action: usize, read: bool, mask: u8) -> Answer {
    Answer {
        frame: "0".repeat(64),
        action,
        page: page.to_owned(),
        selected: mask,
        score: 0.99,
        point: (action != 0).then_some([21, 43]),
        read,
        vision_ms: 80.,
        predict_us: 250.,
    }
}

#[test]
fn guard_matches_only_requested_outputs_and_fields() {
    assert!(!allowed(&answer("table", 6, false, 5), Goal::REVIEW));
    assert!(!allowed(&answer("table", 6, true, 7), Goal::REVIEW));
    assert!(allowed(&answer("table", 6, true, 5), Goal::REVIEW));
    assert!(!allowed(&answer("table", 3, true, 5), Goal::REVIEW));
    assert!(allowed(&answer("table", 4, true, 7), Goal::REVIEW));
    assert!(!allowed(&answer("table", 4, true, 7), Goal::BOOK));
    assert!(!allowed(&answer("book", 7, false, 0), Goal::BOOK));
    assert!(!allowed(&answer("letter", 8, false, 0), Goal::BOOK));
    assert!(!allowed(&answer("saved", 0, true, 0), Goal::BOOK));
    assert!(allowed(&answer("book", 0, false, 0), Goal::BOOK));
    assert!(!allowed(&answer("book", 0, true, 0), Goal::AMOUNT));
    assert!(allowed(&answer("saved", 0, true, 0), Goal::AMOUNT));
    assert!(!allowed(&answer("unknown", 10, true, 0), Goal::REVIEW));
    let path = Path::new("private").join("file.xlsx");
    assert_eq!(draft::shown(&path, true), "file.xlsx");
    assert_eq!(draft::shown(&path, false), path.display().to_string());
}

#[test]
fn private_panel_has_no_picker_or_drop_action() {
    let mut sheet = Sheet::default();
    sheet.training_only = true;
    for action in [Action::Pick, Action::Dropped("Другой.csv".into())] {
        sheet.expanded = true;
        sheet.start(&Context::default(), action);
        assert!(!sheet.active() && !sheet.expanded);
    }
}

#[test]
#[ignore = "Нужен локальный CPU runtime и учебные веса."]
fn rehearsal_closed_goals() {
    for (goal, seed) in [
        (Goal::REVIEW, 419956091),
        (Goal::BOOK, 501827329),
        (Goal::AMOUNT, 812617228),
    ] {
        let (_dir, task) = temporary(seed, goal);
        let original = fs::read(&task.file.path).unwrap();
        let mut chosen = vec![];
        let result = task.run(|screen| {
            let a = &screen.answer;
            chosen.push(a.action);
            eprintln!(
                "{goal:?} {} {} {:?}, {} мс",
                a.page, ACTIONS[a.action], a.point, a.vision_ms
            );
            Ok(())
        });
        let output = result.expect("Нужна завершённая ветвь");
        assert!(output.is_file());
        let folder = output.parent().unwrap();
        let files: Vec<_> = fs::read_dir(folder)
            .unwrap()
            .map(|v| v.unwrap().path())
            .collect();
        assert_eq!(files.len(), if goal == Goal::BOOK { 1 } else { 2 });
        assert_eq!(
            files
                .iter()
                .any(|f| f.extension().is_some_and(|e| e == "eml")),
            goal != Goal::BOOK
        );
        assert_eq!(chosen.last(), Some(&0));
        let (mask, inspect, mail) = goal.tokens();
        // Одно сохранение и завершение. Каждая правка требует одного нажатия,
        // просмотр документа и создание черновика добавляют по два.
        assert_eq!(
            chosen.len(),
            (7 ^ mask).count_ones() as usize + 2 + 2 * (inspect as usize + mail as usize)
        );
        assert_eq!(fs::read(&task.file.path).unwrap(), original);
    }
}

#[test]
#[ignore = "Нужен локальный CPU runtime и учебные веса."]
fn rehearsal_rechecks_permission_before_write() {
    for revoke in [0, 1, 2, 3] {
        let (_dir, task) = temporary(801956027, Goal::BOOK);
        let output = task
            .file
            .path
            .with_file_name(crate::file_copy::sheet::FOLDER);
        let mut revoked = false;
        let result = task.run(|screen| {
            if screen.answer.action == 6 {
                revoked = true;
                match revoke {
                    0 => task.global.interrupt(),
                    1 => task.cancel.stop(),
                    2 => fs::write(&task.file.path, b"changed").unwrap(),
                    _ => fs::create_dir(&output).unwrap(),
                }
            }
            Ok(())
        });
        assert!(revoked && result.is_err());
        if revoke == 3 {
            assert_eq!(fs::read_dir(&output).unwrap().count(), 0);
        } else {
            assert!(!output.exists());
        }
    }
}
