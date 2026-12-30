//! Pure transitions and bounded executor tests. No desktop, input or audio.
use super::board_transition;
use crate::{
    desktop::{BoardReply, BoardStep, Halt, Lane, Snapshot, Target},
    motor::Motor,
    State,
};
use serde_json::{json, Value};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

fn state(id: u64) -> State {
    let win = Target {
        handle: 225,
        pid: 678,
        app: "ShiroBlocks.exe".into(),
        class: "ShiroBlockLab".into(),
        rect: [-882, 35, 0, 907],
        title: "Мастерская · Задания мышью".into(),
    };
    State {
        id,
        pix: true,
        practice_fast: true,
        target: Some(win.clone()),
        shot: Some(Snapshot {
            field_checked: false,
            editor: None,
            win,
            protected: false,
            via: "RGB".into(),
            focus: "none".into(),
            nodes: vec![],
            // Only the metadata crosses this boundary. Python already checked
            // pixels and the native input worker will inspect the live board.
            pixels: Some("mock".into()),
        }),
        ..State::default()
    }
}

fn event(id: u64, left: u64, retry: bool) -> Value {
    let mut reply = json!({"id":id,"route":"board","source":"board",
        "board":{"kind":"cards","total":4,"left":left,"placed":4-left,"retry":retry},
        "status":if left==0{"done"}else{"confirm"}});
    if left > 0 {
        let y = 0.12 + 0.16 * left as f64;
        reply["silent"] = json!(id > 1);
        reply["action"] = json!({"op":33,"proof":"board","gesture_ms":5600,
            "point":[0.2,y],"end":[0.8,y],
            "source_box":[0.15,y-0.05,0.25,y+0.05],
            "target_box":[0.75,y-0.05,0.85,y+0.05]});
    }
    reply
}
fn advance(m: &mut Motor, id: u64, left: u64, retry: bool, prior: Option<&BoardStep>) -> BoardStep {
    let BoardReply::Next(step) =
        board_transition(&state(id), m, &event(id, left, retry), prior).unwrap()
    else {
        panic!()
    };
    step
}

#[test]
fn slip_updates_before_retry_and_success_includes_final_drop() {
    let mut m = Motor::new(None);
    let mut step = advance(&mut m, 1, 4, false, None);
    assert!((step.distance - 529.2).abs() < 0.01);
    assert_eq!(step.action.gesture_ms, 76);
    assert_eq!(m.counts(), [0, 0]);
    step = advance(&mut m, 2, 4, true, Some(&step));
    assert!((175..=200).contains(&step.action.gesture_ms));
    assert_eq!(m.counts(), [0, 1]);
    for left in (1..4).rev() {
        step = advance(&mut m, 6 - left, left, false, Some(&step));
        assert!(step.repaired && !step.retry && step.action.gesture_ms >= 175);
    }
    assert!(matches!(
        board_transition(&state(6), &mut m, &event(6, 0, false), Some(&step)).unwrap(),
        BoardReply::Complete
    ));
    assert_eq!(m.counts(), [4, 1]);
    assert_eq!(m.predict("puzzle", 540., true), 76);
    m.reset();
    assert_eq!(m.counts(), [0, 0]);
    assert_eq!(m.predict("cards", 540., true), 76);
    let mut normal = state(1);
    normal.practice_fast = false;
    let BoardReply::Next(step) =
        board_transition(&normal, &mut m, &event(1, 4, false), None).unwrap()
    else {
        panic!()
    };
    assert_eq!(step.action.gesture_ms, 188);
}

#[test]
fn second_slip_even_at_a_later_position_is_not_authorized() {
    let mut m = Motor::new(None);
    let first = advance(&mut m, 1, 4, false, None);
    let retry = advance(&mut m, 2, 4, true, Some(&first));
    assert!(board_transition(&state(3), &mut m, &event(3, 4, true), Some(&retry)).is_err());
    let next = advance(&mut m, 3, 3, false, Some(&retry));
    assert!(board_transition(&state(4), &mut m, &event(4, 3, true), Some(&next)).is_err());
    assert_eq!(m.counts(), [1, 1]);
}

#[test]
fn stale_or_unverified_receipts_never_teach_or_execute() {
    let mut m = Motor::new(None);
    let p = advance(&mut m, 1, 4, false, None);
    let reject = |m: &mut Motor, s: &State, v: Value| {
        assert!(board_transition(s, m, &v, Some(&p)).is_err(), "{v}");
        assert_eq!(m.counts(), [0, 0]);
        assert_eq!(m.predict("cards", 300., true), 76);
    };
    let s = state(2);
    for (path, replacement) in [
        ("/route", json!("action")),
        ("/source", json!("model")),
        ("/id", Value::Null),
        ("/id", json!(1)),
        ("/status", json!("done")),
        ("/silent", json!(false)),
        ("/board/total", json!(9)),
        ("/board/kind", json!("jigsaw")),
        ("/board/left", json!(3)),
        ("/board/placed", json!(1)),
        ("/board/retry", json!(1)),
        ("/action/end/0", json!(0.801)),
        ("/action/point/0", json!(0.201)),
        ("/action/source_box/0", json!(0.151)),
        ("/action/target_box/0", json!(0.751)),
        ("/action/op", json!(2)),
        ("/action/proof", json!("OCR")),
    ] {
        let mut v = event(2, 4, true);
        *v.pointer_mut(path).unwrap() = replacement;
        reject(&mut m, &s, v);
    }
    for v in [
        event(2, 4, false),
        event(2, 2, false),
        event(2, 0, false),
        event(2, 3, true),
    ] {
        reject(&mut m, &s, v);
    }
    let mut repeated = event(2, 3, false);
    repeated["action"] = event(2, 4, false)["action"].clone();
    reject(&mut m, &s, repeated);
    assert!(board_transition(&state(1), &mut m, &event(1, 4, true), None).is_err());
    for case in 0..11 {
        let mut changed = state(2);
        match case {
            0 => changed.pix = false,
            1 => changed.pending = true,
            2 => changed.demo = true,
            3 => changed.shot = None,
            4 => changed.shot.as_mut().unwrap().protected = true,
            5 => changed.shot.as_mut().unwrap().pixels = None,
            6 => changed.shot.as_mut().unwrap().via = "UIA".into(),
            7 => changed.target.as_mut().unwrap().rect[0] += 1,
            8 => {
                changed.target.as_mut().unwrap().pid += 1;
                changed.shot.as_mut().unwrap().win.pid += 1;
            }
            9 => changed.halt.interrupt(),
            _ => changed.target = None,
        }
        reject(&mut m, &changed, event(2, 4, true));
        reject(&mut m, &changed, event(2, 3, false));
    }
    let unknown = json!({"id":2,"route":"board","source":"board","status":"ask"});
    assert!(matches!(
        board_transition(&s, &mut m, &unknown, Some(&p)),
        Ok(BoardReply::Uncertain)
    ));
    assert_eq!(m.counts(), [0, 0]);
}

const WAIT: Duration = Duration::from_secs(3);

#[test]
fn bounded_lane_reuses_one_thread_and_repaints_after_each_delivery() {
    let (notify, rx) = mpsc::channel();
    let lane = Lane::new(move || notify.send(()).unwrap());
    let halt = Halt::default();
    let (started, ready) = mpsc::channel();
    let (go, pause) = mpsc::channel();
    lane.submit(halt.clone(), move |_| {
        started.send(()).unwrap();
        pause.recv_timeout(WAIT).unwrap();
        thread::current().id()
    })
    .unwrap();
    ready.recv_timeout(WAIT).unwrap();
    lane.submit(halt.clone(), |_| thread::current().id())
        .unwrap();
    assert!(lane
        .submit(halt.clone(), |_| thread::current().id())
        .is_err());
    go.send(()).unwrap();
    rx.recv_timeout(WAIT).unwrap();
    let owner = lane.poll().unwrap();
    assert_ne!(owner, thread::current().id());
    rx.recv_timeout(WAIT).unwrap();
    assert_eq!(owner, lane.poll().unwrap());
    for _ in 0..24 {
        lane.submit(halt.clone(), |_| thread::current().id())
            .unwrap();
        rx.recv_timeout(WAIT).unwrap();
        assert_eq!(owner, lane.poll().unwrap());
    }
}

#[test]
fn interrupt_revokes_running_and_pending_work_before_next_generation() {
    let (started, ready) = mpsc::channel();
    let (go, pause) = mpsc::channel();
    let lane = Lane::new(|| {});
    let halt = Halt::default();
    let executed = Arc::new(AtomicBool::new(false));
    let flag = executed.clone();
    lane.submit(halt.clone(), move |token| {
        started.send(()).unwrap();
        pause.recv_timeout(WAIT).unwrap();
        assert!(token.check().is_err());
    })
    .unwrap();
    ready.recv_timeout(WAIT).unwrap();
    lane.submit(halt.clone(), move |_| flag.store(true, Ordering::SeqCst))
        .unwrap();
    halt.interrupt();
    assert!(lane.submit(halt, |_| {}).is_err());
    go.send(()).unwrap();
    drop(lane);
    assert!(!executed.load(Ordering::SeqCst));
}

#[test]
#[ignore = "Replay verified Python replies prepared with tests/motor/receipts.py"]
fn python_motor_receipts() {
    let path = std::env::var_os("SHIRO_MOTOR_RECEIPTS").unwrap();
    let records: Vec<Vec<Value>> =
        serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
    assert!(!records.is_empty());
    let mut completed = 0;
    for row in &records {
        let mut prior = None;
        let mut m = Motor::new(None);
        for (i, v) in row.iter().enumerate() {
            let step = board_transition(&state(i as u64 + 1), &mut m, v, prior.as_ref()).unwrap();
            match step {
                BoardReply::Next(next) => {
                    assert!(if next.repaired {
                        (175..=200).contains(&next.action.gesture_ms)
                    } else {
                        next.action.gesture_ms == 76
                    });
                    prior = Some(next);
                }
                BoardReply::Complete => {
                    assert_eq!(i + 1, row.len());
                    completed += 1;
                }
                BoardReply::Uncertain => assert_eq!(i + 1, row.len()),
            }
        }
        assert_eq!(
            m.counts(),
            match row.last().unwrap()["status"].as_str().unwrap() {
                "done" => [9, 1],
                "ask" if row.len() == 2 => [0, 0],
                "ask" => [0, 1],
                "confirm" => [1, 1],
                _ => panic!(),
            }
        );
    }
    assert_eq!(completed, 9);
    eprintln!(
        "{} chains, {} receipts, {completed} boards completed",
        records.len(),
        records.iter().map(Vec::len).sum::<usize>()
    );
}

#[test]
fn failed_desktop_inspection_also_revokes_screenshot_permission() {
    let (_ctx, mut app) = crate::pages::layout_tests::fixture(crate::Page::Desk);
    app.state = state(7);
    app.state.pending = true;
    app.state.pix = true;
    assert!(app.state.target.is_some());
    app.inspected(crate::Inspected {
        id: 7,
        message: json!({"cmd":"advance","id":7}),
        result: Err("Тест смены фокуса".into()),
    });
    assert!(app.state.target.is_none() && !app.state.pix && app.state.shot.is_none());
}
