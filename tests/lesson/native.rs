//! Isolated Windows test desktop only. One external form per trial. The test
//! approves exact expected proposals. It never supplies coordinates or field
//! contents to the remote observer. Test evidence contains only fake names.
use crate::desktop::{self, Action, Halt, Snapshot, Target, CLICK, TYPE};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, Command, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};
use windows::Win32::UI::HiDpi::{
    SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};

pub(crate) struct AutoClose(Child);
impl Drop for AutoClose {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn direct() -> bool {
    std::env::var("SHIRO_REQUEST_TEST").as_deref() == Ok("yes")
}

struct Planner {
    stdin: std::process::ChildStdin,
    stdout: BufReader<std::process::ChildStdout>,
    child: AutoClose,
}

impl Planner {
    fn init() -> Self {
        let mut child = AutoClose(
            Command::new("python")
                .args([
                    "-u",
                    "-m",
                    if direct() {
                        "bench.request_probe"
                    } else {
                        "bench.lesson_probe"
                    },
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut p = Self {
            stdin: child.0.stdin.take().unwrap(),
            stdout: BufReader::new(child.0.stdout.take().unwrap()),
            child,
        };
        let reply = p.receive();
        if direct() {
            assert_eq!(reply["mode"], "direct");
        } else {
            assert_eq!(reply["fields"], json!(["имя", "город"]));
        }
        p
    }
    fn receive(&mut self) -> Value {
        let mut reply = String::new();
        if self.stdout.read_line(&mut reply).unwrap() == 0 {
            panic!("planner quit {:?}", self.child.0.try_wait());
        }
        serde_json::from_str(&reply).unwrap()
    }
    fn predict(&mut self, request: Value) -> Value {
        writeln!(self.stdin, "{request}").unwrap();
        self.stdin.flush().unwrap();
        self.receive()
    }
}

const FIXTURE: &str = "Participant.exe";
const LABELS: [&str; 3] = ["Имя", "Город", "Подпись"];

pub(crate) fn attach(folder: &Path, test: usize) -> (AutoClose, Target) {
    let prior = folder.join(format!("judge-{test}.txt"));
    if prior.exists() {
        fs::remove_file(prior).unwrap();
    }
    let mut child = AutoClose(
        Command::new(folder.join(FIXTURE).canonicalize().unwrap())
            .arg(test.to_string())
            .current_dir(folder)
            .spawn()
            .unwrap(),
    );
    for _ in 0..240 {
        if let Ok(t) = desktop::foreground() {
            if t.pid == child.0.id()
                && t.app.eq_ignore_ascii_case(FIXTURE)
                && t.title == format!("Практикум · карточка участника {test}")
                && t.class.starts_with("WindowsForms")
                && folder.join(format!("judge-{test}.txt")).exists()
            {
                sleep(Duration::from_millis(160));
                return (child, t);
            }
        }
        assert!(child.0.try_wait().unwrap().is_none());
        sleep(Duration::from_millis(40));
    }
    panic!("could not attach the child form");
}

pub(crate) fn check_frame(folder: &Path, test: usize, step: usize, s: &Snapshot) {
    assert_eq!(desktop::foreground().unwrap(), s.win);
    assert!(!s.protected);
    let file = folder.join(format!("frame-{test}-{step}.png"));
    desktop::fixture_pixels(&s.win).unwrap().save(file).unwrap();
    assert_eq!(s.via, "UI Automation");
    if step % 2 == 1 && s.nodes.len() == 1 {
        let n = &s.nodes[0];
        assert_eq!(n.label, LABELS[step / 2]);
        assert!(n.enabled && !n.sensitive && n.role == "entry" && n.source == "uia");
        return;
    }
    for label in LABELS {
        assert!(
            s.nodes
                .iter()
                .any(|n| n.role == "entry" && n.enabled && n.label == label && n.source == "uia"),
            "missing {label}, {:?}",
            s.nodes
        );
    }
}
pub(crate) fn judge(folder: &Path, test: usize) -> String {
    fs::read_to_string(folder.join(format!("judge-{test}.txt"))).unwrap()
}

fn exercise(folder: &Path, brain: &mut Planner, test: usize, names: [&str; 2]) -> Value {
    let (_child, win) = attach(folder, test);
    let halt = Halt::default();
    let signature = names.join(", ");
    let args = [names[0], names[1], signature.as_str()];
    let text = format!(
        "В графу «Имя» впиши, пожалуйста, «{}», затем в графу «Город» давай внесём «{}», потом в строку «Подпись» нужно напечатать «{}».",
        args[0], args[1], args[2]
    );
    let mut trace = Vec::new();
    let mut screen = desktop::inspect(win.clone(), false, halt.clone()).unwrap();
    let mut blocked = None;
    let mut checks = 0;
    for step in 0..=6 {
        check_frame(folder, test, step, &screen);
        let mut request = json!({"screen":&screen});
        if step == 0 {
            if direct() {
                request["text"] = json!(text);
            } else {
                request["values"] = json!(names);
            }
        }
        let then = Instant::now();
        let result = brain.predict(request);
        let latency = then.elapsed().as_micros();
        eprintln!(
            "Form {test} step {step} {} {} µs",
            result["text"], result["decision_us"]
        );
        assert!(
            result["network_goals"]
                .as_array()
                .is_some_and(|g| !g.is_empty() && g.iter().all(|x| x == 3)),
            "{result}"
        );
        if direct() {
            let reads = result["read"].as_array().unwrap();
            if step == 0 {
                assert_eq!(reads.len(), 4, "{result}");
                assert_eq!(reads[0][0], text);
                assert!(reads[1..].iter().all(|pair| pair[1] == 3));
            } else {
                assert!(reads.is_empty());
            }
            if step < 6 {
                assert!(
                    matches!(result["source"].as_str(), Some("joint" | "tokens")),
                    "{result}"
                );
            }
        }
        if step == 6 {
            assert_eq!(result["status"], "done");
            assert!(result.get("action").is_none());
            assert_eq!(checks, 3);
            break;
        }
        assert_eq!(result["status"], "confirm", "{result}");
        let proposal = &result["action"];
        let a: Action = serde_json::from_value(proposal.clone()).unwrap();
        let label = LABELS[step / 2];
        assert_eq!(a.label, label);
        if step % 2 == 0 {
            assert_eq!(a.op, CLICK);
            assert_eq!(a.proof, "uia");
            let [x, y] = a.point.unwrap();
            assert!(screen.nodes.iter().any(|n| n.label == label
                && n.role == "entry"
                && n.bounds[0] < x
                && x < n.bounds[2]
                && n.bounds[1] < y
                && y < n.bounds[3]));
        } else {
            assert_eq!(a.op, TYPE);
            assert_eq!(a.proof, "lesson-edit");
            assert_eq!(a.arg, args[step / 2]);
        }
        assert_eq!(desktop::foreground().as_ref(), Ok(&win));
        desktop::profile_start();
        let start = Instant::now();
        let input = desktop::perform(Some(screen), a, halt.clone());
        let perform_us = start.elapsed().as_micros();
        let ticks = desktop::profile_finish();
        trace.push(
            json!({"step":step,"proposal":proposal,"plan":result["plan"],"source":result["source"],
            "read":result["read"], "network_goals":result["network_goals"],"decision_us":result["decision_us"],
            "with_pipe_us":latency,"perform_us":perform_us, "trace_us":ticks}),
        );
        if ((test == 3 || test == 4) && step == 0) || (test == 5 && step == 1) {
            let why = input.expect_err("unverified input was accepted");
            if test == 5 {
                assert!(why.starts_with("Точный результат"), "{why}");
            } else {
                assert!(why.starts_with("Не вижу"), "{why}");
            }
            blocked = Some(why);
            sleep(Duration::from_millis(120));
            let screen = desktop::inspect(win.clone(), false, halt.clone()).unwrap();
            check_frame(folder, test, step + 1, &screen);
            break;
        }
        screen = match input.unwrap() {
            None => panic!("every lesson step requires an independent receipt"),
            Some(post) => {
                assert_eq!(post.field_checked, step % 2 == 1);
                checks += usize::from(post.field_checked);
                post
            }
        };
    }
    let actual = judge(folder, test);
    let expected = match test {
        3 => "1|||".into(),
        4 => "1|Другое значение||".into(),
        5 => format!("1|{}||", names[0].chars().take(2).collect::<String>()),
        _ => format!("3|{}|{}|{}", args[0], args[1], args[2]),
    };
    assert_eq!(actual, expected);
    assert_eq!(blocked.is_some(), test >= 3);
    let mut outcome = json!({"test":test,"actions":trace,"native_checks":checks,"observed":actual,"stop":blocked});
    if direct() {
        let control = brain.predict(json!({"ablate": text}));
        let base = control["base"].as_array().unwrap();
        assert_eq!(base.len(), 3);
        assert!(base
            .iter()
            .enumerate()
            .all(|(idx, row)| row[1] != 3 && row[0] == outcome["actions"][0]["read"][idx + 1][0]));
        outcome["request"] = json!(text);
        outcome["baseline"] = control["base"].clone();
    }
    outcome
}

#[test]
#[ignore = "Runs SendInput on a disposable Windows test desktop with the bundled fixture"]
fn real_controls_with_swapped_focus_and_truncated_text() {
    assert_eq!(
        std::env::var("SHIRO_TEST_PARTICIPANT").as_deref(),
        Ok("yes")
    );
    unsafe {
        let _ = SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let folder = Path::new("staging/lessons");
    assert!(folder.join(FIXTURE).is_file());
    let mut brain = Planner::init();
    let names = [
        ["Ника", "Рязань"],
        ["Илья", "Орёл"],
        ["Роза", "Ростов-на-Дону"],
        ["Жанна", "Киров"],
        ["Никита", "Омск"],
        ["Лидия", "Пенза"],
    ];
    // Counterbalance startup effects. Same hardware/process, same six
    // layouts and same approval gates. Each row starts a fresh child.
    let mut pairs = Vec::new();
    for mode in [0, 1, 1, 0].into_iter().filter(|_| !direct()) {
        desktop::compare_tree_calls(mode == 1);
        let _client = desktop::keep_automation().unwrap();
        for test in 0..3 {
            let values = names[test];
            let summary = exercise(folder, &mut brain, test, values);
            pairs.push(json!({"client":true, "narrow":mode==1, "case":summary}));
        }
        fs::write(
            folder.join("paired.json"),
            serde_json::to_string_pretty(&pairs).unwrap(),
        )
        .unwrap();
    }
    desktop::compare_tree_calls(true);
    let _client = desktop::keep_automation().unwrap();
    let mut reports = vec![];
    for (test, values) in names.into_iter().enumerate() {
        reports.push(exercise(folder, &mut brain, test, values));
        fs::write(
            folder.join("trace.json"),
            serde_json::to_string_pretty(&reports).unwrap(),
        )
        .unwrap();
    }
}
