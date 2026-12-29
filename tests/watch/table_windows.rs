//! End-to-end checks of a known development example on a disposable Windows
//! desktop. The test plays the operator at each approval boundary. Only the
//! production code may move the pointer and issue button input.
use super::*;
use std::process::Stdio;

const RECORD: &str = "Смета 46354 | 21.08.2031 | 37 769,92 $";
const MISMATCH: usize = 3;
const SUBSTITUTION: usize = 4;
const SAMPLE: u32 = WM_APP + 333;
const GRADE: u32 = WM_APP + 334;
const SELECTED_ONCE: usize = 0x105; // one NM_CLICK, selected and correct
const CHANGED_ONLY: usize = 2; // hover triggered the edit, no selection

fn build_fixture(private: &Path) -> PathBuf {
    let exe = private.join("table.exe");
    assert!(!exe.exists());
    let compiler = Command::new("gcc")
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DUNICODE",
            "-finput-charset=UTF-8",
            "bench/window_compare_live.c",
            "-lcomctl32",
            "-lgdi32",
            "-o",
        ])
        .arg(&exe)
        .status()
        .expect("MinGW x64 required");
    assert!(compiler.success() && exe.is_file());
    exe
}

fn trace(owner: &Owned, win: &Target, expect_click: bool) -> Vec<[usize; 4]> {
    // Client-relative mouse messages only, recorded by the synthetic list
    // itself. No global cursor monitoring. Never used to propose a target.
    let samples: Vec<_> = (0..64)
        .map(|index| owner.read(win, SAMPLE, index))
        .take_while(|p| *p != 0)
        .map(|p| [p >> 24, (p >> 20) & 15, p & 1023, (p >> 10) & 1023])
        .collect();
    let buttons: Vec<_> = samples.iter().map(|p| p[1]).filter(|m| *m != 1).collect();
    if expect_click {
        assert_eq!(buttons, [2, 3], "expected one down/up pair");
    } else {
        assert!(buttons.is_empty(), "unexpected button input");
    }
    samples
}

// Verify a visible selection inside the proposed label. A blinking cursor
// or a change outside the row cannot stand in for the selected background.
fn label_changed(before: &Frame, after: &Frame, bounds: frame::Bounds) -> f32 {
    assert_eq!(before.rgb.dimensions(), after.rgb.dimensions());
    let [l, t, r, b] = before.region(bounds).unwrap();
    let mut changed = 0_u32;
    for y in t..b {
        for x in l..r {
            let a = before.rgb.get_pixel(x, y);
            let z = after.rgb.get_pixel(x, y);
            if a.0.iter().zip(z.0).any(|(v, w)| v.abs_diff(w) > 12) {
                changed += 1;
            }
        }
    }
    changed as f32 / ((r - l) * (b - t)) as f32
}

fn wait_for_proof(ctx: &Context, feed: &mut Watch, win: &Target, worker: &Worker) {
    let start = Instant::now();
    loop {
        pump(ctx, feed, win, worker);
        assert!(
            feed.active(),
            "lost test window: {:?} {}",
            feed.detached,
            feed.note
        );
        let session = feed.session.as_ref().unwrap();
        assert_eq!(session.win, *win);
        assert_eq!(session.goal, RECORD);
        if session.evidence.is_some() {
            draw_preview(ctx, feed, win, worker);
            let s = feed.session.as_ref().unwrap();
            let proof = s.evidence.as_ref().unwrap();
            match &proof.answer {
                Answer::Blocked(note) => {
                    eprintln!("Comparison gate {note}");
                    return;
                }
                Answer::Absent => panic!("missing evidence"),
                Answer::Found(_) if s.confirmation(Instant::now()).is_some() => return,
                Answer::Hint(..) if s.can_choose_row() => return,
                _ => (),
            }
        }
        assert!(start.elapsed() < TIMEOUT, "no visible, fresh proof");
        std::thread::sleep(Duration::from_millis(16));
    }
}

fn run_table(
    ctx: &Context,
    feed: &mut Watch,
    worker: &Worker,
    page: usize,
    exe: &Path,
    out: &Path,
) -> Value {
    let child = Owned(
        Command::new(exe)
            .arg(page.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let class = format!("ShiroCompareLive_{}", child.0.id());
    let (owner, win) = Owned::wait(child, "Shiro owned table", &class);
    assert_eq!(owner.selection(&win), 0);
    if page != 0 {
        feed.reselect(Some(worker));
        feed.selected_after_f8(&win);
    }
    assert!(feed.open && !feed.active() && !feed.permit);
    assert_eq!(feed.query, RECORD);
    feed.permit = true;
    // Independent capture of this synthetic window only. Keep for diagnostics
    // even when a safety gate correctly declines a later operation.
    let before = watch_capture(&win, &Halt::default()).unwrap();
    before
        .rgb
        .save(out.join(format!("table-{page}-before.png")))
        .unwrap();
    let started = Instant::now();
    let millis = || started.elapsed().as_millis() as u64;
    feed.begin(win.clone(), ctx);
    let original = feed.stream;
    wait_for_proof(ctx, feed, &win, worker);
    let preview = millis();
    let s = feed.session.as_ref().unwrap();
    assert!(s.manual() && s.review.is_none());
    let proof = s.evidence.as_ref().unwrap();
    assert!(before.unchanged_client(&proof.image));
    let preview_ocr = proof.ocr_ms;
    // F10 must be inert on both a hint and an initial mismatch.
    feed.approve(Instant::now(), Some(worker));
    let s = feed.session.as_ref().unwrap();
    assert!(s.clicked.is_none());
    assert_eq!(owner.selection(&win), 0);
    if page == MISMATCH {
        assert!(!s.can_choose_row());
        let Answer::Blocked(reason) = s.evidence.as_ref().unwrap().answer else {
            panic!("proposed a list row with an incorrect amount");
        };
        assert!(
            reason.contains("Сумма отличается"),
            "expected mismatched amount, got {reason}"
        );
        assert!(trace(&owner, &win, false).is_empty());
        feed.reselect(Some(worker));
        return json!({"page":page,"preview_ms":preview,"preview_ocr_ms":preview_ocr,
            "clicks":0,"result":"mismatch","reason":reason});
    }
    assert!(s.can_choose_row());
    feed.session.as_mut().unwrap().choose_row(&mut feed.stream);
    feed.note.clear();
    let review_stream = feed.stream;
    assert_ne!(review_stream, original);
    assert!(feed
        .session
        .as_ref()
        .unwrap()
        .confirmation(Instant::now())
        .is_none());
    wait_for_proof(ctx, feed, &win, worker);
    let verified = millis();
    let s = feed.session.as_ref().unwrap();
    let proof = s.evidence.as_ref().unwrap();
    let Answer::Found(hit) = &proof.answer else {
        panic!("no verified list selection");
    };
    assert!(before.unchanged_client(&proof.image));
    let fields = hit.compared.expect("expected date and amount");
    assert_eq!(proof.fields, Some(fields));
    let boxes = [hit.bounds, fields[0], fields[1]];
    assert_eq!(s.review.as_ref().unwrap().boxes, boxes);
    let (verify_ocr, score) = (proof.ocr_ms, hit.score);
    assert_eq!(owner.selection(&win), 0);
    // Start mouse telemetry. Only the last page mutates on hover.
    assert_eq!(owner.read(&win, SHOW_CASE, 0), 1);
    let press = millis();
    feed.approve(Instant::now(), Some(worker));
    assert!(feed.session.as_ref().unwrap().clicked.is_some());
    while feed.session.as_ref().is_some_and(|s| s.clicked.is_some()) {
        pump(ctx, feed, &win, worker);
        assert!(millis() - press < 8_000, "click did not finish");
        std::thread::sleep(Duration::from_millis(10));
    }
    let sent = millis();
    let positive = page < MISMATCH;
    let mut status = owner.selection(&win);
    // Selection may be visible on button down before NM_CLICK on button up.
    while positive && (status >> 8) == 0 && millis() - sent < 1000 {
        std::thread::sleep(Duration::from_millis(15));
        status = owner.selection(&win);
    }
    let mut after = watch_capture(&win, &Halt::default()).unwrap();
    let mut delta = label_changed(&before, &after, boxes[0]);
    while positive && delta < 0.20 && millis() - sent < 1000 {
        std::thread::sleep(Duration::from_millis(40));
        after = watch_capture(&win, &Halt::default()).unwrap();
        delta = label_changed(&before, &after, boxes[0]);
    }
    let observed = millis();
    after
        .rgb
        .save(out.join(format!("table-{page}-after.png")))
        .unwrap();
    assert_eq!(owner.selection(&win), status);
    assert!(before.rgb != after.rgb, "no visible change");
    assert_eq!(
        status,
        if positive {
            SELECTED_ONCE
        } else {
            CHANGED_ONLY
        }
    );
    let samples = trace(&owner, &win, positive);
    // The unscaled child fills the client and has no non-client border.
    // The actual button pair or vetoed hover must hit the proposed label.
    for (i, [l, t, r, b]) in boxes.iter().copied().enumerate() {
        let x = ((l + r) * 0.5 * before.rgb.width() as f32) as usize;
        let y = ((t + b) * 0.5 * before.rgb.height() as f32) as usize;
        assert!(x < 1024 && y < 1024);
        let point = (i << 20) | (y << 10) | x;
        assert_eq!(
            owner.read(&win, GRADE, point),
            1,
            "field {i} missed its cell"
        );
    }
    let [left, top, right, bottom] = boxes[0];
    let on_label = |event: &[usize; 4]| {
        let x = event[2] as f32 / before.rgb.width() as f32;
        let y = event[3] as f32 / before.rgb.height() as f32;
        left <= x && x < right && top <= y && y < bottom
    };
    let mut result = json!({"page":page,"preview_ms":preview,"preview_ocr_ms":preview_ocr,
        "verified_ms":verified,"verify_ocr_ms":verify_ocr,"approval_ms":press,
        "completion_ms":sent,"observed_ms":observed,"boxes":boxes,"confidence":score,
        "clicks":status >> 8,"events":samples,"graded_cells":3,"changed_label_fraction":delta});
    if positive {
        assert!(delta >= 0.20, "no visible row selection");
        assert!(samples.iter().filter(|p| p[1] != 1).all(on_label));
        assert!(!feed.active() && !feed.permit);
        result["result"] = json!("selected");
    } else {
        assert_eq!(page, SUBSTITUTION);
        assert!(
            samples.iter().any(|p| p[1] == 1 && on_label(p)),
            "hover never reached label"
        );
        assert_ne!(feed.stream, review_stream);
        wait_for_proof(ctx, feed, &win, worker);
        let s = feed.session.as_ref().unwrap();
        assert!(s.rechecked && s.review.is_none() && s.manual() && !s.can_choose_row());
        let Answer::Blocked(reason) = s.evidence.as_ref().unwrap().answer else {
            panic!("offered a replaced amount");
        };
        assert!(
            reason.contains("Сумма отличается"),
            "unexpected reason {reason}"
        );
        feed.approve(Instant::now(), Some(worker));
        assert_eq!(owner.selection(&win), CHANGED_ONLY);
        let _ = trace(&owner, &win, false);
        result["result"] = json!("substitution");
        result["reason"] = json!(reason);
        result["reread_ms"] = json!(millis());
        feed.reselect(Some(worker));
    }
    result
}

#[test]
#[ignore = "uses real clicks in dedicated child windows on a disposable Windows desktop"]
fn compare_live_windows_win32() {
    let (ctx, worker, out, private) = lab();
    let exe = build_fixture(&private);
    let mut feed = Watch::default();
    feed.open = true;
    feed.query = RECORD.into();
    feed.hint = true;
    feed.form = Some(FormRole::Compare);
    let mut pages = Vec::new();
    for page in 0..=SUBSTITUTION {
        eprintln!("Controlled list {page}");
        let result = run_table(&ctx, &mut feed, &worker, page, &exe, &out);
        eprintln!("List {result}");
        pages.push(result);
    }
    feed.close(Some(&worker));
    assert!(feed.query.is_empty() && !feed.permit);
    drop(worker);
    fs::remove_file(exe).unwrap();
    let report = json!({
        "development":true,"synthetic":true,"reference":RECORD,"pages":pages,
        "events":"milliseconds since arming, kind (1 move, 2 down, 3 up), list x, list y",
        "approval":"Watch::approve called by test after rendering egui proof",
        "input":"Windows SendInput from the real client click path"
    });
    fs::write(
        out.join("table.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
}
