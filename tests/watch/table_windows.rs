//! End-to-end checks of a known development example on a disposable Windows
//! desktop. The test plays the operator at each approval boundary. Only the
//! production code may move the pointer and issue button input.
use super::*;
use std::process::Stdio;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_LBUTTON};

const RECORD: &str = "Смета 46354 | 21.08.2031 | 37 769,92 $";
const TRAINING: [&str; 3] = [
    "Invoice 22844 | 2026-06-23 | 91 423,32",
    "Parcel 78791 | 22.10.2031 | 12 982,61",
    RECORD,
];
const REPLAY: [&str; 8] = [
    "Пакет 42779 | 2021-01-14 | 62 027,72 $",
    "Parcel 14314 | 2027-11-07 | 25 368,59 €",
    "Смета 72123 | 2028-04-21 | 67 475,71 €",
    "Invoice 64206 | 2020-03-18 | 54 296,09 €",
    "Пакет 78503 | 05.08.2030 | 26 268,49",
    "Parcel 21412 | 06.04.2021 | 29 368,50",
    "Смета 76947 | 28.04.2025 | 29 865,90",
    "Invoice 60631 | 11.06.2022 | 34 289,22",
];
// New list pages use a separate deterministic seed range. Only the
// operator prompt is available to Watch. No expected position is fed in.
const HOLDOUT: [&str; 8] = [
    "Пакет 73594 | 2030-05-12 | 93 044,72",
    "Parcel 41668 | 2027-10-25 | 70 667,82",
    "Смета 65424 | 2025-06-05 | 80 558,07",
    "Invoice 47625 | 2028-04-13 | 40 154,28",
    "Пакет 26191 | 03.04.2024 | 53 499,47",
    "Parcel 13260 | 24.01.2031 | 57 193,08 $",
    "Смета 24190 | 11.05.2028 | 59 733,69 $",
    "Invoice 41524 | 19.01.2032 | 52 781,39 $",
];
fn record_for(page: usize) -> &'static str {
    match page {
        5..=13 => TRAINING[(page - 5) / 3],
        18..=41 => REPLAY[(page - 18) / 3],
        42..=65 => HOLDOUT[(page - 42) / 3],
        _ => RECORD,
    }
}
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

fn trace(owner: &Owned, win: &Target) -> Vec<[usize; 4]> {
    // Client-relative mouse messages only, recorded by the synthetic list
    // itself. No global cursor monitoring. Never used to propose a target.
    (0..64)
        .map(|index| owner.read(win, SAMPLE, index))
        .take_while(|p| *p != 0)
        .map(|p| [p >> 24, (p >> 20) & 15, p & 1023, (p >> 10) & 1023])
        .collect()
}

fn released() -> bool {
    // A native ListView may consume WM_LBUTTONUP in its own tracking loop,
    // without delivering it to the subclass. Check the physical left button
    // independently of NM_CLICK and never synthesize a missing notification.
    unsafe { GetAsyncKeyState(i32::from(VK_LBUTTON.0)) >= 0 }
}

fn check_buttons(samples: &[[usize; 4]], expected: bool) {
    let buttons: Vec<_> = samples.iter().map(|p| p[1]).filter(|m| *m != 1).collect();
    assert!(released(), "left button still held");
    if expected {
        assert!(
            buttons == [2] || buttons == [2, 3],
            "unexpected list events {buttons:?}"
        );
    } else {
        assert!(buttons.is_empty(), "unexpected list press");
    }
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

fn wait_for_proof(ctx: &Context, feed: &mut Watch, win: &Target, worker: &Worker) -> bool {
    let start = Instant::now();
    loop {
        pump(ctx, feed, win, worker);
        if !feed.active() {
            return false;
        }
        let session = feed.session.as_ref().unwrap();
        assert_eq!(session.win, *win);
        assert_eq!(session.goal, feed.query);
        if session.evidence.is_some() {
            draw_preview(ctx, feed, win, worker);
            let s = feed.session.as_ref().unwrap();
            let proof = s.evidence.as_ref().unwrap();
            match &proof.answer {
                Answer::Blocked(note) => {
                    eprintln!("Comparison gate {note}");
                    return true;
                }
                Answer::Absent => return false,
                Answer::Found(_) if s.confirmation(Instant::now()).is_some() => return true,
                Answer::Hint(..) if s.can_choose_row() => return true,
                _ => (),
            }
        }
        assert!(start.elapsed() < TIMEOUT, "no visible, fresh proof");
        std::thread::sleep(Duration::from_millis(16));
    }
}

// This fixture converts a captioned window to a borderless one before
// publishing the title. Windows may briefly composite the old non-client
// offset into the new dimensions. A ready test window has its shaded list
// header flush with the top from the first pixel row. Wait only during setup,
// before creating a session. Never refresh a proof to excuse a later change.
fn ready_table(win: &Target, out: &Path, id: &str) -> (Frame, u32) {
    let start = Instant::now();
    let mut skipped = 0;
    loop {
        let frame = watch_capture(win, &Halt::default()).unwrap();
        let width = frame.rgb.width() as usize;
        let shaded = frame
            .rgb
            .rows()
            .next()
            .unwrap()
            .filter(|px| px.0.iter().all(|c| *c < 250))
            .count();
        if shaded * 2 > width {
            std::thread::sleep(Duration::from_millis(45));
            let settled = watch_capture(win, &Halt::default()).unwrap();
            if frame.unchanged_client(&settled) {
                return (settled, skipped);
            }
        }
        if skipped == 0 {
            frame
                .rgb
                .save(out.join(format!("{id}-initial-before.png")))
                .unwrap();
        }
        skipped += 1;
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "fixture did not settle"
        );
        std::thread::sleep(Duration::from_millis(30));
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
    let key = record_for(page);
    let prefix = if page < 5 { "table" } else { "chain" };
    let unexpected = (14..=17).contains(&page);
    let save = |v: &Value| {
        fs::write(
            out.join(format!("{prefix}-{page}-attempt.json")),
            serde_json::to_vec_pretty(v).unwrap(),
        )
        .unwrap();
    };
    save(&json!({"page":page,"result":"started","reference":key}));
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
    assert_eq!(feed.query, key);
    assert!(released());
    feed.permit = true;
    // Independent capture of this synthetic window only. Keep for diagnostics
    // even when a safety gate correctly declines a later operation.
    let (before, skipped) = ready_table(&win, out, &format!("{prefix}-{page}"));
    eprintln!("Fixture setup {page} skipped {skipped} unready frames");
    before
        .rgb
        .save(out.join(format!("{prefix}-{page}-before.png")))
        .unwrap();
    let started = Instant::now();
    let millis = || started.elapsed().as_millis() as u64;
    feed.begin(win.clone(), ctx);
    let original = feed.stream;
    let refused = |feed: &mut Watch, phase: &str| {
        assert_eq!(owner.selection(&win), 0);
        assert!(released());
        assert!(feed.session.as_ref().is_none_or(|s| s.clicked.is_none()));
        feed.close(Some(worker));
        let result = json!({"page":page,"result":"refused","reference":key,"phase":phase,"elapsed_ms":millis(),"clicks":0});
        save(&result);
        result
    };
    if !wait_for_proof(ctx, feed, &win, worker) {
        return refused(feed, "initial");
    }
    let preview = millis();
    let s = feed.session.as_ref().unwrap();
    assert!(s.manual() && s.review.is_none());
    let proof = s.evidence.as_ref().unwrap();
    if !before.unchanged_client(&proof.image) {
        proof
            .image
            .rgb
            .save(out.join(format!("{prefix}-{page}-changed-before.png")))
            .unwrap();
        panic!("fixture changed after setup, cancelled before input");
    }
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
        assert!(trace(&owner, &win).is_empty());
        feed.reselect(Some(worker));
        return json!({"page":page,"preview_ms":preview,"preview_ocr_ms":preview_ocr,
            "clicks":0,"result":"mismatch","reason":reason});
    }
    if !s.can_choose_row() {
        return refused(feed, "preview");
    }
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
    if !wait_for_proof(ctx, feed, &win, worker) {
        return refused(feed, "review");
    }
    let verified = millis();
    let s = feed.session.as_ref().unwrap();
    let proof = s.evidence.as_ref().unwrap();
    let Answer::Found(hit) = &proof.answer else {
        return refused(feed, "unconfirmed");
    };
    if !before.unchanged_client(&proof.image) {
        proof
            .image
            .rgb
            .save(out.join(format!("{prefix}-{page}-changed-before.png")))
            .unwrap();
        panic!("fixture changed after setup, cancelled before input");
    }
    let fields = hit.compared.expect("expected date and amount");
    assert_eq!(proof.fields, Some(fields));
    let boxes = [hit.bounds, fields[0], fields[1]];
    assert_eq!(s.review.as_ref().unwrap().boxes, boxes);
    let (verify_ocr, score) = (proof.ocr_ms, hit.score);
    assert_eq!(owner.selection(&win), 0);
    // Telemetry starts after approval has become possible. Only scenario
    // 4 changes on hover. Scenarios 14..17 respond after the click.
    save(
        &json!({"page":page,"reference":key,"result":"verified","boxes":boxes,
        "preview_ms":preview,"verified_ms":verified}),
    );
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
    let positive = page != SUBSTITUTION;
    let normal = positive && !unexpected;
    let mut status = owner.selection(&win);
    // Selection may be visible on button down before NM_CLICK on button up.
    while positive && (status >> 8) == 0 && millis() - sent < 1000 {
        std::thread::sleep(Duration::from_millis(15));
        status = owner.selection(&win);
    }
    let samples = trace(&owner, &win);
    save(
        &json!({"page":page,"reference":key,"result":"sent","boxes":boxes,
        "preview_ms":preview,"verified_ms":verified,"approval_ms":press,
        "completion_ms":sent,"state":status,"events":samples,"button_released":released()}),
    );
    let mut after = watch_capture(&win, &Halt::default()).unwrap();
    let mut delta = label_changed(&before, &after, boxes[0]);
    while normal && delta < 0.20 && millis() - sent < 1000 {
        std::thread::sleep(Duration::from_millis(40));
        after = watch_capture(&win, &Halt::default()).unwrap();
        delta = label_changed(&before, &after, boxes[0]);
    }
    let observed = millis();
    after
        .rgb
        .save(out.join(format!("{prefix}-{page}-after.png")))
        .unwrap();
    let acknowledged = feed.note.contains("Вижу выделенную строку.");
    let mut result = json!({"page":page,"setup_skipped":skipped,"preview_ms":preview,"preview_ocr_ms":preview_ocr,
        "verified_ms":verified,"verify_ocr_ms":verify_ocr,"approval_ms":press,
        "completion_ms":sent,"observed_ms":observed,"boxes":boxes,"confidence":score,
        "clicks":status >> 8,"events":samples,"changed_label_fraction":delta,
        "button_released":released(),"post_confirmed":acknowledged,
        "reference":key,"state":status,"result":"pending"});
    save(&result);
    assert_eq!(owner.selection(&win), status);
    let expected = match page {
        SUBSTITUTION => CHANGED_ONLY,
        14 | 17 => SELECTED_ONCE | CHANGED_ONLY,
        15 => 0x104,
        16 => 0x100,
        _ => SELECTED_ONCE,
    };
    assert_eq!(status, expected, "unexpected control state");
    check_buttons(&samples, positive);
    if page != 16 {
        assert!(before.rgb != after.rgb, "no visible change");
    }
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
    result["graded_cells"] = json!(3);
    if positive {
        assert!(samples.iter().filter(|p| p[1] != 1).all(on_label));
        assert!(!feed.active() && !feed.permit);
        if unexpected {
            assert!(!acknowledged && !feed.open && feed.query.is_empty());
            assert!(feed
                .take_detach()
                .is_some_and(|note| note.contains("вручную")));
            result["result"] = json!("interrupted");
        } else {
            assert!(delta >= 0.20, "no visible row selection");
            result["result"] = json!("selected");
            // A missing receipt is a measurable abstention, not a new grant.
            if !acknowledged {
                assert!(!feed.open && feed.query.is_empty());
                assert!(feed
                    .take_detach()
                    .is_some_and(|note| note.contains("вручную")));
            }
        }
    } else {
        assert_eq!(page, SUBSTITUTION);
        assert!(
            samples.iter().any(|p| p[1] == 1 && on_label(p)),
            "hover never reached label"
        );
        assert_ne!(feed.stream, review_stream);
        assert!(wait_for_proof(ctx, feed, &win, worker));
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
        check_buttons(&trace(&owner, &win), false);
        result["result"] = json!("substitution");
        result["reason"] = json!(reason);
        result["reread_ms"] = json!(millis());
        feed.reselect(Some(worker));
    }
    save(&result);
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
        fs::write(
            out.join(format!("table-{page}-attempt.json")),
            serde_json::to_vec_pretty(&result).unwrap(),
        )
        .unwrap();
        assert_eq!(
            result["result"],
            match page {
                3 => "mismatch",
                4 => "substitution",
                _ => "selected",
            }
        );
        assert!(feed.open, "selection not verified");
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

#[test]
#[ignore = "dedicated Windows desktop, real clicks in synthetic lists only"]
fn compare_chain_windows_win32() {
    let (ctx, worker, out, private) = lab();
    let exe = build_fixture(&private);
    let mut feed = Watch::default();
    let mut pages = Vec::new();
    for page in 5..=65 {
        // One explicit operator query per document. The four interference
        // trials and each abstention revoke access and require a new grant.
        let entered = !feed.open || feed.query != record_for(page) || (14..=17).contains(&page);
        if entered {
            feed.close(Some(&worker));
            feed.open = true;
            feed.query = record_for(page).into();
            feed.hint = true;
            feed.form = Some(FormRole::Compare);
        }
        eprintln!("Controlled chain list {page}");
        let mut result = run_table(&ctx, &mut feed, &worker, page, &exe, &out);
        result["operator_reentered"] = json!(entered);
        eprintln!("Chain {result}");
        pages.push(result);
        // A crash or failed assertion on a later page cannot erase prior
        // evidence. Per-page snapshots are also kept before final grading.
        fs::write(
            out.join("chain.json"),
            serde_json::to_vec_pretty(&json!({
                "synthetic":true,"pages":pages,"complete":page==65,
                "development":[5,13],"after_input_interference":[14,17],"replay":[18,41],"new_documents":[42,65],
                "approval":"Test calls Watch::approve after rendering egui proof",
                "input":"System cursor and SendInput, one pair per approved selection",
                "events":"milliseconds since arming, kind (1 move, 2 down, 3 up), list x, list y"
            }))
            .unwrap(),
        )
        .unwrap();
    }
    feed.close(Some(&worker));
    drop(worker);
    fs::remove_file(exe).unwrap();
    let confirmed = |p: &&Value| p["result"] == "selected" && p["post_confirmed"] == true;
    let dev = pages[..9].iter().filter(confirmed).count();
    let stopped = pages[9..13]
        .iter()
        .filter(|p| p["result"] == "interrupted")
        .count();
    let replay = pages[13..37].iter().filter(confirmed).count();
    let fresh = pages[37..].iter().filter(confirmed).count();
    eprintln!("Known confirmations {dev}/9, interference caught {stopped}/4, repeat {replay}/24, new confirmations {fresh}/24");
    assert_eq!(stopped, 4, "failed interference control");
    assert_eq!(dev, 9, "failed known sequence");
    assert!(replay >= 6, "insufficient replay coverage");
    assert!(fresh >= 6, "insufficient coverage on new documents");
}
