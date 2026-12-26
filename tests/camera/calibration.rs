use super::*;
use crate::camera::tests::{fake, pattern, QUAD};
use egui::Context;

fn spec() -> Pattern {
    Pattern::new([1440, 810]).unwrap()
}

fn receipt(seq: u64) -> Value {
    json!({"event":"camera","seq":seq,"calibration":true,"error":null,"quad":QUAD,"confidence":0.94})
}

#[test]
fn pattern_uses_physical_pixels_and_clockwise_ids() {
    assert!(Pattern::new([239, 400]).is_none());
    assert!(Pattern::new([4000, 300]).is_none());
    for size in [
        [1920, 1080],
        [1080, 1920],
        [1366, 768],
        [240, 240],
        [3440, 1440],
    ] {
        let p = Pattern::new(size).unwrap();
        assert_eq!(p.marker % 6, 0);
        assert!(p.marker <= size[0].min(size[1]) / 5 && 4 * p.inset >= p.marker);
        let mut cells = 0;
        p.cells(|x, y, n, white| {
            assert!(x >= 0 && y >= 0 && (x + n) as u32 <= size[0] && (y + n) as u32 <= size[1]);
            let id = cells / 36;
            let col = cells % 6;
            let row = (cells % 36) / 6;
            assert_eq!(x > size[0] as i32 / 2, matches!(id, 1 | 2));
            assert_eq!(y > size[1] as i32 / 2, id >= 2);
            if matches!(row, 0 | 5) || matches!(col, 0 | 5) {
                assert!(!white);
            }
            cells += 1;
        });
        assert_eq!(cells, 144);
    }
}

#[test]
fn stale_frames_timeout_and_revocation() {
    let mut camera = Camera::default();
    let feed = fake(&mut camera, &Context::default(), pattern(64, 48));
    let shown = Instant::now();
    feed.publish(pattern(64, 48));
    assert!(frame(&feed, shown, shown + WAIT).unwrap().is_none());
    let mut stable = pattern(64, 48);
    stable.at = shown + WAIT;
    feed.publish(stable);
    assert!(frame(&feed, shown, shown + WAIT).unwrap().is_some());
    assert!(frame(&feed, shown, shown + TIMEOUT).is_err());
    camera.emergency().interrupt();
    assert!(frame(&feed, shown, shown + WAIT).is_err());
}

#[test]
fn explicit_calibration_is_scoped_to_one_camera_session() {
    let mut c = Camera::default();
    let feed = fake(&mut c, &Context::default(), pattern(80, 60));
    let image = Arc::new(pattern(80, 60));
    let req = c.send_markers(Ok((spec(), image))).unwrap();
    assert_eq!(req["op"], "calibrate");
    assert_eq!(req["monitor"], json!([1440, 810]));
    assert_eq!(req["marker_px"], 162);
    assert_eq!(req["inset_px"], 41);
    assert!(req.get("id").is_none() && req.get("target").is_none());
    c.receive(&receipt(0));
    assert!(c.shot.calibrating.is_some() && c.shot.pts.is_empty());
    c.receive(&receipt(1));
    assert!(c.shot.marking && !c.shot.repeat && c.shot.calibrated == Some(spec()));
    assert_eq!(c.shot.quad(), Some(QUAD));
    feed.publish(pattern(80, 60));
    c.poll();
    let next = c.request(false).unwrap();
    assert_eq!(next["monitor"], json!([1440, 810]));
    assert_eq!(next["calibrated"], true);
    assert_eq!(next["quad"], json!(QUAD));
    c.shot.repeat = true;
    c.receive(&json!({"event":"camera","seq":2,"moved":true,"error":"change"}));
    assert!(c.note.contains("изменился"));
    assert!(
        c.shot.calibrated.is_none() && !c.shot.repeat && !c.shot.marking && c.shot.pts.is_empty()
    );
    c.send_markers(Ok((spec(), Arc::new(pattern(80, 60)))))
        .unwrap();
    c.stop();
    c.receive(&receipt(3));
    assert!(feed.stopped() && c.shot.calibrated.is_none() && c.shot.pts.is_empty());
}

#[test]
fn invalid_marker_replies_never_set_manual_corners() {
    for variant in 0..5 {
        let mut c = Camera::default();
        fake(&mut c, &Context::default(), pattern(80, 60));
        c.send_markers(Ok((spec(), Arc::new(pattern(80, 60)))))
            .unwrap();
        let mut v = receipt(1);
        match variant {
            0 => v["confidence"] = json!(0.),
            1 => v["calibration"] = json!(false),
            2 => v["quad"][1] = v["quad"][0].clone(),
            3 => v["error"] = json!("Нет четырёх маркеров."),
            _ => v["confidence"] = json!(1.1),
        }
        c.receive(&v);
        assert!(
            c.shot.quad().is_none()
                && !c.shot.marking
                && c.shot.calibrated.is_none()
                && !c.note.is_empty()
        );
    }
}

#[test]
fn manual_selection_and_cancel_clear_marker_source() {
    let mut c = Camera::default();
    fake(&mut c, &Context::default(), pattern(80, 60));
    c.send_markers(Ok((spec(), Arc::new(pattern(80, 60)))))
        .unwrap();
    c.receive(&receipt(1));
    c.shot.select();
    assert!(c.shot.pts.is_empty() && c.shot.calibrated.is_none());
    c.shot.pts = QUAD.to_vec();
    let q = c.request(false).unwrap();
    assert!(q.get("calibrated").is_none() && q.get("monitor").is_none());
    c.cancel();
    c.shot.clear_corners();
    c.send_markers(Ok((spec(), Arc::new(pattern(80, 60)))))
        .unwrap();
    assert_eq!(c.cancel().unwrap()["op"], "cancel");
    c.receive(&receipt(3));
    assert!(c.shot.calibrating.is_none() && c.shot.quad().is_none());
}

#[cfg(not(windows))]
#[test]
#[ignore = "Requires local worker, OpenCV ArUco, offline OCR models and a fresh LOCALAPPDATA"]
fn marker_live_ipc() {
    use crate::{
        bridge::Worker,
        pages::layout_tests::{draw, fixture},
        Page,
    };
    use std::{
        env,
        io::Write,
        path::PathBuf,
        process::{Command, Stdio},
        thread,
    };
    let profile = PathBuf::from(env::var_os("LOCALAPPDATA").expect("throwaway profile"));
    assert!(profile.starts_with(env::temp_dir()) && !profile.exists());
    let spec = spec();
    let chart = |mode: &str| {
        let mut child = Command::new(".venv/bin/python")
            .args(["tests/camera/chart.py", mode])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        if mode == "--markers" {
            let mut board = vec![255u8; 1440 * 810 * 3];
            spec.cells(|x, y, n, white| {
                if !white {
                    for j in y..y + n {
                        let off = (j * 1440 + x) as usize * 3;
                        board[off..off + n as usize * 3].fill(0);
                    }
                }
            });
            child.stdin.take().unwrap().write_all(&board).unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success() && out.stdout.len() == 1920 * 1080 * 3);
        Image {
            w: 1920,
            h: 1080,
            rgb: out.stdout,
            at: Instant::now(),
        }
    };
    let (ctx, mut app) = fixture(Page::Camera);
    app.state.ready = false;
    app.state.id = 731;
    app.worker =
        Some(Worker::open(&env::current_dir().unwrap(), false, None, ctx.clone()).unwrap());
    let wait = |app: &mut crate::App| {
        let start = Instant::now();
        loop {
            draw(&ctx, app, egui::vec2(892., 832.), vec![]);
            assert!(app.state.warning.is_empty(), "{}", app.state.warning);
            if app.state.ready && app.camera.shot.pending.is_none() {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(35));
            thread::sleep(Duration::from_millis(18));
        }
    };
    wait(&mut app);
    let feed = fake(&mut app.camera, &ctx, pattern(80, 60));
    let msg = app
        .camera
        .send_markers(Ok((spec, Arc::new(chart("--markers")))));
    assert!(msg.is_some());
    app.camera.issue(app.worker.as_ref(), msg);
    wait(&mut app);
    assert!(app.camera.note.is_empty(), "{}", app.camera.note);
    let got = app.camera.shot.quad().unwrap();
    let err = got
        .iter()
        .zip(QUAD)
        .map(|(a, b)| ((a[0] - b[0]) * 1920.).hypot((a[1] - b[1]) * 1080.))
        .fold(0_f32, f32::max);
    println!("1920x1080 tilted marker chart, max corner error {err:.3} px");
    assert!(err < 3.0 && app.camera.shot.calibrated == Some(spec));
    app.camera.shot.target = "Каталог".into();
    for mode in ["--static", "--moved"] {
        let mut current = chart(mode);
        current.at = Instant::now();
        app.camera.shot.receive(Arc::new(current));
        let msg = app.camera.request(false).unwrap();
        assert_eq!(msg["calibrated"], true);
        app.camera.issue(app.worker.as_ref(), Some(msg));
        wait(&mut app);
        if mode == "--static" {
            assert!(app.camera.note.is_empty(), "{}", app.camera.note);
            let scene = app.camera.shot.scene.as_ref().unwrap();
            assert!(scene.ocr.contains("Каталог"));
            println!(
                "Calibrated OCR matched target, {} lines",
                scene.ocr.lines().count()
            );
            app.camera.shot.resume();
        } else {
            assert!(app.camera.shot.quad().is_none() && app.camera.shot.calibrated.is_none());
            assert!(app.camera.note.contains("изменился") && !app.camera.shot.repeat);
            println!("Shifted screen invalidated calibration");
        }
    }
    assert!(
        app.state.lines.is_empty() && !app.state.pending && !app.state.mic && app.state.id == 731
    );
    app.camera.stop();
    assert!(feed.stopped());
}
