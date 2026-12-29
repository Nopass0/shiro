// The five tilted monitor frames plus four whole-frame queries on a cropped
// synthetic board. No access to hardware, private images or screen capture.
use super::*;
use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

const W: usize = 966;
const H: usize = 650;
const STRIDE: usize = W * H * 3;

#[test]
#[ignore = "Requires local OCR weights, a development .venv and OpenCV"]
fn camera_captions_ipc() {
    // Keep the profile outside the calling user's application data and the
    // Cargo process. Do not compare PowerShell, Win32 and Rust spellings of
    // the temporary directory (e.g. 8.3 short names vs long names).
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let name = format!("Shiro-Caption-{}-{stamp}", std::process::id());
    let root = env::temp_dir().join(name);
    fs::create_dir(&root).expect("fresh private directory");
    let status = Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "camera::tests::captions::caption_frame_child",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("LOCALAPPDATA", root.join("profile"))
        .env("SHIRO_TEST_CAPTIONS", &root)
        .status();
    let passed = root.join("complete").is_file();
    fs::remove_dir_all(root).expect("remove private test directory");
    assert!(status.unwrap().success() && passed);
}

#[test]
#[ignore = "Started only by camera_captions_ipc with a private profile"]
fn caption_frame_child() {
    let Some(raw) = env::var_os("SHIRO_TEST_CAPTIONS") else {
        return;
    };
    let lab = PathBuf::from(raw);
    assert!(lab
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("Shiro-Caption-"));
    let profile = PathBuf::from(env::var_os("LOCALAPPDATA").unwrap());
    assert!(lab.is_dir() && profile == lab.join("profile") && !profile.exists());
    let root = env::current_dir().unwrap();
    let python = if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    };
    let frames = Command::new(root.join(python))
        .args(["-B", "-m", "bench.window_panel_demo", "--rgb"])
        .output()
        .unwrap();
    assert!(frames.status.success());
    assert_eq!(frames.stdout.len(), 5 * STRIDE);
    let ctx = Context::default();
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    let read = |kind: &str| {
        let started = Instant::now();
        loop {
            let item = worker
                .rx
                .recv_timeout(TTL.saturating_sub(started.elapsed()))
                .unwrap();
            assert!(item["event"] != "error" && item["event"] != "exit");
            if item["event"] == kind {
                return item;
            }
            assert!(started.elapsed() < TTL);
        }
    };
    read("ready");
    let mut cam = Camera::default();
    let image = |i| Image {
        w: W,
        h: H,
        rgb: frames.stdout[i * STRIDE..(i + 1) * STRIDE].to_vec(),
        at: Instant::now(),
    };
    let feed = fake(&mut cam, &ctx, image(0));
    cam.shot.repeat = true;
    // Interior points of the expected *printed glyphs* on each page,
    // obtained by projecting fixture text centres through its known pose.
    let sites = [
        ("Atlas 42", Some([0.748, 0.404])),
        ("Сводная таблица", Some([0.250, 0.158])),
        ("Atlas 42", Some([0.309, 0.688])),
        ("Atlas 42", None),
        ("Atlas 42", None),
    ];
    for (i, (query, point)) in sites.into_iter().enumerate() {
        if i != 0 {
            // No new frame means no new request and no stale repeat.
            assert!(cam.request(true).is_none());
            feed.publish(image(i));
            assert!(cam.poll().is_none());
        }
        cam.shot.target = query.into();
        let started = Instant::now();
        let packet = cam.request(true).unwrap();
        assert_eq!(packet["repeat"], true);
        assert_eq!(packet["target"], query);
        assert!(packet["quad"].is_null());
        assert!(cam.shot.scene.is_none());
        cam.issue(Some(&worker), Some(packet));
        let answer = read("camera");
        assert_eq!(answer["seq"], cam.seq);
        assert!(answer["error"].is_null());
        assert!(answer.get("action").is_none() && answer.get("id").is_none());
        cam.receive(&answer);
        let scene = cam.shot.scene.as_ref().unwrap();
        assert!(cam.shot.due.is_some() && cam.shot.pending.is_none());
        assert!(scene.quad.is_some());
        if let Some([x, y]) = point {
            assert_eq!(scene.marks.len(), 1);
            assert_eq!(scene.marks[0].label, query);
            assert_eq!(scene.ocr, query);
            let [l, t, r, b] = scene.marks[0].bbox.unwrap();
            assert!(
                l < x && x < r && t < y && y < b,
                "site {} [{l},{t},{r},{b}]",
                i + 1
            );
        } else {
            assert!(scene.ocr.is_empty() && scene.marks.is_empty());
            if i == 4 {
                assert!(scene.description.contains("несколько"));
            }
        }
        eprintln!(
            "caption={} marks={} worker_ms={} bridge_ms={}",
            i + 1,
            scene.marks.len(),
            scene.ms.unwrap(),
            started.elapsed().as_millis()
        );
    }
    // Turn repeat off, leave the previous view and search an incomplete
    // monitor. The generator only sends RGB24. Expected centres were
    // precomputed by projecting our fixture's control rectangles.
    let crop = Command::new(root.join(python))
        .args(["-B", "-m", "bench.window_lens_demo", "--rgb"])
        .output()
        .unwrap();
    assert!(crop.status.success());
    assert_eq!(crop.stdout.len(), 748 * 469 * 3);
    assert!(cam.cancel().is_none());
    cam.shot.resume();
    feed.publish(Image {
        w: 748,
        h: 469,
        rgb: crop.stdout,
        at: Instant::now(),
    });
    assert!(cam.poll().is_none());
    cam.shot.whole_frame = true;
    let targets = [
        ("Смета 387", Some([0.886, 0.382])),
        ("91 783,26", Some([0.593, 0.539])),
        ("Согласовано", None),
        ("Смета 370", None),
    ];
    for (i, (query, point)) in targets.into_iter().enumerate() {
        cam.shot.target = query.into();
        assert!(cam.request(true).is_none());
        let started = Instant::now();
        let packet = cam.request(false).unwrap();
        assert_eq!(packet["whole_frame"], true);
        assert_eq!(packet["repeat"], false);
        assert!(packet["quad"].is_null());
        assert!(cam.shot.scene.is_none());
        cam.issue(Some(&worker), Some(packet));
        let answer = read("camera");
        assert_eq!(answer["seq"], cam.seq);
        assert!(answer["error"].is_null());
        for key in ["action", "safe", "id", "click", "path"] {
            assert!(answer.get(key).is_none());
        }
        cam.receive(&answer);
        let scene = cam.shot.scene.as_ref().unwrap();
        assert!(cam.shot.due.is_none() && cam.shot.pending.is_none());
        assert!(scene.quad.is_none() && scene.ocr.is_empty());
        if let Some([x, y]) = point {
            assert_eq!(scene.marks.len(), 1);
            let [l, t, r, b] = scene.marks[0].bbox.unwrap();
            assert!(
                l < x && x < r && t < y && y < b,
                "whole-frame case {}",
                i + 1
            );
        } else {
            assert!(scene.marks.is_empty());
        }
        eprintln!(
            "lens={} marks={} worker_ms={} bridge_ms={}",
            i + 1,
            scene.marks.len(),
            scene.ms.unwrap(),
            started.elapsed().as_millis()
        );
    }
    cam.shot.resume();
    cam.shot.whole_frame = false;
    cam.shot.target = "Atlas 42".into();
    cam.shot.repeat = true;
    // A pending repeat may be cancelled immediately. Its late reply cannot
    // restore the previous frame or mark.
    feed.publish(image(0));
    cam.poll();
    let next = cam.request(true).unwrap();
    let seq = cam.seq;
    cam.issue(Some(&worker), Some(next));
    let halt = cam.stop();
    assert_eq!(halt.as_ref().unwrap()["seq"], seq);
    cam.issue(Some(&worker), halt);
    cam.receive(&answer(seq));
    assert!(!cam.active() && cam.shot.scene.is_none() && cam.shot.displayed().is_none());
    assert!(cam.shot.target.is_empty() && !cam.shot.repeat);
    drop(worker);
    fs::write(
        lab.join("complete"),
        b"verified 5 repeats and 4 whole-frame previews",
    )
    .unwrap();
}
