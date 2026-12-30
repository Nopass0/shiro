//! A single voice-only test session in the native file view. Read the
//! fixture with the ordinary desktop worker and inspect the live callbacks.
use super::*;

#[test]
#[ignore = "requires offline speech graphs and caller-provided sample directory"]
fn agenda_duplex_live() {
    use crate::pages::layout_tests::text_rect;
    use egui::{Event, Modifiers, PointerButton};
    assert_eq!(std::env::var("SHIRO_LAB_PLAYBACK").as_deref(), Ok("1"));
    let root = std::env::var_os("SHIRO_AUDIO_LAB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let folder = PathBuf::from(std::env::var_os("SHIRO_AGENDA_INPUT").unwrap());
    let dest = std::env::current_dir()
        .unwrap()
        .join(std::env::var_os("SHIRO_AGENDA_OUTPUT").unwrap());
    fs::create_dir_all(&dest).unwrap();
    let file = dest.join("Встречи.txt");
    fs::write(&file,"Проект «Родники». Встреча в 08:40.\nПроект «Родник». Звонок в четверг в 11:05.\nПроект «Родник». Встречу перенесли с 10:00 на 13:15.\n").unwrap();
    let mut near = microphone(&folder, "first");
    let later = microphone(&folder, "next");
    let duration = 24576;
    near.resize(duration * 16, 0);
    let (ctx, mut app) = fixture(Page::Chat);
    let sound = app.sound.clone();
    let init = Instant::now();
    let engine = Worker::open(&root, true, Some(sound.hook()), ctx.clone()).unwrap();
    let worker = Worker::open(&root, false, None, ctx.clone()).unwrap();
    assert!(engine.send(json!({"cmd":"warm"})));
    assert_eq!(wait_for(&engine, "speaker")["rate"], 24000);
    setup(&engine, &sound, 1);
    let ready = wait_for(&worker, "ready");
    let cold = ms(init.elapsed());
    app.root = root;
    app.state.mood = ready["mood"].clone();
    app.state.ready = true;
    app.state.generation = 1;
    app.state.token = 1;
    app.state.mic = true;
    app.state.input_ready = true;
    app.state.talk = true;
    app.state.lab_playout = true;
    let sender = engine.sender.clone();
    app.engine = Some(engine);
    app.worker = Some(worker);
    assert!(app.post(json!({"cmd":"inputs","mic":true,"system":false})));
    assert!(app.send_audio(json!({"cmd":"support","generation":1,"chat":true})));
    let size = egui::vec2(W as f32, H as f32);
    app.state.reader.audio_fixture(file, &ctx, &app.state.halt);
    let mut frames = vec![];
    for _ in 0..3 {
        frames.push((0, draw(&ctx, &mut app, size, vec![])));
    }
    let pos = text_rect(
        &frames.last().unwrap().1,
        "Отвечать вслух на вопросы с микрофона",
    )
    .center();
    for pressed in [true, false] {
        frames.push((
            0,
            draw(
                &ctx,
                &mut app,
                size,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            ),
        ));
    }
    assert_eq!(app.state.reader.test_log()["enabled"], true);
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(3) {
        app.tick();
        thread::sleep(Duration::from_millis(8));
    }
    let origin = Instant::now() + Duration::from_millis(35);
    let io = thread::spawn(move || stream(sound, sender, near, origin, 0.075, Some(later)));
    let mut next = 0;
    let mut last = Value::Null;
    let mut rows = vec![];
    let mut snapshots = vec![];
    let mut seen_menu = false;
    let mut peak = Duration::ZERO;
    realtime(0, origin, &mut peak);
    while origin.elapsed().as_millis() < duration as u128 {
        let t = origin.elapsed().as_millis() as usize;
        if t >= next || app.state.reader.working() {
            frames.push((t, draw(&ctx, &mut app, size, vec![])));
            next = t + 170;
        } else {
            app.tick()
        }
        let st = &app.state;
        let now = st.reader.draft_test();
        let snap = json!({"draft":now,"partial":st.partial,"busy":st.busy,"warning":st.warning,
            "emitting":st.emitting,"token":st.token,"heard":st.race_chat.heard.len()});
        if snap != last {
            if now["options"].as_array().is_some_and(|p| p.len() == 2) {
                seen_menu = true;
            }
            if let Some(text) = now["answer"].as_str() {
                if snapshots.last().is_none_or(|prev: &String| prev != text) {
                    snapshots.push(text.to_owned());
                }
            }
            rows.push(json!({"ms":t,"state":snap}));
            last = snap;
        }
        assert!(
            st.lines.is_empty()
                && st.target.is_none()
                && st.result["status"] != "confirm"
                && !st.pending
        );
        thread::sleep(Duration::from_millis(6));
    }
    let (mix, callbacks) = io.join().unwrap();
    save_recording(&dest, &mix);
    let record = json!({"cold_ms":cold,"events":rows,"heard":app.state.race_chat.heard,"texts":snapshots,"menu":seen_menu,"callbacks":callbacks});
    fs::write(
        dest.join("conversation.json"),
        serde_json::to_vec(&record).unwrap(),
    )
    .unwrap();
    eprintln!(
        "heard {} / {} / {} / {} / {}",
        record["heard"],
        record["texts"],
        seen_menu,
        callbacks["active_audio_ms"],
        callbacks["held"]
    );
    let warning = app.state.warning.clone();
    app.close_reader();
    assert!(app.state.reader.draft_test().get("answer").is_none());
    drop(app);
    screenshots(&ctx, frames, &dest);
    assert!(warning.is_empty(), "{warning}");
    assert!(
        seen_menu,
        "The user should choose between Родник and Родники"
    );
    assert_eq!(
        snapshots,
        [
            "Здравствуйте! Подтверждаю, что буду на встрече в 13:15.",
            "Подтверждаю встречу в 13:15."
        ]
    );
    assert_eq!(record["heard"].as_array().unwrap().len(), 5);
    let trigger = callbacks["second_packet_ms"].as_u64().unwrap();
    assert!(trigger < 15000 && callbacks["last_audio_ms"].as_u64().unwrap() > trigger + 5200);
    assert!(callbacks["held"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p[1] == true
            && p[0]
                .as_u64()
                .is_some_and(|at| at >= trigger && at < trigger + 1600)));
}
