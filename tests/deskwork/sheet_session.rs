use super::super::super::tests::root;
use super::super::tests::sample_window;
use super::*;
use egui::vec2;

fn form(labels: [&str; 2]) -> Vec<u8> {
    let image = sample_window(labels);
    let (proof, pixels) = Proof::crop(
        &image,
        Rect::from_min_size(pos2(0., 0.), vec2(340., 160.)),
        1.,
    )
    .unwrap();
    let mut png = vec![];
    PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Sub)
        .write_image(&pixels, proof.width, proof.height, ExtendedColorType::Rgb8)
        .unwrap();
    serde_json::to_vec(
        &json!({"query":"Сверь сумму, но пропусти возвраты","png":STANDARD.encode(png)}),
    )
    .unwrap()
}

#[test]
fn sheet_session_never_replays_old_or_incomplete_lines() {
    let id = "a".repeat(64);
    let ok = format!("{id} {{}}\n");
    assert_eq!(decode(ok.as_bytes(), &id).unwrap(), b"{}");
    for bad in [
        ok.trim().into(),
        ok.repeat(2),
        ok.replace('a', "b"),
        format!("{} {{}}\r\n", id),
        format!("{} \n", id),
        format!("{} {}\n", id, "x".repeat(MAX_REPLY + 1)),
    ] {
        assert!(decode(bad.as_bytes(), &id).is_none());
    }
}
#[test]
fn sheet_session_does_not_load_interpreter_for_bad_or_cancelled_packets() {
    let (tx, rx) = mpsc::sync_channel(1);
    let reader = Reader { jobs: Some(tx) };
    let stop = Halt::default();
    let global = Halt::default();
    assert!(reader.read(vec![], &stop, &global).is_err());
    assert!(reader.read(b"a\nb".to_vec(), &stop, &global).is_err());
    global.interrupt();
    assert!(reader.read(b"{}".to_vec(), &stop, &global).is_err());
    assert!(rx.try_recv().is_err());
}

#[test]
#[ignore = "Сравнение штатных процессов OCR на локальном тестовом растре."]
fn sheet_runtime_session_follows_two_captures_and_returns_after_timeout() {
    let dir = root();
    let stop = Halt::default();
    let global = Halt::default();
    let a = form(["Сумма", "Возвраты"]);
    let b = form(["Возвраты", "Сумма"]);
    let cold = |packet: &Vec<u8>| {
        serde_json::from_slice::<serde_json::Value>(
            &compute(Engine::Choices, &dir, packet.clone(), &stop, &global).unwrap(),
        )
        .unwrap()
    };
    let qa = cold(&a);
    let qb = cold(&b);
    assert_ne!(qa, qb);
    assert_eq!(qa["reason"], "ok");
    let (tx, rx) = mpsc::sync_channel(1);
    let reader = Reader { jobs: Some(tx) };
    let worker = thread::spawn(move || serve(&dir, rx, Duration::from_millis(100)));
    for (i, (input, expected)) in [(&a, &qa), (&b, &qb), (&a, &qa), (&b, &qb)]
        .into_iter()
        .enumerate()
    {
        if i == 3 {
            thread::sleep(Duration::from_millis(240));
        }
        let answer = reader.read(input.clone(), &stop, &global).unwrap();
        assert_eq!(
            &serde_json::from_slice::<serde_json::Value>(&answer).unwrap(),
            expected
        );
    }
    drop(reader);
    worker.join().unwrap();
}

#[test]
#[ignore = "Прерывание и повторная проверка на отдельном процессе OCR."]
fn sheet_runtime_session_stops_and_stays_scoped() {
    let reader = Reader::new(&root());
    let stop = Halt::default();
    let global = Halt::default();
    let a = form(["Сумма", "Возвраты"]);
    let worker = reader.clone();
    let interrupt = stop.clone();
    let task = thread::spawn(move || worker.read(a, &stop, &global));
    thread::sleep(Duration::from_millis(10));
    interrupt.interrupt();
    assert!(task.join().unwrap().is_err());
    assert!(reader
        .read(b"{}".to_vec(), &Halt::default(), &Halt::default())
        .is_err());
    let result = reader
        .read(
            form(["Сумма", "Возвраты"]),
            &Halt::default(),
            &Halt::default(),
        )
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&result).unwrap()["reason"],
        "ok"
    );
}
