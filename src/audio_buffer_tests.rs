use super::*;

fn frame(sound: &Sound, token: u64, delay: u64, amplitude: i16, count: usize) {
    let bytes: Vec<_> = std::iter::repeat_n(amplitude.to_le_bytes(), count)
        .flatten()
        .collect();
    assert!(sound.accept(&json!({
      "event":"pcm", "token":token, "rate":24000,
      "reserve_ms":delay, "pcm":STANDARD.encode(bytes)
    })));
}

#[test]
fn reserve_uses_device_clock_without_consuming_speech_or_faking_echo() {
    for device in [16_000, 24_000, 44_100, 48_000, 96_000] {
        let s = Sound::new();
        s.reset(7);
        frame(&s, 7, 40, 4312, 6144);
        let mut before = vec![1i16; 2 * device / 25];
        let mut p = Player::open();
        p.render(&s, &mut before, 2, device, false, |v| (v * 32768.) as i16);
        assert!(before.iter().all(|&x| x == 0));
        assert_eq!(s.queued(), 6144);
        assert_eq!(p.reserve, 0);
        assert_eq!(p.flushing, 0);
        let mut quiet = [127; BLOCK];
        assert!(!s.reference.take(&mut quiet));
        assert!(quiet.iter().all(|&x| x == 0));
        let mut after = [0; 6];
        p.render(&s, &mut after, 2, device, false, |v| (v * 32768.) as i16);
        assert_eq!(after, [4312; 6]);
    }
}

#[test]
fn playback_ignores_stale_turns_and_releases_single_block_immediately() {
    let s = Sound::new();
    s.reset(9);
    frame(&s, 9, u64::MAX, 650, 240);
    s.accept(&json!({"event":"finished","token":8}));
    frame(&s, 8, 0, 300, 300);
    assert_eq!(s.pcm.span().hold, 7200);
    assert!(!s.accept(&json!({"event":"finished","token":9})));
    assert_eq!(s.pcm.span().hold, 0);
    s.reset(10);
    frame(&s, 10, 128, 600, 720);
    s.accept(&json!({"event":"voicing","generation":0,"id":9}));
    s.set_input(2);
    s.accept(&json!({"event":"voicing","generation":2,"id":10}));
    let mut buf = [1; 7200];
    Player::open().render(&s, &mut buf, 1, 24000, s.held(), |v| (v * 32768.) as i16);
    assert_eq!(buf, [0; 7200]);
    assert_eq!(s.queued(), 720);
    s.reset(11);
    frame(&s, 10, 20, 111, 288);
    assert_eq!(s.queued(), 0);
    assert_eq!(s.pcm.span().hold, 0);
    s.release(10);
    frame(&s, 11, 100, 987, 6144);
    frame(&s, 11, 100, 654, 4800);
    assert_eq!(s.pcm.span().hold, 0);
    assert_eq!(s.queued(), 10944);
}

#[test]
fn repeated_clock_traces_cover_a_slow_producer_without_changing_pcm() {
    // Two 256 ms chunks. The second arrives 356 ms after the first.
    for delay in [0, 120] {
        let s = Sound::new();
        let mut data = Vec::new();
        let mut player = Player::open();
        for time in 0..650 {
            if time == 0 {
                frame(&s, 0, delay, 500, 6144);
            }
            if time == 356 {
                frame(&s, 0, 0, 501, 6144);
                s.accept(&json!({"event":"finished","token":0}));
            }
            let mut b = [0; 24];
            player.render(&s, &mut b, 1, 24000, false, |v| (v * 32768.) as i16);
            data.extend(b);
        }
        let lo = data.iter().position(|&x| x != 0).unwrap();
        let hi = data.iter().rposition(|&x| x != 0).unwrap();
        assert_eq!(lo, delay as usize * 24);
        assert_eq!(data.iter().filter(|&&v| v == 500).count(), 6144);
        assert_eq!(data.iter().filter(|&&v| v == 501).count(), 6144);
        assert_eq!(
            data[lo..=hi].iter().filter(|&&v| v == 0).count(),
            if delay == 0 { 2400 } else { 0 }
        );
    }
}

#[test]
fn busy_writer_does_not_skip_the_device_deadline() {
    use std::sync::mpsc::channel;
    let s = Sound::new();
    s.enqueue(0, RATE, std::iter::repeat_n(972, BLOCK * 2));
    let (start, arrived) = channel();
    let (done, resume) = channel();
    let producer = s.clone();
    let work = std::thread::spawn(move || {
        let mut first = true;
        producer.enqueue(
            0,
            RATE,
            (0..BLOCK).map(|_| {
                if first {
                    first = false;
                    start.send(()).unwrap();
                    resume
                        .recv_timeout(std::time::Duration::from_secs(3))
                        .unwrap();
                }
                604
            }),
        );
    });
    arrived
        .recv_timeout(std::time::Duration::from_secs(3))
        .unwrap();
    let mut player = Player::open();
    for _ in 0..2 {
        let mut out = [0; BLOCK];
        player.render(&s, &mut out, 1, RATE, false, |x| (x * 32768.) as i16);
        assert_eq!(out, [972; BLOCK]);
        let mut echo = [0; BLOCK];
        assert!(s.reference.take(&mut echo));
        assert_eq!(echo, out);
    }
    assert_eq!(s.queued(), 0);
    done.send(()).unwrap();
    work.join().unwrap();
    let mut out = [0; BLOCK];
    player.render(&s, &mut out, 1, RATE, false, |x| (x * 32768.) as i16);
    assert_eq!(out, [604; BLOCK]);
}

#[test]
fn cancel_within_callback_suppresses_old_remainder_and_preserves_new_pcm() {
    let s = Sound::new();
    s.enqueue(0, 24_000, std::iter::repeat_n(123, BLOCK * 3));
    let mut player = Player::open();
    let count = std::cell::Cell::new(0);
    let mut out = [0; BLOCK];
    player.render(&s, &mut out, 1, 24_000, false, |x| {
        if count.get() == 113 {
            s.reset(1);
            s.enqueue(1, RATE, std::iter::repeat_n(880, BLOCK));
        }
        count.set(count.get() + 1);
        (x * 32768.) as i16
    });
    assert_eq!(out, [0; BLOCK]);
    assert_eq!(s.queued(), BLOCK);
    let mut echo = [0; BLOCK];
    assert!(!s.reference.take(&mut echo));
    player.render(&s, &mut out, 1, RATE, false, |x| (x * 32768.) as i16);
    assert_eq!(out, [880; BLOCK]);
    assert_eq!(s.queued(), 0);
}

#[test]
fn rollover_keeps_the_order_and_never_overwrites_unread_speech() {
    let s = Sound::new();
    let mut player = Player::open();
    for epoch in 0..3 {
        let n = MAX_AUDIO - 137;
        s.enqueue(0, 24_000, (0..n).map(|i| ((i + epoch * 59) % 32701) as i16));
        s.enqueue(0, 24_000, std::iter::repeat_n(-1, 138));
        assert!(s.overflow.swap(false, AcqRel));
        assert_eq!(s.queued(), n);
        s.reset((epoch + 1) as u64);
        s.enqueue(
            (epoch + 1) as u64,
            RATE,
            (0..BLOCK).map(|i| (i + 300) as i16),
        );
        let mut out = [0; BLOCK];
        player.render(&s, &mut out, 1, RATE, false, |x| (x * 32768.) as i16);
        for (i, x) in out.iter().enumerate() {
            assert_eq!(*x, (i + 300) as i16);
        }
        s.reset(0);
    }
}

#[test]
fn wasapi_and_microphone_periods_do_not_drop_the_echo_prefix() {
    for period_ms in [7, 8, 10, 16, 20, 32, 40, 50, 64, 80] {
        let s = Sound::new();
        let n = RATE * 3;
        let marker = |i: usize| ((i * 541 + 19) % 32701) as i16;
        s.enqueue(0, RATE, (0..n).map(marker));
        let mut output = vec![0f32; period_ms * 48];
        let mut player = Player::open();
        for i in 0..n {
            if i % (period_ms * 16) == 0 {
                player.render(&s, &mut output, 1, 48000, false, |x| x);
            }
            if (i + 1) % BLOCK == 0 {
                let mut echo = [0; BLOCK];
                assert!(s.reference.take(&mut echo));
                for (j, x) in echo.into_iter().enumerate() {
                    assert_eq!(
                        x,
                        marker(i + 1 - BLOCK + j),
                        "output period {period_ms} ms, index {i}, offset {j}"
                    );
                }
            }
        }
    }
}

#[test]
fn distinguish_full_capture_queue_from_playout_and_transport() {
    let s = Sound::new();
    s.set_input(1);
    let (tx, _rx) = mpsc::sync_channel(1);
    let mut mic = Recorder::new(RATE as u32, false, s.clone(), tx);
    for _ in 0..BLOCK * 3 {
        mic.push(0.05);
    }
    assert!(s.overflow.swap(false, AcqRel));
    assert_eq!(s.lost_capture.load(Acquire), 2);
    assert_eq!(s.lost_transport.load(Acquire), 0);
    assert_eq!(s.lost_output.load(Acquire), 0);
    s.enqueue(0, 12000, std::iter::repeat_n(0, 10));
    assert!(s.overflow.load(Acquire));
    assert_eq!(s.lost_output.load(Acquire), 1);
}

#[test]
fn packet_progress_never_releases_a_hold_or_accepts_a_future_frame() {
    let s = Sound::new();
    s.set_input(1);
    s.captured.store(11, Release);
    s.accept(&json!({"generation":1,"id":23,"event":"voicing"}));
    for i in [8, 1, 24, 0] {
        assert!(s.accept(&json!({"generation":1,"id":i,"event":"mic_progress"})));
    }
    assert_eq!(s.processed.load(Acquire), 8);
    assert!(s.held());
    assert_eq!(s.prevoice.load(Acquire), 0);
    s.set_input(2);
    s.captured.store(14, Release);
    s.accept(&json!({"generation":1,"id":11,"event":"mic_progress"}));
    assert_eq!(s.processed.load(Acquire), 0);
}
