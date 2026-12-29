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
        let mut p = s.player.lock().unwrap();
        p.render(&mut before, 2, device, false, |v| (v * 32768.) as i16);
        assert!(before.iter().all(|&x| x == 0));
        assert_eq!(p.samples.len(), 6144);
        assert_eq!(p.reserve, 0);
        assert_eq!(p.flushing, 0);
        assert_eq!(p.reference.len(), 640);
        assert!(p.reference.iter().all(|&x| x == 0));
        let mut after = [0; 6];
        p.render(&mut after, 2, device, false, |v| (v * 32768.) as i16);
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
    assert_eq!(s.player.lock().unwrap().reserve, 7200);
    assert!(!s.accept(&json!({"event":"finished","token":9})));
    assert_eq!(s.player.lock().unwrap().reserve, 0);
    s.reset(10);
    frame(&s, 10, 128, 600, 720);
    s.accept(&json!({"event":"voicing","generation":0,"id":9}));
    s.set_input(2);
    s.accept(&json!({"event":"voicing","generation":2,"id":10}));
    let mut buf = [1; 7200];
    s.player
        .lock()
        .unwrap()
        .render(&mut buf, 1, 24000, s.held(), |v| (v * 32768.) as i16);
    assert_eq!(buf, [0; 7200]);
    assert_eq!(s.queued(), 720);
    s.reset(11);
    frame(&s, 10, 20, 111, 288);
    assert_eq!(s.queued(), 0);
    assert_eq!(s.player.lock().unwrap().reserve, 0);
    s.release(10);
    frame(&s, 11, 100, 987, 6144);
    frame(&s, 11, 100, 654, 4800);
    assert_eq!(s.player.lock().unwrap().reserve, 0);
    assert_eq!(s.queued(), 10944);
}

#[test]
fn repeated_clock_traces_cover_a_slow_producer_without_changing_pcm() {
    // Two 256 ms chunks. The second arrives 356 ms after the first.
    for delay in [0, 120] {
        let s = Sound::new();
        let mut data = Vec::new();
        for time in 0..650 {
            if time == 0 {
                frame(&s, 0, delay, 500, 6144);
            }
            if time == 356 {
                frame(&s, 0, 0, 501, 6144);
                s.accept(&json!({"event":"finished","token":0}));
            }
            let mut b = [0; 24];
            s.player
                .lock()
                .unwrap()
                .render(&mut b, 1, 24000, false, |v| (v * 32768.) as i16);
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
