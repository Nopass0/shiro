use super::*;
use crate::pages::layout_tests::{click, draw, fixture, surface, text_rect};

const IDEA: &str = "Сыграем в шахматы? Можно обдумать несколько ходов вперёд.";

fn reply(seq: u64, enabled: bool) -> Value {
    json!({"event":"initiative","seq":seq,
        "state":{"enabled":enabled,"persistent":true,"learned":true,"can_undo":true,"selected":"chess"},
        "idea":{"kind":"suggestion","activity":"chess","text":IDEA}
    })
}

fn due() -> Ideas {
    let mut s = Ideas::default();
    let seq = s.begin("enable");
    s.consume(&reply(seq, true), true);
    s.focused = true;
    s.quiet_since = Some(Instant::now() - IDLE);
    s
}

#[test]
fn unsolicited_cards_need_live_permission_quiet_and_focus() {
    let mut s = Ideas::default();
    let seq = s.begin("state");
    s.consume(&reply(seq, true), true);
    assert!(!s.enabled && !s.due());
    let seq = s.begin("opinion");
    assert_eq!(s.consume(&reply(seq, false), true).as_deref(), Some(IDEA));
    assert!(!s.enabled && !s.offer.unwrap().rateable);
    let mut s = due();
    assert!(s.due());
    s.focused = false;
    assert!(!s.due());
    s.focused = true;
    let seq = s.begin("tick");
    assert!(s.consume(&reply(seq, true), true).is_none());
    assert!(s.offer.as_ref().unwrap().rateable);
    assert!(!s.due());
    for op in ["tick", "opinion"] {
        let mut s = due();
        let seq = s.begin(op);
        s.consume(&reply(seq, true), false);
        assert!(s.offer.is_none());
        let seq = s.begin(op);
        s.disable();
        s.consume(&reply(seq, true), true);
        assert!(s.offer.is_none() && !s.enabled);
    }
    let mut s = due();
    s.voice = true;
    let seq = s.begin("tick");
    assert_eq!(s.consume(&reply(seq, true), true).as_deref(), Some(IDEA));
    assert!(s.consume(&reply(seq, true), true).is_none());
}

#[test]
fn no_card_when_editing_waiting_or_interrupted() {
    let (_, mut app) = fixture(Page::Chat);
    assert!(app.free_for_idea());
    app.state.ideas = due();
    app.state.text = "Дописать".into();
    assert!(!app.free_for_idea());
    app.state.text.clear();
    app.state.busy = true;
    assert!(!app.free_for_idea());
    app.state.busy = false;
    app.state.result = json!({"status":"confirm"});
    assert!(!app.free_for_idea());
    app.state.result = Value::Null;
    app.state.partial = "Слушаю…".into();
    assert!(!app.free_for_idea());
    app.state.partial.clear();
    app.state.ideas.voice = true;
    let seq = app.state.ideas.begin("tick");
    app.idea_touch();
    app.idea_message(&reply(seq, true));
    assert!(app.state.ideas.offer.is_none());
    app.state.halt.interrupt();
    app.tick();
    app.idea_message(&reply(seq, true));
    assert!(!app.state.ideas.enabled && !app.state.ideas.voice && !app.state.mic);
    assert!(app.state.ideas.offer.is_none() && !app.state.pending);
}

#[test]
fn narrow_card_feedback_remains_above_the_entry() {
    for size in [vec2(886., 644.), vec2(892., 832.), vec2(1100., 780.)] {
        let (ctx, mut app) = fixture(Page::Chat);
        app.state.ideas = due();
        let seq = app.state.ideas.begin("tick");
        app.idea_message(&reply(seq, true));
        let out = draw(&ctx, &mut app, size, vec![]);
        let review = surface(&out, IDEA, PANEL);
        let input = surface(&out, "Отправить", PANEL);
        assert!(review.bottom() + 6. <= input.top() && input.bottom() < size.y - 18.);
        for label in ["Нравится", "Не подходит", "Позже", "Закрыть"] {
            let r = surface(&out, label, ROW);
            assert!(review.contains_rect(r));
        }
        for label in [
            "Инициатива",
            "Озвучивать идеи",
            "Предложи",
            "Сбросить",
            "Отменить оценку",
        ] {
            assert!(text_rect(&out, label).bottom() <= review.top());
        }
        let token = app.state.token;
        click(
            &ctx,
            &mut app,
            size,
            text_rect(&out, "Озвучивать идеи").center(),
        );
        assert!(!app.state.talk && !app.state.ideas.voice && app.state.token == token);
        click(&ctx, &mut app, size, text_rect(&out, "Закрыть").center());
        assert!(app.state.ideas.offer.is_none() && !app.state.pending);
    }
}

#[cfg(not(windows))]
#[test]
#[ignore = "Real local model worker and 120 seconds of quiet. Requires a new temporary profile."]
fn initiative_live_ipc() {
    use std::{env, fs, thread};
    let profile = PathBuf::from(env::var_os("LOCALAPPDATA").expect("empty throwaway directory"));
    assert!(profile.starts_with(env::temp_dir()) && !profile.exists());
    let size = vec2(892., 832.);
    let (ctx, mut app) = fixture(Page::Chat);
    app.state.ready = false;
    app.state.pix = false;
    app.root = env::current_dir().unwrap();
    app.worker = Some(Worker::open(&app.root, false, None, ctx.clone()).unwrap());
    let wait = |app: &mut App, seconds: u64, good: fn(&App) -> bool| {
        let start = Instant::now();
        loop {
            let out = draw(&ctx, app, size, vec![]);
            assert!(app.state.warning.is_empty(), "{}", app.state.warning);
            if good(app) {
                return out;
            }
            assert!(
                start.elapsed().as_secs() < seconds,
                "worker timeout: {:?} {} {:?}",
                app.state.ideas.waiting,
                app.state.ideas.note,
                app.state.ideas.idle()
            );
            thread::sleep(Duration::from_millis(if seconds >= 120 { 180 } else { 25 }));
        }
    };
    let out = wait(&mut app, 20, |a| {
        a.state.ready && a.state.ideas.waiting.is_none()
    });
    assert!(!app.state.ideas.enabled && app.state.lines.is_empty());
    let start = Instant::now();
    click(&ctx, &mut app, size, text_rect(&out, "Инициатива").center());
    wait(&mut app, 4, |a| a.state.ideas.enabled);
    println!("Local worker ready, opt-in acknowledged. Waiting for quiet.");
    let out = wait(&mut app, 135, |a| a.state.ideas.offer.is_some());
    println!("First offer after {:?}", start.elapsed());
    assert!(start.elapsed() >= IDLE);
    assert!(app.state.ideas.offer.as_ref().unwrap().rateable);
    assert!(!app.state.talk && !app.state.mic && !app.state.system && !app.state.busy);
    assert_eq!(app.state.id, 0);
    click(
        &ctx,
        &mut app,
        size,
        text_rect(&out, "Не подходит").center(),
    );
    wait(&mut app, 4, |a| a.state.ideas.can_undo);
    let file = profile.join("Shiro/initiative.json");
    let read = || -> Value { serde_json::from_slice(&fs::read(&file).unwrap()).unwrap() };
    let counts = read()["values"].as_array().unwrap().clone();
    assert_eq!(counts.len(), 16);
    assert_eq!(counts.iter().filter(|n| n.as_u64() == Some(1)).count(), 1);
    app.idea_vote("undo");
    wait(&mut app, 4, |a| !a.state.ideas.learned);
    app.idea_outcome("chess", true);
    wait(&mut app, 4, |a| a.state.ideas.learned);
    assert_eq!(read()["values"][2], 1);
    app.ask("Широ, ты что думаешь?", false);
    wait(&mut app, 4, |a| a.state.ideas.offer.is_some());
    assert_eq!(app.state.id, 0);
    app.state.halt.interrupt();
    app.tick();
    assert!(!app.state.ideas.enabled && app.state.ideas.offer.is_none());
    app.idea_state();
    wait(&mut app, 4, |a| a.state.ideas.waiting.is_none());
    assert!(!app.state.ideas.enabled);
    assert!(app.state.target.is_none() && app.state.shot.is_none() && !app.state.pending);
}

#[test]
fn stale_packets_and_malformed_ideas_cannot_request_voice() {
    let mut s = due();
    s.voice = true;
    let seq = s.begin("tick");
    let mut wrong = reply(seq, true);
    wrong["id"] = json!(1);
    assert!(s.consume(&wrong, true).is_none());
    let mut invalid = reply(seq, true);
    invalid["idea"]["activity"] = json!("desktop");
    assert!(s.consume(&invalid, true).is_none() && s.offer.is_none());
    let seq = s.begin("tick");
    s.waiting = Some(("tick", Instant::now() - TIMEOUT - Duration::from_secs(1)));
    assert!(s.consume(&reply(seq, true), true).is_none() && s.offer.is_none());
    let seq = s.begin("opinion");
    let mut ack = reply(seq, true);
    ack["state"]["tick_in"] = json!(1500);
    assert_eq!(s.consume(&ack, true).as_deref(), Some(IDEA));
    assert!(!s.due());
    let seq = s.begin("turn");
    ack["seq"] = json!(seq);
    ack["state"]["tick_in"] = Value::Null;
    assert!(s.consume(&ack, true).is_none());
    assert!(!s.armed);
}

#[test]
fn explicit_phrases_cannot_enable_auto_or_implicitly_authorize_actions() {
    let (_, mut app) = fixture(Page::Chat);
    assert!(!app.idea_phrase("включи инициативу"));
    assert!(!app.idea_phrase("напечатай «выключи инициативу»"));
    app.state.id = 17;
    assert!(app.idea_phrase("ты что думаешь"));
    assert_eq!(app.state.id, 17);
    assert!(!app.state.busy && !app.state.pending && !app.state.ideas.enabled);
    app.state.ideas = due();
    let mut msg = json!({"cmd":"ask","id":19,"text":"пример"});
    app.idea_turn(&mut msg);
    assert!(msg["idea_seq"].is_u64());
    assert_eq!(msg["id"], 19);
    assert!(app.idea_phrase("не мешай"));
    assert!(!app.state.ideas.enabled && app.state.ideas.offer.is_none());
    let mut msg = json!({"cmd":"ask","id":20,"text":"пример"});
    app.idea_turn(&mut msg);
    assert!(msg.get("idea_seq").is_none());
}

#[test]
fn automatic_voice_needs_consent_and_rejects_stale_focus() {
    let (ctx, mut app) = fixture(Page::Chat);
    app.state.ideas = due();
    app.state.talk = true;
    let size = vec2(886., 644.);
    let out = draw(&ctx, &mut app, size, vec![]);
    assert!(!app.state.ideas.voice);
    click(
        &ctx,
        &mut app,
        size,
        text_rect(&out, "Озвучивать идеи").center(),
    );
    assert!(app.state.ideas.voice && !app.state.mic && !app.state.system);
    app.state.talk = false;
    app.idea_tick();
    assert!(!app.state.ideas.voice);
    app.state.talk = true;
    let seq = app.state.ideas.begin("tick");
    app.state.ideas.focused = false;
    app.idea_message(&reply(seq, true));
    assert!(app.state.ideas.offer.is_none() && !app.state.emitting);
}
