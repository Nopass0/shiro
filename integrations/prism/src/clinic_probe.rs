//! Win32 application-only replay, using the same commands as interactive UI.
use super::*;
use crate::clinic::Phase;
use crate::lesson::Plan;
use std::io::Write;
use std::path::Path;

fn expect(ok: bool, label: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::other(label.to_string()))
    }
}

fn check(index: usize, window: &Window) -> io::Result<()> {
    let state = &window.clinic;
    let pair = &window.pair;
    let (phase, attempts, finish, arm) = match index {
        0 => (Phase::Offered, 0, 0, 3),
        1 => (Phase::Offered, 1, 0, 1),
        2 => (Phase::AwaitingCheck, 2, 148, 1),
        3 => (Phase::Verified, 2, 148, 1),
        _ => return Err(io::Error::other("Unknown lesson stage")),
    };
    expect(
        window.done() && !window.running && window.tick() == 160,
        "Incomplete replay",
    )?;
    expect(
        pair[0].finish == 0 && pair[0].world.hits == 3 && pair[0].controller.plan == Plan::Normal,
        "Baseline changed",
    )?;
    expect(
        pair[1].finish == finish
            && state.phase == phase
            && state.attempts() == attempts
            && state.arm() == Some(Plan::Retry(arm)),
        "Unexpected learning sequence",
    )?;
    if index == 1 {
        expect(
            pair[1].controller.skipped == 10 && pair[1].controller.postponed == 0,
            "Wrong lateral reduction",
        )?;
    }
    if index >= 2 {
        expect(
            pair[1].controller.skipped == 0
                && pair[1].controller.postponed == 2
                && pair[1].world.joint == 9
                && pair[1].world.hits == 0,
            "Wrong combination of controls",
        )?;
    }
    Ok(())
}

fn advance(window: &mut Window) -> io::Result<()> {
    window.advance();
    for t in &window.pair {
        if (!t.changed || !t.walking) && t.action != crate::brain::Action::default() {
            return Err(io::Error::other("Action after stop"));
        }
    }
    window.render();
    Ok(())
}

pub(super) fn replay(mut out: Option<&mut dyn Write>) -> io::Result<()> {
    let mut w = Window::new(false, "own-canvas")?;
    expect(
        w.hit(1100, 785) == Some(Command::Lesson),
        "Button not visible",
    )?;
    let mut start = Instant::now();
    let mut ticks = 0;
    let mut cpu = Duration::ZERO;
    let mut peak = Duration::ZERO;
    let mut results = Vec::<(usize, u16, u16, u16, u16, u16)>::new();
    for stage in 0..4 {
        w.key(if stage == 0 { 0x74 } else { 0x20 });
        expect(w.running && w.tick() == 0, "No visible start")?;
        while !w.done() {
            let now = Instant::now();
            advance(&mut w)?;
            let dt = now.elapsed();
            cpu += dt;
            peak = peak.max(dt);
            ticks += 1;
            if let Some(raw) = out.as_mut() {
                w.paint.emit(raw)?;
            }
            if out.is_none() && stage == 2 && w.tick() == 13 {
                w.paint.save(Path::new("prism-delay.bmp"))?;
            }
        }
        check(stage, &w)?;
        if out.is_none() {
            w.paint
                .save(Path::new(&format!("prism-lesson{stage}.bmp")))?;
        }
        let c = &w.pair[1];
        results.push((
            w.clinic.attempts(),
            c.finish,
            c.world.hits,
            c.controller.skipped,
            c.controller.postponed,
            c.world.joint,
        ));
    }
    let wall = start.elapsed();
    start = Instant::now();
    w.key(0x74);
    expect(
        !w.clinic.active() && !w.running && w.tick() == 0,
        "Failed to reset lesson",
    )?;
    w.key(0x74);
    for _ in 0..160 {
        w.advance()
    }
    expect(w.clinic.phase == Phase::Offered, "Missing second lesson")?;
    w.key(0x20);
    for _ in 0..23 {
        w.advance()
    }
    w.key(0x1b);
    expect(
        w.clinic.phase == Phase::Rejected
            && w.done()
            && w.pair
                .iter()
                .all(|m| m.action == crate::brain::Action::default()),
        "Esc did not clear",
    )?;
    w.render();
    if out.is_none() {
        w.paint.save(Path::new("prism-cancel.bmp"))?;
    }
    w.key(0x74);
    w.key(0x74);
    for _ in 0..160 {
        w.advance()
    }
    w.key(0x27);
    expect(
        !w.running && !w.clinic.active() && w.tick() == 0,
        "Map change retained a lesson",
    )?;
    w.key(0x72);
    w.key(0x20);
    while !w.done() {
        w.advance()
    }
    expect(w.can_offer(), "F3 lost example")?;
    w.key(0x1b);
    expect(!w.can_offer(), "Stopped attempt retained a lesson")?;
    w.key(0x72);
    w.key(0x20);
    w.advance();
    w.key(0x46);
    w.key(0x46);
    while !w.done() {
        w.advance()
    }
    expect(
        !w.can_offer() && Clinic::can_learn(&w.pair[1]),
        "Quick freeze allowed a lesson",
    )?;
    w.key(0x72);
    w.key(0x20);
    while !w.done() {
        w.advance()
    }
    w.key(0x74);
    expect(
        w.clinic.phase == Phase::Active && w.tick() == 0,
        "Explicit opt-in on F3 failed",
    )?;
    for _ in 0..20 {
        w.advance()
    }
    w.key(0x46);
    while !w.done() {
        w.advance()
    }
    expect(
        w.clinic.phase == Phase::Rejected && w.clinic.arm().is_none(),
        "Lost signal saved a profile",
    )?;
    if out.is_none() {
        let mut report = std::fs::File::create_new("lesson.json")?;
        writeln!(report,"{{\"ticks\":{ticks},\"render_included\":true,\"mean_pair_us\":{},\"peak_pair_us\":{},\"wall_ms\":{},\"aborts_ms\":{},\"cancelled\":true,\"cleared_on_map\":true,\"frozen_input_discarded\":true,\"steps\":[",cpu.as_micros()/ticks,peak.as_micros(),wall.as_millis(),start.elapsed().as_millis())?;
        for (i, (attempts, finish, hits, side, jump, joint)) in results.into_iter().enumerate() {
            writeln!(report,"{{\"attempts\":{attempts},\"finish\":{finish},\"hits\":{hits},\"removed_side\":{side},\"delayed_jump\":{jump},\"joint\":{joint}}}{}",if i<3{","}else{""})?;
        }
        writeln!(report, "]}}")?;
    }
    Ok(())
}
