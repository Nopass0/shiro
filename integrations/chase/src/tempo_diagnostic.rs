//! Native integration test. All scripted input stays within this single HWND.
use super::*;

// Demonstrate a loop in the private arena. Both recordings use the same
// script; no simulated movement is supplied to the following autonomous run.
fn example_key(tick: u32) -> Option<(usize, bool)> {
    match tick {
        2 => Some((0x27, true)),
        80 => Some((0x10, true)),
        91 => Some((0x20, true)),
        94 => Some((0x20, false)),
        151 => Some((0x27, false)),
        _ => None,
    }
}

impl Diagnostics {
    pub(in crate::ui) fn expected_focus_loss(&self) -> bool {
        self.specialized && self.phase == 2
    }

    pub(super) fn tempo_test(
        &mut self,
        wnd: Handle,
        ui: &Window,
        stamp: Instant,
        begin: bool,
    ) -> io::Result<bool> {
        require(!self.expired(), "Tempo check timed out")?;
        let arena = &ui.arena;
        let lesson = ui.tempo.lesson;
        let pace = arena.pilot.pace;
        let key = |n, down| send(wnd, if down { WM_KEYDOWN } else { practice::UP }, n, 0);
        let start_lesson = || -> io::Result<()> {
            click(wnd, ui, Command::Lesson)?;
            key(0x57, true)
        };
        if begin {
            require(
                self.phase == 0 && !ui.running && ui.tempo.saved.is_none(),
                "Unexpected initial preference",
            )?;
            self.capture(ui, "tempo-before")?;
            self.phase = 1;
            self.started = stamp;
            self.active_start = clock::process_ticks()?;
            start_lesson()?;
            return Ok(false);
        }
        unsafe {
            GdiFlush();
        }
        self.render.push(stamp.elapsed().as_nanos() as u64);
        if matches!(self.phase, 4 | 6) && arena.last.fresh {
            self.net.push((arena.last.us * 1e3) as u64);
        }
        if let Some(t) = self.prior {
            self.gap
                .push(stamp.saturating_duration_since(t).as_nanos() as u64);
        }
        self.prior = Some(stamp);
        require(
            arena.score.wrong == 0 && arena.score.stale == 0 && arena.score.old == 0,
            "Unsafe virtual mark",
        )?;
        match self.phase {
            1 => {
                let d = lesson.ok_or_else(|| io::Error::other("First lesson missing"))?;
                if d.ticks == 6 {
                    self.phase = 2;
                    send(wnd, 8, 0, 0)?; // WM_KILLFOCUS while W is still down
                    click(wnd, ui, Command::Run)?;
                }
            }
            2 => {
                require(
                    arena.w.step == 1
                        && ui.tempo.held == 0
                        && lesson.is_none()
                        && ui.tempo.saved.is_none(),
                    "Lost-focus lesson retained",
                )?;
                self.capture(ui, "tempo-cancelled")?;
                self.phase = 3;
                click(wnd, ui, Command::Speed)?;
                click(wnd, ui, Command::Speed)?;
                start_lesson()?;
            }
            3 => {
                require(arena.rate == Rate::Full, "Incorrect demonstration rate")?;
                if let Some(d) = lesson {
                    require(d.forward == d.ticks, "W did not reach the lesson")?;
                    if let Some((k, down)) = example_key(d.ticks) {
                        key(k, down)?;
                    }
                    match d.ticks {
                        52 => self.capture(ui, "tempo-walk")?,
                        93 => self.capture(ui, "tempo-run")?,
                        _ => (),
                    }
                } else {
                    require(
                        !ui.running
                            && arena.w.seed == FIRST + 1
                            && arena.w.step == 0
                            && ui.tempo.held == 0
                            && ui.tempo.saved == Some(0.5),
                        "Lesson or reset failed",
                    )?;
                    self.capture(ui, "tempo-ready")?;
                    self.phase = 4;
                    key(0x10, false)?;
                    key(0x57, false)?;
                    click(wnd, ui, Command::Run)?;
                }
            }
            4 => {
                require(pace.fraction == Some(0.5), "Lost personalized setting")?;
                if arena.last.read.action.mixed() && !self.jump {
                    self.capture(ui, "tempo-jump")?;
                    self.jump = true;
                }
                if arena.state != State::Active {
                    let f = pace.tally.forward;
                    let r = pace.tally.run;
                    require(
                        arena.state == State::Done
                            && arena.score.good_tags == 3
                            && self.jump
                            && f > 5
                            && r > 0
                            && pace.modified > 0
                            && r.abs_diff(f / 2) <= 2,
                        "Personalized trial failed",
                    )?;
                    self.capture(ui, "tempo-finished")?;
                    self.rows.push(tempo_row(ui));
                    self.phase = 5;
                    for _ in 0..2 {
                        click(wnd, ui, Command::Speed)?;
                    }
                    click(wnd, ui, Command::Run)?;
                }
            }
            5 => {
                require(
                    arena.rate == Rate::Slow
                        && ui.tempo.saved == Some(0.5)
                        && pace.fraction.is_none()
                        && pace.modified == 0,
                    "5 Hz fallback failed",
                )?;
                if arena.w.step == 10 {
                    self.capture(ui, "tempo-slow")?;
                    self.phase = 6;
                    click(wnd, ui, Command::Forget)?;
                    for _ in 0..3 {
                        click(wnd, ui, Command::Speed)?;
                    }
                    click(wnd, ui, Command::Run)?;
                }
            }
            6 => {
                require(
                    arena.w.seed == FIRST + 1
                        && arena.rate == Rate::Full
                        && ui.tempo.saved.is_none()
                        && pace.fraction.is_none()
                        && pace.modified == 0,
                    "Forget did not restore original policy",
                )?;
                if arena.state != State::Active {
                    require(
                        arena.state == State::Done && arena.score.good_tags == 3,
                        "Default route failed",
                    )?;
                    self.capture(ui, "tempo-forgotten")?;
                    self.rows.push(tempo_row(ui));
                    let wall_ms = self.started.elapsed().as_secs_f64() * 1000.;
                    let cpu_ms =
                        (clock::process_ticks()?.saturating_sub(self.active_start)) as f64 / 1e4;
                    let text = format!(
                        r#"{{
"mode":"Local lesson. Messages sent to own HWND only.",
"scheduler":"{}",
"ticks":160,"walked":160,"sprint":80,"support_map":{FIRST},"target_map":{},
"focus_loss_cancelled":true,"disabled_at_5hz":true,"forgotten":true,
"wall_ms":{wall_ms:.3},"cpu_ms":{cpu_ms:.3},
"step_paint_ms":{},"decision_ms":{},"between_steps_ms":{},
"trials":[{}]
}}"#,
                        self.scheduler,
                        FIRST + 1,
                        stats(&mut self.render),
                        stats(&mut self.net),
                        stats(&mut self.gap),
                        self.rows.join(",")
                    );
                    let mut f = File::create_new(self.folder.join("tempo.json"))?;
                    writeln!(f, "{text}")?;
                    return Ok(true);
                }
            }
            _ => return Err(io::Error::other("Unknown tempo test stage")),
        }
        Ok(false)
    }
}
fn tempo_row(ui: &Window) -> String {
    let a = &ui.arena;
    let s = a.score;
    let p = a.pilot.pace;
    format!(
        r#"{{"personalized":{},"ticks":{},"goals":{},"wrong":{},"stale":{},"joint":{},"walked":{},"sprint":{},"modified":{},"starts":{}}}"#,
        p.fraction.is_some(),
        a.w.step,
        s.good_tags,
        s.wrong,
        s.stale,
        s.simultaneous,
        p.tally.forward,
        p.tally.run,
        p.modified,
        p.starts
    )
}

#[cfg(feature = "reel")]
pub(in crate::ui) fn reel() -> io::Result<()> {
    let mut ui = Window::new(false, "offline")?;
    let mut out = io::stdout().lock();
    let mut frame = |ui: &mut Window, times: usize| -> io::Result<()> {
        ui.render();
        for _ in 0..times {
            ui.paint.emit(&mut out)?;
        }
        Ok(())
    };
    ui.reset(FIRST, Rate::Full);
    frame(&mut ui, 18)?;
    ui.control(Command::Lesson);
    frame(&mut ui, 22)?;
    ui.lesson_key(0x57, true);
    for i in 0..160 {
        if let Some((k, down)) = example_key(i) {
            ui.lesson_key(k, down);
        }
        ui.tick();
        frame(&mut ui, 1)?;
    }
    require(ui.tempo.saved == Some(0.5), "Wrong scripted demo")?;
    frame(&mut ui, 24)?;
    ui.control(Command::Run);
    while ui.running {
        ui.tick();
        frame(&mut ui, 1)?;
    }
    require(ui.arena.state == State::Done, "No intercept")?;
    frame(&mut ui, 38)?;
    ui.control(Command::Forget);
    frame(&mut ui, 24)?;
    ui.control(Command::Run);
    while ui.running {
        ui.tick();
        frame(&mut ui, 1)?;
    }
    frame(&mut ui, 36)
}
