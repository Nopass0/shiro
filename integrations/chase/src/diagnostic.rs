//! Fixture for the live window message loop. It posts only to this process's own window.
//! No OS input events are generated. BMPs contain only our private logical canvas.
use super::*;
#[cfg(feature = "tempo")]
#[path = "tempo_diagnostic.rs"]
pub(super) mod tempo;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

pub(super) struct Diagnostics {
    folder: PathBuf,
    #[cfg(feature = "tempo")]
    specialized: bool,
    issued: Option<u8>,
    phase: u8,
    started: Instant,
    prior: Option<Instant>,
    turning: bool,
    net: Vec<u64>,
    render: Vec<u64>,
    gap: Vec<u64>,
    rows: Vec<String>,
    jump: bool,
    scheduler: &'static str,
    idle_process: u64,
    idle_wall_ms: f64,
    idle_polls: u32,
    active_start: u64,
    polls: u32,
    jitter: Vec<u64>,
}
fn require(ok: bool, detail: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::other(detail.to_owned()))
    }
}
fn send(wnd: Handle, message: u32, key: usize, param: isize) -> io::Result<()> {
    if unsafe { PostMessageW(wnd, message, key, param) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
fn click(wnd: Handle, ui: &Window, cmd: Command) -> io::Result<()> {
    let b = ui
        .buttons
        .iter()
        .find(|b| b.cmd == cmd)
        .ok_or_else(|| io::Error::other("missing button"))?;
    let r = target(wnd);
    let x = r.left + (b.x + b.w / 2) * (r.right - r.left) / W;
    let y = r.top + (b.y + b.h / 2) * (r.bottom - r.top) / H;
    let pos = (y as isize) << 16 | x as isize;
    send(wnd, WM_LBUTTONDOWN, 1, pos)?;
    send(wnd, WM_LBUTTONUP, 0, pos)
}
fn ms(us: u64) -> f64 {
    us as f64 / 1e6
}
fn stats(v: &mut [u64]) -> String {
    if v.is_empty() {
        return "null".to_string();
    }
    v.sort_unstable();
    let n = v.len();
    let get = |p: usize| ms(v[(p * n).div_ceil(100).max(1) - 1]);
    format!(
        r#"{{"n":{n},"p50":{:.6},"p95":{:.6},"max":{:.6},"gt50":{}}}"#,
        get(50),
        get(95),
        get(100),
        v.iter().filter(|&&t| t > 50_000_000).count()
    )
}

impl Diagnostics {
    pub(super) fn new(scheduler: &'static str) -> io::Result<Self> {
        #[cfg(feature = "tempo")]
        let specialized = std::env::args_os()
            .nth(1)
            .is_some_and(|a| a == "--tempo-test");
        #[cfg(feature = "tempo")]
        let folder = PathBuf::from(if specialized {
            "tempo-check"
        } else {
            "chase-check"
        });
        #[cfg(not(feature = "tempo"))]
        let folder = PathBuf::from("chase-check");
        // Never merge runs or overwrite a previous capture.
        std::fs::create_dir(&folder)?;
        Ok(Self {
            #[cfg(feature = "tempo")]
            specialized,
            folder,
            issued: None,
            phase: 0,
            started: Instant::now(),
            prior: None,
            turning: false,
            net: vec![],
            render: vec![],
            gap: vec![],
            rows: vec![],
            jump: false,
            scheduler,
            idle_process: 0,
            idle_wall_ms: 0.,
            idle_polls: 0,
            active_start: 0,
            polls: 0,
            jitter: vec![],
        })
    }
    pub(super) fn poll(&mut self) {
        self.polls += 1;
    }
    pub(super) fn begin_idle(&mut self) -> io::Result<()> {
        self.started = Instant::now();
        self.idle_process = clock::process_ticks()?;
        Ok(())
    }
    pub(super) fn error(&self, e: &io::Error) {
        if let Ok(mut f) = File::create_new(self.folder.join("error.txt")) {
            let _ = writeln!(f, "stage {}: {e}", self.phase);
        }
    }
    pub(super) fn expired(&self) -> bool {
        self.started.elapsed().as_secs() > 120
    }
    fn capture(&self, ui: &Window, name: &str) -> io::Result<()> {
        ui.paint.save(&self.folder.join(format!("{name}.bmp")))
    }
    fn store(&mut self, ui: &Window) {
        let a = &ui.arena;
        let s = a.score;
        self.rows.push(format!(r#"{{"phase":{},"scene":{},"rate":"{:?}","state":"{:?}","ticks":{},"goals":{},"marks":{},"wrong":{},"selected_wrong":{},"joint":{},"fresh":{},"stale":{},"drops":{},"switch":{},"freeze_last":{},"mapper":{},"gain":{:.3}}}"#,
            self.phase,ui.level,a.rate,a.state,a.w.step,s.good_tags,s.tags,s.wrong,s.false_choice,s.simultaneous,s.found,s.stale,s.blocked,ui.switch_at,ui.freeze_at,a.pilot.optics.valid(),a.pilot.optics.gain));
        self.prior = None;
    }
    fn finish(&mut self) -> io::Result<()> {
        let active_ticks = clock::process_ticks()?.saturating_sub(self.active_start);
        let text = format!(
            r#"{{
"simulation":"Shiro Chase / own window and private DIB",
"seed":{FIRST},
"scheduler":"{}",
"input":"messages posted to own HWND",
"idle":{{"timer_polls":{},"wall_ms":{:.3},"cpu_ms":{:.3}}},
"active":{{"timer_polls":{},"wall_ms":{:.3},"cpu_ms":{:.3}}},
"ms":{{"step_and_dib":{},"fresh_decision":{},"between_steps":{},"absolute_deviation_from_50ms":{}}},
"trials":[{}]
}}"#,
            self.scheduler,
            self.idle_polls,
            self.idle_wall_ms,
            self.idle_process as f64 / 1e4,
            self.polls,
            self.started.elapsed().as_secs_f64() * 1e3,
            active_ticks as f64 / 1e4,
            stats(&mut self.render),
            stats(&mut self.net),
            stats(&mut self.gap),
            stats(&mut self.jitter),
            self.rows.join(",\n")
        );
        let mut f = File::create_new(self.folder.join("summary.json"))?;
        writeln!(f, "{text}")?;
        Ok(())
    }
    pub(super) fn observe(
        &mut self,
        wnd: Handle,
        ui: &Window,
        stamp: Instant,
        begin: bool,
    ) -> io::Result<bool> {
        #[cfg(feature = "tempo")]
        if self.specialized {
            return self.tempo_test(wnd, ui, stamp, begin);
        }
        let a = &ui.arena;
        require(!self.expired(), "Diagnostic timed out")?;
        require(a.w.seed == FIRST, "Unexpected map")?;
        if begin {
            require(
                self.phase == 0 && !ui.running && a.w.step == 0,
                "Unexpected initial state",
            )?;
            let process = clock::process_ticks()?;
            self.idle_process = process.saturating_sub(self.idle_process);
            self.idle_wall_ms = self.started.elapsed().as_secs_f64() * 1e3;
            self.idle_polls = self.polls;
            self.polls = 0;
            self.active_start = process;
            self.started = stamp;
            self.capture(ui, "ready")?;
            self.phase = 1;
            click(wnd, ui, Command::Run)?;
            return Ok(false);
        }
        unsafe {
            GdiFlush();
        }
        self.render.push(stamp.elapsed().as_nanos() as u64);
        if a.last.fresh {
            self.net.push((a.last.us * 1e3) as u64);
        }
        if let Some(t) = self.prior {
            let gap = stamp.saturating_duration_since(t).as_nanos() as u64;
            self.gap.push(gap);
            self.jitter.push(gap.abs_diff(50_000_000));
        }
        self.prior = Some(stamp);
        require(
            a.score.wrong == 0 && a.score.stale == 0,
            "Wrong target or repeated action",
        )?;
        match self.phase {
            1 => {
                if self.issued.is_none() && a.last.read.action.keys & FWD != 0 {
                    self.capture(ui, "before")?;
                    let new = a.next ^ 1;
                    self.issued = Some(new);
                    click(wnd, ui, Command::Pick(new))?;
                } else if self.issued.is_some() && !self.turning && a.last.fresh {
                    require(
                        Some(a.last.goal) == self.issued && ui.switch_at > 0,
                        "Old command survived",
                    )?;
                    self.turning = true;
                    self.capture(ui, "redirect")?;
                }
                if self.turning && !self.jump && a.last.read.action.mixed() {
                    self.jump = true;
                    self.capture(ui, "jump")?;
                }
                if a.last.hit && a.score.good_tags == 1 {
                    self.capture(ui, "hit")?;
                }
                if a.state != State::Active {
                    self.capture(ui, "finish")?;
                    self.store(ui);
                    require(
                        a.state == State::Done && self.jump && a.score.good_tags == 3,
                        "Missed first moving route",
                    )?;
                    self.phase = 2;
                    // Reposition the camera, alter its gain every 42 ticks, and skip callbacks.
                    for _ in 0..5 {
                        send(wnd, WM_KEYDOWN, 0x4d, 0)?;
                    }
                    send(wnd, WM_KEYDOWN, 0x43, 0)?;
                    send(wnd, WM_KEYDOWN, 0x20, 0)?;
                }
            }
            2 => {
                require(
                    ui.level == 5 && a.rate == Rate::Drop,
                    "Profile or rate did not change",
                )?;
                if a.last.hit && a.score.good_tags == 1 {
                    self.capture(ui, "moving")?;
                }
                if a.state != State::Active {
                    self.capture(ui, "shift")?;
                    self.store(ui);
                    require(
                        a.state == State::Done && a.score.simultaneous >= 1 && a.score.blocked > 0,
                        "Camera change failed",
                    )?;
                    self.phase = 3;
                    click(wnd, ui, Command::Run)?;
                }
            }
            3 => {
                if !a.frozen && a.last.read.action.keys & FWD != 0 {
                    click(wnd, ui, Command::Freeze)?;
                }
                if a.state != State::Active {
                    self.capture(ui, "stop")?;
                    self.store(ui);
                    require(
                        a.state == State::Interrupted
                            && ui.freeze_at > 0
                            && a.w.step == ui.freeze_at + 4,
                        "Freeze deadline failed",
                    )?;
                    self.phase = 4;
                    click(wnd, ui, Command::World)?;
                    click(wnd, ui, Command::Run)?;
                }
            }
            4 => {
                require(
                    ui.level == 6 && a.hide && a.score.springs == 0 && a.score.tags == 0,
                    "Moved on hidden target",
                )?;
                if a.w.step == 80 {
                    self.capture(ui, "absent")?;
                    self.store(ui);
                    self.finish()?;
                    return Ok(true);
                }
                require(
                    a.state == State::Active,
                    "Hidden-target stream stopped early",
                )?;
            }
            _ => return Err(io::Error::other("Unexpected phase")),
        }
        Ok(false)
    }
}

#[cfg(feature = "reel")]
pub(super) fn reel() -> io::Result<()> {
    let mut ui = Window::new(false, "offline")?;
    let mut output = io::stdout().lock();
    if std::env::args().nth(2).as_deref() == Some("--contrast") {
        // First incomplete 5 Hz attempt in the published standard holdout,
        // then exactly the same arena at full rate, including every tick.
        for rate in [Rate::Slow, Rate::Full] {
            ui.reset(480118, rate);
            let label = match rate {
                Rate::Slow => "Первая попытка   ·   5 кадров/с",
                _ => "Та же арена   ·   20 кадров/с",
            };
            let show = |ui: &mut Window, out: &mut std::io::StdoutLock, n: usize| {
                ui.render();
                ui.paint.rect(26, 700, 539, 33, STRIP, 12);
                ui.paint.text(39, 716, 514, 19, true, SAND, 0, label);
                for _ in 0..n {
                    ui.paint.emit(out)?;
                }
                Ok::<_, io::Error>(())
            };
            show(&mut ui, &mut output, 21)?;
            ui.control(Command::Run);
            while ui.running {
                ui.tick();
                show(&mut ui, &mut output, 1)?;
            }
            let expected = if rate == Rate::Slow {
                (300, 2)
            } else {
                (68, 3)
            };
            require(
                (ui.arena.w.step, ui.arena.score.good_tags) == expected,
                "Contrast replay diverged from checked arena",
            )?;
            show(&mut ui, &mut output, 35)?;
        }
        return Ok(());
    }
    let frame = |ui: &mut Window, out: &mut std::io::StdoutLock, n: usize| -> io::Result<()> {
        ui.render();
        for _ in 0..n {
            ui.paint.emit(out)?;
        }
        Ok(())
    };
    frame(&mut ui, &mut output, 15)?;
    ui.control(Command::Run);
    let mut redirected = false;
    while ui.running {
        ui.tick();
        if ui.switch_at > 0 && ui.arena.w.step > ui.switch_at + 9 {
            ui.over = None;
        }
        frame(&mut ui, &mut output, 1)?;
        if !redirected && ui.arena.last.read.action.keys & FWD != 0 {
            ui.over = Some(Command::Pick(ui.arena.next ^ 1));
            ui.control(Command::Pick(ui.arena.next ^ 1));
            redirected = true;
        }
    }
    ui.over = None;
    frame(&mut ui, &mut output, 18)?;
    for _ in 0..5 {
        ui.control(Command::World);
    }
    ui.control(Command::Speed);
    ui.control(Command::Run);
    while ui.running {
        ui.tick();
        frame(&mut ui, &mut output, 1)?;
    }
    frame(&mut ui, &mut output, 14)?;
    ui.control(Command::Run);
    while ui.running {
        ui.tick();
        frame(&mut ui, &mut output, 1)?;
        if !ui.arena.frozen && ui.arena.last.read.action.keys & FWD != 0 {
            ui.control(Command::Freeze);
        }
    }
    frame(&mut ui, &mut output, 31)?;
    Ok(())
}
