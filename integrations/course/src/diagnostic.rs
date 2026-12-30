//! Fixture for the live window message loop. It posts only to this process's own window.
//! No OS input events are generated. BMPs contain only our private logical canvas.
use super::*;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

pub(super) struct Diagnostics {
    folder: PathBuf,
    recovery: bool,
    phase: u8,
    started: Instant,
    prior: Option<Instant>,
    cpu: Vec<u64>,
    net: Vec<u64>,
    render: Vec<u64>,
    gap: Vec<u64>,
    rows: Vec<String>,
    turn: f32,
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
    let x = r.left + (b.at.0 + b.size.0 / 2) * (r.right - r.left) / W;
    let y = r.top + (b.at.1 + b.size.1 / 2) * (r.bottom - r.top) / H;
    let pos = (y as isize) << 16 | x as isize;
    send(wnd, WM_LBUTTONDOWN, 1, pos)?;
    send(wnd, WM_LBUTTONUP, 0, pos)
}
fn ms(us: u64) -> f64 {
    us as f64 / 1e6
}
fn stats(v: &mut [u64]) -> String {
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
    pub(super) fn new(scheduler: &'static str, recovery: bool) -> io::Result<Self> {
        let folder = PathBuf::from("course-check");
        // Never merge runs or overwrite a previous capture.
        std::fs::create_dir(&folder)?;
        Ok(Self {
            folder,
            recovery,
            phase: 0,
            started: Instant::now(),
            prior: None,
            cpu: vec![],
            net: vec![],
            render: vec![],
            gap: vec![],
            rows: vec![],
            turn: 0.,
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
    fn store(&mut self, r: &Trial) {
        self.rows.push(format!(
            r#"{{"driver":"{:?}","rate":"{:?}","result":"{:?}","tick":{},"gates":{},"finish_tick":{},"obstacle_hits":{},"jumps":{},"jump_while_turning_and_forward":{},"actions":{},"refined":{},"repeated_frames":{},"actions_on_repeat":{},"disabled_tick":{}}}"#,
            r.cfg.mode,r.cfg.rate,r.status,r.tick,r.world.gate,r.finish,r.world.hits,
            r.world.leaps,r.triples,r.actions,r.refinements,r.equal,r.equal_actions,r.stop));
        self.prior = None;
    }
    pub(super) fn observe(
        &mut self,
        wnd: Handle,
        ui: &Window,
        stamp: Instant,
        begin: bool,
    ) -> io::Result<bool> {
        let r = &ui.trial;
        require(!self.expired(), "overall timeout")?;
        require(r.cfg.seed == 48332 && !r.cfg.rolling, "wrong course")?;
        if begin {
            require(self.phase == 0 && r.tick == 0 && !ui.running, "bad start")?;
            let process = clock::process_ticks()?;
            self.idle_process = process.saturating_sub(self.idle_process);
            self.idle_wall_ms = self.started.elapsed().as_secs_f64() * 1e3;
            self.idle_polls = self.polls;
            self.polls = 0;
            self.started = stamp;
            self.active_start = process;
            self.capture(ui, "ready")?;
            self.phase = 1;
            if self.recovery {
                click(wnd, ui, Command::Stream(Rate::Mixed))?;
                click(wnd, ui, Command::Loss)?;
                click(wnd, ui, Command::Run)?;
            } else {
                send(wnd, WM_KEYDOWN, 32, 0)?;
            }
            return Ok(false);
        }
        unsafe {
            GdiFlush();
        }
        self.render.push(stamp.elapsed().as_nanos() as u64);
        self.cpu.push(r.frame_ns);
        if r.changed && r.tick < TICKS && r.stop == 0 {
            self.net.push(r.inference_ns);
        }
        if let Some(t) = self.prior {
            let gap = (stamp - t).as_nanos() as u64;
            self.gap.push(gap);
            self.jitter.push(gap.abs_diff(50_000_000));
        }
        self.prior = Some(stamp);
        #[cfg(feature = "reel")]
        ui.paint.emit(&mut std::io::stdout().lock())?;
        require(r.equal_actions == 0, "stale input")?;
        if self.recovery {
            return self.recover(wnd, ui);
        }
        let ended = r.status != Status::Running;
        match self.phase {
            1 => {
                require(
                    r.cfg.mode == Driver::Stride && r.cfg.rate == Rate::Full && r.refinements == 0,
                    "initial mode",
                )?;
                if r.tick == 51 {
                    self.capture(ui, "turn")?;
                    let keys = FWD | RUN | JUMP;
                    require(
                        r.action.keys & keys == keys && r.action.yaw.abs() >= 0.75,
                        "no joint command",
                    )?;
                    self.turn = r.action.yaw;
                }
                if ended {
                    self.capture(ui, "finish")?;
                    require(
                        r.finish == 87 && r.world.gate == 3 && r.world.hits == 0 && r.triples > 0,
                        "full-rate trial",
                    )?;
                    self.store(r);
                    self.phase = 2;
                    click(wnd, ui, Command::Motion(Driver::Gates))?;
                    click(wnd, ui, Command::Stream(Rate::Mixed))?;
                    click(wnd, ui, Command::Run)?;
                }
            }
            2 => {
                require(
                    r.cfg.mode == Driver::Gates && r.cfg.rate == Rate::Mixed,
                    "click path",
                )?;
                if ended {
                    self.capture(ui, "timeout")?;
                    require(
                        r.status == Status::Timeout && r.tick == 160 && r.world.gate == 3,
                        "mixed trial",
                    )?;
                    self.store(r);
                    self.phase = 3;
                    send(wnd, WM_KEYDOWN, 65, 0)?;
                    send(wnd, WM_KEYDOWN, 32, 0)?;
                }
            }
            3 => {
                require(
                    r.cfg.mode == Driver::Pace && r.cfg.rate == Rate::Mixed,
                    "mode key",
                )?;
                if ended {
                    self.capture(ui, "pace")?;
                    require(r.finish == 156 && r.world.gate == 3, "pace trial")?;
                    self.store(r);
                    self.phase = 4;
                    click(wnd, ui, Command::Motion(Driver::Stride))?;
                    click(wnd, ui, Command::Run)?;
                }
            }
            4 => {
                require(
                    r.cfg.mode == Driver::Stride && r.cfg.rate == Rate::Mixed,
                    "second network selection",
                )?;
                if r.tick == 36 {
                    require(
                        r.refinements == 17
                            && r.actions == 19
                            && r.action.keys & (FWD | RUN | JUMP) == FWD | RUN | JUMP
                            && r.action.yaw.abs() >= 0.75,
                        "joint corrected motion",
                    )?;
                    self.capture(ui, "correction")?;
                }
                if ended {
                    self.capture(ui, "stride")?;
                    require(
                        r.finish == 133
                            && r.world.hits == 0
                            && r.refinements == 67
                            && r.refinements < r.actions
                            && r.actions == 69,
                        "sparse trajectory",
                    )?;
                    self.store(r);
                    self.phase = 5;
                    send(wnd, WM_KEYDOWN, 49, 0)?;
                    click(wnd, ui, Command::Run)?;
                }
            }
            5 => {
                require(
                    r.cfg.mode == Driver::Stride && r.cfg.rate == Rate::Full && r.refinements == 0,
                    "rate key",
                )?;
                if r.tick == 56 {
                    send(wnd, WM_KEYDOWN, 70, 0)?;
                }
                if r.tick >= 57 {
                    require(
                        r.frozen() && !r.changed && r.action == Default::default(),
                        "input during freeze",
                    )?;
                }
                if ended {
                    self.capture(ui, "stopped")?;
                    require(
                        r.tick == 60
                            && r.status == Status::Interrupted
                            && r.stop == 60
                            && r.equal == 4,
                        "frozen frame",
                    )?;
                    self.store(r);
                    self.report()?;
                    return Ok(true);
                }
            }
            _ => return Err(io::Error::other("unknown phase")),
        }
        Ok(false)
    }
    fn recover(&mut self, wnd: Handle, ui: &Window) -> io::Result<bool> {
        let r = &ui.trial;
        let e = r.evidence;
        let m = e.monitor;
        let end = r.status != Status::Running;
        require(
            r.cfg.mode == Driver::Stride && r.equal_actions == 0,
            "stale input or wrong driver",
        )?;
        if !r.changed {
            require(
                r.action == Default::default(),
                "action on missing or duplicate frame",
            )?;
        }
        // Start with two matched attempts. Keep the slower late-loss case
        // visible, then isolate stepping back and interrupt a pending retry.
        let (rate, loss, gate, verify, lost, airborne, cleared, finish, hits) = match self.phase {
            1 => (Rate::Mixed, Loss::Before, 0, false, 36, 48, 51, 147, 4),
            2 => (Rate::Mixed, Loss::Before, 0, true, 36, 39, 42, 137, 0),
            3 => (Rate::Mixed, Loss::After, 0, true, 36, 45, 53, 154, 1),
            4 => (Rate::Half, Loss::After, 0, false, 35, 47, 49, 146, 3),
            5 => (Rate::Half, Loss::After, 0, true, 35, 45, 49, 145, 0),
            6 => (Rate::Half, Loss::After, 0, true, 35, 0, 0, 0, 0),
            7 => (Rate::Drop, Loss::Before, 1, true, 77, 78, 81, 136, 0),
            8 => (Rate::Drop, Loss::After, 0, true, 36, 0, 0, 0, 0),
            _ => return Err(io::Error::other("unknown recovery trial")),
        };
        require(
            r.cfg.rate == rate && r.exercise == Exercise { loss, gate, verify },
            "exercise configuration",
        )?;
        if r.tick < lost {
            require(
                e.lost == 0 && m.changed == 0 && m.alarm == 0,
                "unexpected change before loss",
            )?;
        }
        if r.tick == lost {
            require(
                e.lost == lost && r.action.keys & JUMP == 0,
                "expected lost jump",
            )?;
        }
        match (self.phase, r.tick) {
            (1, 46) => self.capture(ui, "barrier")?,
            (2, 36) => self.capture(ui, "lost")?,
            (2, 39) => {
                require(
                    m.alarm == 39 && r.changed && r.action.keys & JUMP != 0,
                    "missing correction",
                )?;
                self.capture(ui, "caught")?;
            }
            (3, 154) => self.capture(ui, "late")?,
            (5, 39) => {
                require(
                    r.action.keys & BACK != 0 && m.alarm == 37 && e.airborne == 0,
                    "no visible repositioning",
                )?;
                self.capture(ui, "back")?;
            }
            (5, 45) => {
                require(
                    m.retry == 45 && r.action.keys & JUMP != 0,
                    "second proposal never accepted",
                )?;
                self.capture(ui, "retry")?;
            }
            (6, 39) | (8, 40) => {
                require(
                    r.action.keys & BACK != 0,
                    "interrupt test requires pending retry",
                )?;
                click(wnd, ui, Command::Freeze)?;
            }
            (6, 40..=43) | (8, 41..=44) => require(
                r.frozen() && !r.changed && m.retry == 0,
                "retry on frozen image",
            )?,
            _ => {}
        }
        if !end {
            return Ok(false);
        }
        require(
            (e.lost, e.airborne, e.through, r.finish, r.world.hits)
                == (lost, airborne, cleared, finish, hits),
            "recovery outcome changed",
        )?;
        if self.phase == 6 {
            require(
                r.tick == 43 && r.stop == 43 && r.status == Status::Interrupted,
                "freeze deadline",
            )?;
            self.capture(ui, "cancelled")?;
        } else if self.phase == 8 {
            require(
                r.dropped && r.stop == 44 && r.tick == 44 && r.status == Status::Interrupted,
                "missed deadline on omitted callback",
            )?;
            self.capture(ui, "deadline")?;
        } else {
            require(
                r.status == Status::Finished && r.world.gate == 3,
                "course not complete",
            )?;
        }
        self.rows.push(format!(
            r#"{{"driver":"Stride","rate":"{rate:?}","gate":{},"loss":"{loss:?}","verify":{verify},"tick":{},"result":"{:?}","lost":{},"alarm":{},"back_steps":{},"retry":{},"airborne":{},"through":{},"blocked":{},"finish":{},"hits":{},"triples":{},"changes":{},"probes":{},"stale":{},"stop":{}}}"#,
            gate+1,r.tick,r.status,e.lost,m.alarm,m.backing,m.retry,e.airborne,e.through,e.blocked,r.finish,r.world.hits,r.triples,m.changed,m.probes,r.equal_actions,r.stop));
        self.prior = None;
        self.phase += 1;
        match self.phase {
            2 => {
                self.capture(ui, "plain")?;
                click(wnd, ui, Command::Verify)?;
            }
            3 => {
                self.capture(ui, "recovered")?;
                send(wnd, WM_KEYDOWN, 88, 0)?;
            }
            4 => {
                click(wnd, ui, Command::Stream(Rate::Half))?;
                send(wnd, WM_KEYDOWN, 86, 0)?;
            }
            5 => click(wnd, ui, Command::Verify)?,
            6 => self.capture(ui, "cleared")?,
            7 => {
                click(wnd, ui, Command::Gate)?;
                click(wnd, ui, Command::Loss)?;
                click(wnd, ui, Command::Loss)?;
                click(wnd, ui, Command::Stream(Rate::Drop))?;
            }
            8 => {
                require(
                    r.dropped_count > 0 && m.alarm == 78,
                    "missing callback trial",
                )?;
                self.capture(ui, "omitted")?;
                click(wnd, ui, Command::Gate)?;
                click(wnd, ui, Command::Gate)?;
                click(wnd, ui, Command::Loss)?;
            }
            9 => {
                self.report()?;
                return Ok(true);
            }
            _ => return Err(io::Error::other("transition")),
        }
        click(wnd, ui, Command::Run)?;
        Ok(false)
    }
    fn report(&mut self) -> io::Result<()> {
        let (samples, trials) = if self.recovery { (952, 8) } else { (596, 5) };
        require(
            self.cpu.len() == samples
                && self.gap.len() == samples - trials
                && self.rows.len() == trials
                && !self.net.is_empty(),
            "insufficient samples",
        )?;
        let mut f = File::create_new(self.folder.join("summary.json"))?;
        writeln!(
            f,
            r#"{{
 "fixture":"Shiro Gates / isolated Win32 event loop",
 "scheduler":"{}",
 "idle":{{"timer_polls":{},"process_cpu_ms":{:.3},"wall_ms":{:.3}}},
 "active":{{"timer_polls":{},"process_cpu_ms":{:.3}}},
 "input":"WM_KEYDOWN, WM_LBUTTONDOWN and WM_LBUTTONUP posted to own HWND",
 "capture":"own 1280x824 DIB before scaling",
 "seed":48332,"joint_turn_at_51_deg":{},
 "elapsed_ms":{:.3},
 "ms":{{
   "successive_timer_steps_within_trial":{},
   "absolute_deviation_from_50ms":{},
   "rgb_action_only_on_changed_input":{},
   "simulation_step":{},
   "step_and_dib_no_present_or_file_io":{}
 }},
 "trials":[
   {}
 ]
}}"#,
            self.scheduler,
            self.idle_polls,
            self.idle_process as f64 / 1e4,
            self.idle_wall_ms,
            self.polls,
            clock::process_ticks()?.saturating_sub(self.active_start) as f64 / 1e4,
            if self.recovery {
                "null".to_string()
            } else {
                format!("{:.6}", self.turn)
            },
            self.started.elapsed().as_secs_f64() * 1e3,
            stats(&mut self.gap),
            stats(&mut self.jitter),
            stats(&mut self.net),
            stats(&mut self.cpu),
            stats(&mut self.render),
            self.rows.join(",\n   ")
        )
    }
}
