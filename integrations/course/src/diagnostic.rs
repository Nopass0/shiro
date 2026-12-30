//! Fixture for the live window message loop. It posts only to this process's own window.
//! No OS input events are generated. BMPs contain only our private logical canvas.
use super::*;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

pub(super) struct Diagnostics {
    folder: PathBuf,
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
    pub(super) fn new(scheduler: &'static str) -> io::Result<Self> {
        let folder = PathBuf::from("course-check");
        // Never merge runs or overwrite a previous capture.
        std::fs::create_dir(&folder)?;
        Ok(Self {
            folder,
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
            send(wnd, WM_KEYDOWN, 32, 0)?;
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
    fn report(&mut self) -> io::Result<()> {
        require(
            self.cpu.len() == 596 && self.gap.len() == 591 && !self.net.is_empty(),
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
 "seed":48332,"joint_turn_at_51_deg":{:.6},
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
            self.turn,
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
