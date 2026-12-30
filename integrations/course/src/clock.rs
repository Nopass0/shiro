//! The active window sleeps until a single deadline or a message. No spinning,
//! multimedia timer resolution changes, catch-up bursts, or periodic idle timers.
use super::*;
const HIGH_RESOLUTION: u32 = 2;
const ACCESS: u32 = 0x100002; // SYNCHRONIZE | TIMER_MODIFY_STATE
const QS_ALLINPUT: u32 = 0x4ff;
const MWMO_INPUTAVAILABLE: u32 = 4;
const PM_REMOVE: u32 = 1;
const WM_QUIT: u32 = 18;
pub(super) struct Clock {
    handle: Handle,
    due: Option<Instant>,
    name: &'static str,
}
impl Clock {
    pub(super) fn new(legacy: bool) -> io::Result<Self> {
        if legacy {
            return Ok(Self {
                handle: 0,
                due: None,
                name: "WM_TIMER_12ms",
            });
        }
        // Windows 10 before 1803 may not recognize HIGH_RESOLUTION. Fall back
        // to a normal one-shot timer, still with no periodic idle wake-ups.
        for (flag, name) in [(HIGH_RESOLUTION, "waitable_high"), (0, "waitable_standard")] {
            let h = unsafe { CreateWaitableTimerExW(null(), null(), flag, ACCESS) };
            if h != 0 {
                return Ok(Self {
                    handle: h,
                    due: None,
                    name,
                });
            }
        }
        Err(io::Error::last_os_error())
    }
    pub(super) fn name(&self) -> &'static str {
        self.name
    }
    // The queue takes priority over timeouts. Rearm a timer if the OS wakes early.
    fn wait(&mut self, until: Instant) -> io::Result<()> {
        if self.due != Some(until) {
            let remaining = until.saturating_duration_since(Instant::now());
            let ticks = remaining
                .as_nanos()
                .div_ceil(100)
                .clamp(10_000, i64::MAX as u128);
            let relative = -(ticks as i64);
            if unsafe { SetWaitableTimer(self.handle, &relative, 0, null(), null(), 0) } == 0 {
                return Err(io::Error::last_os_error());
            }
            self.due = Some(until);
        }
        match unsafe {
            MsgWaitForMultipleObjectsEx(1, &self.handle, u32::MAX, QS_ALLINPUT, MWMO_INPUTAVAILABLE)
        } {
            0 => self.due = None, // consumed the one-shot timer
            1 => {}               // messages ready
            u32::MAX => return Err(io::Error::last_os_error()),
            _ => return Err(io::Error::other("unexpected result from message wait")),
        }
        Ok(())
    }
    fn disarm(&mut self) {
        if self.due.take().is_some() {
            unsafe {
                CancelWaitableTimer(self.handle);
            }
        }
    }
    pub(super) fn serve(&mut self, wnd: Handle, data: &RefCell<Window>) -> io::Result<()> {
        let mut msg = Message::default();
        loop {
            let (running, due) = {
                let v = data.borrow();
                (v.running, v.due)
            };
            if !running || self.handle == 0 {
                self.disarm();
                if unsafe { GetMessageW(&mut msg, 0, 0, 0) } < 0 {
                    return Err(io::Error::last_os_error());
                }
            } else if unsafe { PeekMessageW(&mut msg, 0, 0, 0, PM_REMOVE) } == 0 {
                if Instant::now() >= due {
                    // A pending stop, pause or focus change has priority.
                    if let Ok(mut view) = data.try_borrow_mut() {
                        view.pulse(wnd, false);
                    }
                } else {
                    self.wait(due)?;
                }
                continue;
            }
            if msg.message == WM_QUIT {
                return if msg.key == 0 {
                    Ok(())
                } else {
                    Err(io::Error::other("Course check failed"))
                };
            }
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}
impl Drop for Clock {
    fn drop(&mut self) {
        if self.handle != 0 {
            self.disarm();
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }
}
pub(super) fn process_ticks() -> io::Result<u64> {
    let (mut start, mut end, mut kernel, mut user) = (0, 0, 0, 0);
    if unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut start,
            &mut end,
            &mut kernel,
            &mut user,
        )
    } == 0
    {
        Err(io::Error::last_os_error())
    } else {
        Ok(kernel + user)
    }
}
