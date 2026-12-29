//! While an operation is active, latch even an F9 tap shorter than a render.
//! Only F9 is registered. F8/F10 always require a fresh physical key state.
//! Do not install hooks or inspect any other keystrokes.

#[cfg(windows)]
mod platform {
    use windows::Win32::UI::{
        Input::KeyboardAndMouse::{RegisterHotKey, UnregisterHotKey, MOD_NOREPEAT, VK_F9},
        WindowsAndMessaging::{PeekMessageW, MSG, PM_REMOVE, WM_HOTKEY},
    };
    const STOP: i32 = 0x539;
    #[derive(Default)]
    pub(crate) struct Hotkey {
        wanted: bool,
        owns: bool,
    }

    impl Hotkey {
        pub(crate) fn poll(&mut self, active: bool) -> bool {
            // RegisterHotKey and the queue belong to the calling thread.
            // A conflict leaves the normal GetAsyncKeyState path in place.
            if self.wanted != active {
                self.wanted = active;
                if active {
                    self.owns =
                        unsafe { RegisterHotKey(None, STOP, MOD_NOREPEAT, VK_F9.0 as u32).is_ok() };
                } else {
                    self.release();
                }
            }
            if !self.owns {
                return false;
            }
            self.drain()
        }
        fn drain(&self) -> bool {
            let mut got = false;
            let mut m = MSG::default();
            // This worker owns no windows and no other registrations.
            while unsafe { PeekMessageW(&mut m, None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE).as_bool() } {
                got |= m.message == WM_HOTKEY
                    && m.wParam.0 == STOP as usize
                    && (m.lParam.0 as usize >> 16) & 0xffff == VK_F9.0 as usize;
            }
            got
        }
        fn release(&mut self) {
            if self.owns {
                let _ = unsafe { UnregisterHotKey(None, STOP) };
                self.owns = false;
                self.drain();
            }
        }
    }
    impl Drop for Hotkey {
        fn drop(&mut self) {
            self.release();
        }
    }

    #[test]
    fn queued_f9_survives_release_and_other_keys_are_ignored() {
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            System::Threading::GetCurrentThreadId,
            UI::WindowsAndMessaging::PostThreadMessageW,
        };
        // Synthetic messages only in a private queue, never global input.
        std::thread::spawn(|| {
            let key = Hotkey::default();
            assert!(!key.drain());
            let post = |id: i32, vk: u16| unsafe {
                PostThreadMessageW(
                    GetCurrentThreadId(),
                    WM_HOTKEY,
                    WPARAM(id as usize),
                    LPARAM((vk as isize) << 16),
                )
                .unwrap()
            };
            post(STOP, VK_F9.0 + 1);
            post(STOP + 1, VK_F9.0);
            assert!(!key.drain());
            post(STOP, VK_F9.0);
            post(STOP, VK_F9.0);
            assert!(key.drain());
            assert!(!key.drain());
        })
        .join()
        .unwrap();
    }
}

#[cfg(windows)]
pub(crate) use platform::Hotkey;
#[cfg(not(windows))]
#[derive(Default)]
pub(crate) struct Hotkey;
#[cfg(not(windows))]
impl Hotkey {
    pub(crate) fn poll(&mut self, _active: bool) -> bool {
        false
    }
}
