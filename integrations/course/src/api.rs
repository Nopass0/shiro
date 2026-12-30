//! Minimal x64 imports for the standalone Win32 view.
use std::ffi::c_void;
pub type Handle = isize;
pub type Wparam = usize;
pub type Lparam = isize;
pub type Proc = unsafe extern "system" fn(Handle, u32, Wparam, Lparam) -> isize;
#[repr(C)]
pub struct Class {
    pub style: u32,
    pub callback: Proc,
    pub extra: i32,
    pub bytes: i32,
    pub instance: Handle,
    pub icon: Handle,
    pub cursor: Handle,
    pub background: Handle,
    pub menu: *const u16,
    pub name: *const u16,
}
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}
#[repr(C)]
#[derive(Default)]
pub struct Message {
    pub hwnd: Handle,
    pub message: u32,
    pub key: Wparam,
    pub param: Lparam,
    pub time: u32,
    pub x: i32,
    pub y: i32,
    pub private: u32,
}
#[repr(C)]
pub struct Paint {
    pub dc: Handle,
    pub erase: i32,
    pub rect: Rect,
    pub restore: i32,
    pub change: i32,
    pub reserved: [u8; 32],
}
#[repr(C)]
pub struct Info {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bits: u16,
    compression: u32,
    length: u32,
    x: i32,
    y: i32,
    used: u32,
    important: u32,
    reserved: u32,
}
impl Info {
    pub fn bgra(w: i32, h: i32) -> Self {
        Self {
            size: 40,
            width: w,
            height: -h,
            planes: 1,
            bits: 32,
            compression: 0,
            length: 0,
            x: 0,
            y: 0,
            used: 0,
            important: 0,
            reserved: 0,
        }
    }
}
#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn GetModuleHandleW(name: *const u16) -> Handle;
}
#[link(name = "user32")]
unsafe extern "system" {
    pub fn SetProcessDPIAware() -> i32;
    pub fn RegisterClassW(class: *const Class) -> u16;
    pub fn CreateWindowExW(
        ex: u32,
        name: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: Handle,
        menu: Handle,
        instance: Handle,
        param: *const c_void,
    ) -> Handle;
    pub fn DefWindowProcW(window: Handle, message: u32, key: Wparam, param: Lparam) -> isize;
    pub fn GetMessageW(msg: *mut Message, window: Handle, first: u32, last: u32) -> i32;
    pub fn TranslateMessage(msg: *const Message) -> i32;
    pub fn DispatchMessageW(msg: *const Message) -> isize;
    pub fn InvalidateRect(window: Handle, rect: *const Rect, erase: i32) -> i32;
    pub fn GetClientRect(window: Handle, rect: *mut Rect) -> i32;
    pub fn BeginPaint(window: Handle, paint: *mut Paint) -> Handle;
    pub fn EndPaint(window: Handle, paint: *const Paint) -> i32;
    pub fn LoadCursorW(instance: Handle, id: *const u16) -> Handle;
    pub fn LoadIconW(instance: Handle, id: *const u16) -> Handle;
    pub fn SetCursor(cursor: Handle) -> Handle;
    pub fn SetTimer(window: Handle, id: usize, delay: u32, callback: *const c_void) -> usize;
    pub fn KillTimer(window: Handle, id: usize) -> i32;
    pub fn ShowWindow(window: Handle, mode: i32) -> i32;
    pub fn UpdateWindow(window: Handle) -> i32;
    pub fn PostQuitMessage(code: i32);
    pub fn SystemParametersInfoW(action: u32, param: u32, rect: *mut Rect, flags: u32) -> i32;
    pub fn PostMessageW(window: Handle, message: u32, key: Wparam, param: Lparam) -> i32;
    pub fn AdjustWindowRect(rect: *mut Rect, style: u32, menu: i32) -> i32;
    pub fn DestroyWindow(window: Handle) -> i32;
    pub fn FillRect(dc: Handle, rect: *const Rect, brush: Handle) -> i32;
    pub fn DrawTextW(dc: Handle, text: *const u16, len: i32, rect: *mut Rect, flags: u32) -> i32;
    pub fn SetWindowLongPtrW(window: Handle, index: i32, data: isize) -> isize;
    pub fn GetWindowLongPtrW(window: Handle, index: i32) -> isize;
}
#[link(name = "gdi32")]
unsafe extern "system" {
    pub fn CreateCompatibleDC(dc: Handle) -> Handle;
    pub fn CreateDIBSection(
        dc: Handle,
        info: *const Info,
        usage: u32,
        addr: *mut *mut u8,
        section: Handle,
        offset: u32,
    ) -> Handle;
    pub fn CreateFontW(
        h: i32,
        w: i32,
        esc: i32,
        rot: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strike: u32,
        charset: u32,
        precision: u32,
        clip: u32,
        quality: u32,
        pitch: u32,
        name: *const u16,
    ) -> Handle;
    pub fn SetBkMode(dc: Handle, mode: i32) -> i32;
    pub fn SetTextColor(dc: Handle, rgb: u32) -> u32;
    pub fn SelectObject(dc: Handle, obj: Handle) -> Handle;
    pub fn DeleteObject(obj: Handle) -> i32;
    pub fn CreateSolidBrush(rgb: u32) -> Handle;
    pub fn GetStockObject(kind: i32) -> Handle;
    pub fn RoundRect(dc: Handle, x0: i32, y0: i32, x1: i32, y1: i32, w: i32, h: i32) -> i32;
    pub fn SetStretchBltMode(dc: Handle, mode: i32) -> i32;
    pub fn StretchBlt(
        dc: Handle,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        source: Handle,
        sx: i32,
        sy: i32,
        sw: i32,
        sh: i32,
        rop: u32,
    ) -> i32;
    pub fn StretchDIBits(
        dc: Handle,
        dx: i32,
        dy: i32,
        dw: i32,
        dh: i32,
        sx: i32,
        sy: i32,
        sw: i32,
        sh: i32,
        pixels: *const u32,
        info: *const Info,
        usage: u32,
        rop: u32,
    ) -> i32;
    pub fn GdiFlush() -> i32;
    pub fn DeleteDC(dc: Handle) -> i32;
    pub fn CreatePen(style: i32, width: i32, rgb: u32) -> Handle;
    pub fn MoveToEx(dc: Handle, x: i32, y: i32, point: *mut c_void) -> i32;
    pub fn LineTo(dc: Handle, x: i32, y: i32) -> i32;
    pub fn SetBrushOrgEx(dc: Handle, x: i32, y: i32, p: *mut c_void) -> i32;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn CreateWaitableTimerExW(
        attrs: *const c_void,
        name: *const u16,
        flags: u32,
        access: u32,
    ) -> Handle;
    pub fn SetWaitableTimer(
        h: Handle,
        due: *const i64,
        period: i32,
        callback: *const c_void,
        arg: *const c_void,
        resume: i32,
    ) -> i32;
    pub fn CancelWaitableTimer(h: Handle) -> i32;
    pub fn CloseHandle(h: Handle) -> i32;
    pub fn GetCurrentProcess() -> Handle;
    pub fn GetProcessTimes(
        h: Handle,
        created: *mut u64,
        exited: *mut u64,
        kernel: *mut u64,
        user: *mut u64,
    ) -> i32;
}
#[link(name = "user32")]
unsafe extern "system" {
    pub fn MsgWaitForMultipleObjectsEx(
        n: u32,
        handles: *const Handle,
        timeout: u32,
        wake: u32,
        flags: u32,
    ) -> u32;
    pub fn PeekMessageW(msg: *mut Message, window: Handle, min: u32, max: u32, remove: u32) -> i32;
}
