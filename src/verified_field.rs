//! Named UIA fields of a lesson or direct request. A title, echoed text or an OCR
//! fragment elsewhere in the window is never a receipt for a write.
use super::*;

const BEFORE: &str = "Не вижу выбранное пустое поле. Ничего не ввожу.";
const AFTER: &str =
    "Точный результат в поле не подтверждён. Проверь его вручную, повторять ввод не буду.";

// f64 JSON coordinates pass through Python unchanged, then round back to f32.
pub(super) fn target(s: &Snapshot, a: &Action) -> bool {
    !s.protected
        && s.via == "UI Automation"
        && !a.label.is_empty()
        && s.nodes
            .iter()
            .filter(|n| {
                n.source == "uia"
                    && n.enabled
                    && !n.sensitive
                    && n.role == "entry"
                    && n.label == a.label
                    && Some(n.bounds) == a.target_box
            })
            .count()
            == 1
}

fn matches(s: &Snapshot, a: &Action) -> bool {
    matches!(s.focus.as_str(), "edit" | "search") && target(s, a)
}

pub(super) fn click_empty(s: &Snapshot, a: &Action, halt: &Halt) -> Result<(), String> {
    if !target(s, a) {
        return Err(BEFORE.into());
    }
    let [l, t, r, b] = a.target_box.ok_or(BEFORE)?;
    let [x, y] = a.point.ok_or(BEFORE)?;
    if !(l < x && x < r && t < y && y < b) {
        return Err(BEFORE.into());
    }
    click(s, a, halt)
}

pub(super) fn focused(w: &Target, a: &Action, halt: &Halt) -> Result<Snapshot, String> {
    // A mouse release is queued too. Check the resulting focus twice.
    let _com = Apartment::init().ok_or(BEFORE)?;
    tick("wait.start");
    for _ in 0..10 {
        std::thread::sleep(std::time::Duration::from_millis(7));
        tick("wait.click");
        live(w, halt)?;
        let Some(binding) = Binding::bind(w) else {
            continue;
        };
        let Some(value) = binding.checked_value(w, a) else {
            continue;
        };
        if !value.is_empty() {
            return Err(BEFORE.into());
        }
        // This reply grants no input. The next TYPE still needs a distinct
        // user approval and a complete fresh pre-write scan. Do not fabricate
        // or retain other controls while waiting for that approval.
        #[cfg(test)]
        let narrow = SINGLE_FIELD.with(|x| x.get());
        #[cfg(not(test))]
        let narrow = true;
        let after = if narrow {
            let mut shot = Snapshot {
                win: w.clone(),
                via: "UI Automation".into(),
                focus: focus_kind(&a.label),
                editor: None,
                field_checked: false,
                protected: false,
                pixels: None,
                nodes: Vec::new(),
            };
            // checked_value just verified these exact properties in UIA.
            shot.nodes.push(Node {
                label: a.label.clone(),
                bounds: a.target_box.ok_or(BEFORE)?,
                role: "entry".into(),
                source: "uia".into(),
                enabled: true,
                sensitive: false,
            });
            unsafe {
                let _ = EnumChildWindows(
                    Some(hwnd(w)),
                    Some(child),
                    LPARAM(&mut shot as *mut Snapshot as isize),
                );
            }
            live(w, halt)?;
            tick("inspect.selected");
            shot
        } else {
            inspect(w.clone(), false, halt.clone())?
        };
        if !matches(&after, a) || !binding.checked_value(w, a).is_some_and(|v| v.is_empty()) {
            return Err(BEFORE.into());
        }
        live_edit(w, Some(binding.control), halt)?;
        return Ok(after);
    }
    Err(BEFORE.into())
}

struct Binding {
    automation: IUIAutomation,
    element: IUIAutomationElement,
    control: HWND,
}

impl Binding {
    fn bind(w: &Target) -> Option<Self> {
        tick("bind.start");
        let control = native_focus(w)?;
        unsafe {
            let automation = automation().ok()?;
            let element = automation.GetFocusedElement().ok()?;
            tick("bind.focus");
            Some(Self {
                automation,
                element,
                control,
            })
        }
    }

    // Only a dedicated child edit hosted by this process is eligible. Require
    // the native focus, UIA identity, position and name to agree independently.
    fn checked_value(&self, w: &Target, a: &Action) -> Option<windows::core::BSTR> {
        tick("value.start");
        let h = self.control;
        if native_focus(w)? != h || h == hwnd(w) || password(h) {
            return None;
        }
        unsafe {
            let e = self.automation.GetFocusedElement().ok()?;
            tick("value.focus");
            if !self
                .automation
                .CompareElements(&self.element, &e)
                .ok()?
                .as_bool()
                || e.CurrentNativeWindowHandle().ok()? != h
                || e.CurrentProcessId().ok()? as u32 != w.pid
                || GetAncestor(h, GA_ROOT) != hwnd(w)
                || e.CurrentControlType().ok()? != UIA_EditControlTypeId
                || !e.CurrentHasKeyboardFocus().ok()?.as_bool()
                || !e.CurrentIsEnabled().ok()?.as_bool()
                || e.CurrentIsOffscreen().ok()?.as_bool()
                || e.CurrentIsPassword().ok()?.as_bool()
                || e.CurrentName().ok()?.to_string() != a.label
            {
                return None;
            }
            let r = e.CurrentBoundingRectangle().ok()?;
            if normalized(w, [r.left, r.top, r.right, r.bottom])? != a.target_box? {
                return None;
            }
            tick("value.metadata");
            let pattern: IUIAutomationValuePattern =
                e.GetCurrentPatternAs(UIA_ValuePatternId).ok()?;
            if pattern.CurrentIsReadOnly().ok()?.as_bool()
                || native_focus(w)? != h
                || password(h)
                || e.CurrentIsPassword().ok()?.as_bool()
            {
                return None;
            }
            let v = pattern.CurrentValue().ok();
            tick("value.read");
            v
        }
    }
}

pub(super) fn perform(s: &Snapshot, a: &Action, halt: &Halt) -> Result<Snapshot, String> {
    let w = &s.win;
    if !valid_text(&a.arg)
        || !matches(s, a)
        || !matches(&inspect(w.clone(), false, halt.clone())?, a)
    {
        return Err(BEFORE.into());
    }
    let _com = Apartment::init().ok_or(BEFORE)?;
    let edit = Binding::bind(w).ok_or(BEFORE)?;
    let control = Some(edit.control);
    if !edit.checked_value(w, a).is_some_and(|v| v.is_empty()) {
        return Err(BEFORE.into());
    }
    live(w, halt)?;
    send_text(w, &a.arg, halt, control)?;
    // The target processes SendInput asynchronously. Require two identical
    // reads bracketing a fresh window inspection. Never resubmit any input.
    tick("wait.queue");
    for _ in 0..24 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        live_edit(w, control, halt)?;
        tick("wait.text");
        let v = edit.checked_value(w, a).ok_or(AFTER)?;
        if !v.iter().copied().eq(a.arg.encode_utf16()) {
            if v.len() >= a.arg.encode_utf16().count()
                || !v.iter().copied().eq(a.arg.encode_utf16().take(v.len()))
            {
                return Err(AFTER.into());
            }
            continue;
        }
        std::thread::sleep(std::time::Duration::from_millis(35));
        tick("wait.settle");
        let mut next = inspect(w.clone(), false, halt.clone())?;
        if !matches(&next, a) || edit.checked_value(w, a).ok_or(AFTER)? != v {
            return Err(AFTER.into());
        }
        live_edit(w, control, halt)?;
        next.field_checked = true;
        return Ok(next);
    }
    Err(AFTER.into())
}
