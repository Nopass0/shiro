//! Only for named fields of a saved lesson. A title, echoed text or an OCR
//! fragment elsewhere in the window is never a receipt for a write.
use super::*;

const BEFORE: &str = "Не вижу выбранное пустое поле. Ничего не ввожу.";
const AFTER: &str =
    "Точный результат в поле не подтверждён. Проверь его вручную, повторять ввод не буду.";

// f64 JSON coordinates pass through Python unchanged, then round back to f32.
fn matches(s: &Snapshot, a: &Action) -> bool {
    !s.protected
        && s.via == "UI Automation"
        && matches!(s.focus.as_str(), "edit" | "search")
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

struct Binding {
    automation: IUIAutomation,
    element: IUIAutomationElement,
    control: HWND,
}

impl Binding {
    fn bind(w: &Target) -> Option<Self> {
        let control = native_focus(w)?;
        unsafe {
            let automation: IUIAutomation =
                CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()?;
            let element = automation.GetFocusedElement().ok()?;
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
        let h = self.control;
        if native_focus(w)? != h || h == hwnd(w) || password(h) {
            return None;
        }
        unsafe {
            let e = self.automation.GetFocusedElement().ok()?;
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
            let pattern: IUIAutomationValuePattern =
                e.GetCurrentPatternAs(UIA_ValuePatternId).ok()?;
            if pattern.CurrentIsReadOnly().ok()?.as_bool() {
                return None;
            }
            pattern.CurrentValue().ok()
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
    for _ in 0..24 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        live_edit(w, control, halt)?;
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
