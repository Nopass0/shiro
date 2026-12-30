//! One explicit F10 grant per RGB search in ShiroNeedle. A grant never
//! authorizes a regular desktop click, arbitrary wheel delta or another HWND.
use crate::desktop::{needle_lab, Action, Snapshot, Target, NEEDLE_CLICK, NEEDLE_SCROLL};
use serde_json::Value;
use std::time::{Duration, Instant};

const INVALID: &str = "Не удалось подтвердить страницу или точку поиска. Остановилась.";
const EXPIRED: &str = "Время подтверждения истекло. Запроси поиск ещё раз.";
const APPROVAL: Duration = Duration::from_secs(120);
const SESSION: Duration = Duration::from_secs(900);

/// A proposal waiting for F10, or the one step whose result must arrive next.
#[derive(Debug)]
pub struct Search {
    win: Target,
    kind: String,
    pages: u64,
    page: u64,
    step: Action,
    created: Instant,
    granted: Option<Instant>,
    pub progress: Value,
}

pub fn snapshot_ok(win: &Target, shot: &Snapshot) -> bool {
    needle_lab(win)
        && win.handle != 0
        && win.pid != 0
        && shot.win == *win
        && !shot.protected
        && shot.via == "RGB"
        && shot.focus == "none"
        && shot.nodes.is_empty()
        && shot
            .pixels
            .as_ref()
            .is_some_and(|v| !v.is_empty() && v.len() <= 10_666_668)
}

impl Search {
    pub fn active(&self) -> bool {
        self.granted.is_some()
    }

    pub fn expired(&self) -> bool {
        self.granted.map_or_else(
            || self.created.elapsed() > APPROVAL,
            |t| t.elapsed() > SESSION,
        )
    }

    pub fn action(&self) -> Action {
        self.step.clone()
    }

    // Discard a queued key pressed before this plan was shown. A held key
    // does not generate further rising edges in the hotkey thread.
    pub fn grant(&mut self, pressed: Instant, win: &Target, shot: &Snapshot) -> Result<(), String> {
        if self.expired() {
            return Err(EXPIRED.into());
        }
        if self.active()
            || pressed < self.created
            || pressed > Instant::now()
            || win != &self.win
            || !snapshot_ok(win, shot)
        {
            return Err(INVALID.into());
        }
        self.granted = Some(Instant::now());
        Ok(())
    }

    /// Validate the entire step transition before any call to the executor.
    /// The last page may return absence immediately without requesting input.
    pub fn review(
        previous: Option<&Self>,
        reply: &Value,
        win: &Target,
        shot: &Snapshot,
    ) -> Result<Option<Self>, String> {
        if !snapshot_ok(win, shot) || reply["source"] != "needle" || reply["route"] != "needle" {
            return Err(INVALID.into());
        }
        let p = &reply["needle"];
        let page = p["page"].as_u64().ok_or(INVALID)?;
        let pages = p["pages"].as_u64().ok_or(INVALID)?;
        let kind = p["kind"].as_str().ok_or(INVALID)?;
        let score = p["score"].as_f64().ok_or(INVALID)?;
        if !(1..=1000).contains(&pages)
            || !(1..=pages).contains(&page)
            || !matches!(kind, "word" | "phrase" | "visual")
            || !(0.95..=1.).contains(&score)
        {
            return Err(INVALID.into());
        }
        let mut clicked = false;
        let mut granted = None;
        if let Some(prior) = previous {
            if !prior.active()
                || prior.expired()
                || prior.win != *win
                || prior.kind != kind
                || prior.pages != pages
                || p["move_match"] != true
            {
                return Err(INVALID.into());
            }
            clicked = prior.step.op == NEEDLE_CLICK;
            if page != prior.page + u64::from(!clicked) {
                return Err(INVALID.into());
            }
            granted = prior.granted;
        } else if page != 1 || !p["move_match"].is_null() {
            return Err(INVALID.into());
        }
        if reply["status"] == "done" {
            if !reply["action"].is_null()
                || p["step"] != ""
                || p["found"] != clicked
                || (clicked && p["reason"] != "found")
                || (!clicked && (page != pages || p["reason"] != "not_found"))
            {
                return Err(INVALID.into());
            }
            return Ok(None);
        }
        if clicked || reply["status"] != "confirm" || p["found"] != false || p["reason"] != "" {
            return Err(INVALID.into());
        }
        let step: Action = serde_json::from_value(reply["action"].clone()).map_err(|_| INVALID)?;
        let (_, visual) = geometry(win, &step)?;
        let valid = match step.op {
            NEEDLE_SCROLL => p["step"] == "scroll" && page < pages,
            NEEDLE_CLICK => p["step"] == "click" && visual == Some(kind == "visual"),
            _ => false,
        };
        if !valid {
            return Err(INVALID.into());
        }
        Ok(Some(Self {
            win: win.clone(),
            kind: kind.into(),
            pages,
            page,
            step,
            created: Instant::now(),
            granted,
            progress: p.clone(),
        }))
    }
}

fn pixels(bounds: Option<[f32; 4]>, width: i32, height: i32) -> Result<[i32; 4], String> {
    let mut out = [0; 4];
    for (i, v) in bounds.ok_or(INVALID)?.into_iter().enumerate() {
        let side = if i % 2 == 0 { width } else { height };
        let x = v * side as f32;
        if !(0.0..=1.).contains(&v) || (x - x.round()).abs() > 0.005 {
            return Err(INVALID.into());
        }
        out[i] = x.round() as i32;
    }
    Ok(out)
}

/// Infer the native-client origin from the reference frame. The Windows
/// executor independently checks the actual client bounds before each input.
pub fn geometry(win: &Target, a: &Action) -> Result<([i32; 4], Option<bool>), String> {
    let [x, y, r, b] = win.rect;
    let (w, h) = (r.saturating_sub(x), b.saturating_sub(y));
    if !needle_lab(win)
        || a.proof != "needle"
        || a.end.is_some()
        || !a.arg.is_empty()
        || !(866..=1700).contains(&w)
        || !(832..=1700).contains(&h)
    {
        return Err(INVALID.into());
    }
    let [u, v, s, t] = pixels(a.target_box, w, h)?;
    let (ox, oy) = (u - 26, v - 54);
    if s - u != 774 || t - v != 68 || ox < 0 || oy < 0 || ox + 866 > w || oy + 832 > h {
        return Err(INVALID.into());
    }
    let [l, top, right, bottom] = pixels(a.source_box, w, h)?;
    let [px, py] = a.point.ok_or(INVALID)?;
    if !px.is_finite()
        || !py.is_finite()
        || (px * w as f32 - (l + right) as f32 * 0.5).abs() > 0.005
        || (py * h as f32 - (top + bottom) as f32 * 0.5).abs() > 0.005
    {
        return Err(INVALID.into());
    }
    let rect = [l - ox, top - oy, right - ox, bottom - oy];
    let [x, y, r, b] = rect;
    let visual = match a.op {
        NEEDLE_SCROLL if rect == [26, 138, 800, 748] => None,
        NEEDLE_CLICK
            if x >= 30 && y >= 142 && r <= 797 && b <= 744 && r - x == 55 && b - y == 49 =>
        {
            Some(true)
        }
        NEEDLE_CLICK
            if x >= 49
                && (x - 49) % 13 == 0
                && r <= 777
                && (r - x) % 13 == 0
                && (26..=702).contains(&(r - x))
                && y >= 146
                && (y - 146) % 27 == 0
                && b <= 735
                && b - y == 22 =>
        {
            Some(false)
        }
        _ => return Err(INVALID.into()),
    };
    Ok(([ox, oy, ox + 866, oy + 832], visual))
}

#[cfg(any(windows, test))]
pub fn same_client(before: &image::RgbImage, after: &image::RgbImage, area: [i32; 4]) -> bool {
    let [l, t, r, b] = area;
    let (w, h) = before.dimensions();
    if before.dimensions() != after.dimensions()
        || l < 0
        || t < 0
        || r > w as i32
        || b > h as i32
        || r.saturating_sub(l) != 866
        || b.saturating_sub(t) != 832
    {
        return false;
    }
    (t..b).all(|line| {
        let start = 3 * (line as usize * w as usize + l as usize);
        let span = start..start + 3 * 866;
        before.as_raw()[span.clone()] == after.as_raw()[span]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn shot() -> Snapshot {
        Snapshot {
            field_checked: false,
            editor: None,
            win: Target {
                handle: 128,
                pid: 55,
                title: "Неизвестное окно".into(),
                app: "ShiroNeedle.exe".into(),
                class: "ShiroNeedleLab".into(),
                rect: [-884, 17, 0, 887],
            },
            via: "RGB".into(),
            focus: "none".into(),
            protected: false,
            nodes: vec![],
            pixels: Some("test".into()),
        }
    }

    fn proposal(page: u64, click: bool) -> Value {
        let (op, step, [x, y, r, b]) = if click {
            (NEEDLE_CLICK, "click", [75, 389, 127, 411])
        } else {
            (NEEDLE_SCROLL, "scroll", [26, 138, 800, 748])
        };
        let nx = |v: i32| (v + 9) as f32 / 884.;
        let ny = |v: i32| (v + 30) as f32 / 870.;
        json!({
            "route":"needle", "source":"needle", "status":"confirm",
            "action":{"op":op,"proof":"needle",
                "source_box":[nx(x),ny(y),nx(r),ny(b)],
                "target_box":[nx(26),ny(54),nx(800),ny(122)],
                "point":[(nx(x)+nx(r))/2.,(ny(y)+ny(b))/2.]},
            "needle":{"kind":"word","page":page,"pages":3,"score":0.98,
                "step":step,"found":false,"reason":"","move_match":(page > 1).then_some(true)}
        })
    }

    fn done(page: u64, found: bool) -> Value {
        json!({
            "route":"needle", "source":"needle", "status":"done",
            "needle":{"kind":"word","page":page,"pages":3,"score":0.98,
                "step":"","found":found,"reason":if found{"found"}else{"not_found"},
                "move_match":true}
        })
    }

    fn initial(s: &Snapshot) -> Search {
        Search::review(None, &proposal(1, false), &s.win, s)
            .unwrap()
            .unwrap()
    }

    #[test]
    fn grant_is_explicit_fresh_and_single_use() {
        let s = shot();
        let mut plan = initial(&s);
        assert!(!plan.active());
        assert!(plan
            .grant(plan.created - Duration::from_millis(1), &s.win, &s)
            .is_err());
        assert!(Search::review(Some(&plan), &proposal(2, true), &s.win, &s).is_err());
        plan.grant(Instant::now(), &s.win, &s).unwrap();
        assert!(plan.grant(Instant::now(), &s.win, &s).is_err());
        let selected = Search::review(Some(&plan), &proposal(2, true), &s.win, &s)
            .unwrap()
            .unwrap();
        assert!(selected.active() && selected.action().op == NEEDLE_CLICK);
        assert!(Search::review(Some(&selected), &proposal(2, true), &s.win, &s).is_err());
        assert!(Search::review(Some(&selected), &done(3, true), &s.win, &s).is_err());
        assert!(Search::review(Some(&selected), &done(2, true), &s.win, &s)
            .unwrap()
            .is_none());
    }

    #[test]
    fn no_match_requires_contiguous_pages_and_never_clicks() {
        let s = shot();
        let mut plan = initial(&s);
        plan.grant(Instant::now(), &s.win, &s).unwrap();
        for invalid in [
            proposal(1, false),
            proposal(3, true),
            done(2, false),
            done(2, true),
        ] {
            assert!(Search::review(Some(&plan), &invalid, &s.win, &s).is_err());
        }
        for (field, value) in [
            ("move_match", json!(false)),
            ("pages", json!(4)),
            ("kind", json!("visual")),
        ] {
            let mut invalid = proposal(2, false);
            invalid["needle"][field] = value;
            assert!(Search::review(Some(&plan), &invalid, &s.win, &s).is_err());
        }
        let next = Search::review(Some(&plan), &proposal(2, false), &s.win, &s)
            .unwrap()
            .unwrap();
        assert!(Search::review(Some(&next), &proposal(3, false), &s.win, &s).is_err());
        assert!(Search::review(Some(&next), &done(3, false), &s.win, &s)
            .unwrap()
            .is_none());
    }

    #[test]
    fn fail_closed_on_untrusted_or_malformed_actions() {
        let s = shot();
        for (path, value) in [
            ("/route", json!("board")),
            ("/source", json!("chat")),
            ("/status", json!("done")),
            ("/needle/kind", json!("visual")),
            ("/needle/pages", json!(1001)),
            ("/needle/page", json!(2)),
            ("/needle/score", json!(0.94)),
            ("/needle/move_match", json!(true)),
            ("/action/op", json!(2)),
            ("/action/proof", json!("uia")),
            ("/action/target_box", Value::Null),
            ("/action/source_box", json!([0., 0., 1., 1.])),
            ("/action/point", json!([0.4, 0.5])),
        ] {
            let mut v = proposal(1, true);
            *v.pointer_mut(path).unwrap() = value;
            assert!(Search::review(None, &v, &s.win, &s).is_err(), "{path}");
        }
        let mut v = proposal(1, true);
        v["action"]["arg"] = json!("enter");
        assert!(Search::review(None, &v, &s.win, &s).is_err());
        v["action"]["arg"] = json!("");
        v["action"]["end"] = json!([0.5, 0.5]);
        assert!(Search::review(None, &v, &s.win, &s).is_err());
    }

    #[test]
    fn window_and_permission_cannot_change_during_approval() {
        let s = shot();
        for i in 0..10 {
            let mut other = s.clone();
            match i {
                0 => other.win.handle += 1,
                1 => other.win.pid += 1,
                2 => other.win.rect[0] += 1,
                3 => other.win.class = "Other".into(),
                4 => other.win.app = "Other.exe".into(),
                5 => other.win.title = "Новое окно".into(),
                6 => other.protected = true,
                7 => other.via = "UIA".into(),
                8 => other.focus = "password".into(),
                _ => other.pixels = None,
            }
            assert!(initial(&s)
                .grant(Instant::now(), &other.win, &other)
                .is_err());
        }
    }

    #[test]
    fn proposal_and_session_expire_separately() {
        let s = shot();
        let mut plan = initial(&s);
        plan.created -= APPROVAL;
        assert!(plan.grant(Instant::now(), &s.win, &s).is_err());
        let mut plan = initial(&s);
        plan.granted = Some(Instant::now() - SESSION - Duration::from_secs(1));
        assert!(Search::review(Some(&plan), &proposal(2, true), &s.win, &s).is_err());
    }

    #[test]
    fn compare_entire_client_ignore_nonclient_focus_decoration() {
        let s = shot();
        let area = geometry(&s.win, &initial(&s).action()).unwrap().0;
        assert_eq!(area, [9, 30, 875, 862]);
        let a = image::RgbImage::new(884, 870);
        let mut b = a.clone();
        b.get_pixel_mut(100, 10)[0] = 255;
        assert!(same_client(&a, &b, area));
        for (x, y) in [(9, 30), (874, 861), (520, 700), (453, 86)] {
            b.get_pixel_mut(x, y)[0] = 1;
            assert!(!same_client(&a, &b, area));
            b.get_pixel_mut(x, y)[0] = 0;
        }
        assert!(!same_client(&a, &b, [-1, 30, 865, 862]));
    }

    /// Generate the synthetic worker replies with tests/test_needle_task.py.
    #[test]
    #[ignore = "requires SHIRO_NEEDLE_RECEIPTS from the Python worker"]
    fn python_ipc() {
        let jsonl =
            std::fs::read_to_string(std::env::var("SHIRO_NEEDLE_RECEIPTS").unwrap()).unwrap();
        let s = shot();
        let mut previous = None;
        let (mut f10, mut scrolls, mut clicks, mut done) = (0, 0, 0, 0);
        for line in jsonl.lines() {
            let v: Value = serde_json::from_str(line).unwrap();
            let mut next = Search::review(previous.as_ref(), &v, &s.win, &s).unwrap();
            if let Some(p) = next.as_mut() {
                if !p.active() {
                    p.grant(Instant::now(), &s.win, &s).unwrap();
                    f10 += 1;
                }
                match p.action().op {
                    NEEDLE_SCROLL => scrolls += 1,
                    NEEDLE_CLICK => clicks += 1,
                    _ => panic!(),
                }
            } else {
                done += 1;
            }
            previous = next;
        }
        assert!(previous.is_none());
        assert_eq!((f10, scrolls, clicks, done), (4, 21, 3, 5));
    }
}
