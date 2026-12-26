use super::*;
use image::{Rgb, RgbImage};

fn plan(text: &str) -> Route {
    let mut r = Route {
        text: text.to_owned(),
        ..Default::default()
    };
    r.plan().unwrap();
    r
}

#[test]
fn routes_are_bounded_and_all_options_must_be_safe() {
    for rejected in [
        "",
        "Файл",
        "Имя\n",
        "Имя\n\nСписок",
        "Имя\nПапка|",
        "File\nOne|Two|Three|Four",
        "File\nName|name",
        "Имя\nСписок|Удалить",
        "Открыть\nСписок",
        "Файл\nPassword",
        "File\nDelete",
        "Имя\nСохр\u{200b}анить",
        "Имя\nОткрbть",
        "Имя\n1234",
    ] {
        assert!(parse(rejected).is_err(), "{rejected:?}");
    }
    assert!(parse(&"Item\n".repeat(11)).is_err());
    assert_eq!(parse(&"Item\n".repeat(10)).unwrap().len(), 10);
    let mut r = plan("Имя | Name\r\n Документы | Documents | Folders ");
    assert_eq!(r.goal(), Some("Имя"));
    assert!(!r.select(0, 2));
    assert!(r.select(0, 1));
    assert_eq!(r.goal(), Some("Name"));
    assert!(r.select(1, 2));
    r.receipt(Change::Stable);
    assert_eq!(r.goal(), Some("Folders"));
    assert!(!r.select(0, 0));
    assert!(!r.select(99, 0));
}

#[test]
fn a_click_without_a_new_frame_never_advances_on_its_own() {
    let mut r = plan("Green\nGold");
    for change in [Change::Detached, Change::Unclear] {
        r.receipt(change);
        assert!(r.needs_review);
        assert_eq!(r.done(), 0);
        r.receipt(Change::Stable);
        assert_eq!(r.done(), 0);
        r.review(false);
        assert_eq!(r.goal(), Some("Green"));
        assert!(!r.needs_review);
    }
    r.receipt(Change::Unclear);
    r.review(true);
    r.review(true);
    assert_eq!(r.done(), 1);
    assert_eq!(r.goal(), Some("Gold"));
    r.receipt(Change::Stable);
    assert!(r.complete());
    assert_eq!((r.observed, r.reviewed), (1, 1));
    assert!(r.goal().is_none());
    r.receipt(Change::Stable);
    assert_eq!(r.done(), 2);
    r.edit();
    assert!(r.goal().is_none() && r.len() == 0 && !r.complete());
    assert_eq!(r.text, "Green\nGold");
}

fn screen(size: u32, width: u32, height: u32, offset: u32) -> Frame {
    let mut rgb = RgbImage::from_pixel(size, 96, Rgb([28, 36, 52]));
    for x in offset..(offset + width) {
        for y in 32..32 + height {
            rgb.put_pixel(x, y, Rgb([230, 228, 218]));
        }
    }
    Frame::new(rgb, [0, 15, size, 96], Instant::now()).unwrap()
}

#[test]
fn a_caret_title_blink_changing_geometry_or_animation_is_not_a_stable_response() {
    let old = screen(148, 0, 0, 20);
    let blink = screen(148, 2, 18, 30);
    let mut title = screen(148, 0, 0, 20);
    for y in 0..14 {
        for x in 0..148 {
            title.rgb.put_pixel(x, y, Rgb([138, 95, 60]));
        }
    }
    let bounds = [0.14, 0.31, 0.66, 0.55];
    let unrelated = screen(148, 42, 20, 104);
    assert!(!visible_change(bounds, &old, &unrelated, &unrelated));
    let selected = screen(148, 66, 20, 25);
    let moved = screen(148, 66, 20, 38);
    let resized = screen(190, 66, 20, 38);
    assert!(!visible_change(bounds, &old, &old, &old));
    assert!(!visible_change(bounds, &old, &blink, &blink));
    assert!(!visible_change(bounds, &old, &title, &title));
    assert!(!visible_change(bounds, &old, &resized, &resized));
    assert!(!visible_change(bounds, &old, &selected, &moved));
    assert!(visible_change(bounds, &old, &selected, &selected));
}

#[test]
fn open_is_a_final_label_only_after_a_plain_text_filename() {
    for last in ["open", "ОТКРЫТЬ", "Open | Открыть"] {
        assert!(parse(&format!("List 2.txt | PLAN.TXT\n{last}")).is_ok());
        assert!(parse(&format!("PLAN.TXT\n{last}\nName")).is_err());
        for prior in [
            "Catalog",
            "x.exe",
            "test.txt | shortcut.lnk",
            "file.cmd",
            "a.txt.exe",
            "notes.exe.txt",
            r"\\server\folder\test.txt",
            r"C:\folder\local.txt",
            "test.txt:stream",
            "../test.txt",
            "PRN.txt",
            "AUX.txt",
            "NUL.txt",
            "file:///file.txt",
            "CОМ1.txt",
            "%PATH%.txt",
        ] {
            assert!(parse(&format!("{prior}\n{last}")).is_err(), "{prior}");
        }
    }
    for label in [
        "Open file",
        "Открыть программу",
        "Открыть…",
        "Oреn",
        "Open|Запустить",
    ] {
        assert!(parse(&format!("PLAN.TXT\n{label}")).is_err());
    }
}
