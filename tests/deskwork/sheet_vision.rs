use super::super::tests::{mock, root, Fixture};
use super::*;
use egui::{vec2, Color32};

fn boxes() -> Rows {
    let boxes = (1..=2)
        .map(|id| {
            let p = pos2(25., 30. + 40. * (id - 1) as f32);
            let rect = Rect::from_min_size(p - vec2(8., 11.), vec2(145., 22.));
            (id, rect, Rect::from_center_size(p, vec2(16., 16.)))
        })
        .collect();
    Rows {
        boxes,
        clipped: false,
    }
}
fn hit() -> Hit {
    Hit {
        x: 30,
        y: 36,
        label: "cумма".into(),
        unit: String::new(),
        score: 0.999,
        value: None,
        selected: None,
    }
}
fn example() -> (Proof, Rows) {
    let image = ColorImage::new([400, 200], Color32::BLACK);
    let rows = boxes();
    let (proof, _) = Proof::crop(&image, rows.bounds().unwrap(), 2.).unwrap();
    (proof, rows)
}

#[test]
fn sheet_prediction_is_checked_against_current_label_point_and_state() {
    let dir = Fixture::new();
    let mut view = mock(&dir).view;
    let (proof, mut rows) = example();
    let ok = |hits: &[Hit]| proof.validate(&rows, &view.columns, hits).is_ok();
    assert!(ok(&[hit()]));
    assert!(!ok(&[]));
    assert!(!ok(&[hit(), hit()]));
    assert!(!ok(&[Hit {
        score: f32::NAN,
        ..hit()
    }]));
    assert!(!ok(&[Hit { x: 70, ..hit() }]));
    assert!(!ok(&[Hit { y: 116, ..hit() }]));
    assert!(!ok(&[Hit {
        label: "возвраты".into(),
        ..hit()
    }]));
    assert!(!ok(&[
        Hit {
            y: 116,
            label: "возвраты".into(),
            ..hit()
        },
        Hit {
            x: 44,
            y: 4,
            ..hit()
        }
    ]));
    rows.clipped = true;
    assert!(proof.validate(&rows, &view.columns, &[hit()]).is_err());
    rows.clipped = false;
    view.columns[0].bad = 1;
    assert!(proof.validate(&rows, &view.columns, &[hit()]).is_err());
    view.columns[0].bad = 0;
    view.columns[1].name = "Сумма, ₽".into();
    assert!(proof.validate(&rows, &view.columns, &[hit()]).is_err());
    assert!(proof
        .validate(
            &rows,
            &view.columns,
            &[Hit {
                label: "суммаp".into(),
                y: 116,
                ..hit()
            }]
        )
        .is_err());
    assert!(agrees("Сумма, ₽", "суммаp"));
    assert!(!agrees("Сумма", "суммаp"));
    assert!(!agrees("Код 01", "Код 1"));
}

#[test]
fn sheet_prediction_rejects_changed_pixels_inside_the_crop_only() {
    let mut image = ColorImage::new([400, 200], Color32::BLACK);
    let rect = boxes().bounds().unwrap();
    let (original, bytes) = Proof::crop(&image, rect, 2.).unwrap();
    assert_eq!(bytes.len(), (original.width * original.height * 3) as usize);
    image[(50, 0)] = Color32::WHITE;
    assert_eq!(original, Proof::crop(&image, rect, 2.).unwrap().0);
    image[(50, 50)] = Color32::WHITE;
    assert_ne!(original, Proof::crop(&image, rect, 2.).unwrap().0);
    assert!(Proof::crop(&image, rect, 4.).is_err());
    assert!(Proof::crop(&image, rect, f32::NAN).is_err());
}

#[test]
fn sheet_prediction_ignores_foreign_screenshot_and_late_results() {
    let dir = Fixture::new();
    let mut plan = mock(&dir);
    let ctx = Context::default();
    let mut vision = Selection::default();
    vision.query = "Сверь сумму".into();
    let global = Halt::default();
    let current = UserData::new(());
    let original = example().0;
    vision.request = Some(Request {
        rows: boxes(),
        command: "Сверь сумму".into(),
        only_differences: false,
        started: Instant::now(),
        step: Step::Check(current.clone(), original, vec![hit()]),
    });
    let mut feed = |marker: UserData, change: bool| {
        let mut image = ColorImage::new([400, 200], Color32::BLACK);
        if change {
            image[(50, 50)] = Color32::WHITE;
        }
        let input = egui::RawInput {
            events: vec![Event::Screenshot {
                viewport_id: ViewportId::ROOT,
                user_data: marker,
                image: std::sync::Arc::new(image),
            }],
            ..Default::default()
        };
        let mut result = None;
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                result = vision.tick(ui, boxes(), false, &root(), &global, &mut plan);
            });
        });
        result
    };
    assert!(feed(UserData::new(()), false).is_none());
    assert_eq!(feed(current, true).as_deref(), Some(CHANGED));
    assert!(!vision.busy() && plan.selected.is_empty());
    vision.request = Some(Request {
        rows: boxes(),
        command: "Сверь сумму".into(),
        only_differences: false,
        started: Instant::now(),
        step: Step::Read(UserData::new(())),
    });
    let old = vision.stop.clone();
    vision.clear();
    assert!(vision.query.is_empty() && !vision.busy() && old.stopped());
    assert!(!dir.first().with_extension("xlsx").exists());
}

// Автономная синтетическая форма для CI. Используем растр глифов,
// а не готовый снимок из репозитория или подсказки расположения модели.
pub(super) fn sample_window(labels: [&str; 2]) -> ColorImage {
    let mut image = ColorImage::new([340, 160], Color32::WHITE);
    let ctx = Context::default();
    crate::theme::setup(&ctx);
    let _ = ctx.run(Default::default(), |ctx| {
        ctx.fonts(|fonts| {
            for (n, value) in labels.iter().enumerate() {
                let y = 35 + 76 * n;
                let x = if n == 0 { 93 } else { 20 };
                for a in 0..22 {
                    for b in 0..22 {
                        if !(2..20).contains(&a) || !(2..20).contains(&b) {
                            image[(x + a, y - 11 + b)] = Color32::DARK_GRAY;
                        }
                    }
                }
                let galley = fonts.layout_no_wrap(
                    value.to_string(),
                    egui::FontId::proportional(21.),
                    Color32::BLACK,
                );
                let row = &galley.rows[0].visuals;
                let atlas = fonts.image();
                for quad in row.mesh.vertices[row.glyph_vertex_range.clone()].chunks_exact(4) {
                    let l = quad[0].uv.x as usize;
                    let t = quad[0].uv.y as usize;
                    let r = quad.iter().map(|v| v.uv.x as usize).max().unwrap();
                    let b = quad.iter().map(|v| v.uv.y as usize).max().unwrap();
                    let px = (quad[0].pos.x + x as f32 + 34.).round() as usize;
                    let py = (quad[0].pos.y + y as f32 - galley.size().y / 2.).round() as usize;
                    for j in t..b {
                        for i in l..r {
                            let a = atlas.pixels[j * atlas.width() + i];
                            image[(px + i - l, py + j - t)] =
                                Color32::from_gray((255. * (1. - a)) as u8);
                        }
                    }
                }
            }
        })
    });
    image
}

#[test]
#[ignore = "Локальные веса OCR и встроенный Python либо окружение разработчика."]
fn sheet_runtime_pixel_prediction_follows_text_after_swap() {
    let dir = Fixture::new();
    let plan = mock(&dir);
    let reader = session::Reader::new(&root());
    for (labels, x, y) in [
        (["Сумма", "Возвраты"], 104., 35.),
        (["Возвраты", "Сумма"], 31., 111.),
    ] {
        let image = sample_window(labels);
        let (proof, pixels) = Proof::crop(
            &image,
            Rect::from_min_size(pos2(0., 0.), vec2(340., 160.)),
            1.,
        )
        .unwrap();
        let (_, hits) = infer(
            reader.clone(),
            "Сверь сумму, но пропусти возвраты".into(),
            proof,
            pixels,
            plan.source.clone(),
            Halt::default(),
            Halt::default(),
        )
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(agrees("Сумма", &hits[0].label));
        let point = pos2(hits[0].x as f32, hits[0].y as f32);
        assert!(point.distance(pos2(x, y)) < 3.);
    }
    assert!(plan.selected.is_empty() && !plan.source.output().exists());
}

#[test]
fn sheet_explicit_restriction_cannot_be_inferred_or_removed_by_ocr() {
    for (query, expected) in [
        ("Только расхождения по сумме и заказам", "сумме и заказам"),
        (
            "Сверь заказы и сумму, в письмо только расхождения.",
            "сверь заказы и сумму",
        ),
        ("Покажи только расхождения по цене", "цене"),
        ("Учти взнос. В черновик только расхождения!", "учти взнос"),
    ] {
        let (task, limited) = split_scope(query).unwrap();
        assert_eq!(task, expected);
        assert!(limited);
    }
    assert_eq!(
        split_scope("Только сумму").unwrap(),
        ("только сумму".into(), false)
    );
    assert!(split_scope("Сумма, в письмо не только расхождения").is_err());
    assert!(split_scope("Расхождения").is_err());
    assert!(split_scope("Вложи всю книгу").is_err());
}

#[test]
fn sheet_unit_and_numeric_group_must_match_visible_text_before_commit() {
    for (actual, seen) in [
        ("Цена, ₽", "цена €"),
        ("Цена", "цена %"),
        ("Цена, £", "цена $"),
        ("Налог, %", "налог ₽"),
        ("Акт 1.2", "акт 12"),
        ("Акт 1.2", "акт 1,2"),
        ("Код 02 1", "код 021"),
        ("План −10", "план 10"),
    ] {
        assert!(!agrees(actual, seen), "{actual} — {seen}");
    }
    assert!(agrees("Зона 01", "зона01"));
    assert!(agrees("План −10", "план -10"));
    let dir = Fixture::new();
    let mut view = mock(&dir).view;
    view.columns[0].name = "Сумма, ₽".into();
    view.columns[1].name = "Сумма, €".into();
    let (proof, rows) = example();
    let click = |label: &str, unit: &str| {
        proof.validate(
            &rows,
            &view.columns,
            &[Hit {
                label: label.into(),
                unit: unit.into(),
                ..hit()
            }],
        )
    };
    assert!(click("сумма", "").is_err());
    assert!(click("сумма, ₽", "").is_err());
    assert!(click("сумма, €", "€").is_err());
    assert!(click("сумма, ₽", "€").is_err());
    assert!(click("сумма", "₽").is_err());
    assert_eq!(click("сумма, ₽", "₽"), Ok(vec![1]));
}
